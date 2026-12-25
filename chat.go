package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// providerClient executes requests against one configured endpoint. The
// three wire formats share this single retry/stream orchestration; format
// differences live in the build/parse/map functions (openai.go,
// anthropic.go, gemini.go).
//
// Streaming contract (ported from odek's battle-tested client):
//   - Hard wall-clock deadline over the whole stream (context) plus an idle
//     watchdog between SSE events; keepalives reset the watchdog.
//   - Retries happen only before the first delta is emitted, so partial
//     output is never duplicated by a silent full retry.
//   - Consumer abort (delta handler error) returns the partial result
//     alongside *StreamAbortedError.
//   - Learn-once fallbacks: drop stream_options (field level), fall back to
//     the buffered path (provider rejects streaming), POST /responses
//     (GPT-5.6+ rejects effort+tools on Chat Completions), pin
//     reasoning_effort "none" (legacy gateways that reject effort+tools).
//
// learnOnce holds the learn-once fallback flags. They live on the Provider
// (shared across every ChatClient minted from it) so a constraint the
// provider teaches one client is honored by all of them.
type learnOnce struct {
	dropStreamOptions atomic.Bool
	forceBuffered     atomic.Bool
	forceResponses    atomic.Bool
	forceNoneEffort   atomic.Bool
	// thinkingOff maps a model to the thinking.type it takes for Thinking
	// "disabled" (absent = "disabled"). Per model, unlike the flags: one
	// Anthropic provider serves models with different rules.
	thinkingOff sync.Map
}

type providerClient struct {
	cfg        ProviderConfig
	bufPtr     atomic.Pointer[http.Client] // buffered client; SetRequestTimeout swaps it atomically
	streamHTTP *http.Client                // no deadline; SSE body reads
	base       string                      // trimmed base URL
	learn      *learnOnce                  // shared learn-once fallback state
	opts       clientOpts                  // SDK-level knobs (retry, idle, observer)
}

// clientOpts carries SDK-level settings into a providerClient.
type clientOpts struct {
	retry    RetryPolicy
	idle     time.Duration      // SSE idle watchdog; 0 = process default
	observer func(LearnEvent)   // learn-once observer; nil = process default
	attempt  func(AttemptEvent) // per-HTTP-attempt observer; nil = off
}

// retryDelay picks Retry-After when present, else the policy's capped
// exponential backoff.
func (pc *providerClient) retryDelay(ra time.Duration, attempt int) time.Duration {
	if ra > 0 {
		return ra
	}
	return backoffDelayCapped(attempt+1, pc.opts.retry.backoffCap())
}

// buffered returns the current buffered-path HTTP client.
func (pc *providerClient) buffered() *http.Client { return pc.bufPtr.Load() }

func newProviderClient(cfg ProviderConfig, buffered, stream *http.Client) *providerClient {
	return newProviderClientWithLearn(cfg, buffered, stream, &learnOnce{})
}

// newProviderClientWithLearn builds a client that shares learn-once state.
func newProviderClientWithLearn(cfg ProviderConfig, buffered, stream *http.Client, learn *learnOnce) *providerClient {
	if learn == nil {
		learn = &learnOnce{}
	}
	if buffered == nil {
		buffered = newBufferedHTTP(nil, 0)
	}
	pc := &providerClient{
		cfg:        cfg,
		streamHTTP: stream,
		base:       strings.TrimRight(cfg.BaseURL, "/"),
		learn:      learn,
	}
	pc.bufPtr.Store(buffered)
	return pc
}

// Response body read caps (DoS/OOM bound).
const (
	maxResponseSize       = 50 << 20 // 50 MB chat responses
	maxModelsResponseSize = 8 << 20  // 8 MB model listings
	maxErrorBodyPreview   = 512      // bytes of error body kept in APIError
)

// defaultStreamIdleNs bounds the silence between SSE events, process-wide,
// for SDKs without WithStreamIdleTimeout. Thinking models can legitimately
// spend minutes before their first event, so the default is generous.
// Atomic so SetStreamIdleTimeout is safe while streams are running.
var defaultStreamIdleNs atomic.Int64

func init() { defaultStreamIdleNs.Store(int64(120 * time.Second)) }

// SetStreamIdleTimeout overrides the process-wide default SSE idle
// watchdog; non-positive values are ignored. Prefer the per-SDK
// WithStreamIdleTimeout option, which takes precedence.
func SetStreamIdleTimeout(d time.Duration) {
	if d > 0 {
		defaultStreamIdleNs.Store(int64(d))
	}
}

// StreamIdleTimeout reports the process-wide default idle watchdog.
func StreamIdleTimeout() time.Duration {
	return time.Duration(defaultStreamIdleNs.Load())
}

// idleTimeout resolves this client's SSE idle watchdog: the SDK option when
// set, else the process-wide default.
func (pc *providerClient) idleTimeout() time.Duration {
	if pc.opts.idle > 0 {
		return pc.opts.idle
	}
	return StreamIdleTimeout()
}

// errStreamStop is the internal sentinel for a clean stream end.
var errStreamStop = errors.New("llm: stream complete")

// maxStreamSize bounds the event payload of one SSE stream. The accumulator
// keeps the whole generation in memory, so an endless stream would otherwise
// grow until the deadline. The cap is far above a real generation: SSE
// framing costs a few hundred bytes per token. A var so tests can shrink it.
var maxStreamSize = 256 << 20

// errStreamTooLarge ends a stream past maxStreamSize; never retried.
var errStreamTooLarge = errors.New("llm: stream exceeds the size limit")

// errGenerationFailed marks a 2xx response whose finish reason says the
// provider gave up mid-generation (see oaFailedFinish).
var errGenerationFailed = errors.New("llm: provider ended the generation early")

// errPrematureClose marks a 200+SSE stream the provider closed before its
// completion signal; retryable only before the first delta.
var errPrematureClose = errors.New("llm: provider closed the stream before completion")

// consumerAbort wraps a delta-handler error through pumpSSE.
type consumerAbort struct{ err error }

func (c *consumerAbort) Error() string { return c.err.Error() }
func (c *consumerAbort) Unwrap() error { return c.err }

// requestTimeout is the per-request wall-clock budget; streaming uses it
// as the hard overall deadline.
func (pc *providerClient) requestTimeout() time.Duration {
	if t := pc.buffered().Timeout; t > 0 {
		return t
	}
	return DefaultTimeout
}

// ── request assembly ─────────────────────────────────────────────────────

// validateChatRequest applies the boundary validation shared by chat and
// token counting and returns the effective model.
func validateChatRequest(req *ChatRequest, model string) (string, error) {
	if req == nil {
		return "", &ConfigError{Msg: "chat request is nil"}
	}
	// Reject unknown roles loudly: OpenAI would silently send them as user
	// messages and Anthropic/Gemini would silently drop them.
	for i, m := range req.Messages {
		switch m.Role {
		case RoleUser, RoleAssistant, RoleSystem, RoleTool:
		default:
			return "", &ConfigError{Msg: fmt.Sprintf("message %d: unknown role %q", i, string(m.Role))}
		}
	}
	if err := validateRequestContent(req.Messages); err != nil {
		return "", err
	}
	if err := validateRequestControls(req); err != nil {
		return "", err
	}
	if model == "" {
		model = req.Model
	}
	if model == "" {
		return "", &ConfigError{Msg: "no model set (ChatRequest.Model empty and no ChatClient model)"}
	}
	return model, nil
}

// buildChatRequest dispatches format-specific serialization. stream=false
// yields the buffered request; stream=true the SSE request.
// thinkingOff: see thinkingOffStep.
func (pc *providerClient) buildChatRequest(req *ChatRequest, model string, stream bool, thinkingOff string) ([]byte, string, error) {
	model, err := validateChatRequest(req, model)
	if err != nil {
		return nil, "", err
	}
	body, url, err := pc.buildFormatBody(req, model, stream, thinkingOff)
	if err != nil {
		return nil, "", err
	}
	body, err = mergeExtra(body, req.Extra, pc.cfg.Format == FormatGemini)
	return body, url, err
}

// buildFormatBody serializes a validated request in the provider's format.
func (pc *providerClient) buildFormatBody(req *ChatRequest, model string, stream bool, thinkingOff string) ([]byte, string, error) {
	switch pc.cfg.Format {
	case FormatAnthropic:
		body, err := buildAnthropicRequestQ(req, model, stream, pc.cfg.Quirks, thinkingOff)
		return body, pc.base + "/v1/messages", err
	case FormatGemini:
		body, err := buildGeminiRequest(req, model, stream)
		// The model rides the URL path: escape it so a model id can never
		// rewrite the path or smuggle a query.
		m := geminiModelPath(model)
		if stream {
			return body, fmt.Sprintf("%s/v1beta/models/%s:streamGenerateContent?alt=sse", pc.base, m), err
		}
		return body, fmt.Sprintf("%s/v1beta/models/%s:generateContent", pc.base, m), err
	default: // FormatOpenAI
		if pc.cfg.Quirks.NoJSONSchema && req.ResponseFormat != nil && req.ResponseFormat.Type == ResponseJSONSchema {
			return nil, "", &ConfigError{Msg: pc.cfg.ID + " supports ResponseFormat json_object only, not json_schema"}
		}
		useRS := useResponsesAPI(pc.learn, pc.cfg.Format, model, req)
		if err := validateOpenAIFormatParts(req.Messages, useRS); err != nil {
			return nil, "", err
		}
		if useRS {
			body, err := json.Marshal(buildResponsesRequest(req, model, stream))
			return body, pc.base + "/responses", err
		}
		oa := buildOpenAIRequest(pc.cfg, req, model, stream, !pc.learn.dropStreamOptions.Load())
		if pc.learn.forceNoneEffort.Load() && len(req.Tools) > 0 && pc.cfg.Quirks.effortNoneAllowed(model) {
			oa = reasoningEffortNonePatched(oa)
		}
		body, err := json.Marshal(oa)
		return body, pc.base + "/chat/completions", err
	}
}

// extraReserved are body keys Extra may not set: "stream" drives the SDK's
// buffered/SSE handling, and the model, conversation, system prompt and tool
// catalog are validated by the SDK (roles, content, controls), so replacing
// them would bypass that validation.
var extraReserved = map[string]bool{
	"stream": true, "model": true,
	"messages": true, "contents": true, "input": true,
	"system": true, "systemInstruction": true, "instructions": true,
	"tools": true,
}

// mergeExtra overlays ChatRequest.Extra onto a marshaled body: top-level
// keys replace the SDK's own. "stream" is reserved because the SDK's
// buffered/SSE handling depends on it.
func mergeExtra(body []byte, extra map[string]any, deepGen bool) ([]byte, error) {
	if len(extra) == 0 {
		return body, nil
	}
	var m map[string]json.RawMessage
	if err := json.Unmarshal(body, &m); err != nil {
		return nil, err
	}
	for k, v := range extra {
		if k == "" || extraReserved[k] {
			return nil, &ConfigError{Msg: fmt.Sprintf("ChatRequest.Extra key %q is reserved", k)}
		}
		raw, err := json.Marshal(v)
		if err != nil {
			return nil, &ConfigError{Msg: fmt.Sprintf("ChatRequest.Extra[%q]: %v", k, err)}
		}
		if deepGen && k == "generationConfig" {
			raw = mergeGenerationConfig(m[k], raw)
		}
		m[k] = raw
	}
	return json.Marshal(m)
}

// mergeGenerationConfig sets the Extra object's keys one by one over the
// SDK's generationConfig object (nested objects are replaced whole). When
// either side is not a JSON object the Extra value replaces as before.
func mergeGenerationConfig(sdk, extra json.RawMessage) json.RawMessage {
	var base, over map[string]json.RawMessage
	if json.Unmarshal(sdk, &base) != nil || base == nil || json.Unmarshal(extra, &over) != nil || over == nil {
		return extra
	}
	for k, v := range over {
		base[k] = v
	}
	out, err := json.Marshal(base)
	if err != nil {
		return extra
	}
	return out
}

// setHeaders applies format-specific authentication headers, then the
// provider's custom Headers (last, so they can override; an empty value
// removes the header). Keys and header values are never logged.
func (pc *providerClient) setHeaders(h http.Header, perReq map[string]string) {
	pc.setAuthHeaders(h)
	for _, m := range []map[string]string{pc.cfg.Headers, perReq} {
		for k, v := range m {
			if v == "" {
				h.Del(k)
				continue
			}
			h.Set(k, v)
		}
	}
}

// setAuthHeaders applies format-specific authentication headers.
func (pc *providerClient) setAuthHeaders(h http.Header) {
	switch pc.cfg.Format {
	case FormatAnthropic:
		h.Set("x-api-key", pc.cfg.APIKey)
		v := pc.cfg.Quirks.AnthropicVersion
		if v == "" {
			v = "2023-06-01"
		}
		h.Set("anthropic-version", v)
	case FormatGemini:
		h.Set("x-goog-api-key", pc.cfg.APIKey)
	default:
		h.Set("Authorization", "Bearer "+pc.cfg.APIKey)
	}
}

// httpError renders a non-2xx response as *APIError with the provider's
// own error text when parseable.
func (pc *providerClient) httpError(status int, body []byte) *APIError {
	e := &APIError{
		Provider:  pc.cfg.ID,
		Status:    status,
		Retryable: retryableStatus(status),
	}
	var msg, code string
	switch pc.cfg.Format {
	case FormatAnthropic:
		var eb struct {
			Error struct {
				Type    string          `json:"type"`
				Message string          `json:"message"`
				Details json.RawMessage `json:"details"`
			} `json:"error"`
		}
		if json.Unmarshal(body, &eb) == nil && eb.Error.Message != "" {
			msg, code = eb.Error.Message, eb.Error.Type
			// A spend cap arrives as an ordinary rate_limit_error; only the
			// details tell them apart.
			var d struct {
				ErrorCode string `json:"error_code"`
			}
			if json.Unmarshal(eb.Error.Details, &d) == nil && d.ErrorCode == anthropicSpendLimitCode {
				code = d.ErrorCode
			}
		}
	case FormatGemini:
		var eb struct {
			Error struct {
				Message string `json:"message"`
				Status  string `json:"status"`
			} `json:"error"`
		}
		if json.Unmarshal(body, &eb) == nil && eb.Error.Message != "" {
			msg, code = eb.Error.Message, eb.Error.Status
		}
		// A daily quota outlasts any ladder; the per-minute ones, with the
		// same message, do not.
		if status == http.StatusTooManyRequests && geminiDailyQuota(body) {
			e.Retryable = false
		}
	default:
		// OpenAI's canonical envelope nests the error object; some gateways
		// send the fields top-level, and framework defaults pair a bare
		// status string with the detail ({"error":"Bad Request","message":
		// "…"}). Precedence: the nested object's message, then the top-level
		// message, then the bare string. Non-string fields are skipped.
		var env struct {
			Error   *oaErrorBody `json:"error"`
			Message oaFlexString `json:"message"`
			Code    any          `json:"code"`
		}
		if json.Unmarshal(body, &env) == nil {
			var c any
			switch e := env.Error; {
			case e != nil && e.Message != "" && !e.bare:
				msg, c = string(e.Message), e.Code
			case env.Message != "":
				msg, c = string(env.Message), env.Code
			case e != nil:
				msg = string(e.Message)
			}
			switch v := c.(type) {
			case string:
				code = v
			case float64:
				// A provider's own code (Z.ai 1308), not a repeated HTTP status.
				if v >= 1000 && v < 1e6 {
					code = strconv.Itoa(int(v))
				}
			}
			// Kimi names an exhausted account in the error type only.
			if code == "" && env.Error != nil && env.Error.Type == kimiQuotaExhaustedCode {
				code = kimiQuotaExhaustedCode
			}
		}
	}
	if msg == "" && len(body) > 0 {
		b := body
		// Mask before cutting: a key split by the cut would survive in part.
		msg = pc.redact(string(b))
		if len(msg) > maxErrorBodyPreview {
			msg = msg[:maxErrorBodyPreview]
		}
	}
	e.Message, e.Code = pc.redact(msg), pc.redact(code)
	if billingExhausted(e) {
		// Permanent billing/resource exhaustion: never retryable — fail
		// fast instead of burning the backoff ladder.
		e.Retryable = false
	}
	return e
}

// post sends one JSON request and reads the full body (see exchange).
func (pc *providerClient) post(ctx context.Context, client *http.Client, url string, body []byte) (data []byte, hdr http.Header, ra time.Duration, err error) {
	return pc.exchange(ctx, client, httpExchange{
		method: http.MethodPost, url: url, body: body,
		ctype: "application/json", accept: "application/json",
		limit: maxResponseSize, what: "response",
	})
}

// ── error classification helpers ─────────────────────────────────────────

// reasoningEffortRejected reports whether err is a 400 whose provider
// response names reasoning_effort as the offending parameter.
func reasoningEffortRejected(err error) bool {
	var e *APIError
	if !errors.As(err, &e) || e.Status != http.StatusBadRequest {
		return false
	}
	if responsesRequired(err) {
		return false
	}
	return strings.Contains(e.Message, "reasoning_effort")
}

// responsesRequired reports a 400 that names /v1/responses as the way to
// keep function tools together with reasoning (GPT-5.6+ Chat Completions).
func responsesRequired(err error) bool {
	var e *APIError
	if !errors.As(err, &e) || e.Status != http.StatusBadRequest {
		return false
	}
	m := strings.ToLower(e.Message)
	return strings.Contains(m, "/v1/responses")
}

// streamOptionsRejected classifies a 400 naming stream_options.
func streamOptionsRejected(e *APIError) bool {
	return e != nil && e.Status == http.StatusBadRequest &&
		strings.Contains(e.Message, "stream_options")
}

// streamRejected classifies a 400 rejecting streaming itself. Deliberately
// narrow: the message must pair "stream" with an explicit rejection
// phrase, so unrelated 400s that merely mention streaming (context-length
// errors, parameter limits) never trigger the permanent buffered downgrade.
func streamRejected(e *APIError) bool {
	if e == nil || e.Status != http.StatusBadRequest {
		return false
	}
	m := strings.ToLower(e.Message)
	if !strings.Contains(m, "stream") || strings.Contains(m, "stream_options") {
		return false
	}
	for _, phrase := range []string{"not support", "unsupported", "does not support", "not allowed", "disabled", "reject"} {
		if strings.Contains(m, phrase) {
			return true
		}
	}
	return false
}

// anthropicSpendLimitCode is error.details.error_code of a 429 raised by a
// workspace or organization spend limit, which resets monthly.
const anthropicSpendLimitCode = "enforced_spend_limit_reached"

// kimiQuotaExhaustedCode is the error.type of a Kimi 429 raised by an empty
// balance; plain rate limits use rate_limit_reached_error.
const kimiQuotaExhaustedCode = "exceeded_current_quota_error"

// billingExhausted reports whether a 429 is really a permanent
// billing/resource failure (e.g. Z.ai "Insufficient balance or no resource
// package", OpenAI "insufficient_quota", Anthropic's enforced spend limit).
// Only a recharge or a raised limit fixes it, so running the full backoff
// ladder is wasted time. Z.ai's plan limits (a 13xx code and "Usage limit
// reached … will reset at …") last hours or days, which no ladder outlives
// either.
func billingExhausted(e *APIError) bool {
	if e == nil || e.Status != http.StatusTooManyRequests {
		return false
	}
	switch e.Code {
	case "insufficient_quota", anthropicSpendLimitCode, kimiQuotaExhaustedCode:
		return true
	}
	m := strings.ToLower(e.Message)
	return strings.Contains(m, "insufficient balance") ||
		strings.Contains(m, "insufficient_quota") ||
		strings.Contains(m, "no resource package") ||
		// Gemini words its per-minute limits like OpenAI's empty balance.
		(e.Code != "RESOURCE_EXHAUSTED" && strings.Contains(m, "exceeded your current quota")) ||
		(len(e.Code) == 4 && strings.HasPrefix(e.Code, "13") &&
			(strings.Contains(m, "usage limit") || strings.Contains(m, "limit will reset at")))
}

// geminiDailyQuota reports whether a Gemini 429 names a per-day quota in its
// QuotaFailure detail.
func geminiDailyQuota(body []byte) bool {
	var eb struct {
		Error struct {
			Details []struct {
				Violations []struct {
					QuotaID string `json:"quotaId"`
				} `json:"violations"`
			} `json:"details"`
		} `json:"error"`
	}
	if json.Unmarshal(body, &eb) != nil {
		return false
	}
	for _, d := range eb.Error.Details {
		for _, v := range d.Violations {
			if strings.Contains(v.QuotaID, "PerDay") {
				return true
			}
		}
	}
	return false
}

// ── buffered chat ────────────────────────────────────────────────────────

// call runs a buffered chat completion with retries. The request timeout
// is the wall-clock budget of the whole call, retries included — the same
// contract as streaming — so a failing provider can never hold a caller for
// timeout × attempts.
func (pc *providerClient) call(ctx context.Context, req *ChatRequest, model string) (*ChatResult, error) {
	ctx, herr := withReqHeaders(ctx, chatReqHeaders(req))
	if herr != nil {
		return nil, herr
	}
	ctx = pc.withAttempts(ctx, "chat", model)
	ctx, cancel := context.WithTimeout(ctx, pc.requestTimeout())
	defer cancel()
	var res *ChatResult
	off := pc.newThinkingOffStep(req, model)
	err := pc.withRetry(ctx, func() (time.Duration, error) {
		res = nil
		body, url, err := pc.buildChatRequest(req, model, false, off.value())
		if err != nil {
			return 0, terminal(err)
		}
		data, hdr, ra, err := pc.post(ctx, pc.buffered(), url, body)
		if err != nil {
			return ra, err
		}
		off.accepted()
		res, err = pc.parseResponse(data, url, pc.jsonTool(req))
		res.withHeaderMeta(hdr)
		if errors.Is(err, errGenerationFailed) && res.empty() {
			res = nil
			return 0, err // nothing was generated: retry like a transport error
		}
		return 0, terminal(err)
	}, func(apiErr *APIError) learnAction {
		switch {
		case off.rejected(apiErr):
			return learnRetryFree
		case pc.learnFromChatError(req, model, apiErr):
			return learnRetry
		}
		return learnNone
	})
	if err != nil {
		if errors.Is(err, errGenerationFailed) {
			return res, err // what was generated before the provider gave up
		}
		return nil, err
	}
	return res, nil
}

// learnFromChatError engages the buffered path's learn-once fallbacks for
// a 400 and reports whether the request should be retried immediately.
func (pc *providerClient) learnFromChatError(req *ChatRequest, model string, apiErr *APIError) bool {
	if apiErr.Status != http.StatusBadRequest || len(req.Tools) == 0 {
		return false
	}
	switch {
	case !pc.learn.forceResponses.Load() && responsesRequired(apiErr):
		// GPT-5.6+ (and some 5.4/5.5 payloads) reject effort+tools on Chat
		// Completions; retry on /responses so reasoning stays on.
		pc.engageLearn(&pc.learn.forceResponses, LearnResponses, apiErr)
		return true
	case !pc.learn.forceNoneEffort.Load() && pc.learnsNoneEffort(req, model) && reasoningEffortRejected(apiErr):
		// Learn the constraint once; retry immediately with effort pinned
		// to "none".
		pc.engageLearn(&pc.learn.forceNoneEffort, LearnNoneEffort, apiErr)
		return true
	}
	return false
}

// learnsNoneEffort reports whether pinning reasoning_effort to "none" can
// help this request's model: one that always thinks rejects that value too.
func (pc *providerClient) learnsNoneEffort(req *ChatRequest, model string) bool {
	if model == "" {
		model = req.Model
	}
	return pc.cfg.Quirks.effortNoneAllowed(model)
}

// jsonTool is the Anthropic JSON-mode tool for req ("" elsewhere).
func (pc *providerClient) jsonTool(req *ChatRequest) string {
	if pc.cfg.Format != FormatAnthropic || !pc.cfg.Quirks.AnthropicToolJSON {
		return ""
	}
	return anthropicJSONToolName(req)
}

// parseResponse dispatches format-specific buffered parsing. jsonTool
// names the Anthropic JSON-mode tool to fold into Content ("" = off).
func (pc *providerClient) parseResponse(data []byte, url, jsonTool string) (*ChatResult, error) {
	res, err := pc.parseFormatResponse(data, url, jsonTool)
	return res, pc.redactErr(err) // a 2xx error envelope is provider text too
}

func (pc *providerClient) parseFormatResponse(data []byte, url, jsonTool string) (*ChatResult, error) {
	switch pc.cfg.Format {
	case FormatAnthropic:
		res, err := parseAnthropicResponse(data)
		foldAnthropicJSON(res, jsonTool)
		return res, err
	case FormatGemini:
		return parseGeminiResponse(data)
	default:
		if isResponsesURL(url) {
			return parseResponsesAPI(data)
		}
		return parseOpenAIResponse(data)
	}
}

// ── streaming chat ───────────────────────────────────────────────────────

// streamEventMapper folds one SSE payload into acc and reports completion.
type streamEventMapper func(data []byte, acc *streamAccum) ([]Delta, bool, error)

// mapper dispatches the format's SSE mapping.
func (pc *providerClient) mapper() streamEventMapper {
	switch pc.cfg.Format {
	case FormatAnthropic:
		return mapAnthropicStreamEvent
	case FormatGemini:
		return mapGeminiStreamEvent
	default:
		return mapOpenAIStreamEvent
	}
}

// callStream runs a streaming chat completion. onDelta receives canonical
// fragments; returning an error from it aborts with the partial result and
// *StreamAbortedError.
func (pc *providerClient) callStream(ctx context.Context, req *ChatRequest, model string, onDelta func(Delta) error) (*ChatResult, error) {
	if pc.learn.forceBuffered.Load() {
		return pc.call(ctx, req, model)
	}
	ctx, herr := withReqHeaders(ctx, chatReqHeaders(req))
	if herr != nil {
		return nil, herr
	}
	ctx = pc.withAttempts(ctx, "stream", model)
	deadlineCtx, cancel := context.WithTimeout(ctx, pc.requestTimeout())
	defer cancel()

	mapper := pc.mapper()
	n := pc.opts.retry.attempts()
	var (
		lastErr error
		rateErr *APIError
		rateRA  time.Duration
	)
	off := pc.newThinkingOffStep(req, model)
	for attempt := 0; attempt < n; attempt++ {
		if err := deadlineCtx.Err(); err != nil {
			break
		}
		if pc.learn.forceBuffered.Load() {
			// Another client learned buffered mode mid-call: finish within
			// this call's remaining budget, never a fresh one.
			return pc.call(deadlineCtx, req, model)
		}
		body, url, err := pc.buildChatRequest(req, model, true, off.value())
		if err != nil {
			return nil, err
		}
		attemptMapper := mapper
		if isResponsesURL(url) {
			attemptMapper = mapResponsesStreamEvent
		}

		out := pc.attemptStream(deadlineCtx, url, body, attemptMapper, onDelta, len(req.Tools) > 0, len(req.Tools) > 0 && pc.learnsNoneEffort(req, model), pc.jsonTool(req))
		if out.apiErr != nil && !out.learnRetry && off.rejected(out.apiErr) {
			out.learnRetry = true
			n++ // a free retry, see learnRetryFree
		}
		if out.result != nil {
			off.accepted()
		}
		switch {
		case out.bufferedResponse:
			// A successful HTTP response already contains this generation.
			// Return its buffered parse (including errors) without replacing
			// it with another generation or resetting the request deadline.
			pc.emitAttempt(deadlineCtx, out.err, 0)
			return out.result, out.err
		case out.success():
			pc.emitAttempt(deadlineCtx, nil, 0)
			return out.result, nil
		case out.abort != nil:
			pc.emitAttempt(deadlineCtx, out.abort, 0)
			return out.result, out.abort
		case out.err != nil && out.result != nil:
			// Partial output was delivered: never retry, surface with the
			// partial result (a retry would duplicate user-visible output).
			pc.emitAttempt(deadlineCtx, out.err, 0)
			return out.result, out.err
		case out.learnRetry: // learn-once applied; retry without backoff
			lastErr = out.apiErr // every learn trigger is a provider 400
			pc.emitAttempt(deadlineCtx, out.apiErr, 0)
			if attempt < n-1 {
				continue
			}
			// Learn trigger fired on the final attempt: surface the cause
			// instead of falling off the loop with a nil error.
			return nil, lastErr
		case out.apiErr != nil && out.apiErr.Retryable:
			if out.apiErr.Status == http.StatusTooManyRequests {
				rateErr, rateRA = out.apiErr, out.retryAfter
			}
			lastErr = out.apiErr
			if attempt < n-1 {
				d := pc.retryDelay(out.retryAfter, attempt)
				pc.emitAttempt(deadlineCtx, out.apiErr, d)
				if waitRetry(deadlineCtx, d) {
					continue
				}
			} else {
				pc.emitAttempt(deadlineCtx, out.apiErr, 0)
			}
			if rateErr != nil {
				return nil, &RateLimitError{APIError: *rateErr, Attempts: attempt + 1, RetryAfter: rateRA}
			}
			return nil, out.apiErr
		case out.apiErr != nil:
			pc.emitAttempt(deadlineCtx, out.apiErr, 0)
			if out.apiErr.Status == http.StatusTooManyRequests {
				return nil, unretried429(out.apiErr, attempt+1, out.retryAfter)
			}
			return nil, out.apiErr
		case out.err != nil && permanentError(out.err):
			// Retrying cannot help (unbuildable request, certificate that
			// does not verify): fail fast instead of backing off.
			pc.emitAttempt(deadlineCtx, out.err, 0)
			return nil, out.err
		case out.err != nil && attempt < n-1:
			lastErr = out.err
			d := pc.retryDelay(0, attempt)
			pc.emitAttempt(deadlineCtx, out.err, d)
			if waitRetry(deadlineCtx, d) {
				continue
			}
			// Interrupted by (or about to outlive) the deadline/cancel, not
			// exhaustion: keep the last error retrievable.
			return nil, withBudgetCause(deadlineCtx, out.err)
		default:
			pc.emitAttempt(deadlineCtx, out.err, 0)
			return nil, out.err
		}
	}
	if rateErr != nil {
		return nil, &RateLimitError{APIError: *rateErr, Attempts: n, RetryAfter: rateRA}
	}
	if lastErr != nil {
		return nil, fmt.Errorf("llm: retry exhausted (%d attempts): %w", n, lastErr)
	}
	return nil, deadlineCtx.Err()
}

// streamOutcome is one streaming attempt's result. Exactly one of the
// terminal fields is meaningful; see the cases in callStream.
type streamOutcome struct {
	result           *ChatResult         // final (success) or partial (abort/fail)
	abort            *StreamAbortedError // consumer aborted; result is partial
	apiErr           *APIError           // provider 4xx/5xx (retryable flag inside)
	err              error               // transport / watchdog / parse error
	retryAfter       time.Duration       // Retry-After hint when apiErr is a 429
	learnRetry       bool                // learn-once flag set; retry immediately
	bufferedResponse bool                // successful non-SSE body consumed; never regenerate
}

func (o *streamOutcome) success() bool {
	return o.err == nil && o.abort == nil && o.apiErr == nil && !o.learnRetry
}

// attemptStream performs one streaming attempt. learnEffort enables the
// /responses learn-once trigger (set when the request carries tools) and
// learnNone the reasoning_effort one (also requires a model that takes "none").
func (pc *providerClient) attemptStream(ctx context.Context, url string, body []byte, mapper streamEventMapper, onDelta func(Delta) error, learnEffort, learnNone bool, jsonTool string) streamOutcome {
	req, rerr := pc.newRequest(ctx, httpExchange{
		method: http.MethodPost, url: url, body: body,
		ctype: "application/json", accept: "text/event-stream",
	})
	if rerr != nil {
		return streamOutcome{err: rerr}
	}

	resp, derr := doObserved(ctx, pc.streamHTTP, req)
	if derr != nil {
		return streamOutcome{err: pc.redactErr(derr)} // transport error: retryable
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		_, e, ra := pc.errorResponse(resp)
		switch {
		case streamOptionsRejected(e):
			pc.engageLearn(&pc.learn.dropStreamOptions, LearnDropStreamOpts, e)
			return streamOutcome{learnRetry: true, apiErr: e}
		case learnEffort && !pc.learn.forceResponses.Load() && responsesRequired(e):
			pc.engageLearn(&pc.learn.forceResponses, LearnResponses, e)
			return streamOutcome{learnRetry: true, apiErr: e}
		case learnNone && !pc.learn.forceNoneEffort.Load() && reasoningEffortRejected(e):
			pc.engageLearn(&pc.learn.forceNoneEffort, LearnNoneEffort, e)
			return streamOutcome{learnRetry: true, apiErr: e}
		case streamRejected(e):
			pc.engageLearn(&pc.learn.forceBuffered, LearnBuffered, e)
			return streamOutcome{learnRetry: true, apiErr: e}
		default:
			return streamOutcome{apiErr: e, retryAfter: ra}
		}
	}

	// The Content-Type decides, case-insensitively; when a gateway drops or
	// mislabels it, the body's own framing does (SSE can never be mistaken for
	// a JSON document, nor the reverse).
	rd := newSSEReader(resp.Body)
	ctype := strings.TrimSpace(resp.Header.Get("Content-Type"))
	declared := isEventStream(ctype)
	idle := time.Duration(0)
	if declared {
		// Any other response may be a buffered one, silent while it
		// generates: cutting it off would lose it and bill a second one.
		idle = pc.idleTimeout()
	}
	sse, sniffErr := sniffStream(rd, resp.Body, idle)
	if errors.Is(sniffErr, ErrIdleTimeout) {
		return streamOutcome{err: sniffErr} // nothing received: retryable
	}
	if declared {
		// Only a JSON object overrules the declared type; anything else,
		// a read error included, is the SSE parser's to judge.
		first, _ := rd.Peek(1)
		sse = sniffErr != nil || string(first) != "{"
		sniffErr = nil
	} else if !sse && (sniffErr == nil || ctype != "") {
		// Learn buffered mode for later requests: the provider declared
		// another type, or the body itself is not SSE. A response with no
		// Content-Type whose body ended or failed before a decisive byte
		// says nothing about how the provider frames a real one.
		pc.engageLearn(&pc.learn.forceBuffered, LearnBuffered, nil)
	}
	if sniffErr != nil && sniffErr != io.EOF {
		// The body failed before its first decisive byte. Surface that
		// read's own error (a cancel or deadline keeps its identity) rather
		// than reading a dead body again; terminal like any non-SSE read
		// error.
		return streamOutcome{bufferedResponse: true, err: sniffErr}
	}
	if !sse {
		// Consume this generation now: discarding it would lose notes and
		// tool calls, and bill twice.
		data, err := io.ReadAll(io.LimitReader(rd, maxResponseSize+1))
		if err != nil {
			return streamOutcome{bufferedResponse: true, err: err}
		}
		if len(data) > maxResponseSize {
			return streamOutcome{bufferedResponse: true, err: fmt.Errorf("llm: response exceeds %d bytes", maxResponseSize)}
		}
		result, err := pc.parseResponse(data, url, jsonTool)
		result.withHeaderMeta(resp.Header)
		return streamOutcome{bufferedResponse: true, result: result, err: err}
	}

	acc := newStreamAccum()
	acc.jsonTool = jsonTool
	received := 0
	perr := pumpSSE(ctx, rd, pc.idleTimeout(), func(data []byte) error {
		if received += len(data); received > maxStreamSize {
			return errStreamTooLarge
		}
		if string(bytes.TrimSpace(data)) == "[DONE]" {
			return errStreamStop
		}
		deltas, done, merr := mapper(data, acc)
		if merr != nil {
			return pc.redactErr(merr)
		}
		for _, d := range deltas {
			acc.emitted = true
			if herr := onDelta(d); herr != nil {
				return &consumerAbort{err: herr}
			}
		}
		if done {
			return errStreamStop
		}
		return nil
	})

	if acc.failed != nil {
		failed := pc.redactErr(acc.failed)
		if perr == nil || errors.Is(perr, errStreamStop) {
			perr = failed
		} else {
			perr = fmt.Errorf("%w (then: %w)", failed, perr)
		}
	}
	switch {
	case perr == nil, errors.Is(perr, errStreamStop):
		// A bare [DONE] (nothing emitted, no finish) is an empty premature
		// close, never a silent empty success. [DONE] after content is
		// tolerated: some gateways omit finish_reason.
		if !acc.sawFinish && (perr == nil || !acc.emitted) {
			// Every format sends an explicit completion signal ([DONE],
			// finish_reason, message_stop, finishReason, response.completed)
			// before EOF. It never arrived: the provider dropped the stream.
			// Never surface this as a silent (partial or empty) success.
			if acc.emitted {
				return streamOutcome{
					result: acc.resultWith(resp.Header),
					err:    fmt.Errorf("llm: stream closed before completion: %w", errPrematureClose),
				}
			}
			return streamOutcome{err: errPrematureClose}
		}
		return streamOutcome{result: acc.resultWith(resp.Header)}
	default:
		var ca *consumerAbort
		if errors.As(perr, &ca) {
			return streamOutcome{result: acc.resultWith(resp.Header), abort: &StreamAbortedError{Reason: ca.err}}
		}
		if !acc.emitted {
			// No output delivered yet: a full retry duplicates nothing.
			// Idle timeout, deadline, transport and parse errors are all
			// retryable at this stage.
			return streamOutcome{err: perr}
		}
		// Partial output was delivered: never retry, surface with partial.
		return streamOutcome{
			result: acc.resultWith(resp.Header),
			err:    fmt.Errorf("llm: stream failed after partial output: %w", perr),
		}
	}
}

// ── stream accumulator ───────────────────────────────────────────────────

// toolCallAccum assembles one tool call from streaming fragments: the first
// fragment for an index carries id/name; argument fragments concatenate.
// pos is the call's position in ChatResult.ToolCalls — the canonical
// Delta.ToolIndex on every format.
type toolCallAccum struct {
	pos  int
	id   string
	name string
	sig  string
	args strings.Builder
}

// thinkingAccum assembles one signed reasoning segment (ThinkingBlock).
type thinkingAccum struct {
	text     strings.Builder
	sig      strings.Builder
	redacted string
}

// streamAccum assembles a ChatResult from SSE chunks across formats.
type streamAccum struct {
	content           strings.Builder
	reasoning         strings.Builder
	refusal           strings.Builder
	calls             []*toolCallAccum
	callIndex         map[int]*toolCallAccum
	callByID          map[string]*toolCallAccum // Responses: call_id -> call (see setCallID)
	nextCallKey       int                       // one past the highest callIndex key in use
	thinking          []*thinkingAccum
	thinkingIndex     map[int]*thinkingAccum
	finishReason      string
	stopReason        string // provider's own stop reason, verbatim
	failed            error  // the finish reason reported a provider failure
	sawFinish         bool   // provider sent a completion signal (even an unmapped one)
	usage             Usage
	emitted           bool                    // any delta delivered to the consumer
	thinkingSignature string                  // legacy single signature (last block's)
	signedBlock       *thinkingAccum          // last block that received a signature delta
	layout            []BlockRef              // blocks in arrival order (see finishLayout)
	layoutOrder       []BlockKind             // the format's default order; nil = format has no layout
	textIndex         int                     // provider index of the text block being accumulated
	jsonTool          string                  // Anthropic JSON-mode synthetic tool name ("" = off)
	jsonBlock         int                     // content-block index of the JSON-mode tool_use (-1 = none)
	jsonWritten       bool                    // JSON-mode tool input produced any content
	lastToolKey       int                     // OpenAI-format: provider key of the most recent tool-call delta
	metaID, metaModel string                  // provider-reported response id / model
	details           []*reasoningDetailAccum // OpenAI-format reasoning_details, in order
}

func newStreamAccum() *streamAccum {
	return &streamAccum{
		callIndex:     make(map[int]*toolCallAccum),
		thinkingIndex: make(map[int]*thinkingAccum),
		jsonBlock:     -1,
	}
}

// openAIToolKey resolves the provider key of an OpenAI-format streamed
// tool-call delta. An explicit index wins. Without one (some gateways omit
// it), a delta continues the most recent call unless it carries a
// different non-empty id, which starts a new call.
func (a *streamAccum) openAIToolKey(index *int, id string) int {
	key := a.lastToolKey
	switch {
	case index != nil:
		key = *index
	case id != "" && len(a.calls) > 0:
		if cur, ok := a.callIndex[key]; ok && cur.id != "" && cur.id != id {
			key = a.nextCallKey
		}
	}
	a.lastToolKey = key
	return key
}

// call returns the accumulator for provider index idx, creating it in
// first-seen order.
func (a *streamAccum) call(idx int) *toolCallAccum {
	if c, ok := a.callIndex[idx]; ok {
		return c
	}
	c := &toolCallAccum{pos: len(a.calls)}
	a.callIndex[idx] = c
	a.calls = append(a.calls, c)
	a.layout = append(a.layout, BlockRef{Kind: BlockToolCall})
	a.nextCallKey = max(a.nextCallKey, idx+1)
	return c
}

// setCallID records a call's provider id and indexes it for callWithID. The
// first call to claim an id keeps it; a call that changes id gives up its
// old one.
func (a *streamAccum) setCallID(c *toolCallAccum, id string) {
	if c.id == id {
		return
	}
	if a.callByID[c.id] == c {
		delete(a.callByID, c.id)
	}
	c.id = id
	if _, taken := a.callByID[id]; !taken && id != "" {
		if a.callByID == nil {
			a.callByID = make(map[string]*toolCallAccum)
		}
		a.callByID[id] = c
	}
}

// callWithID returns the call recorded under a provider id by setCallID.
func (a *streamAccum) callWithID(id string) *toolCallAccum { return a.callByID[id] }

// block returns the thinking accumulator for provider index idx, creating
// it in first-seen order.
func (a *streamAccum) block(idx int) *thinkingAccum {
	if b, ok := a.thinkingIndex[idx]; ok {
		return b
	}
	b := &thinkingAccum{}
	a.thinkingIndex[idx] = b
	a.thinking = append(a.thinking, b)
	a.layout = append(a.layout, BlockRef{Kind: BlockThinking})
	return b
}

// addText appends content belonging to the provider block idx, opening a
// new text block whenever the index changes.
func (a *streamAccum) addText(idx int, s string) {
	if s == "" {
		return
	}
	a.content.WriteString(s)
	if n := len(a.layout); n > 0 && a.layout[n-1].Kind == BlockText && a.textIndex == idx {
		a.layout[n-1].Len += len(s)
		return
	}
	a.layout = append(a.layout, BlockRef{Kind: BlockText, Len: len(s)})
	a.textIndex = idx
}

// noteMeta records the first non-empty provider id/model seen.
func (a *streamAccum) noteMeta(id, model string) {
	if a.metaID == "" {
		a.metaID = id
	}
	if a.metaModel == "" {
		a.metaModel = model
	}
}

// resultWith is result() plus the response-header metadata.
func (a *streamAccum) resultWith(h http.Header) *ChatResult {
	res := a.result()
	res.withHeaderMeta(h)
	return res
}

func (a *streamAccum) result() *ChatResult {
	res := &ChatResult{
		Content:           a.content.String(),
		ReasoningContent:  a.reasoning.String(),
		ThinkingSignature: a.thinkingSignature,
		ReasoningDetails:  a.reasoningDetails(),
		FinishReason:      a.finishReason,
		Usage:             a.usage,
		Refusal:           a.refusal.String(),
		Meta:              ResponseMeta{ID: a.metaID, Model: a.metaModel, StopReason: a.stopReason},
	}
	if a.signedBlock != nil {
		res.ThinkingSignature = a.signedBlock.sig.String()
	}
	if a.layoutOrder != nil && a.jsonBlock < 0 {
		res.Layout = finishLayout(a.layout, a.layoutOrder)
	}
	res.FinishReason = refusalFinish(res.FinishReason, res.Refusal)
	for _, b := range a.thinking {
		res.ThinkingBlocks = append(res.ThinkingBlocks, ThinkingBlock{Text: b.text.String(), Signature: b.sig.String(), Redacted: b.redacted})
	}
	if a.jsonBlock >= 0 && !a.jsonWritten {
		res.Content += "{}" // JSON-mode tool with empty input, as buffered
	}
	for _, c := range a.calls {
		args := c.args.String()
		if args == "" {
			args = "{}" // a no-argument call is an empty object on every format
		}
		res.ToolCalls = append(res.ToolCalls, ToolCall{ID: c.id, Name: c.name, Arguments: args, Signature: c.sig})
	}
	return res
}

// toolArgsJSON is a provider's tool input as the canonical arguments string:
// absent or null input is an empty object on every format.
func toolArgsJSON(raw json.RawMessage) string {
	if t := bytes.TrimSpace(raw); len(t) == 0 || string(t) == "null" {
		return "{}"
	}
	return string(raw)
}

// refusalFinish maps a refusal that finished "stop" (or unmapped) to
// content_filter; length and tool_calls stay as the provider sent them.
func refusalFinish(finish, refusal string) string {
	if refusal != "" && (finish == FinishStop || finish == "") {
		return FinishContentFilter
	}
	return finish
}

// streamErrorMessage interprets the "error" field of a stream chunk. Only a
// non-empty JSON object counts as a provider error (its message, or a
// generic one when it has none); null, "", false, 0 and {} are ignored.
func streamErrorMessage(raw json.RawMessage) (string, bool) {
	raw = bytes.TrimSpace(raw)
	if len(raw) == 0 || raw[0] != '{' {
		return "", false
	}
	var obj map[string]json.RawMessage
	if json.Unmarshal(raw, &obj) != nil || len(obj) == 0 {
		return "", false
	}
	var msg string
	if m, ok := obj["message"]; ok {
		_ = json.Unmarshal(m, &msg)
	}
	if msg == "" {
		msg = "stream error"
	}
	return msg, true
}

// chatReqHeaders returns req.Headers, tolerating a nil request (rejected later).
func chatReqHeaders(req *ChatRequest) map[string]string {
	if req == nil {
		return nil
	}
	return req.Headers
}
