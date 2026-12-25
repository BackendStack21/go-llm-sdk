package llm

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"math"
	"strconv"
	"strings"
)

// OpenAI chat-completions format: the canonical passthrough. DeepSeek, Z.ai
// (GLM) and Kimi ride this format; quirk flags on ProviderConfig decide the
// thinking-field shape (reasoning_effort, thinking object, OpenRouter's
// reasoning object, or none).

// ── request ──────────────────────────────────────────────────────────────

type oaThinking struct {
	Type string `json:"type"` // "enabled" | "disabled"
}

type oaFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type oaToolCall struct {
	ID       string     `json:"id"`
	Type     string     `json:"type"`
	Function oaFunction `json:"function"`
}

type oaMessage struct {
	Role string `json:"role"`
	// Content and ReasoningContent are pointers so the key can be present and
	// empty: nil omits it, a pointer to "" keeps it on the wire.
	Content          *string         `json:"content"` // nil keeps JSON null for tool calls
	ContentParts     []oaContentPart `json:"-"`
	ReasoningContent *string         `json:"reasoning_content,omitempty"`
	ReasoningDetails json.RawMessage `json:"reasoning_details,omitempty"`
	ToolCalls        []oaToolCall    `json:"tool_calls,omitempty"`
	ToolCallID       string          `json:"tool_call_id,omitempty"`
}

func (m oaMessage) MarshalJSON() ([]byte, error) {
	type alias oaMessage
	if len(m.ContentParts) == 0 {
		return json.Marshal(alias(m))
	}
	return json.Marshal(struct {
		Role             string          `json:"role"`
		Content          []oaContentPart `json:"content"`
		ReasoningContent *string         `json:"reasoning_content,omitempty"`
		ToolCalls        []oaToolCall    `json:"tool_calls,omitempty"`
		ToolCallID       string          `json:"tool_call_id,omitempty"`
	}{m.Role, m.ContentParts, m.ReasoningContent, m.ToolCalls, m.ToolCallID})
}

type oaImageURL struct {
	URL string `json:"url"`
}
type oaContentPart struct {
	Type     string      `json:"type"`
	Text     string      `json:"text,omitempty"`
	ImageURL *oaImageURL `json:"image_url,omitempty"`
	File     *oaFile     `json:"file,omitempty"`
}

type oaFile struct {
	Filename string `json:"filename"`
	FileData string `json:"file_data"`
}

// openAIContent renders ordered content parts as chat-completions parts.
func openAIContent(m Message) []oaContentPart {
	parts := make([]oaContentPart, 0, len(m.Parts))
	for _, p := range m.Parts {
		switch p.Type {
		case ContentPartImage:
			parts = append(parts, oaContentPart{Type: "image_url", ImageURL: &oaImageURL{URL: "data:" + canonMIME(p.MIMEType) + ";base64," + base64.StdEncoding.EncodeToString(p.Image)}})
		case ContentPartImageURL:
			parts = append(parts, oaContentPart{Type: "image_url", ImageURL: &oaImageURL{URL: p.URL}})
		case ContentPartDocument:
			parts = append(parts, oaContentPart{Type: "file", File: &oaFile{Filename: documentName(p), FileData: "data:application/pdf;base64," + base64.StdEncoding.EncodeToString(p.Data)}})
		default:
			parts = append(parts, oaContentPart{Type: "text", Text: p.Text})
		}
	}
	return parts
}

func openAIText(m Message) *string { return &m.Content }

// oaReasoning is OpenRouter's reasoning object. Effort and MaxTokens are
// mutually exclusive.
type oaReasoning struct {
	Enabled   *bool  `json:"enabled,omitempty"`
	Effort    string `json:"effort,omitempty"`
	MaxTokens int    `json:"max_tokens,omitempty"`
}

type oaToolDef struct {
	Type     string          `json:"type"` // "function"
	Function json.RawMessage `json:"function"`
}

type oaToolFn struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
	Strict      bool            `json:"strict,omitempty"`
}

type oaStreamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

type oaRequest struct {
	Model               string            `json:"model"`
	Messages            []oaMessage       `json:"messages"`
	Tools               []oaToolDef       `json:"tools,omitempty"`
	MaxTokens           int               `json:"max_tokens,omitempty"`
	MaxCompletionTokens int               `json:"max_completion_tokens,omitempty"`
	Temperature         *float64          `json:"temperature,omitempty"`
	TopP                *float64          `json:"top_p,omitempty"`
	Stop                []string          `json:"stop,omitempty"`
	Stream              bool              `json:"stream,omitempty"`
	StreamOptions       *oaStreamOptions  `json:"stream_options,omitempty"`
	ReasoningEffort     string            `json:"reasoning_effort,omitempty"`
	IncludeReasoning    *bool             `json:"include_reasoning,omitempty"`
	Reasoning           *oaReasoning      `json:"reasoning,omitempty"`
	Thinking            *oaThinking       `json:"thinking,omitempty"`
	ToolChoice          any               `json:"tool_choice,omitempty"`
	ParallelToolCalls   *bool             `json:"parallel_tool_calls,omitempty"`
	ResponseFormat      *oaResponseFormat `json:"response_format,omitempty"`
	Seed                *int              `json:"seed,omitempty"`
}

// buildOpenAIRequest renders the canonical request in OpenAI format.
func buildOpenAIRequest(cfg ProviderConfig, req *ChatRequest, model string, stream, includeStreamOptions bool) oaRequest {
	q := cfg.Quirks
	out := oaRequest{
		Model:             model,
		Stop:              req.Stop,
		Stream:            stream,
		ToolChoice:        openAIToolChoice(req.ToolChoice),
		ParallelToolCalls: parallelToolCalls(req),
		ResponseFormat:    openAIResponseFormat(req.ResponseFormat),
		Seed:              req.Seed,
	}
	// OpenAI o-series/gpt-5 models reject max_tokens in favor of
	// max_completion_tokens, and some providers deprecated it; everyone else
	// keeps the classic parameter.
	if q.MaxCompletionTokens || modelUsesCompletionTokens(model) {
		out.MaxCompletionTokens = req.MaxTokens
	} else {
		out.MaxTokens = req.MaxTokens
	}

	// One OpenAI system message per SystemBlock and per in-band system
	// role. Concatenating would collapse prompt-tiering (stable base +
	// volatile memory) and bust prefix cache on every memory refresh.
	msgs := make([]oaMessage, 0, len(req.Messages)+len(req.System)+1)
	appendSystem := func(text string) {
		if t := strings.TrimRight(text, "\n"); t != "" {
			s := t
			msgs = append(msgs, oaMessage{Role: "system", Content: &s})
		}
	}
	for _, b := range req.System {
		appendSystem(b.Text)
	}
	for _, m := range req.Messages {
		if m.Role == RoleSystem {
			appendSystem(m.Content)
		}
	}
	var toolImages []ContentPart // pending images from the current run of tool results
	for i, m := range req.Messages {
		switch m.Role {
		case RoleSystem:
			// already folded into the system message
			continue
		case RoleTool:
			// Chat-completions tool messages carry text only: the text parts
			// stay on the tool message and images ride a user message right
			// after the run of tool results. IsError has no wire field here.
			c := partsText(m)
			if c == "" && len(m.Parts) > 0 {
				c = "(image result attached below)" // some providers reject empty tool content
			}
			msgs = append(msgs, oaMessage{Role: "tool", Content: &c, ToolCallID: m.ToolCallID})
			if imgs := imageLikeParts(m); len(imgs) > 0 {
				toolImages = append(toolImages, TextPart("Images returned by tool call "+m.ToolCallID+":"))
				toolImages = append(toolImages, imgs...)
			}
			if i+1 < len(req.Messages) && req.Messages[i+1].Role == RoleTool {
				continue
			}
			if len(toolImages) > 0 {
				msgs = append(msgs, oaMessage{Role: "user", ContentParts: openAIContent(Message{Parts: toolImages})})
				toolImages = nil
			}
		case RoleAssistant:
			om := oaMessage{Role: "assistant", Content: openAIText(m)} // Parts are user/tool only
			// DeepSeek thinking mode requires the reasoning_content key on every
			// replayed assistant turn once the request carries tools — including
			// turns where the provider returned no reasoning of its own. Omitting
			// the key there is a 400 that poisons every later request in the tool
			// loop, so the empty echo is deliberate.
			//
			// Scope: this follows the quirk, so it applies to every assistant turn
			// of a chat-completions request that carries tools on a flagged
			// provider — including turns that made no tool call themselves, and
			// not to zai/GLM, where no documentation confirms the same requirement.
			// (A request diverted to /responses never reaches this builder: that
			// format replays reasoning as an encrypted item instead.) Whether
			// DeepSeek accepts a present-but-empty value is measured by
			// TestE2EDeepSeekEmptyReasoningEcho, not assumed here.
			switch {
			case q.ReasoningObject && len(m.ReasoningDetails) > 0:
				// The typed array supersedes the plain text it contains.
				om.ReasoningDetails = m.ReasoningDetails
			case m.ReasoningContent != "" || (q.EchoReasoningWithTools && len(req.Tools) > 0):
				rc := m.ReasoningContent
				om.ReasoningContent = &rc
			}
			for _, tc := range m.ToolCalls {
				om.ToolCalls = append(om.ToolCalls, oaToolCall{
					ID:   tc.ID,
					Type: "function",
					Function: oaFunction{
						Name:      tc.Name,
						Arguments: tc.Arguments,
					},
				})
			}
			msgs = append(msgs, om)
		default: // user
			om := oaMessage{Role: "user"}
			if len(m.Parts) == 0 {
				om.Content = openAIText(m)
			} else {
				om.ContentParts = openAIContent(m)
			}
			msgs = append(msgs, om)
		}
	}
	out.Messages = msgs

	for _, t := range req.Tools {
		fn, _ := json.Marshal(oaToolFn{Name: t.Name, Description: t.Description, Parameters: t.schema(), Strict: t.Strict})
		out.Tools = append(out.Tools, oaToolDef{Type: "function", Function: fn})
	}

	fixedSampling := modelForbidsTemperature(model) || hasModelPrefix(model, q.FixedSampling)
	// Temperature: 0 → omit (provider default); negative → explicit 0.
	// Models that only accept the default temperature never get the field.
	if req.Temperature != 0 && !fixedSampling {
		t := req.Temperature
		if t < 0 {
			t = 0
		}
		out.Temperature = &t
	}
	if req.TopP != 0 && !fixedSampling {
		p := req.TopP
		if p < 0 {
			p = 0
		}
		out.TopP = &p
	}

	if stream && includeStreamOptions {
		out.StreamOptions = &oaStreamOptions{IncludeUsage: true}
	}

	levels := q.effortLevels(model)
	switch {
	case q.ReasoningObject:
		out.Reasoning = openRouterReasoning(req)
	case levels != nil:
		// The model always thinks and takes reasoning_effort alone (Kimi K3).
		out.ReasoningEffort = effortWithin(req.Thinking, levels)
	case q.thinkingObjectModel(model):
		// Anthropic-style thinking object (DeepSeek, GLM, Kimi K2.x).
		switch req.Thinking {
		case "enabled":
			out.Thinking = &oaThinking{Type: "enabled"}
		case "disabled":
			if q.forceThinkingModel(model) {
				// GLM-5.3+ rejects disabled outright; the documented
				// migration is enabled + reasoning_effort low.
				out.Thinking = &oaThinking{Type: "enabled"}
				if q.ReasoningEffort {
					out.ReasoningEffort = "low"
				}
			} else {
				out.Thinking = &oaThinking{Type: "disabled"}
			}
		case "low", "medium", "high", "xhigh", "max":
			out.Thinking = &oaThinking{Type: "enabled"}
			if q.ReasoningEffort {
				out.ReasoningEffort = effortWithin(req.Thinking, lowHighMax)
			}
		}
	case q.ReasoningEffort:
		switch req.Thinking {
		case "enabled":
			out.ReasoningEffort = "medium"
		case "low", "medium", "high", "xhigh":
			out.ReasoningEffort = req.Thinking
		case "max":
			// "max" means "as much as this format portably takes": "high" is
			// the top level every reasoning model accepts. "xhigh" is an
			// explicit request for the newer level and goes out as is.
			out.ReasoningEffort = "high"
		case "disabled":
			// GPT-5.6 defaults to medium when the field is omitted, which
			// 400s when function tools are present. Pin none so "disabled"
			// is actually off on Chat Completions.
			if chatCompletionsRejectsReasoningWithTools(model) {
				out.ReasoningEffort = "none"
			}
			// "" → omit (provider default)
		}
	default:
		// Provider accepts neither field (older Kimi models, plain gateways).
	}
	if q.IncludeReasoning && !q.ReasoningObject {
		// Gateway reasoning opt-in (OpenRouter legacy form of `reasoning: {}`).
		// Pointer so the key is absent entirely without the quirk.
		yes := true
		out.IncludeReasoning = &yes
	}

	return out
}

// openRouterReasoning renders Thinking / ThinkingBudget as OpenRouter's
// reasoning object; nil leaves the model's default.
func openRouterReasoning(req *ChatRequest) *oaReasoning {
	switch {
	case req.Thinking == "disabled":
		// Models that must reason answer 400, naming the constraint.
		return &oaReasoning{Effort: "none"}
	case req.ThinkingBudget > 0:
		return &oaReasoning{MaxTokens: req.ThinkingBudget}
	case req.Thinking == "enabled":
		on := true
		return &oaReasoning{Enabled: &on}
	case req.Thinking != "":
		return &oaReasoning{Effort: req.Thinking}
	}
	return nil
}

// reasoningEffortNonePatched returns a copy of the request with
// reasoning_effort pinned to "none" (learn-once: the provider rejected
// reasoning_effort combined with function tools).
func reasoningEffortNonePatched(r oaRequest) oaRequest {
	r.ReasoningEffort = "none"
	if r.Thinking != nil {
		r.Thinking = nil // effort and thinking object never combine here
	}
	return r
}

// ── response ─────────────────────────────────────────────────────────────

type oaRespToolCall struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string     `json:"name"`
		Arguments oaFlexArgs `json:"arguments"`
	} `json:"function"`
}

// oaFlexArgs decodes function-call arguments tolerantly. The contract is a
// JSON string holding the arguments object, but some gateways send the
// object itself: its JSON text is kept as is. Null decodes to "" (absent).
// Any other value (array, number, bool) is kept as its JSON text too rather
// than replaced: the caller's handler then rejects it, instead of a tool
// silently running with invented empty input.
type oaFlexArgs string

func (a *oaFlexArgs) UnmarshalJSON(b []byte) error {
	switch {
	case len(b) > 0 && b[0] == '"':
		return (*oaFlexString)(a).UnmarshalJSON(b)
	case string(b) == "null":
		*a = ""
	default:
		*a = oaFlexArgs(b)
	}
	return nil
}

// oaFlexContent decodes assistant content tolerantly: a string (the
// contract), or an array of typed chunks as Mistral and some gateways send
// it — text chunks concatenate into Text, thinking chunks into Reasoning.
// Null and unknown shapes or chunk types are skipped, never fatal: a shape
// quirk must not discard a generation that was already produced.
type oaFlexContent struct {
	Text      string
	Reasoning string
}

// oaContentChunk is one element of array-shaped content. Thinking is a
// string or a nested chunk array ({"type":"thinking","thinking":[{"type":
// "text","text":…}]}).
type oaContentChunk struct {
	Type     string          `json:"type"`
	Text     string          `json:"text"`
	Thinking json.RawMessage `json:"thinking"`
}

func (c *oaFlexContent) UnmarshalJSON(b []byte) error {
	*c = oaFlexContent{}
	switch {
	case len(b) > 0 && b[0] == '"':
		return json.Unmarshal(b, &c.Text)
	case len(b) > 0 && b[0] == '[':
		var text, reasoning strings.Builder
		foldContentChunks(b, &text, &reasoning)
		c.Text, c.Reasoning = text.String(), reasoning.String()
	}
	return nil
}

// foldContentChunks appends the text of a chunk array to text and the text
// of its thinking chunks to reasoning. Undecodable chunks contribute nothing.
//
// reasoning is nil for the chunks nested inside a thinking chunk: only their
// text is reasoning prose, and a thinking chunk found there is skipped
// rather than descended into. Nesting therefore stops at one level and the
// fold stays linear in the size of the content, whatever a body nests.
func foldContentChunks(raw []byte, text, reasoning *strings.Builder) {
	var chunks []json.RawMessage
	_ = json.Unmarshal(raw, &chunks) // raw is an already-validated JSON array
	for _, rc := range chunks {
		var ch oaContentChunk
		if json.Unmarshal(rc, &ch) != nil {
			continue
		}
		switch ch.Type {
		case "text", "output_text":
			text.WriteString(ch.Text)
		case "thinking":
			if reasoning == nil {
				continue
			}
			switch t := bytes.TrimSpace(ch.Thinking); {
			case len(t) > 0 && t[0] == '"':
				var s string
				if json.Unmarshal(t, &s) == nil {
					reasoning.WriteString(s)
				}
			case len(t) > 0 && t[0] == '[':
				foldContentChunks(t, reasoning, nil)
			}
		}
	}
}

// oaInt decodes a token count tolerantly: an integer (the contract), a
// float or a numeric string as some gateways send it. Anything else —
// including negative and out-of-range values — decodes to 0 (unknown).
type oaInt int

func (n *oaInt) UnmarshalJSON(b []byte) error {
	*n = 0
	s := string(b)
	if len(s) >= 2 && s[0] == '"' {
		s = s[1 : len(s)-1]
	}
	if v, err := strconv.Atoi(s); err == nil {
		if v > 0 {
			*n = oaInt(v)
		}
		return nil
	}
	if f, err := strconv.ParseFloat(s, 64); err == nil && f > 0 && f <= math.MaxInt32 {
		*n = oaInt(f)
	}
	return nil
}

// oaFlexString decodes a JSON string tolerantly. Gateways in the wild send
// the reasoning fields as non-string JSON values (e.g. OpenRouter reasoning
// objects); a non-string value is skipped (decodes to "") instead of failing
// the whole response parse. Null decodes to "" as well.
type oaFlexString string

func (s *oaFlexString) UnmarshalJSON(b []byte) error {
	if len(b) > 0 && b[0] == '"' {
		var v string
		if err := json.Unmarshal(b, &v); err != nil {
			return err
		}
		*s = oaFlexString(v)
		return nil
	}
	*s = "" // null, object, array, number, bool: skipped
	return nil
}

type oaRespMessage struct {
	Role             string             `json:"role"`
	Content          oaFlexContent      `json:"content"`
	Refusal          oaFlexString       `json:"refusal"`
	ReasoningContent oaFlexString       `json:"reasoning_content"`
	Reasoning        oaFlexString       `json:"reasoning"`
	ReasoningDetails oaReasoningDetails `json:"reasoning_details"`
	ToolCalls        []oaRespToolCall   `json:"tool_calls"`
}

// foldReasoning reconciles the documented OpenAI-format reasoning response
// shapes into one string: reasoning_content (LiteLLM standardized) wins, then
// the reasoning string alias, then the reasoning_details fold in array order
// (reasoning.text → text, reasoning.summary → summary; the others have no
// prose and are only replayed),
// then typed thinking chunks inside array-shaped content (Mistral).
func foldReasoning(content, reasoning string, details []oaReasoningDetail, chunks string) string {
	if content != "" {
		return content
	}
	if reasoning != "" {
		return reasoning
	}
	var b strings.Builder
	for _, d := range details {
		part := string(d.Text)
		if part == "" {
			part = string(d.Summary)
		}
		if part == "" {
			continue
		}
		if b.Len() > 0 {
			b.WriteString("\n")
		}
		b.WriteString(part)
	}
	if b.Len() > 0 {
		return b.String()
	}
	return chunks
}

type oaRespChoice struct {
	Message      oaRespMessage `json:"message"`
	FinishReason string        `json:"finish_reason"`
	Error        *oaErrorBody  `json:"error"`
}

type oaUsageDetails struct {
	ReasoningTokens int `json:"reasoning_tokens"`
}

type oaPromptDetails struct {
	CachedTokens     int `json:"cached_tokens"`
	CacheWriteTokens int `json:"cache_write_tokens"`
}

type oaRespUsage struct {
	PromptTokens            int              `json:"prompt_tokens"`
	CompletionTokens        int              `json:"completion_tokens"`
	CompletionTokensDetails oaUsageDetails   `json:"completion_tokens_details"`
	CacheCreationTokens     int              `json:"cache_creation_input_tokens"`
	CacheReadTokens         int              `json:"cache_read_input_tokens"`
	PromptTokensDetails     *oaPromptDetails `json:"prompt_tokens_details"`
	PromptCacheHitTokens    int              `json:"prompt_cache_hit_tokens"`
	PromptCacheMissTokens   int              `json:"prompt_cache_miss_tokens"`
	TopCachedTokens         int              `json:"cached_tokens"` // Moonshot/Kimi: top-level, subset of prompt_tokens
}

// UnmarshalJSON decodes usage tolerantly (see oaInt): a malformed usage
// object yields zero counts instead of failing the response it rides on.
func (u *oaRespUsage) UnmarshalJSON(b []byte) error {
	type details struct {
		ReasoningTokens  oaInt `json:"reasoning_tokens"`
		CachedTokens     oaInt `json:"cached_tokens"`
		CacheWriteTokens oaInt `json:"cache_write_tokens"`
	}
	var w struct {
		PromptTokens            oaInt           `json:"prompt_tokens"`
		CompletionTokens        oaInt           `json:"completion_tokens"`
		CompletionTokensDetails json.RawMessage `json:"completion_tokens_details"`
		CacheCreationTokens     oaInt           `json:"cache_creation_input_tokens"`
		CacheReadTokens         oaInt           `json:"cache_read_input_tokens"`
		PromptTokensDetails     json.RawMessage `json:"prompt_tokens_details"`
		PromptCacheHitTokens    oaInt           `json:"prompt_cache_hit_tokens"`
		PromptCacheMissTokens   oaInt           `json:"prompt_cache_miss_tokens"`
		TopCachedTokens         oaInt           `json:"cached_tokens"`
	}
	*u = oaRespUsage{}
	if json.Unmarshal(b, &w) != nil {
		return nil
	}
	*u = oaRespUsage{
		PromptTokens:          int(w.PromptTokens),
		CompletionTokens:      int(w.CompletionTokens),
		CacheCreationTokens:   int(w.CacheCreationTokens),
		CacheReadTokens:       int(w.CacheReadTokens),
		PromptCacheHitTokens:  int(w.PromptCacheHitTokens),
		PromptCacheMissTokens: int(w.PromptCacheMissTokens),
		TopCachedTokens:       int(w.TopCachedTokens),
	}
	var d details
	if json.Unmarshal(w.CompletionTokensDetails, &d) == nil {
		u.CompletionTokensDetails.ReasoningTokens = int(d.ReasoningTokens)
	}
	// A details object (not null, not another shape) means caching was
	// reported, even at zero.
	if t := bytes.TrimSpace(w.PromptTokensDetails); len(t) > 0 && t[0] == '{' {
		d = details{}
		if json.Unmarshal(t, &d) == nil {
			u.PromptTokensDetails = &oaPromptDetails{CachedTokens: int(d.CachedTokens), CacheWriteTokens: int(d.CacheWriteTokens)}
		}
	}
	return nil
}

// usageFromOpenAI maps a chat-completions usage object onto canonical
// Usage with odek applyUsage exclusive normalization: OpenAI
// cached_tokens and DeepSeek hit/miss are subsets of prompt_tokens and
// are subtracted so PromptTokens is uncached-only; Anthropic-named
// cache fields are exclusive and are not subtracted. Guards keep
// hostile payloads from driving PromptTokens negative.
func usageFromOpenAI(u *oaRespUsage) Usage {
	if u == nil {
		return Usage{}
	}
	out := Usage{
		PromptTokens:        u.PromptTokens,
		CompletionTokens:    u.CompletionTokens,
		ReasoningTokens:     u.CompletionTokensDetails.ReasoningTokens,
		CacheCreationTokens: u.CacheCreationTokens,
		CacheReadTokens:     u.CacheReadTokens,
	}
	if u.PromptTokensDetails != nil {
		out.CachedTokens = u.PromptTokensDetails.CachedTokens
		out.CacheReported = true
	}
	if u.CacheCreationTokens > 0 || u.CacheReadTokens > 0 {
		out.CacheReported = true
	}
	switch {
	case u.PromptCacheHitTokens > 0 || u.PromptCacheMissTokens > 0:
		// DeepSeek native fields (authoritative when present; DeepSeek may
		// echo the hit count as cached_tokens too). A hit is prompt content
		// read from cache; a miss is ordinary uncached input and stays in
		// PromptTokens. Guarded so hostile payloads never go negative.
		out.CacheReported = true
		if hit := u.PromptCacheHitTokens; hit <= out.PromptTokens {
			out.PromptTokens -= hit
			out.CacheReadTokens += hit
		}
	case u.CacheReadTokens > 0:
		// Anthropic-named field from a gateway, already in CacheReadTokens.
		// When the OpenAI-shaped cached_tokens rides along, prompt_tokens
		// follows OpenAI (inclusive) semantics and both fields describe the
		// same read: subtract it from the prompt once, never add it twice.
		if d := u.PromptTokensDetails; d != nil && d.CachedTokens > 0 && d.CachedTokens <= out.PromptTokens {
			out.PromptTokens -= d.CachedTokens
		}
	case u.PromptTokensDetails != nil && u.PromptTokensDetails.CachedTokens > 0 &&
		u.PromptTokensDetails.CachedTokens <= out.PromptTokens:
		out.PromptTokens -= u.PromptTokensDetails.CachedTokens
		out.CacheReadTokens += u.PromptTokensDetails.CachedTokens
	case u.TopCachedTokens > 0 && u.TopCachedTokens <= out.PromptTokens:
		// Moonshot/Kimi report the cached subset top-level.
		out.CacheReported = true
		out.CachedTokens = u.TopCachedTokens
		out.PromptTokens -= u.TopCachedTokens
		out.CacheReadTokens += u.TopCachedTokens
	}
	// OpenRouter and Kimi also report the written subset of prompt_tokens.
	if d := u.PromptTokensDetails; d != nil && d.CacheWriteTokens > 0 && d.CacheWriteTokens <= out.PromptTokens {
		out.PromptTokens -= d.CacheWriteTokens
		if out.CacheCreationTokens == 0 {
			out.CacheCreationTokens = d.CacheWriteTokens
		}
	}
	return out
}

type oaResponse struct {
	ID      string         `json:"id"`
	Model   string         `json:"model"`
	Choices []oaRespChoice `json:"choices"`
	Usage   *oaRespUsage   `json:"usage"`
	Error   *oaErrorBody   `json:"error"`
}

type oaErrorBody struct {
	Message oaFlexString `json:"message"`
	Type    oaFlexString `json:"type"`
	Code    any          `json:"code"`
	// bare marks an "error" that was a JSON string rather than an object
	// (Message holds it): only an error when nothing else was returned.
	bare bool
}

// isErrorEnvelope reports whether a 2xx body is a JSON object that carries a
// provider error, whatever its Content-Type says.
func isErrorEnvelope(body []byte) bool {
	if b := bytes.TrimSpace(body); len(b) == 0 || b[0] != '{' {
		return false
	}
	var env struct {
		Error *oaErrorBody `json:"error"`
	}
	return json.Unmarshal(body, &env) == nil && env.Error != nil && env.Error.Code != float64(0) &&
		(env.Error.Message != "" || env.Error.Type != "" || env.Error.Code != nil)
}

// UnmarshalJSON tolerates a non-object "error" value: "", false, 0 and null
// are not provider errors and must not fail an otherwise-good response; a
// non-empty string is kept as the message.
func (e *oaErrorBody) UnmarshalJSON(b []byte) error {
	*e = oaErrorBody{}
	b = bytes.TrimSpace(b)
	switch {
	case len(b) > 0 && b[0] == '{':
		type plain oaErrorBody
		return json.Unmarshal(b, (*plain)(e))
	case len(b) > 0 && b[0] == '"':
		e.bare = true
		return e.Message.UnmarshalJSON(b)
	}
	return nil
}

// mapOpenAIFinishReason maps OpenAI finish_reason to canonical values.
func mapOpenAIFinishReason(s string) string {
	switch s {
	case "stop":
		return FinishStop
	case "length", "model_context_window_exceeded": // the latter: Z.ai, as Anthropic
		return FinishLength
	case "tool_calls", "function_call":
		return FinishToolCalls
	case "content_filter", "sensitive": // the latter: Z.ai
		return FinishContentFilter
	case "":
		return ""
	default:
		// Non-canonical reasons never leak into the public vocabulary.
		return ""
	}
}

// oaFailedFinish lists the finish reasons that report a provider failure, not
// an end: Z.ai network_error, DeepSeek insufficient_system_resource and
// OpenRouter error. What was generated before is incomplete.
var oaFailedFinish = map[string]bool{
	"network_error": true, "insufficient_system_resource": true, "error": true,
}

// failedFinish is the error for such a finish reason, nil for any other.
// detail is the choice's own error object (OpenRouter), which says why.
func failedFinish(reason string, detail *oaErrorBody) error {
	if !oaFailedFinish[reason] {
		return nil
	}
	if detail != nil && detail.Message != "" {
		return fmt.Errorf("%w: finish_reason %s: %s", errGenerationFailed, reason, detail.Message)
	}
	return fmt.Errorf("%w: finish_reason %s", errGenerationFailed, reason)
}

// parseOpenAIResponse parses a buffered chat-completions response body.
func parseOpenAIResponse(body []byte) (*ChatResult, error) {
	var r oaResponse
	if err := json.Unmarshal(body, &r); err != nil {
		return nil, fmt.Errorf("llm: parse response: %w", err)
	}
	if r.Error != nil && r.Error.Message != "" && (!r.Error.bare || len(r.Choices) == 0) {
		return nil, fmt.Errorf("llm: provider error: %s", r.Error.Message)
	}
	if len(r.Choices) == 0 {
		return nil, fmt.Errorf("llm: response has no choices")
	}
	ch := r.Choices[0]
	res := &ChatResult{
		Content:          ch.Message.Content.Text,
		ReasoningContent: foldReasoning(string(ch.Message.ReasoningContent), string(ch.Message.Reasoning), ch.Message.ReasoningDetails.prose, ch.Message.Content.Reasoning),
		ReasoningDetails: ch.Message.ReasoningDetails.replay(),
		FinishReason:     mapOpenAIFinishReason(ch.FinishReason),
		Refusal:          string(ch.Message.Refusal),
		Meta:             ResponseMeta{ID: r.ID, Model: r.Model, StopReason: ch.FinishReason},
	}
	for _, tc := range ch.Message.ToolCalls {
		args := string(tc.Function.Arguments)
		if args == "" {
			args = "{}"
		}
		res.ToolCalls = append(res.ToolCalls, ToolCall{
			ID:        tc.ID,
			Name:      tc.Function.Name,
			Arguments: args,
		})
	}
	// Named tool_choice (and many gateways) report "stop" for a tool turn.
	if res.FinishReason == FinishStop && len(res.ToolCalls) > 0 {
		res.FinishReason = FinishToolCalls
	}
	res.FinishReason = refusalFinish(res.FinishReason, res.Refusal)
	if r.Usage != nil {
		res.Usage = usageFromOpenAI(r.Usage)
	}
	return res, failedFinish(ch.FinishReason, ch.Error)
}

// ── streaming ────────────────────────────────────────────────────────────

type oaStreamDelta struct {
	Content          oaFlexContent      `json:"content"`
	Refusal          oaFlexString       `json:"refusal"`
	ReasoningContent oaFlexString       `json:"reasoning_content"`
	Reasoning        oaFlexString       `json:"reasoning"`
	ReasoningDetails oaReasoningDetails `json:"reasoning_details"`
	ToolCalls        []oaStreamToolCall `json:"tool_calls"`
}

type oaStreamToolCall struct {
	Index    *int   `json:"index"` // OpenAI sends it; default 0 when absent
	ID       string `json:"id"`
	Function struct {
		Name      string     `json:"name"`
		Arguments oaFlexArgs `json:"arguments"`
	} `json:"function"`
}

type oaStreamChoice struct {
	Delta        oaStreamDelta `json:"delta"`
	FinishReason string        `json:"finish_reason"`
	Error        *oaErrorBody  `json:"error"`
}

type oaStreamChunk struct {
	ID      string           `json:"id"`
	Model   string           `json:"model"`
	Choices []oaStreamChoice `json:"choices"`
	Usage   *oaRespUsage     `json:"usage"`
	Error   json.RawMessage  `json:"error"` // see streamErrorMessage
}

// mapOpenAIStreamEvent folds one SSE data payload into the accumulator and
// returns the canonical deltas to emit. done reports a terminal event.
func mapOpenAIStreamEvent(data []byte, acc *streamAccum) (deltas []Delta, done bool, err error) {
	var c oaStreamChunk
	if err := json.Unmarshal(data, &c); err != nil {
		return nil, false, fmt.Errorf("llm: parse stream chunk: %w", err)
	}
	if msg, ok := streamErrorMessage(c.Error); ok {
		return nil, false, fmt.Errorf("llm: provider error: %s", msg)
	}
	acc.noteMeta(c.ID, c.Model)
	if c.Usage != nil {
		acc.usage = usageFromOpenAI(c.Usage)
	}
	for _, ch := range c.Choices {
		d := ch.Delta
		acc.addReasoningDetails(&d.ReasoningDetails)
		if r := foldReasoning(string(d.ReasoningContent), string(d.Reasoning), d.ReasoningDetails.prose, d.Content.Reasoning); r != "" {
			acc.reasoning.WriteString(r)
			deltas = append(deltas, Delta{Kind: DeltaReasoning, Text: r})
		}
		if text := d.Content.Text; text != "" {
			acc.content.WriteString(text)
			deltas = append(deltas, Delta{Kind: DeltaContent, Text: text})
		}
		if refusal := string(d.Refusal); refusal != "" {
			acc.refusal.WriteString(refusal)
			deltas = append(deltas, Delta{Kind: DeltaRefusal, Text: refusal})
		}
		for _, tc := range d.ToolCalls {
			idx := acc.openAIToolKey(tc.Index, tc.ID)
			call := acc.call(idx)
			if tc.ID != "" {
				call.id = tc.ID
			}
			if tc.Function.Name != "" {
				call.name = tc.Function.Name
			}
			args := string(tc.Function.Arguments)
			call.args.WriteString(args)
			deltas = append(deltas, Delta{Kind: DeltaToolArgs, Text: args, ToolIndex: call.pos, ToolID: call.id, ToolName: call.name})
		}
		if ch.FinishReason != "" && acc.failed == nil { // a failure is final
			acc.stopReason = ch.FinishReason
			// Not returned here: this chunk's deltas and a later usage chunk
			// still count.
			acc.failed = failedFinish(ch.FinishReason, ch.Error)
			acc.finishReason = mapOpenAIFinishReason(ch.FinishReason)
			if acc.finishReason == FinishStop && len(acc.calls) > 0 {
				acc.finishReason = FinishToolCalls
			}
			acc.sawFinish = true
		}
	}
	return deltas, false, nil
}
