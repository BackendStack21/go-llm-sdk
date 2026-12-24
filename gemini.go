package llm

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"math"
	neturl "net/url"
	"strings"
)

// Google Gemini generateContent format. Canonical requests translate to
// contents/parts with systemInstruction, functionDeclarations, and
// generationConfig.thinkingConfig; the model rides the URL path, not the
// body. Calls keep the id Gemini reports (Gemini 3); for models that report
// none the SDK synthesizes call_<n>, which never goes back on the wire.

// ── request ──────────────────────────────────────────────────────────────

type gmFnCall struct {
	ID   string          `json:"id,omitempty"`
	Name string          `json:"name"`
	Args json.RawMessage `json:"args,omitempty"`
}

type gmFnResp struct {
	ID       string          `json:"id,omitempty"`
	Name     string          `json:"name"`
	Response json.RawMessage `json:"response"`
}

type gmPart struct {
	Text             string    `json:"text,omitempty"`
	InlineData       *gmBlob   `json:"inlineData,omitempty"`
	FileData         *gmFile   `json:"fileData,omitempty"`
	Thought          bool      `json:"thought,omitempty"`
	FunctionCall     *gmFnCall `json:"functionCall,omitempty"`
	FunctionResponse *gmFnResp `json:"functionResponse,omitempty"`
	ThoughtSignature string    `json:"thoughtSignature,omitempty"`
}
type gmFile struct {
	FileURI  string `json:"fileUri"`
	MIMEType string `json:"mimeType"`
}
type gmBlob struct {
	MIMEType string `json:"mimeType"`
	Data     string `json:"data"`
}

type gmContent struct {
	Role  string   `json:"role,omitempty"` // "user" | "model"
	Parts []gmPart `json:"parts"`
}

type gmFnDecl struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parametersJsonSchema,omitempty"` // JSON Schema, not the restricted OpenAPI `parameters`
}

type gmToolGroup struct {
	FunctionDeclarations []gmFnDecl `json:"functionDeclarations"`
}

type gmThinkCfg struct {
	ThinkingBudget  int  `json:"thinkingBudget"` // 0 = off, -1 = dynamic
	IncludeThoughts bool `json:"includeThoughts,omitempty"`
}

type gmGenCfg struct {
	MaxOutputTokens    int             `json:"maxOutputTokens,omitempty"`
	Temperature        *float64        `json:"temperature,omitempty"`
	TopP               *float64        `json:"topP,omitempty"`
	TopK               *int            `json:"topK,omitempty"`
	StopSequences      []string        `json:"stopSequences,omitempty"`
	ThinkingConfig     *gmThinkCfg     `json:"thinkingConfig,omitempty"`
	Seed               *int            `json:"seed,omitempty"`
	ResponseMimeType   string          `json:"responseMimeType,omitempty"`
	ResponseJSONSchema json.RawMessage `json:"responseJsonSchema,omitempty"`
}

type gmRequest struct {
	SystemInstruction *gmContent    `json:"systemInstruction,omitempty"`
	Contents          []gmContent   `json:"contents"`
	Tools             []gmToolGroup `json:"tools,omitempty"`
	ToolConfig        *gmToolConfig `json:"toolConfig,omitempty"`
	GenerationConfig  *gmGenCfg     `json:"generationConfig,omitempty"`
}

// geminiThinkingConfig maps canonical thinking to thinkingConfig.
// Budgets: low 1024, medium 8192, high 24576; -1 = dynamic (provider-decided).
func geminiThinkingConfig(level string, explicit int) *gmThinkCfg {
	var budget int
	switch level {
	case "enabled":
		budget = -1
	case "disabled":
		return &gmThinkCfg{ThinkingBudget: 0}
	case "low":
		budget = 1024
	case "medium":
		budget = 8192
	case "high", "xhigh", "max":
		budget = 24576
	default: // ""
		return nil
	}
	if explicit > 0 {
		budget = explicit
	}
	return &gmThinkCfg{ThinkingBudget: budget, IncludeThoughts: true}
}

// wrapToolResponse ensures functionResponse.response is a JSON object:
// pass through valid object JSON, wrap everything else under "result".
func wrapToolResponse(content string) json.RawMessage {
	t := strings.TrimSpace(content)
	if strings.HasPrefix(t, "{") && json.Valid([]byte(t)) {
		return json.RawMessage(t)
	}
	return json.RawMessage(fmt.Sprintf(`{"result":%s}`, mustJSONString(content)))
}

// wrapToolError renders a failed tool result as {"error": …}, the Gemini
// functionResponse convention for errors.
func wrapToolError(content string) json.RawMessage {
	t := strings.TrimSpace(content)
	if strings.HasPrefix(t, "{") && json.Valid([]byte(t)) {
		return json.RawMessage(`{"error":` + t + `}`)
	}
	return json.RawMessage(fmt.Sprintf(`{"error":%s}`, mustJSONString(content)))
}

func mustJSONString(s string) string {
	b, _ := json.Marshal(s)
	return string(b)
}

// geminiModelPath returns the model as a single safe URL path segment: a
// leading "models/" (as ListModels echoes ids) is stripped and the rest is
// escaped so an id can never rewrite the path or smuggle a query.
func geminiModelPath(model string) string {
	return neturl.PathEscape(strings.TrimPrefix(model, "models/"))
}

// synthesizedCallID reports an id the SDK made up (call_<n>) for a call
// Gemini reported without one.
func synthesizedCallID(id string) bool {
	n, ok := strings.CutPrefix(id, "call_")
	return ok && n != "" && strings.Trim(n, "0123456789") == ""
}

// geminiSigned reports whether an assistant turn carries a thought
// signature, i.e. came from Gemini with its own call ids. Ids from another
// provider or the caller stay off the wire, as Gemini never saw them.
func geminiSigned(m Message) bool {
	if m.ThinkingSignature != "" {
		return true
	}
	for _, tc := range m.ToolCalls {
		if tc.Signature != "" {
			return true
		}
	}
	return false
}

// buildGeminiRequest renders the canonical request in Gemini format.
func buildGeminiRequest(req *ChatRequest, model string, stream bool) ([]byte, error) {
	_ = model // rides the URL path
	_ = stream

	out := gmRequest{}

	// System: canonical blocks + in-band system messages → systemInstruction.
	var sysParts []gmPart
	for _, b := range req.System {
		if b.Text != "" { // an empty part is rejected by Gemini
			sysParts = append(sysParts, gmPart{Text: b.Text})
		}
	}
	for _, m := range req.Messages {
		if m.Role == RoleSystem && m.Content != "" {
			sysParts = append(sysParts, gmPart{Text: m.Content})
		}
	}
	if len(sysParts) > 0 {
		out.SystemInstruction = &gmContent{Parts: sysParts}
	}

	toolNameByID := make(map[string]string)
	providerIDs := make(map[string]bool) // ids Gemini issued and expects back
	for i := 0; i < len(req.Messages); i++ {
		m := req.Messages[i]
		switch m.Role {
		case RoleSystem:
			// folded into systemInstruction
		case RoleUser:
			parts := make([]gmPart, 0, maxInt(1, len(m.Parts)))
			if len(m.Parts) == 0 {
				if m.Content == "" {
					return nil, &ConfigError{Msg: fmt.Sprintf("message %d: user message has no content", i)}
				}
				parts = append(parts, gmPart{Text: m.Content})
			} else {
				for _, p := range m.Parts {
					if p.Type == ContentPartText {
						parts = append(parts, gmPart{Text: p.Text})
						continue
					}
					gp, err := geminiAttachment(p)
					if err != nil {
						return nil, err
					}
					parts = append(parts, gp)
				}
			}
			out.Contents = append(out.Contents, gmContent{Role: "user", Parts: parts})
		case RoleAssistant:
			signed := geminiSigned(m)
			for _, tc := range m.ToolCalls {
				if tc.ID != "" {
					toolNameByID[tc.ID] = tc.Name
					providerIDs[tc.ID] = signed && !synthesizedCallID(tc.ID)
				}
			}
			// Thought signatures are replayed on the part they arrived on:
			// per function call (Gemini 3 rejects a function-call turn
			// without them) and on the text part.
			parts := []gmPart{}
			if m.Content != "" {
				parts = append(parts, gmPart{Text: m.Content, ThoughtSignature: m.ThinkingSignature})
			}
			for j, tc := range m.ToolCalls {
				args, err := toolArgsInput(tc, i, j)
				if err != nil {
					return nil, err
				}
				fc := &gmFnCall{Name: tc.Name, Args: args}
				if providerIDs[tc.ID] {
					fc.ID = tc.ID
				}
				parts = append(parts, gmPart{FunctionCall: fc, ThoughtSignature: tc.Signature})
			}
			if len(parts) == 0 {
				// Gemini rejects empty parts.
				parts = []gmPart{{Text: " ", ThoughtSignature: m.ThinkingSignature}}
			}
			out.Contents = append(out.Contents, gmContent{Role: "model", Parts: parts})
		case RoleTool:
			// Merge the run of consecutive tool messages into one user
			// content with functionResponse parts.
			var parts, images []gmPart
			for ; i < len(req.Messages) && req.Messages[i].Role == RoleTool; i++ {
				tm := req.Messages[i]
				name := tm.ToolName
				if name == "" {
					// Consumers ported from the OpenAI format set only
					// ToolCallID; recover the function name from the
					// assistant tool_call it answers.
					name = toolNameByID[tm.ToolCallID]
				}
				if name == "" {
					return nil, &ConfigError{Msg: "tool result for \"" + tm.ToolCallID + "\" has no ToolName and no matching assistant tool_call"}
				}
				resp := wrapToolResponse(partsText(tm))
				if tm.IsError {
					resp = wrapToolError(partsText(tm))
				}
				fr := &gmFnResp{Name: name, Response: resp}
				if providerIDs[tm.ToolCallID] {
					fr.ID = tm.ToolCallID
				}
				parts = append(parts, gmPart{FunctionResponse: fr})
				// Images from the tool ride the same user turn as inlineData.
				for _, p := range attachmentParts(tm) {
					gp, err := geminiAttachment(p)
					if err != nil {
						return nil, err
					}
					images = append(images, gp)
				}
			}
			parts = append(parts, images...)
			i--
			out.Contents = append(out.Contents, gmContent{Role: "user", Parts: parts})
		}
	}

	if len(req.Tools) > 0 {
		g := gmToolGroup{}
		for _, t := range req.Tools {
			g.FunctionDeclarations = append(g.FunctionDeclarations, gmFnDecl{
				Name: t.Name, Description: t.Description, Parameters: t.Parameters,
			})
		}
		out.Tools = []gmToolGroup{g}
	}

	cfg := gmGenCfg{
		MaxOutputTokens: req.MaxTokens,
		StopSequences:   req.Stop,
	}
	if req.Temperature != 0 {
		t := req.Temperature
		if t < 0 {
			t = 0
		}
		cfg.Temperature = &t
	}
	if req.TopP != 0 {
		p := req.TopP
		if p < 0 {
			p = 0
		}
		cfg.TopP = &p
	}
	if req.TopK > 0 {
		k := req.TopK
		cfg.TopK = &k
	}
	if tc := geminiThinkingConfig(req.Thinking, req.ThinkingBudget); tc != nil {
		cfg.ThinkingConfig = tc
	}
	if req.Seed != nil && (*req.Seed > math.MaxInt32 || *req.Seed < math.MinInt32) {
		return nil, &ConfigError{Msg: "Gemini Seed must fit in 32 bits"}
	}
	cfg.Seed = req.Seed
	if req.ResponseFormat.jsonMode() {
		cfg.ResponseMimeType = "application/json"
		if req.ResponseFormat.Type == ResponseJSONSchema {
			cfg.ResponseJSONSchema = req.ResponseFormat.Schema
		}
	}
	out.ToolConfig = geminiToolConfig(req.ToolChoice)
	if cfg.MaxOutputTokens != 0 || cfg.Temperature != nil || cfg.TopP != nil || cfg.TopK != nil ||
		len(cfg.StopSequences) > 0 || cfg.ThinkingConfig != nil || cfg.Seed != nil ||
		cfg.ResponseMimeType != "" {
		out.GenerationConfig = &cfg
	}
	return json.Marshal(out)
}

// ── response ─────────────────────────────────────────────────────────────

type gmRespPart struct {
	Text             string    `json:"text"`
	Thought          bool      `json:"thought"`
	FunctionCall     *gmFnCall `json:"functionCall"`
	ThoughtSignature string    `json:"thoughtSignature"`
}

type gmCandidate struct {
	Content      gmRespContent `json:"content"`
	FinishReason string        `json:"finishReason"`
}

type gmRespContent struct {
	Role  string       `json:"role"`
	Parts []gmRespPart `json:"parts"`
}

type gmUsage struct {
	PromptTokenCount     int `json:"promptTokenCount"`
	CandidatesTokenCount int `json:"candidatesTokenCount"`
	ThoughtsTokenCount   int `json:"thoughtsTokenCount"`
	// CachedContentTokenCount is a subset of PromptTokenCount; nil when the
	// provider did not report caching.
	CachedContentTokenCount *int `json:"cachedContentTokenCount"`
}

// gmPromptFeedback reports a prompt Gemini blocked before generating (no
// candidates follow).
type gmPromptFeedback struct {
	BlockReason string `json:"blockReason"`
}

type gmResponse struct {
	ResponseID     string            `json:"responseId"`
	ModelVersion   string            `json:"modelVersion"`
	Candidates     []gmCandidate     `json:"candidates"`
	UsageMetadata  gmUsage           `json:"usageMetadata"`
	PromptFeedback *gmPromptFeedback `json:"promptFeedback"`
}

// mapGeminiFinishReason maps finishReason to canonical values.
func mapGeminiFinishReason(s string) string {
	switch s {
	case "STOP":
		return FinishStop
	case "MAX_TOKENS":
		return FinishLength
	case "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII",
		"IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT", "IMAGE_RECITATION":
		return FinishContentFilter
	case "":
		return ""
	default:
		// Provider-specific reasons stay out of the canonical vocabulary.
		return ""
	}
}

// geminiFinish maps finishReason and folds in the tool-call turn: Gemini
// reports STOP for a function-call response, which every other format
// reports as tool_calls.
func geminiFinish(reason string, hasCalls bool) string {
	f := mapGeminiFinishReason(reason)
	if f == FinishStop && hasCalls {
		return FinishToolCalls
	}
	return f
}

// mapGeminiUsage normalizes usageMetadata: cached content is a subset of
// promptTokenCount (moved to CacheReadTokens) and candidatesTokenCount
// excludes thoughts (added, so CompletionTokens includes reasoning as on
// every other format).
func mapGeminiUsage(u gmUsage) Usage {
	out := Usage{
		PromptTokens:     u.PromptTokenCount,
		CompletionTokens: u.CandidatesTokenCount + u.ThoughtsTokenCount,
		ReasoningTokens:  u.ThoughtsTokenCount,
	}
	if c := u.CachedContentTokenCount; c != nil {
		out.CacheReported = true
		out.CachedTokens = *c
		if *c > 0 && *c <= out.PromptTokens {
			out.PromptTokens -= *c
			out.CacheReadTokens = *c
		}
	}
	return out
}

// foldGeminiParts folds response parts into acc, emitting deltas for new
// fragments. Used by both buffered and streaming parsing.
func foldGeminiParts(parts []gmRespPart, acc *streamAccum) []Delta {
	var deltas []Delta
	for _, p := range parts {
		switch {
		case p.FunctionCall != nil:
			idx := len(acc.calls)
			c := acc.call(idx)
			if c.id = p.FunctionCall.ID; c.id == "" {
				c.id = fmt.Sprintf("call_%d", idx)
			}
			c.name = p.FunctionCall.Name
			args := toolArgsJSON(p.FunctionCall.Args)
			c.args.WriteString(args)
			c.sig = p.ThoughtSignature
			deltas = append(deltas, Delta{
				Kind:      DeltaToolArgs,
				Text:      args,
				ToolIndex: idx,
				ToolID:    c.id,
				ToolName:  c.name,
			})
		case p.ThoughtSignature != "" && p.Text == "":
			// Signature-only part (streams often close with one).
			acc.thinkingSignature = p.ThoughtSignature
		case p.Text != "":
			if p.ThoughtSignature != "" {
				acc.thinkingSignature = p.ThoughtSignature
			}
			if p.Thought {
				acc.reasoning.WriteString(p.Text)
				deltas = append(deltas, Delta{Kind: DeltaReasoning, Text: p.Text})
			} else {
				acc.content.WriteString(p.Text)
				deltas = append(deltas, Delta{Kind: DeltaContent, Text: p.Text})
			}
		}
	}
	return deltas
}

// parseGeminiResponse parses a buffered generateContent response body.
func parseGeminiResponse(body []byte) (*ChatResult, error) {
	var r gmResponse
	if err := json.Unmarshal(body, &r); err != nil {
		return nil, fmt.Errorf("llm: parse response: %w", err)
	}
	if len(r.Candidates) == 0 {
		if r.PromptFeedback != nil && r.PromptFeedback.BlockReason != "" {
			// A blocked prompt is a completed, filtered turn.
			return &ChatResult{FinishReason: FinishContentFilter, Usage: mapGeminiUsage(r.UsageMetadata), Meta: ResponseMeta{ID: r.ResponseID, Model: r.ModelVersion, StopReason: r.PromptFeedback.BlockReason}}, nil
		}
		return nil, fmt.Errorf("llm: response has no candidates")
	}
	acc := newStreamAccum()
	c := r.Candidates[0]
	foldGeminiParts(c.Content.Parts, acc)
	acc.noteMeta(r.ResponseID, r.ModelVersion)
	res := acc.result()
	res.FinishReason = geminiFinish(c.FinishReason, len(res.ToolCalls) > 0)
	res.Meta.StopReason = c.FinishReason
	res.Usage = mapGeminiUsage(r.UsageMetadata)
	return res, nil
}

// ── streaming ────────────────────────────────────────────────────────────

type gmStreamChunk struct {
	ResponseID     string            `json:"responseId"`
	ModelVersion   string            `json:"modelVersion"`
	Candidates     []gmCandidate     `json:"candidates"`
	PromptFeedback *gmPromptFeedback `json:"promptFeedback"`
	UsageMetadata  *gmUsage          `json:"usageMetadata"` // nil = chunk carries no usage update
	Error          json.RawMessage   `json:"error"`         // see streamErrorMessage
}

// mapGeminiStreamEvent folds one Gemini SSE chunk into acc. Chunks carry
// full response shapes; usage metadata is cumulative (last wins). There is
// no [DONE] sentinel — the stream simply ends.
func mapGeminiStreamEvent(data []byte, acc *streamAccum) ([]Delta, bool, error) {
	var c gmStreamChunk
	if err := json.Unmarshal(data, &c); err != nil {
		return nil, false, fmt.Errorf("llm: parse stream chunk: %w", err)
	}
	if msg, ok := streamErrorMessage(c.Error); ok {
		return nil, false, fmt.Errorf("llm: provider error: %s", msg)
	}
	acc.noteMeta(c.ResponseID, c.ModelVersion)
	if c.UsageMetadata != nil {
		acc.usage = mapGeminiUsage(*c.UsageMetadata)
	}
	if len(c.Candidates) == 0 {
		if c.PromptFeedback != nil && c.PromptFeedback.BlockReason != "" {
			// Blocked prompt: a completed content_filter turn, not a
			// truncated stream to retry.
			acc.finishReason = FinishContentFilter
			acc.stopReason = c.PromptFeedback.BlockReason
			acc.sawFinish = true
		}
		return nil, false, nil
	}
	cand := c.Candidates[0]
	deltas := foldGeminiParts(cand.Content.Parts, acc)
	if cand.FinishReason != "" {
		acc.stopReason = cand.FinishReason
		acc.finishReason = geminiFinish(cand.FinishReason, len(acc.calls) > 0)
		acc.sawFinish = true
	}
	return deltas, false, nil
}

// ── model discovery ──────────────────────────────────────────────────────

type gmModelEntry struct {
	Name             string   `json:"name"` // "models/<id>"
	DisplayName      string   `json:"displayName"`
	InputTokenLimit  int      `json:"inputTokenLimit"`
	OutputTokenLimit int      `json:"outputTokenLimit"`
	SupportedMethods []string `json:"supportedGenerationMethods"`
}

type gmModelsPage struct {
	Models        []gmModelEntry `json:"models"`
	NextPageToken string         `json:"nextPageToken"`
}

// listModelsGemini pages through GET /v1beta/models. Gemini is the richest
// source: it reports input/output token limits per model.
func listModelsGemini(ctx context.Context, pc *providerClient) ([]Model, error) {
	var out []Model
	pageToken := ""
	for page := 0; page < maxModelPages; page++ {
		url := pc.base + "/v1beta/models?pageSize=100"
		if pageToken != "" {
			url += "&pageToken=" + neturl.QueryEscape(pageToken)
		}
		data, _, err := pc.get(ctx, url)
		if err != nil {
			return nil, err
		}
		var p gmModelsPage
		if err := json.Unmarshal(data, &p); err != nil {
			return nil, terminal(fmt.Errorf("llm: parse models response: %w", err))
		}
		for _, m := range p.Models {
			out = append(out, Model{
				ID:              strings.TrimPrefix(m.Name, "models/"),
				DisplayName:     m.DisplayName,
				ContextWindow:   m.InputTokenLimit,
				MaxOutputTokens: m.OutputTokenLimit,
				Capabilities:    m.SupportedMethods,
			})
		}
		if p.NextPageToken == "" {
			return out, nil
		}
		pageToken = p.NextPageToken
	}
	return nil, fmt.Errorf("%w (%d pages)", ErrModelListTruncated, maxModelPages)
}

// geminiAttachment renders an image, image-URL or document part.
func geminiAttachment(p ContentPart) (gmPart, error) {
	switch p.Type {
	case ContentPartImageURL:
		if p.MIMEType == "" {
			return gmPart{}, &ConfigError{Msg: "Gemini image URL parts require a MIME type (use ImageURLPartMIME or WithMIME)"}
		}
		return gmPart{FileData: &gmFile{FileURI: p.URL, MIMEType: canonMIME(p.MIMEType)}}, nil
	case ContentPartDocument:
		return gmPart{InlineData: &gmBlob{MIMEType: canonMIME(p.MIMEType), Data: base64.StdEncoding.EncodeToString(p.Data)}}, nil
	}
	return gmPart{InlineData: &gmBlob{MIMEType: canonMIME(p.MIMEType), Data: base64.StdEncoding.EncodeToString(p.Image)}}, nil
}
