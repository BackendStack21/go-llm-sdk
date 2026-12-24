package llm

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	neturl "net/url"
	"sort"
	"strings"
	"time"
)

// Anthropic Messages API format. Canonical requests translate to the
// top-level "system" field, content blocks, and tool_use/tool_result blocks;
// responses translate back. Extended thinking maps to the canonical
// Thinking/ThinkingBudget fields.

// ── request ──────────────────────────────────────────────────────────────

type anCacheControl struct {
	Type string `json:"type"` // "ephemeral"
}

type anSysBlock struct {
	Type         string          `json:"type"` // "text"
	Text         string          `json:"text"`
	CacheControl *anCacheControl `json:"cache_control,omitempty"`
}

type anBlock struct {
	Type   string         `json:"type"` // "text" | "tool_use" | "tool_result"
	Text   string         `json:"text,omitempty"`
	Source *anImageSource `json:"source,omitempty"`
	Title  string         `json:"title,omitempty"` // document
	// CacheControl is set on the first block of a user message when
	// Message.Cache is true.
	CacheControl *anCacheControl `json:"cache_control,omitempty"`
	// thinking / redacted_thinking (replayed assistant turns; they go
	// FIRST, in response order, and carry the provider signature or the
	// opaque redacted data)
	Thinking  *string `json:"thinking,omitempty"` // pointer: an empty signed thinking text still sends the key
	Signature string  `json:"signature,omitempty"`
	Data      string  `json:"data,omitempty"`
	// tool_use
	ID    string          `json:"id,omitempty"`
	Name  string          `json:"name,omitempty"`
	Input json.RawMessage `json:"input,omitempty"`
	// tool_result: string content, or text/image blocks
	ToolUseID string `json:"tool_use_id,omitempty"`
	Result    any    `json:"content,omitempty"`
	IsError   bool   `json:"is_error,omitempty"`
}

type anImageSource struct {
	Type      string `json:"type"`
	MediaType string `json:"media_type,omitempty"`
	Data      string `json:"data,omitempty"`
	URL       string `json:"url,omitempty"`
}

type anMessage struct {
	Role    string    `json:"role"` // "user" | "assistant" | "system" (Quirks.AnthropicInlineSystem)
	Content []anBlock `json:"content"`
}

type anTool struct {
	Name         string          `json:"name"`
	Description  string          `json:"description,omitempty"`
	InputSchema  json.RawMessage `json:"input_schema,omitempty"`
	Strict       bool            `json:"strict,omitempty"`
	CacheControl *anCacheControl `json:"cache_control,omitempty"`
}

type anThinking struct {
	Type         string `json:"type"` // "enabled" (budget), "adaptive", or an anthropicOff* value
	BudgetTokens int    `json:"budget_tokens,omitempty"`
	Display      string `json:"display,omitempty"`
}

type anOutputFormat struct {
	Type   string          `json:"type"`
	Schema json.RawMessage `json:"schema"`
}

type anOutputConfig struct {
	Effort string          `json:"effort,omitempty"`
	Format *anOutputFormat `json:"format,omitempty"`
}

type anRequest struct {
	Model        string          `json:"model"`
	MaxTokens    int             `json:"max_tokens"`
	Messages     []anMessage     `json:"messages"`
	System       []anSysBlock    `json:"system,omitempty"`
	Tools        []anTool        `json:"tools,omitempty"`
	Temperature  *float64        `json:"temperature,omitempty"`
	TopP         *float64        `json:"top_p,omitempty"`
	TopK         *int            `json:"top_k,omitempty"`
	Stop         []string        `json:"stop_sequences,omitempty"`
	Stream       bool            `json:"stream,omitempty"`
	Thinking     *anThinking     `json:"thinking,omitempty"`
	ToolChoice   *anToolChoice   `json:"tool_choice,omitempty"`
	OutputConfig *anOutputConfig `json:"output_config,omitempty"`
}

const anthropicDefaultMaxTokens = 8192

// anthropicMinThinkingBudget is Anthropic's minimum budget_tokens.
const anthropicMinThinkingBudget = 1024

// anthropicThinkingOn reports whether a canonical thinking level enables
// thinking ("" and "disabled" do not).
func anthropicThinkingOn(level string) bool {
	switch level {
	case "enabled", "low", "medium", "high", "xhigh", "max":
		return true
	}
	return false
}

// Wire values of thinking.type for Thinking "disabled". Omitting the field
// is not "off" on models that think by default, so the first is sent until a
// model rejects it (see learnThinkingOff).
const (
	anthropicOffDisabled     = "disabled"
	anthropicOffBetweenTools = "between_tools" // Sonnet 5.5's replacement
	anthropicOffOmit         = ""              // the model cannot turn thinking off
)

// anthropicAdaptiveMaxTokens is the max_tokens default under adaptive
// thinking, leaving room for thinking plus the visible answer.
const anthropicAdaptiveMaxTokens = 16384

// anthropicPartBlocks renders ordered content parts as text/image blocks.
func anthropicPartBlocks(parts []ContentPart) []anBlock {
	blocks := make([]anBlock, 0, len(parts))
	for _, p := range parts {
		switch p.Type {
		case ContentPartImage:
			blocks = append(blocks, anBlock{Type: "image", Source: &anImageSource{Type: "base64", MediaType: canonMIME(p.MIMEType), Data: base64.StdEncoding.EncodeToString(p.Image)}})
		case ContentPartImageURL:
			blocks = append(blocks, anBlock{Type: "image", Source: &anImageSource{Type: "url", URL: p.URL}})
		case ContentPartDocument:
			src := &anImageSource{Type: "base64", MediaType: canonMIME(p.MIMEType), Data: base64.StdEncoding.EncodeToString(p.Data)}
			if canonMIME(p.MIMEType) == "text/plain" {
				src = &anImageSource{Type: "text", MediaType: "text/plain", Data: string(p.Data)}
			}
			blocks = append(blocks, anBlock{Type: "document", Source: src, Title: p.Name})
		default:
			blocks = append(blocks, anBlock{Type: "text", Text: p.Text})
		}
	}
	return blocks
}

// anthropicThinkingReplay renders the signed reasoning of a replayed
// assistant turn. ThinkingBlocks (every thinking and redacted_thinking block,
// in response order) supersede the legacy single ReasoningContent +
// ThinkingSignature pair, which is validated here and rendered by the caller.
func anthropicThinkingReplay(m Message, i int) ([]anBlock, error) {
	if len(m.ThinkingBlocks) == 0 {
		if m.ReasoningContent != "" && m.ThinkingSignature == "" {
			return nil, &ConfigError{Msg: fmt.Sprintf("message %d: Anthropic thinking replay requires ThinkingSignature", i)}
		}
		return nil, nil
	}
	blocks := make([]anBlock, 0, len(m.ThinkingBlocks))
	for j, tb := range m.ThinkingBlocks {
		switch {
		case tb.Redacted != "":
			blocks = append(blocks, anBlock{Type: "redacted_thinking", Data: tb.Redacted})
		case tb.Signature == "":
			return nil, &ConfigError{Msg: fmt.Sprintf("message %d thinking block %d: Anthropic thinking replay requires a Signature", i, j)}
		default:
			blocks = append(blocks, anBlock{Type: "thinking", Thinking: strPtr(tb.Text), Signature: tb.Signature})
		}
	}
	return blocks, nil
}

func strPtr(s string) *string { return &s }

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

// buildAnthropicRequest renders the canonical request in Anthropic format
// with the native (default) quirks.
func buildAnthropicRequest(req *ChatRequest, model string, stream bool) ([]byte, error) {
	return buildAnthropicRequestQ(req, model, stream, Quirks{}, anthropicOffOmit)
}

// buildAnthropicRequestQ renders the request honouring provider quirks
// (AnthropicToolJSON selects the forced-tool JSON emulation). thinkingOff is
// the thinking.type sent for Thinking "disabled".
func buildAnthropicRequestQ(req *ChatRequest, model string, stream bool, q Quirks, thinkingOff string) ([]byte, error) {
	out := anRequest{
		Model:     model,
		MaxTokens: req.MaxTokens,
		Stop:      req.Stop,
		Stream:    stream,
	}

	legacyThinking := false

	// System: canonical blocks (with cache markers) + in-band system
	// messages become the top-level system field.
	for _, b := range req.System {
		if b.Text == "" { // Anthropic rejects empty text blocks
			continue
		}
		sb := anSysBlock{Type: "text", Text: b.Text}
		if b.Cache {
			sb.CacheControl = &anCacheControl{Type: "ephemeral"}
		}
		out.System = append(out.System, sb)
	}

	if req.Temperature != 0 {
		t := req.Temperature
		if t < 0 {
			t = 0
		}
		out.Temperature = &t
	}
	if req.TopP != 0 {
		p := req.TopP
		if p < 0 {
			p = 0
		}
		out.TopP = &p
	}
	if req.TopK > 0 {
		k := req.TopK
		out.TopK = &k
	}
	if anthropicThinkingOn(req.Thinking) {
		if req.ThinkingBudget > 0 {
			// Legacy budget path: max_tokens must exceed budget_tokens.
			budget := maxInt(req.ThinkingBudget, anthropicMinThinkingBudget)
			switch {
			case out.MaxTokens <= 0:
				out.MaxTokens = budget + anthropicDefaultMaxTokens
			case budget >= out.MaxTokens:
				return nil, &ConfigError{Msg: fmt.Sprintf("Anthropic ThinkingBudget %d must be below MaxTokens %d", budget, out.MaxTokens)}
			}
			out.Thinking = &anThinking{Type: "enabled", BudgetTokens: budget}
			legacyThinking = true
		} else {
			// Adaptive thinking; the preset level selects the effort.
			if out.MaxTokens <= 0 {
				out.MaxTokens = anthropicAdaptiveMaxTokens
			}
			out.Thinking = &anThinking{Type: "adaptive"}
			if !q.AnthropicToolJSON {
				// Recent models default to "omitted" (signed blocks with no
				// text), which would leave ReasoningContent empty. Endpoints
				// old enough to need the emulation predate the field.
				out.Thinking.Display = "summarized"
			}
			if req.Thinking != "enabled" {
				out.OutputConfig = &anOutputConfig{Effort: req.Thinking}
			}
		}
		// Thinking rejects modified sampling; the provider default
		// is the only accepted value.
		out.Temperature, out.TopP, out.TopK = nil, nil, nil
	}
	if req.Thinking == "disabled" && thinkingOff != anthropicOffOmit {
		out.Thinking = &anThinking{Type: thinkingOff}
	}
	if out.MaxTokens <= 0 {
		out.MaxTokens = anthropicDefaultMaxTokens
	}
	for _, t := range req.Tools {
		schema := t.schema()
		if len(schema) == 0 {
			schema = json.RawMessage(`{"type":"object"}`)
		}
		tool := anTool{
			Name:        t.Name,
			Description: t.Description,
			InputSchema: schema,
			Strict:      t.Strict,
		}
		if t.Cache {
			tool.CacheControl = &anCacheControl{Type: "ephemeral"}
		}
		out.Tools = append(out.Tools, tool)
	}
	if !q.AnthropicToolJSON && req.ResponseFormat.jsonMode() {
		schema := req.ResponseFormat.Schema
		if len(schema) == 0 {
			schema = json.RawMessage(`{"type":"object"}`)
		}
		if out.OutputConfig == nil {
			out.OutputConfig = &anOutputConfig{}
		}
		out.OutputConfig.Format = &anOutputFormat{Type: "json_schema", Schema: schema}
	}
	if err := anthropicToolControls(req, &out, legacyThinking, anthropicThinkingOn(req.Thinking), q.AnthropicToolJSON); err != nil {
		return nil, err
	}

	// Messages. Hard edges:
	//   - consecutive tool messages merge into ONE user message carrying
	//     multiple tool_result blocks;
	//   - an assistant turn with nothing to replay is dropped (Anthropic
	//     rejects empty and whitespace-only text blocks); the user turns
	//     around it merge so role alternation still holds.
	dropped := false
	type placed struct{ at, src int } // indexes in out.Messages and req.Messages
	var inlineSystem []placed         // in message order, so errors name the first
	appendMsg := func(role string, blocks []anBlock) {
		if n := len(out.Messages); dropped && role == "user" && n > 0 && out.Messages[n-1].Role == "user" {
			out.Messages[n-1].Content = append(out.Messages[n-1].Content, blocks...)
		} else {
			out.Messages = append(out.Messages, anMessage{Role: role, Content: blocks})
		}
		dropped = false
	}
	for i := 0; i < len(req.Messages); i++ {
		m := req.Messages[i]
		switch m.Role {
		case RoleSystem:
			if m.Content == "" {
				break
			}
			if !q.AnthropicInlineSystem || len(out.Messages) == 0 {
				out.System = append(out.System, anSysBlock{Type: "text", Text: m.Content})
				break
			}
			// Merge the run of consecutive system messages. Its position is
			// checked at the end, on the turns that are really sent.
			inlineSystem = append(inlineSystem, placed{at: len(out.Messages), src: i})
			var blocks []anBlock
			for ; i < len(req.Messages) && req.Messages[i].Role == RoleSystem; i++ {
				if c := req.Messages[i].Content; c != "" {
					blocks = append(blocks, anBlock{Type: "text", Text: c})
				}
			}
			i-- // outer loop increment
			appendMsg("system", blocks)
		case RoleUser:
			blocks := make([]anBlock, 0, maxInt(1, len(m.Parts)))
			if len(m.Parts) == 0 {
				if m.Content == "" {
					return nil, &ConfigError{Msg: fmt.Sprintf("message %d: user message has no content", i)}
				}
				blocks = append(blocks, anBlock{Type: "text", Text: m.Content})
			} else {
				blocks = append(blocks, anthropicPartBlocks(m.Parts)...)
			}
			if m.Cache {
				// The breakpoint goes on the message's FIRST block, whatever
				// its type: a breakpoint caches the prefix through its block,
				// so a stable leading part (a document, a long context) stays
				// cached while the rest of the message varies per request.
				blocks[0].CacheControl = &anCacheControl{Type: "ephemeral"}
			}
			appendMsg("user", blocks)
		case RoleAssistant:
			blocks, err := anthropicThinkingReplay(m, i)
			if err != nil {
				return nil, err
			}
			if len(m.ThinkingBlocks) == 0 && m.ReasoningContent != "" {
				// Anthropic requires a replayed thinking block to be the
				// FIRST block and to carry its signature; extended-thinking
				// tool loops are otherwise rejected mid-conversation.
				blocks = append(blocks, anBlock{Type: "thinking", Thinking: strPtr(m.ReasoningContent), Signature: m.ThinkingSignature})
			}
			calls := make([]anBlock, len(m.ToolCalls))
			for j, tc := range m.ToolCalls {
				in, err := toolArgsInput(tc, i, j)
				if err != nil {
					return nil, err
				}
				calls[j] = anBlock{Type: "tool_use", ID: tc.ID, Name: tc.Name, Input: in}
			}
			if ordered := m.orderedBlocks(); ordered != nil {
				thinking := blocks
				blocks = make([]anBlock, 0, len(ordered))
				for _, b := range ordered {
					switch b.kind {
					case BlockThinking:
						blocks = append(blocks, thinking[b.index])
					case BlockToolCall:
						blocks = append(blocks, calls[b.index])
					default:
						if !blankText(b.text) {
							blocks = append(blocks, anBlock{Type: "text", Text: b.text})
						}
					}
				}
			} else {
				if !blankText(m.Content) {
					blocks = append(blocks, anBlock{Type: "text", Text: m.Content})
				}
				blocks = append(blocks, calls...)
			}
			if len(blocks) == 0 {
				dropped = true
				continue
			}
			appendMsg("assistant", blocks)
		case RoleTool:
			// Merge the run of consecutive tool messages.
			var results []anBlock
			for ; i < len(req.Messages) && req.Messages[i].Role == RoleTool; i++ {
				tm := req.Messages[i]
				tr := anBlock{Type: "tool_result", ToolUseID: tm.ToolCallID, IsError: tm.IsError}
				if len(tm.Parts) > 0 {
					tr.Result = anthropicPartBlocks(tm.Parts)
				} else if tm.Content != "" {
					tr.Result = tm.Content
				}
				results = append(results, tr)
			}
			i-- // outer loop increment
			appendMsg("user", results)
		}
	}
	for _, p := range inlineSystem {
		if out.Messages[p.at-1].Role != "user" || (p.at+1 < len(out.Messages) && out.Messages[p.at+1].Role != "assistant") {
			return nil, &ConfigError{Msg: fmt.Sprintf("message %d: Anthropic accepts a mid-conversation system message only after a user turn, and either last or before an assistant turn (empty assistant turns are not sent)", p.src)}
		}
	}

	return json.Marshal(out)
}

// toolArgsInput is a replayed call's arguments as raw JSON. Marshaling
// invalid JSON would fail with an error that names neither the message nor
// the call.
func toolArgsInput(tc ToolCall, msg, call int) (json.RawMessage, error) {
	if strings.TrimSpace(tc.Arguments) == "" {
		return json.RawMessage("{}"), nil
	}
	in := json.RawMessage(tc.Arguments)
	if !json.Valid(in) {
		return nil, &ConfigError{Msg: fmt.Sprintf("message %d tool call %d (%s): Arguments is not valid JSON", msg, call, tc.Name)}
	}
	return in, nil
}

// ── response ─────────────────────────────────────────────────────────────

type anRespBlock struct {
	Type      string          `json:"type"` // "text" | "thinking" | "tool_use"
	Text      string          `json:"text"`
	Thinking  string          `json:"thinking"`
	Signature string          `json:"signature"`
	Data      string          `json:"data"` // redacted_thinking payload
	ID        string          `json:"id"`
	Name      string          `json:"name"`
	Input     json.RawMessage `json:"input"`
}

type anUsage struct {
	InputTokens         int `json:"input_tokens"`
	OutputTokens        int `json:"output_tokens"`
	CacheCreationTokens int `json:"cache_creation_input_tokens"`
	CacheReadTokens     int `json:"cache_read_input_tokens"`
	// OutputTokensDetails.ThinkingTokens is the reasoning subset of
	// output_tokens, when the provider reports it.
	OutputTokensDetails struct {
		ThinkingTokens int `json:"thinking_tokens"`
	} `json:"output_tokens_details"`
}

type anStopDetails struct {
	Explanation string `json:"explanation"`
}

type anResponse struct {
	ID         string        `json:"id"`
	Model      string        `json:"model"`
	Content    []anRespBlock `json:"content"`
	StopReason string        `json:"stop_reason"`
	// StopDetails.Explanation is the refusal explanation, when present.
	StopDetails anStopDetails `json:"stop_details"`
	Usage       anUsage       `json:"usage"`
}

// usageFromAnthropic maps Messages API usage onto canonical Usage.
// Anthropic reports cache volumes exclusively — input_tokens is already
// uncached-only — so PromptTokens is left alone.
func usageFromAnthropic(u anUsage) Usage {
	out := Usage{
		PromptTokens:        u.InputTokens,
		CompletionTokens:    u.OutputTokens,
		ReasoningTokens:     u.OutputTokensDetails.ThinkingTokens,
		CacheCreationTokens: u.CacheCreationTokens,
		CacheReadTokens:     u.CacheReadTokens,
	}
	if u.CacheCreationTokens > 0 || u.CacheReadTokens > 0 {
		out.CacheReported = true
	}
	return out
}

// mapAnthropicStopReason maps stop_reason to canonical values.
func mapAnthropicStopReason(s string) string {
	switch s {
	case "end_turn", "stop_sequence", "":
		if s == "" {
			return ""
		}
		return FinishStop
	case "max_tokens", "model_context_window_exceeded":
		// Both truncate the generation at a token limit.
		return FinishLength
	case "tool_use":
		return FinishToolCalls
	case "refusal":
		return FinishContentFilter
	default:
		// Provider-specific reasons (pause_turn, ...) stay out of the
		// canonical vocabulary.
		return ""
	}
}

// parseAnthropicResponse parses a buffered Messages API response body.
func parseAnthropicResponse(body []byte) (*ChatResult, error) {
	var r anResponse
	if err := json.Unmarshal(body, &r); err != nil {
		return nil, fmt.Errorf("llm: parse response: %w", err)
	}
	if len(r.Content) == 0 && r.StopReason == "" {
		return nil, fmt.Errorf("llm: response has no content blocks")
	}
	res := &ChatResult{FinishReason: mapAnthropicStopReason(r.StopReason), Meta: ResponseMeta{ID: r.ID, Model: r.Model, StopReason: r.StopReason}}
	if r.StopReason == "refusal" {
		res.Refusal = r.StopDetails.Explanation
	}
	var content, thinking []string
	var layout []BlockRef
	for _, b := range r.Content {
		switch b.Type {
		case "text":
			content = append(content, b.Text)
			layout = append(layout, BlockRef{Kind: BlockText, Len: len(b.Text)})
		case "thinking":
			thinking = append(thinking, b.Thinking)
			layout = append(layout, BlockRef{Kind: BlockThinking})
			res.ThinkingBlocks = append(res.ThinkingBlocks, ThinkingBlock{Text: b.Thinking, Signature: b.Signature})
			if b.Signature != "" {
				// Legacy single-signature field: the last block's.
				res.ThinkingSignature = b.Signature
			}
		case "redacted_thinking":
			// Opaque, encrypted reasoning: never surfaced as text, but it
			// must be replayed verbatim for tool loops to stay valid.
			res.ThinkingBlocks = append(res.ThinkingBlocks, ThinkingBlock{Redacted: b.Data})
			layout = append(layout, BlockRef{Kind: BlockThinking})
		case "tool_use":
			res.ToolCalls = append(res.ToolCalls, ToolCall{ID: b.ID, Name: b.Name, Arguments: toolArgsJSON(b.Input)})
			layout = append(layout, BlockRef{Kind: BlockToolCall})
		}
	}
	res.Content = strings.Join(content, "")
	res.ReasoningContent = strings.Join(thinking, "")
	res.Layout = finishLayout(layout, anthropicOrder)
	res.Usage = usageFromAnthropic(r.Usage)
	return res, nil
}

// ── streaming ────────────────────────────────────────────────────────────

type anStreamEvent struct {
	Type string `json:"type"`
	// message_start
	Message struct {
		ID    string  `json:"id"`
		Model string  `json:"model"`
		Usage anUsage `json:"usage"`
	} `json:"message"`
	// content_block_start / content_block_stop
	Index        int         `json:"index"`
	ContentBlock anRespBlock `json:"content_block"`
	// content_block_delta AND message_delta (stop_reason): the wire keeps
	// delta and usage as top-level siblings, not nested under a
	// "message_delta" key.
	Delta struct {
		Type        string        `json:"type"` // "text_delta" | "thinking_delta" | "signature_delta" | "input_json_delta"
		StopReason  string        `json:"stop_reason"`
		StopDetails anStopDetails `json:"stop_details"`
		Text        string        `json:"text"`
		Thinking    string        `json:"thinking"`
		Signature   string        `json:"signature"`
		PartialJSON string        `json:"partial_json"`
	} `json:"delta"`
	// message_delta usage (top-level sibling of delta)
	Usage anUsage `json:"usage"` // message_delta: cumulative counts
	// error
	Error json.RawMessage `json:"error"` // see streamErrorMessage
}

// mapAnthropicStreamEvent folds one Anthropic SSE payload into acc.
func mapAnthropicStreamEvent(data []byte, acc *streamAccum) ([]Delta, bool, error) {
	var ev anStreamEvent
	if err := json.Unmarshal(data, &ev); err != nil {
		return nil, false, fmt.Errorf("llm: parse stream event: %w", err)
	}
	acc.layoutOrder = anthropicOrder
	var deltas []Delta
	switch ev.Type {
	case "message_start":
		acc.noteMeta(ev.Message.ID, ev.Message.Model)
		acc.usage = usageFromAnthropic(ev.Message.Usage)
	case "content_block_start":
		switch ev.ContentBlock.Type {
		case "tool_use":
			if acc.jsonTool != "" && acc.jsonBlock < 0 && ev.ContentBlock.Name == acc.jsonTool {
				// JSON-mode tool: its input streams as content.
				acc.jsonBlock = ev.Index
				break
			}
			c := acc.call(ev.Index)
			c.id, c.name = ev.ContentBlock.ID, ev.ContentBlock.Name
			deltas = append(deltas, Delta{
				Kind:      DeltaToolArgs,
				ToolIndex: c.pos,
				ToolID:    c.id,
				ToolName:  c.name,
			})
		case "thinking":
			acc.block(ev.Index)
		case "redacted_thinking":
			acc.block(ev.Index).redacted = ev.ContentBlock.Data
		}
	case "content_block_delta":
		switch ev.Delta.Type {
		case "text_delta":
			acc.addText(ev.Index, ev.Delta.Text)
			deltas = append(deltas, Delta{Kind: DeltaContent, Text: ev.Delta.Text})
		case "thinking_delta":
			acc.reasoning.WriteString(ev.Delta.Thinking)
			acc.block(ev.Index).text.WriteString(ev.Delta.Thinking)
			deltas = append(deltas, Delta{Kind: DeltaReasoning, Text: ev.Delta.Thinking})
		case "signature_delta":
			// Signatures belong to their own block; concatenating them
			// across blocks would produce an invalid signature.
			b := acc.block(ev.Index)
			b.sig.WriteString(ev.Delta.Signature)
			acc.signedBlock = b
		case "input_json_delta":
			if acc.jsonTool != "" && ev.Index == acc.jsonBlock {
				acc.content.WriteString(ev.Delta.PartialJSON)
				acc.jsonWritten = acc.jsonWritten || ev.Delta.PartialJSON != ""
				deltas = append(deltas, Delta{Kind: DeltaContent, Text: ev.Delta.PartialJSON})
				break
			}
			c := acc.call(ev.Index)
			c.args.WriteString(ev.Delta.PartialJSON)
			deltas = append(deltas, Delta{
				Kind:      DeltaToolArgs,
				Text:      ev.Delta.PartialJSON,
				ToolIndex: c.pos,
				ToolID:    c.id,
				ToolName:  c.name,
			})
		}
	case "message_delta":
		if ev.Delta.StopReason == "refusal" && ev.Delta.StopDetails.Explanation != "" && acc.refusal.Len() == 0 {
			acc.refusal.WriteString(ev.Delta.StopDetails.Explanation)
			deltas = append(deltas, Delta{Kind: DeltaRefusal, Text: ev.Delta.StopDetails.Explanation})
		}
		if ev.Delta.StopReason != "" {
			acc.stopReason = ev.Delta.StopReason
			acc.finishReason = mapAnthropicStopReason(ev.Delta.StopReason)
			acc.sawFinish = true
			if acc.jsonBlock >= 0 && acc.finishReason == FinishToolCalls && len(acc.calls) == 0 {
				acc.finishReason = FinishStop // the JSON tool is the answer, not a tool turn
			}
		}
		// message_delta usage is cumulative; input and cache volumes may only
		// arrive here. Non-zero values win, so a sparse delta never zeroes
		// what message_start reported.
		if ev.Usage.OutputTokens > 0 {
			acc.usage.CompletionTokens = ev.Usage.OutputTokens
		}
		if n := ev.Usage.OutputTokensDetails.ThinkingTokens; n > 0 {
			acc.usage.ReasoningTokens = n
		}
		if ev.Usage.InputTokens > 0 {
			acc.usage.PromptTokens = ev.Usage.InputTokens
		}
		if ev.Usage.CacheReadTokens > 0 {
			acc.usage.CacheReadTokens = ev.Usage.CacheReadTokens
			acc.usage.CacheReported = true
		}
		if ev.Usage.CacheCreationTokens > 0 {
			acc.usage.CacheCreationTokens = ev.Usage.CacheCreationTokens
			acc.usage.CacheReported = true
		}
	case "message_stop":
		return deltas, true, nil
	case "error":
		msg := "provider stream error"
		if m, ok := streamErrorMessage(ev.Error); ok && m != "stream error" {
			msg = m
		}
		return deltas, false, fmt.Errorf("llm: %s", msg)
	case "ping", "content_block_stop":
		// keepalive / no-op
	}
	return deltas, false, nil
}

// ── model discovery ──────────────────────────────────────────────────────

type anModelEntry struct {
	ID             string          `json:"id"`
	DisplayName    string          `json:"display_name"`
	CreatedAt      string          `json:"created_at"`
	MaxInputTokens oaInt           `json:"max_input_tokens"`
	MaxTokens      oaInt           `json:"max_tokens"`
	Capabilities   json.RawMessage `json:"capabilities"`
}

// anthropicCapabilities flattens the nested capability object into sorted
// dotted names of what the provider reports as supported
// ({"thinking":{"supported":true,"types":{"adaptive":{"supported":true}}}}
// → "thinking", "thinking.types.adaptive"). Other shapes yield nothing.
func anthropicCapabilities(raw json.RawMessage) []string {
	var tree map[string]any
	if json.Unmarshal(raw, &tree) != nil {
		return nil
	}
	var out []string
	var walk func(prefix string, node map[string]any, depth int)
	walk = func(prefix string, node map[string]any, depth int) {
		for k, v := range node {
			child, ok := v.(map[string]any)
			if !ok {
				continue
			}
			if child["supported"] == true {
				out = append(out, prefix+k)
			}
			if depth > 0 {
				walk(prefix+k+".", child, depth-1)
			}
		}
	}
	walk("", tree, 3)
	sort.Strings(out)
	return out
}

type anModelsPage struct {
	Data    []anModelEntry `json:"data"`
	HasMore bool           `json:"has_more"`
	LastID  string         `json:"last_id"`
}

// listModelsAnthropic pages through GET /v1/models.
func listModelsAnthropic(ctx context.Context, pc *providerClient) ([]Model, error) {
	var out []Model
	pageID := ""
	for page := 0; page < maxModelPages; page++ {
		url := pc.base + "/v1/models?limit=100"
		if pageID != "" {
			url += "&after_id=" + neturl.QueryEscape(pageID)
		}
		data, _, err := pc.get(ctx, url)
		if err != nil {
			return nil, err
		}
		var p anModelsPage
		if err := json.Unmarshal(data, &p); err != nil {
			return nil, terminal(fmt.Errorf("llm: parse models response: %w", err))
		}
		for _, m := range p.Data {
			mm := Model{
				ID: m.ID, DisplayName: m.DisplayName,
				ContextWindow: int(m.MaxInputTokens), MaxOutputTokens: int(m.MaxTokens),
				Capabilities: anthropicCapabilities(m.Capabilities),
			}
			if t, err := time.Parse(time.RFC3339, m.CreatedAt); err == nil {
				mm.CreatedAt = t
			}
			out = append(out, mm)
		}
		if !p.HasMore {
			return out, nil
		}
		if p.LastID == "" {
			return nil, terminal(errors.New("llm: anthropic models: has_more without last_id (cannot page; refusing a partial listing)"))
		}
		pageID = p.LastID
	}
	return nil, fmt.Errorf("%w (%d pages)", ErrModelListTruncated, maxModelPages)
}
