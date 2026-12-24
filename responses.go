package llm

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"strings"
)

// OpenAI Responses API (/v1/responses). GPT-5.6 (and later GPT-5.4/5.5 with
// an explicit effort) rejects function tools combined with a non-none
// reasoning_effort on /v1/chat/completions. The documented path is this
// endpoint, which also returns a reasoning summary the Chat Completions
// path never exposes.

// ── request ──────────────────────────────────────────────────────────────

type rsReasoning struct {
	Effort  string `json:"effort,omitempty"`
	Summary string `json:"summary,omitempty"`
}

type rsTool struct {
	Type        string          `json:"type"`
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
	Strict      bool            `json:"strict,omitempty"`
}

type rsEasyMessage struct {
	Role    string `json:"role"`
	Content any    `json:"content"`
	Phase   string `json:"phase,omitempty"` // assistant only
}

type rsInputContentPart struct {
	Type     string `json:"type"`
	Text     string `json:"text,omitempty"`
	ImageURL string `json:"image_url,omitempty"`
	Filename string `json:"filename,omitempty"`
	FileData string `json:"file_data,omitempty"`
}

func responsesContent(m Message) any {
	if len(m.Parts) == 0 {
		return m.Content
	}
	parts := make([]rsInputContentPart, 0, len(m.Parts))
	for _, p := range m.Parts {
		switch p.Type {
		case ContentPartImage:
			parts = append(parts, rsInputContentPart{Type: "input_image", ImageURL: "data:" + canonMIME(p.MIMEType) + ";base64," + base64.StdEncoding.EncodeToString(p.Image)})
		case ContentPartImageURL:
			parts = append(parts, rsInputContentPart{Type: "input_image", ImageURL: p.URL})
		case ContentPartDocument:
			parts = append(parts, rsInputContentPart{Type: "input_file", Filename: documentName(p), FileData: "data:application/pdf;base64," + base64.StdEncoding.EncodeToString(p.Data)})
		default:
			parts = append(parts, rsInputContentPart{Type: "input_text", Text: p.Text})
		}
	}
	return parts
}

type rsReasoningItem struct {
	Type             string          `json:"type"`
	EncryptedContent string          `json:"encrypted_content,omitempty"`
	Summary          []rsSummaryText `json:"summary"`
}

type rsSummaryText struct {
	Type string `json:"type"`
	Text string `json:"text,omitempty"`
}

type rsFunctionCallItem struct {
	Type      string `json:"type"`
	CallID    string `json:"call_id"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type rsFunctionOutputItem struct {
	Type   string `json:"type"`
	CallID string `json:"call_id"`
	Output any    `json:"output"` // string, or input_text/input_image parts
}

type rsRequest struct {
	Model             string       `json:"model"`
	Instructions      string       `json:"instructions,omitempty"`
	Input             []any        `json:"input"`
	Tools             []rsTool     `json:"tools,omitempty"`
	MaxOutputTokens   int          `json:"max_output_tokens,omitempty"`
	Temperature       *float64     `json:"temperature,omitempty"`
	TopP              *float64     `json:"top_p,omitempty"`
	Stream            bool         `json:"stream,omitempty"`
	Store             *bool        `json:"store,omitempty"`
	Include           []string     `json:"include,omitempty"`
	Reasoning         *rsReasoning `json:"reasoning,omitempty"`
	ToolChoice        any          `json:"tool_choice,omitempty"`
	ParallelToolCalls *bool        `json:"parallel_tool_calls,omitempty"`
	Text              *rsText      `json:"text,omitempty"`
}

func boolPtr(v bool) *bool { return &v }

// chatCompletionsRejectsReasoningWithTools reports models whose Chat
// Completions endpoint returns 400 for function tools plus any non-none
// reasoning effort (including the provider default of medium).
func chatCompletionsRejectsReasoningWithTools(model string) bool {
	m := strings.ToLower(model)
	return strings.HasPrefix(m, "gpt-5.6") ||
		strings.HasPrefix(m, "gpt-5.7") ||
		strings.HasPrefix(m, "gpt-6")
}

func chatCompletionsRejectsExplicitReasoningWithTools(model string) bool {
	if chatCompletionsRejectsReasoningWithTools(model) {
		return true
	}
	m := strings.ToLower(model)
	return strings.HasPrefix(m, "gpt-5.4") || strings.HasPrefix(m, "gpt-5.5")
}

// useResponsesAPI decides whether this OpenAI-format call must go to
// POST /responses instead of /chat/completions.
func useResponsesAPI(learn *learnOnce, format Format, model string, req *ChatRequest) bool {
	if format != FormatOpenAI || req == nil || len(req.Tools) == 0 {
		return false
	}
	if learn != nil && learn.forceResponses.Load() {
		return true
	}
	if learn != nil && learn.forceNoneEffort.Load() {
		return false
	}
	if req.Thinking == "disabled" {
		return false
	}
	if chatCompletionsRejectsReasoningWithTools(model) {
		return true
	}
	return req.Thinking != "" && chatCompletionsRejectsExplicitReasoningWithTools(model)
}

func isResponsesURL(url string) bool {
	return strings.HasSuffix(strings.TrimRight(url, "/"), "/responses")
}

func responsesEffort(thinking string) string {
	switch thinking {
	case "enabled":
		return "medium"
	case "low", "medium", "high", "xhigh", "max":
		return thinking
	case "disabled":
		return "none"
	default:
		return "medium"
	}
}

// buildResponsesRequest renders a ChatRequest as a Responses API body.
func buildResponsesRequest(req *ChatRequest, model string, stream bool) rsRequest {
	instructions, input := buildResponsesInput(req)
	out := rsRequest{
		Model:        model,
		Instructions: instructions,
		Input:        input,
		Stream:       stream,
		Store:        boolPtr(false),
		Include:      []string{"reasoning.encrypted_content"},
		// Seed and Stop have no Responses equivalent and are not sent.
		ToolChoice:        responsesToolChoice(req.ToolChoice),
		ParallelToolCalls: parallelToolCalls(req),
		Text:              responsesText(req.ResponseFormat),
	}
	if req.MaxTokens > 0 {
		out.MaxOutputTokens = req.MaxTokens
	}
	if req.Temperature != 0 && !modelForbidsTemperature(model) {
		t := req.Temperature
		if t < 0 {
			t = 0
		}
		out.Temperature = &t
	}
	if req.TopP != 0 && !modelForbidsTemperature(model) {
		p := req.TopP
		if p < 0 {
			p = 0
		}
		out.TopP = &p
	}
	for _, t := range req.Tools {
		out.Tools = append(out.Tools, rsTool{
			Type:        "function",
			Name:        t.Name,
			Description: t.Description,
			Parameters:  t.schema(),
			Strict:      t.Strict,
		})
	}
	effort := responsesEffort(req.Thinking)
	rsn := &rsReasoning{Effort: effort}
	if effort != "none" {
		rsn.Summary = "auto"
	}
	out.Reasoning = rsn
	return out
}

// responsesReasoningItem renders one replayed reasoning item.
func responsesReasoningItem(summary, encrypted string) rsReasoningItem {
	sum := make([]rsSummaryText, 0, 1)
	if summary != "" {
		sum = append(sum, rsSummaryText{Type: "summary_text", Text: summary})
	}
	return rsReasoningItem{Type: "reasoning", EncryptedContent: encrypted, Summary: sum}
}

func responsesCallItem(tc ToolCall) rsFunctionCallItem {
	return rsFunctionCallItem{Type: "function_call", CallID: tc.ID, Name: tc.Name, Arguments: tc.Arguments}
}

// appendOrderedResponses replays an assistant turn item by item in the order
// the model produced it. Unsigned reasoning is skipped as in the default
// order.
func appendOrderedResponses(input []any, m Message, ordered []orderedBlock) []any {
	for _, b := range ordered {
		switch b.kind {
		case BlockThinking:
			if tb := m.ThinkingBlocks[b.index]; tb.Signature != "" {
				input = append(input, responsesReasoningItem(tb.Text, tb.Signature))
			}
		case BlockToolCall:
			input = append(input, responsesCallItem(m.ToolCalls[b.index]))
		default:
			if b.text != "" {
				input = append(input, rsEasyMessage{Role: "assistant", Content: b.text, Phase: b.phase})
			}
		}
	}
	return input
}

func buildResponsesInput(req *ChatRequest) (instructions string, input []any) {
	var sys []string
	appendSys := func(text string) {
		if t := strings.TrimRight(text, "\n"); t != "" {
			sys = append(sys, t)
		}
	}
	for _, b := range req.System {
		appendSys(b.Text)
	}
	for _, m := range req.Messages {
		if m.Role == RoleSystem {
			appendSys(m.Content)
		}
	}
	instructions = strings.Join(sys, "\n\n")

	for _, m := range req.Messages {
		switch m.Role {
		case RoleSystem:
			continue
		case RoleUser:
			input = append(input, rsEasyMessage{Role: "user", Content: responsesContent(m)})
		case RoleAssistant:
			// Asymmetry with the chat-completions builder: this format replays
			// reasoning as an encrypted reasoning item gated on
			// ThinkingSignature, so Quirks.EchoReasoningWithTools has nothing to
			// act on here and no reasoning_content key exists to echo.
			if ordered := m.orderedBlocks(); ordered != nil {
				input = appendOrderedResponses(input, m, ordered)
				continue
			}
			if len(m.ThinkingBlocks) > 0 {
				// Every signed reasoning item, in order. Unsigned blocks
				// cannot be replayed statelessly (store=false) and are
				// skipped.
				for _, tb := range m.ThinkingBlocks {
					if tb.Signature != "" {
						input = append(input, responsesReasoningItem(tb.Text, tb.Signature))
					}
				}
			} else if m.ThinkingSignature != "" {
				input = append(input, responsesReasoningItem(m.ReasoningContent, m.ThinkingSignature))
			}
			for _, tc := range m.ToolCalls {
				input = append(input, responsesCallItem(tc))
			}
			if m.Content != "" {
				input = append(input, rsEasyMessage{Role: "assistant", Content: responsesContent(m)})
			}
		case RoleTool:
			input = append(input, rsFunctionOutputItem{
				Type:   "function_call_output",
				CallID: m.ToolCallID,
				Output: responsesContent(m),
			})
		}
	}
	if input == nil {
		input = []any{}
	}
	return instructions, input
}

// ── response ─────────────────────────────────────────────────────────────

type rsContentPart struct {
	Type    string `json:"type"`
	Text    string `json:"text"`
	Refusal string `json:"refusal"`
}

type rsOutputItem struct {
	Type             string          `json:"type"`
	ID               string          `json:"id"`
	Role             string          `json:"role"`
	CallID           string          `json:"call_id"`
	Name             string          `json:"name"`
	Arguments        string          `json:"arguments"`
	EncryptedContent string          `json:"encrypted_content"`
	Summary          []rsSummaryText `json:"summary"`
	Content          []rsContentPart `json:"content"`
	Phase            oaFlexString    `json:"phase"`
}

type rsUsage struct {
	InputTokens        int `json:"input_tokens"`
	OutputTokens       int `json:"output_tokens"`
	InputTokensDetails *struct {
		CachedTokens int `json:"cached_tokens"`
	} `json:"input_tokens_details"`
	OutputTokensDetails *struct {
		ReasoningTokens int `json:"reasoning_tokens"`
	} `json:"output_tokens_details"`
}

type rsErrorBody struct {
	Message string `json:"message"`
	Code    string `json:"code"`
}

// UnmarshalJSON tolerates a non-object "error" value ("", false, 0): it is
// not a provider error and must not fail an otherwise-good response.
func (e *rsErrorBody) UnmarshalJSON(b []byte) error {
	if b = bytes.TrimSpace(b); len(b) == 0 || b[0] != '{' {
		return nil
	}
	type plain rsErrorBody
	return json.Unmarshal(b, (*plain)(e))
}

type rsResponse struct {
	ID                string `json:"id"`
	Model             string `json:"model"`
	Status            string `json:"status"`
	IncompleteDetails *struct {
		Reason string `json:"reason"`
	} `json:"incomplete_details"`
	Output []rsOutputItem `json:"output"`
	Usage  *rsUsage       `json:"usage"`
	Error  *rsErrorBody   `json:"error"`
}

func usageFromResponses(u *rsUsage) Usage {
	if u == nil {
		return Usage{}
	}
	out := Usage{
		PromptTokens:     u.InputTokens,
		CompletionTokens: u.OutputTokens,
	}
	if u.OutputTokensDetails != nil {
		out.ReasoningTokens = u.OutputTokensDetails.ReasoningTokens
	}
	if u.InputTokensDetails != nil {
		out.CachedTokens = u.InputTokensDetails.CachedTokens
		out.CacheReported = true
		if u.InputTokensDetails.CachedTokens > 0 && u.InputTokensDetails.CachedTokens <= out.PromptTokens {
			out.PromptTokens -= u.InputTokensDetails.CachedTokens
			out.CacheReadTokens += u.InputTokensDetails.CachedTokens
		}
	}
	return out
}

func chatResultFromResponses(r *rsResponse) *ChatResult {
	res := &ChatResult{Meta: ResponseMeta{ID: r.ID, Model: r.Model, StopReason: responsesStopReason(r)}}
	var summaries []string
	// Builders, not +=: a hostile body can hold hundreds of thousands of
	// parts.
	var content, refusal strings.Builder
	for _, item := range r.Output {
		switch item.Type {
		case "reasoning":
			if item.EncryptedContent != "" {
				// Legacy single-signature field: the last item's.
				res.ThinkingSignature = item.EncryptedContent
			}
			text := reasoningSummary(item.Summary)
			if text != "" {
				summaries = append(summaries, text)
			}
			// Every item is kept: a tool turn can carry several reasoning
			// items, and each must be replayed.
			res.ThinkingBlocks = append(res.ThinkingBlocks, ThinkingBlock{Text: text, Signature: item.EncryptedContent})
		case "message":
			for _, p := range item.Content {
				if p.Type == "output_text" && p.Text != "" {
					content.WriteString(p.Text)
				}
				if p.Type == "refusal" {
					refusal.WriteString(p.Refusal)
				}
			}
		case "function_call":
			args := item.Arguments
			if args == "" {
				args = "{}"
			}
			res.ToolCalls = append(res.ToolCalls, ToolCall{
				ID:        item.CallID,
				Name:      item.Name,
				Arguments: args,
			})
		}
	}
	res.Content, res.Refusal = content.String(), refusal.String()
	res.Layout = finishLayout(responsesLayout(r.Output), responsesOrder)
	res.ReasoningContent = strings.Join(summaries, "\n")
	res.FinishReason = refusalFinish(responsesFinishReason(r, len(res.ToolCalls) > 0), res.Refusal)
	if r.Usage != nil {
		res.Usage = usageFromResponses(r.Usage)
	}
	return res
}

// responsesLayout is the block order of a complete output array: one text ref
// per message item.
func responsesLayout(output []rsOutputItem) []BlockRef {
	refs := make([]BlockRef, 0, len(output))
	for _, item := range output {
		switch item.Type {
		case "reasoning":
			refs = append(refs, BlockRef{Kind: BlockThinking})
		case "function_call":
			refs = append(refs, BlockRef{Kind: BlockToolCall})
		case "message":
			n := 0
			for _, p := range item.Content {
				if p.Type == "output_text" {
					n += len(p.Text)
				}
			}
			refs = append(refs, BlockRef{Kind: BlockText, Len: n, Phase: string(item.Phase)})
		}
	}
	return refs
}

// responsesStopReason is the provider's own stop reason: why the response is
// incomplete, or else its status.
func responsesStopReason(r *rsResponse) string {
	if r.IncompleteDetails != nil && r.IncompleteDetails.Reason != "" {
		return r.IncompleteDetails.Reason
	}
	return r.Status
}

// reasoningSummary joins one reasoning item's summary texts.
func reasoningSummary(sum []rsSummaryText) string {
	var parts []string
	for _, s := range sum {
		if s.Text != "" {
			parts = append(parts, s.Text)
		}
	}
	return strings.Join(parts, "\n")
}

func responsesFinishReason(r *rsResponse, hasTools bool) string {
	switch r.Status {
	case "incomplete":
		reason := ""
		if r.IncompleteDetails != nil {
			reason = strings.ToLower(r.IncompleteDetails.Reason)
		}
		switch {
		case strings.Contains(reason, "content_filter"):
			return FinishContentFilter
		case strings.Contains(reason, "max_output"):
			return FinishLength
		}
		if reason != "" {
			return "" // unrecognised incomplete reason stays unmapped
		}
		if hasTools {
			return FinishToolCalls
		}
		return FinishLength
	case "failed", "cancelled":
		return ""
	default:
		if hasTools {
			return FinishToolCalls
		}
		return FinishStop
	}
}

func parseResponsesAPI(body []byte) (*ChatResult, error) {
	var r rsResponse
	if err := json.Unmarshal(body, &r); err != nil {
		return nil, fmt.Errorf("llm: parse responses: %w", err)
	}
	if r.Error != nil && r.Error.Message != "" {
		return nil, fmt.Errorf("llm: provider error: %s", r.Error.Message)
	}
	if r.Status == "failed" {
		// An error message, when present, was returned just above.
		return nil, fmt.Errorf("llm: provider error: responses failed")
	}
	return chatResultFromResponses(&r), nil
}

// ── streaming ────────────────────────────────────────────────────────────

type rsStreamEvent struct {
	Type        string        `json:"type"`
	Message     string        `json:"message"` // top-level "error" event
	Delta       string        `json:"delta"`
	OutputIndex int           `json:"output_index"`
	Item        *rsOutputItem `json:"item"`
	Response    *rsResponse   `json:"response"`
}

// addResponsesReasoning records one reasoning item as a ThinkingBlock (and
// the legacy last-signature field).
func addResponsesReasoning(acc *streamAccum, idx int, item *rsOutputItem) {
	b := acc.block(idx)
	b.text.Reset()
	b.text.WriteString(reasoningSummary(item.Summary))
	b.sig.Reset()
	b.sig.WriteString(item.EncryptedContent)
	if item.EncryptedContent != "" {
		acc.thinkingSignature = item.EncryptedContent
	}
}

// responsesCall resolves the accumulator of a finished function-call item.
// The call_id identifies it: a gateway's output_index need not match the
// item's position in the final output, and keying by index alone would file
// the same call twice. Without a match the call is new and takes key idx —
// or a fresh key when idx already holds a different call. Both lookups are
// constant-time: one terminal event may list any number of calls.
func responsesCall(acc *streamAccum, idx int, item *rsOutputItem) *toolCallAccum {
	if item.CallID != "" {
		if c := acc.callWithID(item.CallID); c != nil {
			return c
		}
	}
	if cur, ok := acc.callIndex[idx]; ok && cur.id != "" && item.CallID != "" {
		idx = acc.nextCallKey
	}
	return acc.call(idx)
}

// backfillResponsesCall completes a function call from its finished item.
// The deltas normally carry everything; a gateway that delivers the call
// only on the terminal item must not leave it with empty arguments. Nothing
// already streamed is ever emitted twice.
func backfillResponsesCall(acc *streamAccum, idx int, item *rsOutputItem, deltas []Delta) []Delta {
	call := responsesCall(acc, idx, item)
	if call.id == "" {
		acc.setCallID(call, item.CallID)
	}
	if call.name == "" {
		call.name = item.Name
	}
	if call.args.Len() > 0 || item.Arguments == "" {
		return deltas
	}
	call.args.WriteString(item.Arguments)
	return append(deltas, Delta{Kind: DeltaToolArgs, Text: item.Arguments, ToolIndex: call.pos, ToolID: call.id, ToolName: call.name})
}

// backfillResponsesOutput reconciles the accumulator with the final
// response's output array: whatever was not streamed as deltas (reasoning
// items, function calls, the answer text, a refusal) is taken from it.
func backfillResponsesOutput(acc *streamAccum, output []rsOutputItem, deltas []Delta) []Delta {
	noReasoning, noContent, noRefusal := len(acc.thinking) == 0, acc.content.Len() == 0, acc.refusal.Len() == 0
	for i := range output {
		item := &output[i]
		switch item.Type {
		case "reasoning":
			if noReasoning {
				addResponsesReasoning(acc, i, item)
			}
		case "function_call":
			deltas = backfillResponsesCall(acc, i, item, deltas)
		case "message":
			for _, p := range item.Content {
				if noContent && p.Type == "output_text" && p.Text != "" {
					acc.content.WriteString(p.Text)
					deltas = append(deltas, Delta{Kind: DeltaContent, Text: p.Text})
				}
				if noRefusal && p.Type == "refusal" && p.Refusal != "" {
					acc.refusal.WriteString(p.Refusal)
					deltas = append(deltas, Delta{Kind: DeltaRefusal, Text: p.Refusal})
				}
			}
		}
	}
	return deltas
}

// adoptResponsesLayout takes the block order from the final output array when
// it describes exactly what was accumulated; a gateway whose terminal event
// is partial or reordered leaves the turn in the default order.
func (a *streamAccum) adoptResponsesLayout(output []rsOutputItem) {
	refs := responsesLayout(output)
	var text strings.Builder
	calls := make([]string, 0, len(a.calls))
	sigs := make([]string, 0, len(a.thinking))
	for i := range output {
		switch item := &output[i]; item.Type {
		case "function_call":
			calls = append(calls, item.CallID)
		case "reasoning":
			sigs = append(sigs, item.EncryptedContent)
		case "message":
			for _, p := range item.Content {
				if p.Type == "output_text" {
					text.WriteString(p.Text)
				}
			}
		}
	}
	if len(sigs) != len(a.thinking) || len(calls) != len(a.calls) || text.String() != a.content.String() {
		return
	}
	for i, b := range a.thinking {
		if b.sig.String() != sigs[i] {
			return
		}
	}
	for i, c := range a.calls {
		if c.id != calls[i] {
			return
		}
	}
	a.layout, a.layoutOrder = refs, responsesOrder
}

func mapResponsesStreamEvent(data []byte, acc *streamAccum) (deltas []Delta, done bool, err error) {
	var ev rsStreamEvent
	if err := json.Unmarshal(data, &ev); err != nil {
		return nil, false, fmt.Errorf("llm: parse responses stream: %w", err)
	}
	if ev.Response != nil {
		acc.noteMeta(ev.Response.ID, ev.Response.Model)
	}
	switch ev.Type {
	case "response.reasoning_summary_text.delta":
		if ev.Delta != "" {
			acc.reasoning.WriteString(ev.Delta)
			deltas = append(deltas, Delta{Kind: DeltaReasoning, Text: ev.Delta})
		}
	case "response.output_text.delta":
		if ev.Delta != "" {
			acc.content.WriteString(ev.Delta)
			deltas = append(deltas, Delta{Kind: DeltaContent, Text: ev.Delta})
		}
	case "response.refusal.delta":
		if ev.Delta != "" {
			acc.refusal.WriteString(ev.Delta)
			deltas = append(deltas, Delta{Kind: DeltaRefusal, Text: ev.Delta})
		}
	case "response.function_call_arguments.delta":
		call := acc.call(ev.OutputIndex)
		call.args.WriteString(ev.Delta)
		deltas = append(deltas, Delta{
			Kind:      DeltaToolArgs,
			Text:      ev.Delta,
			ToolIndex: call.pos,
			ToolID:    call.id,
			ToolName:  call.name,
		})
	case "response.output_item.added":
		if ev.Item != nil && ev.Item.Type == "function_call" {
			call := acc.call(ev.OutputIndex)
			if ev.Item.CallID != "" {
				acc.setCallID(call, ev.Item.CallID)
			}
			if ev.Item.Name != "" {
				call.name = ev.Item.Name
			}
		}
	case "response.output_item.done":
		if ev.Item != nil {
			switch ev.Item.Type {
			case "reasoning":
				addResponsesReasoning(acc, ev.OutputIndex, ev.Item)
			case "function_call":
				deltas = backfillResponsesCall(acc, ev.OutputIndex, ev.Item, deltas)
			}
		}
	case "response.completed", "response.incomplete":
		acc.sawFinish = true
		if ev.Response != nil {
			if ev.Response.Usage != nil {
				acc.usage = usageFromResponses(ev.Response.Usage)
			}
			deltas = backfillResponsesOutput(acc, ev.Response.Output, deltas)
			acc.adoptResponsesLayout(ev.Response.Output)
			acc.stopReason = responsesStopReason(ev.Response)
			hasTools := len(acc.calls) > 0
			acc.finishReason = responsesFinishReason(ev.Response, hasTools)
		} else if acc.finishReason == "" {
			if len(acc.calls) > 0 {
				acc.finishReason = FinishToolCalls
			} else if ev.Type == "response.incomplete" {
				acc.finishReason = FinishLength
			} else {
				acc.finishReason = FinishStop
			}
		}
		return deltas, true, nil
	case "error":
		// Top-level stream error event (no response object).
		msg := ev.Message
		if msg == "" {
			msg = "responses stream error"
		}
		return nil, true, fmt.Errorf("llm: provider error: %s", msg)
	case "response.failed":
		msg := "responses failed"
		if ev.Response != nil && ev.Response.Error != nil && ev.Response.Error.Message != "" {
			msg = ev.Response.Error.Message
		}
		return nil, true, fmt.Errorf("llm: provider error: %s", msg)
	}
	return deltas, false, nil
}
