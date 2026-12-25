package llm

import (
	"context"
	"encoding/json"
	"fmt"
	"reflect"
	"strings"
	"testing"
)

// A turn as recent Claude models produce it: thinking, a progress note, a
// call, more thinking, another call.
const interleavedAnthropic = `{"id":"m","model":"c","stop_reason":"tool_use","usage":{"input_tokens":1,"output_tokens":1},"content":[
 {"type":"thinking","thinking":"t1","signature":"s1"},
 {"type":"text","text":"checking "},
 {"type":"tool_use","id":"a","name":"wx","input":{"city":"Paris"}},
 {"type":"thinking","thinking":"","signature":"s2"},
 {"type":"redacted_thinking","data":"blob"},
 {"type":"text","text":"then é"},
 {"type":"text","text":" London"},
 {"type":"tool_use","id":"b","name":"wx","input":{}}]}`

// anthropicSSE renders a buffered Messages body as its event stream.
func anthropicSSE(t *testing.T, body string) string {
	t.Helper()
	var r struct {
		Content    []map[string]any `json:"content"`
		StopReason string           `json:"stop_reason"`
	}
	if err := json.Unmarshal([]byte(body), &r); err != nil {
		t.Fatal(err)
	}
	var b strings.Builder
	ev := func(v any) { j, _ := json.Marshal(v); fmt.Fprintf(&b, "data: %s\n\n", j) }
	ev(map[string]any{"type": "message_start", "message": map[string]any{"id": "m", "model": "c"}})
	for i, c := range r.Content {
		start := map[string]any{"type": c["type"]}
		var deltas []map[string]any
		switch c["type"] {
		case "text":
			for _, piece := range strings.SplitAfter(c["text"].(string), "e") {
				deltas = append(deltas, map[string]any{"type": "text_delta", "text": piece})
			}
		case "thinking":
			deltas = append(deltas, map[string]any{"type": "thinking_delta", "thinking": c["thinking"]}, map[string]any{"type": "signature_delta", "signature": c["signature"]})
		case "redacted_thinking":
			start = c
		case "tool_use":
			start["id"], start["name"] = c["id"], c["name"]
			in, _ := json.Marshal(c["input"])
			deltas = append(deltas, map[string]any{"type": "input_json_delta", "partial_json": string(in)})
		}
		ev(map[string]any{"type": "content_block_start", "index": i, "content_block": start})
		for _, d := range deltas {
			ev(map[string]any{"type": "content_block_delta", "index": i, "delta": d})
		}
		ev(map[string]any{"type": "content_block_stop", "index": i})
	}
	ev(map[string]any{"type": "message_delta", "delta": map[string]any{"stop_reason": r.StopReason}})
	ev(map[string]any{"type": "message_stop"})
	return b.String()
}

// replayedContent sends turn back and returns the assistant content blocks.
func replayedContent(t *testing.T, turn Message) []any {
	t.Helper()
	msgs := []Message{{Role: RoleUser, Content: "x"}, turn}
	for _, tc := range turn.ToolCalls {
		msgs = append(msgs, Message{Role: RoleTool, ToolCallID: tc.ID, ToolName: tc.Name, Content: "ok"})
	}
	m := anthropicWireBody(t, &ChatRequest{Messages: msgs}, "claude")
	return m["messages"].([]any)[1].(map[string]any)["content"].([]any)
}

// Anthropic rejects a replayed turn whose thinking blocks moved: whatever
// the model produced must go back block for block, buffered or streamed.
func TestAnthropicReplayKeepsBlockOrder(t *testing.T) {
	want := decodeMap(t, []byte(interleavedAnthropic))["content"].([]any)
	for _, stream := range []bool{false, true} {
		body := interleavedAnthropic
		if stream {
			body = anthropicSSE(t, body)
		}
		res, _ := m2Run(t, m2Client(t, FormatAnthropic, "anthropic", body, stream), m2Req(), stream)
		if got := replayedContent(t, res.AssistantMessage()); !reflect.DeepEqual(got, want) {
			t.Errorf("stream=%v\n got %v\nwant %v", stream, got, want)
		}
		if res.Content != "checking then é London" || len(res.ThinkingBlocks) != 3 || len(res.ToolCalls) != 2 {
			t.Errorf("stream=%v: flattened fields changed: %+v", stream, res)
		}
	}
}

// The common shapes need no layout, so results look as they always did.
func TestLayoutOnlyWhenNeeded(t *testing.T) {
	think, text, tool := BlockRef{Kind: BlockThinking}, BlockRef{Kind: BlockText, Len: 1}, BlockRef{Kind: BlockToolCall}
	empty := BlockRef{Kind: BlockText}
	for _, tc := range []struct {
		name  string
		order []BlockKind
		refs  []BlockRef
		want  []BlockRef
	}{
		{"nothing", anthropicOrder, nil, nil},
		{"default", anthropicOrder, []BlockRef{think, think, text, tool, tool}, nil},
		{"no text", anthropicOrder, []BlockRef{think, tool}, nil},
		{"empty text ignored", anthropicOrder, []BlockRef{think, tool, empty}, nil},
		{"tool before text", anthropicOrder, []BlockRef{tool, text}, []BlockRef{tool, text}},
		{"thinking after tool", anthropicOrder, []BlockRef{tool, think}, []BlockRef{tool, think}},
		{"two texts", anthropicOrder, []BlockRef{text, empty, text}, []BlockRef{text, text}},
		{"responses default", responsesOrder, []BlockRef{think, tool, text}, nil},
		{"responses text first", responsesOrder, []BlockRef{text, tool}, []BlockRef{text, tool}},
		{"phase", responsesOrder, []BlockRef{{Kind: BlockText, Len: 1, Phase: "p"}}, []BlockRef{{Kind: BlockText, Len: 1, Phase: "p"}}},
	} {
		if got := finishLayout(tc.refs, tc.order); !reflect.DeepEqual(got, tc.want) {
			t.Errorf("%s: %v, want %v", tc.name, got, tc.want)
		}
	}
}

// A layout that no longer fits the message is ignored, never trusted: an
// edited turn replays in the default order with nothing lost.
func TestStaleLayoutFallsBack(t *testing.T) {
	base := func() Message {
		res, err := parseAnthropicResponse([]byte(interleavedAnthropic))
		if err != nil {
			t.Fatal(err)
		}
		return res.AssistantMessage()
	}
	for name, edit := range map[string]func(*Message){
		"content shortened": func(m *Message) { m.Content = "x" },
		"content extended":  func(m *Message) { m.Content += "!" },
		"call dropped":      func(m *Message) { m.ToolCalls = m.ToolCalls[:1] },
		"thinking dropped":  func(m *Message) { m.ThinkingBlocks = nil; m.ReasoningContent = "" },
		"negative length":   func(m *Message) { m.Layout[1].Len = -1 },
		"unknown kind":      func(m *Message) { m.Layout[0].Kind = "video" },
	} {
		m := base()
		edit(&m)
		var kinds []string
		for _, b := range replayedContent(t, m) {
			kinds = append(kinds, b.(map[string]any)["type"].(string))
		}
		var want []string
		for _, tb := range m.ThinkingBlocks {
			if want = append(want, "thinking"); tb.Redacted != "" {
				want[len(want)-1] = "redacted_thinking"
			}
		}
		want = append(want, "text")
		for range m.ToolCalls {
			want = append(want, "tool_use")
		}
		if !reflect.DeepEqual(kinds, want) {
			t.Errorf("%s: %v, want %v", name, kinds, want)
		}
	}
}

// Anthropic rejects blank text blocks; replaying one would poison the
// conversation.
func TestAnthropicReplayDropsBlankText(t *testing.T) {
	for name, m := range map[string]Message{
		"flat": {Role: RoleAssistant, Content: "\n\n", ToolCalls: []ToolCall{{ID: "a", Name: "wx"}}},
		"layout": {Role: RoleAssistant, Content: "\n\n", ToolCalls: []ToolCall{{ID: "a", Name: "wx"}},
			Layout: []BlockRef{{Kind: BlockToolCall}, {Kind: BlockText, Len: 2}}},
	} {
		if got := replayedContent(t, m); len(got) != 1 || got[0].(map[string]any)["type"] != "tool_use" {
			t.Errorf("%s: content = %v, want only the call", name, got)
		}
	}
}

func TestAssistantMessageCopiesLayout(t *testing.T) {
	r := &ChatResult{Content: "a", Layout: []BlockRef{{Kind: BlockText, Len: 1}}}
	m := r.AssistantMessage()
	m.Layout[0].Len = 9
	if r.Layout[0].Len != 1 {
		t.Error("Layout is aliased")
	}
}

// The emulated JSON tool becomes content, so its block order is meaningless.
func TestEmulatedJSONHasNoLayout(t *testing.T) {
	req := &ChatRequest{Messages: userMsgs(), ResponseFormat: &ResponseFormat{Type: ResponseJSONObject}}
	body := `{"stop_reason":"tool_use","content":[{"type":"tool_use","id":"j","name":"json_response","input":{"a":1}},{"type":"text","text":"x"}]}`
	for _, stream := range []bool{false, true} {
		b := body
		if stream {
			b = anthropicSSE(t, body)
		}
		c := m2Client(t, FormatAnthropic, "anthropic", b, stream)
		c.pc.cfg.Quirks.AnthropicToolJSON = true
		if res, _ := m2Run(t, c, req, stream); res.Layout != nil || res.ToolCalls != nil {
			t.Errorf("stream=%v: %+v", stream, res)
		}
	}
}

const phasedResponses = `[{"type":"reasoning","encrypted_content":"e1","summary":[]},
 {"type":"message","role":"assistant","phase":"commentary","content":[{"type":"output_text","text":"look"},{"type":"output_text","text":"ing"}]},
 {"type":"function_call","call_id":"a","name":"wx","arguments":"{}"},
 {"type":"reasoning","encrypted_content":"e2","summary":[{"type":"summary_text","text":"hm"}]},
 {"type":"message","role":"assistant","phase":"final_answer","content":[{"type":"output_text","text":"done"}]}]`

func responsesStream(output, final string) string {
	var items []json.RawMessage
	_ = json.Unmarshal([]byte(output), &items)
	var b strings.Builder
	ev := func(s string, a ...any) { fmt.Fprintf(&b, "data: "+s+"\n\n", a...) }
	for i, raw := range items {
		var it rsOutputItem
		_ = json.Unmarshal(raw, &it)
		compact, _ := json.Marshal(raw)
		if it.Type == "function_call" {
			ev(`{"type":"response.output_item.added","output_index":%d,"item":%s}`, i, compact)
		}
		for _, p := range it.Content {
			ev(`{"type":"response.output_text.delta","output_index":%d,"delta":%q}`, i, p.Text)
		}
		ev(`{"type":"response.output_item.done","output_index":%d,"item":%s}`, i, compact)
	}
	compact, _ := json.Marshal(json.RawMessage(final))
	ev(`{"type":"response.completed","response":{"status":"completed","output":%s}}`, compact)
	return b.String()
}

// The Responses API wants items back in order, phase included.
func TestResponsesReplayKeepsOrderAndPhase(t *testing.T) {
	want := []any{
		map[string]any{"role": "user", "content": "x"},
		map[string]any{"type": "reasoning", "encrypted_content": "e1", "summary": []any{}},
		map[string]any{"role": "assistant", "content": "looking", "phase": "commentary"},
		map[string]any{"type": "function_call", "call_id": "a", "name": "wx", "arguments": "{}"},
		map[string]any{"type": "reasoning", "encrypted_content": "e2", "summary": []any{map[string]any{"type": "summary_text", "text": "hm"}}},
		map[string]any{"role": "assistant", "content": "done", "phase": "final_answer"},
	}
	for _, stream := range []bool{false, true} {
		body := `{"status":"completed","output":` + phasedResponses + `}`
		if stream {
			body = responsesStream(phasedResponses, phasedResponses)
		}
		c := m2Client(t, FormatOpenAI, "openai", body, stream)
		c.model = "gpt-5.6"
		res, _ := m2Run(t, c, m2Req(), stream)
		_, input := buildResponsesInput(&ChatRequest{Messages: []Message{{Role: RoleUser, Content: "x"}, res.AssistantMessage()}})
		b, _ := json.Marshal(input)
		var got []any
		_ = json.Unmarshal(b, &got)
		if !reflect.DeepEqual(got, want) {
			t.Errorf("stream=%v\n got %s", stream, b)
		}
	}
}

// A terminal event that does not describe what was streamed is not trusted.
func TestResponsesPartialTerminalOutputHasNoLayout(t *testing.T) {
	for name, final := range map[string]string{
		"empty":           `[]`,
		"missing items":   `[{"type":"message","phase":"commentary","content":[{"type":"output_text","text":"looking"}]}]`,
		"renamed call":    strings.Replace(phasedResponses, `"call_id":"a"`, `"call_id":"z"`, 1),
		"different text":  strings.Replace(phasedResponses, `"done"`, `"finished"`, 1),
		"lost reasoning":  strings.Replace(phasedResponses, `"type":"reasoning"`, `"type":"other"`, 1),
		"non-string junk": strings.Replace(phasedResponses, `"text":"done"`, `"text":""`, 1),
	} {
		c := m2Client(t, FormatOpenAI, "openai", responsesStream(phasedResponses, final), true)
		c.model = "gpt-5.6"
		res, err := c.CallStream(context.Background(), m2Req(), func(Delta) error { return nil })
		if err != nil || res.Layout != nil || res.Content != "lookingdone" {
			t.Errorf("%s: layout %v content %q err %v", name, res.Layout, res.Content, err)
		}
	}
	// A phase of an unexpected type costs the phase, not the response.
	res, err := parseResponsesAPI([]byte(`{"status":"completed","output":[{"type":"message","phase":7,"content":[{"type":"output_text","text":"a"}]}]}`))
	if err != nil || res.Content != "a" || res.Layout != nil {
		t.Errorf("odd phase: %+v, %v", res, err)
	}
}
