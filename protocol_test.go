package llm

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
)

// thinkingModelServer mimics Anthropic's per-model rules for turning
// thinking off: accepts reports whether a thinking value is allowed, and
// everything else gets the 400 text for that model.
type thinkingModelServer struct {
	mu   sync.Mutex
	seen []string // thinking value of every request ("omitted" when absent)
}

func (s *thinkingModelServer) take() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := s.seen
	s.seen = nil
	return out
}

func (s *thinkingModelServer) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	b, _ := io.ReadAll(r.Body)
	var req struct {
		Model    string
		Stream   bool
		Thinking *struct{ Type string }
	}
	_ = json.Unmarshal(b, &req)
	th := "omitted"
	if req.Thinking != nil {
		th = req.Thinking.Type
	}
	s.mu.Lock()
	s.seen = append(s.seen, th)
	s.mu.Unlock()
	reject := func(msg string) {
		w.WriteHeader(400)
		fmt.Fprintf(w, `{"type":"error","error":{"type":"invalid_request_error","message":%q}}`, msg)
	}
	switch {
	case req.Model == "always-on" && th == "disabled":
		reject(`"thinking.type.disabled" is not supported for this model.`)
	case req.Model == "between" && th == "disabled":
		reject(`To turn thinking off on this model, send "thinking": {"type": "between_tools"} instead of {"type": "disabled"}.`)
	case req.Model == "neither" && th == "disabled":
		reject(`thinking: use "between_tools", not "disabled"`)
	case req.Model == "neither" && th == "between_tools":
		reject(`thinking.type: "between_tools" is not supported here`)
	case req.Model == "unrelated":
		reject(`max_tokens: too large`)
	case strings.HasSuffix(r.URL.Path, "/count_tokens"):
		_, _ = io.WriteString(w, `{"input_tokens":7}`)
	case req.Stream:
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\ndata: {\"type\":\"message_stop\"}\n\n")
	default:
		_, _ = io.WriteString(w, m3Reply(FormatAnthropic))
	}
}

// Omitting the field leaves thinking on for models that think by default, so
// "disabled" is sent — and each model that refuses it teaches the provider
// once what to send instead.
func TestAnthropicThinkingDisabled(t *testing.T) {
	for _, op := range []string{"call", "stream", "count"} {
		h := &thinkingModelServer{}
		srv := httptest.NewServer(h)
		t.Cleanup(srv.Close)
		c := newTestClient(t, ProviderConfig{ID: "anthropic", Format: FormatAnthropic, BaseURL: srv.URL, APIKey: "k"}, srv)
		var learned []LearnKind
		c.pc.opts.observer = func(ev LearnEvent) { learned = append(learned, ev.Kind) }
		run := func(model string) error {
			c.model = model
			req := &ChatRequest{Messages: userMsgs(), Thinking: "disabled"}
			var err error
			switch op {
			case "call":
				_, err = c.Call(context.Background(), req)
			case "stream":
				_, err = c.CallStream(context.Background(), req, func(Delta) error { return nil })
			default:
				_, err = c.CountTokens(context.Background(), req)
			}
			return err
		}
		for _, tc := range []struct {
			model         string
			first, second []string
			events        int
		}{
			{"plain", []string{"disabled"}, []string{"disabled"}, 0},
			{"always-on", []string{"disabled", "omitted"}, []string{"omitted"}, 1},
			{"between", []string{"disabled", "between_tools"}, []string{"between_tools"}, 1},
			{"neither", []string{"disabled", "between_tools", "omitted"}, []string{"omitted"}, 1},
		} {
			learned = nil
			for i, want := range [][]string{tc.first, tc.second} {
				if err := run(tc.model); err != nil {
					t.Errorf("%s %s #%d: %v", op, tc.model, i, err)
				}
				if got := h.take(); !reflect.DeepEqual(got, want) {
					t.Errorf("%s %s #%d: sent %v, want %v", op, tc.model, i, got, want)
				}
			}
			if len(learned) != tc.events {
				t.Errorf("%s %s: %v learned, want %d events", op, tc.model, learned, tc.events)
			}
		}
		var ae *APIError
		if err := run("unrelated"); !errors.As(err, &ae) || len(h.take()) != 1 {
			t.Errorf("%s: an unrelated 400 must surface at once: %v", op, err)
		}
	}
}

func TestThinkingTypeRejected(t *testing.T) {
	for msg, want := range map[string]bool{
		`"thinking.type.disabled" is not supported for this model.`: true,
		`thinking is not supported on this model`:                   true,
		`"thinking.type.disabled" is not supported for this model. Use "thinking.type.adaptive" and "output_config.effort" to control thinking.`:                true,
		`To turn thinking off on this model, send "thinking": {"type": "between_tools"} instead of {"type": "disabled"}. Effort and messages.0 are unaffected.`: true,
		`output_config.effort 'xhigh' is not supported when thinking is disabled on this model. Use effort 'high' or below, or enable thinking.`:                false,
		`thinking.type: "disabled" cannot be combined with effort xhigh`:                                                                                        false,
		`messages.1.content.0: thinking blocks cannot be modified; disabled in this turn`:                                                                       false,
		`max_tokens: too large`:                              false,
		`thinking: Extra inputs are not permitted`:           true,
		`This model does not support the thinking parameter`: true,
		`thinking.type: 'disabled' is not available on this model; lower output_config.effort instead`:                     true,
		`tool type computer_20250124 is not supported for model claude-x-thinking`:                                         false,
		`thinking.type: Input should be 'enabled' or 'adaptive'`:                                                           true,
		`thinking.type "disabled" is not supported with this model`:                                                        true,
		"context_management.edits.0: clear_thinking_20251015 requires `thinking` to be enabled or adaptive":                false,
		`output_config.task_budget cannot be used when thinking is turned off; set thinking to adaptive`:                   false,
		"betas: interleaved-thinking-2025-05-14 requires thinking; remove the beta or enable `thinking`":                   false,
		`thinking: "disabled" is not supported together with context editing`:                                              false,
		`max_tokens must be greater than thinking.budget_tokens`:                                                           false,
		`tools.0: unsupported option, thinking is off`:                                                                     false,
		`thinking: Input tag 'disabled' found using 'type' does not match any of the expected tags: 'adaptive', 'enabled'`: true,
		`#/thinking/type: disabled is not a valid enum value, please reformat your input`:                                  true,
		`thinking.type 'disabled' is not supported with claude-opus-5-5`:                                                   true,
		`Thinking cannot be disabled when using claude-opus-5-5`:                                                           true,
		`Invalid value for thinking.type: must be enabled or adaptive`:                                                     true,
		`Extended thinking is required for this model`:                                                                     true,
		`clear_thinking_20251015 strategy is not supported: thinking must be on`:                                           false,
		`tool x is not available when thinking is disabled`:                                                                false,
	} {
		if got := thinkingTypeRejected(strings.ToLower(msg), anthropicOffDisabled, "claude-Opus-5-5", nil, false); got != want {
			t.Errorf("%q = %v, want %v", msg, got, want)
		}
	}
}

// Concurrent calls all find the value the model takes, and it is learned once.
func TestThinkingOffConcurrentCalls(t *testing.T) {
	h := &thinkingModelServer{}
	srv := httptest.NewServer(h)
	t.Cleanup(srv.Close)
	c := newTestClient(t, ProviderConfig{ID: "anthropic", Format: FormatAnthropic, BaseURL: srv.URL, APIKey: "k"}, srv)
	c.model = "neither"
	var events atomic.Int32
	c.pc.opts.observer = func(LearnEvent) { events.Add(1) }
	var wg sync.WaitGroup
	for i := range 30 {
		wg.Go(func() {
			if err := runOp(c, []string{"call", "stream", "count"}[i%3], &ChatRequest{Messages: userMsgs(), Thinking: "disabled"}); err != nil {
				t.Error(err)
			}
		})
	}
	wg.Wait()
	if n := events.Load(); n != 1 {
		t.Errorf("learn events = %d, want 1", n)
	}
	h.take()
	if err := runOp(c, "call", &ChatRequest{Messages: userMsgs(), Thinking: "disabled"}); err != nil {
		t.Fatal(err)
	}
	if got := h.take(); !reflect.DeepEqual(got, []string{"omitted"}) {
		t.Errorf("after learning: sent %v", got)
	}
}

// The learned value only steps down, and only on success.
func TestThinkingOffStep(t *testing.T) {
	pc := newProviderClient(ProviderConfig{ID: "a", Format: FormatAnthropic}, nil, nil)
	req := &ChatRequest{Model: "m", Thinking: "disabled"}
	between := &APIError{Status: 400, Message: `thinking: send "between_tools" instead of "disabled"`}
	fast, slow := pc.newThinkingOffStep(req, ""), pc.newThinkingOffStep(req, "")
	for _, s := range []*thinkingOffStep{fast, slow} {
		if s.value() != anthropicOffDisabled || !s.rejected(between) || s.value() != anthropicOffBetweenTools {
			t.Fatalf("step = %+v", s)
		}
	}
	if got := pc.thinkingOff(req, "m"); got != anthropicOffDisabled {
		t.Errorf("shared before any success: %q", got)
	}
	if !fast.rejected(&APIError{Status: 400, Message: "thinking: unknown parameter"}) {
		t.Fatal("want a second step")
	}
	if fast.value() != anthropicOffOmit || fast.rejected(between) {
		t.Error("omitting the field is the last step")
	}
	fast.accepted()
	slow.accepted() // must not bring between_tools back
	if got := pc.thinkingOff(req, "m"); got != anthropicOffOmit {
		t.Errorf("learned %q, want omitted", got)
	}
	own := pc.newThinkingOffStep(&ChatRequest{Model: "m2", Thinking: "disabled", Extra: map[string]any{"thinking": map[string]any{"type": "disabled"}}}, "")
	if own.value(); own.rejected(between) {
		t.Error("the caller's own thinking object must not teach the SDK")
	}
}

func inlineSystemWire(t *testing.T, on bool, msgs ...Message) (map[string]any, error) {
	t.Helper()
	b, err := buildAnthropicRequestQ(&ChatRequest{Messages: msgs}, "claude", false, Quirks{AnthropicInlineSystem: on}, anthropicOffOmit)
	if err != nil {
		return nil, err
	}
	return decodeMap(t, b), nil
}

func TestAnthropicInlineSystem(t *testing.T) {
	sys := func(s string) Message { return Message{Role: RoleSystem, Content: s} }
	user := Message{Role: RoleUser, Content: "u"}
	asst := Message{Role: RoleAssistant, Content: "a", ToolCalls: []ToolCall{{ID: "1", Name: "f"}}}
	tool := Message{Role: RoleTool, ToolCallID: "1", Content: "r"}
	roles := func(m map[string]any) (out []string) {
		for _, x := range m["messages"].([]any) {
			out = append(out, x.(map[string]any)["role"].(string))
		}
		return out
	}
	m, err := inlineSystemWire(t, true, sys("base"), user, sys("s1"), sys(""), sys("s2"), asst, tool, sys("s3"))
	if err != nil {
		t.Fatal(err)
	}
	if got := roles(m); !reflect.DeepEqual(got, []string{"user", "system", "assistant", "user", "system"}) {
		t.Errorf("roles = %v", got)
	}
	jsonEq(t, "leading system", m["system"], `[{"type":"text","text":"base"}]`)
	jsonEq(t, "inline", m["messages"].([]any)[1], `{"role":"system","content":[{"type":"text","text":"s1"},{"type":"text","text":"s2"}]}`)

	for name, msgs := range map[string][]Message{
		"after assistant": {user, {Role: RoleAssistant, Content: "a"}, sys("s")},
		"before user":     {user, sys("s"), user},
	} {
		var ce *ConfigError
		if _, err := inlineSystemWire(t, true, msgs...); !errors.As(err, &ce) {
			t.Errorf("%s: err = %v, want ConfigError", name, err)
		}
		if m, err := inlineSystemWire(t, false, msgs...); err != nil || m["system"] == nil {
			t.Errorf("%s: without the quirk it folds into system: %v %v", name, m, err)
		}
	}
}

func TestStrictToolsOnWire(t *testing.T) {
	req := func(strict bool) *ChatRequest {
		r := m2Req()
		r.Tools[0].Strict = strict
		return r
	}
	for _, strict := range []bool{true, false} {
		want := any(nil) // absent when unset
		if strict {
			want = true
		}
		oa, _ := buildBody(t, FormatOpenAI, "gpt-4o", req(strict))
		rs, _ := buildBody(t, FormatOpenAI, "gpt-5.6", req(strict))
		an, _ := buildBody(t, FormatAnthropic, "claude", req(strict))
		first := func(m map[string]any) map[string]any { return m["tools"].([]any)[0].(map[string]any) }
		if got := first(oa)["function"].(map[string]any)["strict"]; got != want {
			t.Errorf("chat strict = %v, want %v", got, want)
		}
		if got := first(rs)["strict"]; got != want {
			t.Errorf("responses strict = %v, want %v", got, want)
		}
		if got := first(an)["strict"]; got != want {
			t.Errorf("anthropic strict = %v, want %v", got, want)
		}
	}
}

func TestXHighThinking(t *testing.T) {
	req := func(tools bool) *ChatRequest {
		r := m2Req()
		r.Thinking = "xhigh"
		if !tools {
			r.Tools = nil
		}
		return r
	}
	oa := buildOpenAIRequest(ProviderConfig{Quirks: Quirks{ReasoningEffort: true}}, req(false), "gpt-5.6", false, false)
	if oa.ReasoningEffort != "xhigh" {
		t.Errorf("chat effort = %q", oa.ReasoningEffort)
	}
	glm := buildOpenAIRequest(ProviderConfig{Quirks: Quirks{ReasoningEffort: true, ThinkingObject: true}}, req(false), "glm-5.3", false, false)
	if glm.ReasoningEffort != "max" || glm.Thinking.Type != "enabled" {
		t.Errorf("glm = %q %+v", glm.ReasoningEffort, glm.Thinking)
	}
	if rs := buildResponsesRequest(req(true), "gpt-5.6", false); rs.Reasoning.Effort != "xhigh" {
		t.Errorf("responses effort = %q", rs.Reasoning.Effort)
	}
	if g := geminiThinkingConfig("xhigh", 0); g == nil || g.ThinkingBudget != 24576 {
		t.Errorf("gemini = %+v", g)
	}
}

func TestGPT6RequestShape(t *testing.T) {
	r := buildOpenAIRequest(ProviderConfig{}, &ChatRequest{Messages: userMsgs(), MaxTokens: 5, Temperature: 0.5}, "gpt-6.2-sol", false, false)
	if r.MaxCompletionTokens != 5 || r.MaxTokens != 0 || r.Temperature != nil {
		t.Errorf("gpt-6 got the legacy parameters: %+v", r)
	}
}

func TestAnthropicListModelsReportsLimits(t *testing.T) {
	srv, _ := statusServer(t, 200, nil, `{"has_more":false,"data":[
	 {"id":"a","display_name":"A","created_at":"2026-01-02T03:04:05Z","max_input_tokens":1000000,"max_tokens":128000,"capabilities":{
	   "vision":{"supported":true},"batch":{"supported":false},"note":"text","list":[1],
	   "thinking":{"supported":true,"types":{"adaptive":{"supported":true},"enabled":{"supported":false}}}}},
	 {"id":"b","max_input_tokens":"junk","capabilities":[1]},
	 {"id":"c","max_input_tokens":null,"capabilities":null}]}`)
	c := newTestClient(t, ProviderConfig{ID: "anthropic", Format: FormatAnthropic, BaseURL: srv.URL, APIKey: "k"}, srv)
	ms, err := c.pc.listModels(context.Background())
	if err != nil || len(ms) != 3 {
		t.Fatalf("%v, %v", ms, err)
	}
	if a := ms[0]; a.ContextWindow != 1000000 || a.MaxOutputTokens != 128000 ||
		!reflect.DeepEqual(a.Capabilities, []string{"thinking", "thinking.types.adaptive", "vision"}) {
		t.Errorf("a = %+v", a)
	}
	for _, m := range ms[1:] {
		if m.ContextWindow != 0 || m.MaxOutputTokens != 0 || m.Capabilities != nil {
			t.Errorf("unreported data must stay zero: %+v", m)
		}
	}
	// Hostile nesting is cut off, not followed.
	deep := []byte(strings.Repeat(`{"x":`, 5000) + `{"supported":true}` + strings.Repeat(`}`, 5000))
	if got := anthropicCapabilities(deep); got != nil {
		t.Errorf("deep = %v", got)
	}
}

// Gemini 3 issues call ids and matches responses by them; ids Gemini never
// issued stay off the wire.
func TestGeminiCallIDs(t *testing.T) {
	const body = `{"candidates":[{"finishReason":"STOP","content":{"parts":[
	 {"functionCall":{"id":"fc-1","name":"wx","args":{"c":"P"}},"thoughtSignature":"sig"},
	 {"functionCall":{"id":"fc-2","name":"wx","args":{"c":"L"}}},
	 {"functionCall":{"name":"wx"}}]}}]}`
	wire := func(turn Message) (calls, resps []any) {
		msgs := []Message{{Role: RoleUser, Content: "x"}, turn}
		for _, tc := range turn.ToolCalls {
			msgs = append(msgs, Message{Role: RoleTool, ToolCallID: tc.ID, ToolName: tc.Name, Content: "ok"})
		}
		b, err := buildGeminiRequest(&ChatRequest{Messages: msgs}, "g", false)
		if err != nil {
			t.Fatal(err)
		}
		cs := decodeMap(t, b)["contents"].([]any)
		ids := func(c any, key string) (out []any) {
			for _, p := range c.(map[string]any)["parts"].([]any) {
				out = append(out, p.(map[string]any)[key].(map[string]any)["id"])
			}
			return out
		}
		return ids(cs[1], "functionCall"), ids(cs[2], "functionResponse")
	}
	for _, stream := range []bool{false, true} {
		b := body
		if stream {
			b = "data: " + strings.ReplaceAll(body, "\n", "") + "\n\n"
		}
		res, _ := m2Run(t, m2Client(t, FormatGemini, "gemini", b, stream), m2Req(), stream)
		want := []any{"fc-1", "fc-2", nil}
		if res.ToolCalls[0].ID != "fc-1" || res.ToolCalls[2].ID != "call_2" {
			t.Errorf("stream=%v: ids %+v", stream, res.ToolCalls)
		}
		if calls, resps := wire(res.AssistantMessage()); !reflect.DeepEqual(calls, want) || !reflect.DeepEqual(resps, want) {
			t.Errorf("stream=%v: calls %v responses %v, want %v", stream, calls, resps, want)
		}
	}
	foreign := Message{Role: RoleAssistant, ToolCalls: []ToolCall{{ID: "toolu_1", Name: "wx"}}}
	if calls, resps := wire(foreign); calls[0] != nil || resps[0] != nil {
		t.Errorf("foreign id sent: %v %v", calls, resps)
	}
	textSigned := Message{Role: RoleAssistant, ThinkingSignature: "s", ToolCalls: []ToolCall{{ID: "fc-9", Name: "wx"}}}
	if calls, _ := wire(textSigned); calls[0] != "fc-9" {
		t.Errorf("signed turn lost its id: %v", calls)
	}
}

// The provider's own stop reason is reported verbatim next to the canonical
// one, which stays "" for reasons without an equivalent.
func TestMetaStopReason(t *testing.T) {
	for _, tc := range []struct {
		name           string
		format         Format
		model          string
		body, sse      string
		raw, canonical string
	}{
		{"openai", FormatOpenAI, "m", `{"choices":[{"message":{"content":"a"},"finish_reason":"weird"}]}`,
			"data: {\"choices\":[{\"delta\":{\"content\":\"a\"},\"finish_reason\":\"weird\"}]}\n\ndata: [DONE]\n\n", "weird", ""},
		{"anthropic", FormatAnthropic, "m", `{"content":[{"type":"text","text":"a"}],"stop_reason":"pause_turn"}`,
			"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"pause_turn\"}}\n\ndata: {\"type\":\"message_stop\"}\n\n", "pause_turn", ""},
		{"gemini", FormatGemini, "m", `{"candidates":[{"content":{"parts":[{"text":"a"}]},"finishReason":"MALFORMED_FUNCTION_CALL"}]}`,
			"data: {\"candidates\":[{\"finishReason\":\"MALFORMED_FUNCTION_CALL\"}]}\n\n", "MALFORMED_FUNCTION_CALL", ""},
		{"gemini blocked", FormatGemini, "m", `{"promptFeedback":{"blockReason":"SAFETY"}}`,
			"data: {\"promptFeedback\":{\"blockReason\":\"SAFETY\"}}\n\n", "SAFETY", FinishContentFilter},
		{"responses", FormatOpenAI, "gpt-5.6", `{"status":"completed","output":[]}`,
			"data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n\n", "completed", FinishStop},
		{"responses incomplete", FormatOpenAI, "gpt-5.6", `{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[]}`,
			"data: {\"type\":\"response.incomplete\",\"response\":{\"status\":\"incomplete\",\"incomplete_details\":{\"reason\":\"max_output_tokens\"}}}\n\n", "max_output_tokens", FinishLength},
	} {
		for _, stream := range []bool{false, true} {
			b := tc.body
			if stream {
				b = tc.sse
			}
			c := m2Client(t, tc.format, "p", b, stream)
			c.model = tc.model
			res, _ := m2Run(t, c, m2Req(), stream)
			if res.Meta.StopReason != tc.raw || res.FinishReason != tc.canonical {
				t.Errorf("%s stream=%v: raw %q canonical %q, want %q %q", tc.name, stream, res.Meta.StopReason, res.FinishReason, tc.raw, tc.canonical)
			}
		}
	}
}
