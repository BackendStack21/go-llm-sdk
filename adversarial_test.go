package llm

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

// Defects found by an adversarial review: each test failed before its fix.

// Gateways word the rejection of thinking.type "disabled" in many ways; all
// must end in a request without the field, on every entry point.
func TestThinkingDisabledOnStrictGateways(t *testing.T) {
	for _, msg := range []string{
		"thinking: Extra inputs are not permitted",
		"This model does not support the thinking parameter",
		"Unknown parameter: 'thinking'",
		"thinking.type: 'disabled' is not available on this model; thinking is always on, lower output_config.effort instead",
	} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var m map[string]any
			_ = json.NewDecoder(r.Body).Decode(&m)
			if _, ok := m["thinking"]; ok {
				w.WriteHeader(400)
				fmt.Fprintf(w, `{"error":{"type":"invalid_request_error","message":%q}}`, msg)
				return
			}
			if strings.HasSuffix(r.URL.Path, "/count_tokens") {
				_, _ = io.WriteString(w, `{"input_tokens":7}`)
				return
			}
			_, _ = io.WriteString(w, m3Reply(FormatAnthropic))
		}))
		for _, op := range []string{"call", "stream", "count"} {
			c := newTestClient(t, ProviderConfig{ID: "gw", Format: FormatAnthropic, BaseURL: srv.URL, APIKey: "k"}, srv)
			if err := runOp(c, op, &ChatRequest{Messages: userMsgs(), Thinking: "disabled"}); err != nil {
				t.Errorf("%s %q: %v", op, msg, err)
			}
		}
		srv.Close()
	}
}

// A 400 that survives without the thinking field was not about it: nothing
// may be learned, or "disabled" would be ignored until the process restarts.
func TestUnrelated400DoesNotTeachThinkingOff(t *testing.T) {
	for msg, wantFirst := range map[string]int{
		"tool type computer_20250124 is not supported for model claude-x-thinking": 1,
		"tool x requires thinking":    1,
		"thinking: unknown parameter": 2, // tried without the field, still refused
	} {
		srv, sent := wireServer(t, 400, fmt.Sprintf(`{"error":{"type":"invalid_request_error","message":%q}}`, msg))
		c := newTestClient(t, ProviderConfig{ID: "anthropic", Format: FormatAnthropic, BaseURL: srv.URL, APIKey: "k"}, srv)
		for _, op := range []string{"call", "stream", "count"} {
			before := len(sent())
			if err := runOp(c, op, &ChatRequest{Messages: userMsgs(), Thinking: "disabled"}); err == nil {
				t.Fatal("want the provider's 400")
			}
			got := sent()[before:]
			if len(got) != wantFirst || got[0]["thinking"] == nil {
				t.Errorf("%s %q: %d requests, first thinking = %v", op, msg, len(got), got[0]["thinking"])
			}
		}
	}
}

func TestRedactEscapedAndOverlappingSecrets(t *testing.T) {
	for _, tc := range []struct{ key, header, text string }{
		{"abc/def+ghi/jkl==", "", `{"detail":"invalid api key abc\/def+ghi\/jkl=="}`},
		{"tok&en<secret>12345", "", `{"detail":"invalid api key tok\u0026en\u003csecret\u003e12345"}`},
		{`quo"te/&key"`, "", `{"detail":"quo\"te\/&key\""}`},
		{"sk-team01", "sk-team01-9f8e7d6c5b4a", `bad token sk-team01-9f8e7d6c5b4a`},
	} {
		pc := newProviderClient(ProviderConfig{ID: "gw", Format: FormatOpenAI, APIKey: tc.key, Headers: map[string]string{"X-Gateway-Token": tc.header}}, nil, nil)
		got := pc.redact(tc.text)
		want := map[bool]string{true: `bad token [redacted]`, false: `[redacted]"}`}[tc.header != ""]
		if !strings.HasSuffix(got, want) || strings.Contains(got, "ghi") || strings.Contains(got, "secret") || strings.Contains(got, "9f8e") {
			t.Errorf("%q: %s", tc.key, got)
		}
	}
	dummy := newProviderClient(ProviderConfig{ID: "gw", Format: FormatOpenAI, APIKey: "a&b"}, nil, nil)
	if got := dummy.redact(`a\u0026b`); got != `a\u0026b` {
		t.Errorf("a short dummy key must stay unmasked in every form: %s", got)
	}
}

// Rate limits worded like exhausted plans keep retrying and keep their type.
func TestRateLimitLookalikes(t *testing.T) {
	const quota = "You exceeded your current quota, please check your plan and billing details."
	details := func(id string) string {
		return `{"error":{"code":429,"status":"RESOURCE_EXHAUSTED","message":"` + quota + `","details":[{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[{"quotaId":"` + id + `"}]}]}}`
	}
	for _, tc := range []struct {
		name      string
		format    Format
		body      string
		attempts  int
		rateLimit bool
	}{
		{"reset time in a plain limit", FormatOpenAI, `{"error":{"message":"Too many requests. Your rate limit will reset at 12:00:05 UTC."}}`, 2, true},
		{"zai rate limit", FormatOpenAI, `{"error":{"code":"1302","message":"Rate limit reached for requests"}}`, 2, true},
		{"zai numeric code", FormatOpenAI, `{"error":{"code":1308,"message":"Usage limit reached for 5 hour"}}`, 1, false},
		{"zai plan window", FormatOpenAI, `{"error":{"code":"1316","message":"Usage limit reached for the past 5 hours"}}`, 1, false},
		{"openai empty balance", FormatOpenAI, `{"error":{"message":"` + quota + `"}}`, 1, false},
		{"gemini per minute", FormatGemini, details("GenerateRequestsPerMinutePerProjectPerModel-FreeTier"), 2, true},
		{"gemini per day", FormatGemini, details("GenerateRequestsPerDayPerProjectPerModel-FreeTier"), 1, true},
		{"gemini odd details", FormatGemini, `{"error":{"status":"RESOURCE_EXHAUSTED","message":"` + quota + `","details":"x"}}`, 2, true},
	} {
		srv, sent := wireServer(t, 429, tc.body)
		c := newTestClient(t, ProviderConfig{ID: "p", Format: tc.format, BaseURL: srv.URL, APIKey: "k"}, srv)
		c.pc.opts.retry = RetryPolicy{MaxAttempts: 2}
		_, err := c.Call(context.Background(), &ChatRequest{Messages: userMsgs()})
		var rl *RateLimitError
		if n := len(sent()); n != tc.attempts || errors.As(err, &rl) != tc.rateLimit {
			t.Errorf("%s: %d attempts, err = %T %v", tc.name, n, err, err)
		}
	}
}

// A finish reason that reports a provider failure is an error, not a short
// answer: retried when nothing was generated, else returned with the partial.
func TestProviderFailureFinishReasons(t *testing.T) {
	for _, reason := range []string{"network_error", "insufficient_system_resource", "error"} {
		for _, stream := range []bool{false, true} {
			for _, partial := range []string{"", "The answer is"} {
				name := fmt.Sprintf("%s/stream=%v/partial=%v", reason, stream, partial != "")
				calls := 0
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
					calls++
					content, finish := partial, reason
					if calls > 1 {
						content, finish = "ok", "stop"
					}
					if !stream {
						fmt.Fprintf(w, `{"id":"i","choices":[{"message":{"content":%q},"finish_reason":%q}]}`, content, finish)
						return
					}
					w.Header().Set("Content-Type", "text/event-stream")
					if content != "" {
						fmt.Fprintf(w, "data: {\"id\":\"i\",\"choices\":[{\"delta\":{\"content\":%q}}]}\n\n", content)
					}
					fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{},\"finish_reason\":%q}]}\n\ndata: [DONE]\n\n", finish)
				}))
				c := newTestClient(t, ProviderConfig{ID: "zai", Format: FormatOpenAI, BaseURL: srv.URL, APIKey: "k"}, srv)
				var res *ChatResult
				var err error
				if req := (&ChatRequest{Messages: userMsgs()}); stream {
					res, err = c.CallStream(context.Background(), req, func(Delta) error { return nil })
				} else {
					res, err = c.Call(context.Background(), req)
				}
				srv.Close()
				switch {
				case partial == "":
					if err != nil || calls != 2 || res.Content != "ok" {
						t.Errorf("%s: calls %d, res %+v, err %v", name, calls, res, err)
					}
				case err == nil || !strings.Contains(err.Error(), reason) || calls != 1 || res == nil ||
					res.Content != partial || res.FinishReason != "" || res.Meta.StopReason != reason:
					t.Errorf("%s: calls %d, res %+v, err %v", name, calls, res, err)
				}
			}
		}
	}
}

// Only Kimi's own API fixes the sampling of its models.
func TestKimiWeightsElsewhereKeepSampling(t *testing.T) {
	req := &ChatRequest{Messages: userMsgs(), Temperature: 0.2, TopP: 0.9}
	oa := buildOpenAIRequest(ProviderConfig{ID: "vllm", Format: FormatOpenAI}, req, "kimi-k2.5", false, true)
	if oa.Temperature == nil || oa.TopP == nil {
		t.Error("temperature / top_p dropped on another provider")
	}
}

// A 400 about a feature that needs thinking is the caller's to see. Omitting
// the field would succeed on models that think by default, so success of the
// retry proves nothing.
func TestThinkingConflictIsNotSwallowed(t *testing.T) {
	for _, tc := range []struct {
		msg   string
		extra string
	}{
		{"context_management.edits.0: clear_thinking_20251015 requires `thinking` to be enabled or adaptive", "context_management"},
		{"output_config.task_budget cannot be used when thinking is turned off; set thinking to adaptive", "output_config"},
		{"thinking.type disabled is not supported by shiny_feature", "shiny_feature"},
		{"Invalid beta: thinking must be adaptive for interleaved thinking", "context_management"},
		{"shiny edits not supported, thinking off", "context_management"},
	} {
		var sent []any
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var m map[string]any
			_ = json.NewDecoder(r.Body).Decode(&m)
			sent = append(sent, m["thinking"])
			if m[tc.extra] != nil && m["thinking"] != nil {
				w.WriteHeader(400)
				fmt.Fprintf(w, `{"error":{"type":"invalid_request_error","message":%q}}`, tc.msg)
				return
			}
			_, _ = io.WriteString(w, m3Reply(FormatAnthropic))
		}))
		c := newTestClient(t, ProviderConfig{ID: "anthropic", Format: FormatAnthropic, BaseURL: srv.URL, APIKey: "k"}, srv)
		err := runOp(c, "call", &ChatRequest{Messages: userMsgs(), Thinking: "disabled", Extra: map[string]any{tc.extra: map[string]any{"x": 1}}})
		if err == nil || !strings.Contains(err.Error(), "thinking") || len(sent) != 1 {
			t.Errorf("%q: err = %v, sent %v", tc.msg, err, sent)
		}
		if err := runOp(c, "call", &ChatRequest{Messages: userMsgs(), Thinking: "disabled"}); err != nil || sent[len(sent)-1] == nil {
			t.Errorf("%q: later request: err = %v, sent %v", tc.msg, err, sent)
		}
		srv.Close()
	}
}

// Buffered and streaming agree on what a failed finish reason returns, and
// nothing the provider sent with it is lost.
func TestFailedFinishShapes(t *testing.T) {
	const detail = `"finish_reason":"error","error":{"code":502,"message":"upstream overloaded, key sk-secret-1234"}`
	const usage = `"usage":{"prompt_tokens":3,"completion_tokens":2}`
	for _, tc := range []struct {
		name, buffered string
		stream         []string
		content        string
		calls          int
	}{
		{"text in the failing chunk", `{"choices":[{"message":{"content":"The answer is"},` + detail + `}],` + usage + `}`,
			[]string{`{"choices":[{"delta":{"content":"The answer is"},` + detail + `}]}`, `{"choices":[],` + usage + `}`, "[DONE]"}, "The answer is", 1},
		{"nothing generated", `{"choices":[{"message":{"content":""},` + detail + `}]}`,
			[]string{`{"choices":[{"delta":{},` + detail + `}]}`, "[DONE]"}, "", 2},
		{"a second finish reason", "",
			[]string{`{"choices":[{"delta":{"content":"The"},` + detail + `}]}`, `{"choices":[{"delta":{},"finish_reason":"stop"}]}`, "[DONE]"}, "The", 1},
		{"broken off after the failure", "",
			[]string{`{"choices":[{"delta":{"content":"The"},` + detail + `}]}`, `{broken`}, "The", 1},
	} {
		for _, stream := range []bool{false, true} {
			if !stream && tc.buffered == "" {
				continue
			}
			calls := 0
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				calls++
				if !stream {
					_, _ = io.WriteString(w, tc.buffered)
					return
				}
				w.Header().Set("Content-Type", "text/event-stream")
				for _, ev := range tc.stream {
					fmt.Fprintf(w, "data: %s\n\n", ev)
				}
			}))
			c := newTestClient(t, ProviderConfig{ID: "openrouter", Format: FormatOpenAI, BaseURL: srv.URL, APIKey: "sk-secret-1234"}, srv)
			c.pc.opts.retry = RetryPolicy{MaxAttempts: 2}
			var res *ChatResult
			var err error
			var seen string
			if stream {
				res, err = c.CallStream(context.Background(), &ChatRequest{Messages: userMsgs()}, func(d Delta) error { seen += d.Text; return nil })
			} else {
				res, err = c.Call(context.Background(), &ChatRequest{Messages: userMsgs()})
			}
			srv.Close()
			if !errors.Is(err, errGenerationFailed) || !strings.Contains(err.Error(), "upstream overloaded") || strings.Contains(err.Error(), "sk-secret") {
				t.Errorf("%s stream=%v: err = %v", tc.name, stream, err)
			}
			if calls != tc.calls || (res != nil) != (tc.content != "") || (stream && seen != tc.content) {
				t.Errorf("%s stream=%v: %d calls, res %+v, deltas %q", tc.name, stream, calls, res, seen)
				continue
			}
			if res != nil && (res.Content != tc.content || (tc.buffered != "" && res.Usage.CompletionTokens != 2)) {
				t.Errorf("%s stream=%v: res = %+v", tc.name, stream, res)
			}
		}
	}
}

// The final event's order is taken only when it describes the streamed text
// and reasoning, not merely the same number of bytes and items.
func TestResponsesLayoutIgnoresReorderedTerminal(t *testing.T) {
	msg := func(s, phase string) string {
		return fmt.Sprintf(`{"type":"message","phase":%q,"content":[{"type":"output_text","text":%q}]}`, phase, s)
	}
	think := func(sig string) string {
		return fmt.Sprintf(`{"type":"reasoning","encrypted_content":%q,"summary":[]}`, sig)
	}
	const call = `{"type":"function_call","call_id":"c1","name":"f","arguments":"{}"}`
	run := func(terminal ...string) []BlockRef {
		acc := newStreamAccum()
		for _, ev := range []string{
			`{"type":"response.output_item.done","output_index":0,"item":` + think("E1") + `}`,
			`{"type":"response.output_text.delta","output_index":1,"delta":"AAAA"}`,
			`{"type":"response.output_item.done","output_index":2,"item":` + call + `}`,
			`{"type":"response.output_item.done","output_index":3,"item":` + think("E2") + `}`,
			`{"type":"response.output_text.delta","output_index":4,"delta":"BB"}`,
			`{"type":"response.completed","response":{"status":"completed","output":[` + strings.Join(terminal, ",") + `]}}`,
		} {
			if _, _, err := mapResponsesStreamEvent([]byte(ev), acc); err != nil {
				t.Fatal(err)
			}
		}
		return acc.result().Layout
	}
	a, b := msg("AAAA", "commentary"), msg("BB", "final_answer")
	if got := run(think("E1"), a, call, think("E2"), b); len(got) != 5 {
		t.Errorf("matching order: layout = %v", got)
	}
	if got := run(think("E1"), b, call, think("E2"), a); got != nil {
		t.Errorf("texts swapped: layout = %v", got)
	}
	if got := run(think("E2"), a, call, think("E1"), b); got != nil {
		t.Errorf("reasoning swapped: layout = %v", got)
	}
}

// The caller's own beta header may be what the 400 is about; a message that
// plainly names the field first still falls back.
func TestThinkingOffWithCallerBeta(t *testing.T) {
	for msg, want := range map[string]bool{
		"shiny edits not supported, thinking off":  false,
		"thinking: Extra inputs are not permitted": true,
		"Unknown parameter: 'thinking'":            true,
	} {
		pc := newProviderClient(ProviderConfig{ID: "a", Format: FormatAnthropic}, nil, nil)
		s := pc.newThinkingOffStep(&ChatRequest{Thinking: "disabled", Headers: map[string]string{"Anthropic-Beta": "x"}}, "m")
		s.value()
		if got := s.rejected(&APIError{Status: 400, Message: msg}); got != want {
			t.Errorf("%q = %v, want %v", msg, got, want)
		}
	}
}

// An error envelope sent with status 200 is an error on every entry point,
// whatever its Content-Type says, and an empty model list from one is not
// cached.
func TestErrorEnvelopeAt200(t *testing.T) {
	for _, ct := range []string{"application/json", "Application/JSON; charset=utf-8", "application/problem+json", "text/plain", ""} {
		calls := 0
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			calls++
			w.Header()["Content-Type"] = []string{ct}
			if ct == "" {
				w.Header()["Content-Type"] = nil
			}
			_, _ = io.WriteString(w, `{"error":{"message":"no such voice for sk-secret-1234"}}`)
		}))
		s := newTestSDK(t, ProviderConfig{ID: "p", Format: FormatOpenAI, APIKey: "sk-secret-1234"}, srv)
		ctx := context.Background()
		p, err := s.Provider("p")
		if err != nil {
			t.Fatal(err)
		}
		for op, run := range map[string]func() error{
			"speak":      func() error { _, err := s.Speak(ctx, "p", "m", SpeakRequest{Text: "x", Voice: "v"}); return err },
			"transcribe": func() error { _, err := s.Transcribe(ctx, "p", "m", TranscribeRequest{Audio: []byte("a")}); return err },
			"transcribe text": func() error {
				_, err := s.Transcribe(ctx, "p", "m", TranscribeRequest{Audio: []byte("a"), Format: "text"})
				return err
			},
			"models":       func() error { _, err := p.ListModels(ctx); return err },
			"models again": func() error { _, err := p.ListModels(ctx); return err },
		} {
			before := calls
			err := run()
			var ae *APIError
			if !errors.As(err, &ae) || !strings.Contains(ae.Message, "no such voice") || strings.Contains(err.Error(), "sk-secret") || calls != before+1 {
				t.Errorf("%s, type %q: %d requests, err = %v", op, ct, calls-before, err)
			}
		}
		srv.Close()
	}
	if isErrorEnvelope([]byte(`{"text":"hi","error":null}`)) || isErrorEnvelope([]byte(`{"error":""}`)) ||
		isErrorEnvelope([]byte(`{"data":[],"error":{"code":0,"message":"success"}}`)) {
		t.Error("an empty error field is no error")
	}
}

// Bodies whose label and framing disagree, and silence before the first byte.
func TestStreamFraming(t *testing.T) {
	const sse = "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"
	stall := func(lead string) func(http.ResponseWriter, *http.Request, int) {
		return func(w http.ResponseWriter, r *http.Request, n int) {
			_, _ = io.WriteString(w, lead)
			w.(http.Flusher).Flush()
			if n == 1 {
				<-r.Context().Done()
				return
			}
			_, _ = io.WriteString(w, sse)
		}
	}
	send := func(s string) func(http.ResponseWriter, *http.Request, int) {
		return func(w http.ResponseWriter, _ *http.Request, _ int) { _, _ = io.WriteString(w, s) }
	}
	slow := func(w http.ResponseWriter, _ *http.Request, _ int) {
		for range 6 { // keepalives outlast the idle limit
			_, _ = io.WriteString(w, "\n")
			w.(http.Flusher).Flush()
			time.Sleep(50 * time.Millisecond)
		}
		_, _ = io.WriteString(w, sse)
	}
	slowJSON := func(w http.ResponseWriter, _ *http.Request, _ int) {
		w.(http.Flusher).Flush()
		time.Sleep(300 * time.Millisecond)
		_, _ = io.WriteString(w, m3Reply(FormatOpenAI))
	}
	for _, tc := range []struct {
		name, ctype string
		body        func(http.ResponseWriter, *http.Request, int)
		calls       int
		learned     bool
		err         string
	}{
		{"many blank lines first", "", send(strings.Repeat("\n", 300) + sse), 1, false, ""},
		{"silence, labelled", "text/event-stream", stall(""), 2, false, ""},
		{"silence after a blank line", "text/event-stream", stall("\n\n"), 2, false, ""},
		{"keepalive blank lines", "text/event-stream", slow, 1, false, ""},
		// Possibly a buffered reply still being generated: cutting it off
		// would lose it and pay for another.
		{"unlabelled JSON may be silent", "", slowJSON, 1, true, ""},
		{"declared JSON may be silent", "application/json", slowJSON, 1, true, ""},
		{"JSON labelled as a stream", "text/event-stream", send(m3Reply(FormatOpenAI)), 1, false, ""},
		{"error labelled as a stream", "text/event-stream", send(`{"error":{"message":"model overloaded"}}`), 1, false, "model overloaded"},
	} {
		calls := 0
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			calls++
			w.Header()["Content-Type"] = []string{tc.ctype}
			if tc.ctype == "" {
				w.Header()["Content-Type"] = nil
			}
			_, _ = io.Copy(io.Discard, r.Body)
			tc.body(w, r, calls)
		}))
		c := newTestClient(t, ProviderConfig{ID: "p", Format: FormatOpenAI, BaseURL: srv.URL, APIKey: "k"}, srv)
		c.pc.opts.idle = 150 * time.Millisecond
		res, err := c.CallStream(context.Background(), &ChatRequest{Messages: userMsgs()}, func(Delta) error { return nil })
		if tc.err != "" {
			if err == nil || !strings.Contains(err.Error(), tc.err) {
				t.Errorf("%s: err = %v", tc.name, err)
			}
		} else if err != nil || res.Content != "ok" {
			t.Errorf("%s: res = %+v, err = %v", tc.name, res, err)
		}
		if calls != tc.calls || c.pc.learn.forceBuffered.Load() != tc.learned {
			t.Errorf("%s: %d requests, buffered learned = %v", tc.name, calls, c.pc.learn.forceBuffered.Load())
		}
		srv.Close()
	}
}
