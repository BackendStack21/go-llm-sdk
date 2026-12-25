package llm

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

const testSecret = "sk-live-0123456789abcdef"

// statusServer answers every request with the given status, headers and body
// and counts the hits.
func statusServer(t *testing.T, status int, hdr map[string]string, body string) (*httptest.Server, *atomic.Int32) {
	t.Helper()
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		for k, v := range hdr {
			w.Header().Set(k, v)
		}
		w.WriteHeader(status)
		_, _ = io.WriteString(w, body)
	}))
	t.Cleanup(srv.Close)
	return srv, &hits
}

// noSecret fails if any layer of err's chain prints the secret.
func noSecret(t *testing.T, err error) {
	t.Helper()
	if err == nil {
		t.Fatal("want an error")
	}
	for e := err; e != nil; e = errors.Unwrap(e) {
		if strings.Contains(e.Error(), testSecret) || strings.Contains(fmt.Sprintf("%+v", e), testSecret) {
			t.Errorf("credential leaked by %T: %v", e, e)
		}
	}
	if !strings.Contains(err.Error(), redactedMark) {
		t.Errorf("err = %v, want the echoed key masked", err)
	}
}

// Providers echo the key they rejected; it must not survive in any error.
func TestCredentialsNeverReachErrors(t *testing.T) {
	formats := map[Format]string{
		FormatOpenAI:    `{"error":{"message":"Incorrect API key provided: ` + testSecret + `","code":"` + testSecret + `"}}`,
		FormatAnthropic: `{"type":"error","error":{"type":"authentication_error","message":"bad key ` + testSecret + `"}}`,
		FormatGemini:    `{"error":{"message":"bad key ` + testSecret + `","status":"UNAUTHENTICATED"}}`,
	}
	for format, body := range formats {
		for name, raw := range map[string]string{
			"json": body, "plain": "denied for " + testSecret,
			// The preview cut lands inside the key.
			"split by the preview cut": strings.Repeat("x", maxErrorBodyPreview-10) + testSecret,
		} {
			t.Run(string(format)+"/"+name, func(t *testing.T) {
				srv, _ := statusServer(t, 401, nil, raw)
				c := newTestClient(t, ProviderConfig{ID: "p", Format: format, BaseURL: srv.URL, APIKey: testSecret}, srv)
				_, err := c.Call(context.Background(), m2Req())
				if name == "split by the preview cut" {
					if err == nil || strings.Contains(err.Error(), testSecret[:8]) {
						t.Errorf("err leaks part of the key: %v", err)
					}
					return
				}
				noSecret(t, err)
				_, err = c.CallStream(context.Background(), m2Req(), func(Delta) error { return nil })
				noSecret(t, err)
				_, err = c.pc.listModels(context.Background())
				noSecret(t, err)
			})
		}
	}
}

// Error envelopes inside a 2xx body and stream error events are provider
// text too, and credential-like custom headers are credentials.
func TestCredentialsNeverReachErrorsIn2xx(t *testing.T) {
	const env = `{"error":{"message":"upstream rejected ` + testSecret + `"}}`
	cfg := func(url string) ProviderConfig {
		return ProviderConfig{ID: "p", Format: FormatOpenAI, BaseURL: url, APIKey: "unrelated-key",
			Headers: map[string]string{"X-Gateway-Token": "Bearer " + testSecret, "X-Title": "upstream"}}
	}
	srv, _ := statusServer(t, 200, map[string]string{"Content-Type": "application/json"}, env)
	_, err := newTestClient(t, cfg(srv.URL), srv).Call(context.Background(), m2Req())
	noSecret(t, err)
	if !strings.Contains(err.Error(), "upstream rejected") {
		t.Errorf("a non-credential header value was masked: %v", err)
	}
	sse, _ := statusServer(t, 200, map[string]string{"Content-Type": "text/event-stream"},
		"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: "+env+"\n\n")
	_, err = newTestClient(t, cfg(sse.URL), sse).CallStream(context.Background(), m2Req(), func(Delta) error { return nil })
	noSecret(t, err)
}

func TestLearnEventMasksKey(t *testing.T) {
	var msgs []string
	srv, _ := statusServer(t, 400, nil, `{"error":{"message":"streaming is not supported for key `+testSecret+`"}}`)
	c := newTestClient(t, ProviderConfig{ID: "p", Format: FormatOpenAI, BaseURL: srv.URL, APIKey: testSecret}, srv)
	c.pc.opts.observer = func(ev LearnEvent) { msgs = append(msgs, ev.Message) }
	_, _ = c.CallStream(context.Background(), m2Req(), func(Delta) error { return nil })
	if len(msgs) != 1 || strings.Contains(msgs[0], testSecret) {
		t.Errorf("learn events = %q, want one masked message", msgs)
	}
}

func TestProviderStringHidesURLCredentials(t *testing.T) {
	for url, want := range map[string]string{
		"https://user:hunter2@gw.test/v1": "https://redacted@gw.test/v1",
		"https://tok3n@gw.test/v1":        "https://redacted@gw.test/v1",
		"https://gw.test/v1":              "https://gw.test/v1",
		"https://user:hunter2@gw.test/%z": "[malformed]",
	} {
		s := fmt.Sprintf("%v %#v", ProviderConfig{ID: "p", BaseURL: url}, ProviderConfig{ID: "p", BaseURL: url})
		if strings.Contains(s, "hunter2") || strings.Contains(s, "tok3n") || !strings.Contains(s, want) {
			t.Errorf("String() = %q, want %q", s, want)
		}
	}
}

func TestBaseURLNeedsHost(t *testing.T) {
	for _, u := range []string{"https://", "http:///v1", "https://:8080/v1"} {
		if err := validateProviderConfig(ProviderConfig{ID: "p", Format: FormatOpenAI, BaseURL: u}); err == nil {
			t.Errorf("%q accepted, want a ConfigError", u)
		}
	}
}

// A key with a trailing newline can never be sent: fail at once, naming the
// header and not the value, instead of walking the whole retry ladder.
func TestUnsendableHeaderFailsFast(t *testing.T) {
	srv, hits := statusServer(t, 200, nil, m3Reply(FormatOpenAI))
	for name, cfg := range map[string]ProviderConfig{
		"key":          {APIKey: testSecret + "\n"},
		"header value": {APIKey: "good-key-123", Headers: map[string]string{"X-Team": testSecret + "\r\nX-Evil: 1"}},
		"header name":  {APIKey: "good-key-123", Headers: map[string]string{"X Team": testSecret}},
	} {
		t.Run(name, func(t *testing.T) {
			cfg.ID, cfg.Format, cfg.BaseURL = "p", FormatOpenAI, srv.URL
			c := newTestClient(t, cfg, srv)
			check := func(err error) {
				t.Helper()
				var ce *ConfigError
				if !errors.As(err, &ce) || strings.Contains(err.Error(), testSecret) {
					t.Errorf("err = %v, want a ConfigError without the value", err)
				}
			}
			_, err := c.Call(context.Background(), m2Req())
			check(err)
			_, err = c.CallStream(context.Background(), m2Req(), func(Delta) error { return nil })
			check(err)
			_, err = c.pc.listModels(context.Background())
			check(err)
			_, err = c.pc.speak(context.Background(), "tts", SpeakRequest{Text: "a", Voice: "b"})
			check(err)
			_, err = c.pc.transcribe(context.Background(), "stt", TranscribeRequest{Audio: []byte{1}})
			check(err)
		})
	}
	if n := hits.Load(); n != 0 {
		t.Errorf("server hit %d times, want 0", n)
	}
}

func TestRetryHint(t *testing.T) {
	for _, tc := range []struct {
		ms, secs string
		want     time.Duration
	}{
		{"250", "9", 250 * time.Millisecond},
		{"1.5", "", 1500 * time.Microsecond},
		{"", "0.5", 500 * time.Millisecond},
		{"", " 3 ", 3 * time.Second},
		{"junk", "2", 2 * time.Second},
		{"0", "2", 2 * time.Second},
		{"-4", "", 0},
		{"NaN", "NaN", 0},
		{"Inf", "", maxRetryAfter},
		{"1e300", "", maxRetryAfter},
		{"", "", 0},
	} {
		h := http.Header{}
		h.Set("Retry-After-Ms", tc.ms)
		h.Set("Retry-After", tc.secs)
		if got := retryHint(h, time.Now()); got != tc.want {
			t.Errorf("ms=%q secs=%q: %v, want %v", tc.ms, tc.secs, got, tc.want)
		}
	}
}

// x-should-retry overrides the status, both ways and on both ladders.
func TestShouldRetryHeader(t *testing.T) {
	for _, tc := range []struct {
		status   int
		header   string
		body     string
		wantHits int32
	}{
		{503, "false", `{}`, 1},
		{429, "false", `{}`, 1},
		{409, "true", `{}`, 3},
		{409, "", `{}`, 1},
		{503, "", `{}`, 3},
		{400, "true", `{}`, 1}, // 400 stays with the learn-once fallbacks
		{429, "true", `{"error":{"message":"m","code":"insufficient_quota"}}`, 1},
	} {
		for _, stream := range []bool{false, true} {
			srv, hits := statusServer(t, tc.status, map[string]string{"X-Should-Retry": tc.header}, tc.body)
			c := newTestClient(t, ProviderConfig{ID: "p", Format: FormatOpenAI, BaseURL: srv.URL, APIKey: "k"}, srv)
			c.pc.opts.retry = RetryPolicy{MaxAttempts: 3}
			var err error
			if stream {
				_, err = c.CallStream(context.Background(), m2Req(), func(Delta) error { return nil })
			} else {
				_, err = c.Call(context.Background(), m2Req())
			}
			var ae *APIError
			if !errors.As(err, &ae) || ae.Status != tc.status || hits.Load() != tc.wantHits {
				t.Errorf("%d %q stream=%v: %d hits, err %v; want %d hits", tc.status, tc.header, stream, hits.Load(), err, tc.wantHits)
			}
		}
	}
}

// An Anthropic spend cap looks like a rate limit but lasts until the month
// ends.
func TestAnthropicSpendLimitIsPermanent(t *testing.T) {
	body := func(details string) string {
		return `{"type":"error","error":{"type":"rate_limit_error","message":"limit reached","details":` + details + `}}`
	}
	for details, wantHits := range map[string]int32{
		`{"error_code":"enforced_spend_limit_reached"}`: 1,
		`{"error_code":"other"}`:                        3,
		`"text"`:                                        3,
	} {
		srv, hits := statusServer(t, 429, nil, body(details))
		c := newTestClient(t, ProviderConfig{ID: "p", Format: FormatAnthropic, BaseURL: srv.URL, APIKey: "k"}, srv)
		c.pc.opts.retry = RetryPolicy{MaxAttempts: 3}
		_, err := c.Call(context.Background(), m2Req())
		var ae *APIError
		if !errors.As(err, &ae) || hits.Load() != wantHits || ae.Message != "limit reached" {
			t.Errorf("%s: %d hits, err %v; want %d hits", details, hits.Load(), err, wantHits)
		}
	}
}

// A 4xx whose body dies mid-read is still that 4xx, not a transport error to
// retry.
func TestTruncatedErrorBodyKeepsStatus(t *testing.T) {
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.Header().Set("Content-Length", "1000")
		w.WriteHeader(403)
		_, _ = io.WriteString(w, "forbidden")
	}))
	t.Cleanup(srv.Close)
	c := newTestClient(t, ProviderConfig{ID: "p", Format: FormatOpenAI, BaseURL: srv.URL, APIKey: "k"}, srv)
	_, err := c.Call(context.Background(), m2Req())
	var ae *APIError
	if !errors.As(err, &ae) || ae.Status != 403 || ae.Message != "forbidden" || hits.Load() != 1 {
		t.Errorf("err = %v after %d hits, want one APIError 403", err, hits.Load())
	}
}

// A stream that never ends is cut at the size cap, once.
func TestStreamSizeCap(t *testing.T) {
	old := maxStreamSize
	maxStreamSize = 64 << 10
	t.Cleanup(func() { maxStreamSize = old })
	for name, delta := range map[string]string{
		"after output":  `{"choices":[{"delta":{"content":"` + strings.Repeat("a", 1000) + `"}}]}`,
		"before output": `{"choices":[],"padding":"` + strings.Repeat("a", 1000) + `"}`,
	} {
		t.Run(name, func(t *testing.T) {
			var hits atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				hits.Add(1)
				w.Header().Set("Content-Type", "text/event-stream")
				for r.Context().Err() == nil {
					if _, err := io.WriteString(w, "data: "+delta+"\n\n"); err != nil {
						return
					}
				}
			}))
			t.Cleanup(srv.Close)
			c := newTestClient(t, ProviderConfig{ID: "p", Format: FormatOpenAI, BaseURL: srv.URL, APIKey: "k"}, srv)
			res, err := c.CallStream(context.Background(), m2Req(), func(Delta) error { return nil })
			if !errors.Is(err, errStreamTooLarge) || hits.Load() != 1 {
				t.Fatalf("err = %v after %d hits, want errStreamTooLarge once", err, hits.Load())
			}
			if name == "after output" && (res == nil || len(res.Content) == 0 || len(res.Content) > maxStreamSize) {
				t.Errorf("want the bounded partial result, got %+v", res)
			}
		})
	}
}

// allocated reports the bytes fn allocates.
func allocated(fn func()) uint64 {
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	fn()
	runtime.ReadMemStats(&after)
	return after.TotalAlloc - before.TotalAlloc
}

// Decoding cost must grow with the body, not with its square: 200k parts
// took 26 s (Responses) and 41 s (signature deltas) before. Repeated string
// concatenation shows up as bytes allocated, which unlike time does not
// depend on the machine: ~3 GB for these sizes against a 160 MB bound.
func TestDecodingIsLinear(t *testing.T) {
	const n, perItem = 20_000, 8 << 10
	t.Run("responses parts", func(t *testing.T) {
		part := `{"type":"output_text","text":"0123456789012345"},{"type":"refusal","refusal":"0123456789012345"}`
		body := []byte(`{"status":"completed","output":[{"type":"message","content":[` + strings.Repeat(part+",", n-1) + part + `]}]}`)
		var res *ChatResult
		var err error
		got := allocated(func() { res, err = parseResponsesAPI(body) })
		if err != nil || len(res.Content) != n*16 || len(res.Refusal) != n*16 {
			t.Fatalf("parse: %v", err)
		}
		if got > n*perItem {
			t.Errorf("%d parts allocated %d MB", n, got>>20)
		}
	})
	t.Run("signature deltas", func(t *testing.T) {
		acc := newStreamAccum()
		ev := []byte(`{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"0123456789012345"}}`)
		got := allocated(func() {
			for range n {
				if _, _, err := mapAnthropicStreamEvent(ev, acc); err != nil {
					t.Fatal(err)
				}
			}
		})
		res := acc.result()
		if len(res.ThinkingSignature) != n*16 || res.ThinkingBlocks[0].Signature != res.ThinkingSignature {
			t.Fatalf("signature length %d", len(res.ThinkingSignature))
		}
		if got > n*perItem {
			t.Errorf("%d deltas allocated %d MB", n, got>>20)
		}
	})
}

// Replaying a call with broken arguments names the message and the call.
func TestInvalidReplayedArguments(t *testing.T) {
	req := func(args string) *ChatRequest {
		return &ChatRequest{Messages: []Message{
			{Role: RoleUser, Content: "x"},
			{Role: RoleAssistant, ToolCalls: []ToolCall{{ID: "a", Name: "wx", Arguments: args}}},
			{Role: RoleTool, ToolCallID: "a", ToolName: "wx", Content: "ok"},
		}}
	}
	for _, format := range []Format{FormatAnthropic, FormatGemini} {
		_, err := m3Chat(t, format, req(`{"city":`))
		var ce *ConfigError
		if !errors.As(err, &ce) || !strings.Contains(err.Error(), "message 1 tool call 0 (wx)") {
			t.Errorf("%s: err = %v, want a ConfigError naming the call", format, err)
		}
		if _, err := m3Chat(t, format, req(" ")); err != nil {
			t.Errorf("%s: blank arguments must mean no arguments: %v", format, err)
		}
	}
}

func decodeMap(t *testing.T, b []byte) map[string]any {
	t.Helper()
	var m map[string]any
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatalf("decode %s: %v", b, err)
	}
	return m
}
