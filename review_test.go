package llm

import (
	"context"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
	"time"
)

// runOp drives one of the entry points that send a thinking field.
func runOp(c *ChatClient, op string, req *ChatRequest) error {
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

// Stepping down from thinking.type "disabled" replaces a request that could
// never succeed, so it must work whatever the attempt budget and quirks are.
func TestThinkingOffFallbackIsFree(t *testing.T) {
	for _, op := range []string{"call", "stream", "count"} {
		for model, want := range map[string][]string{
			"always-on": {"disabled", "omitted"},
			"neither":   {"disabled", "between_tools", "omitted"},
		} {
			h := &thinkingModelServer{}
			srv := httptest.NewServer(h)
			t.Cleanup(srv.Close)
			sdk := New(WithRetryPolicy(RetryPolicy{MaxAttempts: 1}),
				// WithQuirks replaces the built-in quirks wholesale.
				WithProvider("anthropic", WithAPIKey("k"), WithBaseURL(srv.URL), WithQuirks(Quirks{AnthropicInlineSystem: true})))
			c, err := sdk.Chat("anthropic", model)
			if err != nil {
				t.Fatal(err)
			}
			if err := runOp(c, op, &ChatRequest{Messages: userMsgs(), Thinking: "disabled"}); err != nil {
				t.Errorf("%s %s: %v", op, model, err)
			}
			if got := h.take(); !reflect.DeepEqual(got, want) {
				t.Errorf("%s %s: sent %v, want %v", op, model, got, want)
			}
		}
	}
}

// CountTokens never sends Extra, so the caller's own thinking object must
// not stop it from learning about the one it did send.
func TestCountTokensLearnsDespiteExtraThinking(t *testing.T) {
	h := &thinkingModelServer{}
	srv := httptest.NewServer(h)
	t.Cleanup(srv.Close)
	c := newTestClient(t, ProviderConfig{ID: "anthropic", Format: FormatAnthropic, BaseURL: srv.URL, APIKey: "k"}, srv)
	c.model = "always-on"
	req := &ChatRequest{Messages: userMsgs(), Thinking: "disabled", Extra: map[string]any{"thinking": map[string]any{"type": "adaptive"}}}
	if err := runOp(c, "count", req); err != nil {
		t.Fatal(err)
	}
	if req.Extra == nil {
		t.Error("the caller's request was modified")
	}
}

// A dropped (empty) assistant turn must not leave a system entry in a
// position the API rejects.
func TestInlineSystemNextToDroppedTurn(t *testing.T) {
	user := Message{Role: RoleUser, Content: "u"}
	sys := Message{Role: RoleSystem, Content: "s"}
	empty := Message{Role: RoleAssistant, Content: " \n"}
	for name, tc := range map[string]struct {
		msgs []Message
		ok   bool
	}{
		"user follows":      {[]Message{user, sys, empty, user}, false},
		"system follows":    {[]Message{user, sys, empty, sys}, false},
		"nothing follows":   {[]Message{user, sys, empty}, true},
		"assistant follows": {[]Message{user, sys, empty, {Role: RoleAssistant, Content: "a"}}, true},
	} {
		_, err := inlineSystemWire(t, true, tc.msgs...)
		var ce *ConfigError
		if (err == nil) != tc.ok || (!tc.ok && (!errors.As(err, &ce) || !strings.Contains(err.Error(), "message 1:"))) {
			t.Errorf("%s: err = %v, want ok=%v", name, err, tc.ok)
		}
	}
}

// x-should-retry: false ends the ladder, but a 429 stays a rate limit and
// keeps the server's delay; exhausted billing is not one.
func TestUnretriedRateLimitKeepsHint(t *testing.T) {
	for _, op := range []string{"call", "stream"} {
		srv, hits := statusServer(t, 429, map[string]string{"X-Should-Retry": "false", "Retry-After": "60"}, `{"error":{"message":"slow down"}}`)
		c := newTestClient(t, ProviderConfig{ID: "p", Format: FormatOpenAI, BaseURL: srv.URL, APIKey: "k"}, srv)
		err := runOp(c, op, &ChatRequest{Messages: userMsgs()})
		var rl *RateLimitError
		if !errors.As(err, &rl) || rl.RetryAfter != time.Minute || rl.Attempts != 1 || hits.Load() != 1 {
			t.Errorf("%s: %v after %d requests", op, err, hits.Load())
		}
		srv, _ = statusServer(t, 429, nil, `{"error":{"code":"insufficient_quota","message":"x"}}`)
		c = newTestClient(t, ProviderConfig{ID: "p", Format: FormatOpenAI, BaseURL: srv.URL, APIKey: "k"}, srv)
		if err := runOp(c, op, &ChatRequest{Messages: userMsgs()}); errors.As(err, &rl) {
			t.Errorf("%s: exhausted billing reported as a rate limit: %v", op, err)
		}
	}
}

// Strict mode wants a closed schema; a tool without parameters gets one.
func TestStrictToolWithoutParameters(t *testing.T) {
	const closed = `{"type":"object","properties":{},"additionalProperties":false}`
	for _, tc := range []struct {
		format     Format
		model, key string
		loose      any
	}{
		{FormatOpenAI, "gpt-4o", "parameters", nil},
		{FormatOpenAI, "gpt-5.6", "parameters", nil},
		{FormatAnthropic, "claude", "input_schema", map[string]any{"type": "object"}},
	} {
		for _, strict := range []bool{true, false} {
			m, _ := buildBody(t, tc.format, tc.model, &ChatRequest{Messages: userMsgs(), Thinking: "high", Tools: []ToolDef{{Name: "now", Strict: strict}}})
			tool := m["tools"].([]any)[0].(map[string]any)
			if fn, ok := tool["function"].(map[string]any); ok {
				tool = fn
			}
			if strict {
				jsonEq(t, tc.model, tool[tc.key], closed)
			} else if !reflect.DeepEqual(tool[tc.key], tc.loose) {
				t.Errorf("%s: loose schema = %v, want %v", tc.model, tool[tc.key], tc.loose)
			}
		}
	}
}

// net/http puts the request URL in every transport error and masks only the
// password: a token used as the user name would reach the caller's logs.
func TestTransportErrorsHideCredentials(t *testing.T) {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	dead := l.Addr().String()
	_ = l.Close()
	const key = "sk-very-secret"
	// A server that answers garbage: net/http quotes it in the error.
	garbage := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		conn, _, err := w.(http.Hijacker).Hijack()
		if err != nil {
			return
		}
		_, _ = io.WriteString(conn, "rejected "+key+"\r\n\r\n")
		_ = conn.Close()
	}))
	t.Cleanup(garbage.Close)
	for _, base := range []string{"http://gw-tok@" + dead, "http://me:pw@" + dead, garbage.URL} {
		for _, op := range []string{"call", "stream"} {
			var events []string
			sdk := New(WithRetryPolicy(RetryPolicy{MaxAttempts: 1}),
				WithAttemptObserver(func(ev AttemptEvent) { events = append(events, ev.Err.Error()) }),
				WithProvider("openai", WithAPIKey(key), WithBaseURL(base)))
			c, err := sdk.Chat("openai", "m")
			if err != nil {
				t.Fatal(err)
			}
			err = runOp(c, op, &ChatRequest{Messages: userMsgs()})
			if err == nil || len(events) != 1 {
				t.Fatalf("%s %s: err %v, events %v", base, op, err, events)
			}
			for _, s := range append(events, err.Error()) {
				if strings.Contains(s, "gw-tok") || strings.Contains(s, "me:") || strings.Contains(s, key) {
					t.Errorf("%s: credential in %q", op, s)
				}
			}
		}
	}
}

// A gateway can echo the base URL's own credentials.
func TestBaseURLCredentialsAreRedacted(t *testing.T) {
	pc := newProviderClient(ProviderConfig{ID: "p", BaseURL: "https://gateway-user:p%40ssw0rd-1@h"}, nil, nil)
	if got := pc.redact("bad gateway-user / p@ssw0rd-1 / p%40ssw0rd-1"); got != "bad [redacted] / [redacted] / [redacted]" {
		t.Errorf("got %q", got)
	}
}
