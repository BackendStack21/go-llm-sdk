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
	"sync"
	"testing"
)

// Wire contract of the built-in OpenAI-format providers, checked through the
// registry: DeepSeek, Z.ai GLM, Kimi and OpenRouter.

// wireServer answers every request with status and body and records the
// decoded request bodies.
func wireServer(t *testing.T, status int, body string) (*httptest.Server, func() []map[string]any) {
	t.Helper()
	var mu sync.Mutex
	var got []map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var m map[string]any
		_ = json.Unmarshal(raw, &m)
		mu.Lock()
		got = append(got, m)
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = io.WriteString(w, body)
	}))
	t.Cleanup(srv.Close)
	return srv, func() []map[string]any {
		mu.Lock()
		defer mu.Unlock()
		return append([]map[string]any(nil), got...)
	}
}

const okCompletion = `{"choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`

func builtinChat(t *testing.T, srv *httptest.Server, provider, model string) *ChatClient {
	t.Helper()
	fastBackoff(t)
	cc, err := New(WithProvider(provider, WithFormat(FormatOpenAI), WithBaseURL(srv.URL), WithAPIKey("sk-test-0123456789"))).Chat(provider, model)
	if err != nil {
		t.Fatal(err)
	}
	return cc
}

func TestGateways_ThinkingOnWire(t *testing.T) {
	enabled := map[string]any{"type": "enabled"}
	disabled := map[string]any{"type": "disabled"}
	for _, tc := range []struct {
		provider, model, thinking   string
		budget                      int
		wantThinking, wantReasoning any
		wantEffort                  any
	}{
		{provider: "deepseek", model: "deepseek-v4-pro"},
		{provider: "deepseek", model: "deepseek-v4-pro", thinking: "enabled", wantThinking: enabled},
		{provider: "deepseek", model: "deepseek-flash", thinking: "disabled", wantThinking: disabled},
		{provider: "deepseek", model: "deepseek-flash", thinking: "low", wantThinking: enabled, wantEffort: "low"},
		{provider: "deepseek", model: "deepseek-flash", thinking: "medium", wantThinking: enabled, wantEffort: "high"},
		{provider: "deepseek", model: "deepseek-flash", thinking: "xhigh", wantThinking: enabled, wantEffort: "max"},
		{provider: "deepseek", model: "deepseek-flash", thinking: "max", wantThinking: enabled, wantEffort: "max"},

		{provider: "zai", model: "glm-5.4", thinking: "disabled", wantThinking: enabled, wantEffort: "low"},
		{provider: "zai", model: "glm-5.4", thinking: "medium", wantThinking: enabled, wantEffort: "high"},
		{provider: "zai", model: "glm-5.4", thinking: "xhigh", wantThinking: enabled, wantEffort: "max"},
		{provider: "zai", model: "glm-5.2", thinking: "disabled", wantThinking: disabled},

		{provider: "kimi", model: "kimi-k3.1-pro"},
		{provider: "kimi", model: "kimi-k3.1-pro", thinking: "enabled"},
		{provider: "kimi", model: "kimi-k3.1-pro", thinking: "disabled", wantEffort: "low"},
		{provider: "kimi", model: "kimi-k3", thinking: "medium", wantEffort: "high"},
		{provider: "kimi", model: "kimi-k3", thinking: "xhigh", wantEffort: "max"},
		{provider: "kimi", model: "kimi-k3.2-flash", thinking: "medium", wantEffort: "medium"},
		{provider: "kimi", model: "Kimi-K3.2-Flash", thinking: "xhigh", wantEffort: "xhigh"},
		{provider: "kimi", model: "kimi-k2.6", thinking: "disabled", wantThinking: disabled},
		{provider: "kimi", model: "kimi-k2.6", thinking: "high", wantThinking: enabled},
		{provider: "kimi", model: "kimi-k2.7-code", thinking: "disabled", wantThinking: enabled},
		{provider: "kimi", model: "moonshot-v1-8k", thinking: "high"},

		{provider: "openrouter", model: "z-ai/glm-5.4"},
		{provider: "openrouter", model: "z-ai/glm-5.4", thinking: "enabled", wantReasoning: map[string]any{"enabled": true}},
		{provider: "openrouter", model: "z-ai/glm-5.4", thinking: "disabled", wantReasoning: map[string]any{"effort": "none"}},
		{provider: "openrouter", model: "z-ai/glm-5.4", thinking: "disabled", budget: 2000, wantReasoning: map[string]any{"effort": "none"}},
		{provider: "openrouter", model: "z-ai/glm-5.4", thinking: "xhigh", wantReasoning: map[string]any{"effort": "xhigh"}},
		{provider: "openrouter", model: "z-ai/glm-5.4", thinking: "high", budget: 2000, wantReasoning: map[string]any{"max_tokens": 2000.0}},
	} {
		t.Run(fmt.Sprintf("%s/%s/%s/%d", tc.provider, tc.model, tc.thinking, tc.budget), func(t *testing.T) {
			srv, sent := wireServer(t, 200, okCompletion)
			_, err := builtinChat(t, srv, tc.provider, tc.model).Call(context.Background(), &ChatRequest{
				Thinking: tc.thinking, ThinkingBudget: tc.budget,
				Messages: []Message{{Role: RoleUser, Content: "hi"}},
			})
			if err != nil {
				t.Fatal(err)
			}
			m := sent()[0]
			for k, want := range map[string]any{"thinking": tc.wantThinking, "reasoning": tc.wantReasoning, "reasoning_effort": tc.wantEffort, "include_reasoning": nil} {
				if !reflect.DeepEqual(m[k], want) {
					t.Errorf("%s = %v, want %v", k, m[k], want)
				}
			}
		})
	}
}

// Kimi fixes the sampling parameters of its reasoning models and, like
// OpenRouter, deprecated max_tokens.
func TestGateways_SamplingAndTokenLimit(t *testing.T) {
	for _, tc := range []struct {
		provider, model, limit string
		sampling               bool
	}{
		{"kimi", "kimi-k3", "max_completion_tokens", false},
		{"kimi", "kimi-k3.2-flash", "max_completion_tokens", false},
		{"kimi", "kimi-k2.6", "max_completion_tokens", false},
		{"kimi", "kimi-k2.7-code", "max_completion_tokens", false},
		{"kimi", "moonshot-v1-8k", "max_completion_tokens", true},
		{"openrouter", "z-ai/glm-5.4", "max_completion_tokens", true},
		{"zai", "glm-5.4", "max_tokens", true},
		{"deepseek", "deepseek-flash", "max_tokens", true},
	} {
		t.Run(tc.provider+"/"+tc.model, func(t *testing.T) {
			srv, sent := wireServer(t, 200, okCompletion)
			_, err := builtinChat(t, srv, tc.provider, tc.model).Call(context.Background(), &ChatRequest{
				MaxTokens: 100, Temperature: 0.3, TopP: 0.9,
				Messages: []Message{{Role: RoleUser, Content: "hi"}},
			})
			if err != nil {
				t.Fatal(err)
			}
			m := sent()[0]
			for _, k := range []string{"max_tokens", "max_completion_tokens"} {
				if _, ok := m[k]; ok != (k == tc.limit) {
					t.Errorf("%s present = %v, want %v", k, ok, k == tc.limit)
				}
			}
			for _, k := range []string{"temperature", "top_p"} {
				if _, ok := m[k]; ok != tc.sampling {
					t.Errorf("%s present = %v, want %v", k, ok, tc.sampling)
				}
			}
		})
	}
}

// A model that always thinks rejects reasoning_effort "none", so a 400 about
// the field must surface instead of pinning "none" for the whole provider.
func TestGateways_NoneEffortNotLearnedForAlwaysThinkingModels(t *testing.T) {
	for _, tc := range []struct {
		provider, model string
		wantCalls       int
	}{
		{"kimi", "kimi-k3", 1},
		{"zai", "glm-5.4", 1},
		{"deepseek", "deepseek-flash", 2},
	} {
		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/stream=%v", tc.model, stream), func(t *testing.T) {
				srv, sent := wireServer(t, 400, `{"error":{"message":"invalid reasoning_effort"}}`)
				cc := builtinChat(t, srv, tc.provider, tc.model)
				req := &ChatRequest{Thinking: "high", Tools: []ToolDef{{Name: "f"}}, Messages: []Message{{Role: RoleUser, Content: "hi"}}}
				var err error
				if stream {
					_, err = cc.CallStream(context.Background(), req, func(Delta) error { return nil })
				} else {
					_, err = cc.Call(context.Background(), req)
				}
				var apiErr *APIError
				if !errors.As(err, &apiErr) || apiErr.Status != 400 {
					t.Fatalf("err = %v, want the provider's 400", err)
				}
				if n := len(sent()); n != tc.wantCalls {
					t.Errorf("requests = %d, want %d", n, tc.wantCalls)
				}
			})
		}
	}
}

func TestGateways_FinishReasons(t *testing.T) {
	for raw, want := range map[string]string{
		"sensitive":                     FinishContentFilter,
		"model_context_window_exceeded": FinishLength,
		"network_error":                 "",
		"insufficient_system_resource":  "",
		"error":                         "",
	} {
		res, err := parseOpenAIResponse([]byte(`{"choices":[{"message":{"content":"x"},"finish_reason":"` + raw + `"}]}`))
		if err != nil || res.FinishReason != want || res.Meta.StopReason != raw {
			t.Errorf("%s: finish %q stop %q err %v, want %q", raw, res.FinishReason, res.Meta.StopReason, err, want)
		}
	}
}

func TestGateways_CacheWriteTokens(t *testing.T) {
	for _, tc := range []struct {
		name, usage string
		want        Usage
	}{
		{"read and write", `{"prompt_tokens":100,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":60,"cache_write_tokens":30}}`,
			Usage{PromptTokens: 10, CompletionTokens: 5, CacheReadTokens: 60, CacheCreationTokens: 30, CachedTokens: 60, CacheReported: true}},
		{"write only", `{"prompt_tokens":100,"prompt_tokens_details":{"cached_tokens":0,"cache_write_tokens":100}}`,
			Usage{CacheCreationTokens: 100, CacheReported: true}},
		{"larger than the prompt", `{"prompt_tokens":10,"prompt_tokens_details":{"cache_write_tokens":11}}`,
			Usage{PromptTokens: 10, CacheReported: true}},
		{"also under the Anthropic name", `{"prompt_tokens":100,"cache_creation_input_tokens":30,"prompt_tokens_details":{"cache_write_tokens":30}}`,
			Usage{PromptTokens: 70, CacheCreationTokens: 30, CacheReported: true}},
	} {
		var u oaRespUsage
		if err := json.Unmarshal([]byte(tc.usage), &u); err != nil {
			t.Fatal(err)
		}
		if got := usageFromOpenAI(&u); got != tc.want {
			t.Errorf("%s: %+v, want %+v", tc.name, got, tc.want)
		}
	}
}

// Exhausted accounts and plan windows fail fast; ordinary limits retry.
func TestGateways_ExhaustedQuotaFailsFast(t *testing.T) {
	for _, tc := range []struct {
		name, body string
		wantCalls  int
	}{
		{"kimi balance", `{"error":{"type":"exceeded_current_quota_error","message":"Your account is suspended, please check your plan and billing details"}}`, 1},
		{"zai plan window", `{"error":{"code":"1308","message":"Usage limit reached for 5 hour. Your limit will reset at 2026-12-24 18:00:00"}}`, 1},
		{"kimi rate limit", `{"error":{"type":"rate_limit_reached_error","message":"max RPM: 3"}}`, 8},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv, sent := wireServer(t, 429, tc.body)
			_, err := builtinChat(t, srv, "kimi", "kimi-k3").Call(context.Background(), &ChatRequest{Messages: []Message{{Role: RoleUser, Content: "hi"}}})
			if err == nil {
				t.Fatal("want an error")
			}
			if n := len(sent()); n != tc.wantCalls {
				t.Errorf("requests = %d, want %d", n, tc.wantCalls)
			}
		})
	}
}

func TestGateways_OpenRouterModelListing(t *testing.T) {
	srv, _ := wireServer(t, 200, `{"data":[
		{"id":"a/b","name":"A: B","context_length":1000,"top_provider":{"max_completion_tokens":200},"supported_parameters":["tools","reasoning"]},
		{"id":"c/d","name":null,"context_length":5,"top_provider":{"max_completion_tokens":null},"supported_parameters":"odd"},
		{"id":"e/f","top_provider":"odd"}]}`)
	p, err := New(WithProvider("openrouter", WithFormat(FormatOpenAI), WithBaseURL(srv.URL), WithAPIKey("sk-test-0123456789"))).Provider("openrouter")
	if err != nil {
		t.Fatal(err)
	}
	got, err := p.ListModels(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	want := []Model{
		{ID: "a/b", DisplayName: "A: B", ContextWindow: 1000, MaxOutputTokens: 200, Capabilities: []string{"tools", "reasoning"}},
		{ID: "c/d", ContextWindow: 5},
		{ID: "e/f"},
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("models = %+v\nwant %+v", got, want)
	}
}
