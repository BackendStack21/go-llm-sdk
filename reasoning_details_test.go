package llm

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"runtime"
	"strings"
	"testing"
)

func jsonAny(t *testing.T, raw []byte) any {
	t.Helper()
	var v any
	if err := json.Unmarshal(raw, &v); err != nil {
		t.Fatalf("invalid JSON %q: %v", raw, err)
	}
	return v
}

// The array comes back whole: signatures, encrypted entries, unknown types
// and unknown fields, in order.
func TestReasoningDetails_BufferedRoundTrip(t *testing.T) {
	const details = `[{"type":"reasoning.text","text":"think <b>","signature":"sig","id":"r1","format":"anthropic-claude-v1","index":0},
		{"type":"reasoning.encrypted","data":"opaque","id":null,"index":1},
		{"type":"reasoning.server_tool_call","tool_name":"web","arguments":{"q":1}},
		{"type":"reasoning.future","x":12345678901234567890}]`
	srv, sent := wireServer(t, 200, `{"choices":[{"message":{"role":"assistant","content":"","reasoning":"think <b>","reasoning_details":`+details+`,
		"tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}`)
	cc := builtinChat(t, srv, "openrouter", "anthropic/claude")
	tools := []ToolDef{{Name: "f"}}
	msgs := []Message{{Role: RoleUser, Content: "hi"}}
	res, err := cc.Call(context.Background(), &ChatRequest{Messages: msgs, Tools: tools})
	if err != nil {
		t.Fatal(err)
	}
	if res.ReasoningContent != "think <b>" {
		t.Errorf("ReasoningContent = %q", res.ReasoningContent)
	}
	turn := res.AssistantMessage()
	res.ReasoningDetails[0] = 'X' // the message owns its copy
	msgs = append(msgs, turn, Message{Role: RoleTool, ToolCallID: "c1", Content: "r"})
	if _, err := cc.Call(context.Background(), &ChatRequest{Messages: msgs, Tools: tools}); err != nil {
		t.Fatal(err)
	}
	am := sent()[1]["messages"].([]any)[1].(map[string]any)
	if !reflect.DeepEqual(am["reasoning_details"], jsonAny(t, []byte(details))) {
		t.Errorf("replayed reasoning_details = %v", am["reasoning_details"])
	}
	if _, ok := am["reasoning_content"]; ok {
		t.Error("reasoning_content must not accompany reasoning_details")
	}
	if !strings.Contains(string(turn.ReasoningDetails), "12345678901234567890") {
		t.Error("numbers must keep their exact text")
	}
}

// Providers that never documented the field do not receive it.
func TestReasoningDetails_ReplayNeedsQuirk(t *testing.T) {
	srv, sent := wireServer(t, 200, okCompletion)
	for _, id := range []string{"deepseek", "zai", "kimi"} {
		if _, err := builtinChat(t, srv, id, "m").Call(context.Background(), &ChatRequest{Messages: []Message{
			{Role: RoleUser, Content: "a"},
			{Role: RoleAssistant, Content: "b", ReasoningContent: "r", ReasoningDetails: json.RawMessage(`[{"type":"reasoning.text"}]`)},
			{Role: RoleUser, Content: "c"},
		}}); err != nil {
			t.Fatal(err)
		}
	}
	for i, m := range sent() {
		am := m["messages"].([]any)[1].(map[string]any)
		if _, ok := am["reasoning_details"]; ok || am["reasoning_content"] != "r" {
			t.Errorf("request %d: assistant = %v", i, am)
		}
	}
}

func TestReasoningDetails_StreamAssembly(t *testing.T) {
	for _, tc := range []struct {
		name   string
		chunks []string // reasoning_details of successive chunks
		want   string
	}{
		{"none", []string{`null`, `[]`, `"odd"`, `[null,3]`}, ``},
		{"text then signature", []string{
			`[{"type":"reasoning.text","text":"a","index":0,"format":"f","signature":null}]`,
			`[{"type":"reasoning.text","text":"b","index":0}]`,
			`[{"type":"reasoning.text","signature":"s","index":0}]`,
		}, `[{"type":"reasoning.text","text":"ab","index":0,"format":"f","signature":"s"}]`},
		{"two blocks by index", []string{
			`[{"type":"reasoning.text","text":"a","index":0}]`, `[{"type":"reasoning.text","text":"b","index":1}]`,
		}, `[{"type":"reasoning.text","text":"a","index":0},{"type":"reasoning.text","text":"b","index":1}]`},
		{"text after a signature is a new block", []string{
			`[{"type":"reasoning.text","text":"a","signature":"s"}]`, `[{"type":"reasoning.text","text":"b"}]`,
		}, `[{"type":"reasoning.text","text":"a","signature":"s"},{"type":"reasoning.text","text":"b"}]`},
		{"signature without text", []string{`[{"type":"reasoning.text","signature":"s"}]`}, `[{"type":"reasoning.text","signature":"s"}]`},
		{"summaries by id, encrypted whole", []string{
			`[{"type":"reasoning.summary","summary":"a","id":"1"}]`, `[{"type":"reasoning.summary","summary":"b","id":"1"}]`,
			`[{"type":"reasoning.summary","summary":"c","id":"2"}]`,
			`[{"type":"reasoning.encrypted","data":"x","index":0},{"type":"reasoning.encrypted","data":"y","index":0}]`,
		}, `[{"type":"reasoning.summary","summary":"ab","id":"1"},{"type":"reasoning.summary","summary":"c","id":"2"},
			{"type":"reasoning.encrypted","data":"x","index":0},{"type":"reasoning.encrypted","data":"y","index":0}]`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				for _, c := range tc.chunks {
					_, _ = io.WriteString(w, `data: {"choices":[{"delta":{"reasoning_details":`+strings.ReplaceAll(c, "\n", "")+`}}]}`+"\n\n")
				}
				_, _ = io.WriteString(w, `data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}`+"\n\ndata: [DONE]\n\n")
			}))
			defer srv.Close()
			res, err := builtinChat(t, srv, "openrouter", "m").CallStream(context.Background(), &ChatRequest{Messages: []Message{{Role: RoleUser, Content: "hi"}}}, func(Delta) error { return nil })
			if err != nil {
				t.Fatal(err)
			}
			if tc.want == "" {
				if res.ReasoningDetails != nil {
					t.Errorf("ReasoningDetails = %s, want nil", res.ReasoningDetails)
				}
				return
			}
			if !reflect.DeepEqual(jsonAny(t, res.ReasoningDetails), jsonAny(t, []byte(tc.want))) {
				t.Errorf("ReasoningDetails = %s\nwant %s", res.ReasoningDetails, tc.want)
			}
		})
	}
}

// Folding fragments must not copy what was accumulated before: twice the
// fragments may cost about twice the bytes, not four times.
func TestReasoningDetails_StreamIsLinear(t *testing.T) {
	var d oaReasoningDetails
	if err := d.UnmarshalJSON([]byte(`[{"type":"reasoning.text","text":"0123456789","index":0}]`)); err != nil {
		t.Fatal(err)
	}
	allocated := func(n int) uint64 {
		var before, after runtime.MemStats
		runtime.ReadMemStats(&before)
		acc := newStreamAccum()
		for range n {
			acc.addReasoningDetails(&d)
		}
		runtime.ReadMemStats(&after)
		if len(acc.details) != 1 || acc.details[0].text.Len() != 10*n {
			t.Fatalf("entries = %d, text = %d bytes", len(acc.details), acc.details[0].text.Len())
		}
		return after.TotalAlloc - before.TotalAlloc
	}
	if one, two := allocated(20_000), allocated(40_000); two > 3*one {
		t.Errorf("allocated %d bytes for n fragments, %d for 2n", one, two)
	}
}

func TestEffortWithin(t *testing.T) {
	for _, tc := range []struct {
		thinking string
		levels   []string
		want     string
	}{
		{"", lowHighMax, ""}, {"enabled", lowHighMax, ""}, {"disabled", lowHighMax, "low"},
		{"disabled", []string{"none", "high"}, "none"}, {"medium", lowHighMax, "high"},
		{"max", []string{"low", "high"}, "high"}, {"high", []string{"custom"}, ""},
	} {
		if got := effortWithin(tc.thinking, tc.levels); got != tc.want {
			t.Errorf("effortWithin(%q, %v) = %q, want %q", tc.thinking, tc.levels, got, tc.want)
		}
	}
}
