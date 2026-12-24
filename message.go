// Package llm is a multi-provider Go SDK for LLM inference endpoints:
// OpenAI, Google Gemini, DeepSeek, Z.ai, Kimi (Moonshot) and Anthropic,
// plus any custom OpenAI-compatible gateway.
//
// Design highlights:
//
//   - Multiple authenticated endpoints simultaneously, discovered from the
//     environment via <PROVIDER>_API_KEY (aliases supported).
//   - Dynamic model discovery (ListModels) — no static model profile tables.
//   - One canonical request/response shape (OpenAI-compatible); Anthropic
//     and Gemini formats are translated by per-format serializers.
//   - Zero external dependencies: stdlib only.
//   - Streaming with idle watchdog, hard wall-clock deadline, abort-with-
//     partial-result, and retries that never duplicate partial output.
package llm

import (
	"encoding/json"
	"time"
)

// Role enumerates canonical message roles.
type Role string

// ContentPartType identifies the payload carried by ContentPart.
type ContentPartType string

const (
	ContentPartText  ContentPartType = "text"
	ContentPartImage ContentPartType = "image"
	// ContentPartDocument is an inline document (PDF or plain text).
	ContentPartDocument ContentPartType = "document"
	// ContentPartImageURL is an image the provider fetches by URL.
	ContentPartImageURL ContentPartType = "image_url"
)

// ContentPart is one ordered text or inline-image segment in a message.
// Image data is raw bytes and is base64-encoded only by provider serializers.
// A part must contain exactly one supported payload: Text, or Image with a
// valid MIMEType. Inline images are bounded by MaxImageBytes.
type ContentPart struct {
	Type     ContentPartType
	Text     string
	Image    []byte
	MIMEType string
	// Data is the document payload (ContentPartDocument).
	Data []byte
	// Name is the optional document filename.
	Name string
	// URL is the remote image location (ContentPartImageURL).
	URL string
}

const MaxImageBytes = 10 << 20

// MaxDocumentBytes bounds one inline document part.
const MaxDocumentBytes = 20 << 20

// DocumentPart creates an inline document part (application/pdf or
// text/plain). Name is an optional filename.
func DocumentPart(mimeType string, data []byte, name string) ContentPart {
	return ContentPart{Type: ContentPartDocument, MIMEType: mimeType, Data: data, Name: name}
}

// ImageURLPart creates a part referencing a remote http(s) image. The SDK
// never fetches it; the provider does. Gemini needs a MIME type: use
// ImageURLPartMIME or WithMIME.
func ImageURLPart(url string) ContentPart {
	return ContentPart{Type: ContentPartImageURL, URL: url}
}

// ImageURLPartMIME creates a remote-image part with a MIME type hint.
func ImageURLPartMIME(url, mime string) ContentPart {
	return ContentPart{Type: ContentPartImageURL, URL: url, MIMEType: mime}
}

// WithMIME returns a copy of p with MIMEType set.
func (p ContentPart) WithMIME(mime string) ContentPart {
	p.MIMEType = mime
	return p
}

const (
	RoleSystem    Role = "system"
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
	RoleTool      Role = "tool"
)

// Canonical finish reasons.
const (
	FinishStop          = "stop"
	FinishLength        = "length"
	FinishToolCalls     = "tool_calls"
	FinishContentFilter = "content_filter"
)

// ToolCall is a model-requested tool invocation.
type ToolCall struct {
	ID        string
	Name      string
	Arguments string // JSON object as a string
	// Signature is the provider's opaque per-call reasoning signature
	// (Gemini thoughtSignature). Replay it unchanged; Gemini 3 rejects a
	// function-call turn whose signature is missing.
	Signature string
}

// ThinkingBlock is one provider-signed reasoning segment that must be
// replayed verbatim and in order: an Anthropic thinking or
// redacted_thinking block, or an OpenAI Responses reasoning item.
type ThinkingBlock struct {
	Text      string // reasoning text (summary on Responses); empty when redacted
	Signature string // Anthropic signature / Responses encrypted_content
	Redacted  string // Anthropic redacted_thinking data; Text and Signature stay empty
}

// Message is one canonical chat message. For RoleTool messages, ToolCallID
// and ToolName identify the call being answered and Content carries the
// tool result. ReasoningContent is provider-reported thinking text
// (OpenAI-format reasoning_content, anthropic thinking, gemini thoughts). The SDK
// replays it where a provider requires conversation continuity:
// OpenAI-format assistant messages echo it as reasoning_content
// (DeepSeek tool loops; with tools present the key is echoed even
// when empty, because DeepSeek rejects a missing key with 400), and
// Anthropic re-serializes a signed thinking block as the first content
// block when ThinkingSignature is also set.
type Message struct {
	Role    Role
	Content string
	// Parts optionally carries ordered text and inline-image content. When
	// empty, Content retains the legacy plain-text representation.
	Parts            []ContentPart
	ReasoningContent string
	// ThinkingSignature authenticates ReasoningContent for providers that
	// require thinking to be replayed verbatim (Anthropic signature, OpenAI
	// Responses encrypted_content).
	ThinkingSignature string
	// ThinkingBlocks replays every signed reasoning segment of a previous
	// assistant turn, in order. When set it supersedes ReasoningContent and
	// ThinkingSignature on Anthropic and Responses requests.
	ThinkingBlocks []ThinkingBlock
	// ReasoningDetails replays OpenRouter's typed reasoning array unmodified
	// (Quirks.ReasoningObject); it then supersedes ReasoningContent. Copy it
	// from ChatResult.ReasoningDetails, as AssistantMessage does.
	ReasoningDetails json.RawMessage
	ToolCalls        []ToolCall
	// Layout replays an assistant turn's blocks in the order the provider
	// produced them (Anthropic, OpenAI Responses). Copy it from
	// ChatResult.Layout, as AssistantMessage does. It is ignored when it no
	// longer matches Content, ThinkingBlocks and ToolCalls.
	Layout     []BlockRef
	ToolCallID string
	ToolName   string
	// IsError marks a RoleTool result as a failed tool execution (Anthropic
	// tool_result is_error; Gemini functionResponse {"error": …}). OpenAI
	// formats have no flag: describe the failure in Content.
	IsError bool
	// Cache marks this user message for Anthropic prompt caching:
	// cache_control ephemeral on the message's first content block, whatever
	// its type. The cached prefix ends with that block, so with Parts put
	// the stable content (a document, a long context) first and the part
	// that varies per request after it; a plain-Content message is cached
	// whole. Anthropic allows at most 4 breakpoints per request (system
	// blocks and tools included). Ignored on other formats and on non-user
	// roles.
	Cache bool
}

// SystemBlock is one system-prompt segment. On Anthropic each block maps to
// a system text block (Cache marks it for prompt caching); on OpenAI-format
// providers blocks concatenate into a leading system message; on Gemini they
// become systemInstruction parts.
type SystemBlock struct {
	Text  string
	Cache bool
}

// ToolDef declares a callable tool. Parameters is a JSON Schema object
// (json.RawMessage so callers can pass through marshaled schemas verbatim).
type ToolDef struct {
	Name        string
	Description string
	Parameters  json.RawMessage
	// Strict asks the provider to hold the arguments to Parameters (OpenAI
	// chat and Responses, Anthropic). It restricts the accepted JSON Schema
	// subset; Gemini ignores it. Without Parameters a closed empty object
	// is sent, which strict mode requires.
	Strict bool
	// Cache marks this tool for Anthropic prompt caching. Set it on the
	// last tool so the catalog is a stable prefix independent of later
	// system rows. OpenAI-format serializers ignore it.
	Cache bool
}

// schema is Parameters, or for a strict tool without any the closed empty
// object that strict mode insists on.
func (t ToolDef) schema() json.RawMessage {
	if t.Strict && len(t.Parameters) == 0 {
		return json.RawMessage(`{"type":"object","properties":{},"additionalProperties":false}`)
	}
	return t.Parameters
}

// Usage reports token accounting with one meaning on every format. Fields
// the provider does not report stay 0.
//
//   - PromptTokens is uncached input only. Inclusive provider counts
//     (OpenAI cached_tokens, DeepSeek prompt_cache_hit_tokens, Gemini
//     cachedContentTokenCount) are subtracted and moved to CacheReadTokens;
//     Anthropic reports cache volumes exclusively and is left alone.
//   - CacheReadTokens / CacheCreationTokens are cache reads and cache
//     writes. A DeepSeek cache miss is ordinary input (billed as such), not
//     a write, so it stays in PromptTokens.
//   - CompletionTokens counts every generated token, reasoning included
//     (Gemini's candidatesTokenCount excludes thoughts, so they are added);
//     ReasoningTokens is the reasoning subset.
//   - CachedTokens is the raw provider-reported cached count, kept for
//     diagnostics. It is already included in CacheReadTokens — never add it.
//
// Sum with InputTokens and TotalTokens rather than by hand.
type Usage struct {
	PromptTokens        int
	CompletionTokens    int
	ReasoningTokens     int
	CacheReadTokens     int
	CacheCreationTokens int
	CachedTokens        int
	CacheReported       bool
}

// InputTokens is the full input volume: uncached prompt plus cache reads
// and writes.
func (u Usage) InputTokens() int {
	return u.PromptTokens + u.CacheReadTokens + u.CacheCreationTokens
}

// TotalTokens is InputTokens plus CompletionTokens.
func (u Usage) TotalTokens() int { return u.InputTokens() + u.CompletionTokens }

// ToolChoiceMode selects how the model may use the request's tools.
type ToolChoiceMode string

const (
	ToolChoiceAuto     ToolChoiceMode = "auto"     // the model decides (provider default)
	ToolChoiceNone     ToolChoiceMode = "none"     // never call a tool
	ToolChoiceRequired ToolChoiceMode = "required" // call at least one tool
	ToolChoiceTool     ToolChoiceMode = "tool"     // call the tool named by Name
)

// ToolChoice constrains tool use. Name is set only with ToolChoiceTool and
// must match one of the request's Tools.
type ToolChoice struct {
	Mode ToolChoiceMode
	Name string
}

// ToolChoiceNamed forces a call to the named tool.
func ToolChoiceNamed(name string) *ToolChoice {
	return &ToolChoice{Mode: ToolChoiceTool, Name: name}
}

// ResponseFormatType selects the shape of the model's text output.
type ResponseFormatType string

const (
	ResponseText       ResponseFormatType = "text"        // free text (default; nothing sent)
	ResponseJSONObject ResponseFormatType = "json_object" // any JSON object
	ResponseJSONSchema ResponseFormatType = "json_schema" // JSON matching Schema
)

// ResponseFormat requests structured output. Name (json_schema only;
// default "response", letters/digits/_/- up to 64) names the schema;
// Schema is a JSON Schema object; Strict asks OpenAI-format providers for
// strict schema adherence.
type ResponseFormat struct {
	Type   ResponseFormatType
	Name   string
	Schema json.RawMessage
	Strict bool
}

// ChatRequest is the canonical request. Model is filled from the ChatClient
// when empty. Thinking accepts "", "enabled", "disabled", "low", "medium",
// "high", "xhigh", "max" and is translated per provider format ("xhigh" is
// recent: older models reject it). Temperature and TopP:
// 0 means use the provider default (field omitted); use a negative value to
// explicitly send 0. Stop maps to each provider's stop-sequence field (the
// OpenAI Responses API has none, so it is not sent on requests diverted
// there).
type ChatRequest struct {
	// Headers are per-request HTTP headers, applied after the provider's own
	// (an empty value removes that header). Authentication and framing
	// headers are reserved: setting one is a ConfigError.
	Headers        map[string]string
	Model          string
	Messages       []Message
	System         []SystemBlock
	Tools          []ToolDef
	Thinking       string
	ThinkingBudget int
	MaxTokens      int
	Temperature    float64
	TopP           float64
	// TopK limits sampling to the K most likely tokens (0 = provider
	// default; negative is a ConfigError). Anthropic top_k (omitted when
	// thinking is on) and Gemini generationConfig.topK; OpenAI chat and
	// Responses ignore it.
	TopK int
	Stop []string
	// ToolChoice constrains tool use (nil = provider default). It requires
	// Tools.
	ToolChoice *ToolChoice
	// ParallelToolCalls, when set with Tools, allows or forbids several
	// tool calls in one turn (OpenAI parallel_tool_calls, Anthropic
	// disable_parallel_tool_use). Gemini has no equivalent and ignores it.
	ParallelToolCalls *bool
	// ResponseFormat requests JSON output (nil = free text).
	ResponseFormat *ResponseFormat
	// Seed asks for deterministic sampling where supported (OpenAI chat
	// completions, Gemini). Anthropic and the Responses API ignore it.
	Seed *int
	// Extra holds provider-specific top-level body fields merged into the
	// request JSON after the SDK's own (so they override them): an escape
	// hatch for parameters the canonical shape does not model yet. The merge
	// is shallow: an object value replaces the SDK's whole object, except
	// Gemini generationConfig, whose keys are set one by one over the SDK's
	// (nested objects such as thinkingConfig are replaced whole). Keys go to whichever endpoint the request
	// is sent to, including /responses when an OpenAI request is diverted
	// there. Reserved (ConfigError): "stream" (use Call vs CallStream) and
	// the keys the SDK validates — model, messages/contents/input,
	// system/systemInstruction/instructions, tools.
	Extra map[string]any
}

// ChatResult is the canonical response for both buffered and streaming calls.
type ChatResult struct {
	Content          string
	ReasoningContent string
	// ThinkingSignature authenticates ReasoningContent (Anthropic extended
	// thinking). Consumers must carry it back on the next assistant Message
	// for tool loops to stay valid.
	ThinkingSignature string
	// ThinkingBlocks lists every signed reasoning segment in response order
	// (Anthropic thinking/redacted_thinking, Responses reasoning items).
	ThinkingBlocks []ThinkingBlock
	// ReasoningDetails is the reasoning_details JSON array of an
	// OpenAI-format response (OpenRouter), opaque and complete: signatures
	// and encrypted entries included. Nil when none was sent.
	ReasoningDetails json.RawMessage
	ToolCalls        []ToolCall
	// Layout is the order of the turn's text, thinking and tool-call blocks
	// (Anthropic, OpenAI Responses). It is nil when the format's default
	// order already matches. Carry it on the replayed assistant Message:
	// recent Claude models reject a turn whose thinking blocks moved.
	Layout       []BlockRef
	FinishReason string
	Usage        Usage
	// Refusal is the provider's refusal text when it signals one; empty
	// otherwise. Content is never altered.
	Refusal string
	// Meta is provider-reported response metadata (zero when unreported).
	Meta ResponseMeta
}

// DeltaKind discriminates streamed fragments.
type DeltaKind int

const (
	// DeltaReasoning is a thinking/reasoning fragment, usually before content.
	DeltaReasoning DeltaKind = iota
	// DeltaContent is an assistant text fragment.
	DeltaContent
	// DeltaToolArgs is a tool-call argument fragment (partial JSON). ToolIndex
	// and, on the first fragment of a call, ToolID/ToolName identify the call.
	DeltaToolArgs
	// DeltaRefusal is a refusal-text fragment carried in Delta.Text.
	DeltaRefusal
)

// Delta is one streamed fragment. Text is the fragment for this event, not
// accumulated output.
type Delta struct {
	Kind      DeltaKind
	Text      string
	ToolIndex int
	ToolID    string
	ToolName  string
}

// Model is one accessible model, as reported by a provider's models endpoint.
// Fields the provider does not report stay zero — the SDK never guesses.
type Model struct {
	ID              string
	DisplayName     string
	CreatedAt       time.Time
	ContextWindow   int // input token limit, 0 = unknown
	MaxOutputTokens int // 0 = unknown
	Capabilities    []string
}

// empty reports whether the turn carries nothing the model generated.
func (r *ChatResult) empty() bool {
	return r == nil || (r.Content == "" && r.ReasoningContent == "" && r.Refusal == "" && len(r.ToolCalls) == 0)
}

// AssistantMessage returns the assistant turn to append to the conversation
// before the next request. It carries every replay field (reasoning,
// signatures, thinking blocks, tool calls, block order) so tool loops stay
// valid on every format. Slices are copied.
func (r *ChatResult) AssistantMessage() Message {
	m := Message{Role: RoleAssistant}
	if r == nil {
		return m
	}
	m.Content = r.Content
	m.ReasoningContent = r.ReasoningContent
	m.ThinkingSignature = r.ThinkingSignature
	if len(r.ThinkingBlocks) > 0 {
		m.ThinkingBlocks = append([]ThinkingBlock(nil), r.ThinkingBlocks...)
	}
	if len(r.ReasoningDetails) > 0 {
		m.ReasoningDetails = append(json.RawMessage(nil), r.ReasoningDetails...)
	}
	if len(r.ToolCalls) > 0 {
		m.ToolCalls = append([]ToolCall(nil), r.ToolCalls...)
	}
	if len(r.Layout) > 0 {
		m.Layout = append([]BlockRef(nil), r.Layout...)
	}
	return m
}

// TextPart creates an ordered text content part.
func TextPart(text string) ContentPart { return ContentPart{Type: ContentPartText, Text: text} }

// ImagePart creates an ordered inline-image content part.
func ImagePart(mimeType string, data []byte) ContentPart {
	return ContentPart{Type: ContentPartImage, Image: data, MIMEType: mimeType}
}
