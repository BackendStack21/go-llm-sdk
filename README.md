# go-llm-sdk

[![CI](https://github.com/BackendStack21/go-llm-sdk/actions/workflows/ci.yml/badge.svg)](https://github.com/BackendStack21/go-llm-sdk/actions/workflows/ci.yml)
[![Go Reference](https://pkg.go.dev/badge/github.com/BackendStack21/go-llm-sdk.svg)](https://pkg.go.dev/github.com/BackendStack21/go-llm-sdk)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Go](https://img.shields.io/badge/Go-1.25%2B-00ADD8)

Multi-provider Go SDK for LLM inference endpoints — **OpenAI, Google Gemini, DeepSeek, Z.ai, Kimi (Moonshot), Anthropic and OpenRouter**, plus any OpenAI-compatible gateway. Stdlib only; zero external dependencies.

- **Multiple authenticated endpoints at once** — auto-discovered from `<PROVIDER>_API_KEY` environment variables (aliases supported).
- **Dynamic model discovery** — `ListModels` returns what the account can actually access. No static model tables.
- **One canonical API** — OpenAI-shaped requests and responses; Anthropic and Gemini wire formats are translated for you.
- **Portable generation controls** — token limits, temperature, top-p, stop sequences, thinking, and tools map to each provider's native fields.
- **Production streaming** — SSE with an idle watchdog and a hard wall-clock deadline, abort-with-partial-result, retries that never duplicate partial output, premature-close detection, and learn-once fallbacks for providers that reject `stream_options`, streaming, or `reasoning_effort`+tools (GPT-5.6+ retries on `/v1/responses` so reasoning stays on).
- **Predictable under load** — goroutine-leak-free streaming, race-clean shared state, and a canonical-only error vocabulary (API keys never leak into error text).

## Install

```bash
go get github.com/BackendStack21/go-llm-sdk@v1.1.1
```

Requires Go 1.25+. No dependencies beyond the standard library.

## Quickstart

```go
package main

import (
	"context"
	"fmt"
	"log"

	llm "github.com/BackendStack21/go-llm-sdk"
)

func main() {
	ctx := context.Background()
	sdk := llm.New(llm.FromEnv()) // OPENAI_API_KEY, GEMINI_API_KEY, DEEPSEEK_API_KEY,
	                             // ZAI_API_KEY, KIMI_API_KEY, ANTHROPIC_API_KEY,
	                             // OPENROUTER_API_KEY (+ aliases)

	for _, p := range sdk.Providers() { // authenticated endpoints, registry order
		models, err := p.ListModels(ctx)
		if err != nil {
			log.Fatal(err)
		}
		fmt.Printf("%s: %d models\n", p.ID(), len(models))
		// models[i] → ID, DisplayName, CreatedAt, ContextWindow, MaxOutputTokens, Capabilities
	}

	chat, err := sdk.Chat("deepseek", "deepseek-flash")
	if err != nil {
		log.Fatal(err)
	}

	res, err := chat.Call(ctx, &llm.ChatRequest{
		System:   []llm.SystemBlock{{Text: "Be terse."}},
		Messages: []llm.Message{{Role: llm.RoleUser, Content: "Hello"}},
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(res.Content)
}
```

Streaming:

```go
res, err = chat.CallStream(ctx, req, func(d llm.Delta) error {
	switch d.Kind {
	case llm.DeltaReasoning: // thinking fragment
	case llm.DeltaContent:   // text fragment
	case llm.DeltaRefusal:    // refusal-text fragment (OpenAI, Responses; Anthropic: one delta with the explanation)
	case llm.DeltaToolArgs:  // tool-call argument fragment (d.ToolID, d.ToolName; d.ToolIndex = position in res.ToolCalls)
	}
	return nil // or an error to abort — partial result comes back with *StreamAbortedError
})
```

## Providers

| ID | Format | Default base URL | Env var (alias) | Base-URL override |
|---|---|---|---|---|
| `openai` | openai | `https://api.openai.com/v1` | `OPENAI_API_KEY` | `OPENAI_BASE_URL` |
| `gemini` | gemini | `https://generativelanguage.googleapis.com` | `GEMINI_API_KEY` (`GOOGLE_API_KEY`) | `GEMINI_BASE_URL` |
| `deepseek` | openai | `https://api.deepseek.com` | `DEEPSEEK_API_KEY` | `DEEPSEEK_BASE_URL` |
| `zai` | openai | `https://api.z.ai/api/paas/v4` | `ZAI_API_KEY` | `ZAI_BASE_URL` (e.g. coding-plan endpoint) |
| `kimi` | openai | `https://api.moonshot.ai/v1` | `KIMI_API_KEY` (`MOONSHOT_API_KEY`) | `KIMI_BASE_URL` |
| `anthropic` | anthropic | `https://api.anthropic.com` | `ANTHROPIC_API_KEY` | `ANTHROPIC_BASE_URL` |
| `openrouter` | openai | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` | `OPENROUTER_BASE_URL` |

Primary env var beats its alias. Explicit keys (`WithAPIKey`) beat env. Base-URL overrides accept any gateway speaking the provider's format. A bad URL passed to `WithBaseURL` (wrong scheme or malformed) is rejected at wiring time: the provider is marked invalid, `Providers()` omits it, and `Chat` returns a `*ConfigError` — no request is sent.

Custom gateways:

```go
sdk := llm.New(llm.WithProvider("my-gateway",
	llm.WithFormat(llm.FormatOpenAI),
	llm.WithBaseURL("http://localhost:11434/v1"),
	llm.WithAPIKey("local"),
))
```

A gateway registered under its own id starts with no quirks; protocol deviations are declared with `WithQuirks`, never guessed from the URL or the model:

```go
// MiniMax: reasoning_effort only, every level, no way to turn thinking off.
llm.WithProvider("minimax", llm.WithFormat(llm.FormatOpenAI),
	llm.WithBaseURL("https://api.minimax.io/v1"), llm.WithEnvKeys("MINIMAX_API_KEY"),
	llm.WithQuirks(llm.Quirks{MaxCompletionTokens: true,
		EffortLevels: map[string][]string{"": {"low", "medium", "high", "xhigh", "max"}}}))

// Qwen on Alibaba Cloud Model Studio: thinking is switched with its own body fields.
llm.WithProvider("qwen", llm.WithFormat(llm.FormatOpenAI),
	llm.WithBaseURL("https://dashscope-intl.aliyuncs.com/compatible-mode/v1"), llm.WithEnvKeys("DASHSCOPE_API_KEY"))
// per request: Extra: map[string]any{"enable_thinking": true, "thinking_budget": 4096}
```

Extra HTTP headers ride every request a provider makes — chat, streaming, model listing, speech, transcription, embeddings. They are applied last, so they can override the SDK's own; an empty value removes a header. Values are treated like keys: never logged, never in `String()` or errors.

```go
llm.WithProvider("openrouter", llm.WithHeaders(map[string]string{"HTTP-Referer": "https://myapp.example", "X-Title": "myapp"}))

llm.WithProvider("anthropic", llm.WithHeaders(map[string]string{"anthropic-beta": "interleaved-thinking-2025-05-14"}))

// Anthropic-format gateway without output_config: keep the forced-tool JSON emulation.
llm.WithProvider("gw", llm.WithFormat(llm.FormatAnthropic), llm.WithBaseURL(gwURL), llm.WithAPIKey(key),
	llm.WithQuirks(llm.Quirks{AnthropicToolJSON: true}))

// api-key gateways (e.g. Azure OpenAI): drop the Bearer header, send api-key.
llm.WithProvider("azure", llm.WithFormat(llm.FormatOpenAI), llm.WithBaseURL(azureURL), llm.WithAPIKey(key),
	llm.WithHeaders(map[string]string{"Authorization": "", "api-key": key}))
```

Redirects to another host, and https-to-http scheme downgrades on the same host, are never followed (the redirect response surfaces as an `*APIError`): Go strips only `Authorization` across hosts, so `x-api-key`, `x-goog-api-key` and custom headers would otherwise leak to the target. `Provider` and `ProviderConfig` redact the key, header values and any `user:password@` in the base URL under every `fmt` verb (`%v`, `%+v`, `%#v`).

For request/response observability (logging, metrics, tracing), wrap the transport: `llm.WithTransport(myRoundTripper)` sees every HTTP exchange the SDK makes.

## Canonical API

Requests and results are provider-neutral. Unknown message roles are rejected at the SDK boundary (never silently dropped or reinterpreted).

User messages and tool results may contain ordered text and inline image parts.
`Content` remains the backwards-compatible plain-text form; use `TextPart` and
`ImagePart` when an image is needed. Parts are user- and tool-role only and
cannot be combined with `Content` on the same message; empty text parts are
rejected. Accepted image
types are png, jpeg, gif, and webp, in any letter case (the canonical lower-case
form goes on the wire, and the informal `image/jpg` alias is normalized to
`image/jpeg`). Per-image (`MaxImageBytes`, 10 MiB)
and per-request aggregate (`MaxRequestImageBytes`, 32 MiB) caps are enforced
before any network I/O. All validation failures are typed `*ConfigError`.

Empty text never reaches Anthropic or Gemini as an empty block: empty system
text (`SystemBlock`, in-band system messages) is skipped; a user message with no
`Content` and no `Parts` is a `*ConfigError`; an assistant turn with no text,
thinking or tool calls is dropped on Anthropic and the surrounding user turns are
merged so roles still alternate. Gemini tool `Parameters` are sent as
`parametersJsonSchema` (full JSON Schema: `$ref`/`$defs`, `const`, type arrays).
Gemini model ids may carry a `models/` prefix on every endpoint (chat, stream,
embeddings, speech); ids are path-escaped.

```go
req := &llm.ChatRequest{Messages: []llm.Message{{
	Role: llm.RoleUser,
	Parts: []llm.ContentPart{
		llm.TextPart("Describe this image:"),
		llm.ImagePart("image/png", pngBytes),
	},
}}}
```

### Documents and image URLs

Besides `TextPart` and `ImagePart`, user and tool messages accept:

- `DocumentPart(mime, data, name)`: an inline document, `application/pdf` or
  `text/plain` (lower-case, no parameters). Up to `MaxDocumentBytes` (20 MiB)
  each; document bytes count toward the same `MaxRequestImageBytes` aggregate
  cap as inline images.
- `ImageURLPart(url)` / `ImageURLPartMIME(url, mime)` / `part.WithMIME(mime)`:
  a remote `http`/`https` image the provider fetches (the SDK never fetches it;
  `data:`, `file:` and every other scheme are rejected). The optional MIME must
  be an image type.

| Format | Document | Image URL |
|---|---|---|
| OpenAI chat | `file` part, PDF only | `image_url` |
| Responses | `input_file`, PDF only | `input_image` |
| Anthropic | `document` (PDF base64, text/plain text source) | `image` with `url` source (MIME hint ignored) |
| Gemini | `inlineData` | `fileData`; a MIME type is required (`*ConfigError` otherwise) |

In tool results, documents are accepted on Anthropic and Gemini and are a
`*ConfigError` on OpenAI chat and the Responses API; image URLs ride the
post-tool user message (OpenAI chat) or `function_call_output` (Responses).

```go
type ChatRequest struct {
	Model          string         // optional; ChatClient's model wins when both set
	Messages       []Message      // RoleUser | RoleAssistant | RoleSystem | RoleTool; Message.Cache → Anthropic cache_control on the user message's first block
	System         []SystemBlock  // {Text, Cache} — Cache marks Anthropic prompt-cache blocks
	Tools          []ToolDef      // {Name, Description, Parameters json.RawMessage, Strict bool}
	Thinking       string         // "", "enabled", "disabled", "low", "medium", "high", "xhigh", "max"
	ThinkingBudget int            // explicit token budget where the provider supports it
	MaxTokens      int            // routed to max_completion_tokens on o-series/gpt-5
	Temperature    float64        // 0 = provider default; negative = explicit 0
	TopP           float64        // 0 = provider default; negative = explicit 0
	Stop           []string       // provider-native stop / stop_sequences / stopSequences (not sent on /responses)
	ToolChoice        *ToolChoice     // nil = provider default; see "Request controls"
	ParallelToolCalls *bool           // with Tools: allow/forbid several calls per turn
	ResponseFormat    *ResponseFormat // JSON object / JSON Schema structured output
	Seed              *int            // OpenAI chat completions, Gemini
	Extra             map[string]any  // provider-specific top-level body fields (override the SDK's; Gemini generationConfig merges key by key)
}

type ChatResult struct {
	Content           string
	ReasoningContent  string          // provider thinking text; replay rules per provider in "Extended thinking"
	ThinkingSignature string          // last signature (Anthropic / Responses / Gemini text part)
	ThinkingBlocks    []ThinkingBlock // every signed reasoning segment, in order (Anthropic, Responses)
	ReasoningDetails  json.RawMessage // OpenRouter's reasoning_details array, opaque; nil elsewhere
	ToolCalls         []ToolCall      // {ID, Name, Arguments, Signature (Gemini thoughtSignature)}
	Layout            []BlockRef      // block order of the turn; nil when the default order already matches
	FinishReason      string          // stop | length | tool_calls | content_filter | ""
	Refusal           string          // provider refusal text ("" when none); Content is never altered
	Meta              llm.ResponseMeta // provider-reported id/model/stop reason/request id/rate-limit headroom (zero when unreported)
	Usage             Usage           // see "Usage" below
}
```

`Refusal` carries the provider's refusal text (OpenAI `message.refusal`, Responses `refusal` parts, Anthropic `stop_details.explanation`; Gemini has none) and is streamed as `DeltaRefusal`. A refusal on a `stop`/unmapped finish reports `content_filter`; `length`/`tool_calls` are kept. `AssistantMessage()` does not replay it.

`Meta` (`ResponseMeta`, also on `EmbedResult`, `SpeakResult`, `TranscribeResult`) is provider-reported or zero, never guessed: `ID` (OpenAI/Responses `id`, Anthropic `id`, Gemini `responseId`), `Model` (`model`, Gemini `modelVersion`), `RequestID` (first of `x-request-id`, `request-id`, `x-goog-request-id`, `x-amzn-requestid`) and `RateLimit` (`Reported`, `RemainingRequests`, `RemainingTokens`, `ResetRequests`, `ResetTokens`, from `x-ratelimit-*` with `anthropic-ratelimit-*` as per-field fallback; unparseable values stay zero). Headers come from the successful attempt only, buffered and streaming. ID/Model are empty on Embed/Speak/Transcribe.

Finish reasons are canonical: anything a provider reports outside that vocabulary maps to `""` (unknown) rather than leaking provider-specific strings. A tool-call turn that ends normally (provider `stop`/`STOP`/`end_turn`, or the format's tool signal) finishes as `tool_calls` on every format (Gemini and OpenAI-format providers with a named `tool_choice` report `STOP`/`stop` for it; the SDK maps it). A truncation (`length`), filter (`content_filter`) or unmapped reason keeps that value (or `""`) even when calls are present, because the calls may be incomplete. A tool call with no arguments carries `{}` in `Arguments` on every format, buffered and streaming.

Signatures (`ThinkingSignature`, `ThinkingBlocks`, `ToolCall.Signature`) are provider-specific: replay them only to the provider that produced them — never carry a conversation's signed turns across providers.

`res.AssistantMessage()` returns the assistant turn to append before the next request, carrying every replay field (content, reasoning, reasoning details, signatures, thinking blocks, tool calls, block order) — use it instead of copying fields by hand.

`Layout` records how text, thinking and tool calls were interleaved, which the flattened fields cannot express. The Anthropic and Responses builders replay a turn in that order; without it (or when you edited `Content`, `ThinkingBlocks` or `ToolCalls`, so it no longer fits) they use the format's default order. It matters: recent Claude models (Opus 5.6, Sonnet 5.6, Fable 5.2, …) answer 400 when a thinking block moved relative to its neighbours, and OpenAI asks for each message's `phase` back. If you persist conversations, persist `Layout` too.

`FinishReason` is canonical and `""` for a reason without an equivalent. The provider's own value is in `Meta.StopReason` (`pause_turn`, `schema_enforcement_failed`, `MALFORMED_FUNCTION_CALL`, …; on Responses the incomplete reason, else the status). Run tool calls only on `FinishToolCalls`, as `RunTools` does. A reason that reports a provider failure (Z.ai `network_error`, DeepSeek `insufficient_system_resource`, OpenRouter `error`) is an error instead: retried when nothing was generated, otherwise returned at once together with the partial `*ChatResult`, from `Call` as well as `CallStream`. The result is `nil` when nothing was generated.

`ToolDef.Strict` asks the provider to hold arguments to the schema (OpenAI chat and Responses, Anthropic; Gemini ignores it). Your schema must meet the provider's strict rules (`additionalProperties: false` on every object); a strict tool without `Parameters` gets a closed empty object. Gemini 3 call ids are kept in `ToolCall.ID` and echoed back; models that report none get a synthesized `call_<n>`, which is never sent.

### Usage

One meaning on every format:

- `PromptTokens` — uncached input only. Inclusive provider counts (OpenAI `cached_tokens`, DeepSeek `prompt_cache_hit_tokens`, Gemini `cachedContentTokenCount`) are moved to `CacheReadTokens`.
- `CacheReadTokens` / `CacheCreationTokens` — cache reads and writes (OpenRouter and Kimi `cache_write_tokens` included). A DeepSeek cache *miss* is ordinary input, not a write, and stays in `PromptTokens`.
- `CompletionTokens` — every generated token, reasoning included (Gemini thoughts are added); `ReasoningTokens` is that subset (Anthropic: `output_tokens_details.thinking_tokens`, when reported).
- `CachedTokens` — the raw provider-reported cached count, for diagnostics; already inside `CacheReadTokens`, never add it.
- `InputTokens()` = prompt + cache reads + cache writes; `TotalTokens()` = input + completion. Use these instead of summing by hand.

## Request controls

```go
req := &llm.ChatRequest{
	Messages: msgs,
	Tools:    tools,
	ToolChoice:        llm.ToolChoiceNamed("lookup"),         // or &llm.ToolChoice{Mode: llm.ToolChoiceRequired}
	ParallelToolCalls: &no,
	ResponseFormat:    &llm.ResponseFormat{Type: llm.ResponseJSONSchema, Name: "answer", Schema: schema, Strict: true},
	Seed:              &seed,
	Extra:             map[string]any{"service_tier": "flex"},
}
```

| Control | OpenAI chat / Responses | Anthropic | Gemini |
|---|---|---|---|
| `ToolChoice` auto / none / required / tool | `tool_choice` | `tool_choice` auto / none / any / tool | `toolConfig.functionCallingConfig` AUTO / NONE / ANY (+ `allowedFunctionNames`) |
| `ParallelToolCalls` | `parallel_tool_calls` (only with tools) | `disable_parallel_tool_use` | — (ignored) |
| `ResponseFormat` json_object / json_schema | `response_format` / `text.format` | native `output_config.format` (`json_schema`; `json_object` sends `{"type":"object"}`), merged with any thinking `effort` into one `output_config`; the reply text is returned as-is in `Content` | `responseMimeType` + `responseJsonSchema` |
| `Seed` | `seed` (chat completions only) | — (ignored) | `generationConfig.seed` |
| `Extra` | merged into the body | merged into the body | merged into the body |

Caveats: provider limits on `ToolChoice` surface as the provider's 400: DeepSeek rejects a forced tool while thinking (its default; set `Thinking: "disabled"`), Kimi K2.6 / K2.7 reject `required`, Z.ai documents `auto` only. `ToolDef.Strict` on DeepSeek needs the beta endpoint (`WithBaseURL("https://api.deepseek.com/beta")`) and every tool strict. DeepSeek accepts `json_object` only (`Quirks.NoJSONSchema`; `json_schema` fails fast with a `ConfigError` — set the flag via `WithQuirks` for other gateways with the same limit). On Anthropic, JSON mode is native and combines with `Tools`, `ToolChoice` and thinking; the API decides which schemas it accepts. Gateways lacking `output_config` can set `Quirks.AnthropicToolJSON`, which keeps the older forced-synthetic-tool emulation folded back into `Content` (it cannot combine with `Tools`, `ToolChoice` or thinking, and needs an object schema). Gemini 2.x models reject JSON mode together with function declarations; Gemini 3 accepts it. `Extra` is a shallow, top-level override: an object value replaces the SDK's whole object, except Gemini `generationConfig`, whose keys are set one by one over the SDK's (so `Extra["generationConfig"] = {"candidateCount": 2}` keeps `maxOutputTokens`, `topK` and the rest; an Extra key wins; nested objects like `thinkingConfig` are replaced whole). Keys go to whichever endpoint the request lands on (including `/responses` for diverted OpenAI calls). It may not replace what the SDK validates (`model`, `messages`/`contents`/`input`, `system`/`systemInstruction`/`instructions`, `tools`) or `stream`. Gemini seeds must fit in 32 bits. `TopK` (0 = provider default, negative is a `ConfigError`) maps to Anthropic `top_k` (omitted when thinking is on) and Gemini `generationConfig.topK`; OpenAI chat and Responses ignore it. `EmbedRequest.TaskType` (e.g. `RETRIEVAL_QUERY`) is sent as Gemini `taskType` on every batch item and ignored by OpenAI-format providers.

Controls are validated before any network I/O (`*ConfigError`): `ToolChoice` needs `Tools` and a known tool name; `json_schema` needs a JSON object schema; names match `[A-Za-z0-9_-]{1,64}`; `Extra` may not set the reserved keys above. Anthropic rejects forced tool use under budget-based extended thinking, so `ToolChoice` required/tool fails fast when `ThinkingBudget` > 0 (adaptive thinking passes a forced `ToolChoice` through; native JSON mode adds no tool, so it is unaffected).

### Per-request Headers

`ChatRequest`, `EmbedRequest`, `SpeakRequest` and `TranscribeRequest` carry `Headers map[string]string`, merged last (after auth and the provider's `WithHeaders`) for that call only, on every retry attempt. An empty value removes a non-reserved header for the call. Reserved names (case-insensitive) are always rejected with a `*ConfigError`: `Authorization`, `Proxy-Authorization`, `X-Api-Key`, `X-Goog-Api-Key`, `Host`, `Content-Length`, `Content-Type`, `Transfer-Encoding`. `anthropic-version` and `anthropic-beta` are not reserved. Names must be RFC 7230 tokens and names are case-insensitive, so two keys that differ only in case are rejected; values may contain no ASCII control byte except HTAB (CR, LF, NUL and DEL are rejected); violations fail before any network I/O and the error never contains the value. `WithHeaders` is unchanged and not validated.

## Observability

`llm.WithAttemptObserver(func(llm.AttemptEvent))` reports every HTTP attempt on chat (buffered and streaming), embeddings, speech, transcription and model listing, retries and learn-once immediate retries included. `AttemptEvent` carries `Provider`, `Operation` (`chat|stream|embed|speak|transcribe|models`), `Model` (empty for models), `Attempt` (1-based per call), `Status` (0 on transport error), `Err` (nil on success; the API key is masked), `Latency` (request start to response headers), `RetryDelay` (the wait before the next attempt, 0 on the last) and `RequestID`. A stream that fails after headers reports that failure on its attempt's event. The observer runs on the request goroutine: keep it fast and never call back into the SDK. A panic in it is recovered and discarded. Per-response data lives in `ChatResult.Meta` (`ResponseMeta` with `RateLimit`), see above.

## Streaming semantics

`CallStream` enforces four guarantees, each covered by regression tests:

1. **Idle watchdog** — a stream silent longer than the idle timeout (120s default; per SDK via `WithStreamIdleTimeout`, process-wide default via the race-safe `SetStreamIdleTimeout`; positive values only) fails with `ErrIdleTimeout`. It applies to responses labelled `text/event-stream`; any other may be a buffered reply still being generated, so until its first byte only the request timeout bounds it. Keepalive comments reset it; time spent in your `onDelta` callback never counts, only provider silence. (The wait for the first body byte of a response that is not labelled `text/event-stream` is bounded by the request timeout instead: the watchdog starts once the body is known to be a stream.) A provider `{"error":...}` chunk (OpenAI-compat, Gemini, plus Anthropic/Responses error events) fails the stream with the provider message, and a bare `[DONE]` with nothing emitted is a premature-close error. The parser tolerates a leading UTF-8 BOM and `\n`, `\r\n` or bare `\r` line endings. A 2xx response is streamed when its `Content-Type` is `text/event-stream` (any case, with or without parameters) **or** when its body is SSE framing under a missing or wrong header — some gateways drop or rewrite it; a JSON body is still parsed directly (see learn-once fallbacks). A response with no `Content-Type` whose body ends or fails before its first byte teaches nothing about the provider, and a cancel or deadline landing there still matches `context.Canceled` / `context.DeadlineExceeded`.
2. **Hard wall-clock deadline** — the whole stream is bounded by the per-request timeout (`WithRequestTimeout`, default 120s; per-client via `SetRequestTimeout`).
3. **Retries never duplicate output** — retries happen only before the first emitted delta. A failure after partial output returns the partial `*ChatResult` plus a wrapped error and is never retried.
4. **No silent truncation** — a provider that closes the stream before any completion signal (`[DONE]`, a `finish_reason`, `message_stop`, a Gemini `finishReason`, `response.completed`) yields an error: retryable before the first delta, the partial result plus a wrapped error after it. Gemini is no longer exempt. An unmapped provider finish reason still counts as completion.

On the Responses API, a function call or answer text that a gateway delivers only on the terminal events (`response.output_item.done` / `response.completed`) instead of as deltas is taken from them — emitted once, never duplicated — so a tool call can never end up with silently empty arguments.

Aborting from the delta handler returns the partial result alongside `*StreamAbortedError` — the parser goroutine is always released, so aborted streams leak nothing.

### Tool-call loop

```go
for {
	res, err := chat.CallStream(ctx, req, func(d llm.Delta) error { return nil })
	if err != nil {
		return err
	}
	if len(res.ToolCalls) == 0 {
		return nil
	}
	req.Messages = append(req.Messages, res.AssistantMessage()) // every replay field
	for _, tc := range res.ToolCalls {
		out, err := execute(tc)
		req.Messages = append(req.Messages,
			llm.Message{Role: llm.RoleTool, ToolCallID: tc.ID, ToolName: tc.Name, Content: out, IsError: err != nil})
	}
}
```

`IsError` marks a failed tool execution (Anthropic `is_error`, Gemini `{"error": …}`; OpenAI formats have no flag, so describe the failure in `Content`). Tool results may carry image `Parts`: Anthropic and the Responses API take them natively, Gemini sends them as `inlineData` in the same turn, and Chat Completions (whose tool messages are text-only) receives them in a user message right after the tool results.

`RunTools` runs this loop for you (buffered `Call` only):

```go
res, transcript, err := llm.RunTools(ctx, chat, req, map[string]llm.ToolHandler{
	"get_weather": func(ctx context.Context, c llm.ToolCall) (string, error) { return lookup(c.Arguments) },
}, llm.ToolLoopOptions{MaxTurns: 8, Parallel: true})
```

`MaxTurns` bounds chat calls (default 8); `Parallel` runs one turn's handlers concurrently while results are appended in call order; `OnTurn` observes each turn. A handler error, panic or unknown tool becomes an `IsError` result and the loop continues. Assistant turns are replayed verbatim (thinking blocks, signatures). If the model still wants tools after `MaxTurns`, you get the last result, the transcript without the unanswered assistant turn, and `llm.ErrMaxToolTurns`. `req.Messages` is never mutated; the returned transcript is the full conversation.

The context is checked before every chat call and before each handler. On cancellation `RunTools` stops starting handlers (those not yet started record an `IsError` result carrying the context error) and returns the last completed `*ChatResult`, the transcript so far, and the context error (`errors.Is(err, context.Canceled)` / `context.DeadlineExceeded`).

On Gemini, a tool result's `ToolName` may be omitted — the SDK recovers the function name from the assistant `ToolCall` it answers, and errors loudly if it cannot.

## Extended thinking

- **OpenAI GPT-5.6+** — function tools plus reasoning cannot ride Chat Completions (`reasoning_effort` 400s). Those calls go to `POST /v1/responses` with `reasoning.effort` and `reasoning.summary=auto`; summaries land in `ReasoningContent`, every reasoning item lands in `ThinkingBlocks` (encrypted content as `Signature`) and is replayed in order; the legacy `ThinkingSignature` carries the last one. `Thinking: disabled` stays on Chat Completions with `reasoning_effort: none`. Other OpenAI models keep `reasoning_effort` on Chat Completions.
- **Anthropic** — every `thinking` and `redacted_thinking` block is parsed in both buffered and streaming modes into `ChatResult.ThinkingBlocks`, each with its own signature (redacted blocks keep their opaque `data`). For tool loops, replay them via `Message.ThinkingBlocks` (or `res.AssistantMessage()`): the SDK re-serializes every block where the model put it (`Layout`), or thinking first when there is no layout. The legacy single pair (`ReasoningContent` + `ThinkingSignature`) still works for one-block turns. Unsigned thinking replay is rejected locally with `ConfigError`. Thinking presets use **adaptive thinking**: `thinking: {type: adaptive}` plus `output_config.effort` set to `low`/`medium`/`high`/`xhigh`/`max` (`enabled` sends adaptive with no effort), never `budget_tokens`. `display: summarized` is sent with it, because recent models otherwise return signed blocks with no text and `ReasoningContent` stays empty (not under `Quirks.AnthropicToolJSON`). `Thinking: disabled` sends `{type: disabled}` — omitting the field leaves thinking **on** for models that think by default — and falls back per model when that is rejected, without using up a retry attempt (see Learn-once fallbacks); models that always think keep thinking, so lower the effort instead. Unset `MaxTokens` defaults to 16384 under adaptive thinking (an explicit value is sent as-is). A positive `ThinkingBudget` is the escape hatch for models that need the legacy form (e.g. Haiku 4.5 and older): `thinking: {type: enabled, budget_tokens: N}` (N >= 1024), `max_tokens` above N (unset → N + 8192; an impossible budget is a `ConfigError`), and forced tool use is rejected. With thinking on, `temperature` / `top_p` are omitted. `Extra["output_config"]` replaces the SDK-generated object, effort and JSON format included (shallow merge). In-band `RoleSystem` messages join the top-level `system` field, which changes the prompt prefix mid-conversation: it misses the cache and, on models that bind thinking to the prefix, invalidates signed thinking. `Quirks.AnthropicInlineSystem` sends them in place instead (Opus 4.8 and newer, except Sonnet 5; the message must follow a user turn and be last or precede a non-empty assistant turn, else a `ConfigError`). The SDK speaks API version `2023-06-01`; the newer `2026-10-21` only removes request features (any `temperature`/`top_p`/`top_k` is a 400), and `Quirks.AnthropicVersion` selects it.
- **DeepSeek** — `Thinking` sets the `thinking` object, and a level also `reasoning_effort` (`low`, `high`, `max`; `medium` goes out as `high`, `xhigh` as `max`). Without either the model thinks at `high`. Reasoning streams as `DeltaReasoning` fragments and lands in `ReasoningContent`. Assistant-turn replay echoes it as `reasoning_content`, which DeepSeek requires for tool loops. On a chat-completions request that carries tools, the key is echoed for **every** assistant turn, even where the provider returned no reasoning for that turn (empty value instead of a dropped key) — including turns that made no tool call themselves: DeepSeek documents that a tool-bearing request whose assistant turns omit `reasoning_content` returns 400 for *every* later request in the loop, so one elided turn would otherwise poison the rest of the session. Whether DeepSeek accepts a present-but-empty value is measured against the live API by `TestE2EDeepSeekEmptyReasoningEcho` (tag-gated), not assumed by the suite.
- **zai / GLM** — same fields, mapping and `DeltaReasoning` streaming as DeepSeek. GLM-5.3 and GLM-5.4 cannot turn thinking off: `disabled` sends `enabled` + `reasoning_effort: low`. Returned `reasoning_content` is replayed, which preserved thinking (the GLM-5.4 default) relies on; `Extra["thinking"]` can carry `clear_thinking`. GLM does **not** get the empty echo: no z.ai documentation asks for it, so `Quirks.EchoReasoningWithTools` is off.
- **Kimi** — K3 models always think and take `reasoning_effort` alone (`low`/`high`/`max`, plus `medium`/`xhigh` on `kimi-k3.2-flash`); a level the model lacks is rounded up and `disabled` sends `low`. K2.5, K2.6 and K2.7 take the `thinking` object, which K2.7 cannot disable. Moonshot fixes sampling on all of them, so `Temperature` / `TopP` are not sent (`Quirks.FixedSampling`; another host of the open weights still gets them). `reasoning_content` is replayed, as Kimi requires.
- **OpenRouter** — `Thinking` is sent as the `reasoning` object: a level as `effort`, `enabled` as `enabled: true`, `disabled` as `effort: none` (a 400 on models that must reason), and a positive `ThinkingBudget` as `max_tokens` instead of an effort. The response's `reasoning_details` land in `ChatResult.ReasoningDetails`, reassembled when streamed, and go back unmodified on the assistant turn (then without `reasoning_content`); signed and encrypted reasoning survives tool loops only that way. Another id for OpenRouter needs `Quirks{ReasoningObject: true, MaxCompletionTokens: true}`. `Extra` reaches its other fields (`provider`, `models`, `cache_control`, …).
- **Gemini** — a prompt blocked by safety (`promptFeedback.blockReason`, no candidates) completes with `content_filter` instead of erroring. `thought: true` parts map to reasoning deltas; `thinkingConfig` is derived from `Thinking` / `ThinkingBudget`. `thoughtSignature`s are captured per function call (`ToolCall.Signature`) and on text parts (`ThinkingSignature`) and replayed on the same parts — Gemini 3 rejects a function-call turn whose signature is missing.
- **OpenAI-format gateways (LiteLLM, vLLM, OpenRouter, …)** — responses are accepted in every documented reasoning shape: `reasoning_content` (LiteLLM standardized), the `reasoning` string alias (OpenRouter), and the typed `reasoning_details` array (OpenRouter; `reasoning.text`/`reasoning.summary` fold in order; the other types carry no prose). Precedence: `reasoning_content`, then `reasoning`, then the `reasoning_details` fold, then typed `thinking` chunks. Response shapes are parsed tolerantly, because a shape quirk must never discard a generation that was already produced and billed: `content` may be a string or an array of typed chunks (Mistral: `text` chunks become `Content`, `thinking` chunks become reasoning), tool-call `arguments` may be a JSON string or the object itself (any other non-null value is surfaced as its JSON text for your handler to reject, never replaced by `{}`), usage counts may be integers, floats or numeric strings (a malformed usage object reads as zero), and a non-object `error` value never fails a response that carries a completion. Gateways that require an explicit opt-in get it via `Quirks.IncludeReasoning`, which sends the legacy `include_reasoning: true` next to `reasoning_effort` (ignored under `Quirks.ReasoningObject`). The flag is off by default — strict OpenAI-format endpoints reject unknown parameters.

`ThinkingBudget`, when positive, overrides the selected non-disabled thinking preset (Anthropic switches to the legacy `budget_tokens` form, 1024-token minimum). Canonical `max` selects the highest portable preset: OpenAI Chat Completions `high`, Responses `max`, Gemini 24576, Anthropic effort `max`; DeepSeek, GLM, Kimi K3 and OpenRouter `max`. `xhigh` is sent as is to OpenAI and Anthropic (older models reject it); DeepSeek and GLM get `max`, Gemini 24576.

## Learn-once fallbacks

When a provider rejects a request pattern, the SDK learns the constraint **once per provider** (shared across every `ChatClient` you mint) and never re-pays the failed round-trip:

| Trigger (provider 400) | Learned fallback |
|---|---|
| Rejects `stream_options` | omit `stream_options` from streaming requests |
| Names `/v1/responses` as the tools+reasoning path | retry on `POST /responses` (keeps reasoning on) |
| Rejects `reasoning_effort` + tools (legacy) | pin `reasoning_effort: "none"` (not for models that always think, which reject that too) |
| Rejects streaming itself | downgrade to buffered calls permanently |
| Anthropic model rejects `thinking.type: disabled` | send the replacement the error names (`between_tools`), else omit the field — learned **per model** once the replacement was accepted, and never counted against `MaxAttempts`. An error about something that needs thinking on (`… requires thinking`) is returned as is |
| Answers a streamed request with a non-SSE body | consume that JSON response directly, then use buffered calls permanently (no duplicate generation) |

Every engagement is observable: `WithLearnObserver(func(LearnEvent))` registers a per-SDK callback (taking precedence over the process-wide `SetLearnObserver`) fired once per engaged fallback, with the kind (`buffered`, `responses`, `none_effort`, `drop_stream_options`, `thinking_off`), provider id, triggering HTTP status, and the provider's error message. Nil (default) disables observation. The callback runs on the request goroutine — keep it fast and never call back into the SDK from it.

## Retry policy

8 attempts, exponential backoff capped at 30s with ±20% jitter (both configurable per SDK with `WithRetryPolicy(llm.RetryPolicy{MaxAttempts, MaxBackoff})`; `MaxAttempts: 1` disables retries), `Retry-After-Ms` or `Retry-After` (seconds, fractions included, or HTTP-date) honored and capped at 120s, context cancellation honored between and during attempts. Retryable statuses include 408/429/5xx plus Cloudflare 520–524 and Anthropic 529; an `x-should-retry: true|false` response header overrides the status (`true` is ignored on 400 and on exhausted billing). A 429 that means an empty balance or a spent plan window (OpenAI `insufficient_quota`, Anthropic spend limits, Kimi `exceeded_current_quota_error`, Z.ai 1113 and its usage limits, a Gemini per-day quota) is not retried; Gemini's per-minute limits, worded like an empty balance, are. A 429 that says `false` returns `*RateLimitError` at once, delay included. Persistent 429s surface as `*llm.RateLimitError{Attempts, RetryAfter}` — including when the retry sleep is cut short by a deadline, so the caller never loses the retry signal. When a backoff or `Retry-After` wait would outlive the context deadline, the SDK does not sleep: it returns the last `*APIError` / transport error immediately, also matching `context.DeadlineExceeded` under `errors.Is`. Oversized responses (50MB; 8MB for model lists; 256MB of events per stream) are terminal and never retried. A TLS certificate that fails verification (unknown authority, wrong host, expired) is terminal too — the first attempt's error is returned as is, matching `*tls.CertificateVerificationError` under `errors.As` — while DNS, dial, reset and timeout failures stay retryable. A 429 whose body is billing exhaustion (`insufficient_quota`, `exceeded your current quota`, `insufficient balance`, `no resource package`, Anthropic `enforced_spend_limit_reached`) is not retryable and fails on the first attempt. `RateLimitError` unwraps to `*APIError` for `errors.As` access to `Status`/`Retryable`.

## Timeouts & cancellation

- The pooled transport honors `HTTP_PROXY` / `HTTPS_PROXY` / `NO_PROXY` via `http.ProxyFromEnvironment`. It bounds each TLS handshake at 10s (a stalled handshake is retried instead of consuming the call budget) and health-checks HTTP/2 connections with a ping after 30s without a frame, closing one that does not answer within 15s, so a silently dropped connection is not reused. `WithTransport` replaces it wholesale.
- The request timeout (`WithRequestTimeout`, per-client `SetRequestTimeout` — race-safe, swap is atomic) is the wall-clock budget of the **whole call, retries included**, for buffered chat, streaming, speech, transcription and embeddings alike — a failing provider can never hold a caller for timeout × attempts.
- Streaming: per-attempt SSE reads are additionally bounded by the idle watchdog.
- Every wait (backoff, Retry-After, stream reads) selects on the caller's context — cancellation propagates everywhere, and a cancelled call never misreports as "retry exhausted".
- Response bodies are capped (50 MB chat, 8 MB listings, 4 MiB per SSE event, on one line or several, 256 MiB of events per stream) as an OOM bound. A stream past its cap returns the partial result with an error.

## Error handling

`*ConfigError` (unknown/unauthenticated provider, invalid wiring, unknown role, no model), `*APIError{Provider, Status, Code, Message, Retryable}`, `*RateLimitError{Attempts, RetryAfter}` (unwraps to `*APIError`), `*StreamAbortedError` (returned together with the partial `*ChatResult`). A stream failure after partial output returns the partial `*ChatResult` plus a wrapped error and is never retried; the idle watchdog surfaces as `ErrIdleTimeout` (retried only before the first delta); wall-clock deadlines surface as context deadline errors. Recommended classification:

```go
var abort *llm.StreamAbortedError
var rl *llm.RateLimitError
var ae *llm.APIError
switch {
case errors.As(err, &abort):                 // consumer abort (partial result returned)
case errors.As(err, &rl):                    // back off rl.RetryAfter
case errors.As(err, &ae):                    // provider said no (ae.Status)
case errors.Is(err, llm.ErrIdleTimeout):     // stream went silent
case errors.Is(err, context.DeadlineExceeded): // wall-clock budget spent
}
```

API keys never appear in any error text: when a provider or gateway echoes the key — or the value of a credential-like custom header (name containing `auth`, `key`, `token`, `secret`, `cookie` or `password`) or the base URL — it is masked as `[redacted]`, in errors, observer events and error envelopes inside 2xx bodies (values shorter than 8 characters are not masked). A key or header value that cannot be sent (control characters, typically a trailing newline from a file) fails at once with a `ConfigError` naming the header. Provider error bodies are parsed per format (nested OpenAI envelope, Anthropic `error.type/message`, Gemini `error.status/message`) with a 512-byte raw-body fallback.

## Text-to-speech

`Speak` synthesizes speech via a provider's TTS endpoint. Supported wire formats: OpenAI-compatible (`POST {base}/audio/speech`, binary audio) and Gemini (`generateContent` with `AUDIO` response modality, base64 `inlineData`). Other formats return a `ConfigError`.

```go
res, err := sdk.Speak(ctx, "openai", "tts-1", llm.SpeakRequest{
    Text:  "Hello from go-llm-sdk",
    Voice: "alloy",           // required — no local default (never guessed)
    Format: "mp3",            // OpenAI-compat response_format (default "mp3")
    Speed: 1.0,               // optional, OpenAI-compat only
})
// res.Audio    — raw audio bytes exactly as the provider returned them
// res.Model    — the model that produced the audio
// res.MIMEType — the provider's Content-Type, or audio/mpeg when omitted
```

The SDK never transcodes: it returns the provider's bytes plus the MIME type the provider declared, falling back to the wire format's well-known default (`audio/mpeg` on the OpenAI path; Gemini's `inlineData.mimeType` is always present). A 2xx JSON error envelope from a gateway surfaces as a typed `*APIError` — JSON is never returned as audio. Requests carry the same retry ladder and error taxonomy as chat; empty `Text` or `Voice` fail fast with a `ConfigError`.

## Speech-to-text

`Transcribe` converts audio bytes to text via the provider's transcription endpoint. v1 supports the OpenAI-compatible wire format (`POST {base}/audio/transcriptions`, multipart/form-data); other formats return a `ConfigError`. The SDK never touches the filesystem — callers own the audio bytes.

```go
res, err := sdk.Transcribe(ctx, "openai", "whisper-1", llm.TranscribeRequest{
    Audio:    audio,            // required, non-empty, ≤25MB
    Filename: "probe.mp3",      // file part name (default "audio.wav")
    MIMEType: "audio/mpeg",     // audio part content type (default application/octet-stream)
    Language: "en",             // optional ISO-639-1 hint
    Prompt:   "context words",  // optional conditioning text
})
// res.Text        — recognized text
// res.Model       — model that produced the transcription
// res.Language, res.DurationSec — provider-reported, zero when omitted
```

Requests carry the same retry ladder and error taxonomy as chat. Oversized audio (>25MB), empty `Audio`/`Model`, and control characters in `Filename`/`MIMEType` (header injection) fail fast with a `ConfigError` before any network I/O. `Format` `"text"`, `"srt"` and `"vtt"` are not JSON: the raw response body is returned as `Text` (other fields zero). For the JSON formats (default, `json`, `verbose_json`) a 2xx body that is not JSON surfaces as a typed `*APIError`. Fields the provider does not report stay zero — the SDK never guesses.

## Counting tokens

`ChatClient.CountTokens(ctx, req)` returns the input token count of a request without generating: Anthropic `POST /v1/messages/count_tokens` and Gemini `:countTokens`. The request is validated like `Call` (`Extra` and sampling parameters are ignored). OpenAI-format providers, including the Responses API, have no such endpoint: the call returns `*UnsupportedError` (`errors.Is(err, llm.ErrUnsupported)`) without any network I/O, and the SDK never estimates. Same retry ladder, whole-call timeout, per-request `Headers` and attempt observer (operation `count_tokens`) as chat; a 2xx response without a valid count is a terminal `*APIError`.

```go
n, err := chat.CountTokens(ctx, &llm.ChatRequest{Messages: msgs, Tools: tools})
if errors.Is(err, llm.ErrUnsupported) { /* fall back to your own estimate */ }
```

## Embeddings

`Embed` turns texts into vectors via OpenAI-compatible `POST {base}/embeddings` or Gemini `batchEmbedContents`; Anthropic (no endpoint) returns a `ConfigError`. OpenAI-compatible requests ask for `encoding_format: base64` (little-endian float32, decoded by the SDK) so a 2048-input batch fits the response size cap; providers that ignore it and return float arrays are still accepted.

```go
res, err := sdk.Embed(ctx, "openai", "text-embedding-3-small", llm.EmbedRequest{
    Inputs:     []string{"first", "second"}, // required, each non-empty
    Dimensions: 256,                         // optional (0 = model default)
})
// res.Embeddings[i] is the vector for Inputs[i]; res.Usage.PromptTokens when reported
```

Vectors come back in input order (the SDK sorts by the provider's `index` — or trusts response order when a gateway omits it — and rejects a count or index mismatch with a typed `*APIError`). Large inputs are split into provider-sized batches (Gemini 100, OpenAI 2048) under one whole-call budget; a `models/` prefix on Gemini model ids is accepted. Same retry ladder, budget, headers and error taxonomy as chat.

## Thread safety

`SDK` and `Provider` are safe for concurrent use; `SetStreamIdleTimeout` and `SetLearnObserver` may be called while requests run. `ChatClient` is safe for concurrent `Call`/`CallStream`; `SetRequestTimeout` is race-safe (atomic swap) but should still be called before the first request so in-flight calls use one timeout. Learn-once state is shared per provider via atomics — monotonic, converging, race-free.

## Model discovery

`ListModels` hits each provider's models endpoint (Anthropic paginates with `after_id`, Gemini with `pageToken`), caches per SDK for 5 minutes (`WithModelCacheTTL(0)` disables, `ForceRefresh()` bypasses), and retries transient failures through the shared ladder: 3 attempts unless `WithRetryPolicy` sets `MaxAttempts`, honoring `Retry-After`, under a whole-call budget of 30s unless `WithRequestTimeout` is set (a malformed body is not retried). OpenAI-format listings accept `{data:[…]}`, `{models:[…]}` or a bare array (Together AI). Anthropic `has_more` without a `last_id` is an error, never a partial list. Results are deep-copied on every read (mutating `Capabilities` cannot corrupt the cache) and an empty successful listing is cached like any other. Concurrent cache misses share one upstream fetch. A listing longer than 100 pages returns `ErrModelListTruncated` — never a silently truncated list. Anthropic listings carry `ContextWindow` (`max_input_tokens`), `MaxOutputTokens` and `Capabilities`, the supported entries as dotted names (`thinking.types.adaptive`, `effort.max`). Fields the provider does not report stay zero — the SDK never guesses.

## Testing

```bash
make quality    # fmt + vet + tests
make test-race  # race detector
make lint       # golangci-lint (v2 config)
```

Live end-to-end tests against real APIs (tag-gated, never run in CI). The suite covers every provider you have credentials for — currently DeepSeek, Z.ai and OpenRouter. Each target skips when its key is absent.

```bash
go test -tags e2e -run 'TestE2E' -timeout 15m -v .
```

Credentials come from the environment or a repo-root `.env` file (`KEY=VALUE`); the file is gitignored and its contents are never logged. Override a target's model with `<ID>_E2E_MODEL` (e.g. `DEEPSEEK_E2E_MODEL`). Adding a provider is one `e2eTarget` entry in `e2e_test.go`.

Coverage sits at **98.6%** of statements (unit suite, no e2e), including the streaming failure-orchestration paths (deadline, 429, premature close, partial-output) that are usually the blind spot of SDK test suites. The residual ~1% is unreachable defensive code (multipart writes into an in-memory buffer, `json.Marshal` of plain values, SSE shutdown races).

## Repo guidance

See [AGENTS.md](AGENTS.md) for the architecture map, invariants, testing conventions, and the odek migration path.

## Upgrading to the next release (from v1.1.1)

New API only: `ChatResult.Layout` / `Message.Layout` (`BlockRef`, `BlockKind`), `ToolDef.Strict`, `ResponseMeta.StopReason`, `Quirks.AnthropicInlineSystem`, `LearnThinkingOff`, thinking level `xhigh`, built-in provider `openrouter`, `ChatResult.ReasoningDetails` / `Message.ReasoningDetails`, `Quirks.ReasoningObject` / `EffortLevels` / `ThinkingObjectModels` / `FixedSampling` / `MaxCompletionTokens`. Unkeyed literals of those structs need field names. Behavior changes:

| Area | v1.1.1 | Now | What to do |
|---|---|---|---|
| Assistant replay (Anthropic, Responses) | Always thinking, text, calls (Responses: reasoning, calls, text), whatever the model's order — a 400 on recent Claude models | The model's own order, via `Layout` | Append `res.AssistantMessage()`, or copy `Layout` |
| Anthropic `Thinking: "disabled"` | Field omitted: thinking stayed on for models that think by default | `{type: disabled}` sent, with a per-model fallback | — |
| Anthropic adaptive thinking | `ReasoningContent` empty on recent models | `display: summarized` sent | `Extra["thinking"]` to choose otherwise |
| Provider error text | Could contain the API key when the provider echoed it | Masked | — |
| Key or header with control characters | Retried through the whole ladder as a transport error | `ConfigError` before any I/O | Trim the key |
| Streams | Unbounded | 256 MiB of events, then partial result + error | — |
| Retry hints | `Retry-After` in whole seconds or a date | Also `Retry-After-Ms`, fractions, `x-should-retry` | — |
| Error body cut mid-read | Retried as a transport error | The `*APIError` with its status | — |
| Gemini call ids | Always `call_<n>` | The provider's id when it reports one | Do not parse ids |
| `gpt-6*` | `max_tokens`, `temperature` sent | `max_completion_tokens`, no `temperature` / `top_p`, as for `gpt-5*` | — |
| Base URL without a host | Accepted, failed on every request | Rejected as invalid configuration | — |
| Invalid JSON in a replayed `ToolCall.Arguments` (Anthropic, Gemini) | Opaque marshal error | `ConfigError` naming message and call | — |
| OpenRouter | No built-in entry; `Thinking` ignored, `reasoning_details` signatures and encrypted entries dropped | Built in: listed when `OPENROUTER_API_KEY` is set. `WithProvider("openrouter", …)` inherits its quirks (`reasoning` object, `reasoning_details` replay, `max_completion_tokens`) | `WithQuirks(llm.Quirks{})` for the old body |
| DeepSeek thinking levels | `thinking` only: every level ran at the default `high` | Also `reasoning_effort` `low` / `high` / `max` | Expect `max` and `xhigh` to cost more, `low` less |
| GLM-5.4 `Thinking: "disabled"` | `{type: disabled}`, a 400 | `enabled` + `reasoning_effort: low`, as for GLM-5.3 | — |
| Kimi | `Thinking` ignored; `max_tokens`, `temperature`, `top_p` always sent (K3 and K2.x reject other sampling values) | Mapped per model family; `max_completion_tokens`; no sampling fields on K3 / K2.5–K2.7 | — |
| OpenAI-format finish reasons | Z.ai `sensitive`, `model_context_window_exceeded` → `""` | `content_filter`, `length` | — |
| Cache writes on OpenAI-format usage | `cache_write_tokens` counted in `PromptTokens` | Moved to `CacheCreationTokens` | — |
| Kimi empty balance, Z.ai spent plan window (429) | Retried through the whole ladder | Returned after one attempt | — |
| Gemini per-minute quota (429) | Taken for an empty balance: `*APIError` after one attempt | Retried, then `*RateLimitError`; a per-day quota is a `*RateLimitError` after one attempt | — |
| Provider failure as finish reason (`network_error`, `insufficient_system_resource`, `error`) | A success with `FinishReason` `""` and cut-off content | An error, with the partial result | Check `err` before using the result |

## Upgrading to v1.1.1 (from v1.1.0)

A correctness, performance and compatibility pass. No exported API changed. Behavior changes:

| Area | v1.1.0 | v1.1.1 | What to do |
|---|---|---|---|
| Anthropic `Message.Cache` | `cache_control` on the first block, but only if it was text: a message opening with an image or document was silently left unmarked | On the first block, whatever its type | Text-first messages are byte-identical. Image- or document-first messages now carry a breakpoint (the stable-document-then-question pattern is cached): keep the request within Anthropic's 4 breakpoints |
| Anthropic finish reason | `model_context_window_exceeded` → `""` | `length` | On Anthropic `length` now covers both the `max_tokens` cap and the context window: raising `MaxTokens` does not help the latter |
| Anthropic usage | `ReasoningTokens` always 0 | `output_tokens_details.thinking_tokens` when reported | — |
| Inline image MIME | Mixed-case types (`IMAGE/PNG`) passed validation but went to the wire verbatim | Canonical lower-case on the wire, as documents already were | — |
| Streaming detection | Only a case-sensitive `text/event-stream` was streamed; SSE under another header failed as a JSON parse error | Case-insensitive, and SSE framing is recognized from the body | — |
| SSE line cap | 1 MiB per line | A line may be as large as the 4 MiB event cap | — |
| OpenAI-format parsing | Array `content`, object `arguments`, float usage counts or a string `error` failed the whole response | Parsed (see Extended thinking → gateways) | — |
| Responses streaming | A function call delivered without argument deltas ended with `{}` | Arguments / text are backfilled from the terminal events | — |
| Tool arguments | A `null` tool input surfaced as `"null"` (Anthropic, Gemini) | `"{}"`, as an absent input always was | — |
| Certificate errors | Retried through the whole ladder (~90s) as "retry exhausted" | Returned after one attempt | Fix the trust store / proxy CA |
| Transport | No TLS handshake timeout; no HTTP/2 health check; idle pool 20 (10 per host) | 10s handshake timeout; HTTP/2 pings; idle pool 100 (32 per host) | `WithTransport` users are unaffected |

## Upgrading to v1.1 (from v1.0)

v1.1 adds API only (`Refusal`, `ResponseMeta`, per-request `Headers`, `WithAttemptObserver`, `DocumentPart`, `ImageURLPart`, `RunTools`, `CountTokens`, `TopK`, `EmbedRequest.TaskType`, `Quirks.AnthropicToolJSON`); nothing exported is removed or renamed. Positional (unkeyed) literals of structs that gained fields need field names. Behaviors that changed on purpose:

| Area | v1.0 | v1.1 | What to do |
|---|---|---|---|
| Anthropic thinking | Presets sent `budget_tokens` (5000/1024/8192/16384); unset `MaxTokens` → budget + 8192; presets clamped to half of `MaxTokens` | Presets send adaptive thinking + `output_config.effort`; unset `MaxTokens` → 16384; `MaxTokens` as-is; `temperature`/`top_p` omitted; forced `ToolChoice` allowed | Set `ThinkingBudget` > 0 for models needing the legacy `budget_tokens` form (Haiku 4.5 and older) |
| Anthropic JSON mode | Forced synthetic tool folded into `Content`; errors with `Tools`, `ToolChoice`, thinking | Native `output_config.format` (reply text as-is); those combinations are allowed | Gateways lacking `output_config` set `Quirks.AnthropicToolJSON` for the old behaviour (byte-identical, errors included) |
| OpenAI-compatible embeddings | Float arrays requested | `encoding_format:"base64"` requested (float arrays still accepted) | — |
| Streaming | A mid-stream `{"error":…}` chunk or a bare `[DONE]` with no output ended as an empty success | Provider error / premature-close error | None; this surfaces real failures |
| Finish reasons | OpenAI `stop` with tool calls stayed `stop`; unknown Responses `incomplete` reasons leaked as `length` | `tool_calls`; `""` | Loops checking `len(res.ToolCalls) > 0` are unaffected |
| Empty content | Empty text blocks sent (provider 400) | Never sent; an empty Anthropic assistant turn is dropped and adjacent user turns merged | — |
| Gemini tools | `parameters` (OpenAPI subset) | `parametersJsonSchema` (full JSON Schema) | — |
| STT `text`/`srt`/`vtt` | JSON-decoded (failed after billing) | Raw body returned as `Text` | — |
| Redirects | Same-host https-to-http followed | Refused (credential leak), surfaces as `*APIError` | Point `WithBaseURL` at the final scheme and host |
| Oversized bodies / long backoff | Retried up to 8×; a wait past the deadline returned bare `DeadlineExceeded` | Terminal; the last provider error is returned immediately | — |
| `ListModels` | Ignored `WithRetryPolicy`, request timeout, `Retry-After` | Honours all three | — |

## Upgrading to v1.0 (from v0.7)

v1.0 removes or renames nothing exported. Existing code compiles unchanged unless it builds `ToolCall`, `Message`, `ChatRequest`, `ChatResult`, `ProviderConfig` or `Quirks` with positional (unkeyed) struct literals; those structs gained fields, so switch to field names. A few behaviors changed on purpose. Check these before upgrading:

| Area | v0.7 | v1.0 | What to do |
|---|---|---|---|
| Buffered timeout | Each of up to 8 attempts got the full request timeout | The request timeout (default 120s) covers the **whole call, retries included**, on `Call`, `Speak`, `Transcribe` and `Embed`, as streaming already did | Raise `WithRequestTimeout` if long calls relied on retries outliving one timeout; tune retries with `WithRetryPolicy` |
| DeepSeek usage | A cache miss counted as `CacheCreationTokens` | A miss is ordinary input in `PromptTokens`; only hits go to `CacheReadTokens` | Re-check cost math that priced misses as cache writes |
| Gemini usage | `CompletionTokens` excluded thinking; cached tokens stayed in `PromptTokens` | `CompletionTokens` includes thinking (as on every format); cached tokens move to `CacheReadTokens` | Use `Usage.InputTokens()` / `TotalTokens()` for totals |
| Gemini finish reason | A function-call turn returned `stop` | Returns `tool_calls`, like every other format | Loops checking `len(res.ToolCalls) > 0` are unaffected |
| Gemini truncated streams | A stream ending without `finishReason` was a silent success | It is a premature-close error (retried before the first delta, partial result + error after) | None; this surfaces real truncation |
| `Delta.ToolIndex` | Anthropic content-block / Responses output index | The call's position in `ChatResult.ToolCalls` on every format | Streaming UIs that grouped fragments by index on Anthropic or Responses |
| Anthropic thinking | Unset `MaxTokens` sent 8192 (rejected with budgets ≥ 8192); sampling fields sent | Unset `MaxTokens` → budget + 8192; `temperature`/`top_p` omitted; impossible budgets are a `ConfigError` | Requests that used to 400 now succeed |
| Thinking replay | One `ReasoningContent` + `ThinkingSignature` pair | Every block in `ThinkingBlocks` (incl. redacted), Gemini signatures per `ToolCall` | Append `res.AssistantMessage()` instead of copying fields by hand |
| Redirects | Followed to any host | Cross-host redirects are not followed (credential leak); they surface as `*APIError` | Point `WithBaseURL` at the final host |
| Validation | Sent to the provider | DeepSeek `json_schema`, malformed base URLs, control characters in `TranscribeRequest.Filename`/`MIMEType` are `ConfigError`s | — |
| `ListModels` | Silently truncated at 10 pages | Up to 100 pages, then `ErrModelListTruncated` | — |
| Error envelope with status 200 | `Transcribe` returned an empty text, `ListModels` an empty (cached) list, `Speak` the JSON as audio unless labelled `application/json` | `*APIError` | — |

## Status

v1.1.1 — stable. The exported API follows semantic versioning from here: breaking changes only in a new major version.

## License

[MIT](LICENSE)
