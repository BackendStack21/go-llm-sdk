package llm

import (
	neturl "net/url"
	"strings"
)

// Format identifies a wire protocol family. The SDK translates the single
// canonical request shape into exactly one of these.
type Format string

const (
	// FormatOpenAI is the OpenAI chat-completions protocol — also spoken by
	// DeepSeek, Z.ai (GLM), Kimi/Moonshot and most self-hosted gateways.
	FormatOpenAI Format = "openai"
	// FormatAnthropic is the Anthropic Messages API.
	FormatAnthropic Format = "anthropic"
	// FormatGemini is the Google Gemini generateContent API.
	FormatGemini Format = "gemini"
)

// Quirks carries per-provider protocol deviations, resolved at registration
// time. This replaces odek's URL-sniffing: a custom base URL gets its
// format's default quirks unless the caller overrides them explicitly.
type Quirks struct {
	// ThinkingObject: provider accepts the Anthropic-style top-level
	// "thinking" object (DeepSeek, Z.ai GLM). The Anthropic format always
	// uses it, whatever this flag says.
	ThinkingObject bool
	// EchoReasoningWithTools: the provider requires the reasoning_content key
	// on every replayed assistant message while the request carries tools,
	// even for turns where it returned no reasoning itself. DeepSeek's
	// thinking mode rejects a bare omission with 400 "The reasoning_content
	// in the thinking mode must be passed back to the API" — which poisons
	// every later request in the tool loop, not just the offending one.
	EchoReasoningWithTools bool
	// AnthropicToolJSON: the Anthropic-format endpoint lacks
	// output_config.format, so JSON ResponseFormat is emulated with a forced
	// synthetic tool folded back into Content. Off for the built-in anthropic
	// provider (native structured outputs).
	AnthropicToolJSON bool
	// AnthropicInlineSystem: send RoleSystem messages that follow the first
	// conversation turn in place, as role "system" entries of messages,
	// instead of appending them to the top-level system field. That keeps
	// the prompt-cache prefix, and the signed thinking bound to it, valid.
	// Off by default: Opus 4.8, the 5.x models except Sonnet 5, and newer
	// accept it; older ones answer 400.
	AnthropicInlineSystem bool
	// ReasoningEffort: provider accepts reasoning_effort (OpenAI, GLM-5.3+).
	ReasoningEffort bool
	// IncludeReasoning: the provider needs the explicit reasoning opt-in
	// flag on OpenAI-format requests. OpenRouter documents the legacy
	// `include_reasoning: true` as the equivalent of the canonical
	// `reasoning: {}` object; without some opt-in such gateways return no
	// reasoning at all.
	IncludeReasoning bool
	// ForceThinking lists model-name prefixes that reject
	// thinking.type=disabled outright (GLM-5.3 always reasons; the
	// documented migration is {type: enabled} + reasoning_effort "low").
	ForceThinking []string
	// NoJSONSchema: the provider accepts response_format json_object but
	// rejects json_schema (DeepSeek); a json_schema ResponseFormat fails fast
	// with a ConfigError instead of a provider 400.
	NoJSONSchema bool
	// AnthropicVersion is the anthropic-version header value required by
	// FormatAnthropic providers ("2023-06-01").
	AnthropicVersion string
}

// ProviderConfig fully describes one inference endpoint. APIKey is resolved
// from EnvKeys (primary first) or set explicitly; it is never included in
// error text, logs, or String() output.
type ProviderConfig struct {
	ID      string
	Format  Format
	BaseURL string
	APIKey  string
	// EnvKeys lists environment variable names to consult, primary first
	// (aliases after). Resolution stops at the first non-empty value.
	EnvKeys []string
	Quirks  Quirks
	// Headers are extra HTTP headers sent on every request to this
	// provider (OpenRouter attribution, OpenAI-Organization, anthropic-beta,
	// api-key gateways, …). They are applied last, so they can override the
	// SDK's own headers; an empty value removes that header. Like APIKey,
	// header values are never logged or included in String().
	Headers map[string]string
}

func (c ProviderConfig) String() string {
	var b strings.Builder
	b.WriteString("llm.Provider{ID:")
	b.WriteString(c.ID)
	b.WriteString(" Format:")
	b.WriteString(string(c.Format))
	b.WriteString(" BaseURL:")
	b.WriteString(redactURL(c.BaseURL))
	b.WriteString(" Authenticated:")
	b.WriteString(strconvBool(c.APIKey != ""))
	b.WriteString("}")
	return b.String()
}

// GoString keeps %#v from printing the API key and header values.
func (c ProviderConfig) GoString() string { return c.String() }

func strconvBool(b bool) string {
	if b {
		return "true"
	}
	return "false"
}

// forceThinkingModel reports whether the model must keep thinking enabled.
func (q Quirks) forceThinkingModel(model string) bool {
	m := strings.ToLower(model)
	for _, p := range q.ForceThinking {
		if strings.HasPrefix(m, p) {
			return true
		}
	}
	return false
}

// temperatureForbiddenModels lists model prefixes that reject an explicit
// temperature parameter (only the provider default of 1 is accepted).
// Matching is model-name-based and provider-agnostic: OpenAI-compatible
// proxies serving these model IDs enforce the same constraint.
var temperatureForbiddenModels = []string{"o1", "o3", "o4", "gpt-5", "gpt-6", "kimi-for-coding", "k3"}

// modelForbidsTemperature reports whether an explicit temperature must be
// omitted for this model.
func modelForbidsTemperature(model string) bool {
	m := strings.ToLower(model)
	for _, prefix := range temperatureForbiddenModels {
		if strings.HasPrefix(m, prefix) {
			return true
		}
	}
	return false
}

// completionTokenModels lists model prefixes that reject max_tokens in
// favor of max_completion_tokens (OpenAI o-series, gpt-5 and gpt-6 families).
// Deliberately narrower than temperatureForbiddenModels: Z.ai/Moonshot
// models documented against max_tokens keep it.
var completionTokenModels = []string{"o1", "o3", "o4", "gpt-5", "gpt-6"}

// modelUsesCompletionTokens reports whether this model's token limit must
// be sent as max_completion_tokens.
func modelUsesCompletionTokens(model string) bool {
	m := strings.ToLower(model)
	for _, prefix := range completionTokenModels {
		if strings.HasPrefix(m, prefix) {
			return true
		}
	}
	return false
}

// builtinProviders returns the built-in registry, in stable order.
func builtinProviders() []ProviderConfig {
	return []ProviderConfig{
		{
			ID:      "openai",
			Format:  FormatOpenAI,
			BaseURL: "https://api.openai.com/v1",
			EnvKeys: []string{"OPENAI_API_KEY"},
			Quirks:  Quirks{ReasoningEffort: true},
		},
		{
			ID:      "gemini",
			Format:  FormatGemini,
			BaseURL: "https://generativelanguage.googleapis.com",
			EnvKeys: []string{"GEMINI_API_KEY", "GOOGLE_API_KEY"},
		},
		{
			ID:      "deepseek",
			Format:  FormatOpenAI,
			BaseURL: "https://api.deepseek.com",
			EnvKeys: []string{"DEEPSEEK_API_KEY"},
			Quirks:  Quirks{ThinkingObject: true, EchoReasoningWithTools: true, NoJSONSchema: true},
		},
		{
			ID:      "zai",
			Format:  FormatOpenAI,
			BaseURL: "https://api.z.ai/api/paas/v4",
			EnvKeys: []string{"ZAI_API_KEY"},
			Quirks: Quirks{
				ThinkingObject:  true,
				ReasoningEffort: true,
				ForceThinking:   []string{"glm-5.3"},
			},
		},
		{
			ID:      "kimi",
			Format:  FormatOpenAI,
			BaseURL: "https://api.moonshot.ai/v1",
			EnvKeys: []string{"KIMI_API_KEY", "MOONSHOT_API_KEY"},
		},
		{
			ID:      "anthropic",
			Format:  FormatAnthropic,
			BaseURL: "https://api.anthropic.com",
			EnvKeys: []string{"ANTHROPIC_API_KEY"},
			Quirks:  Quirks{ThinkingObject: true, AnthropicVersion: "2023-06-01"},
		},
	}
}

// validateProviderConfig checks a custom provider registration.
func validateProviderConfig(c ProviderConfig) error {
	if c.ID == "" {
		return &ConfigError{Msg: "provider ID is empty"}
	}
	if strings.ContainsAny(c.ID, " \t") {
		return &ConfigError{Msg: "provider ID contains whitespace: " + c.ID}
	}
	switch c.Format {
	case FormatOpenAI, FormatAnthropic, FormatGemini:
	default:
		return &ConfigError{Msg: c.ID + ": unknown format " + string(c.Format)}
	}
	if c.BaseURL == "" {
		return &ConfigError{Msg: c.ID + ": empty base URL"}
	}
	if !strings.HasPrefix(c.BaseURL, "http://") && !strings.HasPrefix(c.BaseURL, "https://") {
		return &ConfigError{Msg: c.ID + ": base URL must start with http:// or https://"}
	}
	u, err := neturl.Parse(c.BaseURL)
	if err != nil {
		return &ConfigError{Msg: c.ID + ": base URL is malformed"}
	}
	if u.Hostname() == "" {
		return &ConfigError{Msg: c.ID + ": base URL has no host"}
	}
	return nil
}

// envBaseURLKey returns the env var name that overrides a provider's base
// URL (e.g. "zai" → ZAI_BASE_URL).
func envBaseURLKey(id string) string {
	return strings.ToUpper(id) + "_BASE_URL"
}
