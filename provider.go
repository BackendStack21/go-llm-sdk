package llm

import (
	neturl "net/url"
	"slices"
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
	// ThinkingObjectModels lists model-name prefixes that take the
	// "thinking" object on a provider where ThinkingObject is off (Kimi
	// K2.x; the other Kimi models do not know the field).
	ThinkingObjectModels []string
	// ReasoningEffort: provider accepts reasoning_effort (OpenAI, DeepSeek,
	// GLM-5.2+). Together with ThinkingObject the levels sent are low, high
	// and max: medium goes out as high, xhigh as max.
	ReasoningEffort bool
	// EffortLevels maps model-name prefixes (the longest match wins, ""
	// matches every model) to the reasoning_effort values the model accepts.
	// Such a model takes reasoning_effort and no thinking object. A level it
	// lacks is rounded up, and "disabled" selects the lowest one, or "none"
	// where listed (Kimi K3 always thinks).
	EffortLevels map[string][]string
	// ReasoningObject: provider speaks OpenRouter's reasoning protocol. The
	// thinking preset is sent as the "reasoning" object, and
	// Message.ReasoningDetails is replayed as "reasoning_details".
	ReasoningObject bool
	// MaxCompletionTokens: send ChatRequest.MaxTokens as
	// max_completion_tokens for every model; the provider deprecated
	// max_tokens (Kimi, OpenRouter).
	MaxCompletionTokens bool
	// IncludeReasoning: the provider needs the explicit reasoning opt-in
	// flag on OpenAI-format requests. OpenRouter documents the legacy
	// `include_reasoning: true` as the equivalent of the canonical
	// `reasoning: {}` object; without some opt-in such gateways return no
	// reasoning at all.
	IncludeReasoning bool
	// ForceThinking lists model-name prefixes that reject
	// thinking.type=disabled outright (GLM-5.3 and 5.4 always reason; the
	// documented migration is {type: enabled} + reasoning_effort "low").
	ForceThinking []string
	// FixedSampling lists model-name prefixes whose temperature and top_p
	// this provider fixes and rejects (Kimi's own API); the fields are not
	// sent. Other hosts of the same open weights accept them.
	FixedSampling []string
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

// hasModelPrefix reports whether a lower-cased model matches any prefix.
func hasModelPrefix(model string, prefixes []string) bool {
	m := strings.ToLower(model)
	for _, p := range prefixes {
		if strings.HasPrefix(m, p) {
			return true
		}
	}
	return false
}

// forceThinkingModel reports whether the model must keep thinking enabled.
func (q Quirks) forceThinkingModel(model string) bool {
	return hasModelPrefix(model, q.ForceThinking)
}

// thinkingObjectModel reports whether the model takes the thinking object.
func (q Quirks) thinkingObjectModel(model string) bool {
	return q.ThinkingObject || hasModelPrefix(model, q.ThinkingObjectModels)
}

// effortLevels is the EffortLevels entry of the model's longest matching
// prefix, nil when there is none.
func (q Quirks) effortLevels(model string) []string {
	m := strings.ToLower(model)
	var levels []string
	best := -1
	for p, l := range q.EffortLevels {
		if len(p) > best && len(l) > 0 && strings.HasPrefix(m, p) {
			best, levels = len(p), l
		}
	}
	return levels
}

// effortNoneAllowed reports whether reasoning_effort "none" can be sent to
// the model.
func (q Quirks) effortNoneAllowed(model string) bool {
	if levels := q.effortLevels(model); levels != nil {
		return slices.Contains(levels, "none")
	}
	return !q.forceThinkingModel(model)
}

// effortOrder ranks the reasoning_effort vocabulary.
var effortOrder = []string{"none", "low", "medium", "high", "xhigh", "max"}

// lowHighMax is the vocabulary of DeepSeek and GLM.
var lowHighMax = []string{"low", "high", "max"}

// effortWithin renders a Thinking preset in a model's reasoning_effort
// vocabulary: the first accepted level at or above the one asked for, else
// the highest accepted one. "" (field omitted, the provider's default) for
// no preset and for "enabled".
func effortWithin(thinking string, levels []string) string {
	if thinking == "disabled" {
		thinking = "none"
	}
	at := slices.Index(effortOrder, thinking)
	if at < 0 {
		return ""
	}
	for _, l := range effortOrder[at:] {
		if slices.Contains(levels, l) {
			return l
		}
	}
	for i := at - 1; i >= 0; i-- {
		if slices.Contains(levels, effortOrder[i]) {
			return effortOrder[i]
		}
	}
	return ""
}

// temperatureForbiddenModels lists model prefixes that reject an explicit
// temperature parameter (only the provider default of 1 is accepted).
// Matching is model-name-based and provider-agnostic: OpenAI-compatible
// proxies serving these model IDs enforce the same constraint.
var temperatureForbiddenModels = []string{"o1", "o3", "o4", "gpt-5", "gpt-6", "kimi-for-coding", "k3"}

// modelForbidsTemperature reports whether an explicit temperature must be
// omitted for this model.
func modelForbidsTemperature(model string) bool {
	return hasModelPrefix(model, temperatureForbiddenModels)
}

// completionTokenModels lists model prefixes that reject max_tokens in
// favor of max_completion_tokens (OpenAI o-series, gpt-5 and gpt-6 families).
// Deliberately narrower than temperatureForbiddenModels: providers that
// deprecated max_tokens for every model set Quirks.MaxCompletionTokens.
var completionTokenModels = []string{"o1", "o3", "o4", "gpt-5", "gpt-6"}

// modelUsesCompletionTokens reports whether this model's token limit must
// be sent as max_completion_tokens.
func modelUsesCompletionTokens(model string) bool {
	return hasModelPrefix(model, completionTokenModels)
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
			Quirks:  Quirks{ThinkingObject: true, ReasoningEffort: true, EchoReasoningWithTools: true, NoJSONSchema: true},
		},
		{
			ID:      "zai",
			Format:  FormatOpenAI,
			BaseURL: "https://api.z.ai/api/paas/v4",
			EnvKeys: []string{"ZAI_API_KEY"},
			Quirks: Quirks{
				ThinkingObject:  true,
				ReasoningEffort: true,
				ForceThinking:   []string{"glm-5.3", "glm-5.4"},
			},
		},
		{
			ID:      "kimi",
			Format:  FormatOpenAI,
			BaseURL: "https://api.moonshot.ai/v1",
			EnvKeys: []string{"KIMI_API_KEY", "MOONSHOT_API_KEY"},
			Quirks: Quirks{
				MaxCompletionTokens:  true,
				ThinkingObjectModels: []string{"kimi-k2.5", "kimi-k2.6", "kimi-k2.7"},
				ForceThinking:        []string{"kimi-k2.7"},
				FixedSampling:        []string{"kimi-k3", "kimi-k2.5", "kimi-k2.6", "kimi-k2.7"},
				EffortLevels: map[string][]string{
					"kimi-k3":         {"low", "high", "max"},
					"kimi-k3.2-flash": {"low", "medium", "high", "xhigh", "max"},
				},
			},
		},
		{
			ID:      "anthropic",
			Format:  FormatAnthropic,
			BaseURL: "https://api.anthropic.com",
			EnvKeys: []string{"ANTHROPIC_API_KEY"},
			Quirks:  Quirks{ThinkingObject: true, AnthropicVersion: "2023-06-01"},
		},
		{
			ID:      "openrouter",
			Format:  FormatOpenAI,
			BaseURL: "https://openrouter.ai/api/v1",
			EnvKeys: []string{"OPENROUTER_API_KEY"},
			Quirks:  Quirks{ReasoningObject: true, MaxCompletionTokens: true},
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
