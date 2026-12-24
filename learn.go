package llm

import (
	"net/http"
	"regexp"
	"strings"
	"sync"
	"sync/atomic"
)

// LearnKind identifies which learn-once fallback flag engaged.
type LearnKind string

const (
	// LearnBuffered: streaming was rejected by the provider (explicit
	// "streaming not supported" 400) or a 2xx response arrived without an
	// SSE content type. Every later generation on this provider is buffered.
	LearnBuffered LearnKind = "buffered"
	// LearnResponses: the provider requires /v1/responses for
	// reasoning_effort combined with function tools.
	LearnResponses LearnKind = "responses"
	// LearnNoneEffort: the provider rejected reasoning_effort with tools;
	// effort is pinned to "none" for later requests.
	LearnNoneEffort LearnKind = "none_effort"
	// LearnDropStreamOpts: the provider rejected stream_options; the field
	// is omitted from later requests.
	LearnDropStreamOpts LearnKind = "drop_stream_options"
	// LearnThinkingOff: an Anthropic model rejected thinking.type
	// "disabled". Later requests for that model with Thinking "disabled"
	// send the replacement its error named ("between_tools"), or omit the
	// field when the model cannot turn thinking off. Fired per model.
	LearnThinkingOff LearnKind = "thinking_off"
)

// LearnEvent reports one learn-once constraint engaging. Status is the HTTP
// status that triggered the fallback (0 when none applied, e.g. a 2xx
// response that arrived without SSE framing); Message carries the provider
// error text when one exists.
type LearnEvent struct {
	Kind     LearnKind
	Provider string
	Status   int
	Message  string
}

var (
	learnObserverMu sync.RWMutex
	learnObserver   func(LearnEvent)
)

// SetLearnObserver registers a process-wide callback fired once per engaged
// learn flag, at the moment the fallback decision is made. Nil (the default)
// disables observation entirely. Delivery is at-most-once: a callback
// registered after a flag engaged (or swapped during the engaging call) does
// not retroactively receive that engagement. The callback runs on the request
// goroutine: keep it fast and non-blocking; it must never call back into the
// SDK and must not panic.
func SetLearnObserver(fn func(LearnEvent)) {
	learnObserverMu.Lock()
	learnObserver = fn
	learnObserverMu.Unlock()
}

func notifyLearn(ev LearnEvent) {
	learnObserverMu.RLock()
	fn := learnObserver
	learnObserverMu.RUnlock()
	if fn != nil {
		fn(ev)
	}
}

// engageLearn flips a learn-once flag exactly once (CAS) and fires the
// observer on the engaging call only. apiErr may be nil when no HTTP error
// triggered the fallback. Behavior is otherwise identical to Store(true):
// the caller's case guards remain the routing decision.
func (pc *providerClient) engageLearn(flag *atomic.Bool, kind LearnKind, apiErr *APIError) {
	if flag.CompareAndSwap(false, true) {
		pc.notifyLearned(kind, apiErr)
	}
}

// notifyLearned fires the learn observer.
func (pc *providerClient) notifyLearned(kind LearnKind, apiErr *APIError) {
	ev := LearnEvent{Kind: kind, Provider: pc.cfg.ID}
	if apiErr != nil {
		ev.Status = apiErr.Status
		ev.Message = apiErr.Message
	}
	if pc.opts.observer != nil {
		pc.opts.observer(ev)
		return
	}
	notifyLearn(ev)
}

// thinkingOff is the thinking.type sent for a request with Thinking
// "disabled" on an Anthropic-format endpoint; anthropicOffOmit for every
// other request. No quirk gates it, as none gates adaptive thinking.
func (pc *providerClient) thinkingOff(req *ChatRequest, model string) string {
	if pc.cfg.Format != FormatAnthropic || req == nil || req.Thinking != "disabled" {
		return anthropicOffOmit
	}
	if v, ok := pc.learn.thinkingOff.Load(model); ok {
		return v.(string)
	}
	return anthropicOffDisabled
}

var (
	// thinkingParam finds the parameter in a (lower-cased) error message; a
	// model or tool name such as "claude-x-thinking" is not it.
	thinkingParam = regexp.MustCompile(`(?:^|[^a-z0-9_-])thinking(?:[^a-z0-9_-]|$)`)
	// paramRefused is how servers say that a field or its value is not taken.
	paramRefused = regexp.MustCompile(`not support|unsupported|not (?:permitted|allowed|accept|available|valid|recognized)|unknown|unrecognized|unexpected|invalid|input should be|must be one of|always on|does not match any|not a valid|required for this model|(?:cannot|can't) be (?:disabled|turned off)|between_tools`)
	// needsThinking marks a conflict between thinking being off and something
	// else in the request: the caller's to resolve, never by thinking anyway.
	needsThinking = regexp.MustCompile(`\b(?:requires?|needs?|with|without|when|while|if|unless|combined?|together|conflicts?|incompatible|to use|enable|must be (?:on|enabled|adaptive)|thinking blocks?|thinking is (?:disabled|off))\b`)
	// fieldFirst matches what may stand before "thinking" when it is plainly
	// the subject: nothing, or "Unknown parameter:" and the like.
	fieldFirst = regexp.MustCompile(`^[^a-z]*(?:(?:unknown|unsupported|unrecognized|unexpected|invalid) (?:parameter|field|argument|key)s?[^a-z]*)?$`)
	// otherField is a request field; named ahead of thinking, it is what the
	// message is about.
	otherField = regexp.MustCompile(`\b(?:messages|system|tools|tool_choice|output_config|context_management|betas|container|mcp_servers|max_tokens|temperature|top_p|top_k|stop_sequences|metadata)\b`)
)

// thinkingTypeRejected reports whether a (lower-cased) 400 message rejects
// the thinking.type value itself. Gateways word that freely, but a message
// that reads as a conflict with another part of the request must not match:
// dropping the field would hide the caller's error and turn thinking on. In
// doubt the error stands, and more so when the request carries fields or beta
// headers of the caller's own (custom), which may be the real subject.
func thinkingTypeRejected(msg, sent, model string, extra map[string]any, custom bool) bool {
	// The two wordings Anthropic documents go on with advice that may
	// mention effort or messages: matched before the exclusions.
	if strings.Contains(msg, "thinking.type."+sent) && strings.Contains(msg, "not supported for this model") {
		return true
	}
	if sent == anthropicOffDisabled && strings.Contains(msg, "to turn thinking off on this model") {
		return true
	}
	at := thinkingParam.FindStringIndex(msg)
	if at == nil || !paramRefused.MatchString(msg) || otherField.MatchString(msg[:at[0]]) ||
		(custom && !fieldFirst.MatchString(msg[:at[0]])) {
		return false
	}
	// "not supported with <this model>" is no conflict.
	rest := strings.ReplaceAll(msg, "with this model", "")
	if model != "" {
		for _, p := range []string{"with ", "when using "} {
			rest = strings.ReplaceAll(rest, p+strings.ToLower(model), "")
		}
	}
	if strings.Contains(rest, "thinking.type") {
		rest = strings.ReplaceAll(rest, "must be", "") // names the values it takes
	}
	if needsThinking.MatchString(rest) {
		return false
	}
	// A field the caller added may be the subject wherever it is named.
	for k := range extra {
		if strings.Contains(msg, strings.ToLower(k)) || (k == "output_config" && strings.Contains(msg, "effort")) {
			return false
		}
	}
	return true
}

// thinkingOffStep walks one call down the values for Thinking "disabled":
// disabled → between_tools (only when the error offers it) → omitted. What it
// ends on is shared with later requests only once the provider accepted it,
// so a 400 about something else never changes them.
type thinkingOffStep struct {
	pc    *providerClient
	req   *ChatRequest
	model string
	sent  string    // value of the attempt in flight
	next  string    // replacement on trial
	cause *APIError // the rejection behind next; nil = nothing on trial
}

func (pc *providerClient) newThinkingOffStep(req *ChatRequest, model string) *thinkingOffStep {
	if model == "" && req != nil {
		model = req.Model
	}
	return &thinkingOffStep{pc: pc, req: req, model: model}
}

// value is the thinking.type for the attempt about to be sent.
func (s *thinkingOffStep) value() string {
	s.sent = s.next
	if s.cause == nil {
		s.sent = s.pc.thinkingOff(s.req, s.model)
	}
	return s.sent
}

// rejected handles the failed attempt's error and reports whether to retry
// immediately with the next value.
func (s *thinkingOffStep) rejected(apiErr *APIError) bool {
	if s.sent == anthropicOffOmit || apiErr.Status != http.StatusBadRequest {
		return false
	}
	if _, own := s.req.Extra["thinking"]; own {
		return false // the caller's object was sent, not ours
	}
	custom := len(s.req.Extra) > 0
	for k := range s.req.Headers {
		custom = custom || strings.EqualFold(k, "anthropic-beta")
	}
	msg := strings.ToLower(apiErr.Message)
	if !thinkingTypeRejected(msg, s.sent, s.model, s.req.Extra, custom) {
		return false
	}
	s.next, s.cause = anthropicOffOmit, apiErr
	if s.sent == anthropicOffDisabled && strings.Contains(msg, anthropicOffBetweenTools) {
		s.next = anthropicOffBetweenTools
	}
	return true
}

// accepted shares the value on trial after a successful response. The learned
// value only ever steps down.
func (s *thinkingOffStep) accepted() {
	if s.cause == nil {
		return
	}
	cause := s.cause
	s.cause = nil
	for {
		old, loaded := s.pc.learn.thinkingOff.LoadOrStore(s.model, s.next)
		if loaded {
			if old == s.next || old == anthropicOffOmit {
				return // another request learned it first
			}
			if !s.pc.learn.thinkingOff.CompareAndSwap(s.model, old, s.next) {
				continue
			}
		}
		s.pc.notifyLearned(LearnThinkingOff, cause)
		return
	}
}
