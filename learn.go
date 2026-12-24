package llm

import (
	"net/http"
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
	if model == "" {
		model = req.Model
	}
	if v, ok := pc.learn.thinkingOff.Load(model); ok {
		return v.(string)
	}
	return anthropicOffDisabled
}

// thinkingTypeRejected reports whether a (lower-cased) 400 message rejects
// the thinking.type value itself. A complaint about a thinking block in the
// messages, or about combining the value with an effort level, says nothing
// about the model and must surface instead.
func thinkingTypeRejected(msg, sent string) bool {
	// The two wordings Anthropic documents. Both go on with advice that may
	// mention effort, so they are matched before the exclusions.
	if strings.Contains(msg, "thinking.type."+sent) && strings.Contains(msg, "not supported for this model") {
		return true
	}
	if sent == anthropicOffDisabled && strings.Contains(msg, "to turn thinking off on this model") {
		return true
	}
	if !strings.Contains(msg, "thinking") || strings.Contains(msg, "messages.") || strings.Contains(msg, "effort") {
		return false
	}
	return strings.Contains(msg, sent) || strings.Contains(msg, "not supported")
}

// learnThinkingOff handles a 400 that rejects the thinking.type sent for
// Thinking "disabled", and reports whether to retry immediately. sent is the
// value the failed attempt carried. Each model steps down at most twice:
// disabled → between_tools (only when the error offers it) → omitted.
func (pc *providerClient) learnThinkingOff(req *ChatRequest, model, sent string, apiErr *APIError) bool {
	if sent == anthropicOffOmit || apiErr.Status != http.StatusBadRequest {
		return false
	}
	if _, own := req.Extra["thinking"]; own {
		return false // the caller's object was sent, not ours
	}
	msg := strings.ToLower(apiErr.Message)
	if !thinkingTypeRejected(msg, sent) {
		return false
	}
	next := anthropicOffOmit
	if sent == anthropicOffDisabled && strings.Contains(msg, anthropicOffBetweenTools) {
		next = anthropicOffBetweenTools
	}
	if model == "" {
		model = req.Model
	}
	var swapped bool
	if sent == anthropicOffDisabled {
		_, loaded := pc.learn.thinkingOff.LoadOrStore(model, next)
		swapped = !loaded
	} else {
		swapped = pc.learn.thinkingOff.CompareAndSwap(model, sent, next)
	}
	if swapped {
		pc.notifyLearned(LearnThinkingOff, apiErr)
	}
	// Not swapped: another request already learned it; retry on its value.
	return true
}
