package llm

import (
	"context"
	"crypto/tls"
	"errors"
	"fmt"
	"math/rand/v2"
	"net/http"
	"strconv"
	"time"
)

// Retry policy, shared by every format. Eight attempts total (an initial
// attempt plus seven retries) with exponential backoff capped at 30s and
// ±20% jitter. Retry-After (seconds or HTTP-date) overrides backoff.
// Context cancellation is honored between attempts.
const (
	maxRetries        = 7
	maxRetryBackoff   = 30 * time.Second
	retryJitterFactor = 0.2
	// maxRetryAfter caps how long a server's Retry-After is honored. A
	// pathological or hostile value (e.g. "Retry-After: 86400") must not
	// wedge a call for hours; context cancellation can still break the
	// wait sooner.
	maxRetryAfter = 120 * time.Second
)

// retryableStatus reports whether an HTTP status should be retried.
// 529 is Anthropic's "overloaded" status. 520–524 are Cloudflare-origin
// incidents (CF-fronted providers emit these during origin hiccups).
func retryableStatus(code int) bool {
	switch code {
	case http.StatusRequestTimeout, http.StatusTooManyRequests,
		http.StatusInternalServerError, http.StatusBadGateway,
		http.StatusServiceUnavailable, http.StatusGatewayTimeout, 529:
		return true
	}
	return code >= 520 && code <= 524
}

// parseRetryAfter parses a Retry-After header value: either delay-seconds
// or an HTTP-date. Returns 0 when unparseable. The result is capped at
// maxRetryAfter.
func parseRetryAfter(v string, now time.Time) time.Duration {
	if v == "" {
		return 0
	}
	var d time.Duration
	if secs, err := strconv.ParseFloat(v, 64); err == nil {
		// Fractional seconds are off-spec but sent in practice.
		return capRetryAfter(secs)
	} else if t, err := http.ParseTime(v); err == nil {
		if delta := t.Sub(now); delta > 0 {
			d = delta
		}
	} else {
		return 0
	}
	if d > maxRetryAfter {
		d = maxRetryAfter
	}
	return d
}

// capRetryAfter converts server-sent seconds to a delay in
// [0, maxRetryAfter]. NaN and negative values are no hint.
func capRetryAfter(secs float64) time.Duration {
	if !(secs > 0) {
		return 0
	}
	if secs >= maxRetryAfter.Seconds() {
		return maxRetryAfter
	}
	return time.Duration(secs * float64(time.Second))
}

// backoffUnit is the exponential base; a package var so tests can shrink
// retries to microseconds.
var backoffUnit = time.Second

// backoffDelay returns the capped exponential backoff for attempt n
// (1-based retry number) with ±20% jitter. The cap applies after jitter,
// so the result never exceeds maxRetryBackoff.
func backoffDelay(attempt int) time.Duration {
	return backoffDelayCapped(attempt, maxRetryBackoff)
}

// backoffDelayCapped is backoffDelay with an explicit cap.
func backoffDelayCapped(attempt int, maxBackoff time.Duration) time.Duration {
	if attempt > 20 {
		// 2^20 units already dwarfs any sane cap; a larger shift would
		// overflow time.Duration (a long MaxAttempts ladder must never
		// wrap to a zero or negative backoff).
		attempt = 20
	}
	if attempt < 0 {
		return 0
	}
	d := time.Duration(1<<uint(attempt)) * backoffUnit
	jitter := time.Duration(float64(d) * retryJitterFactor)
	if jitter > 0 {
		d += time.Duration(rand.Int64N(int64(2*jitter))) - jitter
	}
	if d < 0 {
		d = 0
	}
	if d > maxBackoff {
		d = maxBackoff
	}
	return d
}

// retrySleep waits d (or ctx cancellation) and reports whether the caller
// should keep going.
func retrySleep(ctx context.Context, d time.Duration) bool {
	if d <= 0 {
		return ctx.Err() == nil
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return false
	case <-t.C:
		return true
	}
}

// waitRetry sleeps d before the next attempt unless d cannot fit in the
// context's remaining budget, in which case it returns false immediately
// instead of sleeping to the deadline. It also returns false when the
// context ends during the wait.
func waitRetry(ctx context.Context, d time.Duration) bool {
	if dl, ok := ctx.Deadline(); ok && time.Until(dl) <= d {
		return false
	}
	return retrySleep(ctx, d)
}

// withBudgetCause returns last (the final provider or transport error)
// annotated with why the ladder stopped, so the cause stays retrievable via
// errors.As while errors.Is(err, context.DeadlineExceeded/Canceled) still
// holds. When the wait was skipped because it exceeds the remaining
// budget, the deadline is reported.
func withBudgetCause(ctx context.Context, last error) error {
	cause := ctx.Err()
	if cause == nil {
		cause = context.DeadlineExceeded
	}
	return fmt.Errorf("%w (%w)", last, cause)
}

// RetryPolicy configures the retry ladder shared by chat (buffered and
// streaming), speech, transcription and embeddings. Zero fields keep the
// defaults.
type RetryPolicy struct {
	// MaxAttempts is the total number of attempts including the first
	// (default 8). 1 disables retries.
	MaxAttempts int
	// MaxBackoff caps one exponential backoff step (default 30s).
	// Retry-After from the server is honored independently (capped at
	// 120s).
	MaxBackoff time.Duration
}

// attempts resolves MaxAttempts (non-positive → default).
func (p RetryPolicy) attempts() int {
	if p.MaxAttempts > 0 {
		return p.MaxAttempts
	}
	return maxRetries + 1
}

// backoffCap resolves MaxBackoff (non-positive → default).
func (p RetryPolicy) backoffCap() time.Duration {
	if p.MaxBackoff > 0 {
		return p.MaxBackoff
	}
	return maxRetryBackoff
}

// permanentError reports a pre-response failure no retry can fix: a request
// that cannot be built, a stream past the size cap, or a TLS certificate that
// does not verify (unknown authority, wrong host, expired). Everything else
// at the transport level (DNS, dial, reset, timeout) stays retryable.
func permanentError(err error) bool {
	var ce *ConfigError
	var cv *tls.CertificateVerificationError
	return errors.As(err, &ce) || errors.As(err, &cv) || errors.Is(err, errStreamTooLarge)
}

// terminalError marks an attempt failure that must never be retried
// (request assembly or response parsing): withRetry unwraps and returns it.
type terminalError struct{ err error }

func (e *terminalError) Error() string { return e.err.Error() }

// terminal wraps err as non-retryable (nil stays nil).
func terminal(err error) error {
	if err == nil {
		return nil
	}
	return &terminalError{err: err}
}

// learnAction is what a learn-once hook asks of the retry ladder.
type learnAction int

const (
	learnNone      learnAction = iota // nothing learned: the error stands
	learnRetry                        // retry at once, within the attempt budget
	learnRetryFree                    // retry at once, without using up an attempt
)

// unretried429 is the final error for a 429 that must not be retried.
// Exhausted billing is no rate limit; any other 429 keeps its type and the
// server's delay, so the caller can plan the retry.
func unretried429(e *APIError, attempts int, ra time.Duration) error {
	if billingExhausted(e) {
		return e
	}
	return &RateLimitError{APIError: *e, Attempts: attempts, RetryAfter: ra}
}

// withRetry runs op under the client's retry policy — the single buffered
// ladder shared by chat, speech, transcription and embeddings. op returns
// the Retry-After hint alongside its error. learn, when non-nil, is offered
// every non-retryable *APIError and may ask for an immediate retry.
//
// Classification: 429 billing exhaustion fails fast; other 429s back off
// and surface as *RateLimitError when the ladder or the context ends, or at
// once when the server says not to retry;
// retryable statuses and transport errors back off; anything else (and any
// terminal error) is returned as is.
func (pc *providerClient) withRetry(ctx context.Context, op func() (time.Duration, error), learn func(*APIError) learnAction) error {
	return pc.withRetryN(ctx, pc.opts.retry.attempts(), op, learn)
}

// withRetryN is withRetry with an explicit attempt budget (n >= 1).
func (pc *providerClient) withRetryN(ctx context.Context, n int, op func() (time.Duration, error), learn func(*APIError) learnAction) error {
	var (
		rateErr *APIError // last 429
		rateRA  time.Duration
	)
	for attempt := 0; attempt < n; attempt++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		ra, err := op()
		if err == nil {
			pc.emitAttempt(ctx, nil, 0)
			return nil
		}
		var te *terminalError
		if errors.As(err, &te) {
			pc.emitAttempt(ctx, te.err, 0)
			return te.err
		}
		var ce *ConfigError
		if errors.As(err, &ce) {
			return err // the request cannot be built: retrying cannot help
		}
		last := attempt == n-1
		action := learnNone
		var apiErr *APIError
		if !errors.As(err, &apiErr) {
			// Transport error — retryable.
			if cerr := ctx.Err(); cerr != nil {
				// Interrupted by deadline/cancel, not exhaustion.
				pc.emitAttempt(ctx, err, 0)
				return cerr
			}
			if permanentError(err) {
				// E.g. a certificate that does not verify: backing off
				// through the whole ladder only delays the same failure.
				pc.emitAttempt(ctx, err, 0)
				return err
			}
			if last {
				pc.emitAttempt(ctx, err, 0)
				return fmt.Errorf("llm: retry exhausted (%d attempts): %w", n, err)
			}
			d := pc.retryDelay(0, attempt)
			pc.emitAttempt(ctx, err, d)
			if !waitRetry(ctx, d) {
				return withBudgetCause(ctx, err)
			}
			continue
		}
		switch {
		case apiErr.Status == http.StatusTooManyRequests:
			if !apiErr.Retryable {
				// Permanent: exhausted billing, or x-should-retry: false.
				pc.emitAttempt(ctx, apiErr, 0)
				return unretried429(apiErr, attempt+1, ra)
			}
			rateErr, rateRA = apiErr, ra
			if !last {
				d := pc.retryDelay(ra, attempt)
				pc.emitAttempt(ctx, apiErr, d)
				if !waitRetry(ctx, d) {
					// The wait would outlive (or died with) the context;
					// still surface the 429 — the caller needs
					// Status/RetryAfter to plan the retry.
					return &RateLimitError{APIError: *rateErr, Attempts: attempt + 1, RetryAfter: rateRA}
				}
				continue
			}
		case apiErr.Retryable && !last:
			d := pc.retryDelay(ra, attempt)
			pc.emitAttempt(ctx, apiErr, d)
			if !waitRetry(ctx, d) {
				return withBudgetCause(ctx, apiErr)
			}
			continue
		case learn != nil:
			action = learn(apiErr)
		}
		if action != learnNone {
			// Learn-once fallback engaged: retry immediately.
			pc.emitAttempt(ctx, apiErr, 0)
			if action == learnRetryFree {
				n++
				continue
			}
			if !last {
				continue
			}
			return apiErr
		}
		pc.emitAttempt(ctx, apiErr, 0)
		if rateErr != nil && !apiErr.Retryable && apiErr.Status != http.StatusTooManyRequests {
			// A definitive failure after earlier 429s.
			return apiErr
		}
		if rateErr != nil {
			return &RateLimitError{APIError: *rateErr, Attempts: attempt + 1, RetryAfter: rateRA}
		}
		return apiErr
	}
	return ctx.Err() // unreachable: attempts() >= 1
}
