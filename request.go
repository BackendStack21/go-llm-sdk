package llm

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	neturl "net/url"
	"slices"
	"strconv"
	"strings"
	"time"
)

// The single HTTP request path. Every entry point builds its request with
// newRequest (authentication, custom headers, header validation) and every
// buffered one runs it through exchange (size caps, retry hints, typed
// errors), so a rule added here holds for all of them.

// maxErrorBodySize bounds how much of a non-2xx body is read. Only the
// message is used; the status alone already classifies the failure.
const maxErrorBodySize = 1 << 20

// httpExchange describes one buffered request.
type httpExchange struct {
	method string
	url    string
	body   []byte
	ctype  string // request Content-Type ("" = no body)
	accept string // Accept header ("" = not sent)
	limit  int    // 2xx body cap in bytes
	what   string // names the body in the "exceeds" error
	// noPerCall skips the per-request headers carried by ctx.
	noPerCall bool
}

// newRequest builds an authenticated request. A value that cannot travel in
// an HTTP header (a key read with its trailing newline) is a ConfigError
// naming the header: net/http would reject it on every attempt, after the
// whole backoff ladder.
func (pc *providerClient) newRequest(ctx context.Context, x httpExchange) (*http.Request, error) {
	var rd io.Reader
	if x.body != nil {
		rd = bytes.NewReader(x.body)
	}
	req, err := http.NewRequestWithContext(ctx, x.method, x.url, rd)
	if err != nil {
		return nil, &ConfigError{Msg: "build request: " + pc.redact(err.Error())}
	}
	if x.ctype != "" {
		req.Header.Set("Content-Type", x.ctype)
	}
	if x.accept != "" {
		req.Header.Set("Accept", x.accept)
	}
	var perReq map[string]string
	if !x.noPerCall {
		perReq = reqHeadersFrom(ctx)
	}
	pc.setHeaders(req.Header, perReq)
	for name, values := range req.Header {
		if !validHeaderToken(name) {
			return nil, &ConfigError{Msg: pc.cfg.ID + ": Headers: invalid header name"}
		}
		for _, v := range values {
			if badHeaderValue(v) {
				return nil, &ConfigError{Msg: fmt.Sprintf("%s: the value of header %q contains control characters (an API key read with a trailing newline?)", pc.cfg.ID, name)}
			}
		}
	}
	return req, nil
}

// exchange sends one HTTP request and reads the full body (capped). Non-2xx
// responses return an *APIError with the Retry-After hint alongside.
func (pc *providerClient) exchange(ctx context.Context, client *http.Client, x httpExchange) (data []byte, hdr http.Header, ra time.Duration, err error) {
	req, err := pc.newRequest(ctx, x)
	if err != nil {
		return nil, nil, 0, err
	}
	resp, err := doObserved(ctx, client, req)
	if err != nil {
		return nil, nil, 0, pc.redactErr(err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		data, e, ra := pc.errorResponse(resp)
		return data, resp.Header, ra, e
	}
	data, err = io.ReadAll(io.LimitReader(resp.Body, int64(x.limit)+1))
	if err != nil {
		return nil, nil, 0, err
	}
	if len(data) > x.limit {
		return nil, nil, 0, terminal(fmt.Errorf("llm: %s exceeds %d bytes", x.what, x.limit))
	}
	return data, resp.Header, 0, nil
}

// errorResponse renders a non-2xx response. A body that fails mid-read
// still yields the typed error: the status was already received, and losing
// it would turn a definitive 4xx into a retryable transport error.
func (pc *providerClient) errorResponse(resp *http.Response) ([]byte, *APIError, time.Duration) {
	data, _ := io.ReadAll(io.LimitReader(resp.Body, maxErrorBodySize))
	e := pc.httpError(resp.StatusCode, data)
	switch strings.ToLower(strings.TrimSpace(resp.Header.Get("X-Should-Retry"))) {
	case "false":
		e.Retryable = false
	case "true":
		// 400 belongs to the learn-once fallbacks, and exhausted billing
		// stays exhausted whatever the header says.
		if e.Status != http.StatusBadRequest && !billingExhausted(e) {
			e.Retryable = true
		}
	}
	return data, e, retryHint(resp.Header, time.Now())
}

// retryHint reads the server's retry delay: Retry-After-Ms (OpenAI,
// Anthropic) when present, else Retry-After.
func retryHint(h http.Header, now time.Time) time.Duration {
	if ms, err := strconv.ParseFloat(strings.TrimSpace(h.Get("Retry-After-Ms")), 64); err == nil && ms > 0 {
		return capRetryAfter(ms / 1000)
	}
	return parseRetryAfter(strings.TrimSpace(h.Get("Retry-After")), now)
}

// ── secrets ──────────────────────────────────────────────────────────────

// minSecretLen is the shortest value masked in error text. Masking a dummy
// key ("k", "none", "EMPTY") would shred messages, and with them the
// learn-once fallbacks that read them.
const minSecretLen = 8

const redactedMark = "[redacted]"

// secrets lists the credential values this client sends: the API key, the
// values of credential-like custom headers and the base URL's userinfo, each
// also as JSON may escape it. Longest first, so that one secret inside
// another never leaves the rest of the longer one in clear.
func (pc *providerClient) secrets() []string {
	out := []string{pc.cfg.APIKey}
	for k, v := range pc.cfg.Headers {
		if credentialHeader(k) {
			out = append(out, v)
			if _, tok, ok := strings.Cut(v, " "); ok {
				out = append(out, tok) // "Bearer <token>"
			}
		}
	}
	if u, err := neturl.Parse(pc.cfg.BaseURL); err == nil && u.User != nil {
		pass, _ := u.User.Password()
		out = append(out, u.User.Username(), pass)
		out = append(out, strings.SplitN(u.User.String(), ":", 2)...) // as escaped in the URL
	}
	out = slices.DeleteFunc(out, func(s string) bool { return len(s) < minSecretLen })
	for _, s := range out {
		html, _ := json.Marshal(s) // escapes & < > as \u0026 …
		var plain bytes.Buffer
		enc := json.NewEncoder(&plain)
		enc.SetEscapeHTML(false)
		_ = enc.Encode(s)
		for _, q := range [][]byte{html, bytes.TrimSpace(plain.Bytes())} {
			esc := string(q[1 : len(q)-1]) // without the quotes
			out = append(out, esc, strings.ReplaceAll(esc, "/", `\/`))
		}
	}
	slices.SortFunc(out, func(a, b string) int { return cmp.Or(len(b)-len(a), strings.Compare(a, b)) })
	return slices.Compact(out)
}

// credentialHeader reports whether a header name suggests its value is a
// credential.
func credentialHeader(name string) bool {
	n := strings.ToLower(name)
	for _, s := range []string{"auth", "key", "token", "secret", "cookie", "password"} {
		if strings.Contains(n, s) {
			return true
		}
	}
	return false
}

// redact masks every credential of this client in s. Providers and gateways
// echo keys ("Incorrect API key provided: sk-…"), so provider text goes
// through here before it reaches an error.
func (pc *providerClient) redact(s string) string {
	for _, k := range pc.secrets() {
		s = strings.ReplaceAll(s, k, redactedMark)
	}
	return s
}

// redactedError carries err's text with credentials masked; the original
// stays reachable through errors.Is/As.
type redactedError struct {
	msg string
	err error
}

func (e *redactedError) Error() string { return e.msg }
func (e *redactedError) Unwrap() error { return e.err }

// redactErr masks this client's credentials in err's text. An error that
// wraps nothing is replaced outright, so no layer still holds the secret.
func (pc *providerClient) redactErr(err error) error {
	if err == nil {
		return nil
	}
	msg := err.Error()
	masked := pc.redact(msg)
	if masked == msg {
		return err
	}
	if errors.Unwrap(err) == nil {
		return errors.New(masked)
	}
	return &redactedError{msg: masked, err: err}
}

// redactURL renders a base URL without its userinfo.
func redactURL(raw string) string {
	u, err := neturl.Parse(raw)
	if err != nil {
		return "[malformed]"
	}
	if u.User == nil {
		return raw
	}
	u.User = neturl.User("redacted")
	return u.String()
}
