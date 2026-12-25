package llm

import (
	"bytes"
	"encoding/json"
	"strings"
)

// OpenRouter's reasoning_details: a typed array on assistant messages
// (reasoning.text with its signature, reasoning.summary, reasoning.encrypted,
// reasoning.server_tool_call, …) that must come back unmodified and in order
// in a tool loop. The SDK reads prose out of it (see foldReasoning) and
// otherwise treats the entries as opaque, unknown fields and types included.

// oaReasoningDetail is the prose carried by one entry; every other type
// (encrypted, server tool calls) has none.
type oaReasoningDetail struct {
	Type    oaFlexString `json:"type"`
	Text    oaFlexString `json:"text"`
	Summary oaFlexString `json:"summary"`
}

// oaReasoningDetails decodes the array tolerantly: another shape is absent,
// and an entry that is not an object is dropped.
type oaReasoningDetails struct {
	prose []oaReasoningDetail
	raw   []json.RawMessage // the entries verbatim, parallel to prose
}

func (d *oaReasoningDetails) UnmarshalJSON(b []byte) error {
	*d = oaReasoningDetails{}
	if len(b) == 0 || b[0] != '[' {
		return nil
	}
	var items []json.RawMessage
	_ = json.Unmarshal(b, &items) // b is an already-validated JSON array
	for _, it := range items {
		var p oaReasoningDetail
		if len(it) == 0 || it[0] != '{' || json.Unmarshal(it, &p) != nil {
			continue
		}
		d.prose = append(d.prose, p)
		d.raw = append(d.raw, it)
	}
	return nil
}

// replay is the array to hand back to the provider, nil when empty.
func (d *oaReasoningDetails) replay() json.RawMessage {
	if len(d.raw) == 0 {
		return nil
	}
	var b bytes.Buffer
	b.WriteByte('[')
	for i, it := range d.raw {
		if i > 0 {
			b.WriteByte(',')
		}
		b.Write(it)
	}
	b.WriteByte(']')
	return b.Bytes()
}

// reasoningDetailAccum rebuilds one entry from its stream fragments.
type reasoningDetailAccum struct {
	fields map[string]json.RawMessage
	prose  string // the field that streams in pieces: "text", "summary" or ""
	text   strings.Builder
}

// signed reports whether the entry's signature arrived, which ends it.
func (a *reasoningDetailAccum) signed() bool { return jsonPresent(a.fields["signature"]) }

func jsonPresent(raw json.RawMessage) bool {
	s := string(raw)
	return s != "" && s != "null" && s != `""`
}

// addReasoningDetails folds one chunk's entries into the accumulator. A text
// or summary fragment continues the last entry when it can belong to it;
// anything else (encrypted data, server tool calls) arrives whole.
func (a *streamAccum) addReasoningDetails(d *oaReasoningDetails) {
	for i, raw := range d.raw {
		var f map[string]json.RawMessage
		if json.Unmarshal(raw, &f) != nil {
			continue
		}
		p := d.prose[i]
		field, text := "", ""
		switch p.Type {
		case "reasoning.text":
			field, text = "text", string(p.Text)
		case "reasoning.summary":
			field, text = "summary", string(p.Summary)
		}
		if n := len(a.details); field != "" && n > 0 && a.details[n-1].continues(f, field, text) {
			last := a.details[n-1]
			last.text.WriteString(text)
			for k, v := range f {
				if k != field && !jsonPresent(last.fields[k]) {
					last.fields[k] = v
				}
			}
			continue
		}
		e := &reasoningDetailAccum{fields: f, prose: field}
		e.text.WriteString(text)
		a.details = append(a.details, e)
	}
}

// continues reports whether fragment f extends the entry: same type, no
// conflicting index or id, and no more text once the entry is signed.
func (a *reasoningDetailAccum) continues(f map[string]json.RawMessage, field, text string) bool {
	if a.prose != field || (text != "" && a.signed()) {
		return false
	}
	for _, k := range []string{"index", "id"} {
		have, got := a.fields[k], f[k]
		if jsonPresent(have) && jsonPresent(got) && !bytes.Equal(have, got) {
			return false
		}
	}
	return true
}

// reasoningDetails is the accumulated array, nil when none arrived.
func (a *streamAccum) reasoningDetails() json.RawMessage {
	var d oaReasoningDetails
	for _, e := range a.details {
		if _, sent := e.fields[e.prose]; e.prose != "" && (sent || e.text.Len() > 0) {
			e.fields[e.prose], _ = json.Marshal(e.text.String())
		}
		raw, err := json.Marshal(e.fields)
		if err != nil {
			continue // unreachable: every field is JSON the provider sent
		}
		d.raw = append(d.raw, raw)
	}
	return d.replay()
}
