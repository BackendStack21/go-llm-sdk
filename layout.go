package llm

import "strings"

// Block order of an assistant turn.
//
// ChatResult flattens a turn into Content, ThinkingBlocks and ToolCalls,
// which loses how those were interleaved. Providers that sign or check their
// own output care: Anthropic rejects a replayed turn whose thinking blocks
// moved relative to the text and tool calls around them, and the Responses
// API asks for items back in order with their phase. BlockRef records the
// order without duplicating the content, so consumers that ignore it keep
// working unchanged.

// BlockKind names one kind of assistant block.
type BlockKind string

const (
	BlockText     BlockKind = "text"
	BlockThinking BlockKind = "thinking"
	BlockToolCall BlockKind = "tool_call"
)

// BlockRef is one block of an assistant turn in provider order. The n-th
// thinking ref stands for ThinkingBlocks[n] and the n-th tool-call ref for
// ToolCalls[n]; text refs cut Content into consecutive pieces of Len bytes.
type BlockRef struct {
	Kind BlockKind
	Len  int // BlockText only: bytes of Content
	// Phase is the OpenAI Responses phase of a text block ("commentary",
	// "final_answer"); "" when not reported.
	Phase string
}

// orderedBlock is one block resolved against its message.
type orderedBlock struct {
	kind  BlockKind
	index int    // position in ThinkingBlocks or ToolCalls
	text  string // BlockText
	phase string
}

// orderedBlocks resolves m.Layout. It returns nil when there is no layout or
// it no longer describes the message (Content, ThinkingBlocks or ToolCalls
// were edited): builders then use the format's default order.
func (m *Message) orderedBlocks() []orderedBlock {
	if len(m.Layout) == 0 {
		return nil
	}
	out := make([]orderedBlock, 0, len(m.Layout))
	var thinking, calls, off int
	for _, r := range m.Layout {
		switch r.Kind {
		case BlockThinking:
			out = append(out, orderedBlock{kind: r.Kind, index: thinking})
			thinking++
		case BlockToolCall:
			out = append(out, orderedBlock{kind: r.Kind, index: calls})
			calls++
		case BlockText:
			if r.Len < 0 || r.Len > len(m.Content)-off {
				return nil
			}
			out = append(out, orderedBlock{kind: r.Kind, text: m.Content[off : off+r.Len], phase: r.Phase})
			off += r.Len
		default:
			return nil
		}
	}
	if thinking != len(m.ThinkingBlocks) || calls != len(m.ToolCalls) || off != len(m.Content) {
		return nil
	}
	return out
}

// anthropicOrder and responsesOrder are the block orders their request
// builders produce without a layout.
var (
	anthropicOrder = []BlockKind{BlockThinking, BlockText, BlockToolCall}
	responsesOrder = []BlockKind{BlockThinking, BlockToolCall, BlockText}
)

// finishLayout drops empty text blocks and returns the layout, or nil when
// replaying the flattened fields in the format's default order already
// reproduces it — the common case, which then costs nothing.
func finishLayout(refs []BlockRef, order []BlockKind) []BlockRef {
	var out []BlockRef
	needed := false
	stage, texts := 0, 0
	for _, r := range refs {
		if r.Kind == BlockText {
			if r.Len == 0 {
				continue
			}
			texts++
			needed = needed || texts > 1 || r.Phase != ""
		}
		out = append(out, r)
		for stage < len(order) && order[stage] != r.Kind {
			stage++
		}
		needed = needed || stage == len(order)
	}
	if !needed {
		return nil
	}
	return out
}

// blankText reports a text block Anthropic rejects as empty.
func blankText(s string) bool { return strings.TrimSpace(s) == "" }
