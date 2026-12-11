//! Streaming parser for the PROMETHEUS agentic protocol.
//!
//! The model emits ChatML with three kinds of structured spans:
//!
//! * a reasoning block (`THINK_OPEN` ... `THINK_CLOSE`), never shown to the user,
//! * `<tool_call>{"name": ..., "arguments": {...}}</tool_call>` requests,
//! * plain text, which is the user-facing answer.
//!
//! Tokens arrive in arbitrary chunks, so a tag can be split across chunk
//! boundaries (`"<too"` + `"l_call>"`).  [`StreamParser`] buffers only the
//! shortest suffix that could still become a tag, so user-visible text is
//! emitted with at most `max_tag_len - 1` characters of latency.

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const THINK_OPEN: &str = concat!("<", "think", ">");
pub const THINK_CLOSE: &str = concat!("</", "think", ">");
pub const TOOL_OPEN: &str = "<tool_call>";
pub const TOOL_CLOSE: &str = "</tool_call>";
pub const RESP_OPEN: &str = "<tool_response>";
pub const RESP_CLOSE: &str = "</tool_response>";
pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub name: String,
    pub arguments: Value,
}

impl ToolCall {
    /// Parse a tool-call body.  Accepts `name`/`tool` and `arguments`/`args`.
    pub fn parse(body: &str) -> Result<ToolCall, String> {
        let v: Value =
            serde_json::from_str(body.trim()).map_err(|e| format!("invalid JSON: {e}"))?;
        let obj = v.as_object().ok_or("tool call must be a JSON object")?;
        let name = obj
            .get("name")
            .or_else(|| obj.get("tool"))
            .and_then(Value::as_str)
            .ok_or("tool call needs a string 'name'")?
            .to_string();
        let arguments = obj
            .get("arguments")
            .or_else(|| obj.get("args"))
            .cloned()
            .unwrap_or(Value::Object(Default::default()));
        if !arguments.is_object() {
            return Err("'arguments' must be a JSON object".into());
        }
        Ok(ToolCall { name, arguments })
    }

    /// Canonical string used for loop detection (keys sorted by serde_json's map).
    pub fn fingerprint(&self) -> String {
        format!("{}:{}", self.name, self.arguments)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Event {
    Text {
        text: String,
    },
    ThinkStart,
    Think {
        text: String,
    },
    ThinkEnd,
    ToolCall {
        call: ToolCall,
    },
    ToolCallError {
        raw: String,
        error: String,
    },
    /// Stream ended inside a block (e.g. truncated generation).
    Unterminated {
        block: String,
        raw: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Mode {
    Text,
    Think,
    Tool,
}

#[derive(Debug)]
pub struct StreamParser {
    mode: Mode,
    pending: String,  // undecided suffix (possible partial tag)
    tool_buf: String, // body of the current tool call
}

impl Default for StreamParser {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamParser {
    pub fn new() -> Self {
        StreamParser {
            mode: Mode::Text,
            pending: String::new(),
            tool_buf: String::new(),
        }
    }

    /// Feed a chunk; returns the events that became unambiguous.
    pub fn feed(&mut self, chunk: &str) -> Vec<Event> {
        self.pending.push_str(chunk);
        let mut events = Vec::new();
        loop {
            let tags: &[&str] = match self.mode {
                Mode::Text => &[THINK_OPEN, TOOL_OPEN],
                Mode::Think => &[THINK_CLOSE],
                Mode::Tool => &[TOOL_CLOSE],
            };
            // Earliest complete tag in the buffer.
            let found = tags
                .iter()
                .filter_map(|t| self.pending.find(t).map(|i| (i, *t)))
                .min_by_key(|(i, _)| *i);
            match found {
                Some((idx, tag)) => {
                    let before: String = self.pending[..idx].to_string();
                    self.emit(&before, &mut events);
                    self.pending.drain(..idx + tag.len());
                    self.transition(tag, &mut events);
                }
                None => {
                    // Keep the longest suffix that is a prefix of any tag.
                    let keep = tags
                        .iter()
                        .map(|t| partial_suffix(&self.pending, t))
                        .max()
                        .unwrap_or(0);
                    let cut = self.pending.len() - keep;
                    let ready: String = self.pending[..cut].to_string();
                    self.emit(&ready, &mut events);
                    self.pending.drain(..cut);
                    break;
                }
            }
        }
        events
    }

    /// Flush at end of stream.
    pub fn finish(&mut self) -> Vec<Event> {
        let mut events = Vec::new();
        let rest = std::mem::take(&mut self.pending);
        match self.mode {
            Mode::Text => self.emit(&rest, &mut events),
            Mode::Think => {
                self.emit(&rest, &mut events);
                events.push(Event::Unterminated {
                    block: "think".into(),
                    raw: String::new(),
                });
            }
            Mode::Tool => {
                self.tool_buf.push_str(&rest);
                events.push(Event::Unterminated {
                    block: "tool_call".into(),
                    raw: std::mem::take(&mut self.tool_buf),
                });
            }
        }
        self.mode = Mode::Text;
        events
    }

    fn emit(&mut self, text: &str, events: &mut Vec<Event>) {
        if text.is_empty() {
            return;
        }
        match self.mode {
            Mode::Text => push_text(events, text, false),
            Mode::Think => push_text(events, text, true),
            Mode::Tool => self.tool_buf.push_str(text),
        }
    }

    fn transition(&mut self, tag: &str, events: &mut Vec<Event>) {
        match (self.mode, tag) {
            (Mode::Text, t) if t == THINK_OPEN => {
                self.mode = Mode::Think;
                events.push(Event::ThinkStart);
            }
            (Mode::Text, t) if t == TOOL_OPEN => {
                self.mode = Mode::Tool;
                self.tool_buf.clear();
            }
            (Mode::Think, _) => {
                self.mode = Mode::Text;
                events.push(Event::ThinkEnd);
            }
            (Mode::Tool, _) => {
                self.mode = Mode::Text;
                let raw = std::mem::take(&mut self.tool_buf);
                match ToolCall::parse(&raw) {
                    Ok(call) => events.push(Event::ToolCall { call }),
                    Err(error) => events.push(Event::ToolCallError { raw, error }),
                }
            }
            _ => {}
        }
    }
}

/// Merge adjacent text events so consumers see fewer, larger pieces.
fn push_text(events: &mut Vec<Event>, text: &str, think: bool) {
    match (events.last_mut(), think) {
        (Some(Event::Text { text: t }), false) | (Some(Event::Think { text: t }), true) => {
            t.push_str(text)
        }
        _ => events.push(if think {
            Event::Think { text: text.into() }
        } else {
            Event::Text { text: text.into() }
        }),
    }
}

/// Length of the longest suffix of `s` that is a proper prefix of `tag`.
fn partial_suffix(s: &str, tag: &str) -> usize {
    let max = tag.len().saturating_sub(1).min(s.len());
    (1..=max)
        .rev()
        .find(|&n| s.is_char_boundary(s.len() - n) && tag.starts_with(&s[s.len() - n..]))
        .unwrap_or(0)
}

/// Parse a complete completion in one go.
pub fn parse_completion(text: &str) -> Vec<Event> {
    let mut p = StreamParser::new();
    let mut ev = p.feed(text);
    ev.extend(p.finish());
    ev
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Message {
    pub role: String,
    pub content: String,
}

impl Message {
    pub fn new(role: &str, content: impl Into<String>) -> Self {
        Message {
            role: role.into(),
            content: content.into(),
        }
    }
}

/// Render a conversation with the ChatML template, ending with an open assistant turn.
pub fn render_chatml(messages: &[Message]) -> String {
    let mut out = String::new();
    for m in messages {
        out.push_str(IM_START);
        out.push_str(&m.role);
        out.push('\n');
        out.push_str(&m.content);
        out.push_str(IM_END);
        out.push('\n');
    }
    out.push_str(IM_START);
    out.push_str("assistant\n");
    out
}

pub fn tool_response(name: &str, payload: &Value) -> String {
    format!(
        "{RESP_OPEN}{}{RESP_CLOSE}",
        serde_json::json!({"name": name, "content": payload})
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn think(s: &str) -> String {
        format!("{THINK_OPEN}{s}{THINK_CLOSE}")
    }

    #[test]
    fn separates_think_tool_and_text() {
        let s = format!(
            "{}Hello {TOOL_OPEN}{{\"name\":\"read_file\",\"arguments\":{{\"path\":\"a.rs\"}}}}{TOOL_CLOSE} done",
            think("plan")
        );
        let ev = parse_completion(&s);
        assert_eq!(ev[0], Event::ThinkStart);
        assert_eq!(
            ev[1],
            Event::Think {
                text: "plan".into()
            }
        );
        assert_eq!(ev[2], Event::ThinkEnd);
        assert_eq!(
            ev[3],
            Event::Text {
                text: "Hello ".into()
            }
        );
        match &ev[4] {
            Event::ToolCall { call } => {
                assert_eq!(call.name, "read_file");
                assert_eq!(call.arguments["path"], "a.rs");
            }
            other => panic!("expected tool call, got {other:?}"),
        }
        assert_eq!(
            ev[5],
            Event::Text {
                text: " done".into()
            }
        );
    }

    #[test]
    fn handles_tags_split_across_every_boundary() {
        let s = format!(
            "{}A{TOOL_OPEN}{{\"tool\":\"git_diff\",\"args\":{{}}}}{TOOL_CLOSE}B",
            think("x y")
        );
        let reference = parse_completion(&s);
        // Feed one byte at a time: the parser must produce the same events.
        let mut p = StreamParser::new();
        let mut ev = Vec::new();
        for ch in s.chars() {
            ev.extend(p.feed(&ch.to_string()));
        }
        ev.extend(p.finish());
        let flatten = |v: &[Event]| -> Vec<Event> {
            let mut out: Vec<Event> = Vec::new();
            for e in v {
                match (out.last_mut(), e) {
                    (Some(Event::Text { text: a }), Event::Text { text: b }) => a.push_str(b),
                    (Some(Event::Think { text: a }), Event::Think { text: b }) => a.push_str(b),
                    _ => out.push(e.clone()),
                }
            }
            out
        };
        assert_eq!(flatten(&ev), flatten(&reference));
        assert!(ev
            .iter()
            .any(|e| matches!(e, Event::ToolCall { call } if call.name == "git_diff")));
    }

    #[test]
    fn text_is_not_held_back_unnecessarily() {
        let mut p = StreamParser::new();
        let ev = p.feed("plain words <");
        assert_eq!(
            ev,
            vec![Event::Text {
                text: "plain words ".into()
            }]
        );
        let ev = p.feed("b>");
        assert_eq!(ev, vec![Event::Text { text: "<b>".into() }]);
    }

    #[test]
    fn invalid_tool_json_is_reported_not_dropped() {
        let ev = parse_completion(&format!("{TOOL_OPEN}{{oops{TOOL_CLOSE}"));
        assert!(matches!(&ev[0], Event::ToolCallError { raw, .. } if raw == "{oops"));
        let ev = parse_completion(&format!(
            "{TOOL_OPEN}{{\"name\":\"x\",\"arguments\":[1]}}{TOOL_CLOSE}"
        ));
        assert!(matches!(&ev[0], Event::ToolCallError { error, .. } if error.contains("object")));
    }

    #[test]
    fn unterminated_blocks_are_flagged() {
        let ev = parse_completion(&format!("{THINK_OPEN}still thinking"));
        assert!(matches!(ev.last(), Some(Event::Unterminated { block, .. }) if block == "think"));
        let ev = parse_completion(&format!("{TOOL_OPEN}{{\"name\":"));
        assert!(
            matches!(ev.last(), Some(Event::Unterminated { block, raw }) if block == "tool_call" && raw.contains("name"))
        );
    }

    #[test]
    fn unicode_is_safe_at_chunk_boundaries() {
        let s = "héllo wörld ✓ <tool_call>{\"name\":\"t\",\"arguments\":{\"q\":\"ñ\"}}</tool_call>";
        let mut p = StreamParser::new();
        let mut ev = Vec::new();
        for ch in s.chars() {
            ev.extend(p.feed(&ch.to_string()));
        }
        ev.extend(p.finish());
        assert!(ev
            .iter()
            .any(|e| matches!(e, Event::ToolCall { call } if call.arguments["q"] == "ñ")));
    }

    #[test]
    fn chatml_rendering() {
        let msgs = vec![Message::new("system", "S"), Message::new("user", "U")];
        let expected = format!(
            "{IM_START}system\nS{IM_END}\n{IM_START}user\nU{IM_END}\n{IM_START}assistant\n"
        );
        assert_eq!(render_chatml(&msgs), expected);
        let r = tool_response("read_file", &serde_json::json!({"ok": true}));
        assert!(r.starts_with(RESP_OPEN) && r.ends_with(RESP_CLOSE));
    }

    #[test]
    fn fingerprint_is_stable() {
        let a = ToolCall::parse(r#"{"name":"x","arguments":{"b":1,"a":2}}"#).unwrap();
        let b = ToolCall::parse(r#"{"name":"x","arguments":{"a":2,"b":1}}"#).unwrap();
        assert_eq!(a.fingerprint(), b.fingerprint());
    }
}
