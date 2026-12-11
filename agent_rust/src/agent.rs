//! Multi-turn agent loop: prompt -> stream parse -> tools -> verify -> repeat.
//!
//! Also hosts the two safety nets that keep long-horizon runs from wasting the
//! context window:
//! * [`LoopDetector`] — flags identical tool calls repeated within a window and
//!   edits that oscillate a file back to a previously seen state (A -> B -> A),
//!   and produces a corrective system diagnostic to inject into the next turn;
//! * [`compact_history`] — when the conversation exceeds its token budget, old
//!   tool responses are replaced by one-line stubs while the most recent turns
//!   stay verbatim.

use std::collections::{HashMap, VecDeque};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;
use serde_json::{json, Value};

use crate::protocol::{
    render_chatml, tool_response, Event, Message, StreamParser, ToolCall, RESP_OPEN,
};
use crate::repo_map::RepoMap;
use crate::sandbox::Sandbox;
use crate::verifier::{Verifier, VerifierReport};

// ---------------------------------------------------------------------------
// Loop detection
// ---------------------------------------------------------------------------
#[derive(Debug, Clone, PartialEq, Serialize)]
pub enum Diagnostic {
    RepeatedCall { fingerprint: String, count: usize },
    OscillatingEdit { path: String, period: usize },
}

impl Diagnostic {
    pub fn message(&self) -> String {
        match self {
            Diagnostic::RepeatedCall { fingerprint, count } => format!(
                "[loop-guard] You issued the identical tool call {count} times ({fingerprint}). Its result will not change. \
                 Re-read the last tool response, state what you learned in your reasoning, and choose a different action."
            ),
            Diagnostic::OscillatingEdit { path, period } => format!(
                "[loop-guard] Your edits to {path} returned the file to a state it had {period} edit(s) ago. You are oscillating \
                 between two versions. Run the tests to get new evidence before editing this file again."
            ),
        }
    }
}

#[derive(Debug)]
pub struct LoopDetector {
    window: usize,
    max_repeats: usize,
    recent: VecDeque<String>,
    file_states: HashMap<String, Vec<u64>>,
}

fn fnv1a(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

impl LoopDetector {
    pub fn new(window: usize, max_repeats: usize) -> Self {
        LoopDetector {
            window,
            max_repeats,
            recent: VecDeque::new(),
            file_states: HashMap::new(),
        }
    }

    /// Record a call before execution.
    pub fn observe_call(&mut self, call: &ToolCall) -> Option<Diagnostic> {
        let fp = call.fingerprint();
        self.recent.push_back(fp.clone());
        while self.recent.len() > self.window {
            self.recent.pop_front();
        }
        let count = self.recent.iter().filter(|f| **f == fp).count();
        (count >= self.max_repeats).then(|| Diagnostic::RepeatedCall {
            fingerprint: truncate(&fp, 120),
            count,
        })
    }

    /// Record a file's content after a successful write/patch.
    pub fn observe_file(&mut self, path: &str, content: &str) -> Option<Diagnostic> {
        let h = fnv1a(content);
        let states = self.file_states.entry(path.to_string()).or_default();
        let found = states
            .iter()
            .rposition(|s| *s == h)
            .map(|i| states.len() - i);
        states.push(h);
        match found {
            Some(period) if period >= 2 => Some(Diagnostic::OscillatingEdit {
                path: path.to_string(),
                period,
            }),
            _ => None,
        }
    }
}

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        format!("{}...", s.chars().take(n).collect::<String>())
    }
}

// ---------------------------------------------------------------------------
// Context compaction
// ---------------------------------------------------------------------------
pub fn estimate_tokens(messages: &[Message]) -> usize {
    messages.iter().map(|m| m.content.len() / 4 + 4).sum()
}

/// Replace old tool responses with stubs until the history fits `budget` tokens.
/// The system prompt and the last `keep_recent` messages are never touched.
pub fn compact_history(messages: &mut [Message], budget: usize, keep_recent: usize) -> usize {
    let mut compacted = 0;
    let protected_from = messages.len().saturating_sub(keep_recent);
    for i in 1..protected_from {
        if estimate_tokens(messages) <= budget {
            break;
        }
        let m = &mut messages[i];
        if m.content.starts_with(RESP_OPEN) && !m.content.contains("[elided]") {
            let lines = m.content.lines().count();
            let head: String = m.content.chars().skip(RESP_OPEN.len()).take(80).collect();
            m.content =
                format!("{RESP_OPEN}[elided] {lines} lines; began: {head}...</tool_response>");
            compacted += 1;
        }
    }
    compacted
}

// ---------------------------------------------------------------------------
// Model backends
// ---------------------------------------------------------------------------
pub trait Backend {
    fn complete(&mut self, prompt: &str) -> Result<String, String>;
}

/// Replays canned completions (tests, demos, offline CI).
pub struct ScriptedBackend {
    pub turns: VecDeque<String>,
    pub prompts: Vec<String>,
}

impl ScriptedBackend {
    pub fn new(turns: Vec<String>) -> Self {
        ScriptedBackend {
            turns: turns.into(),
            prompts: Vec::new(),
        }
    }
}

impl Backend for ScriptedBackend {
    fn complete(&mut self, prompt: &str) -> Result<String, String> {
        self.prompts.push(prompt.to_string());
        self.turns
            .pop_front()
            .ok_or_else(|| "script exhausted".to_string())
    }
}

/// Any external generator: prompt on stdin, completion on stdout
/// (e.g. a llama.cpp-compatible CLI or a thin HTTP client script).
pub struct CommandBackend {
    pub argv: Vec<String>,
}

impl Backend for CommandBackend {
    fn complete(&mut self, prompt: &str) -> Result<String, String> {
        let (prog, args) = self.argv.split_first().ok_or("empty model command")?;
        let mut child = Command::new(prog)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("cannot start model command: {e}"))?;
        child
            .stdin
            .take()
            .ok_or("no stdin")?
            .write_all(prompt.as_bytes())
            .map_err(|e| e.to_string())?;
        let out = child.wait_with_output().map_err(|e| e.to_string())?;
        if !out.status.success() {
            return Err(format!("model command exited with {:?}", out.status.code()));
        }
        Ok(String::from_utf8_lossy(&out.stdout).to_string())
    }
}

// ---------------------------------------------------------------------------
// Agent
// ---------------------------------------------------------------------------
#[derive(Debug, Clone)]
pub struct AgentConfig {
    pub max_turns: usize,
    pub context_budget_tokens: usize,
    pub repo_map_tokens: usize,
    pub verify_on_finish: bool,
    pub telemetry: Option<PathBuf>,
}

impl Default for AgentConfig {
    fn default() -> Self {
        AgentConfig {
            max_turns: 24,
            context_budget_tokens: 24_000,
            repo_map_tokens: 2_000,
            verify_on_finish: true,
            telemetry: None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Transcript {
    pub turns: usize,
    pub tool_calls: usize,
    pub tool_errors: usize,
    pub diagnostics: Vec<Diagnostic>,
    pub final_answer: String,
    pub reasoning_chars: usize,
    pub compactions: usize,
    pub verification: Option<VerifierReport>,
    pub stopped_by: String,
}

pub struct Agent<'a, B: Backend> {
    pub sandbox: &'a Sandbox,
    pub backend: B,
    pub cfg: AgentConfig,
    pub verifier: Verifier,
    pub messages: Vec<Message>,
}

fn now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

impl<'a, B: Backend> Agent<'a, B> {
    pub fn new(sandbox: &'a Sandbox, backend: B, cfg: AgentConfig) -> Self {
        Agent {
            sandbox,
            backend,
            cfg,
            verifier: Verifier::default(),
            messages: Vec::new(),
        }
    }

    fn telemetry(&self, event: &str, data: Value) {
        if let Some(path) = &self.cfg.telemetry {
            if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(path) {
                let _ = writeln!(
                    f,
                    "{}",
                    json!({"ts_ms": now_ms() as u64, "event": event, "data": data})
                );
            }
        }
    }

    pub fn system_prompt(&self, task: &str) -> String {
        let map = RepoMap::build(self.sandbox).render(self.cfg.repo_map_tokens, task);
        format!(
            "You are PROMETHEUS, an autonomous software engineer working inside a sandboxed repository.\n\
             Think inside a reasoning block, then either call exactly one tool with\n\
             <tool_call>{{\"name\": ..., \"arguments\": {{...}}}}</tool_call> or give your final answer.\n\
             Tools: {}\n\nRepository map:\n{}",
            Sandbox::tool_schema(),
            map
        )
    }

    pub fn run(&mut self, task: &str) -> Transcript {
        let mut t = Transcript {
            turns: 0,
            tool_calls: 0,
            tool_errors: 0,
            diagnostics: Vec::new(),
            final_answer: String::new(),
            reasoning_chars: 0,
            compactions: 0,
            verification: None,
            stopped_by: "max_turns".into(),
        };
        let mut guard = LoopDetector::new(8, 3);
        self.messages = vec![
            Message::new("system", self.system_prompt(task)),
            Message::new("user", task),
        ];
        self.telemetry("start", json!({"task": task}));

        while t.turns < self.cfg.max_turns {
            t.turns += 1;
            t.compactions += compact_history(&mut self.messages, self.cfg.context_budget_tokens, 6);
            let prompt = render_chatml(&self.messages);
            let completion = match self.backend.complete(&prompt) {
                Ok(c) => c,
                Err(e) => {
                    t.stopped_by = format!("backend_error: {e}");
                    break;
                }
            };
            self.messages
                .push(Message::new("assistant", completion.clone()));

            let mut parser = StreamParser::new();
            let mut events = parser.feed(&completion);
            events.extend(parser.finish());
            let mut text = String::new();
            let mut calls = Vec::new();
            let mut parse_errors = Vec::new();
            for e in events {
                match e {
                    Event::Text { text: s } => text.push_str(&s),
                    Event::Think { text: s } => t.reasoning_chars += s.len(),
                    Event::ToolCall { call } => calls.push(call),
                    Event::ToolCallError { error, .. } => parse_errors.push(error),
                    Event::Unterminated { block, .. } => {
                        parse_errors.push(format!("unterminated {block} block"))
                    }
                    _ => {}
                }
            }
            self.telemetry(
                "turn",
                json!({"turn": t.turns, "tool_calls": calls.len(), "parse_errors": parse_errors}),
            );

            if !parse_errors.is_empty() && calls.is_empty() {
                t.tool_errors += 1;
                self.messages.push(Message::new(
                    "system",
                    format!("[protocol] Your tool call could not be parsed: {}. Emit valid JSON with 'name' and 'arguments'.", parse_errors.join("; ")),
                ));
                continue;
            }
            if calls.is_empty() {
                t.final_answer = text.trim().to_string();
                t.stopped_by = "final_answer".into();
                break;
            }
            for call in calls {
                t.tool_calls += 1;
                if let Some(d) = guard.observe_call(&call) {
                    self.telemetry("diagnostic", json!(d));
                    self.messages.push(Message::new("system", d.message()));
                    t.diagnostics.push(d);
                    continue; // do not re-execute a looping call
                }
                let result = self.sandbox.dispatch(&call);
                if !result.ok {
                    t.tool_errors += 1;
                }
                if result.ok && (call.name == "write_file" || call.name == "patch_file") {
                    if let Some(path) = call.arguments.get("path").and_then(Value::as_str) {
                        if let Ok(abs) = self.sandbox.resolve(path) {
                            if let Ok(content) = std::fs::read_to_string(abs) {
                                if let Some(d) = guard.observe_file(path, &content) {
                                    self.messages.push(Message::new("system", d.message()));
                                    t.diagnostics.push(d);
                                }
                            }
                        }
                    }
                }
                self.telemetry("tool", json!({"name": call.name, "ok": result.ok, "ms": result.duration_ms as u64, "truncated": result.truncated}));
                self.messages.push(Message::new(
                    "tool",
                    tool_response(&call.name, &result.to_json()),
                ));
            }
        }
        if self.cfg.verify_on_finish {
            let report = self.verifier.run(self.sandbox);
            self.telemetry("verify", json!(report));
            t.verification = Some(report);
        }
        self.telemetry("end", json!({"stopped_by": t.stopped_by, "turns": t.turns}));
        t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(name: &str, args: Value) -> ToolCall {
        ToolCall {
            name: name.into(),
            arguments: args,
        }
    }

    #[test]
    fn repeated_calls_trigger_after_threshold() {
        let mut d = LoopDetector::new(8, 3);
        let c = call("read_file", json!({"path": "a"}));
        assert!(d.observe_call(&c).is_none());
        assert!(d.observe_call(&call("git_diff", json!({}))).is_none());
        assert!(d.observe_call(&c).is_none());
        assert!(matches!(
            d.observe_call(&c),
            Some(Diagnostic::RepeatedCall { count: 3, .. })
        ));
    }

    #[test]
    fn window_forgets_old_calls() {
        let mut d = LoopDetector::new(3, 3);
        let c = call("read_file", json!({"path": "a"}));
        d.observe_call(&c);
        d.observe_call(&c);
        for i in 0..3 {
            d.observe_call(&call("x", json!({"i": i})));
        }
        assert!(d.observe_call(&c).is_none());
    }

    #[test]
    fn oscillating_edits_are_detected() {
        let mut d = LoopDetector::new(8, 3);
        assert!(d.observe_file("a.py", "v1").is_none());
        assert!(d.observe_file("a.py", "v2").is_none());
        assert_eq!(
            d.observe_file("a.py", "v1"),
            Some(Diagnostic::OscillatingEdit {
                path: "a.py".into(),
                period: 2
            })
        );
        assert!(d.observe_file("b.py", "v1").is_none()); // per-file history
    }

    #[test]
    fn compaction_keeps_system_and_recent_turns() {
        let big = format!("{RESP_OPEN}{}</tool_response>", "line\n".repeat(2000));
        let mut msgs = vec![Message::new("system", "sys"), Message::new("user", "task")];
        for _ in 0..6 {
            msgs.push(Message::new("assistant", "call"));
            msgs.push(Message::new("tool", big.clone()));
        }
        let before = estimate_tokens(&msgs);
        let n = compact_history(&mut msgs, 6_000, 2);
        assert!(n > 0);
        assert!(estimate_tokens(&msgs) < before);
        assert_eq!(msgs[0].content, "sys");
        assert_eq!(msgs.last().unwrap().content, big); // most recent output untouched
    }
}
