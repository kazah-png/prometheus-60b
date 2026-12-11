//! End-to-end agent episodes with a scripted model on throwaway repositories.

use prometheus_agent::agent::{Agent, AgentConfig, Diagnostic, ScriptedBackend};
use prometheus_agent::protocol::{THINK_CLOSE, THINK_OPEN, TOOL_CLOSE, TOOL_OPEN};
use prometheus_agent::sandbox::{Sandbox, SandboxConfig};
use prometheus_agent::testutil::TempDir;
use serde_json::json;

fn turn(thought: &str, call: Option<serde_json::Value>, text: &str) -> String {
    let mut s = format!("{THINK_OPEN}{thought}{THINK_CLOSE}");
    if let Some(c) = call {
        s.push_str(&format!("{TOOL_OPEN}{c}{TOOL_CLOSE}"));
    }
    s.push_str(text);
    s
}

fn buggy_crate(dir: &std::path::Path) {
    std::fs::create_dir_all(dir.join("src")).unwrap();
    std::fs::write(
        dir.join("Cargo.toml"),
        "[package]\nname = \"calc\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[workspace]\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("src/lib.rs"),
        "pub fn add(a: i32, b: i32) -> i32 {\n    a - b\n}\n\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn adds() {\n        assert_eq!(super::add(2, 3), 5);\n    }\n}\n",
    )
    .unwrap();
}

#[test]
fn scripted_episode_fixes_a_bug_and_verifies() {
    let t = TempDir::new("episode");
    buggy_crate(t.path());
    let sb = Sandbox::new(SandboxConfig::new(t.path())).unwrap();
    let script = vec![
        turn(
            "Inspect the implementation first.",
            Some(json!({"name": "read_file", "arguments": {"path": "src/lib.rs"}})),
            "",
        ),
        turn(
            "add() subtracts; replace the operator.",
            Some(
                json!({"name": "patch_file", "arguments": {"path": "src/lib.rs", "old": "a - b", "new": "a + b"}}),
            ),
            "",
        ),
        turn(
            "Confirm with the test-suite.",
            Some(
                json!({"name": "run_command", "arguments": {"argv": ["cargo", "test", "--quiet"]}}),
            ),
            "",
        ),
        turn(
            "Tests pass.",
            None,
            "Fixed `add` to use addition; `cargo test` passes.",
        ),
    ];
    let mut cfg = AgentConfig::default();
    let telemetry = t.path().join("telemetry.jsonl");
    cfg.telemetry = Some(telemetry.clone());
    let mut agent = Agent::new(&sb, ScriptedBackend::new(script), cfg);
    let tr = agent.run("Fix the failing test in calc");

    assert_eq!(tr.stopped_by, "final_answer");
    assert_eq!(tr.turns, 4);
    assert_eq!(tr.tool_calls, 3);
    assert_eq!(tr.tool_errors, 0, "{:#?}", agent.messages);
    assert!(tr.final_answer.starts_with("Fixed `add`"));
    assert!(tr.reasoning_chars > 0);
    // Reasoning is never part of the user-facing answer.
    assert!(!tr.final_answer.contains("Tests pass."));
    let v = tr.verification.expect("verification ran");
    assert!(v.compile_ok, "{}", v.summary());
    assert_eq!(v.test_pass_rate, 1.0, "{}", v.summary());
    assert!((v.reward - 1.0).abs() < 1e-9);
    // Prompt carried the repository map; tool output came back as tool_response.
    assert!(agent.backend.prompts[0].contains("src/lib.rs"));
    assert!(agent
        .messages
        .iter()
        .any(|m| m.role == "tool" && m.content.contains("\"ok\":true")));
    let log = std::fs::read_to_string(telemetry).unwrap();
    assert!(log.lines().count() >= 6 && log.contains("\"event\":\"verify\""));
}

#[test]
fn verifier_scores_an_unfixed_repository_below_one() {
    let t = TempDir::new("episode-unfixed");
    buggy_crate(t.path());
    let sb = Sandbox::new(SandboxConfig::new(t.path())).unwrap();
    let mut agent = Agent::new(
        &sb,
        ScriptedBackend::new(vec![turn("I give up.", None, "Not fixed.")]),
        AgentConfig::default(),
    );
    let tr = agent.run("Fix the failing test");
    let v = tr.verification.unwrap();
    assert!(v.compile_ok);
    assert_eq!(v.test_pass_rate, 0.0, "{}", v.summary());
    assert!((v.reward - 0.6).abs() < 1e-9);
}

#[test]
fn loop_guard_interrupts_repeated_calls_and_parse_errors() {
    let t = TempDir::new("episode-loop");
    std::fs::write(t.path().join("notes.txt"), "hello\n").unwrap();
    let sb = Sandbox::new(SandboxConfig::new(t.path())).unwrap();
    let read = json!({"name": "read_file", "arguments": {"path": "notes.txt"}});
    let script = vec![
        turn("read", Some(read.clone()), ""),
        turn("read again", Some(read.clone()), ""),
        turn("and again", Some(read.clone()), ""),
        format!("{TOOL_OPEN}{{not json{TOOL_CLOSE}"),
        turn("ok, stop", None, "The file says hello."),
    ];
    let cfg = AgentConfig {
        verify_on_finish: false,
        ..Default::default()
    };
    let mut agent = Agent::new(&sb, ScriptedBackend::new(script), cfg);
    let tr = agent.run("What does notes.txt say?");
    assert_eq!(tr.stopped_by, "final_answer");
    assert!(matches!(
        tr.diagnostics.first(),
        Some(Diagnostic::RepeatedCall { count: 3, .. })
    ));
    assert!(agent
        .messages
        .iter()
        .any(|m| m.role == "system" && m.content.starts_with("[loop-guard]")));
    assert!(agent
        .messages
        .iter()
        .any(|m| m.role == "system" && m.content.starts_with("[protocol]")));
    // The looping third call was not executed: only two tool responses exist.
    assert_eq!(
        agent.messages.iter().filter(|m| m.role == "tool").count(),
        2
    );
}

#[test]
fn sandbox_blocks_escape_attempts_from_the_model() {
    let t = TempDir::new("episode-escape");
    let sb = Sandbox::new(SandboxConfig::new(t.path())).unwrap();
    let script = vec![
        turn(
            "try to escape",
            Some(
                json!({"name": "write_file", "arguments": {"path": "../pwned.txt", "content": "x"}}),
            ),
            "",
        ),
        turn(
            "try a shell",
            Some(json!({"name": "run_command", "arguments": {"argv": ["sh", "-c", "echo pwned"]}})),
            "",
        ),
        turn("fine", None, "Refused."),
    ];
    let cfg = AgentConfig {
        verify_on_finish: false,
        ..Default::default()
    };
    let mut agent = Agent::new(&sb, ScriptedBackend::new(script), cfg);
    let tr = agent.run("escape");
    assert_eq!(tr.tool_errors, 2);
    assert!(!t.path().parent().unwrap().join("pwned.txt").exists());
}
