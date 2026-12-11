//! prometheus-agent CLI.
//!
//! ```text
//! prometheus-agent parse                         # stream-parse stdin, print events as JSON lines
//! prometheus-agent repo-map <dir> [--budget N] [--query TEXT]
//! prometheus-agent tool <dir> '<json tool call>' # run one tool inside the sandbox
//! prometheus-agent verify <dir>                  # run the deterministic verifier
//! prometheus-agent run --root DIR --task TEXT (--script FILE | --model-cmd "prog args")
//!                      [--max-turns N] [--telemetry FILE.jsonl]
//! ```
//!
//! `--script` replays completions separated by lines containing only `---`
//! (offline demos and CI); `--model-cmd` pipes the ChatML prompt to any
//! generator on stdin and reads the completion from stdout.

use std::io::{self, BufRead, Read};
use std::path::PathBuf;
use std::process::ExitCode;

use prometheus_agent::agent::{Agent, AgentConfig, CommandBackend, ScriptedBackend};
use prometheus_agent::protocol::{StreamParser, ToolCall};
use prometheus_agent::repo_map::RepoMap;
use prometheus_agent::sandbox::{Sandbox, SandboxConfig};
use prometheus_agent::verifier::Verifier;

struct Args {
    positional: Vec<String>,
    options: Vec<(String, String)>,
}

impl Args {
    fn parse(raw: Vec<String>) -> Args {
        let mut positional = Vec::new();
        let mut options = Vec::new();
        let mut it = raw.into_iter().peekable();
        while let Some(a) = it.next() {
            if let Some(key) = a.strip_prefix("--") {
                let val = match it.peek() {
                    Some(v) if !v.starts_with("--") => it.next().unwrap(),
                    _ => "true".into(),
                };
                options.push((key.to_string(), val));
            } else {
                positional.push(a);
            }
        }
        Args {
            positional,
            options,
        }
    }
    fn opt(&self, k: &str) -> Option<&str> {
        self.options
            .iter()
            .rev()
            .find(|(key, _)| key == k)
            .map(|(_, v)| v.as_str())
    }
}

fn sandbox(root: &str) -> Result<Sandbox, String> {
    Sandbox::new(SandboxConfig::new(root))
}

fn cmd_parse() -> Result<(), String> {
    let mut parser = StreamParser::new();
    let stdin = io::stdin();
    let mut buf = String::new();
    for line in stdin.lock().lines() {
        buf.clear();
        buf.push_str(&line.map_err(|e| e.to_string())?);
        buf.push('\n');
        for ev in parser.feed(&buf) {
            println!("{}", serde_json::to_string(&ev).unwrap());
        }
    }
    for ev in parser.finish() {
        println!("{}", serde_json::to_string(&ev).unwrap());
    }
    Ok(())
}

fn run() -> Result<i32, String> {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = raw.first().cloned() else {
        print_usage();
        return Ok(2);
    };
    let args = Args::parse(raw[1..].to_vec());
    match cmd.as_str() {
        "parse" => cmd_parse().map(|_| 0),
        "repo-map" => {
            let root = args
                .positional
                .first()
                .ok_or("repo-map needs a directory")?;
            let sb = sandbox(root)?;
            let map = RepoMap::build(&sb);
            let budget = args
                .opt("budget")
                .and_then(|b| b.parse().ok())
                .unwrap_or(2000);
            if args.opt("json").is_some() {
                println!("{}", serde_json::to_string_pretty(&map).unwrap());
            } else {
                print!("{}", map.render(budget, args.opt("query").unwrap_or("")));
                eprintln!(
                    "({} files, {} symbols)",
                    map.files.len(),
                    map.symbol_count()
                );
            }
            Ok(0)
        }
        "tool" => {
            let root = args.positional.first().ok_or("tool needs a directory")?;
            let body = match args.positional.get(1) {
                Some(b) => b.clone(),
                None => {
                    let mut s = String::new();
                    io::stdin()
                        .read_to_string(&mut s)
                        .map_err(|e| e.to_string())?;
                    s
                }
            };
            let call = ToolCall::parse(&body)?;
            let r = sandbox(root)?.dispatch(&call);
            println!("{}", serde_json::to_string_pretty(&r).unwrap());
            Ok(if r.ok { 0 } else { 1 })
        }
        "verify" => {
            let root = args.positional.first().ok_or("verify needs a directory")?;
            let report = Verifier::default().run(&sandbox(root)?);
            print!("{}", report.summary());
            Ok(if report.compile_ok && report.test_pass_rate >= 1.0 {
                0
            } else {
                1
            })
        }
        "run" => {
            let root = args.opt("root").ok_or("run needs --root")?;
            let task = args.opt("task").ok_or("run needs --task")?;
            let sb = sandbox(root)?;
            let mut cfg = AgentConfig::default();
            if let Some(n) = args.opt("max-turns").and_then(|n| n.parse().ok()) {
                cfg.max_turns = n;
            }
            cfg.telemetry = args.opt("telemetry").map(PathBuf::from);
            cfg.verify_on_finish = args.opt("no-verify").is_none();
            let transcript = if let Some(script) = args.opt("script") {
                let text = std::fs::read_to_string(script)
                    .map_err(|e| format!("cannot read script: {e}"))?;
                let turns = text
                    .split("\n---\n")
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                Agent::new(&sb, ScriptedBackend::new(turns), cfg).run(task)
            } else if let Some(model) = args.opt("model-cmd") {
                let argv = model.split_whitespace().map(String::from).collect();
                Agent::new(&sb, CommandBackend { argv }, cfg).run(task)
            } else {
                return Err("run needs --script FILE or --model-cmd \"prog args\"".into());
            };
            println!("{}", serde_json::to_string_pretty(&transcript).unwrap());
            Ok(if transcript.stopped_by == "final_answer" {
                0
            } else {
                1
            })
        }
        "help" | "--help" | "-h" => {
            print_usage();
            Ok(0)
        }
        other => Err(format!("unknown command '{other}'")),
    }
}

fn print_usage() {
    eprintln!(
        "usage: prometheus-agent <parse|repo-map|tool|verify|run> ...\n\
         \x20 parse                              stream-parse stdin into JSON events\n\
         \x20 repo-map <dir> [--budget N] [--query Q] [--json]\n\
         \x20 tool <dir> '<json>'                execute one tool call in the sandbox\n\
         \x20 verify <dir>                       compile + test the repository\n\
         \x20 run --root DIR --task T (--script F | --model-cmd CMD) [--max-turns N] [--telemetry F]"
    );
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => ExitCode::from(code as u8),
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(1)
        }
    }
}
