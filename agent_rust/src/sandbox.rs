//! Deterministic, bounded tool execution inside a working-directory jail.
//!
//! Guarantees:
//! * every path is resolved relative to the jail root; absolute paths, `..`
//!   escapes and symlinks pointing outside the root are rejected,
//! * `run_command` never goes through a shell: argv[0] must be on the allow-list,
//!   the working directory is the root, the environment is reduced to a small
//!   whitelist, and the child is killed when it exceeds its timeout,
//! * every output is truncated to `max_output_bytes` (with a marker), so a
//!   runaway `cat` cannot blow the KV-cache budget.

use std::collections::BTreeSet;
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use serde::Serialize;
use serde_json::{json, Value};

use crate::protocol::ToolCall;

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ToolResult {
    pub ok: bool,
    pub output: String,
    pub truncated: bool,
    pub exit_code: Option<i32>,
    pub duration_ms: u128,
}

impl ToolResult {
    fn ok(output: String, max: usize) -> Self {
        let (output, truncated) = truncate(output, max);
        ToolResult {
            ok: true,
            output,
            truncated,
            exit_code: None,
            duration_ms: 0,
        }
    }
    fn err(msg: impl Into<String>) -> Self {
        ToolResult {
            ok: false,
            output: msg.into(),
            truncated: false,
            exit_code: None,
            duration_ms: 0,
        }
    }
    pub fn to_json(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }
}

#[derive(Debug, Clone)]
pub struct SandboxConfig {
    pub root: PathBuf,
    pub timeout: Duration,
    pub max_output_bytes: usize,
    pub max_file_bytes: u64,
    pub allowed_commands: BTreeSet<String>,
}

impl SandboxConfig {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        let allowed = [
            "cargo", "rustc", "python", "python3", "pytest", "git", "cmake", "ctest", "make",
            "ninja", "gcc", "g++", "clang", "clang++", "lean", "lake", "node", "npm", "go",
        ];
        SandboxConfig {
            root: root.into(),
            timeout: Duration::from_secs(60),
            max_output_bytes: 16 * 1024,
            max_file_bytes: 2 * 1024 * 1024,
            allowed_commands: allowed.iter().map(|s| s.to_string()).collect(),
        }
    }
}

pub struct Sandbox {
    cfg: SandboxConfig,
    root: PathBuf, // canonical
}

/// Environment passed to child processes.  Toolchains need more than PATH:
/// on Windows, rustc/cc locate MSVC's link.exe through vswhere under
/// `ProgramFiles(x86)`, and Python needs `SYSTEMROOT` to initialise sockets.
/// Secrets (tokens, API keys, SSH agents) are deliberately absent.
pub const ENV_WHITELIST: &[&str] = &[
    "PATH",
    "HOME",
    "USER",
    "LANG",
    "LC_ALL",
    "TERM",
    "TMPDIR",
    "TEMP",
    "TMP",
    "CARGO_HOME",
    "RUSTUP_HOME",
    "RUSTUP_TOOLCHAIN",
    "PYTHONPATH",
    "VIRTUAL_ENV",
    "CC",
    "CXX",
    // Windows
    "SYSTEMROOT",
    "SystemRoot",
    "SystemDrive",
    "WINDIR",
    "USERPROFILE",
    "LOCALAPPDATA",
    "APPDATA",
    "PATHEXT",
    "COMSPEC",
    "ProgramFiles",
    "ProgramFiles(x86)",
    "ProgramW6432",
    "ProgramData",
    "CommonProgramFiles",
    "CommonProgramFiles(x86)",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
    "OS",
    "LIB",
    "LIBPATH",
    "INCLUDE",
    "VCINSTALLDIR",
    "VSINSTALLDIR",
    "VCToolsInstallDir",
    "WindowsSdkDir",
    "WindowsSDKVersion",
    "UCRTVersion",
    "UniversalCRTSdkDir",
];

pub const SKIP_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    "build",
    "__pycache__",
    ".venv",
    "venv",
    ".mypy_cache",
];

fn truncate(mut s: String, max: usize) -> (String, bool) {
    if s.len() <= max {
        return (s, false);
    }
    let mut cut = max;
    while !s.is_char_boundary(cut) {
        cut -= 1;
    }
    let dropped = s.len() - cut;
    s.truncate(cut);
    s.push_str(&format!("\n...[truncated {dropped} bytes]"));
    (s, true)
}

fn arg_str<'a>(args: &'a Value, key: &str) -> Result<&'a str, String> {
    args.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("missing string argument '{key}'"))
}

impl Sandbox {
    pub fn new(cfg: SandboxConfig) -> Result<Self, String> {
        fs::create_dir_all(&cfg.root).map_err(|e| format!("cannot create root: {e}"))?;
        let root =
            fs::canonicalize(&cfg.root).map_err(|e| format!("cannot canonicalize root: {e}"))?;
        Ok(Sandbox { cfg, root })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn config(&self) -> &SandboxConfig {
        &self.cfg
    }

    /// Resolve a user path inside the jail.  The target need not exist yet.
    pub fn resolve(&self, rel: &str) -> Result<PathBuf, String> {
        let p = Path::new(rel);
        if p.is_absolute() || p.has_root() {
            return Err(format!("absolute paths are not allowed: {rel}"));
        }
        let mut out = self.root.clone();
        for comp in p.components() {
            match comp {
                Component::Normal(c) => out.push(c),
                Component::CurDir => {}
                Component::ParentDir => {
                    if !out.pop() || !out.starts_with(&self.root) {
                        return Err(format!("path escapes the sandbox: {rel}"));
                    }
                }
                _ => return Err(format!("unsupported path component in {rel}")),
            }
        }
        if !out.starts_with(&self.root) {
            return Err(format!("path escapes the sandbox: {rel}"));
        }
        // Symlink check: canonicalize the deepest existing ancestor.
        let mut probe = out.clone();
        while !probe.exists() {
            if !probe.pop() {
                break;
            }
        }
        if let Ok(real) = fs::canonicalize(&probe) {
            if !real.starts_with(&self.root) {
                return Err(format!(
                    "path resolves outside the sandbox via a link: {rel}"
                ));
            }
        }
        Ok(out)
    }

    pub fn relative(&self, p: &Path) -> String {
        p.strip_prefix(&self.root)
            .unwrap_or(p)
            .to_string_lossy()
            .replace('\\', "/")
    }

    /// Execute a parsed tool call.
    pub fn dispatch(&self, call: &ToolCall) -> ToolResult {
        let start = Instant::now();
        let a = &call.arguments;
        let mut r = match call.name.as_str() {
            "read_file" => self.read_file(a),
            "write_file" => self.write_file(a),
            "patch_file" => self.patch_file(a),
            "search_code" => self.search_code(a),
            "run_command" => self.run_command_tool(a),
            "git_diff" => self.git_diff(),
            "list_dir" => self.list_dir(a),
            other => ToolResult::err(format!(
                "unknown tool '{other}'. available: read_file, write_file, patch_file, search_code, run_command, git_diff, list_dir"
            )),
        };
        r.duration_ms = start.elapsed().as_millis();
        r
    }

    fn read_file(&self, a: &Value) -> ToolResult {
        let path = match arg_str(a, "path").and_then(|p| self.resolve(p)) {
            Ok(p) => p,
            Err(e) => return ToolResult::err(e),
        };
        match fs::metadata(&path) {
            Ok(m) if m.len() > self.cfg.max_file_bytes => {
                return ToolResult::err(format!(
                    "file too large ({} bytes); use start_line/max_lines",
                    m.len()
                ))
            }
            Err(e) => return ToolResult::err(format!("cannot read {}: {e}", self.relative(&path))),
            _ => {}
        }
        let text = match fs::read_to_string(&path) {
            Ok(t) => t,
            Err(e) => return ToolResult::err(format!("cannot read {}: {e}", self.relative(&path))),
        };
        let start = a
            .get("start_line")
            .and_then(Value::as_u64)
            .unwrap_or(1)
            .max(1) as usize;
        let max_lines = a.get("max_lines").and_then(Value::as_u64).unwrap_or(400) as usize;
        let numbered: Vec<String> = text
            .lines()
            .enumerate()
            .skip(start - 1)
            .take(max_lines)
            .map(|(i, l)| format!("{:>5} | {l}", i + 1))
            .collect();
        ToolResult::ok(numbered.join("\n"), self.cfg.max_output_bytes)
    }

    fn write_file(&self, a: &Value) -> ToolResult {
        let (path, content) = match (
            arg_str(a, "path").and_then(|p| self.resolve(p)),
            arg_str(a, "content"),
        ) {
            (Ok(p), Ok(c)) => (p, c),
            (Err(e), _) | (_, Err(e)) => return ToolResult::err(e),
        };
        if content.len() as u64 > self.cfg.max_file_bytes {
            return ToolResult::err("content exceeds max_file_bytes");
        }
        if let Some(parent) = path.parent() {
            if let Err(e) = fs::create_dir_all(parent) {
                return ToolResult::err(format!("cannot create directories: {e}"));
            }
        }
        match fs::write(&path, content) {
            Ok(()) => ToolResult::ok(
                format!("wrote {} ({} bytes)", self.relative(&path), content.len()),
                self.cfg.max_output_bytes,
            ),
            Err(e) => ToolResult::err(format!("write failed: {e}")),
        }
    }

    /// Exact-match replacement: `old` must occur exactly once (deterministic edits).
    fn patch_file(&self, a: &Value) -> ToolResult {
        let path = match arg_str(a, "path").and_then(|p| self.resolve(p)) {
            Ok(p) => p,
            Err(e) => return ToolResult::err(e),
        };
        let (old, new) = match (arg_str(a, "old"), arg_str(a, "new")) {
            (Ok(o), Ok(n)) => (o, n),
            (Err(e), _) | (_, Err(e)) => return ToolResult::err(e),
        };
        if old.is_empty() {
            return ToolResult::err("'old' must not be empty");
        }
        let text = match fs::read_to_string(&path) {
            Ok(t) => t,
            Err(e) => return ToolResult::err(format!("cannot read {}: {e}", self.relative(&path))),
        };
        let count = text.matches(old).count();
        if count != 1 {
            return ToolResult::err(format!(
                "'old' must match exactly once in {}, found {count} matches",
                self.relative(&path)
            ));
        }
        let updated = text.replacen(old, new, 1);
        match fs::write(&path, &updated) {
            Ok(()) => ToolResult::ok(
                format!(
                    "patched {} (-{} +{} bytes)",
                    self.relative(&path),
                    old.len(),
                    new.len()
                ),
                self.cfg.max_output_bytes,
            ),
            Err(e) => ToolResult::err(format!("write failed: {e}")),
        }
    }

    fn walk(&self, dir: &Path, out: &mut Vec<PathBuf>, limit: usize) {
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        let mut entries: Vec<_> = entries.flatten().collect();
        entries.sort_by_key(|e| e.file_name());
        for e in entries {
            if out.len() >= limit {
                return;
            }
            let p = e.path();
            let name = e.file_name().to_string_lossy().to_string();
            let Ok(ft) = e.file_type() else { continue };
            if ft.is_symlink() {
                continue; // never follow links during traversal
            }
            if ft.is_dir() {
                if !SKIP_DIRS.contains(&name.as_str()) {
                    self.walk(&p, out, limit);
                }
            } else if ft.is_file() {
                out.push(p);
            }
        }
    }

    pub fn files(&self, limit: usize) -> Vec<PathBuf> {
        let mut out = Vec::new();
        self.walk(&self.root, &mut out, limit);
        out
    }

    fn search_code(&self, a: &Value) -> ToolResult {
        let pattern = match arg_str(a, "pattern") {
            Ok(p) if !p.is_empty() => p,
            Ok(_) => return ToolResult::err("empty pattern"),
            Err(e) => return ToolResult::err(e),
        };
        let ext = a.get("extension").and_then(Value::as_str);
        let max_hits = a.get("max_results").and_then(Value::as_u64).unwrap_or(100) as usize;
        let case_insensitive = pattern.chars().all(|c| !c.is_uppercase());
        let needle = if case_insensitive {
            pattern.to_lowercase()
        } else {
            pattern.to_string()
        };
        let mut hits = Vec::new();
        for f in self.files(20_000) {
            if let Some(ext) = ext {
                if f.extension().and_then(|e| e.to_str()) != Some(ext.trim_start_matches('.')) {
                    continue;
                }
            }
            let Ok(meta) = fs::metadata(&f) else { continue };
            if meta.len() > self.cfg.max_file_bytes {
                continue;
            }
            let Ok(text) = fs::read_to_string(&f) else {
                continue;
            }; // skips binary files
            for (i, line) in text.lines().enumerate() {
                let hay = if case_insensitive {
                    line.to_lowercase()
                } else {
                    line.to_string()
                };
                if hay.contains(&needle) {
                    hits.push(format!("{}:{}: {}", self.relative(&f), i + 1, line.trim()));
                    if hits.len() >= max_hits {
                        break;
                    }
                }
            }
            if hits.len() >= max_hits {
                break;
            }
        }
        if hits.is_empty() {
            return ToolResult::ok(
                format!("no matches for '{pattern}'"),
                self.cfg.max_output_bytes,
            );
        }
        ToolResult::ok(hits.join("\n"), self.cfg.max_output_bytes)
    }

    fn list_dir(&self, a: &Value) -> ToolResult {
        let rel = a.get("path").and_then(Value::as_str).unwrap_or(".");
        let dir = match self.resolve(rel) {
            Ok(d) => d,
            Err(e) => return ToolResult::err(e),
        };
        let Ok(entries) = fs::read_dir(&dir) else {
            return ToolResult::err(format!("cannot list {rel}"));
        };
        let mut names: Vec<String> = entries
            .flatten()
            .map(|e| {
                let n = e.file_name().to_string_lossy().to_string();
                if e.path().is_dir() {
                    format!("{n}/")
                } else {
                    n
                }
            })
            .collect();
        names.sort();
        ToolResult::ok(names.join("\n"), self.cfg.max_output_bytes)
    }

    fn run_command_tool(&self, a: &Value) -> ToolResult {
        let argv: Vec<String> = match a.get("argv").or_else(|| a.get("cmd")) {
            Some(Value::Array(items)) => items
                .iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect(),
            Some(Value::String(s)) => s.split_whitespace().map(String::from).collect(),
            _ => return ToolResult::err("run_command needs 'argv': [program, args...]"),
        };
        let timeout = a
            .get("timeout_ms")
            .and_then(Value::as_u64)
            .map(Duration::from_millis);
        self.run_command(&argv, timeout)
    }

    /// Run an allow-listed program without a shell, with timeout and output cap.
    pub fn run_command(&self, argv: &[String], timeout: Option<Duration>) -> ToolResult {
        let Some(program) = argv.first() else {
            return ToolResult::err("empty argv");
        };
        let stem = Path::new(program)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(program);
        if program.contains('/')
            || program.contains('\\')
            || !self.cfg.allowed_commands.contains(stem)
        {
            return ToolResult::err(format!(
                "command '{program}' is not allowed (allow-list: {})",
                self.cfg
                    .allowed_commands
                    .iter()
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        let timeout = timeout
            .unwrap_or(self.cfg.timeout)
            .min(self.cfg.timeout.max(Duration::from_secs(1)) * 10);
        let mut cmd = Command::new(program);
        cmd.args(&argv[1..])
            .current_dir(&self.root)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        cmd.env_clear();
        for key in ENV_WHITELIST {
            if let Ok(v) = std::env::var(key) {
                cmd.env(key, v);
            }
        }
        cmd.env("NO_COLOR", "1")
            .env("CARGO_TERM_COLOR", "never")
            .env("PYTHONDONTWRITEBYTECODE", "1");
        let start = Instant::now();
        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => return ToolResult::err(format!("failed to spawn {program}: {e}")),
        };
        // Drain pipes on threads so a chatty child cannot dead-lock on a full pipe.
        let cap = self.cfg.max_output_bytes * 4;
        let drain = |mut r: Box<dyn Read + Send>| {
            thread::spawn(move || {
                let mut buf = Vec::new();
                let mut chunk = [0u8; 8192];
                while let Ok(n) = r.read(&mut chunk) {
                    if n == 0 {
                        break;
                    }
                    if buf.len() < cap {
                        buf.extend_from_slice(&chunk[..n]);
                    }
                }
                buf
            })
        };
        let out_t = drain(Box::new(child.stdout.take().expect("stdout piped")));
        let err_t = drain(Box::new(child.stderr.take().expect("stderr piped")));
        let mut timed_out = false;
        let status = loop {
            match child.try_wait() {
                Ok(Some(s)) => break Some(s),
                Ok(None) if start.elapsed() >= timeout => {
                    let _ = child.kill();
                    timed_out = true;
                    break child.wait().ok();
                }
                Ok(None) => thread::sleep(Duration::from_millis(10)),
                Err(_) => break None,
            }
        };
        let mut text = String::from_utf8_lossy(&out_t.join().unwrap_or_default()).to_string();
        let err = String::from_utf8_lossy(&err_t.join().unwrap_or_default()).to_string();
        if !err.is_empty() {
            if !text.is_empty() && !text.ends_with('\n') {
                text.push('\n');
            }
            text.push_str(&err);
        }
        if timed_out {
            text.push_str(&format!(
                "\n[killed after {} ms timeout]",
                timeout.as_millis()
            ));
        }
        let (output, truncated) = truncate(text, self.cfg.max_output_bytes);
        let code = status.and_then(|s| s.code());
        ToolResult {
            ok: !timed_out && code == Some(0),
            output,
            truncated,
            exit_code: if timed_out { Some(124) } else { code },
            duration_ms: start.elapsed().as_millis(),
        }
    }

    fn git_diff(&self) -> ToolResult {
        let r = self.run_command(
            &[
                "git".into(),
                "diff".into(),
                "--no-color".into(),
                "--stat".into(),
                "-p".into(),
            ],
            None,
        );
        if r.exit_code == Some(0) && r.output.trim().is_empty() {
            return ToolResult::ok("(no changes)".into(), self.cfg.max_output_bytes);
        }
        r
    }

    /// JSON schema of the tool set, injected into the system prompt.
    pub fn tool_schema() -> Value {
        json!([
            {"name": "read_file", "arguments": {"path": "string", "start_line": "int?", "max_lines": "int?"}},
            {"name": "write_file", "arguments": {"path": "string", "content": "string"}},
            {"name": "patch_file", "arguments": {"path": "string", "old": "string (unique)", "new": "string"}},
            {"name": "search_code", "arguments": {"pattern": "string (literal)", "extension": "string?", "max_results": "int?"}},
            {"name": "run_command", "arguments": {"argv": ["program", "arg..."], "timeout_ms": "int?"}},
            {"name": "git_diff", "arguments": {}},
            {"name": "list_dir", "arguments": {"path": "string?"}}
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::TempDir;

    fn sb() -> (TempDir, Sandbox) {
        let t = TempDir::new("sandbox");
        let s = Sandbox::new(SandboxConfig::new(t.path())).unwrap();
        (t, s)
    }

    fn call(name: &str, args: Value) -> ToolCall {
        ToolCall {
            name: name.into(),
            arguments: args,
        }
    }

    #[test]
    fn jail_rejects_escapes() {
        let (_t, s) = sb();
        assert!(s.resolve("../etc/passwd").is_err());
        assert!(s.resolve("a/../../x").is_err());
        assert!(s
            .resolve(if cfg!(windows) {
                "C:\\Windows\\win.ini"
            } else {
                "/etc/passwd"
            })
            .is_err());
        assert!(
            s.resolve("a/b/../c.txt").unwrap().ends_with("a/c.txt")
                || s.resolve("a/b/../c.txt").unwrap().ends_with("a\\c.txt")
        );
    }

    #[test]
    fn write_read_patch_roundtrip() {
        let (_t, s) = sb();
        let w = s.dispatch(&call(
            "write_file",
            json!({"path": "src/lib.rs", "content": "fn a() {}\nfn b() {}\n"}),
        ));
        assert!(w.ok, "{}", w.output);
        let r = s.dispatch(&call("read_file", json!({"path": "src/lib.rs"})));
        assert!(r.output.contains("    1 | fn a() {}"));
        let p = s.dispatch(&call(
            "patch_file",
            json!({"path": "src/lib.rs", "old": "fn b() {}", "new": "fn b() -> u8 { 1 }"}),
        ));
        assert!(p.ok, "{}", p.output);
        let dup = s.dispatch(&call(
            "patch_file",
            json!({"path": "src/lib.rs", "old": "fn", "new": "pub fn"}),
        ));
        assert!(!dup.ok && dup.output.contains("found 2 matches"));
        let r = s.dispatch(&call(
            "read_file",
            json!({"path": "src/lib.rs", "start_line": 2, "max_lines": 1}),
        ));
        assert_eq!(r.output, "    2 | fn b() -> u8 { 1 }");
    }

    #[test]
    fn search_is_literal_and_skips_build_dirs() {
        let (_t, s) = sb();
        s.dispatch(&call(
            "write_file",
            json!({"path": "a.py", "content": "def Foo():\n    return 1\n"}),
        ));
        s.dispatch(&call(
            "write_file",
            json!({"path": "target/x.py", "content": "def Foo(): pass\n"}),
        ));
        let r = s.dispatch(&call("search_code", json!({"pattern": "foo("})));
        assert_eq!(r.output, "a.py:1: def Foo():");
        let r = s.dispatch(&call(
            "search_code",
            json!({"pattern": "Foo", "extension": "rs"}),
        ));
        assert!(r.output.starts_with("no matches"));
    }

    #[test]
    fn commands_are_allowlisted_and_shell_free() {
        let (_t, s) = sb();
        let r = s.dispatch(&call("run_command", json!({"argv": ["rm", "-rf", "/"]})));
        assert!(!r.ok && r.output.contains("not allowed"));
        let r = s.dispatch(&call(
            "run_command",
            json!({"argv": ["/usr/bin/rustc", "--version"]}),
        ));
        assert!(!r.ok && r.output.contains("not allowed"));
        let r = s.dispatch(&call(
            "run_command",
            json!({"argv": ["rustc", "--version"]}),
        ));
        assert!(r.ok, "{}", r.output);
        assert!(r.output.starts_with("rustc "));
        assert_eq!(r.exit_code, Some(0));
    }

    #[test]
    fn timeout_kills_the_child() {
        let t = TempDir::new("sandbox-timeout");
        let mut cfg = SandboxConfig::new(t.path());
        cfg.timeout = Duration::from_millis(400);
        let s = Sandbox::new(cfg).unwrap();
        // A portable sleeper: whichever Python is on PATH.
        let py = ["python3", "python"].into_iter().find(|p| {
            Command::new(p)
                .arg("--version")
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .map(|st| st.success())
                .unwrap_or(false)
        });
        let Some(py) = py else {
            eprintln!("skipping timeout test: no python on PATH");
            return;
        };
        let start = Instant::now();
        let r = s.run_command(
            &[
                py.to_string(),
                "-c".into(),
                "import time; time.sleep(30)".into(),
            ],
            None,
        );
        assert!(!r.ok);
        assert_eq!(r.exit_code, Some(124));
        assert!(r.output.contains("killed after"));
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "child was not killed promptly"
        );
    }

    #[test]
    fn output_is_truncated() {
        let (s, t) = truncate("x".repeat(100), 10);
        assert!(t);
        assert!(s.starts_with("xxxxxxxxxx\n...[truncated 90 bytes]"));
        let (s, t) = truncate("ñññ".into(), 3); // never split a UTF-8 char
        assert!(t && s.starts_with('ñ'));
    }

    #[test]
    fn unknown_tool_lists_alternatives() {
        let (_t, s) = sb();
        let r = s.dispatch(&call("rm_rf", json!({})));
        assert!(!r.ok && r.output.contains("available: read_file"));
    }
}
