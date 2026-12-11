//! Deterministic verification of agent edits (the same signals RLVR trains on).
//!
//! A [`Verifier`] inspects the sandbox root, picks the checks that apply
//! (Cargo -> `cargo check` + `cargo test`, Python -> `pytest`, CMake -> configure +
//! build + `ctest`, Lean -> `lake build`), runs them through the sandbox (so
//! they inherit the allow-list, timeout and output cap) and condenses the result
//! into a reward in [0, 1] using the same weighting as
//! `prometheus/training/verifiers.py` (compile 0.4, tests 0.4, format 0.2).

use std::time::Duration;

use serde::Serialize;

use crate::sandbox::{Sandbox, ToolResult};

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct CheckResult {
    pub name: String,
    pub command: Vec<String>,
    pub passed: bool,
    pub exit_code: Option<i32>,
    pub tests_passed: u32,
    pub tests_failed: u32,
    pub errors: u32,
    pub excerpt: String,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct VerifierReport {
    pub checks: Vec<CheckResult>,
    pub compile_ok: bool,
    pub test_pass_rate: f64,
    pub reward: f64,
}

impl VerifierReport {
    pub fn summary(&self) -> String {
        let mut s = format!(
            "verification: compile_ok={} test_pass_rate={:.2} reward={:.2}\n",
            self.compile_ok, self.test_pass_rate, self.reward
        );
        for c in &self.checks {
            s.push_str(&format!(
                "  [{}] {} (exit {:?}, {} passed, {} failed, {} errors)\n",
                if c.passed { "PASS" } else { "FAIL" },
                c.name,
                c.exit_code,
                c.tests_passed,
                c.tests_failed,
                c.errors
            ));
            if !c.passed && !c.excerpt.is_empty() {
                for line in c.excerpt.lines().take(12) {
                    s.push_str("      ");
                    s.push_str(line);
                    s.push('\n');
                }
            }
        }
        s
    }
}

/// Parse "N passed" / "N failed" / "N error(s)" from pytest or cargo test output.
pub fn parse_test_counts(output: &str) -> (u32, u32) {
    let mut passed = 0;
    let mut failed = 0;
    for line in output.lines() {
        let words: Vec<&str> = line
            .split(|c: char| c.is_whitespace() || c == ',' || c == ';')
            .filter(|w| !w.is_empty())
            .collect();
        for w in words.windows(2) {
            if let Ok(n) = w[0].parse::<u32>() {
                match w[1].trim_end_matches('.') {
                    "passed" => passed += n,
                    "failed" => failed += n,
                    _ => {}
                }
            }
        }
    }
    (passed, failed)
}

/// Count compiler diagnostics (`error[E0308]`, `error:`, `error C2065`, `SyntaxError`).
pub fn count_errors(output: &str) -> u32 {
    output
        .lines()
        .filter(|l| {
            let t = l.trim_start();
            t.starts_with("error[")
                || t.starts_with("error:")
                || t.contains(": error ")
                || t.contains(": error:")
                || t.starts_with("SyntaxError")
                || t.starts_with("E   ")
        })
        .count() as u32
}

fn excerpt(r: &ToolResult) -> String {
    let lines: Vec<&str> = r.output.lines().collect();
    let interesting: Vec<&str> = lines
        .iter()
        .copied()
        .filter(|l| {
            l.contains("error")
                || l.contains("FAILED")
                || l.contains("panicked")
                || l.starts_with("E ")
        })
        .take(20)
        .collect();
    if interesting.is_empty() {
        lines
            .iter()
            .rev()
            .take(10)
            .rev()
            .copied()
            .collect::<Vec<_>>()
            .join("\n")
    } else {
        interesting.join("\n")
    }
}

#[derive(Debug, Clone)]
pub struct Verifier {
    pub timeout: Duration,
    pub python: String,
}

impl Default for Verifier {
    fn default() -> Self {
        Verifier {
            timeout: Duration::from_secs(300),
            python: if cfg!(windows) {
                "python".into()
            } else {
                "python3".into()
            },
        }
    }
}

impl Verifier {
    /// Which checks apply to this repository, as (name, argv, is_test) triples.
    pub fn plan(&self, sb: &Sandbox) -> Vec<(String, Vec<String>, bool)> {
        let root = sb.root();
        let mut plan = Vec::new();
        let v = |s: &[&str]| s.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        if root.join("Cargo.toml").exists() {
            plan.push((
                "cargo check".into(),
                v(&["cargo", "check", "--quiet", "--message-format=short"]),
                false,
            ));
            plan.push(("cargo test".into(), v(&["cargo", "test", "--quiet"]), true));
        }
        let has_py_tests = root.join("tests").is_dir()
            && sb.files(5000).iter().any(|p| {
                p.extension().map(|e| e == "py").unwrap_or(false)
                    && p.file_name()
                        .map(|n| n.to_string_lossy().starts_with("test_"))
                        .unwrap_or(false)
            });
        if root.join("pyproject.toml").exists() || has_py_tests {
            plan.push((
                "python compileall".into(),
                vec![
                    self.python.clone(),
                    "-m".into(),
                    "compileall".into(),
                    "-q".into(),
                    ".".into(),
                ],
                false,
            ));
            if has_py_tests {
                plan.push((
                    "pytest".into(),
                    vec![
                        self.python.clone(),
                        "-m".into(),
                        "pytest".into(),
                        "-q".into(),
                        "-p".into(),
                        "no:cacheprovider".into(),
                    ],
                    true,
                ));
            }
        }
        if root.join("CMakeLists.txt").exists() {
            plan.push((
                "cmake configure".into(),
                v(&["cmake", "-S", ".", "-B", "build-verify"]),
                false,
            ));
            plan.push((
                "cmake build".into(),
                v(&["cmake", "--build", "build-verify"]),
                false,
            ));
            plan.push((
                "ctest".into(),
                v(&["ctest", "--test-dir", "build-verify", "--output-on-failure"]),
                true,
            ));
        }
        if root.join("lakefile.lean").exists() || root.join("lakefile.toml").exists() {
            plan.push(("lake build".into(), v(&["lake", "build"]), false));
        }
        plan
    }

    pub fn run(&self, sb: &Sandbox) -> VerifierReport {
        let mut checks = Vec::new();
        let mut compile_ok = true;
        let (mut tp, mut tf) = (0u32, 0u32);
        let mut any_tests = false;
        for (name, argv, is_test) in self.plan(sb) {
            let r = sb.run_command(&argv, Some(self.timeout));
            let (p, f) = if is_test {
                parse_test_counts(&r.output)
            } else {
                (0, 0)
            };
            let errors = count_errors(&r.output);
            let passed = r.ok && (!is_test || f == 0);
            if is_test {
                any_tests = true;
                tp += p;
                tf += f;
                if !r.ok && p + f == 0 {
                    tf += 1; // the suite did not even run: count as one failure
                }
            } else if !r.ok {
                compile_ok = false;
            }
            checks.push(CheckResult {
                name,
                command: argv,
                passed,
                exit_code: r.exit_code,
                tests_passed: p,
                tests_failed: f,
                errors,
                excerpt: if passed { String::new() } else { excerpt(&r) },
            });
            if !compile_ok {
                break; // no point running tests on code that does not build
            }
        }
        let test_pass_rate = if tp + tf > 0 {
            tp as f64 / (tp + tf) as f64
        } else if any_tests {
            0.0
        } else {
            1.0
        };
        let reward = 0.4 * (compile_ok as u8 as f64)
            + 0.4 * if compile_ok { test_pass_rate } else { 0.0 }
            + 0.2;
        VerifierReport {
            checks,
            compile_ok,
            test_pass_rate,
            reward: (reward * 1000.0).round() / 1000.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_pytest_and_cargo_summaries() {
        assert_eq!(
            parse_test_counts("===== 3 failed, 12 passed in 0.5s ====="),
            (12, 3)
        );
        assert_eq!(
            parse_test_counts("test result: ok. 7 passed; 0 failed; 0 ignored"),
            (7, 0)
        );
        assert_eq!(
            parse_test_counts(
                "test result: FAILED. 2 passed; 1 failed;\ntest result: ok. 4 passed; 0 failed"
            ),
            (6, 1)
        );
        assert_eq!(parse_test_counts("nothing here"), (0, 0));
    }

    #[test]
    fn counts_compiler_errors_across_toolchains() {
        let out = "error[E0308]: mismatched types\nwarning: unused\nsrc/a.c:3:1: error: expected ';'\nfoo.cpp(3): error C2065: x undeclared\n  File \"a.py\"\nSyntaxError: invalid syntax\n";
        assert_eq!(count_errors(out), 4);
    }

    #[test]
    fn plans_checks_from_repository_layout() {
        let t = crate::testutil::TempDir::new("verifier-plan");
        std::fs::write(
            t.path().join("Cargo.toml"),
            "[package]\nname=\"x\"\nversion=\"0.1.0\"\nedition=\"2021\"\n",
        )
        .unwrap();
        std::fs::write(t.path().join("CMakeLists.txt"), "project(x)\n").unwrap();
        let sb = Sandbox::new(crate::sandbox::SandboxConfig::new(t.path())).unwrap();
        let names: Vec<String> = Verifier::default()
            .plan(&sb)
            .into_iter()
            .map(|p| p.0)
            .collect();
        assert_eq!(
            names,
            vec![
                "cargo check",
                "cargo test",
                "cmake configure",
                "cmake build",
                "ctest"
            ]
        );
    }
}
