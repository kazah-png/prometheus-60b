//! AST-lite repository skeleton for the model's context window.
//!
//! A full parser per language would be a dependency nightmare; instead each
//! language gets a small line-oriented recogniser that is conservative (it would
//! rather miss a symbol than invent one).  The output is a compact outline:
//!
//! ```text
//! src/sandbox.rs
//!   struct Sandbox
//!   impl Sandbox
//!     fn resolve(&self, rel: &str) -> Result<PathBuf, String>
//! ```
//!
//! [`RepoMap::render`] packs files into a token budget, ranking them by how many
//! of their symbol names match the task query, so the most relevant skeleton
//! survives when the KV budget is tight.

use std::fs;
use std::path::Path;

use serde::Serialize;

use crate::sandbox::Sandbox;

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Symbol {
    pub kind: String,
    pub name: String,
    pub signature: String,
    pub line: usize,
    pub depth: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct FileSymbols {
    pub path: String,
    pub language: String,
    pub symbols: Vec<Symbol>,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct RepoMap {
    pub files: Vec<FileSymbols>,
}

pub fn language_of(path: &Path) -> Option<&'static str> {
    match path.extension()?.to_str()? {
        "rs" => Some("rust"),
        "py" => Some("python"),
        "c" | "h" => Some("c"),
        "cc" | "cpp" | "cxx" | "hpp" | "hh" | "cu" => Some("cpp"),
        "lean" => Some("lean"),
        _ => None,
    }
}

fn ident(s: &str) -> String {
    s.chars()
        .take_while(|c| c.is_alphanumeric() || *c == '_' || *c == '\'' || *c == '.')
        .collect()
}

fn indent_of(line: &str) -> usize {
    line.chars()
        .take_while(|c| *c == ' ' || *c == '\t')
        .map(|c| if c == '\t' { 4 } else { 1 })
        .sum()
}

fn clean_sig(s: &str) -> String {
    let s = s.trim().trim_end_matches('{').trim_end_matches(':').trim();
    let mut out = String::with_capacity(s.len());
    let mut prev_space = false;
    for c in s.chars() {
        if c.is_whitespace() {
            if !prev_space {
                out.push(' ');
            }
            prev_space = true;
        } else {
            out.push(c);
            prev_space = false;
        }
    }
    if out.len() > 160 {
        out.truncate(157);
        out.push_str("...");
    }
    out
}

fn sym(kind: &str, name: String, sig: &str, line: usize, depth: usize) -> Symbol {
    Symbol {
        kind: kind.into(),
        name,
        signature: clean_sig(sig),
        line,
        depth,
    }
}

pub fn extract_python(src: &str) -> Vec<Symbol> {
    let mut out = Vec::new();
    let mut in_doc = false;
    for (i, line) in src.lines().enumerate() {
        let t = line.trim_start();
        let triple = t.matches("\"\"\"").count() + t.matches("'''").count();
        if in_doc {
            if triple % 2 == 1 {
                in_doc = false;
            }
            continue;
        }
        if triple % 2 == 1 {
            in_doc = true;
            continue;
        }
        let depth = indent_of(line) / 4;
        let body = t.strip_prefix("async ").unwrap_or(t);
        if let Some(rest) = body.strip_prefix("def ") {
            out.push(sym(
                if depth > 0 { "method" } else { "def" },
                ident(rest),
                t,
                i + 1,
                depth,
            ));
        } else if let Some(rest) = body.strip_prefix("class ") {
            out.push(sym("class", ident(rest), t, i + 1, depth));
        }
    }
    out
}

pub fn extract_rust(src: &str) -> Vec<Symbol> {
    let mut out = Vec::new();
    let mut depth: usize = 0;
    let mut in_test_mod = false;
    for (i, line) in src.lines().enumerate() {
        let t = line.trim();
        if t.starts_with("//") {
            continue;
        }
        if t.starts_with("#[cfg(test)]") {
            in_test_mod = true;
        }
        let mut s = t;
        for prefix in [
            "pub(crate) ",
            "pub(super) ",
            "pub ",
            "async ",
            "unsafe ",
            "const ",
            "extern \"C\" ",
        ] {
            if let Some(r) = s.strip_prefix(prefix) {
                s = r;
            }
        }
        if !in_test_mod {
            let kinds = [
                ("fn ", "fn"),
                ("struct ", "struct"),
                ("enum ", "enum"),
                ("trait ", "trait"),
                ("mod ", "mod"),
                ("type ", "type"),
                ("macro_rules! ", "macro"),
            ];
            for (kw, kind) in kinds {
                if let Some(rest) = s.strip_prefix(kw) {
                    let name = ident(rest);
                    if !name.is_empty() && depth <= 2 {
                        out.push(sym(kind, name, t, i + 1, depth));
                    }
                }
            }
            if (s.starts_with("impl ") || s.starts_with("impl<")) && depth == 0 {
                // `impl<T: X> Trait<T> for Type<T> {` -> "Type"
                let after = skip_generics(&s[4..]);
                let target = after.rsplit(" for ").next().unwrap_or(after);
                let name = ident(target.trim());
                if !name.is_empty() {
                    out.push(sym("impl", name, t, i + 1, depth));
                }
            }
        }
        let opens = line.matches('{').count();
        let closes = line.matches('}').count();
        depth = (depth + opens).saturating_sub(closes);
        if in_test_mod && depth == 0 && closes > 0 {
            in_test_mod = false;
        }
    }
    out
}

/// Drop a leading balanced `<...>` generic parameter list.
fn skip_generics(s: &str) -> &str {
    let s = s.trim_start();
    if !s.starts_with('<') {
        return s;
    }
    let mut depth = 0i32;
    for (i, c) in s.char_indices() {
        match c {
            '<' => depth += 1,
            '>' => {
                depth -= 1;
                if depth == 0 {
                    return s[i + 1..].trim_start();
                }
            }
            _ => {}
        }
    }
    s
}

const C_KEYWORDS: &[&str] = &[
    "if",
    "for",
    "while",
    "switch",
    "return",
    "else",
    "do",
    "case",
    "sizeof",
    "catch",
    "static_assert",
    "defined",
];

#[derive(Clone, Copy, PartialEq)]
enum Scope {
    Namespace,
    Class,
    Block, // function bodies, initialisers, control flow
}

/// Name of a function from the text before its `(`: `std::vector<float> Engine::forward`
/// -> "forward".  Returns None for control-flow keywords and non-identifiers.
fn c_function_name(before: &str) -> Option<String> {
    let last = before
        .split_whitespace()
        .last()?
        .trim_start_matches(['*', '&']);
    let first = before.split_whitespace().next().unwrap_or("");
    let name = ident(
        last.rsplit("::")
            .next()
            .unwrap_or(last)
            .trim_start_matches('~'),
    );
    let ok = !name.is_empty()
        && !C_KEYWORDS.contains(&name.as_str())
        && !C_KEYWORDS.contains(&first)
        && name
            .chars()
            .next()
            .map(|c| c.is_alphabetic() || c == '_')
            .unwrap_or(false);
    ok.then_some(name)
}

pub fn extract_c_like(src: &str) -> Vec<Symbol> {
    let mut out = Vec::new();
    let lines: Vec<&str> = src.lines().collect();
    let mut stack: Vec<Scope> = Vec::new();
    let mut pending: Option<Scope> = None; // a type/namespace header whose `{` is on a later line
    for (i, line) in lines.iter().enumerate() {
        let t = line.trim();
        let in_block = stack.contains(&Scope::Block);
        let class_depth = stack.iter().filter(|s| **s == Scope::Class).count();
        let mut opener: Option<Scope> = None;
        // Comments, preprocessor lines and constructor initialiser lists (`: a_(x)`).
        let is_comment = t.starts_with("//")
            || t.starts_with('#')
            || t.starts_with('*')
            || t.starts_with("/*")
            || t.starts_with(':')
            || t.starts_with(',');
        if !is_comment && !in_block {
            let next_opens = lines
                .get(i + 1)
                .map(|n| n.trim().starts_with('{'))
                .unwrap_or(false);
            let opens_here = t.ends_with('{') || next_opens;
            let mut typed = false;
            for (kw, kind) in [
                ("namespace ", "namespace"),
                ("class ", "class"),
                ("struct ", "struct"),
                ("enum class ", "enum"),
                ("enum ", "enum"),
            ] {
                if let Some(rest) = t.strip_prefix(kw) {
                    typed = true;
                    let name = ident(rest);
                    if !name.is_empty() && opens_here && !t.ends_with(';') {
                        out.push(sym(kind, name, t, i + 1, class_depth));
                        opener = Some(if kind == "namespace" {
                            Scope::Namespace
                        } else {
                            Scope::Class
                        });
                    }
                    break;
                }
            }
            if !typed && t.contains('(') {
                let before = &t[..t.find('(').unwrap_or(0)];
                let is_assignment = before.contains('=') || t.starts_with("return");
                if let (Some(name), false) = (c_function_name(before), is_assignment) {
                    if opens_here && !t.ends_with(';') {
                        out.push(sym("fn", name, t, i + 1, class_depth));
                        opener = Some(Scope::Block);
                    } else if t.ends_with(';')
                        && class_depth > 0
                        && before.split_whitespace().count() >= 2
                    {
                        // member declaration inside a class body: `ExpertSlices acquire(...);`
                        out.push(sym(
                            "method",
                            name,
                            t.trim_end_matches(';'),
                            i + 1,
                            class_depth,
                        ));
                    } else if t.ends_with(';')
                        && class_depth == 0
                        && stack.iter().all(|s| *s == Scope::Namespace)
                        && before.split_whitespace().count() >= 2
                        && !t.contains(" = ")
                    {
                        // free-function prototype in a header
                        out.push(sym("decl", name, t.trim_end_matches(';'), i + 1, 0));
                    }
                }
            }
        }
        // Update the scope stack, character by character, for this line.
        let mut first_open = true;
        for c in line.chars() {
            match c {
                '{' => {
                    let kind = if first_open {
                        opener.or(pending.take()).unwrap_or(Scope::Block)
                    } else {
                        Scope::Block
                    };
                    stack.push(if in_block { Scope::Block } else { kind });
                    first_open = false;
                }
                '}' => {
                    stack.pop();
                }
                _ => {}
            }
        }
        if first_open && opener.is_some() {
            pending = opener; // brace comes on a following line
        }
    }
    out
}

pub fn extract_lean(src: &str) -> Vec<Symbol> {
    let kws = [
        "theorem ",
        "lemma ",
        "def ",
        "structure ",
        "inductive ",
        "class ",
        "instance ",
        "namespace ",
        "abbrev ",
    ];
    let mut out = Vec::new();
    for (i, line) in src.lines().enumerate() {
        let t = line.trim_start();
        let mut s = t;
        for p in ["private ", "protected ", "noncomputable ", "@[simp] "] {
            s = s.strip_prefix(p).unwrap_or(s);
        }
        for kw in kws {
            if let Some(rest) = s.strip_prefix(kw) {
                let name = ident(rest);
                if !name.is_empty() {
                    out.push(sym(
                        kw.trim(),
                        name,
                        t.split(":=").next().unwrap_or(t),
                        i + 1,
                        indent_of(line) / 2,
                    ));
                }
                break;
            }
        }
    }
    out
}

pub fn extract(language: &str, src: &str) -> Vec<Symbol> {
    match language {
        "python" => extract_python(src),
        "rust" => extract_rust(src),
        "c" | "cpp" => extract_c_like(src),
        "lean" => extract_lean(src),
        _ => Vec::new(),
    }
}

impl RepoMap {
    pub fn build(sandbox: &Sandbox) -> RepoMap {
        let mut files = Vec::new();
        for p in sandbox.files(50_000) {
            let Some(lang) = language_of(&p) else {
                continue;
            };
            let Ok(meta) = fs::metadata(&p) else { continue };
            if meta.len() > 1_000_000 {
                continue;
            }
            let Ok(src) = fs::read_to_string(&p) else {
                continue;
            };
            let symbols = extract(lang, &src);
            if !symbols.is_empty() {
                files.push(FileSymbols {
                    path: sandbox.relative(&p),
                    language: lang.into(),
                    symbols,
                });
            }
        }
        RepoMap { files }
    }

    pub fn symbol_count(&self) -> usize {
        self.files.iter().map(|f| f.symbols.len()).sum()
    }

    fn render_file(f: &FileSymbols) -> String {
        let mut s = format!("{}\n", f.path);
        for sy in &f.symbols {
            s.push_str(&"  ".repeat(sy.depth + 1));
            s.push_str(&sy.signature);
            s.push('\n');
        }
        s
    }

    /// Render within `budget_tokens` (~4 chars/token), most query-relevant files first.
    pub fn render(&self, budget_tokens: usize, query: &str) -> String {
        let terms: Vec<String> = query
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .filter(|w| w.len() >= 3)
            .map(str::to_lowercase)
            .collect();
        let mut ranked: Vec<(usize, &FileSymbols)> = self
            .files
            .iter()
            .map(|f| {
                // Coverage first: a file touching *every* query term beats one
                // that repeats a single term many times.
                let path = f.path.to_lowercase();
                let names: Vec<String> = f.symbols.iter().map(|s| s.name.to_lowercase()).collect();
                let mut distinct = 0;
                let mut hits = 0;
                for t in &terms {
                    let n = names.iter().filter(|n| n.contains(t.as_str())).count();
                    let in_path = path.contains(t.as_str());
                    if n > 0 || in_path {
                        distinct += 1;
                    }
                    hits += n.min(5) * 10 + usize::from(in_path) * 15;
                }
                (distinct * 1000 + hits, f)
            })
            .collect();
        ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.path.cmp(&b.1.path)));
        let budget_chars = budget_tokens * 4;
        let mut out = String::new();
        let mut omitted = 0;
        for (_, f) in ranked {
            let block = Self::render_file(f);
            if out.len() + block.len() > budget_chars {
                // Fall back to a one-line entry so the file is still discoverable.
                let line = format!("{} ({} symbols)\n", f.path, f.symbols.len());
                if out.len() + line.len() <= budget_chars {
                    out.push_str(&line);
                } else {
                    omitted += 1;
                }
                continue;
            }
            out.push_str(&block);
        }
        if omitted > 0 {
            out.push_str(&format!(
                "... {omitted} more files omitted (budget {budget_tokens} tokens)\n"
            ));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_symbols_with_nesting_and_docstrings() {
        let src = "\"\"\"module\ndef fake(): pass\n\"\"\"\nclass A(Base):\n    def m(self, x):\n        pass\n\nasync def top(a: int) -> int:\n    return a\n";
        let s = extract_python(src);
        let names: Vec<_> = s
            .iter()
            .map(|x| (x.kind.as_str(), x.name.as_str(), x.depth))
            .collect();
        assert_eq!(
            names,
            vec![("class", "A", 0), ("method", "m", 1), ("def", "top", 0)]
        );
        assert_eq!(s[2].signature, "async def top(a: int) -> int");
    }

    #[test]
    fn rust_symbols_skip_tests_and_bodies() {
        assert_eq!(skip_generics("<T: Into<u8>> Foo<T> {"), "Foo<T> {");
        let g = extract_rust("impl<T: Clone> From<T> for Wrapper<T> {\n}\n");
        assert_eq!(g[0].name, "Wrapper");
        let src = "pub struct S { a: u8 }\nimpl Display for S {\n    fn fmt(&self) {}\n}\npub(crate) async fn run() -> u8 {\n    let x = 1;\n}\n#[cfg(test)]\nmod tests {\n    fn hidden() {}\n}\nenum E { A }\n";
        let s = extract_rust(src);
        let names: Vec<_> = s
            .iter()
            .map(|x| (x.kind.as_str(), x.name.as_str()))
            .collect();
        assert_eq!(
            names,
            vec![
                ("struct", "S"),
                ("impl", "S"),
                ("fn", "fmt"),
                ("fn", "run"),
                ("enum", "E")
            ]
        );
    }

    #[test]
    fn cpp_functions_and_types() {
        let src = "namespace prometheus {\nclass Engine {\npublic:\n    void run();\n};\nstd::vector<float> Engine::forward(int token) {\n    if (x) {\n    }\n}\nstatic inline float hsum(__m256 v)\n{\n    return 0;\n}\n}\n";
        let s = extract_c_like(src);
        let names: Vec<_> = s
            .iter()
            .map(|x| (x.kind.as_str(), x.name.as_str()))
            .collect();
        assert!(names.contains(&("namespace", "prometheus")));
        assert!(names.contains(&("class", "Engine")));
        assert!(names.contains(&("fn", "forward")));
        assert!(names.contains(&("fn", "hsum")));
        assert!(names.contains(&("method", "run")), "{names:?}");
        assert!(!names.iter().any(|(_, n)| *n == "if"));
        // calls inside function bodies are never mistaken for declarations
        let body =
            extract_c_like("void f() {\n    int y = g(1);\n    helper(2);\n}\nint proto(int a);\n");
        let names: Vec<_> = body
            .iter()
            .map(|x| (x.kind.as_str(), x.name.as_str()))
            .collect();
        assert_eq!(names, vec![("fn", "f"), ("decl", "proto")]);
        // brace on the next line still opens the right scope
        let s = extract_c_like("struct P\n{\n    float norm() const;\n};\n");
        assert_eq!(s[1].kind, "method");
        assert_eq!(s[1].depth, 1);
    }

    #[test]
    fn lean_declarations() {
        let src = "namespace Foo\ntheorem add_comm' (a b : Nat) : a + b = b + a := by\n  omega\nprivate def helper : Nat := 1\nstructure Pt where\n";
        let s = extract_lean(src);
        let names: Vec<_> = s.iter().map(|x| x.name.as_str()).collect();
        assert_eq!(names, vec!["Foo", "add_comm'", "helper", "Pt"]);
        assert_eq!(
            s[1].signature,
            "theorem add_comm' (a b : Nat) : a + b = b + a"
        );
    }

    #[test]
    fn render_respects_budget_and_ranks_by_query() {
        let mk = |p: &str, n: &str| FileSymbols {
            path: p.into(),
            language: "rust".into(),
            symbols: (0..20)
                .map(|i| sym("fn", format!("{n}{i}"), &format!("fn {n}{i}()"), i, 0))
                .collect(),
        };
        let map = RepoMap {
            files: vec![
                mk("a.rs", "alpha"),
                mk("kv.rs", "kv_append"),
                mk("z.rs", "zeta"),
            ],
        };
        // ~120 tokens: room for one full file; the rest degrade to one-liners.
        let out = map.render(120, "fix kv_append overflow");
        assert!(out.starts_with("kv.rs\n"), "{out}");
        assert!(
            out.contains("a.rs (20 symbols)") && out.contains("z.rs (20 symbols)"),
            "{out}"
        );
        assert!(out.len() <= 120 * 4);
        let full = map.render(10_000, "");
        assert!(full.contains("alpha19") && full.contains("zeta0"));
    }
}
