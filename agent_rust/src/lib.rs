//! prometheus-agent: sandboxed multi-turn orchestrator for PROMETHEUS-60B.
//!
//! * [`protocol`] — streaming parser for reasoning / tool-call / text spans, ChatML.
//! * [`sandbox`]  — jailed, bounded tool execution (read/write/patch/search/run/git_diff).
//! * [`repo_map`] — symbol skeleton of C/C++, Rust, Python and Lean sources.
//! * [`verifier`] — compiler / test-suite checks producing an RLVR-compatible reward.
//! * [`agent`]    — the turn loop, loop detection and context compaction.

pub mod agent;
pub mod protocol;
pub mod repo_map;
pub mod sandbox;
pub mod testutil;
pub mod verifier;
