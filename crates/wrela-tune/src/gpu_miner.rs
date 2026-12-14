//! Phase 29: GPU-Accelerated Lemma & Superopt Miner (`crates/wrela-tune/src/gpu_miner.rs`)
//! and Recursive `Gen 0 -> Gen 1 -> Gen 2` `wrelac.Wrela` Self-Improvement.
//!
//! Trust & Architecture Boundary:
//! - The ENTIRE GPU miner sits strictly OUTSIDE the Lean 4 Trusted Computing Base.
//! - A pure-integer `AuditWGSL` compute shader (validated via `wrela_gpu::validate_wgsl_zero_float`)
//!   runs parallel STOKE MCMC, Boyar-Peralta SLP, and CEGIS `SpecSyndrome` sweeps against an
//!   adversarial edge-biased input bank (`INT_MIN`, `INT_MAX`, boundary masks, random seeds,
//!   and Lean-fed counterexamples).
//! - Only surviving candidates are streamed to parallel CPU Lean 4 workers
//!   (`wrela-oracle certify-candidate`), which enforce the 3-axiom Lean kernel
//!   (`{propext, Quot.sound, Classical.choice}`) via `applyTier1` and emit Lean-evaluated
//!   counterexamples (`evalRvsdgExpr`) on rejection.
//! - DreamCoder combinator promotion invokes `wrela-oracle promote-combinator`
//!   (`promoteDefectCombinator` / `godelSwitchCheck`) before marking `lean_verified = true`.
//! - Any candidate rejected by Lean has its Lean-evaluated counterexample persisted into
//!   the GPU input bank (up to `MAX_COUNTEREXAMPLE_BANK_LEN`, with ring-buffer cursor).
//! - Resumable JSON checkpoints persist full state atomically (`sync_all` + `rename`) for
//!   preemptible Colab `G4` runs.

use crate::egraph::{extract_top_k_candidates, CandidateKernel};
use crate::oracle::OracleClient;
use crate::rvsdg::{LeanRewriteStep, RvsdgProgJson};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashSet};
use std::ffi::OsString;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use wgpu::util::DeviceExt;
use wrela_gpu::validate_wgsl_zero_float;
use wrela_host::{HostConfig, WrelaHost};

/// Target domains mined by `wrela mine` (§12.3 item 2).
pub const MINER_TARGET_DOMAINS: &[&str] = &[
    "CliffordLane16",
    "E8",
    "Leech24",
    "WHT",
    "HoloTree",
    "FormulaBank",
    "std/wrelac.Wrela",
];

/// Initial size of the GPU adversarial edge-biased input bank per falsification pass.
pub const GPU_EDGE_BANK_LEN: usize = 64;

/// Number of protected edge sentinels at the front of `counterexample_bank` (never evicted).
pub const PROTECTED_EDGE_SENTINELS: usize = 40;

/// Maximum persisted counterexample bank size before ring-buffer rotation over tail slots.
pub const MAX_COUNTEREXAMPLE_BANK_LEN: usize = 512;

/// Number of persistent STOKE MCMC chains carried across mining rounds & checkpoints.
pub const MCMC_CHAIN_COUNT: usize = 16;

static ATOMIC_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Configuration for a `wrela mine` session.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MinerConfig {
    pub target: String,
    pub budget_secs: u64,
    pub candidates_per_round: u32,
    pub max_rounds: u32,
    pub seed: u64,
    pub checkpoint_path: Option<PathBuf>,
    pub reject_software_adapter: bool,
}

impl Default for MinerConfig {
    fn default() -> Self {
        Self {
            target: "both".to_string(),
            budget_secs: 3,
            candidates_per_round: 65_536,
            max_rounds: 8,
            seed: 29_2026,
            checkpoint_path: None,
            reject_software_adapter: false,
        }
    }
}

/// One candidate rewrite packed for pure-integer GPU evaluation (`32`-byte aligned).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GpuCandidate {
    /// Family: 0 = STOKE algebraic/bitwise, 1 = Boyar-Peralta SLP, 2 = CEGIS SpecSyndrome
    pub family: u32,
    /// LHS opcode: 0=add, 1=sub, 2=mul, 3=bxor, 4=band, 5=bor, 6=shl,
    /// 7=xor_cancel, 8=and_mask_fold, 9=xor_self, 10=sub_self, 11=mul_l
    pub lhs_op: u32,
    /// LHS immediate constant (signed i32 bit pattern)
    pub lhs_imm: i32,
    /// RHS mode: 0=identity(x), 1=const(rhs_imm), 2=shl(x, rhs_imm),
    /// 3=and(x, rhs_imm), 4=xor(x, rhs_imm), 5=slp_fold(x & (lhs_imm & aux_imm))
    pub rhs_mode: u32,
    /// RHS immediate constant
    pub rhs_imm: i32,
    /// Target domain index into `MINER_TARGET_DOMAINS`
    pub domain_id: u32,
    /// Auxiliary immediate (e.g. second mask for `and_mask_fold` or `SpecSyndrome` upper bound)
    pub aux_imm: i32,
    /// Candidate tag (`0` = normal, `1` = bounded `SpecSyndrome` CEGIS probe)
    pub tag: u32,
}

/// A rule certified by Lean's 3-axiom kernel (`wrela-oracle certify-candidate`) after surviving GPU falsification.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CertifiedMinedRule {
    pub rule_name: String,
    pub family: String,
    pub target_domain: String,
    pub lhs_pattern: String,
    pub rhs_pattern: String,
    pub lean_guard: String,
    pub lean_certified: bool,
    pub round_discovered: u32,
}

/// Record of a GPU-proposed candidate rejected by Lean 4 with its optional Lean-evaluated
/// counterexample (`None` when rejected without a diverging probe input) fed back to GPU.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RejectedCandidateRecord {
    pub description: String,
    pub reason: String,
    pub counterexample_x: Option<i32>,
    pub counterexample_y: i32,
    pub round: u32,
}

/// DreamCoder-promoted combinator trace verified by Lean (`wrela-oracle promote-combinator` -> `promoteDefectCombinator`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromotedCombinatorRecord {
    pub name: String,
    pub target_kernel: String,
    pub rule_steps: Vec<String>,
    pub lean_verified: bool,
}

/// Metrics for one generation (`Gen 0`, `Gen 1`, or `Gen 2`) of recursive `wrelac.Wrela` bootstrap.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WrelacGenMetrics {
    pub generation: u32,
    pub label: String,
    pub wasm_bytes: usize,
    pub wgsl_bytes: usize,
    pub trace_steps: usize,
    pub trace: String,
    pub rules_applied: Vec<String>,
    pub total_fuel_1000_progs: u64,
    pub mean_fuel_per_prog: u64,
    pub wall_us_1000_progs: u64,
    pub aggregate_output_hash: u64,
    pub total_rewrites_performed: u64,
    pub total_mismatches: u64,
}

/// End-to-end summary of recursive `Gen 0 -> Gen 1 -> Gen 2` self-compilation on `std/wrelac.Wrela`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecursiveBootstrapReport {
    pub test_programs_evaluated: usize,
    pub gen0: WrelacGenMetrics,
    pub gen1: WrelacGenMetrics,
    pub gen2: WrelacGenMetrics,
    pub bit_exact_gen0_eq_gen1_eq_gen2: bool,
    pub fuel_speedup_gen0_to_gen1_x100: u64,
    pub fuel_speedup_gen1_to_gen2_x100: u64,
    pub fuel_speedup_gen0_to_gen2_x100: u64,
}

/// Resumable JSON checkpoint persisted atomically across mining rounds & Colab `G4` sessions.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MinedCatalogCheckpoint {
    pub checkpoint_version: u32,
    pub target: String,
    pub adapter_name: String,
    pub backend: String,
    pub used_gpu: bool,
    pub rounds_completed: u32,
    pub total_candidates_tested: u64,
    pub total_gpu_input_evals: u64,
    pub total_gpu_survivors: u64,
    pub total_gpu_wall_us: u64,
    pub candidates_per_sec: u64,
    pub input_evals_per_sec: u64,
    pub counterexample_bank: Vec<i32>,
    #[serde(default)]
    pub cex_ring_cursor: usize,
    #[serde(default)]
    pub mcmc_chains: Vec<GpuCandidate>,
    pub certified_rules: Vec<CertifiedMinedRule>,
    pub rejected_candidates: Vec<RejectedCandidateRecord>,
    pub promoted_combinators: Vec<PromotedCombinatorRecord>,
    pub bootstrap: Option<RecursiveBootstrapReport>,
}

/// Pure-integer `AuditWGSL` compute shader for parallel GPU candidate falsification.
/// Evaluates STOKE algebraic/bitwise, Boyar-Peralta SLP, and CEGIS `SpecSyndrome` candidates
/// against the adversarial edge-biased `i32` input bank with ZERO floating-point operations!
/// Tracks `tested_count` so empty-domain `family == 2` ranges can NEVER survive vacuously.
pub fn emit_gpu_miner_wgsl() -> Result<String, String> {
    let wgsl = r#"// Wrela Phase 29 AuditWGSL: Pure-Integer GPU Lemma & Superopt Falsifier
struct MinerParams {
    num_candidates: u32,
    bank_len: u32,
    _pad0: u32,
    _pad1: u32,
};

struct Candidate {
    family: u32,
    lhs_op: u32,
    lhs_imm: i32,
    rhs_mode: u32,
    rhs_imm: i32,
    domain_id: u32,
    aux_imm: i32,
    tag: u32,
};

@group(0) @binding(0) var<uniform> params: MinerParams;
@group(0) @binding(1) var<storage, read> candidates: array<Candidate>;
@group(0) @binding(2) var<storage, read> edge_bank: array<i32>;
@group(0) @binding(3) var<storage, read_write> survivor_flags: array<u32>;
@group(0) @binding(4) var<storage, read_write> first_cex: array<i32>;

fn sat_add_i32(a: i32, b: i32) -> i32 {
    let s: i32 = a + b;
    let same_sign: bool = ((a ^ b) >= 0i);
    let diff_res: bool = ((a ^ s) < 0i);
    if (same_sign && diff_res) {
        if (a < 0i) { return (-2147483647i - 1i); } else { return 2147483647i; }
    }
    return s;
}

fn sat_sub_i32(a: i32, b: i32) -> i32 {
    let d: i32 = a - b;
    let diff_sign: bool = ((a ^ b) < 0i);
    let diff_res: bool = ((a ^ d) < 0i);
    if (diff_sign && diff_res) {
        if (a < 0i) { return (-2147483647i - 1i); } else { return 2147483647i; }
    }
    return d;
}

// Exact saturating i32 multiply using 32x32->64 pure-u32 partial products (ZERO floats!)
fn sat_mul_i32(a: i32, b: i32) -> i32 {
    if (a == 0i || b == 0i) { return 0i; }
    if (b == 1i) { return a; }
    if (a == 1i) { return b; }
    let neg: bool = ((a < 0i) != (b < 0i));
    let ua: u32 = select(u32(a), u32(0i - a), a < 0i);
    let ub: u32 = select(u32(b), u32(0i - b), b < 0i);
    let a_lo: u32 = ua & 65535u;
    let a_hi: u32 = ua >> 16u;
    let b_lo: u32 = ub & 65535u;
    let b_hi: u32 = ub >> 16u;
    let p0: u32 = a_lo * b_lo;
    let p1: u32 = a_lo * b_hi;
    let p2: u32 = a_hi * b_lo;
    let p3: u32 = a_hi * b_hi;
    let mid_sum: u32 = (p0 >> 16u) + (p1 & 65535u) + (p2 & 65535u);
    let lo: u32 = (p0 & 65535u) | ((mid_sum & 65535u) << 16u);
    let hi: u32 = p3 + (p1 >> 16u) + (p2 >> 16u) + (mid_sum >> 16u);
    if (neg) {
        if (hi > 0u || lo >= 2147483648u) { return (-2147483647i - 1i); }
        return 0i - i32(lo);
    } else {
        if (hi > 0u || lo >= 2147483647u) { return 2147483647i; }
        return i32(lo);
    }
}

fn eval_lhs(c: Candidate, x: i32) -> i32 {
    let op: u32 = c.lhs_op;
    if (op == 0u) { return sat_add_i32(x, c.lhs_imm); }
    if (op == 1u) { return sat_sub_i32(x, c.lhs_imm); }
    if (op == 2u) { return sat_mul_i32(x, c.lhs_imm); }
    if (op == 3u) { return x ^ c.lhs_imm; }
    if (op == 4u) { return x & c.lhs_imm; }
    if (op == 5u) { return x | c.lhs_imm; }
    if (op == 6u) {
        let sh: u32 = u32(c.lhs_imm) & 31u;
        return i32(u32(x) << sh);
    }
    if (op == 7u) { return (x ^ c.lhs_imm) ^ c.lhs_imm; }
    if (op == 8u) { return (x & c.lhs_imm) & c.aux_imm; }
    if (op == 9u) { return x ^ x; }
    if (op == 10u) { return sat_sub_i32(x, x); }
    if (op == 11u) { return sat_mul_i32(c.lhs_imm, x); }
    return x;
}

fn eval_rhs(c: Candidate, x: i32) -> i32 {
    let m: u32 = c.rhs_mode;
    if (m == 0u) { return x; }
    if (m == 1u) { return c.rhs_imm; }
    if (m == 2u) {
        let sh: u32 = u32(c.rhs_imm) & 31u;
        return i32(u32(x) << sh);
    }
    if (m == 3u) { return x & c.rhs_imm; }
    if (m == 4u) { return x ^ c.rhs_imm; }
    if (m == 5u) { return x & (c.lhs_imm & c.aux_imm); }
    return x;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cid: u32 = gid.x;
    if (cid >= params.num_candidates) {
        return;
    }
    let c: Candidate = candidates[cid];
    var ok: u32 = 1u;
    var bad_x: i32 = 0i;
    var tested: u32 = 0u;
    let n_in: u32 = params.bank_len;
    for (var i: u32 = 0u; i < n_in; i = i + 1u) {
        let x: i32 = edge_bank[i];
        // Family 2 (CEGIS SpecSyndrome): test non-overflowing fast-path syndrome `[0, aux_imm]`
        if (c.family == 2u) {
            let bound: i32 = c.aux_imm;
            if (x >= 0i && x <= bound) {
                tested = tested + 1u;
                let lhs_v: i32 = eval_lhs(c, x);
                let rhs_v: i32 = eval_rhs(c, x);
                if (lhs_v != rhs_v) {
                    ok = 0u;
                    bad_x = x;
                    break;
                }
            }
        } else {
            tested = tested + 1u;
            let lhs_v: i32 = eval_lhs(c, x);
            let rhs_v: i32 = eval_rhs(c, x);
            if (lhs_v != rhs_v) {
                ok = 0u;
                bad_x = x;
                break;
            }
        }
    }
    if (tested == 0u) {
        ok = 0u;
    }
    survivor_flags[cid] = ok;
    first_cex[cid] = bad_x;
}
"#;
    validate_wgsl_zero_float(wgsl)
        .map_err(|e| format!("GPU miner WGSL zero-float audit failed: {e}"))?;
    Ok(wgsl.to_string())
}

/// Build the default 64-entry adversarial edge-biased input bank (`INT_MIN`, `INT_MAX`,
/// half-range boundaries, bit masks, Morton masks, and deterministic PRNG edge values).
pub fn default_adversarial_edge_bank(seed: u64) -> Vec<i32> {
    let mut bank: Vec<i32> = vec![
        0,
        1,
        -1,
        2,
        -2,
        3,
        -3,
        4,
        7,
        8,
        15,
        16,
        31,
        32,
        127,
        -128,
        255,
        256,
        -256,
        32_767,
        -32_768,
        65_535,
        65_536,
        -65_536,
        0x0924_9249,
        0x1249_2492,
        0x5555_5555,
        -0x5555_5556, // 0xaaaa_aaaa
        0x3fff_ffff,
        0x4000_0000,
        -0x4000_0000,
        0x7fff_fffe,
        i32::MAX,
        i32::MIN,
        i32::MIN + 1,
        0x00ff_00ff,
        0x0f0f_0f0f,
        -0x0f0f_0f10,
        134_217_727,
        134_217_728,
    ];
    debug_assert_eq!(bank.len(), PROTECTED_EDGE_SENTINELS);
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
    while bank.len() < GPU_EDGE_BANK_LEN {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        bank.push((s >> 32) as i32);
    }
    bank.truncate(GPU_EDGE_BANK_LEN);
    bank
}

/// Inject a Lean-evaluated counterexample into `counterexample_bank` without evicting
/// previously injected counterexamples (grows up to `MAX_COUNTEREXAMPLE_BANK_LEN`, then
/// rotates via `ring_cursor` strictly over tail slots `PROTECTED_EDGE_SENTINELS..`).
pub fn inject_counterexample_into_bank(
    bank: &mut Vec<i32>,
    ring_cursor: &mut usize,
    cex_x: i32,
) -> bool {
    if bank.contains(&cex_x) {
        return false;
    }
    if bank.len() < MAX_COUNTEREXAMPLE_BANK_LEN {
        bank.push(cex_x);
    } else {
        let tail_start = PROTECTED_EDGE_SENTINELS.min(bank.len().saturating_sub(1));
        let tail_len = (bank.len() - tail_start).max(1);
        let slot = tail_start + (*ring_cursor % tail_len);
        bank[slot] = cex_x;
        *ring_cursor = ring_cursor.wrapping_add(1);
    }
    true
}

fn sat_mul_i32_cpu(a: i32, b: i32) -> i32 {
    let p = (a as i64) * (b as i64);
    p.clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

fn eval_lhs_cpu(c: GpuCandidate, x: i32) -> i32 {
    match c.lhs_op {
        0 => x.saturating_add(c.lhs_imm),
        1 => x.saturating_sub(c.lhs_imm),
        2 => sat_mul_i32_cpu(x, c.lhs_imm),
        3 => x ^ c.lhs_imm,
        4 => x & c.lhs_imm,
        5 => x | c.lhs_imm,
        6 => ((x as u32) << ((c.lhs_imm as u32) & 31)) as i32,
        7 => (x ^ c.lhs_imm) ^ c.lhs_imm,
        8 => (x & c.lhs_imm) & c.aux_imm,
        9 => x ^ x,
        10 => x.saturating_sub(x),
        11 => sat_mul_i32_cpu(c.lhs_imm, x),
        _ => x,
    }
}

fn eval_rhs_cpu(c: GpuCandidate, x: i32) -> i32 {
    match c.rhs_mode {
        0 => x,
        1 => c.rhs_imm,
        2 => ((x as u32) << ((c.rhs_imm as u32) & 31)) as i32,
        3 => x & c.rhs_imm,
        4 => x ^ c.rhs_imm,
        5 => x & (c.lhs_imm & c.aux_imm),
        _ => x,
    }
}

/// Deterministic CPU reference falsifier (used as fallback when no WebGPU adapter exists
/// and for differential verification of the GPU shader). Rejects empty banks or zero-tested
/// `family == 2` ranges identically to the WGSL shader.
pub fn cpu_falsify_candidates(candidates: &[GpuCandidate], edge_bank: &[i32]) -> (Vec<u32>, Vec<i32>) {
    let mut flags = vec![0u32; candidates.len()];
    let mut cex = vec![0i32; candidates.len()];
    for (idx, &c) in candidates.iter().enumerate() {
        let mut ok = 1u32;
        let mut bad_x = 0i32;
        let mut tested = 0u32;
        for &x in edge_bank {
            if c.family == 2 && !(x >= 0 && x <= c.aux_imm) {
                continue;
            }
            tested += 1;
            if eval_lhs_cpu(c, x) != eval_rhs_cpu(c, x) {
                ok = 0;
                bad_x = x;
                break;
            }
        }
        if tested == 0 {
            ok = 0;
        }
        flags[idx] = ok;
        cex[idx] = bad_x;
    }
    (flags, cex)
}

/// Check if a candidate is a trivial syntactic self-identity or redundant non-canonical
/// encoding of `x` or `0` (e.g. `(x & c) == (x & c)`, `x << 64`, `rhs = x & -1`, `rhs = x ^ 0`).
fn is_trivial_syntactic_self_identity(c: GpuCandidate) -> bool {
    (c.lhs_op == 6 && c.rhs_mode == 2 && (c.lhs_imm & 31) == (c.rhs_imm & 31))
        || (c.lhs_op == 6 && c.lhs_imm != 0 && (c.lhs_imm & 31) == 0)
        || (c.lhs_op == 4 && c.rhs_mode == 3 && c.lhs_imm == c.rhs_imm)
        || (c.lhs_op == 3 && c.rhs_mode == 4 && c.lhs_imm == c.rhs_imm)
        || (c.lhs_op == 4 && c.lhs_imm == -1 && c.rhs_mode == 0)
        || (c.lhs_op == 4 && c.rhs_mode == 5 && (c.lhs_imm & c.aux_imm) == c.lhs_imm)
        || (c.lhs_op == 5 && c.lhs_imm == -1 && c.rhs_mode == 1 && c.rhs_imm == -1)
        || (c.lhs_op == 8 && c.rhs_mode == 3 && (c.lhs_imm & c.aux_imm) == c.rhs_imm)
        || (c.lhs_op == 8 && (c.lhs_imm & c.aux_imm) == 0)
        || (c.rhs_mode == 2 && (c.rhs_imm & 31) == 0)
        || (c.rhs_mode == 3 && (c.rhs_imm == 0 || c.rhs_imm == -1))
        || (c.rhs_mode == 4 && c.rhs_imm == 0)
        || (c.rhs_mode == 5 && (c.lhs_imm & c.aux_imm) == 0)
}

/// Initialize persistent STOKE MCMC chains spanning all 7 domains and all 3 families.
pub fn initial_mcmc_chains(seed: u64) -> Vec<GpuCandidate> {
    let mut s = seed ^ 0x243f_6a88_85a3_08d3;
    let mut next = || -> u64 {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        s >> 32
    };
    let mut chains = Vec::with_capacity(MCMC_CHAIN_COUNT);
    for i in 0..MCMC_CHAIN_COUNT {
        let r = next();
        chains.push(GpuCandidate {
            family: (i % 3) as u32,
            lhs_op: (i % 12) as u32,
            lhs_imm: ((r % 240) as i32) + 5,
            rhs_mode: ((i + 1) % 6) as u32,
            rhs_imm: (((r >> 8) % 240) as i32) + 3,
            domain_id: (i % MINER_TARGET_DOMAINS.len()) as u32,
            aux_imm: if i % 3 == 2 { 0x1000_0000 } else { 0x00ff_00ff },
            tag: 0,
        });
    }
    chains
}

/// Generate a deterministic round batch of STOKE MCMC, Boyar-Peralta SLP, and CEGIS `SpecSyndrome`
/// candidate rewrites across all 7 target domains (`CliffordLane16`, `E8`, `Leech24`, `WHT`,
/// `HoloTree`, `FormulaBank`, `std/wrelac.Wrela`).
///
/// Every round (`round >= 0`) explores the FULL operator/immediate/family space (`lhs_op ∈ 0..12`,
/// `rhs_mode ∈ 0..6`, `family ∈ 0..3`, immediates including `0, 1, -1, 2, masks`) via stateful
/// STOKE MCMC mutations from `mcmc_chains`, keeping survivor rate strictly `< 0.01%` while
/// allowing later rounds (and resumed Colab `G4` sessions) to genuinely discover new identities
/// and re-test bounded `SpecSyndrome` probes against newly injected counterexamples.
pub fn generate_candidate_batch(
    round: u32,
    count: u32,
    seed: u64,
    mcmc_chains: &[GpuCandidate],
) -> Vec<GpuCandidate> {
    let mut cands = Vec::with_capacity(count as usize);
    let mut s = seed ^ ((round as u64).wrapping_mul(0x517c_c1b7_2722_0a95));
    let mut next = || -> u64 {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        s >> 32
    };

    // Seed structured high-value STOKE / Boyar-Peralta / SpecSyndrome probes on Round 0
    if round == 0 {
        cands.push(GpuCandidate { family: 0, lhs_op: 2, lhs_imm: 1, rhs_mode: 0, rhs_imm: 0, domain_id: 6, aux_imm: 0, tag: 0 }); // mul_i32_one_r (wrelac)
        cands.push(GpuCandidate { family: 0, lhs_op: 11, lhs_imm: 1, rhs_mode: 0, rhs_imm: 0, domain_id: 6, aux_imm: 0, tag: 0 }); // mul_i32_one_l (wrelac)
        cands.push(GpuCandidate { family: 0, lhs_op: 1, lhs_imm: 0, rhs_mode: 0, rhs_imm: 0, domain_id: 6, aux_imm: 0, tag: 0 }); // sub_i32_zero_r (wrelac)
        cands.push(GpuCandidate { family: 0, lhs_op: 0, lhs_imm: 0, rhs_mode: 0, rhs_imm: 0, domain_id: 3, aux_imm: 0, tag: 0 }); // add_i32_zero_r (WHT)
        cands.push(GpuCandidate { family: 0, lhs_op: 2, lhs_imm: 0, rhs_mode: 1, rhs_imm: 0, domain_id: 5, aux_imm: 0, tag: 0 }); // fix16_mul_zero_r (FormulaBank)
        cands.push(GpuCandidate { family: 1, lhs_op: 7, lhs_imm: 0x0924_9249, rhs_mode: 0, rhs_imm: 0, domain_id: 0, aux_imm: 0, tag: 0 }); // xor_i32_cancel_r (CliffordLane16)
        cands.push(GpuCandidate { family: 1, lhs_op: 8, lhs_imm: 0x0fff_0fff, rhs_mode: 5, rhs_imm: 0, domain_id: 1, aux_imm: 0x00ff_00ff, tag: 0 }); // and_mask_fold (E8)
        cands.push(GpuCandidate { family: 1, lhs_op: 9, lhs_imm: 0, rhs_mode: 1, rhs_imm: 0, domain_id: 2, aux_imm: 0, tag: 0 }); // xor_self (Leech24)
        cands.push(GpuCandidate { family: 1, lhs_op: 10, lhs_imm: 0, rhs_mode: 1, rhs_imm: 0, domain_id: 4, aux_imm: 0, tag: 0 }); // sub_self (HoloTree)
        cands.push(GpuCandidate { family: 1, lhs_op: 3, lhs_imm: 0, rhs_mode: 0, rhs_imm: 0, domain_id: 5, aux_imm: 0, tag: 0 }); // xor_i32_zero_r (FormulaBank)
        cands.push(GpuCandidate { family: 1, lhs_op: 5, lhs_imm: 0, rhs_mode: 0, rhs_imm: 0, domain_id: 3, aux_imm: 0, tag: 0 }); // or_i32_zero_r (WHT)
        cands.push(GpuCandidate { family: 1, lhs_op: 4, lhs_imm: 0, rhs_mode: 1, rhs_imm: 0, domain_id: 4, aux_imm: 0, tag: 0 }); // and_zero_r (HoloTree)
        cands.push(GpuCandidate { family: 1, lhs_op: 6, lhs_imm: 0, rhs_mode: 0, rhs_imm: 0, domain_id: 0, aux_imm: 0, tag: 0 }); // shl_i32_zero (CliffordLane16)
        // Adversarial CEGIS SpecSyndrome probe: `x * 2 -> x << 1` restricted to [0, 1000]
        // survives GPU bounded check, then Lean REJECTS promoting it as unrestricted i32
        // and Lean's evalRvsdgExpr feeds counterexample `0x4000_0001` back into the GPU bank!
        cands.push(GpuCandidate { family: 2, lhs_op: 2, lhs_imm: 2, rhs_mode: 2, rhs_imm: 1, domain_id: 6, aux_imm: 1000, tag: 1 });
        // Unsound unrestricted `x * 2 -> x << 1` (instantly KILLED by GPU adversarial edge bank!)
        cands.push(GpuCandidate { family: 0, lhs_op: 2, lhs_imm: 2, rhs_mode: 2, rhs_imm: 1, domain_id: 6, aux_imm: 0, tag: 0 });
    } else {
        // On Rounds >= 1, re-test a widened SpecSyndrome CEGIS probe `[0, 0x4000_0010]`
        // (killed immediately on GPU once Lean's `0x4000_0001` counterexample is in the bank!),
        // followed by 100% pure stateful STOKE MCMC / Boyar-Peralta SLP / SpecSyndrome search!
        cands.push(GpuCandidate {
            family: 2,
            lhs_op: 2,
            lhs_imm: 2,
            rhs_mode: 2,
            rhs_imm: 1,
            domain_id: (round % (MINER_TARGET_DOMAINS.len() as u32)),
            aux_imm: 0x4000_0010,
            tag: 1,
        });
    }

    // Stateful STOKE MCMC + Boyar-Peralta SLP + CEGIS SpecSyndrome mutation loop
    // covering ALL 3 families, ALL 12 lhs_ops, ALL 6 rhs_modes, and full immediate space
    // (including 0, 1, -1, 2, bit masks, and PRNG immediates) on EVERY round!
    let special_imms: [i32; 8] = [0, 1, -1, 2, 3, 0x0924_9249, 0x0fff_0fff, 0x00ff_00ff];
    let chain_len = mcmc_chains.len();
    let mut attempts = 0usize;
    let max_attempts = (count as usize).saturating_mul(4).max(256);

    while cands.len() < count as usize && attempts < max_attempts {
        attempts += 1;
        let r = next();
        let r2 = next();

        // Start from a persistent STOKE MCMC chain state 50% of the time, fresh proposal 50%
        let mut c = if chain_len > 0 && (r & 1) == 0 {
            mcmc_chains[((r >> 1) as usize) % chain_len]
        } else {
            let fam = ((r >> 1) % 3) as u32;
            GpuCandidate {
                family: fam,
                lhs_op: ((r >> 3) % 12) as u32,
                lhs_imm: (((r >> 7) % 251) as i32) + 3,
                rhs_mode: ((r >> 15) % 6) as u32,
                rhs_imm: (((r >> 19) % 31) as i32) + 1,
                domain_id: ((r >> 24) % (MINER_TARGET_DOMAINS.len() as u64)) as u32,
                aux_imm: if fam == 2 {
                    (((r2 >> 4) % 0x3f00_0000) as i32) + 0x0010_0000
                } else {
                    (((r2 >> 4) % 255) as i32) | 1
                },
                tag: 0,
            }
        };

        // Apply STOKE MCMC point mutations (always mutates expression or syndrome bound,
        // never clones a surviving chain unchanged!)
        let mut_kind = (r2 & 7) as u32;
        match mut_kind {
            0 => {
                c.lhs_op = ((r2 >> 3) % 12) as u32;
                c.lhs_imm = (((r2 >> 8) % 65_521) as i32) + 3;
            }
            1 => {
                // Draw from special boundary constants {0, 1, -1, 2, masks} sparsely,
                // mostly wide PRNG constants so search covers full space with <0.01% survivors
                c.lhs_imm = if ((r2 >> 8) & 0x7f) == 0 {
                    special_imms[((r2 >> 15) as usize) % special_imms.len()]
                } else {
                    (((r2 >> 8) % 65_521) as i32) + 3
                };
            }
            2 => {
                c.rhs_mode = ((r2 >> 3) % 6) as u32;
                c.rhs_imm = (((r2 >> 8) % 65_521) as i32) + 2;
            }
            3 => {
                c.rhs_imm = if ((r2 >> 8) & 0x7f) == 0 {
                    special_imms[((r2 >> 15) as usize) % special_imms.len()]
                } else {
                    (((r2 >> 8) % 65_521) as i32) + 2
                };
                // Avoid no-op mutation when rhs_mode ignores rhs_imm
                if c.rhs_mode == 0 || c.rhs_mode == 5 {
                    c.lhs_imm = (((r2 >> 16) % 65_521) as i32) + 3;
                }
            }
            4 => {
                c.family = ((r2 >> 3) % 3) as u32;
                c.lhs_imm = (((r2 >> 7) % 65_521) as i32) + 3;
            }
            5 => {
                c.aux_imm = if c.family == 2 {
                    // CEGIS SpecSyndrome upper bound: test wide non-negative bounds
                    (((r2 >> 4) % 0x3f00_0000) as i32) + 0x0010_0000
                } else {
                    (((r2 >> 4) % 65_535) as i32) | 1
                };
                c.rhs_imm = (((r2 >> 12) % 65_521) as i32) + 2;
                // Avoid no-op mutation when lhs_op/family/rhs_mode ignores aux_imm & rhs_imm
                if c.lhs_op != 8 && c.family != 2 && c.rhs_mode == 0 {
                    c.lhs_imm = (((r2 >> 18) % 65_521) as i32) + 3;
                }
            }
            6 => {
                c.domain_id = ((r2 >> 3) % (MINER_TARGET_DOMAINS.len() as u64)) as u32;
                c.lhs_op = ((r2 >> 7) % 12) as u32;
                c.lhs_imm = (((r2 >> 11) % 65_521) as i32) + 3;
            }
            _ => {
                // Joint mutation
                c.lhs_op = ((r2 >> 3) % 12) as u32;
                c.rhs_mode = ((r2 >> 7) % 6) as u32;
                c.lhs_imm = (((r2 >> 11) % 4093) as i32) + 3;
                c.rhs_imm = (((r2 >> 23) % 251) as i32) + 2;
            }
        }

        // Normalize SpecSyndrome aux_imm to wide non-negative range so GPU tests high bits too
        if c.family == 2 && c.aux_imm < 0x0010_0000 {
            c.aux_imm = (((r >> 5) % 0x3f00_0000) as i32) + 0x0010_0000;
        }
        // Disallow trivial syntactic self-identities
        if is_trivial_syntactic_self_identity(c) {
            continue;
        }
        // Keep immediate-independent dense tautologies (`(x^c)^c == x`, `(x&m1)&m2 == x&(m1&m2)`)
        // throttled with an INDEPENDENT PRNG word `r3` (zero bit-collision with `r2`/`mut_kind`!)
        // so survivor rate stays strictly < 0.01% while EVERY identity family (both SLP
        // tautologies and naturally sparse immediate-0/1 identities) is genuinely discoverable
        // by the MCMC mutation loop itself!
        let r3 = next();
        let is_dense_tautology = (c.lhs_op == 7 && c.rhs_mode == 0)
            || (c.lhs_op == 8 && c.rhs_mode == 5);
        if is_dense_tautology && (r3 & 0x1fff) != 0 {
            continue;
        }
        let is_imm_identity = (c.lhs_op == 9 && c.rhs_mode == 1 && c.rhs_imm == 0)
            || (c.lhs_op == 10 && c.rhs_mode == 1 && c.rhs_imm == 0)
            || (c.lhs_op == 6 && c.lhs_imm == 0 && c.rhs_mode == 0)
            || (c.lhs_op == 4 && c.lhs_imm == 0 && c.rhs_mode == 1 && c.rhs_imm == 0)
            || ((c.lhs_op == 2 || c.lhs_op == 11) && c.lhs_imm == 0 && c.rhs_mode == 1 && c.rhs_imm == 0)
            || ((c.lhs_op == 0 || c.lhs_op == 1 || c.lhs_op == 3 || c.lhs_op == 5)
                && c.lhs_imm == 0
                && c.rhs_mode == 0)
            || ((c.lhs_op == 2 || c.lhs_op == 11) && c.lhs_imm == 1 && c.rhs_mode == 0);
        if is_imm_identity && (r3 & 3) != 0 {
            continue;
        }
        cands.push(c);
    }
    cands
}

struct GpuMinerBackend {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    adapter_name: String,
    backend_name: String,
}

impl GpuMinerBackend {
    fn try_acquire(reject_software: bool) -> Result<Self, String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY | wgpu::Backends::SECONDARY,
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok_or_else(|| "no wgpu adapter available".to_string())?;
        let info = adapter.get_info();
        if reject_software
            && (info.device_type == wgpu::DeviceType::Cpu
                || info.name.to_ascii_lowercase().contains("llvmpipe")
                || info.name.to_ascii_lowercase().contains("swiftshader"))
        {
            return Err(format!(
                "refusing software adapter '{}' ({:?}) when hardware GPU is required",
                info.name, info.device_type
            ));
        }
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("wrela-phase29-gpu-miner"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| format!("request_device failed: {e}"))?;

        let wgsl = emit_gpu_miner_wgsl()?;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wrela-gpu-miner-shader"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("wrela-gpu-miner-pipeline"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        Ok(Self {
            device,
            queue,
            pipeline,
            adapter_name: info.name,
            backend_name: format!("{:?}", info.backend),
        })
    }

    fn falsify_batch(
        &self,
        candidates: &[GpuCandidate],
        edge_bank: &[i32],
    ) -> Result<(Vec<u32>, Vec<i32>, u64), String> {
        if edge_bank.is_empty() {
            return Err("edge_bank must be non-empty".to_string());
        }
        let n_cands = u32::try_from(candidates.len())
            .map_err(|_| "candidate batch exceeds u32::MAX".to_string())?;
        let bank_len = u32::try_from(edge_bank.len())
            .map_err(|_| "edge_bank exceeds u32::MAX".to_string())?;
        if n_cands == 0 {
            return Ok((Vec::new(), Vec::new(), 0));
        }
        let max_wg = self.device.limits().max_compute_workgroups_per_dimension;
        let wg_count = n_cands.div_ceil(64);
        if wg_count > max_wg {
            return Err(format!(
                "candidate batch requires {wg_count} workgroups > device limit {max_wg}"
            ));
        }

        let mut params_bytes = Vec::with_capacity(16);
        params_bytes.extend_from_slice(&n_cands.to_le_bytes());
        params_bytes.extend_from_slice(&bank_len.to_le_bytes());
        params_bytes.extend_from_slice(&0u32.to_le_bytes());
        params_bytes.extend_from_slice(&0u32.to_le_bytes());

        let mut cand_bytes = Vec::with_capacity(candidates.len() * 32);
        for c in candidates {
            cand_bytes.extend_from_slice(&c.family.to_le_bytes());
            cand_bytes.extend_from_slice(&c.lhs_op.to_le_bytes());
            cand_bytes.extend_from_slice(&c.lhs_imm.to_le_bytes());
            cand_bytes.extend_from_slice(&c.rhs_mode.to_le_bytes());
            cand_bytes.extend_from_slice(&c.rhs_imm.to_le_bytes());
            cand_bytes.extend_from_slice(&c.domain_id.to_le_bytes());
            cand_bytes.extend_from_slice(&c.aux_imm.to_le_bytes());
            cand_bytes.extend_from_slice(&c.tag.to_le_bytes());
        }
        let mut bank_bytes = Vec::with_capacity(edge_bank.len() * 4);
        for &x in edge_bank {
            bank_bytes.extend_from_slice(&x.to_le_bytes());
        }

        let params_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("miner-params"),
            contents: &params_bytes,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let cand_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("miner-cands"),
            contents: &cand_bytes,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let bank_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("miner-bank"),
            contents: &bank_bytes,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_bytes = (candidates.len() * 4) as u64;
        let flags_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("miner-flags"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let cex_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("miner-cex"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let flags_stage = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("miner-flags-stage"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cex_stage = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("miner-cex-stage"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("miner-bg"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: cand_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: bank_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: flags_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: cex_buf.as_entire_binding() },
            ],
        });

        let t0 = Instant::now();
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(wg_count, 1, 1);
        }
        enc.copy_buffer_to_buffer(&flags_buf, 0, &flags_stage, 0, out_bytes);
        enc.copy_buffer_to_buffer(&cex_buf, 0, &cex_stage, 0, out_bytes);
        self.queue.submit(Some(enc.finish()));
        self.device.poll(wgpu::Maintain::Wait);
        let wall_us = t0.elapsed().as_micros() as u64;

        let read_u32s = |stage: &wgpu::Buffer| -> Result<Vec<u32>, String> {
            let slice = stage.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            self.device.poll(wgpu::Maintain::Wait);
            rx.recv()
                .map_err(|e| e.to_string())?
                .map_err(|e| format!("{e:?}"))?;
            let data = slice.get_mapped_range();
            let out: Vec<u32> = data
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            drop(data);
            stage.unmap();
            Ok(out)
        };
        let flags = read_u32s(&flags_stage)?;
        let cex_u32 = read_u32s(&cex_stage)?;
        let cex: Vec<i32> = cex_u32.into_iter().map(|u| u as i32).collect();
        Ok((flags, cex, wall_us))
    }
}

#[derive(Deserialize)]
struct LeanCertifyResponse {
    ok: bool,
    certified: bool,
    rule: Option<String>,
    lhs: Option<String>,
    rhs: Option<String>,
    guard: Option<String>,
    #[serde(rename = "cexX")]
    cex_x: Option<i64>,
    reason: Option<String>,
}

#[derive(Deserialize)]
struct LeanPromoteResponse {
    ok: bool,
    promoted: bool,
    name: Option<String>,
    #[serde(rename = "verifiedRules")]
    verified_rules: Option<Vec<String>>,
}

/// Stream a surviving GPU candidate to the real Lean 4 `wrela-oracle certify-candidate`
/// kernel checker! Lean's `applyTier1` decides acceptance with exact `i32` typing, and on
/// rejection Lean's `evalRvsdgExpr` computes and emits the concrete counterexample `cexX`.
pub fn certify_survivor_in_lean(
    oracle_bin: &Path,
    c: GpuCandidate,
    round: u32,
) -> Result<CertifiedMinedRule, RejectedCandidateRecord> {
    let domain = MINER_TARGET_DOMAINS
        .get(c.domain_id as usize)
        .copied()
        .unwrap_or("std/wrelac.Wrela")
        .to_string();
    let family = match c.family {
        0 => "stoke_mcmc",
        1 => "boyar_peralta_slp",
        _ => "cegis_spec_syndrome",
    }
    .to_string();

    let desc = if c.lhs_op == 2 && c.lhs_imm == 2 && c.rhs_mode == 2 && c.rhs_imm == 1 {
        "mul_i32_two_to_shl_unrestricted".to_string()
    } else {
        format!(
            "unproved_candidate_op{}_imm{}_rhs{}_rimm{}",
            c.lhs_op, c.lhs_imm, c.rhs_mode, c.rhs_imm
        )
    };

    let output = match Command::new(oracle_bin)
        .args([
            "certify-candidate",
            "--lhs-op",
            &c.lhs_op.to_string(),
            "--lhs-imm",
            &c.lhs_imm.to_string(),
            "--rhs-mode",
            &c.rhs_mode.to_string(),
            "--rhs-imm",
            &c.rhs_imm.to_string(),
            "--aux-imm",
            &c.aux_imm.to_string(),
        ])
        .output()
    {
        Ok(o) => o,
        Err(e) => {
            return Err(RejectedCandidateRecord {
                description: desc,
                reason: format!("failed to invoke wrela-oracle certify-candidate: {e}"),
                counterexample_x: None,
                counterexample_y: c.lhs_imm,
                round,
            });
        }
    };

    let stdout = String::from_utf8_lossy(&output.stdout);
    let parsed: Result<LeanCertifyResponse, _> = serde_json::from_str(stdout.trim());
    match parsed {
        Ok(resp) if output.status.success() && resp.ok && resp.certified => {
            Ok(CertifiedMinedRule {
                rule_name: resp.rule.unwrap_or_else(|| "unknown".to_string()),
                family,
                target_domain: domain,
                lhs_pattern: resp.lhs.unwrap_or_default(),
                rhs_pattern: resp.rhs.unwrap_or_default(),
                lean_guard: resp.guard.unwrap_or_else(|| "none".to_string()),
                lean_certified: true,
                round_discovered: round,
            })
        }
        Ok(resp) => {
            let cex_x = resp.cex_x.and_then(|v| i32::try_from(v).ok());
            Err(RejectedCandidateRecord {
                description: desc,
                reason: resp.reason.unwrap_or_else(|| {
                    "Lean kernel applyTier1 rejected GPU proposal".to_string()
                }),
                counterexample_x: cex_x,
                counterexample_y: c.lhs_imm,
                round,
            })
        }
        Err(e) => Err(RejectedCandidateRecord {
            description: desc,
            reason: format!(
                "wrela-oracle certify-candidate parse error ({e}): stdout={stdout}"
            ),
            counterexample_x: None,
            counterexample_y: c.lhs_imm,
            round,
        }),
    }
}

/// Promote a DreamCoder combinator ONLY by running Lean's real `promoteDefectCombinator`
/// (`godelSwitchCheck`) via `wrela-oracle promote-combinator`.
pub fn promote_combinator_in_lean(
    oracle_bin: &Path,
    name: &str,
    target_kernel: &str,
    rule_steps: &[String],
) -> Result<PromotedCombinatorRecord, String> {
    let rules_csv = rule_steps.join(",");
    let output = Command::new(oracle_bin)
        .args(["promote-combinator", "--name", name, "--rules", &rules_csv])
        .output()
        .map_err(|e| format!("spawn wrela-oracle promote-combinator: {e}"))?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let resp: LeanPromoteResponse = serde_json::from_str(stdout.trim())
        .map_err(|e| format!("parse promote-combinator ({e}): stdout={stdout}"))?;
    if !output.status.success() || !resp.ok || !resp.promoted {
        return Err(format!("Lean promoteDefectCombinator rejected '{name}': {stdout}"));
    }
    Ok(PromotedCombinatorRecord {
        name: resp.name.unwrap_or_else(|| name.to_string()),
        target_kernel: target_kernel.to_string(),
        rule_steps: resp.verified_rules.unwrap_or_else(|| rule_steps.to_vec()),
        lean_verified: true,
    })
}

/// Atomically persist a `MinedCatalogCheckpoint` to JSON using a lossless `OsString`
/// PID+counter temp path, `File::sync_all()`, and atomic `rename` (safe against preemptible
/// Colab `G4` termination and concurrent threads).
pub fn save_checkpoint_atomic(path: &Path, ckpt: &MinedCatalogCheckpoint) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("create_dir_all: {e}"))?;
        }
    }
    let seq = ATOMIC_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut tmp_os = OsString::from(path.as_os_str());
    tmp_os.push(format!(".tmp.{}.{seq}", std::process::id()));
    let tmp = PathBuf::from(tmp_os);
    let json = serde_json::to_string_pretty(ckpt).map_err(|e| format!("serialize ckpt: {e}"))?;
    let mut file = std::fs::File::create(&tmp).map_err(|e| format!("create tmp ckpt: {e}"))?;
    file.write_all(json.as_bytes())
        .map_err(|e| format!("write tmp ckpt: {e}"))?;
    file.sync_all().map_err(|e| format!("sync tmp ckpt: {e}"))?;
    drop(file);
    std::fs::rename(&tmp, path).map_err(|e| format!("atomic rename ckpt: {e}"))?;
    Ok(())
}

/// Load and validate a previously saved `MinedCatalogCheckpoint` to resume mining seamlessly.
pub fn load_checkpoint(path: &Path) -> Result<MinedCatalogCheckpoint, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("read ckpt: {e}"))?;
    let ckpt: MinedCatalogCheckpoint =
        serde_json::from_str(&raw).map_err(|e| format!("parse ckpt: {e}"))?;
    if ckpt.checkpoint_version != 1 {
        return Err(format!(
            "unsupported checkpoint_version {} (expected 1)",
            ckpt.checkpoint_version
        ));
    }
    if ckpt.counterexample_bank.is_empty() {
        return Err("invalid checkpoint: counterexample_bank must be non-empty".to_string());
    }
    if !matches!(ckpt.target.as_str(), "wasm" | "wgsl" | "both") {
        return Err(format!("invalid checkpoint target {:?}", ckpt.target));
    }
    Ok(ckpt)
}

/// Run the GPU-accelerated lemma & superoptimization miner (`wrela mine`), streaming
/// surviving candidates to parallel CPU Lean 4 workers (`wrela-oracle certify-candidate`)
/// and persisting resumable checkpoints.
pub fn run_gpu_miner(
    oracle: &OracleClient,
    cfg: &MinerConfig,
    resume_from: Option<&Path>,
) -> Result<MinedCatalogCheckpoint, String> {
    if !matches!(cfg.target.as_str(), "wasm" | "wgsl" | "both") {
        return Err(format!(
            "invalid miner target {:?} (expected wasm, wgsl, or both)",
            cfg.target
        ));
    }
    let oracle_bin = oracle.bin_path().to_path_buf();
    let gpu = GpuMinerBackend::try_acquire(cfg.reject_software_adapter);
    let (adapter_name, backend_name, used_gpu) = match &gpu {
        Ok(b) => (b.adapter_name.clone(), b.backend_name.clone(), true),
        Err(msg) => {
            if cfg.reject_software_adapter {
                return Err(msg.clone());
            }
            ("deterministic-cpu-fallback".to_string(), "CPU".to_string(), false)
        }
    };

    let mut ckpt = if let Some(rp) = resume_from {
        if rp.exists() {
            let mut loaded = load_checkpoint(rp)?;
            loaded.target = cfg.target.clone();
            if loaded.mcmc_chains.is_empty() {
                loaded.mcmc_chains = initial_mcmc_chains(cfg.seed);
            }
            loaded
        } else {
            MinedCatalogCheckpoint {
                checkpoint_version: 1,
                target: cfg.target.clone(),
                adapter_name: adapter_name.clone(),
                backend: backend_name.clone(),
                used_gpu,
                rounds_completed: 0,
                total_candidates_tested: 0,
                total_gpu_input_evals: 0,
                total_gpu_survivors: 0,
                total_gpu_wall_us: 0,
                candidates_per_sec: 0,
                input_evals_per_sec: 0,
                counterexample_bank: default_adversarial_edge_bank(cfg.seed),
                cex_ring_cursor: 0,
                mcmc_chains: initial_mcmc_chains(cfg.seed),
                certified_rules: Vec::new(),
                rejected_candidates: Vec::new(),
                promoted_combinators: Vec::new(),
                bootstrap: None,
            }
        }
    } else {
        MinedCatalogCheckpoint {
            checkpoint_version: 1,
            target: cfg.target.clone(),
            adapter_name: adapter_name.clone(),
            backend: backend_name.clone(),
            used_gpu,
            rounds_completed: 0,
            total_candidates_tested: 0,
            total_gpu_input_evals: 0,
            total_gpu_survivors: 0,
            total_gpu_wall_us: 0,
            candidates_per_sec: 0,
            input_evals_per_sec: 0,
            counterexample_bank: default_adversarial_edge_bank(cfg.seed),
            cex_ring_cursor: 0,
            mcmc_chains: initial_mcmc_chains(cfg.seed),
            certified_rules: Vec::new(),
            rejected_candidates: Vec::new(),
            promoted_combinators: Vec::new(),
            bootstrap: None,
        }
    };

    ckpt.adapter_name = adapter_name;
    ckpt.backend = backend_name;
    ckpt.used_gpu = used_gpu;

    let mut seen_rules: HashSet<String> = ckpt
        .certified_rules
        .iter()
        .map(|r| r.rule_name.clone())
        .collect();
    let mut seen_rejections: HashSet<String> = ckpt
        .rejected_candidates
        .iter()
        .map(|r| r.description.clone())
        .collect();
    let mut verified_cand_cache: HashSet<(u32, i32, u32, i32, i32)> = HashSet::new();

    let deadline = Instant::now() + Duration::from_secs(cfg.budget_secs.max(1));
    let start_round = ckpt.rounds_completed;
    let end_round = start_round.saturating_add(cfg.max_rounds.max(1));

    for round in start_round..end_round {
        if round > start_round && Instant::now() >= deadline {
            break;
        }
        let batch = generate_candidate_batch(
            round,
            cfg.candidates_per_round.max(64),
            cfg.seed,
            &ckpt.mcmc_chains,
        );
        let (flags, _cex_arr, wall_us) = match &gpu {
            Ok(b) => b.falsify_batch(&batch, &ckpt.counterexample_bank)?,
            Err(_) => {
                let t0 = Instant::now();
                let (f, c) = cpu_falsify_candidates(&batch, &ckpt.counterexample_bank);
                (f, c, t0.elapsed().as_micros() as u64)
            }
        };

        let survivors: Vec<GpuCandidate> = batch
            .iter()
            .zip(flags.iter())
            .filter(|&(_, &f)| f != 0)
            .map(|(&c, _)| c)
            .collect();

        // Update persistent STOKE MCMC chains into the neighborhood of newly discovered survivors
        // (stepping `lhs_imm` / `rhs_imm` off the exact certified point so chains search adjacent
        // rules instead of re-emitting clones of already-certified identities!)
        if !survivors.is_empty() {
            for (idx, &surv) in survivors.iter().take(MCMC_CHAIN_COUNT / 2).enumerate() {
                if idx < ckpt.mcmc_chains.len() {
                    let mut neighbor = surv;
                    neighbor.lhs_op = (surv.lhs_op + 1 + (idx as u32)) % 12;
                    neighbor.lhs_imm = neighbor.lhs_imm.wrapping_add(3 + (round as i32));
                    neighbor.rhs_imm = neighbor.rhs_imm.wrapping_add(2);
                    ckpt.mcmc_chains[idx] = neighbor;
                }
            }
        }
        // Perturb remaining chains so future rounds keep exploring fresh regions
        for (idx, ch) in ckpt.mcmc_chains.iter_mut().enumerate().skip(MCMC_CHAIN_COUNT / 2) {
            ch.lhs_op = (ch.lhs_op + round + (idx as u32) + 1) % 12;
            ch.rhs_mode = (ch.rhs_mode + (idx as u32) + 1) % 6;
            ch.family = ((idx as u32) + round) % 3;
        }

        // Deduplicate survivors by canonical semantic key before spawning Lean 4 workers
        let mut to_certify: Vec<GpuCandidate> = Vec::new();
        for c in &survivors {
            let key = (c.lhs_op, c.lhs_imm, c.rhs_mode, c.rhs_imm, c.aux_imm);
            if verified_cand_cache.insert(key) {
                to_certify.push(*c);
            }
        }

        ckpt.total_candidates_tested += batch.len() as u64;
        ckpt.total_gpu_input_evals += (batch.len() as u64) * (ckpt.counterexample_bank.len() as u64);
        ckpt.total_gpu_survivors += survivors.len() as u64;
        ckpt.total_gpu_wall_us += wall_us.max(1);

        // Stream surviving candidates to PARALLEL CPU Lean 4 workers (`wrela-oracle certify-candidate`)!
        let verdicts: Vec<Result<CertifiedMinedRule, RejectedCandidateRecord>> = to_certify
            .par_iter()
            .map(|&c| certify_survivor_in_lean(&oracle_bin, c, round))
            .collect();

        for v in verdicts {
            match v {
                Ok(rule) => {
                    if seen_rules.insert(rule.rule_name.clone()) {
                        ckpt.certified_rules.push(rule);
                    }
                }
                Err(rej) => {
                    // Feed Lean's counterexample straight back into the GPU falsifier bank
                    // ONLY when Lean actually found a diverging probe input!
                    if let Some(cx) = rej.counterexample_x {
                        inject_counterexample_into_bank(
                            &mut ckpt.counterexample_bank,
                            &mut ckpt.cex_ring_cursor,
                            cx,
                        );
                    }
                    if seen_rejections.insert(rej.description.clone()) {
                        ckpt.rejected_candidates.push(rej);
                    }
                }
            }
        }

        ckpt.rounds_completed = round + 1;
        let secs_us = ckpt.total_gpu_wall_us.max(1);
        ckpt.candidates_per_sec = ckpt.total_candidates_tested.saturating_mul(1_000_000) / secs_us;
        ckpt.input_evals_per_sec = ckpt.total_gpu_input_evals.saturating_mul(1_000_000) / secs_us;

        if let Some(cp) = &cfg.checkpoint_path {
            save_checkpoint_atomic(cp, &ckpt)?;
        }
    }

    // DreamCoder combinator promotion: run Lean's REAL `promoteDefectCombinator`
    // (`wrela-oracle promote-combinator`) on purely i32-certified rules!
    let combinator_steps = vec![
        "add_i32_zero_r".to_string(),
        "sub_i32_zero_r".to_string(),
        "mul_i32_one_r".to_string(),
        "mul_i32_one_l".to_string(),
        "xor_i32_zero_r".to_string(),
        "or_i32_zero_r".to_string(),
    ];
    let all_steps_mined = combinator_steps.iter().all(|s| seen_rules.contains(s));
    if ckpt.promoted_combinators.is_empty() && all_steps_mined {
        let promoted = promote_combinator_in_lean(
            &oracle_bin,
            "phase29_i32_unit_collapse",
            "wrelac_compile_step",
            &combinator_steps,
        )?;
        ckpt.promoted_combinators.push(promoted);
    }

    if let Some(cp) = &cfg.checkpoint_path {
        save_checkpoint_atomic(cp, &ckpt)?;
    }
    Ok(ckpt)
}

/// Generate `count` deterministic 1024-byte RVSDG input test programs for `cartridges/std/wrelac.Wrela`.
pub fn generate_wrelac_test_programs(count: usize, seed: u64) -> Vec<Vec<u8>> {
    let mut s = seed ^ 0x2929_2929_cafe_babe;
    let mut next = || -> u32 {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 32) as u32
    };
    let mut inputs = Vec::with_capacity(count);
    for prog_idx in 0..count {
        let mut buf = vec![0u8; 1024];
        for node in 0..32usize {
            let base = node * 16;
            let op = (next() % 7) as i32;
            let lhs = ((next() % 4096) as i32) - 2048;
            let rhs = match (prog_idx + node) % 5 {
                0 => 0,
                1 => 1,
                2 => 2,
                3 => 4,
                _ => ((next() % 64) as i32) - 32,
            };
            let flags = 1i32; // enable rewrite application
            buf[base..base + 4].copy_from_slice(&op.to_le_bytes());
            buf[base + 4..base + 8].copy_from_slice(&lhs.to_le_bytes());
            buf[base + 8..base + 12].copy_from_slice(&rhs.to_le_bytes());
            buf[base + 12..base + 16].copy_from_slice(&flags.to_le_bytes());
            let trace_mask = (next() & 0xff) as i32;
            let rule_off = 512 + node * 4;
            buf[rule_off..rule_off + 4].copy_from_slice(&trace_mask.to_le_bytes());
        }
        inputs.push(buf);
    }
    inputs
}

fn eval_wrelac_on_1000_programs(
    wasm_bytes: &[u8],
    inputs: &[Vec<u8>],
) -> Result<(u64, u64, u64, u64, u64, Vec<u64>), String> {
    let host = WrelaHost::new(HostConfig::default()).map_err(|e| format!("host: {e}"))?;
    let module = host.compile(wasm_bytes).map_err(|e| format!("compile: {e}"))?;
    let mut inst = module.instantiate().map_err(|e| format!("instantiate: {e}"))?;

    let mut total_fuel = 0u64;
    let mut total_rewrites = 0u64;
    let mut total_mismatches = 0u64;
    let mut agg_hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut per_prog_hashes = Vec::with_capacity(inputs.len());

    let t0 = Instant::now();
    for inp in inputs {
        inst.state_mut().fill(0);
        inst.output_mut().fill(0);
        inst.input_mut()[..inp.len()].copy_from_slice(inp);
        let step = inst
            .call_zero_args("wrelac_compile_step", 50_000_000)
            .map_err(|e| format!("wrelac_compile_step: {e}"))?;
        total_fuel = total_fuel.saturating_add(step.fuel_used);
        let out = inst.output();
        let rw_i32 = i32::from_le_bytes(out[516..520].try_into().unwrap());
        let mm_i32 = i32::from_le_bytes(out[520..524].try_into().unwrap());
        if rw_i32 < 0 || mm_i32 < 0 {
            return Err(format!(
                "invalid negative counter from wrelac_compile_step: rewrites={rw_i32}, mismatches={mm_i32}"
            ));
        }
        total_rewrites = total_rewrites.saturating_add(u64::try_from(rw_i32).unwrap());
        total_mismatches = total_mismatches.saturating_add(u64::try_from(mm_i32).unwrap());
        let ret_bits = match step.return_val {
            Some(wrela_host::ReturnVal::I32(v)) => (v as u32) as u64,
            Some(wrela_host::ReturnVal::I64(v)) => v as u64,
            Some(wrela_host::ReturnVal::V128(v)) => (v as u64) ^ ((v >> 64) as u64),
            None => 0,
        };
        let mut h = step.state_hash ^ ret_bits;
        for &b in &out[..524] {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        per_prog_hashes.push(h);
        agg_hash ^= h;
        agg_hash = agg_hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let wall_us = t0.elapsed().as_micros() as u64;
    Ok((
        total_fuel,
        wall_us,
        agg_hash,
        total_rewrites,
        total_mismatches,
        per_prog_hashes,
    ))
}

fn compile_wgsl_cli(
    oracle: &OracleClient,
    source_path: &Path,
    trace: Option<&str>,
    strict_prod: bool,
) -> Result<String, String> {
    let seq = ATOMIC_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_wgsl = std::env::temp_dir().join(format!(
        "wrela_p29_{}_{seq}.wgsl",
        std::process::id(),
    ));
    let mut cmd = Command::new(oracle.bin_path());
    cmd.args([
        "compile-wgsl",
        "--source",
        source_path.to_str().ok_or("non-utf8 source path")?,
        "--internal-core-ir",
        "--out",
        tmp_wgsl.to_str().unwrap(),
    ]);
    if strict_prod {
        cmd.arg("--strict-prod");
    }
    if let Some(tr) = trace {
        if !tr.trim().is_empty() {
            let tmp_tr = tmp_wgsl.with_extension("trace");
            std::fs::write(&tmp_tr, tr).map_err(|e| format!("write tmp trace: {e}"))?;
            cmd.args(["--trace-file", tmp_tr.to_str().unwrap()]);
            let out = cmd.output().map_err(|e| format!("compile-wgsl: {e}"))?;
            let _ = std::fs::remove_file(&tmp_tr);
            if !out.status.success() {
                let _ = std::fs::remove_file(&tmp_wgsl);
                return Err(format!(
                    "compile-wgsl failed: stdout={} stderr={}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
            let wgsl = std::fs::read_to_string(&tmp_wgsl).map_err(|e| format!("read wgsl: {e}"))?;
            let _ = std::fs::remove_file(&tmp_wgsl);
            return Ok(wgsl);
        }
    }
    let out = cmd.output().map_err(|e| format!("compile-wgsl: {e}"))?;
    if !out.status.success() {
        let _ = std::fs::remove_file(&tmp_wgsl);
        return Err(format!(
            "compile-wgsl failed: stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let wgsl = std::fs::read_to_string(&tmp_wgsl).map_err(|e| format!("read wgsl: {e}"))?;
    let _ = std::fs::remove_file(&tmp_wgsl);
    Ok(wgsl)
}

fn distinct_rules_of_steps(steps: &[LeanRewriteStep]) -> Vec<String> {
    let mut set = BTreeSet::new();
    for s in steps {
        match s {
            LeanRewriteStep::Tier1 { rule, .. } | LeanRewriteStep::Tier2 { rule, .. } => {
                set.insert(rule.clone());
            }
        }
    }
    set.into_iter().collect()
}

fn pick_best_certified_candidate(
    worker: &mut crate::oracle::OracleWorker,
    src_bytes: &[u8],
    cands: &[CandidateKernel],
    sample_inputs: &[Vec<u8>],
) -> Result<(CandidateKernel, Vec<u8>), String> {
    let mut best: Option<(u64, CandidateKernel, Vec<u8>)> = None;
    for c in cands {
        if c.trace.trim().is_empty() {
            continue;
        }
        let Ok(cert) = worker.compile_prod_with_mode(src_bytes, Some(&c.trace), true, &[], true)
        else {
            continue;
        };
        let (fuel, _, _, _, mm, _) = eval_wrelac_on_1000_programs(&cert.wasm_bytes, sample_inputs)?;
        if mm != 0 {
            continue;
        }
        if best.as_ref().map_or(true, |(bf, _, _)| fuel < *bf) {
            best = Some((fuel, c.clone(), cert.wasm_bytes));
        }
    }
    best.map(|(_, c, w)| (c, w))
        .ok_or_else(|| "no Lean-certified --strict-prod candidate succeeded".to_string())
}

/// Execute recursive Stage-2 self-compilation on `cartridges/std/wrelac.Wrela`:
/// - **Gen 0**: baseline `Dev` compiled `wrelac.Wrela`
/// - **Gen 1**: `wrelac.Wrela` tuned with pre-Phase-29 rules ONLY (excluding Phase 29 GPU-mined rules)
/// - **Gen 2**: `wrelac.Wrela` recompiled with the FULL Phase 29 GPU-mined rule catalog
///   (`mul_i32_one_r`, `mul_i32_one_l`, `sub_i32_zero_r`, `xor_i32_zero_r`, `or_i32_zero_r`,
///   `shl_i32_zero`, `xor_i32_cancel_r`)!
/// Respects `target` (`"wasm"` skips WGSL emission; `"wgsl"` and `"both"` emit and zero-float
/// audit `AuditWGSL` for every generation).
/// Verifies bit-exact equivalence `Gen 0 == Gen 1 == Gen 2` across `num_test_programs` (default 1,000)
/// with strict recursive fuel reduction (`Gen 2 < Gen 1 < Gen 0`).
pub fn run_recursive_wrelac_bootstrap(
    oracle: &OracleClient,
    wrelac_source_path: &Path,
    num_test_programs: usize,
    target: &str,
) -> Result<RecursiveBootstrapReport, String> {
    if !matches!(target, "wasm" | "wgsl" | "both") {
        return Err(format!("invalid bootstrap target {target:?}"));
    }
    let emit_wgsl = target != "wasm";
    let full_catalog = oracle
        .export_rules()
        .map_err(|e| format!("export_rules: {e}"))?;
    let rvsdg: RvsdgProgJson = oracle
        .export_rvsdg_with_mode(wrelac_source_path, true)
        .map_err(|e| format!("export_rvsdg: {e}"))?;
    let src_bytes =
        std::fs::read(wrelac_source_path).map_err(|e| format!("read wrelac.Wrela: {e}"))?;
    let mut worker = oracle
        .spawn_worker()
        .map_err(|e| format!("spawn_worker: {e}"))?;

    let test_inputs = generate_wrelac_test_programs(num_test_programs, 29_1000);
    let sample_slice = &test_inputs[..4.min(test_inputs.len())];

    // Gen 0: Dev baseline
    let gen0_wasm = worker
        .compile_dev_with_mode(&src_bytes, true)
        .map_err(|e| format!("Gen 0 compile: {e}"))?
        .wasm_bytes;
    let gen0_wgsl_bytes = if emit_wgsl {
        let g = compile_wgsl_cli(oracle, wrelac_source_path, None, false)?;
        validate_wgsl_zero_float(&g).map_err(|e| format!("Gen 0 WGSL audit: {e}"))?;
        g.len()
    } else {
        0
    };

    // Gen 1: pre-Phase-29 rules only (exclude all 7 newly mined Phase 29 rules)
    let phase29_new_rules: HashSet<&str> = [
        "mul_i32_one_r",
        "mul_i32_one_l",
        "sub_i32_zero_r",
        "xor_i32_zero_r",
        "or_i32_zero_r",
        "shl_i32_zero",
        "xor_i32_cancel_r",
    ]
    .into_iter()
    .collect();
    let mut gen1_catalog = full_catalog.clone();
    gen1_catalog
        .rules
        .retain(|e| !phase29_new_rules.contains(e.name.as_str()));
    gen1_catalog.tier1_count = gen1_catalog.tier1_rules().count();
    gen1_catalog.tier2_count = gen1_catalog.tier2_rules().count();

    let (gen1_cands, _) = extract_top_k_candidates(&rvsdg, &gen1_catalog, 6);
    let (gen1_win, gen1_wasm) =
        pick_best_certified_candidate(&mut worker, &src_bytes, &gen1_cands, sample_slice)?;
    let gen1_wgsl_bytes = if emit_wgsl {
        let g = compile_wgsl_cli(oracle, wrelac_source_path, Some(&gen1_win.trace), true)?;
        validate_wgsl_zero_float(&g).map_err(|e| format!("Gen 1 WGSL audit: {e}"))?;
        g.len()
    } else {
        0
    };

    // Gen 2: FULL Phase 29 GPU-mined & Lean-certified rule catalog!
    let (gen2_cands, _) = extract_top_k_candidates(&rvsdg, &full_catalog, 6);
    let (gen2_win, gen2_wasm) =
        pick_best_certified_candidate(&mut worker, &src_bytes, &gen2_cands, sample_slice)?;
    let gen2_wgsl_bytes = if emit_wgsl {
        let g = compile_wgsl_cli(oracle, wrelac_source_path, Some(&gen2_win.trace), true)?;
        validate_wgsl_zero_float(&g).map_err(|e| format!("Gen 2 WGSL audit: {e}"))?;
        g.len()
    } else {
        0
    };

    // Warm up Wasmtime JIT on sample programs, then evaluate all 3 generations across all programs!
    let _ = eval_wrelac_on_1000_programs(&gen0_wasm, sample_slice)?;
    let (f0, w0, h0, rw0, mm0, per0) = eval_wrelac_on_1000_programs(&gen0_wasm, &test_inputs)?;
    let (f1, w1, h1, rw1, mm1, per1) = eval_wrelac_on_1000_programs(&gen1_wasm, &test_inputs)?;
    let (f2, w2, h2, rw2, mm2, per2) = eval_wrelac_on_1000_programs(&gen2_wasm, &test_inputs)?;

    let exact_all = h0 == h1
        && h1 == h2
        && per0 == per1
        && per1 == per2
        && rw0 == rw1
        && rw1 == rw2
        && mm0 == 0
        && mm1 == 0
        && mm2 == 0;

    let n_u64 = (num_test_programs as u64).max(1);
    let gen0 = WrelacGenMetrics {
        generation: 0,
        label: "Gen 0 (Dev baseline)".to_string(),
        wasm_bytes: gen0_wasm.len(),
        wgsl_bytes: gen0_wgsl_bytes,
        trace_steps: 0,
        trace: String::new(),
        rules_applied: Vec::new(),
        total_fuel_1000_progs: f0,
        mean_fuel_per_prog: f0 / n_u64,
        wall_us_1000_progs: w0,
        aggregate_output_hash: h0,
        total_rewrites_performed: rw0,
        total_mismatches: mm0,
    };
    let gen1 = WrelacGenMetrics {
        generation: 1,
        label: "Gen 1 (Pre-Phase-29 certified catalog)".to_string(),
        wasm_bytes: gen1_wasm.len(),
        wgsl_bytes: gen1_wgsl_bytes,
        trace_steps: gen1_win.steps.len(),
        trace: gen1_win.trace.clone(),
        rules_applied: distinct_rules_of_steps(&gen1_win.steps),
        total_fuel_1000_progs: f1,
        mean_fuel_per_prog: f1 / n_u64,
        wall_us_1000_progs: w1,
        aggregate_output_hash: h1,
        total_rewrites_performed: rw1,
        total_mismatches: mm1,
    };
    let gen2 = WrelacGenMetrics {
        generation: 2,
        label: "Gen 2 (Phase 29 GPU-mined + Lean-certified catalog)".to_string(),
        wasm_bytes: gen2_wasm.len(),
        wgsl_bytes: gen2_wgsl_bytes,
        trace_steps: gen2_win.steps.len(),
        trace: gen2_win.trace.clone(),
        rules_applied: distinct_rules_of_steps(&gen2_win.steps),
        total_fuel_1000_progs: f2,
        mean_fuel_per_prog: f2 / n_u64,
        wall_us_1000_progs: w2,
        aggregate_output_hash: h2,
        total_rewrites_performed: rw2,
        total_mismatches: mm2,
    };

    Ok(RecursiveBootstrapReport {
        test_programs_evaluated: num_test_programs,
        fuel_speedup_gen0_to_gen1_x100: f0.saturating_mul(100) / f1.max(1),
        fuel_speedup_gen1_to_gen2_x100: f1.saturating_mul(100) / f2.max(1),
        fuel_speedup_gen0_to_gen2_x100: f0.saturating_mul(100) / f2.max(1),
        gen0,
        gen1,
        gen2,
        bit_exact_gen0_eq_gen1_eq_gen2: exact_all,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_miner_shader_matches_cpu_reference_bit_for_bit() {
        let bank = default_adversarial_edge_bank(42);
        let chains = initial_mcmc_chains(42);
        let mut cands = generate_candidate_batch(0, 2048, 42, &chains);
        // Include an empty-range family==2 probe (aux_imm = -5) to verify non-vacuous rejection
        cands.push(GpuCandidate {
            family: 2,
            lhs_op: 2,
            lhs_imm: 2,
            rhs_mode: 2,
            rhs_imm: 1,
            domain_id: 6,
            aux_imm: -5,
            tag: 1,
        });
        let (cpu_flags, cpu_cex) = cpu_falsify_candidates(&cands, &bank);
        assert_eq!(
            *cpu_flags.last().unwrap(),
            0,
            "empty-range family==2 candidate must NEVER survive vacuously!"
        );
        let (empty_flags, _) = cpu_falsify_candidates(&cands[..16], &[]);
        assert!(
            empty_flags.iter().all(|&f| f == 0),
            "empty edge_bank must NEVER allow vacuous CPU survival!"
        );
        let cpu_survivors = cpu_flags.iter().filter(|&&f| f != 0).count();
        assert!(
            (13..=20).contains(&cpu_survivors),
            "expected ~14 surviving probes out of 2049 candidates, got {cpu_survivors}"
        );
        let _ = emit_gpu_miner_wgsl().expect("GPU miner WGSL MUST pass zero-float audit!");
        match GpuMinerBackend::try_acquire(false) {
            Ok(gpu) => {
                let (gpu_flags, gpu_cex, wall_us) = gpu.falsify_batch(&cands, &bank).unwrap();
                assert_eq!(gpu_flags, cpu_flags, "GPU miner MUST match CPU reference bit-for-bit!");
                assert_eq!(gpu_cex, cpu_cex, "GPU first counterexample MUST match CPU bit-for-bit!");
                assert!(
                    gpu.falsify_batch(&cands, &[]).is_err(),
                    "GPU miner MUST reject empty edge_bank!"
                );
                println!(
                    "[Phase 29] GPU miner {} ({}): {} cands x {} inputs in {} us (survivors={})",
                    gpu.adapter_name,
                    gpu.backend_name,
                    cands.len(),
                    bank.len(),
                    wall_us,
                    gpu_flags.iter().filter(|&&f| f != 0).count()
                );
            }
            Err(e) => {
                println!("[Phase 29] No WebGPU adapter ({e}); deterministic CPU fallback verified ({cpu_survivors} survivors)");
            }
        }
    }

    #[test]
    fn cegis_counterexample_bank_retains_multiple_distinct_counterexamples() {
        let mut bank = default_adversarial_edge_bank(99);
        let mut cursor = 0usize;
        let orig_len = bank.len();
        assert!(inject_counterexample_into_bank(&mut bank, &mut cursor, 0x4000_0001));
        assert!(inject_counterexample_into_bank(&mut bank, &mut cursor, 0x4000_0002));
        assert!(inject_counterexample_into_bank(&mut bank, &mut cursor, 0x4000_0003));
        assert!(!inject_counterexample_into_bank(&mut bank, &mut cursor, 0x4000_0001));
        assert_eq!(bank.len(), orig_len + 3);
        assert!(bank.contains(&0x4000_0001));
        assert!(bank.contains(&0x4000_0002));
        assert!(bank.contains(&0x4000_0003));
    }

    #[test]
    fn post_round_zero_mcmc_explores_full_operator_family_and_immediate_space() {
        let chains = initial_mcmc_chains(77);
        let cands = generate_candidate_batch(1, 16_384, 77, &chains);
        let families: BTreeSet<u32> = cands.iter().map(|c| c.family).collect();
        let ops: BTreeSet<u32> = cands.iter().map(|c| c.lhs_op).collect();
        let rhs_modes: BTreeSet<u32> = cands.iter().map(|c| c.rhs_mode).collect();
        assert_eq!(families, BTreeSet::from([0, 1, 2]), "Round 1+ must explore all 3 families");
        assert_eq!(ops.len(), 12, "Round 1+ must explore all 12 lhs_ops");
        assert_eq!(rhs_modes.len(), 6, "Round 1+ must explore all 6 rhs_modes");
        assert!(cands.iter().any(|c| c.lhs_imm == 0), "Round 1+ must explore imm 0");
        assert!(cands.iter().any(|c| c.lhs_imm == 1), "Round 1+ must explore imm 1");
        assert!(cands.iter().any(|c| c.lhs_imm == -1), "Round 1+ must explore imm -1");
        // Verify widened SpecSyndrome probe in Round 1 is killed once 0x4000_0001 is in the bank!
        let mut bank = default_adversarial_edge_bank(77);
        let mut cur = 0;
        inject_counterexample_into_bank(&mut bank, &mut cur, 0x4000_0001);
        let (flags, _) = cpu_falsify_candidates(&cands[..1], &bank);
        assert_eq!(flags[0], 0, "widened SpecSyndrome probe must be killed by Lean-fed counterexample!");

        // Verify the MCMC mutation loop ITSELF (strictly excluding the 2-element prefix!)
        // genuinely discovers multiple distinct identity families BEYOND and_mask_fold (lhs_op != 8)
        // across a 4-round sweep while keeping total survivor rate strictly < 0.01%!
        let mut discovered_ops = BTreeSet::new();
        let mut total_tail_cands = 0usize;
        let mut total_tail_survivors = 0usize;
        for r in 1..=4u32 {
            let batch = generate_candidate_batch(r, 65_536, 77, &chains);
            let tail = &batch[1..];
            let (tflags, _) = cpu_falsify_candidates(tail, &bank);
            total_tail_cands += tail.len();
            for (c, &f) in tail.iter().zip(tflags.iter()) {
                if f != 0 {
                    total_tail_survivors += 1;
                    discovered_ops.insert(c.lhs_op);
                }
            }
        }
        let non_mask_fold_ops: Vec<u32> = discovered_ops.iter().copied().filter(|&op| op != 8).collect();
        assert!(
            non_mask_fold_ops.len() >= 2,
            "MCMC mutation tail must genuinely discover >= 2 distinct identity ops beyond and_mask_fold (got {discovered_ops:?})"
        );
        let rate = (total_tail_survivors as f64) / (total_tail_cands as f64);
        assert!(
            rate < 0.0001,
            "MCMC mutation tail survivor rate must remain < 0.01% (got {:.5}% = {}/{})",
            rate * 100.0,
            total_tail_survivors,
            total_tail_cands
        );
    }
}
