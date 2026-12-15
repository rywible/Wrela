//! Phase 12 Frontier Proof-Carrying Superoptimization & Offline Solvers:
//! 1. **Black-White Pebble-Game Optimal Register & Rematerialization Scheduler**:
//!    Exact BFS shortest-schedule solver under hard peak register budget `R`,
//!    supporting rematerialization, paired with `check_pebble_schedule` /
//!    `exec_pebble_schedule` mirroring `WrelaSpec.FrontierSuperopt`.
//! 2. **Ramanujan Expander Generator & Exact Rational `L D L^T` Spectral-Gap
//!    Certificate Synthesizer**:
//!    Constructs explicit `d`-regular circulant expanders (`C_8(1, 2)`) and
//!    synthesizes exact integer `(scale, all_ones_coeff, sos_diag, sos_cols)`
//!    certificates via `factor_psd_ldlt_rational` from `frontier_geom`.
//! 3. **STOKE-Style Stochastic MCMC Certified Superoptimizer**:
//!    Operates strictly on Lean-exported `RvsdgProgJson` + `RuleCatalog`
//!    (100% syntax-blind on `.Wrela` source!), proposing valid certified Tier 1
//!    RVSDG rewrites via deterministic SplitMix64 Metropolis–Hastings annealing
//!    scored by `TargetArchModel`, emitting `CandidateKernel` traces for Lean
//!    `CompileProd` proof certification and Wasmtime SIMD128 execution.
//! 4. **Canonical 128-Byte Phase 12 ROM Generator (`build_phase12_rom_bytes`)**.

use crate::bench::CpuTarget;
use crate::cost::{analyze_expr_metrics, AnalyticalMetrics, TargetArchModel};
use crate::egraph::CandidateKernel;
use crate::frontier_geom::{factor_psd_ldlt_rational, Rat};
use crate::rvsdg::{
    render_trace, LeanRewriteStep, RuleCatalog, RvsdgExprJson, RvsdgProgJson, RvsdgRegionJson,
};
use std::collections::{HashMap, HashSet, VecDeque};

// ============================================================================
// 1. Black-White Pebble-Game Register & Rematerialization Scheduler
// ============================================================================

/// Expression DAG operation mirroring `WrelaSpec.PebbleDagOp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PebbleDagOp {
    Input(usize),
    Const(i64),
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
}

/// Register-machine pebble step mirroring `WrelaSpec.PebbleStep`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PebbleStep {
    Compute { node: usize, reg: usize },
    Clear { reg: usize },
}

pub fn dag_acyclic(dag: &[PebbleDagOp]) -> bool {
    for (idx, &op) in dag.iter().enumerate() {
        let ok = match op {
            PebbleDagOp::Input(_) | PebbleDagOp::Const(_) => true,
            PebbleDagOp::Add(a, b) | PebbleDagOp::Sub(a, b) | PebbleDagOp::Mul(a, b) => {
                a < idx && b < idx
            }
        };
        if !ok {
            return false;
        }
    }
    true
}

/// Reference `O(|V|)` bottom-up DAG evaluator mirroring `WrelaSpec.evalDagMemo`.
pub fn eval_dag_memo(dag: &[PebbleDagOp], inp: &[i64]) -> Vec<i64> {
    let mut vals = Vec::with_capacity(dag.len());
    for &op in dag {
        let v = match op {
            PebbleDagOp::Input(i) => inp.get(i).copied().unwrap_or(0),
            PebbleDagOp::Const(c) => c,
            PebbleDagOp::Add(a, b) => {
                vals.get(a).copied().unwrap_or(0) + vals.get(b).copied().unwrap_or(0)
            }
            PebbleDagOp::Sub(a, b) => {
                vals.get(a).copied().unwrap_or(0) - vals.get(b).copied().unwrap_or(0)
            }
            PebbleDagOp::Mul(a, b) => {
                vals.get(a).copied().unwrap_or(0) * vals.get(b).copied().unwrap_or(0)
            }
        };
        vals.push(v);
    }
    vals
}

fn op_inputs_ready(live: &[Option<usize>], op: PebbleDagOp) -> bool {
    match op {
        PebbleDagOp::Input(_) | PebbleDagOp::Const(_) => true,
        PebbleDagOp::Add(a, b) | PebbleDagOp::Sub(a, b) | PebbleDagOp::Mul(a, b) => {
            live.contains(&Some(a)) && live.contains(&Some(b))
        }
    }
}

/// Mirror of `WrelaSpec.checkPebbleSchedule`.
pub fn check_pebble_schedule(
    dag: &[PebbleDagOp],
    sched: &[PebbleStep],
    max_regs: usize,
    root: usize,
) -> bool {
    if !dag_acyclic(dag) || root >= dag.len() {
        return false;
    }
    let mut live: Vec<Option<usize>> = vec![None; max_regs];
    for &step in sched {
        match step {
            PebbleStep::Clear { reg } => {
                if reg >= max_regs {
                    return false;
                }
                live[reg] = None;
            }
            PebbleStep::Compute { node, reg } => {
                if reg >= max_regs || node >= dag.len() {
                    return false;
                }
                if !op_inputs_ready(&live, dag[node]) {
                    return false;
                }
                live[reg] = Some(node);
            }
        }
    }
    live.contains(&Some(root))
}

/// Mirror of `WrelaSpec.execPebbleSchedule` (reads strictly from the `R` live registers).
pub fn exec_pebble_schedule(
    dag: &[PebbleDagOp],
    inp: &[i64],
    sched: &[PebbleStep],
    max_regs: usize,
    root: usize,
) -> i64 {
    let mut live: Vec<Option<usize>> = vec![None; max_regs];
    let mut regs: Vec<i64> = vec![0; max_regs];
    for &step in sched {
        match step {
            PebbleStep::Clear { reg } => {
                if reg < max_regs {
                    live[reg] = None;
                }
            }
            PebbleStep::Compute { node, reg } => {
                if reg < max_regs && node < dag.len() {
                    let v = match dag[node] {
                        PebbleDagOp::Input(i) => inp.get(i).copied().unwrap_or(0),
                        PebbleDagOp::Const(c) => c,
                        PebbleDagOp::Add(a, b) => {
                            let ra = live.iter().position(|&x| x == Some(a)).unwrap_or(0);
                            let rb = live.iter().position(|&x| x == Some(b)).unwrap_or(0);
                            regs[ra] + regs[rb]
                        }
                        PebbleDagOp::Sub(a, b) => {
                            let ra = live.iter().position(|&x| x == Some(a)).unwrap_or(0);
                            let rb = live.iter().position(|&x| x == Some(b)).unwrap_or(0);
                            regs[ra] - regs[rb]
                        }
                        PebbleDagOp::Mul(a, b) => {
                            let ra = live.iter().position(|&x| x == Some(a)).unwrap_or(0);
                            let rb = live.iter().position(|&x| x == Some(b)).unwrap_or(0);
                            regs[ra] * regs[rb]
                        }
                    };
                    live[reg] = Some(node);
                    regs[reg] = v;
                }
            }
        }
    }
    live.iter()
        .position(|&x| x == Some(root))
        .map(|r| regs[r])
        .unwrap_or(0)
}

/// Exact BFS shortest-schedule Black-White pebble-game synthesizer under hard
/// peak register budget `max_regs`. Automatically discovers rematerialization
/// schedules whenever `max_regs` is smaller than the non-rematerializing pebble number.
pub fn synthesize_pebble_schedule(
    dag: &[PebbleDagOp],
    max_regs: usize,
    root: usize,
    max_states: usize,
) -> Option<Vec<PebbleStep>> {
    if !dag_acyclic(dag) || root >= dag.len() || max_regs == 0 {
        return None;
    }
    let init: Vec<Option<usize>> = vec![None; max_regs];
    let mut visited: HashSet<Vec<Option<usize>>> = HashSet::new();
    let mut parent: HashMap<Vec<Option<usize>>, (Vec<Option<usize>>, PebbleStep)> = HashMap::new();
    let mut queue: VecDeque<Vec<Option<usize>>> = VecDeque::new();
    visited.insert(init.clone());
    queue.push_back(init.clone());

    while let Some(state) = queue.pop_front() {
        if state.contains(&Some(root)) {
            let mut rev = Vec::new();
            let mut cur = state;
            while cur != init {
                let (prev, step) = parent.get(&cur).unwrap().clone();
                rev.push(step);
                cur = prev;
            }
            rev.reverse();
            return Some(rev);
        }
        if visited.len() >= max_states {
            break;
        }
        // Only compute nodes not already pebbled whose operands are currently pebbled.
        for (node, &op) in dag.iter().enumerate() {
            if state.contains(&Some(node)) || !op_inputs_ready(&state, op) {
                continue;
            }
            // Prefer filling the first empty register to avoid symmetric permutations;
            // if all registers are occupied, try overwriting each register (rematerialization!).
            if let Some(empty_r) = state.iter().position(|x| x.is_none()) {
                let mut next = state.clone();
                next[empty_r] = Some(node);
                if visited.insert(next.clone()) {
                    parent.insert(
                        next.clone(),
                        (
                            state.clone(),
                            PebbleStep::Compute {
                                node,
                                reg: empty_r,
                            },
                        ),
                    );
                    queue.push_back(next);
                }
            } else {
                for reg in 0..max_regs {
                    let mut next = state.clone();
                    next[reg] = Some(node);
                    if visited.insert(next.clone()) {
                        parent.insert(
                            next.clone(),
                            (state.clone(), PebbleStep::Compute { node, reg }),
                        );
                        queue.push_back(next);
                    }
                }
            }
        }
    }
    None
}

// ============================================================================
// 2. Ramanujan Expander Generator & Exact Rational `L D L^T` Cert Synthesizer
// ============================================================================

/// Exact integer Ramanujan expander spectral-gap certificate matching
/// `WrelaSpec.RamanujanSpecCert`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RamanujanSpecCert {
    pub n: usize,
    pub degree: usize,
    pub scale: i64,
    pub bound_sq: i64,
    pub all_ones_coeff: i64,
    pub adj: Vec<Vec<i64>>,
    pub sos_diag: Vec<i64>,
    pub sos_cols: Vec<Vec<i64>>,
}

impl RamanujanSpecCert {
    /// Mirror of `WrelaSpec.checkRamanujanCert`.
    pub fn check(&self) -> bool {
        let n = self.n;
        if n == 0 || self.degree < 1 || self.scale <= 0 {
            return false;
        }
        if self.bound_sq > 4 * ((self.degree as i64) - 1) {
            return false;
        }
        if self.adj.len() != n {
            return false;
        }
        for row in &self.adj {
            if row.len() != n
                || row.iter().any(|&x| x != 0 && x != 1)
                || row.iter().sum::<i64>() != self.degree as i64
            {
                return false;
            }
        }
        for i in 0..n {
            for j in 0..n {
                if self.adj[i][j] != self.adj[j][i] {
                    return false;
                }
            }
        }
        if self.sos_diag.len() != self.sos_cols.len()
            || self.sos_diag.iter().any(|&d| d < 0)
            || self.sos_cols.iter().any(|c| c.len() != n)
        {
            return false;
        }
        for i in 0..n {
            for j in 0..n {
                let ata: i128 = (0..n)
                    .map(|k| (self.adj[k][i] as i128) * (self.adj[k][j] as i128))
                    .sum();
                let diag = if i == j { self.bound_sq as i128 } else { 0 };
                let lhs = (self.scale as i128) * (diag - ata) + (self.all_ones_coeff as i128);
                let rhs: i128 = self
                    .sos_diag
                    .iter()
                    .zip(self.sos_cols.iter())
                    .map(|(&d, col)| (d as i128) * (col[i] as i128) * (col[j] as i128))
                    .sum();
                if lhs != rhs {
                    return false;
                }
            }
        }
        true
    }
}

/// Build an undirected symmetric circulant adjacency matrix on `n` vertices with
/// generator offsets `gens` (adding both `+g mod n` and `-g mod n`).
pub fn build_circulant_adj(n: usize, gens: &[usize]) -> Vec<Vec<i64>> {
    let mut adj = vec![vec![0i64; n]; n];
    for i in 0..n {
        for &g in gens {
            let g_mod = g % n;
            adj[i][(i + g_mod) % n] = 1;
            adj[i][(i + n - g_mod) % n] = 1;
        }
    }
    adj
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn lcm_u128(a: u128, b: u128) -> u128 {
    if a == 0 || b == 0 {
        0
    } else {
        (a / gcd_u128(a, b)) * b
    }
}

/// Synthesize an exact integer Ramanujan spectral-gap `L D L^T` certificate for
/// a `d`-regular adjacency matrix `adj` and target squared spectral bound `bound_sq`
/// (with `bound_sq ≤ 4(d - 1)`), using exact rational pivoted `L D L^T` factorization.
///
/// Automatically chooses an integer `c_j` shifting the trivial all-ones eigenvalue
/// `d^2` (`bound_sq - d^2 + n * c_j > 0`) and returns `None` if `bound_sq` is smaller
/// than the true squared second eigenvalue `λ_2^2` (since the matrix is not PSD!).
pub fn synthesize_ramanujan_ldlt_cert(
    adj: &[Vec<i64>],
    degree: usize,
    bound_sq: i64,
) -> Option<RamanujanSpecCert> {
    let n = adj.len();
    if n == 0
        || degree < 1
        || bound_sq > 4 * ((degree as i64) - 1)
        || adj.iter().any(|row| row.len() != n)
    {
        return None;
    }
    // Choose smallest integer `c_j >= 0` making `bound_sq - d^2 + n * c_j > 0`.
    let d_sq = (degree as i64) * (degree as i64);
    let deficit = d_sq - bound_sq;
    let c_j: i64 = if deficit < 0 {
        0
    } else {
        (deficit / (n as i64)) + 1
    };

    // Build exact rational matrix `M = bound_sq * I - A^T A + c_j * J`.
    let mut mat = vec![vec![Rat::zero(); n]; n];
    for i in 0..n {
        for j in 0..n {
            let ata: i64 = (0..n).map(|k| adj[k][i] * adj[k][j]).sum();
            let diag = if i == j { bound_sq } else { 0 };
            mat[i][j] = Rat::from_int((diag - ata + c_j) as i128);
        }
    }

    let (diag_rats, col_rats) = factor_psd_ldlt_rational(&mat)?;

    // Clear column denominators, then clear scaled diagonal denominators.
    let mut int_cols: Vec<Vec<i64>> = Vec::with_capacity(col_rats.len());
    let mut scaled_diags: Vec<Rat> = Vec::with_capacity(diag_rats.len());
    for (dr, col) in diag_rats.iter().zip(col_rats.iter()) {
        let mut col_lcm: u128 = 1;
        for r in col {
            col_lcm = lcm_u128(col_lcm, r.den as u128);
        }
        let mut ic = Vec::with_capacity(n);
        for r in col {
            let v = r.num * (col_lcm as i128 / r.den);
            ic.push(i64::try_from(v).ok()?);
        }
        int_cols.push(ic);
        let sq = (col_lcm as i128) * (col_lcm as i128);
        scaled_diags.push(*dr / Rat::from_int(sq));
    }

    let mut scale_u128: u128 = 1;
    for sd in &scaled_diags {
        scale_u128 = lcm_u128(scale_u128, sd.den as u128);
    }
    let mut int_diags: Vec<i128> = Vec::with_capacity(scaled_diags.len());
    for sd in &scaled_diags {
        int_diags.push(sd.num * (scale_u128 as i128 / sd.den));
    }

    let mut g_all = scale_u128;
    for &d in &int_diags {
        g_all = gcd_u128(g_all, d.unsigned_abs());
    }
    let scale = i64::try_from(scale_u128 / g_all).ok()?;
    let sos_diag: Vec<i64> = int_diags
        .into_iter()
        .map(|d| i64::try_from(d / (g_all as i128)).ok())
        .collect::<Option<Vec<_>>>()?;
    let all_ones_coeff = scale.checked_mul(c_j)?;

    let cert = RamanujanSpecCert {
        n,
        degree,
        scale,
        bound_sq,
        all_ones_coeff,
        adj: adj.to_vec(),
        sos_diag,
        sos_cols: int_cols,
    };
    if cert.check() {
        Some(cert)
    } else {
        None
    }
}

// ============================================================================
// 3. STOKE-Style Stochastic MCMC Certified Superoptimizer
// ============================================================================

/// Configuration for the deterministic STOKE-style Metropolis–Hastings
/// stochastic RVSDG superoptimizer.
#[derive(Debug, Clone)]
pub struct StokeConfig {
    pub target: CpuTarget,
    pub iterations: usize,
    pub seed: u64,
    pub initial_temp: f64,
    pub cooling_rate: f64,
    pub max_candidates: usize,
    pub max_trace_len: usize,
}

impl Default for StokeConfig {
    fn default() -> Self {
        Self {
            target: CpuTarget::AppleM4,
            iterations: 256,
            seed: 0x570c_cafe_1212_0001,
            initial_temp: 25.0,
            cooling_rate: 0.985,
            max_candidates: 8,
            max_trace_len: 48,
        }
    }
}

#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn next_unit_f64(state: &mut u64) -> f64 {
    let bits = splitmix64_next(state) >> 11;
    (bits as f64) * (1.0 / ((1u64 << 53) as f64))
}

fn analyze_region_metrics(r: &RvsdgRegionJson, out: &mut AnalyticalMetrics) {
    let add_expr = |e: &RvsdgExprJson, out: &mut AnalyticalMetrics| {
        let m = analyze_expr_metrics(e);
        out.inst_count += m.inst_count;
        out.mem_ops += m.mem_ops;
        out.est_v128_regs = out.est_v128_regs.max(m.est_v128_regs);
    };
    match r {
        RvsdgRegionJson::Noop | RvsdgRegionJson::Brk => {}
        RvsdgRegionJson::Seq { a, b } => {
            analyze_region_metrics(a, out);
            analyze_region_metrics(b, out);
        }
        RvsdgRegionJson::Assign { e, .. } | RvsdgRegionJson::Ret { e } => add_expr(e, out),
        RvsdgRegionJson::Store { idx, e, .. } => {
            add_expr(idx, out);
            add_expr(e, out);
            out.mem_ops += 1;
        }
        RvsdgRegionJson::Call { args, .. } | RvsdgRegionJson::AssignComptime { args, .. } => {
            for a in args {
                add_expr(a, out);
            }
            out.inst_count += 3;
        }
        RvsdgRegionJson::ComptimeFor { b, .. } => analyze_region_metrics(b, out),
        RvsdgRegionJson::BakeLut { vs, .. } => {
            for v in vs {
                add_expr(v, out);
            }
        }
        RvsdgRegionJson::Gamma { c, t, e } => {
            add_expr(c, out);
            out.ctrl_nodes += 1;
            analyze_region_metrics(t, out);
            analyze_region_metrics(e, out);
        }
        RvsdgRegionJson::Theta { c, b } => {
            add_expr(c, out);
            out.ctrl_nodes += 2;
            analyze_region_metrics(b, out);
        }
        RvsdgRegionJson::Switch { sc, arms, d } => {
            add_expr(sc, out);
            out.ctrl_nodes += 1;
            for arm in arms {
                analyze_region_metrics(&arm.b, out);
            }
            analyze_region_metrics(d, out);
        }
        RvsdgRegionJson::CatchBreak { b, ob } => {
            out.ctrl_nodes += 1;
            analyze_region_metrics(b, out);
            analyze_region_metrics(ob, out);
        }
    }
}

pub fn analyze_prog_metrics(prog: &RvsdgProgJson) -> AnalyticalMetrics {
    let mut m = AnalyticalMetrics::default();
    for f in &prog.fns {
        analyze_region_metrics(&f.body, &mut m);
    }
    m
}

/// One candidate local Tier 1 rewrite move proposed by the STOKE MCMC chain.
#[derive(Clone)]
struct LocalMove {
    step: LeanRewriteStep,
    /// Negative means cost-reducing priority (e.g. `magic_div_const`, `swizzle_xor_fuse`, `xor_self`).
    is_reducing: bool,
}

fn is_masked_u15_i32(e: &RvsdgExprJson) -> bool {
    match e {
        RvsdgExprJson::Binop { ty, op, b, .. } if ty == "i32" && op == "band" => {
            if let RvsdgExprJson::Lit { ty: lt, v } = b.as_ref() {
                if lt == "i32" {
                    if let Ok(m) = v.parse::<u128>() {
                        return m <= 32767;
                    }
                }
            }
            false
        }
        _ => false,
    }
}

/// Mirror of Lean's `WrelaSpec.isMaskedI32Expr`: ensures STOKE MCMC only proposes
/// `*_i32_*` identity moves that Lean's `applyTier1` will accept.
fn is_masked_i32_expr_json(e: &RvsdgExprJson) -> bool {
    match e {
        RvsdgExprJson::Lit { ty, v } if ty == "i32" => {
            v.parse::<u128>().map_or(false, |n| n <= u32::MAX as u128)
        }
        RvsdgExprJson::Cast { ty, .. } if ty == "i32" => true,
        RvsdgExprJson::Binop { ty, op, .. } if ty == "i32" => matches!(
            op.as_str(),
            "band" | "bor" | "bxor" | "shl" | "add" | "sub" | "mul"
        ),
        _ => false,
    }
}

fn collect_expr_moves(
    fn_idx: usize,
    r_path: &[&'static str],
    slot: usize,
    e: &RvsdgExprJson,
    e_path: &mut Vec<&'static str>,
    catalog: &RuleCatalog,
    out: &mut Vec<LocalMove>,
) {
    match e {
        RvsdgExprJson::Binop { ty, op, a, b } => {
            // Check high-value reducing certified Tier 1 rules first!
            if ty == "i32" && op == "div" && catalog.has_tier1("magic_div_const") {
                if is_masked_u15_i32(a) {
                    if let RvsdgExprJson::Lit { ty: lt, v } = b.as_ref() {
                        if lt == "i32" && matches!(v.as_str(), "3" | "5" | "7") {
                            out.push(LocalMove {
                                step: LeanRewriteStep::Tier1 {
                                    fn_idx,
                                    r_path: r_path.to_vec(),
                                    slot,
                                    e_path: e_path.clone(),
                                    rule: "magic_div_const".to_string(),
                                },
                                is_reducing: true,
                            });
                        }
                    }
                }
            }
            if ty == "v128" && op == "bxor" && catalog.has_tier1("swizzle_xor_fuse") {
                if let (
                    RvsdgExprJson::Lane {
                        op: op1,
                        b: idx1,
                        ..
                    },
                    RvsdgExprJson::Lane {
                        op: op2,
                        b: idx2,
                        ..
                    },
                ) = (a.as_ref(), b.as_ref())
                {
                    if op1 == "swizzle" && op2 == "swizzle" && idx1 == idx2 {
                        out.push(LocalMove {
                            step: LeanRewriteStep::Tier1 {
                                fn_idx,
                                r_path: r_path.to_vec(),
                                slot,
                                e_path: e_path.clone(),
                                rule: "swizzle_xor_fuse".to_string(),
                            },
                            is_reducing: true,
                        });
                    }
                }
            }
            if op == "bxor" && a == b && catalog.has_tier1("xor_self") {
                out.push(LocalMove {
                    step: LeanRewriteStep::Tier1 {
                        fn_idx,
                        r_path: r_path.to_vec(),
                        slot,
                        e_path: e_path.clone(),
                        rule: "xor_self".to_string(),
                    },
                    is_reducing: true,
                });
            }
            if ty == "i32"
                && op == "add"
                && is_masked_i32_expr_json(a)
                && catalog.has_tier1("add_i32_zero_r")
            {
                if let RvsdgExprJson::Lit { ty: lt, v } = b.as_ref() {
                    if lt == "i32" && v == "0" {
                        out.push(LocalMove {
                            step: LeanRewriteStep::Tier1 {
                                fn_idx,
                                r_path: r_path.to_vec(),
                                slot,
                                e_path: e_path.clone(),
                                rule: "add_i32_zero_r".to_string(),
                            },
                            is_reducing: true,
                        });
                    }
                }
            }
            if ty == "i32"
                && op == "sub"
                && is_masked_i32_expr_json(a)
                && catalog.has_tier1("sub_i32_zero_r")
            {
                if let RvsdgExprJson::Lit { ty: lt, v } = b.as_ref() {
                    if lt == "i32" && v == "0" {
                        out.push(LocalMove {
                            step: LeanRewriteStep::Tier1 {
                                fn_idx,
                                r_path: r_path.to_vec(),
                                slot,
                                e_path: e_path.clone(),
                                rule: "sub_i32_zero_r".to_string(),
                            },
                            is_reducing: true,
                        });
                    }
                }
            }
            if ty == "i32"
                && op == "mul"
                && is_masked_i32_expr_json(a)
                && catalog.has_tier1("mul_i32_one_r")
            {
                if let RvsdgExprJson::Lit { ty: lt, v } = b.as_ref() {
                    if lt == "i32" && v == "1" {
                        out.push(LocalMove {
                            step: LeanRewriteStep::Tier1 {
                                fn_idx,
                                r_path: r_path.to_vec(),
                                slot,
                                e_path: e_path.clone(),
                                rule: "mul_i32_one_r".to_string(),
                            },
                            is_reducing: true,
                        });
                    }
                }
            }
            if ty == "i32"
                && op == "mul"
                && is_masked_i32_expr_json(b)
                && catalog.has_tier1("mul_i32_one_l")
            {
                if let RvsdgExprJson::Lit { ty: lt, v } = a.as_ref() {
                    if lt == "i32" && v == "1" {
                        out.push(LocalMove {
                            step: LeanRewriteStep::Tier1 {
                                fn_idx,
                                r_path: r_path.to_vec(),
                                slot,
                                e_path: e_path.clone(),
                                rule: "mul_i32_one_l".to_string(),
                            },
                            is_reducing: true,
                        });
                    }
                }
            }
            if ty == "i32" && is_masked_i32_expr_json(a) {
                let maybe_rule = match op.as_str() {
                    "bxor" if catalog.has_tier1("xor_i32_zero_r") => Some("xor_i32_zero_r"),
                    "bor" if catalog.has_tier1("or_i32_zero_r") => Some("or_i32_zero_r"),
                    "shl" if catalog.has_tier1("shl_i32_zero") => Some("shl_i32_zero"),
                    _ => None,
                };
                if let (Some(rname), RvsdgExprJson::Lit { ty: lt, v }) = (maybe_rule, b.as_ref()) {
                    if lt == "i32" && v == "0" {
                        out.push(LocalMove {
                            step: LeanRewriteStep::Tier1 {
                                fn_idx,
                                r_path: r_path.to_vec(),
                                slot,
                                e_path: e_path.clone(),
                                rule: rname.to_string(),
                            },
                            is_reducing: true,
                        });
                    }
                }
            }
            if ty == "i32" && op == "bxor" && catalog.has_tier1("xor_i32_cancel_r") {
                if let RvsdgExprJson::Binop {
                    ty: it,
                    op: iop,
                    a: ia,
                    b: ib,
                } = a.as_ref()
                {
                    if it == "i32" && iop == "bxor" && ib == b && is_masked_i32_expr_json(ia) {
                        out.push(LocalMove {
                            step: LeanRewriteStep::Tier1 {
                                fn_idx,
                                r_path: r_path.to_vec(),
                                slot,
                                e_path: e_path.clone(),
                                rule: "xor_i32_cancel_r".to_string(),
                            },
                            is_reducing: true,
                        });
                    }
                }
            }
            // Commutative exploration moves (let MCMC escape local syntactic forms).
            let comm_rule = match (ty.as_str(), op.as_str()) {
                (_, "add") if a != b => Some("add_comm"),
                (_, "bxor") if a != b => Some("xor_comm"),
                (_, "band") if a != b => Some("and_comm"),
                (_, "bor") if a != b => Some("or_comm"),
                ("i32" | "fix16", "mul") if a != b => Some("fix16_mul_comm"),
                _ => None,
            };
            if let Some(rn) = comm_rule {
                if catalog.has_tier1(rn) {
                    out.push(LocalMove {
                        step: LeanRewriteStep::Tier1 {
                            fn_idx,
                            r_path: r_path.to_vec(),
                            slot,
                            e_path: e_path.clone(),
                            rule: rn.to_string(),
                        },
                        is_reducing: false,
                    });
                }
            }
            e_path.push("binL");
            collect_expr_moves(fn_idx, r_path, slot, a, e_path, catalog, out);
            e_path.pop();
            e_path.push("binR");
            collect_expr_moves(fn_idx, r_path, slot, b, e_path, catalog, out);
            e_path.pop();
        }
        RvsdgExprJson::Unop { a, .. } => {
            e_path.push("unA");
            collect_expr_moves(fn_idx, r_path, slot, a, e_path, catalog, out);
            e_path.pop();
        }
        RvsdgExprJson::Cast { a, .. } => {
            e_path.push("castA");
            collect_expr_moves(fn_idx, r_path, slot, a, e_path, catalog, out);
            e_path.pop();
        }
        RvsdgExprJson::Load { idx, .. } => {
            e_path.push("loadIdx");
            collect_expr_moves(fn_idx, r_path, slot, idx, e_path, catalog, out);
            e_path.pop();
        }
        RvsdgExprJson::Lane { a, b, .. } => {
            e_path.push("laneL");
            collect_expr_moves(fn_idx, r_path, slot, a, e_path, catalog, out);
            e_path.pop();
            e_path.push("laneR");
            collect_expr_moves(fn_idx, r_path, slot, b, e_path, catalog, out);
            e_path.pop();
        }
        _ => {}
    }
}

fn collect_region_moves(
    fn_idx: usize,
    r: &RvsdgRegionJson,
    r_path: &mut Vec<&'static str>,
    catalog: &RuleCatalog,
    out: &mut Vec<LocalMove>,
) {
    let mut ep = Vec::new();
    match r {
        RvsdgRegionJson::Seq { a, b } => {
            r_path.push("seqL");
            collect_region_moves(fn_idx, a, r_path, catalog, out);
            r_path.pop();
            r_path.push("seqR");
            collect_region_moves(fn_idx, b, r_path, catalog, out);
            r_path.pop();
        }
        RvsdgRegionJson::Assign { e, .. } => {
            if catalog.has_tier2("speculative_fast_path") {
                if let RvsdgExprJson::Binop { ty, op, a, b } = e {
                    if ty == "i32" && (op == "div" || op == "rem") {
                        if let (RvsdgExprJson::Var { .. }, RvsdgExprJson::Lit { ty: lt, v }) =
                            (a.as_ref(), b.as_ref())
                        {
                            if lt == "i32" {
                                if let Ok(d) = v.parse::<u32>() {
                                    if let Some((m, s)) = crate::speculative::spec_magic_div15_params(d) {
                                        let kind = if op == "div" {
                                            crate::speculative::SpecKernelKind::DivI32Const(d)
                                        } else {
                                            crate::speculative::SpecKernelKind::RemI32Const(d)
                                        };
                                        let cand = if op == "div" {
                                            crate::speculative::SloppyFastCandidate::MagicDiv15 { d, m, s }
                                        } else {
                                            crate::speculative::SloppyFastCandidate::MagicRem15 { d, m, s }
                                        };
                                        let trace = crate::speculative::build_common_trace(kind, 128);
                                        if crate::speculative::synthesize_certified_syndrome(
                                            kind, cand, &trace, &[],
                                        )
                                        .certified
                                        {
                                            out.push(LocalMove {
                                                step: LeanRewriteStep::Tier2 {
                                                    fn_idx,
                                                    r_path: r_path.to_vec(),
                                                    rule: "speculative_fast_path".to_string(),
                                                },
                                                is_reducing: true,
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            collect_expr_moves(fn_idx, r_path, 0, e, &mut ep, catalog, out);
        }
        RvsdgRegionJson::Ret { e } => {
            collect_expr_moves(fn_idx, r_path, 0, e, &mut ep, catalog, out);
        }
        RvsdgRegionJson::Store { idx, e, .. } => {
            collect_expr_moves(fn_idx, r_path, 0, idx, &mut ep, catalog, out);
            ep.clear();
            collect_expr_moves(fn_idx, r_path, 1, e, &mut ep, catalog, out);
        }
        RvsdgRegionJson::Gamma { c, t, e } => {
            // Skip recursing into an already-synthesized speculative syndrome branch
            // so STOKE MCMC never nests `speculative_fast_path` inside its own fallback!
            let is_spec_gamma = matches!(
                c,
                RvsdgExprJson::Binop { ty, op, a, b }
                    if ty == "i32"
                        && op == "eq"
                        && matches!(b.as_ref(), RvsdgExprJson::Lit { ty: lt, v } if lt == "i32" && v == "0")
                        && matches!(a.as_ref(), RvsdgExprJson::Binop { ty: aty, op: aop, .. } if aty == "i32" && aop == "band")
            );
            if !is_spec_gamma {
                collect_expr_moves(fn_idx, r_path, 0, c, &mut ep, catalog, out);
                r_path.push("gammaT");
                collect_region_moves(fn_idx, t, r_path, catalog, out);
                r_path.pop();
                r_path.push("gammaE");
                collect_region_moves(fn_idx, e, r_path, catalog, out);
                r_path.pop();
            }
        }
        RvsdgRegionJson::Theta { c, b } => {
            collect_expr_moves(fn_idx, r_path, 0, c, &mut ep, catalog, out);
            r_path.push("thetaB");
            collect_region_moves(fn_idx, b, r_path, catalog, out);
            r_path.pop();
        }
        _ => {}
    }
}

fn apply_t1_rule_at_expr(e: &mut RvsdgExprJson, path: &[&'static str], rule: &str) -> bool {
    if let Some((&head, rest)) = path.split_first() {
        return match (head, e) {
            ("binL", RvsdgExprJson::Binop { a, .. }) => apply_t1_rule_at_expr(a, rest, rule),
            ("binR", RvsdgExprJson::Binop { b, .. }) => apply_t1_rule_at_expr(b, rest, rule),
            ("unA", RvsdgExprJson::Unop { a, .. }) => apply_t1_rule_at_expr(a, rest, rule),
            ("castA", RvsdgExprJson::Cast { a, .. }) => apply_t1_rule_at_expr(a, rest, rule),
            ("loadIdx", RvsdgExprJson::Load { idx, .. }) => apply_t1_rule_at_expr(idx, rest, rule),
            ("laneL", RvsdgExprJson::Lane { a, .. }) => apply_t1_rule_at_expr(a, rest, rule),
            ("laneR", RvsdgExprJson::Lane { b, .. }) => apply_t1_rule_at_expr(b, rest, rule),
            _ => false,
        };
    }
    match rule {
        "add_comm" | "xor_comm" | "and_comm" | "or_comm" | "fix16_mul_comm" => {
            if let RvsdgExprJson::Binop { a, b, .. } = e {
                std::mem::swap(a, b);
                true
            } else {
                false
            }
        }
        "xor_self" => {
            if let RvsdgExprJson::Binop { ty, op, a, b } = e {
                if op == "bxor" && a == b {
                    *e = RvsdgExprJson::Lit {
                        ty: ty.clone(),
                        v: "0".to_string(),
                    };
                    return true;
                }
            }
            false
        }
        "add_i32_zero_r" => {
            if let RvsdgExprJson::Binop { ty, op, a, b } = e {
                if ty == "i32" && op == "add" && is_masked_i32_expr_json(a) {
                    if let RvsdgExprJson::Lit { ty: lt, v } = b.as_ref() {
                        if lt == "i32" && v == "0" {
                            *e = (**a).clone();
                            return true;
                        }
                    }
                }
            }
            false
        }
        "sub_i32_zero_r" => {
            if let RvsdgExprJson::Binop { ty, op, a, b } = e {
                if ty == "i32" && op == "sub" && is_masked_i32_expr_json(a) {
                    if let RvsdgExprJson::Lit { ty: lt, v } = b.as_ref() {
                        if lt == "i32" && v == "0" {
                            *e = (**a).clone();
                            return true;
                        }
                    }
                }
            }
            false
        }
        "mul_i32_one_r" => {
            if let RvsdgExprJson::Binop { ty, op, a, b } = e {
                if ty == "i32" && op == "mul" && is_masked_i32_expr_json(a) {
                    if let RvsdgExprJson::Lit { ty: lt, v } = b.as_ref() {
                        if lt == "i32" && v == "1" {
                            *e = (**a).clone();
                            return true;
                        }
                    }
                }
            }
            false
        }
        "mul_i32_one_l" => {
            if let RvsdgExprJson::Binop { ty, op, a, b } = e {
                if ty == "i32" && op == "mul" && is_masked_i32_expr_json(b) {
                    if let RvsdgExprJson::Lit { ty: lt, v } = a.as_ref() {
                        if lt == "i32" && v == "1" {
                            *e = (**b).clone();
                            return true;
                        }
                    }
                }
            }
            false
        }
        "xor_i32_zero_r" | "or_i32_zero_r" | "shl_i32_zero" => {
            let expected_op = match rule {
                "xor_i32_zero_r" => "bxor",
                "or_i32_zero_r" => "bor",
                _ => "shl",
            };
            if let RvsdgExprJson::Binop { ty, op, a, b } = e {
                if ty == "i32" && op == expected_op && is_masked_i32_expr_json(a) {
                    if let RvsdgExprJson::Lit { ty: lt, v } = b.as_ref() {
                        if lt == "i32" && v == "0" {
                            *e = (**a).clone();
                            return true;
                        }
                    }
                }
            }
            false
        }
        "xor_i32_cancel_r" => {
            if let RvsdgExprJson::Binop { ty, op, a, b } = e {
                if ty == "i32" && op == "bxor" {
                    if let RvsdgExprJson::Binop {
                        ty: it,
                        op: iop,
                        a: ia,
                        b: ib,
                    } = a.as_ref()
                    {
                        if it == "i32" && iop == "bxor" && ib == b && is_masked_i32_expr_json(ia) {
                            *e = (**ia).clone();
                            return true;
                        }
                    }
                }
            }
            false
        }
        "swizzle_xor_fuse" => {
            if let RvsdgExprJson::Binop { ty, op, a, b } = e {
                if ty == "v128" && op == "bxor" {
                    if let (
                        RvsdgExprJson::Lane {
                            op: op1,
                            a: t1,
                            b: idx1,
                        },
                        RvsdgExprJson::Lane {
                            op: op2,
                            a: t2,
                            b: idx2,
                        },
                    ) = (a.as_ref(), b.as_ref())
                    {
                        if op1 == "swizzle" && op2 == "swizzle" && idx1 == idx2 {
                            let fused = RvsdgExprJson::Lane {
                                op: "swizzle".to_string(),
                                a: Box::new(RvsdgExprJson::Binop {
                                    ty: "v128".to_string(),
                                    op: "bxor".to_string(),
                                    a: t1.clone(),
                                    b: t2.clone(),
                                }),
                                b: idx1.clone(),
                            };
                            *e = fused;
                            return true;
                        }
                    }
                }
            }
            false
        }
        "magic_div_const" => {
            if let RvsdgExprJson::Binop { ty, op, a, b } = e {
                if ty == "i32" && op == "div" && is_masked_u15_i32(a) {
                    if let RvsdgExprJson::Lit { ty: lt, v } = b.as_ref() {
                        if lt == "i32" {
                            let magic = match v.as_str() {
                                "3" => Some("21846"),
                                "5" => Some("13108"),
                                "7" => Some("9363"),
                                _ => None,
                            };
                            if let Some(m) = magic {
                                let repl = RvsdgExprJson::Binop {
                                    ty: "i32".to_string(),
                                    op: "shr".to_string(),
                                    a: Box::new(RvsdgExprJson::Binop {
                                        ty: "i32".to_string(),
                                        op: "mul".to_string(),
                                        a: a.clone(),
                                        b: Box::new(RvsdgExprJson::Lit {
                                            ty: "i32".to_string(),
                                            v: m.to_string(),
                                        }),
                                    }),
                                    b: Box::new(RvsdgExprJson::Lit {
                                        ty: "i32".to_string(),
                                        v: "16".to_string(),
                                    }),
                                };
                                *e = repl;
                                return true;
                            }
                        }
                    }
                }
            }
            false
        }
        _ => false,
    }
}

fn apply_t1_step_in_region(
    r: &mut RvsdgRegionJson,
    r_path: &[&'static str],
    slot: usize,
    e_path: &[&'static str],
    rule: &str,
) -> bool {
    if let Some((&head, rest)) = r_path.split_first() {
        return match (head, r) {
            ("seqL", RvsdgRegionJson::Seq { a, .. }) => {
                apply_t1_step_in_region(a, rest, slot, e_path, rule)
            }
            ("seqR", RvsdgRegionJson::Seq { b, .. }) => {
                apply_t1_step_in_region(b, rest, slot, e_path, rule)
            }
            ("gammaT", RvsdgRegionJson::Gamma { t, .. }) => {
                apply_t1_step_in_region(t, rest, slot, e_path, rule)
            }
            ("gammaE", RvsdgRegionJson::Gamma { e, .. }) => {
                apply_t1_step_in_region(e, rest, slot, e_path, rule)
            }
            ("thetaB", RvsdgRegionJson::Theta { b, .. }) => {
                apply_t1_step_in_region(b, rest, slot, e_path, rule)
            }
            _ => false,
        };
    }
    match (slot, r) {
        (0, RvsdgRegionJson::Assign { e, .. })
        | (0, RvsdgRegionJson::Ret { e })
        | (0, RvsdgRegionJson::Gamma { c: e, .. })
        | (0, RvsdgRegionJson::Theta { c: e, .. }) => apply_t1_rule_at_expr(e, e_path, rule),
        (0, RvsdgRegionJson::Store { idx, .. }) => apply_t1_rule_at_expr(idx, e_path, rule),
        (1, RvsdgRegionJson::Store { e, .. }) => apply_t1_rule_at_expr(e, e_path, rule),
        _ => false,
    }
}

fn apply_t2_speculative_in_region(r: &mut RvsdgRegionJson, r_path: &[&'static str]) -> bool {
    if let Some((&head, rest)) = r_path.split_first() {
        return match (head, r) {
            ("seqL", RvsdgRegionJson::Seq { a, .. }) => apply_t2_speculative_in_region(a, rest),
            ("seqR", RvsdgRegionJson::Seq { b, .. }) => apply_t2_speculative_in_region(b, rest),
            ("gammaT", RvsdgRegionJson::Gamma { t, .. }) => apply_t2_speculative_in_region(t, rest),
            ("gammaE", RvsdgRegionJson::Gamma { e, .. }) => apply_t2_speculative_in_region(e, rest),
            ("thetaB", RvsdgRegionJson::Theta { b, .. }) => apply_t2_speculative_in_region(b, rest),
            ("switchDef", RvsdgRegionJson::Switch { d, .. }) => {
                apply_t2_speculative_in_region(d, rest)
            }
            ("catchB", RvsdgRegionJson::CatchBreak { b, .. }) => {
                apply_t2_speculative_in_region(b, rest)
            }
            ("catchO", RvsdgRegionJson::CatchBreak { ob, .. }) => {
                apply_t2_speculative_in_region(ob, rest)
            }
            _ => false,
        };
    }
    if let RvsdgRegionJson::Assign { n, e } = r {
        if let RvsdgExprJson::Binop { ty, op, a, b } = e {
            if ty == "i32" && (op == "div" || op == "rem") {
                if let (RvsdgExprJson::Var { n: vn }, RvsdgExprJson::Lit { ty: lt, v }) =
                    (a.as_ref(), b.as_ref())
                {
                    if lt == "i32" {
                        if let Ok(d) = v.parse::<u32>() {
                            if let Some((m, s)) = crate::speculative::spec_magic_div15_params(d) {
                                let var_expr = RvsdgExprJson::Var { n: vn.clone() };
                                let low15 = RvsdgExprJson::Binop {
                                    ty: "i32".to_string(),
                                    op: "band".to_string(),
                                    a: Box::new(var_expr.clone()),
                                    b: Box::new(RvsdgExprJson::Lit {
                                        ty: "i32".to_string(),
                                        v: "32767".to_string(),
                                    }),
                                };
                                let q_expr = RvsdgExprJson::Binop {
                                    ty: "i32".to_string(),
                                    op: "shr".to_string(),
                                    a: Box::new(RvsdgExprJson::Binop {
                                        ty: "i32".to_string(),
                                        op: "mul".to_string(),
                                        a: Box::new(low15.clone()),
                                        b: Box::new(RvsdgExprJson::Lit {
                                            ty: "i32".to_string(),
                                            v: m.to_string(),
                                        }),
                                    }),
                                    b: Box::new(RvsdgExprJson::Lit {
                                        ty: "i32".to_string(),
                                        v: s.to_string(),
                                    }),
                                };
                                let fast_expr = if op == "div" {
                                    q_expr
                                } else {
                                    RvsdgExprJson::Binop {
                                        ty: "i32".to_string(),
                                        op: "sub".to_string(),
                                        a: Box::new(low15),
                                        b: Box::new(RvsdgExprJson::Binop {
                                            ty: "i32".to_string(),
                                            op: "mul".to_string(),
                                            a: Box::new(q_expr),
                                            b: Box::new(RvsdgExprJson::Lit {
                                                ty: "i32".to_string(),
                                                v: d.to_string(),
                                            }),
                                        }),
                                    }
                                };
                                let syn_expr = RvsdgExprJson::Binop {
                                    ty: "i32".to_string(),
                                    op: "eq".to_string(),
                                    a: Box::new(RvsdgExprJson::Binop {
                                        ty: "i32".to_string(),
                                        op: "band".to_string(),
                                        a: Box::new(var_expr),
                                        b: Box::new(RvsdgExprJson::Lit {
                                            ty: "i32".to_string(),
                                            v: "4294934528".to_string(),
                                        }),
                                    }),
                                    b: Box::new(RvsdgExprJson::Lit {
                                        ty: "i32".to_string(),
                                        v: "0".to_string(),
                                    }),
                                };
                                let exact_assign = RvsdgRegionJson::Assign {
                                    n: n.clone(),
                                    e: e.clone(),
                                };
                                let fast_assign = RvsdgRegionJson::Assign {
                                    n: n.clone(),
                                    e: fast_expr,
                                };
                                *r = RvsdgRegionJson::Gamma {
                                    c: syn_expr,
                                    t: Box::new(fast_assign),
                                    e: Box::new(exact_assign),
                                };
                                return true;
                            }
                        }
                    }
                }
            }
        }
    }
    false
}

fn apply_step(prog: &mut RvsdgProgJson, step: &LeanRewriteStep) -> bool {
    match step {
        LeanRewriteStep::Tier1 {
            fn_idx,
            r_path,
            slot,
            e_path,
            rule,
        } => {
            if let Some(f) = prog.fns.get_mut(*fn_idx) {
                apply_t1_step_in_region(&mut f.body, r_path, *slot, e_path, rule)
            } else {
                false
            }
        }
        LeanRewriteStep::Tier2 {
            fn_idx,
            r_path,
            rule,
        } => {
            if rule == "speculative_fast_path" {
                if let Some(f) = prog.fns.get_mut(*fn_idx) {
                    return apply_t2_speculative_in_region(&mut f.body, r_path);
                }
            }
            false
        }
    }
}

/// STOKE-style deterministic Metropolis–Hastings stochastic RVSDG superoptimizer.
///
/// Proposes chains of certified Tier 1 rewrites (weighted toward high-impact
/// strength reductions like `magic_div_const` and `swizzle_xor_fuse` while
/// allowing commutative/annealing exploration), scores via `TargetArchModel`,
/// and returns up to `cfg.max_candidates` unique, lowest-cost `CandidateKernel`s
/// ready for Lean `CompileProd` certification.
pub fn stoke_mcmc_superoptimize(
    orig: &RvsdgProgJson,
    catalog: &RuleCatalog,
    cfg: &StokeConfig,
) -> Vec<CandidateKernel> {
    let arch = TargetArchModel::for_target(cfg.target);
    let mut rng = cfg.seed;
    let mut cur_prog = orig.clone();
    let mut cur_steps: Vec<LeanRewriteStep> = Vec::new();
    let mut cur_metrics = analyze_prog_metrics(&cur_prog);
    let mut cur_cost = arch.score(&cur_metrics);

    let mut temp = cfg.initial_temp.max(0.1);
    let mut best_pool: Vec<(u64, AnalyticalMetrics, Vec<LeanRewriteStep>)> = Vec::new();
    let mut seen_traces: HashSet<String> = HashSet::new();

    for iter in 0..cfg.iterations {
        let mut moves = Vec::new();
        for (fi, f) in cur_prog.fns.iter().enumerate() {
            if cur_prog.protects_law(f) {
                continue;
            }
            let mut rp = Vec::new();
            collect_region_moves(fi, &f.body, &mut rp, catalog, &mut moves);
        }
        if moves.is_empty() {
            break;
        }
        // Bias 75% toward reducing moves when available, 25% toward general exploration / rollback.
        let reducing: Vec<&LocalMove> = moves.iter().filter(|m| m.is_reducing).collect();
        let do_rollback = !cur_steps.is_empty()
            && (cur_steps.len() >= cfg.max_trace_len || (splitmix64_next(&mut rng) % 16 == 0));

        let (prop_prog, prop_steps) = if do_rollback {
            // Replay a random prefix (STOKE trace-trimming move).
            let keep = (splitmix64_next(&mut rng) as usize) % cur_steps.len();
            let mut p = orig.clone();
            let mut s = Vec::with_capacity(keep);
            for st in &cur_steps[..keep] {
                if apply_step(&mut p, st) {
                    s.push(st.clone());
                }
            }
            (p, s)
        } else {
            let chosen = if !reducing.is_empty() && (splitmix64_next(&mut rng) % 4 != 0) {
                reducing[(splitmix64_next(&mut rng) as usize) % reducing.len()]
            } else {
                &moves[(splitmix64_next(&mut rng) as usize) % moves.len()]
            };
            let mut p = cur_prog.clone();
            if !apply_step(&mut p, &chosen.step) {
                continue;
            }
            let mut s = cur_steps.clone();
            s.push(chosen.step.clone());
            (p, s)
        };

        let prop_metrics = analyze_prog_metrics(&prop_prog);
        let prop_cost = arch.score(&prop_metrics);
        // Hardware-weighted extra bonus for eliminating hardware division (`magic_div_const`)
        // and fusing double swizzles (`swizzle_xor_fuse`), which dominate Wasmtime fuel!
        let div_bonus = |steps: &[LeanRewriteStep]| -> u64 {
            steps
                .iter()
                .map(|st| match st {
                    LeanRewriteStep::Tier1 { rule, .. } if rule == "magic_div_const" => 120,
                    LeanRewriteStep::Tier2 { rule, .. } if rule == "speculative_fast_path" => 160,
                    LeanRewriteStep::Tier1 { rule, .. } if rule == "swizzle_xor_fuse" => 40,
                    LeanRewriteStep::Tier1 { rule, .. } if rule == "xor_self" => 25,
                    _ => 0,
                })
                .sum()
        };
        let eff_cur = cur_cost.saturating_sub(div_bonus(&cur_steps));
        let eff_prop = prop_cost.saturating_sub(div_bonus(&prop_steps));

        let accept = if eff_prop <= eff_cur {
            true
        } else {
            let delta = (eff_prop - eff_cur) as f64;
            let prob = (-delta / temp).exp();
            next_unit_f64(&mut rng) < prob
        };

        if accept {
            cur_prog = prop_prog;
            cur_steps = prop_steps;
            cur_metrics = prop_metrics;
            cur_cost = prop_cost;

            if !cur_steps.is_empty() {
                let tr = render_trace(&cur_steps);
                if seen_traces.insert(tr) {
                    best_pool.push((eff_prop, cur_metrics, cur_steps.clone()));
                }
            }
        }
        temp = (temp * cfg.cooling_rate).max(0.05);
        let _ = iter;
    }

    best_pool.sort_by_key(|(cost, _, steps)| (*cost, steps.len()));
    best_pool.truncate(cfg.max_candidates);

    best_pool
        .into_iter()
        .enumerate()
        .map(|(idx, (cost, metrics, steps))| {
            let trace = render_trace(&steps);
            CandidateKernel {
                id: idx,
                profile_name: format!("{}_stoke_mcmc_{idx}", cfg.target.cli_name()),
                stage_tag: "stoke_mcmc".to_string(),
                steps,
                trace,
                analytical_cost: cost,
                metrics,
            }
        })
        .collect()
}

// ============================================================================
// 4. Canonical 128-Byte Phase 12 ROM Generator
// ============================================================================

/// Canonical 128-byte ROM baked into `cartridges/bench/phase12_superopt_bench.Wrela`:
/// - `table[0..32]`: 8×4 neighbor index table of the kernel-certified 4-regular
///   Ramanujan circulant expander `C_8(1, 2)` (`row i`: `[(i+1)%8, (i+2)%8, (i+6)%8, (i+7)%8]`).
/// - `table[32..64]`: 32-byte nonlinear symplectic spring-force LUT (`((x*x*3 + 5*x + 7) & 15) + 1`).
/// - `table[64..80]`: 16-byte Yoneda-fused LUT4 swizzle table (`(i * 5 + 3) & 15`).
/// - `table[80..84]`: Ramanujan expander certificate header `[n=8, degree=4, boundSq=4, scale=6]`.
/// - `table[84..128]`: zero pad.
pub fn build_phase12_rom_bytes() -> [u8; 128] {
    let mut rom = [0u8; 128];
    // 1. C_8(1, 2) 4-regular Ramanujan expander neighbor lists (8 x 4 = 32 bytes).
    for i in 0..8usize {
        rom[i * 4] = ((i + 1) % 8) as u8;
        rom[i * 4 + 1] = ((i + 2) % 8) as u8;
        rom[i * 4 + 2] = ((i + 6) % 8) as u8;
        rom[i * 4 + 3] = ((i + 7) % 8) as u8;
    }
    // 2. Nonlinear symplectic spring-force LUT (32 bytes, values in 1..16).
    for x in 0..32usize {
        rom[32 + x] = (((x * x * 3 + 5 * x + 7) & 15) + 1) as u8;
    }
    // 3. Yoneda-fused 16-byte LUT4 swizzle table.
    for i in 0..16usize {
        rom[64 + i] = ((i * 5 + 3) & 15) as u8;
    }
    // 4. Certified Ramanujan expander metadata header.
    rom[80] = 8; // n = 8
    rom[81] = 4; // degree = 4
    rom[82] = 4; // boundSq = 4 (<= 4*(4-1) = 12)
    rom[83] = 6; // LDL^T scale = 6
    rom
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pebble_game_bfs_discovers_rematerializing_schedule_and_rejects_mutants() {
        // 1. Verify `WrelaSpec.sampleRematDag` ((x + 3)^2 + x) is impossible at R=1
        //    and solvable at R=2.
        let dag2 = vec![
            PebbleDagOp::Input(0),
            PebbleDagOp::Const(3),
            PebbleDagOp::Add(0, 1),
            PebbleDagOp::Mul(2, 2),
            PebbleDagOp::Add(3, 0),
        ];
        assert!(synthesize_pebble_schedule(&dag2, 1, 4, 4096).is_none());
        let sched2 = synthesize_pebble_schedule(&dag2, 2, 4, 4096).expect("R=2 schedule");
        assert!(check_pebble_schedule(&dag2, &sched2, 2, 4));
        for x in -12..=12i64 {
            assert_eq!(exec_pebble_schedule(&dag2, &[x], &sched2, 2, 4), (x + 3) * (x + 3) + x);
        }

        // 2. Classic 8-node symmetric rematerialization DAG:
        //    root = ((x + y) * (y + z) + x) * z
        //    At R = 3, computing (x+y) then (y+z) forces evicting x (needed later for +x),
        //    and computing (y+z) then (x+y) forces evicting z (needed later for *z),
        //    so ANY valid R = 3 schedule MUST rematerialize at least one input (steps >= 9 > 8)!
        let dag_remat = vec![
            PebbleDagOp::Input(0), // 0: x
            PebbleDagOp::Input(1), // 1: y
            PebbleDagOp::Input(2), // 2: z
            PebbleDagOp::Add(0, 1), // 3: x + y
            PebbleDagOp::Add(1, 2), // 4: y + z
            PebbleDagOp::Mul(3, 4), // 5: (x + y) * (y + z)
            PebbleDagOp::Add(5, 0), // 6: 5 + x
            PebbleDagOp::Mul(6, 2), // 7: 6 * z
        ];
        assert!(synthesize_pebble_schedule(&dag_remat, 2, 7, 16384).is_none());
        let sched3 = synthesize_pebble_schedule(&dag_remat, 3, 7, 65536)
            .expect("R=3 rematerializing schedule");
        assert!(check_pebble_schedule(&dag_remat, &sched3, 3, 7));
        assert!(
            sched3.len() > dag_remat.len(),
            "R=3 schedule MUST rematerialize (expected > {} steps, got {}): {:?}",
            dag_remat.len(),
            sched3.len(),
            sched3
        );
        for (x, y, z) in [(2, 3, 5), (-4, 7, -1), (11, -2, 6)] {
            let expected = eval_dag_memo(&dag_remat, &[x, y, z])[7];
            let got = exec_pebble_schedule(&dag_remat, &[x, y, z], &sched3, 3, 7);
            assert_eq!(got, expected);
            assert_eq!(got, ((x + y) * (y + z) + x) * z);
        }

        // 3. Negative mutant checks mirroring Lean anti-vacuity witnesses.
        assert!(!check_pebble_schedule(
            &dag2,
            &[
                PebbleStep::Compute { node: 0, reg: 0 },
                PebbleStep::Compute { node: 1, reg: 2 },
            ],
            2,
            1
        ));
        assert!(!check_pebble_schedule(
            &dag2,
            &[
                PebbleStep::Compute { node: 0, reg: 0 },
                PebbleStep::Clear { reg: 0 },
                PebbleStep::Compute { node: 1, reg: 1 },
                PebbleStep::Compute { node: 2, reg: 0 },
            ],
            2,
            2
        ));
    }

    #[test]
    fn ramanujan_c8_ldlt_synthesizer_certifies_bound_4_and_rejects_overclaim_3() {
        let adj = build_circulant_adj(8, &[1, 2]);
        let cert = synthesize_ramanujan_ldlt_cert(&adj, 4, 4)
            .expect("C_8(1,2) must have exact integer LDL^T cert at boundSq = 4");
        assert!(cert.check());
        assert_eq!(cert.scale, 6);
        assert_eq!(cert.all_ones_coeff, 12);
        assert_eq!(cert.sos_diag, vec![3, 3, 1, 1, 8, 8]);

        // Verify spectral contraction ‖Av‖² ≤ 4 ‖v‖² directly on orthogonal test vectors v ⊥ 1.
        for v in [
            [1i64, -1, 1, -1, 1, -1, 1, -1],
            [1, 0, -1, 0, 1, 0, -1, 0],
            [3, -2, 1, -4, 5, -1, -2, 0],
            [7, -7, 0, 0, 0, 0, 0, 0],
        ] {
            assert_eq!(v.iter().sum::<i64>(), 0);
            let av: Vec<i64> = adj
                .iter()
                .map(|row| row.iter().zip(v.iter()).map(|(a, x)| a * x).sum())
                .collect();
            let norm_v: i64 = v.iter().map(|x| x * x).sum();
            let norm_av: i64 = av.iter().map(|x| x * x).sum();
            assert!(norm_av <= 4 * norm_v);
        }

        // Overclaiming boundSq = 3 (< true λ_2^2 = 4) MUST fail PSD synthesis!
        assert!(synthesize_ramanujan_ldlt_cert(&adj, 4, 3).is_none());

        // Mutating certificate must fail check().
        let mut bad = cert.clone();
        bad.sos_diag[0] = -1;
        assert!(!bad.check());
    }

    #[test]
    fn phase12_rom_neighbor_table_matches_c8_ramanujan_adjacency() {
        let rom = build_phase12_rom_bytes();
        let adj = build_circulant_adj(8, &[1, 2]);
        for i in 0..8usize {
            let mut row = [0i64; 8];
            for k in 0..4usize {
                let nb = rom[i * 4 + k] as usize;
                assert!(nb < 8 && nb != i);
                row[nb] = 1;
            }
            assert_eq!(row.as_slice(), adj[i].as_slice());
        }
        assert_eq!(&rom[80..84], &[8, 4, 4, 6]);
    }
}
