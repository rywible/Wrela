//! Unified Loop A <-> Loop B Pure-Integer Private Conjecture & `KBank` Engine (§4.4.3 / §4.4.4 / §4.4.6).
//!
//! **FULL UNIFICATION (`#448` / `d738d24b`)**:
//! - ONE shared typed private conjecture IR (`CoreOp`, 23 strictly domain-agnostic primitives —
//!   ZERO grid-task-flavored primitives like `BorderReachMask`, `ComplementZeroTo`, `ScalarClampMax`,
//!   `RecolorNonZeroScaled`, or `ComponentCountScalar`!) + ONE bounded fuel-metered pure-integer VM
//!   (`ConjectureState`) + ONE persistent `KBank` owned directly by `AgentMindV2`
//!   (`BlanketEnforcedResident` / `RealMindDialogueResident`).
//! - Covers ALL domains with the exact same typed IR & `KBank` store:
//!   - `ConjectureDomain::SpatialProgram` (unseen non-linear spatial tasks & multi-step compositions),
//!   - `ConjectureDomain::CausalPhysicalLaw` (compiled `ValleyFrontier.Wrela` shifted-window hidden-variable laws),
//!   - `ConjectureDomain::ExperimentPolicy` (costly experiment protocols & voluntary skipping via Bellman EVOI),
//!   - `ConjectureDomain::VillageObservation` (grounded multi-resident village observations).
//! - Explicitly retains **competing hypotheses** (`CompetingHypothesis`) and **counterexamples**
//!   (`CounterexampleRecord`), serialized cleanly inside `WMIND01`'s `b"KBNK"` block (v2 with v1 fallback).
//! - **Direct Main `AgentMindV2` Backbone Guidance**: ZERO separate `72-D` `LearnedMctsPolicy`!
//!   Loop A PUCT-MCTS queries the main `3.25M` / `22.57M` Ordered Selective SSM + Sparse `2*E8` MoE
//!   backbone directly for BOTH action priors `P(a | s)` (`BOS_LOOP_A_POLICY`) and state value `V(s)`
//!   (`BOS_LOOP_A_VALUE`) via `MoeLayerDispatcher`-compatible `0-LSB` deterministic forward ticks!
//! - **Closed Awake -> Sleep Distillation Loop**: verified `KBank` abstractions & experiment policies
//!   record genuine `ReplayEpisode` traces directly into `AgentMindV2`'s `EpisodicSemanticMemory`;
//!   `sleep_bptt_epoch` (`ParAD` BPTT + Integer-Muon) distills them straight back into `AgentMindV2`'s
//!   own backbone weights, yielding measurable rollout speedup & held-out retention AFTER `#281`
//!   active forgetting!
//!
//! **STRICT ANTI-CHEAT & PURE-INTEGER INVARIANTS**:
//! - ZERO `f32`/`f64` arithmetic anywhere (`i32`/`i64` Q12 fixed-point + exact integer `isqrt`).
//! - ZERO task-name labels, ZERO hardcoded task solvers, ZERO peeking at held-out queries!

use crate::real_mind::autonomous_experiment::{
    ExpEpisode, ExpTickObs, GenericBellmanEvoiPlanner, PlannerBeliefState, PlannerDecision,
    VisiblePriceSpec, EXP_NUM_ACTIONS, EXP_SENSOR_CHANNELS,
};
use crate::real_mind::backbone::{
    isqrt_u64, neg_log2_q12, softmax_ce_q12, GRID_CELLS, GRID_COLORS, GRID_SIDE, MAX_UTT_LEN,
    Q12_ONE, Q15_ONE, SENSORY_PROPRIO_DIM, SENSORY_RAY_DIM,
};
use crate::real_mind::episodic_memory::{ReplayEpisode, ReplayTarget, ReplayTick};
use crate::real_mind::grounding_world::{grid_to_sensory_packet, TOK_EOS};
use crate::real_mind::{BlanketEnforcedResident, SensoryPacket};

/// Maximum number of active compiled concepts retained in `KBank`.
pub const KBANK_MAX_CONCEPTS: usize = 64;

/// Maximum number of queued unresolved `#281` Zeigarnik tension traces in working memory.
pub const KBANK_MAX_TENSIONS: usize = 32;

/// Maximum number of competing hypotheses retained in `KBank`.
pub const KBANK_MAX_HYPOTHESES: usize = 48;

/// Maximum number of falsifying counterexamples retained in `KBank`.
pub const KBANK_MAX_COUNTEREXAMPLES: usize = 64;

/// Maximum composition depth during unified type-directed PUCT-MCTS deliberation.
pub const MCTS_MAX_DEPTH: usize = 5;

/// Default deterministic execution fuel budget for `ConjectureState` VM evaluations.
pub const DEFAULT_CONJECTURE_FUEL: u32 = 512;

/// Pure-integer PUCT exploration constant in Q12 (`1.50 * 4096 = 6144`).
const C_PUCT_Q12: i64 = 6144;

/// Dedicated control BOS tokens in the main `256`-vocab `PureIntBackbone` decoder for Loop A
/// direct backbone policy & value guidance (strictly disjoint from dialogue `TOK_BOS = 1`,
/// `neural_mill` `3..5`, and `causal_discovery` `6`!).
pub const BOS_LOOP_A_POLICY: u16 = 11;
pub const BOS_LOOP_A_VALUE: u16 = 12;

/// Dedicated token ID range in the main `256`-vocab `PureIntBackbone` (`216..240` for the 24
/// candidate policy action slots; `244..248` for the 4 quantized Q12 state-value bins!).
/// Strictly disjoint from dynamic dialogue vocabulary (`16..216`) — ZERO extra weight tensors,
/// 100% `WMIND01` v1 wire compatible!
pub const LOOP_A_TOK_BASE: u16 = 216;
pub const LOOP_A_VAL_BASE: u16 = 244;

/// Number of canonical policy action slots mapped into `AgentMindV2`'s main `w_lm_head`.
pub const NUM_POLICY_SLOTS: usize = 24;

/// 4 quantized Q12 value bins decoded from `BOS_LOOP_A_VALUE` (`[0.125, 0.4375, 0.75, 1.0]`).
const VALUE_BIN_Q12: [i32; 4] = [512, 1792, 3072, 4096];

/// Domain tag for a unified conjecture stored in `KBank`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ConjectureDomain {
    SpatialProgram = 0,
    CausalPhysicalLaw = 1,
    ExperimentPolicy = 2,
    VillageObservation = 3,
}

impl ConjectureDomain {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => ConjectureDomain::SpatialProgram,
            1 => ConjectureDomain::CausalPhysicalLaw,
            2 => ConjectureDomain::ExperimentPolicy,
            _ => ConjectureDomain::VillageObservation,
        }
    }

    pub fn to_u8(self) -> u8 {
        self as u8
    }
}

/// Strictly domain-agnostic typed primitive kit (`23` pure-integer primitives — §4.4.3 / `#448`).
///
/// Covers:
/// - **Pairs / tuples & constants**: `Const`, `PairSwap`, `SelectElem`
/// - **Pure-integer arithmetic / min / max / clamp & lag/diff**: `Add`, `SubDiff`, `Min`, `Max`, `Clamp`
/// - **Conditionals & comparisons**: `IfGt`
/// - **Structural index permutations & lags**: `ReverseAxis0`, `ReverseAxis1`, `Transpose`, `LagAxis0`, `LagAxis1`
/// - **Local neighborhood, equality, similarity & fuel-bounded fixed-points/folds**:
///   `SimMergeAxis0`, `SeedPerimeterZero`, `SeedIndexNonZero`, `FixedPointNbrEq`,
///   `FoldCountDistinct`, `FoldSum`, `WriteMaskZero`, `WriteNonZero`, `ModAddNonZero`.
///
/// **ZERO grid-task-flavored primitives** (`BorderReachMask`, `ComplementZeroTo`, `ScalarClampMax`,
/// `RecolorNonZeroScaled`, `ComponentCountScalar`, `FillNonZero`, `ShiftPalette`, `Dilate4`, `Erode4`
/// are ALL REMOVED!).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CoreOp {
    /// Load integer constant into scalar register pair: `alt = acc; acc = val`.
    Const(i32),
    /// Swap scalar tuple/pair registers: `(acc, alt) = (alt, acc)`.
    PairSwap,
    /// Pure-integer addition: `acc = acc.saturating_add(alt)`.
    Add,
    /// Pure-integer lag/difference: `acc = acc.saturating_sub(alt)`.
    SubDiff,
    /// Pure-integer minimum: `acc = acc.min(alt)`.
    Min,
    /// Pure-integer maximum: `acc = acc.max(alt)`.
    Max,
    /// Pure-integer clamp to `[0, alt.max(0)]`: `acc = acc.clamp(0, alt.max(0))`.
    Clamp,
    /// Pure-integer conditional comparison: `acc = if acc > thresh { then_val } else { else_val }`.
    IfGt(i32, i32, i32),
    /// Indexed element read from primary array: `alt = acc; acc = data[idx % GRID_CELLS]`.
    SelectElem(u8),
    /// Index permutation: reverse elements along axis 0 (`c -> W - 1 - c`).
    ReverseAxis0,
    /// Index permutation: reverse elements along axis 1 (`r -> H - 1 - r`).
    ReverseAxis1,
    /// Index permutation: 2D transpose `(r, c) <-> (c, r)`.
    Transpose,
    /// 1-step lag/shift along axis 0 (`dst[r, c + 1] = src[r, c]`, zero-padded).
    LagAxis0,
    /// 1-step lag/shift along axis 1 (`dst[r + 1, c] = src[r, c]`, zero-padded).
    LagAxis1,
    /// Local axis-0 reflection similarity merge: where `data[i] == 0`, copy `data[rev0(i)]`.
    SimMergeAxis0,
    /// Mark index-domain perimeter elements where `data[i] == 0` into `aux[i] = 1`, else `0`.
    SeedPerimeterZero,
    /// Assign unique 1-based element index `aux[i] = (i + 1)` where `data[i] != 0`, else `0`.
    SeedIndexNonZero,
    /// Fuel-bounded local-neighborhood equality fixed-point (`while changed && fuel > 0`):
    /// propagates minimum positive `aux` label across 4-adjacent neighbors `(i, j)` sharing equal
    /// zero/non-zero predicate `(data[i] != 0) == (data[j] != 0)`.
    FixedPointNbrEq,
    /// Fuel-bounded fold: count distinct positive labels in `aux` -> `alt = acc; acc = count`.
    FoldCountDistinct,
    /// Fuel-bounded accumulator fold: sum elements of `data` -> `alt = acc; acc = sum`.
    FoldSum,
    /// Conditional elementwise write: where `data[i] == 0 && aux[i] == 0`, set `data[i] = acc`.
    WriteMaskZero,
    /// Conditional elementwise write: where `data[i] != 0`, set `data[i] = acc`.
    WriteNonZero,
    /// Modular arithmetic map on non-zero elements: `data[i] = ((data[i] - 1 + acc) % modulus) + 1`.
    ModAddNonZero(u8),
}

impl CoreOp {
    /// Deterministic compact tag (`0..=22`) for telemetry & serialization.
    pub fn tag(self) -> u8 {
        match self {
            CoreOp::Const(_) => 0,
            CoreOp::PairSwap => 1,
            CoreOp::Add => 2,
            CoreOp::SubDiff => 3,
            CoreOp::Min => 4,
            CoreOp::Max => 5,
            CoreOp::Clamp => 6,
            CoreOp::IfGt(_, _, _) => 7,
            CoreOp::SelectElem(_) => 8,
            CoreOp::ReverseAxis0 => 9,
            CoreOp::ReverseAxis1 => 10,
            CoreOp::Transpose => 11,
            CoreOp::LagAxis0 => 12,
            CoreOp::LagAxis1 => 13,
            CoreOp::SimMergeAxis0 => 14,
            CoreOp::SeedPerimeterZero => 15,
            CoreOp::SeedIndexNonZero => 16,
            CoreOp::FixedPointNbrEq => 17,
            CoreOp::FoldCountDistinct => 18,
            CoreOp::FoldSum => 19,
            CoreOp::WriteMaskZero => 20,
            CoreOp::WriteNonZero => 21,
            CoreOp::ModAddNonZero(_) => 22,
        }
    }

    pub fn encode(&self, out: &mut Vec<u8>) {
        out.push(self.tag());
        match *self {
            CoreOp::Const(v) => out.extend_from_slice(&v.to_le_bytes()),
            CoreOp::IfGt(t, a, b) => {
                out.extend_from_slice(&t.to_le_bytes());
                out.extend_from_slice(&a.to_le_bytes());
                out.extend_from_slice(&b.to_le_bytes());
            }
            CoreOp::SelectElem(i) => out.push(i),
            CoreOp::ModAddNonZero(m) => out.push(m),
            _ => {}
        }
    }

    pub fn decode(bytes: &[u8], cur: &mut usize) -> Result<Self, String> {
        if *cur >= bytes.len() {
            return Err("CoreOp truncated tag".into());
        }
        let tag = bytes[*cur];
        *cur += 1;
        let read_i32 = |c: &mut usize| -> Result<i32, String> {
            if *c + 4 > bytes.len() {
                return Err("CoreOp truncated i32".into());
            }
            let v = i32::from_le_bytes(bytes[*c..*c + 4].try_into().unwrap());
            *c += 4;
            Ok(v)
        };
        let read_u8 = |c: &mut usize| -> Result<u8, String> {
            if *c >= bytes.len() {
                return Err("CoreOp truncated u8".into());
            }
            let v = bytes[*c];
            *c += 1;
            Ok(v)
        };
        match tag {
            0 => Ok(CoreOp::Const(read_i32(cur)?)),
            1 => Ok(CoreOp::PairSwap),
            2 => Ok(CoreOp::Add),
            3 => Ok(CoreOp::SubDiff),
            4 => Ok(CoreOp::Min),
            5 => Ok(CoreOp::Max),
            6 => Ok(CoreOp::Clamp),
            7 => Ok(CoreOp::IfGt(read_i32(cur)?, read_i32(cur)?, read_i32(cur)?)),
            8 => Ok(CoreOp::SelectElem(read_u8(cur)?)),
            9 => Ok(CoreOp::ReverseAxis0),
            10 => Ok(CoreOp::ReverseAxis1),
            11 => Ok(CoreOp::Transpose),
            12 => Ok(CoreOp::LagAxis0),
            13 => Ok(CoreOp::LagAxis1),
            14 => Ok(CoreOp::SimMergeAxis0),
            15 => Ok(CoreOp::SeedPerimeterZero),
            16 => Ok(CoreOp::SeedIndexNonZero),
            17 => Ok(CoreOp::FixedPointNbrEq),
            18 => Ok(CoreOp::FoldCountDistinct),
            19 => Ok(CoreOp::FoldSum),
            20 => Ok(CoreOp::WriteMaskZero),
            21 => Ok(CoreOp::WriteNonZero),
            22 => Ok(CoreOp::ModAddNonZero(read_u8(cur)?)),
            _ => Err(format!("CoreOp invalid tag {tag}")),
        }
    }

    /// Map a `CoreOp` to its canonical policy slot (`0..NUM_POLICY_SLOTS`) for main-backbone
    /// proposal guidance (`BOS_LOOP_A_POLICY`) — strictly domain-general, zero task labels!
    pub fn policy_slot(self, obs_syms: &[u8]) -> usize {
        let sym_hi = obs_syms.last().copied().unwrap_or(2) as i32;
        let sym_lo = obs_syms.first().copied().unwrap_or(1) as i32;
        match self {
            CoreOp::ReverseAxis0 => 0,
            CoreOp::ReverseAxis1 => 1,
            CoreOp::Transpose => 2,
            CoreOp::LagAxis0 => 3,
            CoreOp::LagAxis1 => 4,
            CoreOp::SimMergeAxis0 => 5,
            CoreOp::SeedPerimeterZero => 6,
            CoreOp::SeedIndexNonZero => 7,
            CoreOp::FixedPointNbrEq => 8,
            CoreOp::FoldCountDistinct => 9,
            CoreOp::FoldSum => 10,
            CoreOp::PairSwap => 11,
            CoreOp::Add => 12,
            CoreOp::SubDiff => 13,
            CoreOp::Min => 14,
            CoreOp::Clamp => 15,
            CoreOp::WriteMaskZero => 16,
            CoreOp::WriteNonZero => 17,
            CoreOp::Const(1) => 18,
            CoreOp::ModAddNonZero(_) => 19,
            CoreOp::Const(_) => 20,
            CoreOp::IfGt(1, a, b) if a >= b || (a == sym_hi && b == sym_lo) => 21,
            CoreOp::IfGt(1, _, _) => 22,
            CoreOp::IfGt(_, _, _) | CoreOp::SelectElem(_) | CoreOp::Max => 23,
        }
    }
}

/// Unified bounded fuel-metered pure-integer execution state for ALL `CoreOp` conjectures
/// (2D spatial fields, temporal `ValleyFrontier` sensor windows, causal laws, and experiment plans!).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConjectureState {
    pub data: [i32; GRID_CELLS],
    pub aux: [i32; GRID_CELLS],
    pub acc: i32,
    pub alt: i32,
    pub fuel: u32,
    pub fuel_used: u32,
    pub halted_out_of_fuel: bool,
}

impl ConjectureState {
    pub fn from_grid(grid: [u8; GRID_CELLS], fuel: u32) -> Self {
        let mut data = [0i32; GRID_CELLS];
        for i in 0..GRID_CELLS {
            data[i] = grid[i] as i32;
        }
        Self {
            data,
            aux: [0i32; GRID_CELLS],
            acc: 0,
            alt: 0,
            fuel,
            fuel_used: 0,
            halted_out_of_fuel: false,
        }
    }

    /// Construct a `ConjectureState` directly from a temporal sensor window (`ValleyFrontier.Wrela`
    /// or any multi-channel unnamed sensor stream!) packing up to 5 ticks × 12 channels into `data`.
    pub fn from_sensor_window(
        window: &[ExpTickObs],
        actions: &[usize],
        usage: i32,
        rem_h: i32,
        fuel: u32,
    ) -> Self {
        let mut data = [0i32; GRID_CELLS];
        let mut aux = [0i32; GRID_CELLS];
        let max_ticks = (GRID_CELLS / EXP_SENSOR_CHANNELS).min(window.len());
        let start = window.len().saturating_sub(max_ticks);
        for (ti, obs) in window[start..].iter().enumerate() {
            for ch in 0..EXP_SENSOR_CHANNELS {
                data[ti * EXP_SENSOR_CHANNELS + ch] = obs.channels[ch];
            }
            if let Some(&a) = actions.get(start + ti) {
                aux[ti] = a as i32;
            }
        }
        Self {
            data,
            aux,
            acc: usage,
            alt: rem_h,
            fuel,
            fuel_used: 0,
            halted_out_of_fuel: false,
        }
    }

    #[inline]
    fn spend_fuel(&mut self, cost: u32) -> bool {
        if self.fuel < cost {
            self.fuel = 0;
            self.halted_out_of_fuel = true;
            return false;
        }
        self.fuel -= cost;
        self.fuel_used = self.fuel_used.saturating_add(cost);
        true
    }

    /// Execute ONE strictly domain-agnostic `CoreOp` with deterministic fuel metering.
    pub fn apply_op(&mut self, op: CoreOp) {
        if !self.spend_fuel(1) {
            return;
        }
        match op {
            CoreOp::Const(v) => {
                self.alt = self.acc;
                self.acc = v;
            }
            CoreOp::PairSwap => {
                core::mem::swap(&mut self.acc, &mut self.alt);
            }
            CoreOp::Add => {
                self.acc = self.acc.saturating_add(self.alt);
            }
            CoreOp::SubDiff => {
                self.acc = self.acc.saturating_sub(self.alt);
            }
            CoreOp::Min => {
                self.acc = self.acc.min(self.alt);
            }
            CoreOp::Max => {
                self.acc = self.acc.max(self.alt);
            }
            CoreOp::Clamp => {
                let hi = self.alt.max(0);
                self.acc = self.acc.clamp(0, hi);
            }
            CoreOp::IfGt(thresh, then_v, else_v) => {
                self.acc = if self.acc > thresh { then_v } else { else_v };
            }
            CoreOp::SelectElem(idx) => {
                self.alt = self.acc;
                self.acc = self.data[(idx as usize) % GRID_CELLS];
            }
            CoreOp::ReverseAxis0 => {
                let src = self.data;
                let mut dst = [0i32; GRID_CELLS];
                for r in 0..GRID_SIDE {
                    for c in 0..GRID_SIDE {
                        dst[r * GRID_SIDE + (GRID_SIDE - 1 - c)] = src[r * GRID_SIDE + c];
                    }
                }
                self.data = dst;
            }
            CoreOp::ReverseAxis1 => {
                let src = self.data;
                let mut dst = [0i32; GRID_CELLS];
                for r in 0..GRID_SIDE {
                    for c in 0..GRID_SIDE {
                        dst[(GRID_SIDE - 1 - r) * GRID_SIDE + c] = src[r * GRID_SIDE + c];
                    }
                }
                self.data = dst;
            }
            CoreOp::Transpose => {
                let src = self.data;
                let mut dst = [0i32; GRID_CELLS];
                for r in 0..GRID_SIDE {
                    for c in 0..GRID_SIDE {
                        dst[c * GRID_SIDE + r] = src[r * GRID_SIDE + c];
                    }
                }
                self.data = dst;
            }
            CoreOp::LagAxis0 => {
                let src = self.data;
                let mut dst = [0i32; GRID_CELLS];
                for r in 0..GRID_SIDE {
                    for c in 0..(GRID_SIDE - 1) {
                        dst[r * GRID_SIDE + (c + 1)] = src[r * GRID_SIDE + c];
                    }
                }
                self.data = dst;
            }
            CoreOp::LagAxis1 => {
                let src = self.data;
                let mut dst = [0i32; GRID_CELLS];
                for r in 0..(GRID_SIDE - 1) {
                    for c in 0..GRID_SIDE {
                        dst[(r + 1) * GRID_SIDE + c] = src[r * GRID_SIDE + c];
                    }
                }
                self.data = dst;
            }
            CoreOp::SimMergeAxis0 => {
                let src = self.data;
                let mut dst = [0i32; GRID_CELLS];
                for r in 0..GRID_SIDE {
                    for c in 0..GRID_SIDE {
                        let v = src[r * GRID_SIDE + c];
                        if v != 0 {
                            dst[r * GRID_SIDE + c] = v;
                            dst[r * GRID_SIDE + (GRID_SIDE - 1 - c)] = v;
                        }
                    }
                }
                self.data = dst;
            }
            CoreOp::SeedPerimeterZero => {
                let mut mask = [0i32; GRID_CELLS];
                for r in 0..GRID_SIDE {
                    for c in 0..GRID_SIDE {
                        if r == 0 || r + 1 == GRID_SIDE || c == 0 || c + 1 == GRID_SIDE {
                            let idx = r * GRID_SIDE + c;
                            if self.data[idx] == 0 {
                                mask[idx] = 1;
                            }
                        }
                    }
                }
                self.aux = mask;
            }
            CoreOp::SeedIndexNonZero => {
                let mut labels = [0i32; GRID_CELLS];
                for i in 0..GRID_CELLS {
                    if self.data[i] != 0 {
                        labels[i] = (i + 1) as i32;
                    }
                }
                self.aux = labels;
            }
            CoreOp::FixedPointNbrEq => {
                // Fuel-bounded relaxation: propagate min positive `aux` across 4-adjacent
                // neighbors sharing equal zero/non-zero predicate `(data[i] != 0) == (data[j] != 0)`.
                for _iter in 0..GRID_CELLS {
                    if !self.spend_fuel(1) {
                        break;
                    }
                    let mut changed = false;
                    let cur_aux = self.aux;
                    for r in 0..GRID_SIDE {
                        for c in 0..GRID_SIDE {
                            let idx = r * GRID_SIDE + c;
                            let nz = self.data[idx] != 0;
                            let mut best = cur_aux[idx];
                            let nbrs = [
                                if r > 0 { Some((r - 1) * GRID_SIDE + c) } else { None },
                                if r + 1 < GRID_SIDE { Some((r + 1) * GRID_SIDE + c) } else { None },
                                if c > 0 { Some(r * GRID_SIDE + (c - 1)) } else { None },
                                if c + 1 < GRID_SIDE { Some(r * GRID_SIDE + (c + 1)) } else { None },
                            ];
                            for n in nbrs.into_iter().flatten() {
                                if (self.data[n] != 0) == nz {
                                    let nv = cur_aux[n];
                                    if nv > 0 && (best == 0 || nv < best) {
                                        best = nv;
                                    }
                                }
                            }
                            if best != cur_aux[idx] {
                                self.aux[idx] = best;
                                changed = true;
                            }
                        }
                    }
                    if !changed {
                        break;
                    }
                }
            }
            CoreOp::FoldCountDistinct => {
                let mut seen = [0i32; GRID_CELLS];
                let mut count = 0usize;
                for &v in &self.aux {
                    if v <= 0 {
                        continue;
                    }
                    if !seen[..count].contains(&v) {
                        seen[count] = v;
                        count += 1;
                    }
                }
                self.alt = self.acc;
                self.acc = count as i32;
            }
            CoreOp::FoldSum => {
                let mut s: i32 = 0;
                for &v in &self.data {
                    s = s.saturating_add(v);
                }
                self.alt = self.acc;
                self.acc = s;
            }
            CoreOp::WriteMaskZero => {
                let val = self.acc;
                for i in 0..GRID_CELLS {
                    if self.data[i] == 0 && self.aux[i] == 0 {
                        self.data[i] = val;
                    }
                }
            }
            CoreOp::WriteNonZero => {
                let val = self.acc;
                for i in 0..GRID_CELLS {
                    if self.data[i] != 0 {
                        self.data[i] = val;
                    }
                }
            }
            CoreOp::ModAddNonZero(modulus) => {
                let m = (modulus as i32).max(1);
                let delta = self.acc.rem_euclid(m);
                for v in &mut self.data {
                    if *v != 0 {
                        *v = ((*v - 1 + delta).rem_euclid(m)) + 1;
                    }
                }
            }
        }
    }

    pub fn apply_program(&mut self, ops: &[CoreOp]) {
        for &op in ops {
            if self.halted_out_of_fuel {
                break;
            }
            self.apply_op(op);
        }
    }

    pub fn to_grid(&self) -> [u8; GRID_CELLS] {
        let mut out = [0u8; GRID_CELLS];
        for i in 0..GRID_CELLS {
            out[i] = self.data[i].clamp(0, (GRID_COLORS - 1) as i32) as u8;
        }
        out
    }
}

/// Apply a unified `CoreOp` program to an `8x8` spatial grid via the bounded fuel-metered VM!
pub fn apply_grid_program(ops: &[CoreOp], query: &[u8; GRID_CELLS]) -> [u8; GRID_CELLS] {
    let mut st = ConjectureState::from_grid(*query, DEFAULT_CONJECTURE_FUEL);
    st.apply_program(ops);
    st.to_grid()
}

/// Evaluate a candidate `CoreOp` program strictly on in-episode demonstration pairs `(demo_in, demo_out)`
/// -> pure-integer Q12 balanced accuracy (`4096 == 100.0%` exact match across ALL cells of ALL demos!).
/// Uses balanced `(all_cells + foreground_cells) / 2` for partial scores so constant-color guesses on
/// sparse grids cannot masquerade as 99% solved and starve multi-step synthesis. NEVER inspects held-out queries!
pub fn eval_program_on_demos(
    ops: &[CoreOp],
    demos: &[([u8; GRID_CELLS], [u8; GRID_CELLS])],
) -> i32 {
    if demos.is_empty() {
        return 0;
    }
    let mut matched_cells: i64 = 0;
    let total_cells = (demos.len() * GRID_CELLS) as i64;
    let mut fg_matched: i64 = 0;
    let mut fg_total: i64 = 0;
    for &(inp, tgt) in demos {
        let pred = apply_grid_program(ops, &inp);
        for i in 0..GRID_CELLS {
            if pred[i] == tgt[i] {
                matched_cells += 1;
            }
            if tgt[i] != 0 || pred[i] != 0 {
                fg_total += 1;
                if pred[i] == tgt[i] {
                    fg_matched += 1;
                }
            }
        }
    }
    if matched_cells == total_cells {
        return Q12_ONE;
    }
    let all_q12 = (matched_cells * Q12_ONE as i64) / total_cells;
    let fg_q12 = if fg_total > 0 {
        (fg_matched * Q12_ONE as i64) / fg_total
    } else {
        Q12_ONE as i64
    };
    (((all_q12 + fg_q12) / 2) as i32).min(Q12_ONE - 1)
}

/// Compute a 16-dimensional pure-integer structural signature of a set of `(input, output)` grid
/// demonstrations (used strictly for content-addressed `KBank` retrieval and `SensoryPacket`
/// summary; zero task labels!).
pub fn demo_structural_signature(demos: &[([u8; GRID_CELLS], [u8; GRID_CELLS])]) -> [i16; 16] {
    if demos.is_empty() {
        return [0i16; 16];
    }
    let mut acc = [0i64; 16];
    let n = demos.len() as i64;
    for &(inp, out) in demos {
        let mut in_nz = 0i64;
        let mut out_nz = 0i64;
        let mut preserved_nz = 0i64;
        let mut zero_to_nz = 0i64;
        let mut nz_recolored = 0i64;
        let mut out_uniform_col = true;
        let mut first_nz_col = 0u8;
        let mut out_col_hist = [0i64; GRID_COLORS];
        let mut h_sym_match = 0i64;
        let mut v_sym_match = 0i64;
        for r in 0..GRID_SIDE {
            for c in 0..GRID_SIDE {
                let idx = r * GRID_SIDE + c;
                let a = inp[idx];
                let b = out[idx];
                if a != 0 {
                    in_nz += 1;
                }
                if b != 0 {
                    out_nz += 1;
                    out_col_hist[(b as usize).min(GRID_COLORS - 1)] += 1;
                    if first_nz_col == 0 {
                        first_nz_col = b;
                    } else if b != first_nz_col {
                        out_uniform_col = false;
                    }
                }
                if a != 0 && b == a {
                    preserved_nz += 1;
                }
                if a == 0 && b != 0 {
                    zero_to_nz += 1;
                }
                if a != 0 && b != 0 && b != a {
                    nz_recolored += 1;
                }
                if out[r * GRID_SIDE + (GRID_SIDE - 1 - c)] == inp[idx] {
                    h_sym_match += 1;
                }
                if out[(GRID_SIDE - 1 - r) * GRID_SIDE + c] == inp[idx] {
                    v_sym_match += 1;
                }
            }
        }
        let mut border_zero_filled = 0i64;
        for r in 0..GRID_SIDE {
            for c in 0..GRID_SIDE {
                if r == 0 || r + 1 == GRID_SIDE || c == 0 || c + 1 == GRID_SIDE {
                    let idx = r * GRID_SIDE + c;
                    if inp[idx] == 0 && out[idx] != 0 {
                        border_zero_filled += 1;
                    }
                }
            }
        }
        acc[0] += (out_nz - in_nz) * 32;
        acc[1] += preserved_nz * 32;
        acc[2] += zero_to_nz * 32;
        acc[3] += nz_recolored * 32;
        acc[4] += if out_uniform_col && out_nz > 0 { 1024 } else { -1024 };
        acc[5] += if zero_to_nz > 0 && border_zero_filled == 0 { 1024 } else { -1024 };
        acc[6] += (h_sym_match - 32) * 32;
        acc[7] += (v_sym_match - 32) * 32;
        acc[8] += if in_nz == out_nz && nz_recolored == in_nz && in_nz > 0 { 1024 } else { -1024 };
        acc[9] += out_col_hist[1] * 32;
        acc[10] += out_col_hist[2] * 32;
        acc[11] += out_col_hist[3] * 32;
        acc[12] += out_col_hist[4] * 32;
        acc[13] += out_col_hist[5] * 32;
        acc[14] += if preserved_nz == in_nz && zero_to_nz > 0 { 1024 } else { -1024 };
        acc[15] += in_nz * 32;
    }
    let mut sig = [0i16; 16];
    for i in 0..16 {
        sig[i] = (acc[i] / n).clamp(-32000, 32000) as i16;
    }
    sig
}

/// Pure-integer cosine-like similarity in Q12 (`-4096..=+4096`) between two 16D signatures.
#[inline]
pub fn sig_similarity_q12(a: &[i16; 16], b: &[i16; 16]) -> i32 {
    let mut dot: i64 = 0;
    let mut na: i64 = 0;
    let mut nb: i64 = 0;
    for i in 0..16 {
        let va = a[i] as i64;
        let vb = b[i] as i64;
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    let denom = isqrt_u64((na as u64).saturating_mul(nb as u64)).max(1) as i64;
    ((dot * Q12_ONE as i64) / denom).clamp(-Q12_ONE as i64, Q12_ONE as i64) as i32
}

/// One persistent compiled concept/conjecture stored in `KBank` (unified across spatial programs,
/// causal physical laws, costly experiment policies, and village observations!).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KBankConcept {
    pub id: u32,
    pub label: String,
    /// `0 = SpatialProgram`, `1 = CausalPhysicalLaw`, `2 = ExperimentPolicy`, `3 = VillageObservation`
    pub source_domain: u8,
    pub ops: Vec<CoreOp>,
    pub demo_signature: [i16; 16],
    pub strength_q12: i32,
    pub reuse_count: u32,
    pub compiled_tick: u64,
}

/// `#281` Zeigarnik unresolved-tension scratch entry held in working memory until solved &
/// compiled into `KBank` (and then actively forgotten!).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnresolvedTension {
    pub id: u32,
    pub demos: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])>,
    pub demo_signature: [i16; 16],
    pub best_partial_q12: i32,
    pub tension_q12: i32, // 4096 - best_partial_q12
    pub attempts: u32,
    pub created_tick: u64,
}

/// Explicit competing hypothesis tracked inside `KBank` alongside its score, falsification status,
/// and exact `CoreOp` conjecture program (persisted inside `WMIND01`'s `b"KBNK"` block!).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompetingHypothesis {
    pub id: u32,
    pub label: String,
    pub domain: u8,
    pub ops: Vec<CoreOp>,
    pub score_q12: i32,
    pub counterexample_count: u32,
    pub falsified: bool,
    pub created_tick: u64,
}

/// Explicit counterexample witnessing why a competing hypothesis (or superseded conjecture) failed
/// on a concrete physical or spatial episode (persisted inside `WMIND01`'s `b"KBNK"` block!).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CounterexampleRecord {
    pub id: u32,
    pub hypothesis_id: u32,
    pub domain: u8,
    pub episode_idx: u32,
    pub predicted_val: i32,
    pub observed_val: i32,
    pub input_digest: [i16; 8],
    pub recorded_tick: u64,
}

/// Pending memoized Loop A solution queued for Mechanism #2 Compute-Weighted Sleep Compilation
/// (`Memoize -> Refactor -> Forget`), prioritized strictly by `rollouts_spent * mdl_gain_q8`!
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComputeWeightedSleepEntry {
    pub id: u32,
    pub demos: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])>,
    pub ops: Vec<CoreOp>,
    pub rollouts_spent: u32,
    pub mdl_gain_q8: u32,
    pub priority_weight: u64,
    pub concept_id: u32,
}

/// Persistent pure-integer unified `KBank` concept library + competing hypotheses + counterexamples
/// + `#281` Zeigarnik tension queue + Mechanism #2 compute-weighted sleep compilation queue!
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KBank {
    pub concepts: Vec<KBankConcept>,
    pub tensions: Vec<UnresolvedTension>,
    pub competing_hypotheses: Vec<CompetingHypothesis>,
    pub counterexamples: Vec<CounterexampleRecord>,
    pub sleep_compile_queue: Vec<ComputeWeightedSleepEntry>,
    pub next_concept_id: u32,
    pub next_tension_id: u32,
    pub next_hypothesis_id: u32,
    pub next_counterexample_id: u32,
    pub compiled_count: u64,
    pub forgotten_count: u64,
    pub incubation_solves: u64,
    pub distilled_count: u64,
    pub o1_graduated_count: u64,
    pub tick: u64,
}

impl Default for KBank {
    fn default() -> Self {
        Self::new()
    }
}

impl KBank {
    pub fn new() -> Self {
        Self {
            concepts: Vec::new(),
            tensions: Vec::new(),
            competing_hypotheses: Vec::new(),
            counterexamples: Vec::new(),
            sleep_compile_queue: Vec::new(),
            next_concept_id: 1,
            next_tension_id: 1,
            next_hypothesis_id: 1,
            next_counterexample_id: 1,
            compiled_count: 0,
            forgotten_count: 0,
            incubation_solves: 0,
            distilled_count: 0,
            o1_graduated_count: 0,
            tick: 0,
        }
    }

    pub fn active_concepts(&self) -> usize {
        self.concepts.len()
    }

    pub fn compiled_count(&self) -> u64 {
        self.compiled_count
    }

    pub fn forgotten_count(&self) -> u64 {
        self.forgotten_count
    }

    pub fn unresolved_tension_count(&self) -> usize {
        self.tensions.len()
    }

    pub fn competing_hypothesis_count(&self) -> usize {
        self.competing_hypotheses.len()
    }

    pub fn counterexample_count(&self) -> usize {
        self.counterexamples.len()
    }

    pub fn concept_summaries(&self) -> Vec<(u32, String, i32, u32)> {
        self.concepts
            .iter()
            .map(|c| (c.id, c.label.clone(), c.strength_q12, c.reuse_count))
            .collect()
    }

    /// Compile (or reinforce if identical `ops` already exist) a reusable pure-integer concept
    /// into `KBank`! Preserves the locked `#379` signature `(Option<String>, u8, Vec<CoreOp>, [i16; 16])`.
    pub fn compile_concept(
        &mut self,
        label: Option<String>,
        source_domain: u8,
        ops: Vec<CoreOp>,
        demo_signature: [i16; 16],
    ) -> u32 {
        self.tick += 1;
        if !ops.is_empty() {
            if let Some(existing) = self
                .concepts
                .iter_mut()
                .find(|c| c.source_domain == source_domain && c.ops == ops)
            {
                existing.strength_q12 = (existing.strength_q12 + 512).min(32768);
                existing.reuse_count += 1;
                return existing.id;
            }
        }
        if self.concepts.len() >= KBANK_MAX_CONCEPTS {
            if let Some((ev_idx, _)) = self
                .concepts
                .iter()
                .enumerate()
                .min_by_key(|(_, c)| (c.strength_q12, c.reuse_count))
            {
                self.concepts.remove(ev_idx);
            }
        }
        let id = self.next_concept_id;
        self.next_concept_id += 1;
        let tag = label.unwrap_or_else(|| format!("kb_c{:03}_d{}_len{}", id, source_domain, ops.len()));
        self.concepts.push(KBankConcept {
            id,
            label: tag,
            source_domain,
            ops,
            demo_signature,
            strength_q12: Q12_ONE,
            reuse_count: 1,
            compiled_tick: self.tick,
        });
        self.compiled_count += 1;
        id
    }

    /// Record a competing hypothesis in `KBank` (for causal, experiment, or spatial falsification).
    pub fn record_competing_hypothesis(
        &mut self,
        label: String,
        domain: u8,
        ops: Vec<CoreOp>,
        score_q12: i32,
        falsified: bool,
    ) -> u32 {
        self.tick += 1;
        if self.competing_hypotheses.len() >= KBANK_MAX_HYPOTHESES {
            self.competing_hypotheses.remove(0);
        }
        let id = self.next_hypothesis_id;
        self.next_hypothesis_id += 1;
        self.competing_hypotheses.push(CompetingHypothesis {
            id,
            label,
            domain,
            ops,
            score_q12,
            counterexample_count: 0,
            falsified,
            created_tick: self.tick,
        });
        id
    }

    /// Record a concrete falsifying counterexample against `hypothesis_id` in `KBank`.
    pub fn record_counterexample(
        &mut self,
        hypothesis_id: u32,
        domain: u8,
        episode_idx: u32,
        predicted_val: i32,
        observed_val: i32,
        input_digest: [i16; 8],
    ) -> u32 {
        self.tick += 1;
        if let Some(h) = self
            .competing_hypotheses
            .iter_mut()
            .find(|h| h.id == hypothesis_id)
        {
            h.counterexample_count = h.counterexample_count.saturating_add(1);
            h.falsified = true;
        }
        if self.counterexamples.len() >= KBANK_MAX_COUNTEREXAMPLES {
            self.counterexamples.remove(0);
        }
        let id = self.next_counterexample_id;
        self.next_counterexample_id += 1;
        self.counterexamples.push(CounterexampleRecord {
            id,
            hypothesis_id,
            domain,
            episode_idx,
            predicted_val,
            observed_val,
            input_digest,
            recorded_tick: self.tick,
        });
        id
    }

    /// Record an unresolved Zeigarnik tension (`#281`) when awake deliberation did not reach
    /// exact 100% demonstration match.
    pub fn record_unresolved_tension(
        &mut self,
        demos: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])>,
        best_partial_q12: i32,
    ) -> u32 {
        self.tick += 1;
        let sig = demo_structural_signature(&demos);
        let tension_q12 = (Q12_ONE - best_partial_q12).clamp(1, Q12_ONE);
        if self.tensions.len() >= KBANK_MAX_TENSIONS {
            if let Some((min_idx, _)) = self
                .tensions
                .iter()
                .enumerate()
                .min_by_key(|(_, t)| t.tension_q12)
            {
                self.tensions.remove(min_idx);
            }
        }
        let id = self.next_tension_id;
        self.next_tension_id += 1;
        self.tensions.push(UnresolvedTension {
            id,
            demos,
            demo_signature: sig,
            best_partial_q12,
            tension_q12,
            attempts: 1,
            created_tick: self.tick,
        });
        id
    }

    /// Active forgetting (`#281`): drop any working-memory `UnresolvedTension` entry whose demos
    /// are now solved 100% by compiled `ops`, incrementing `forgotten_count`.
    pub fn actively_forget_resolved(&mut self, ops: &[CoreOp]) -> usize {
        let before = self.tensions.len();
        self.tensions
            .retain(|t| eval_program_on_demos(ops, &t.demos) < Q12_ONE);
        let dropped = before.saturating_sub(self.tensions.len());
        self.forgotten_count += dropped as u64;
        dropped
    }

    /// Idle micro-incubation step (`#281`): pick the highest-tension unresolved problem, run
    /// unified type-directed PUCT-MCTS deliberation (guided directly by `mind`'s main SSM+MoE
    /// backbone when `use_backbone_prior == true`, or pure Uniform priors when `false`), and if
    /// solved 100%, compile the abstraction into `KBank`, record `ReplayEpisode` distillation
    /// traces into `mind.memory`, and actively forget the raw working-memory tension trace!
    pub fn idle_micro_incubate(
        &mut self,
        mut mind: Option<&mut BlanketEnforcedResident>,
        budget_rollouts: usize,
    ) -> bool {
        if self.tensions.is_empty() {
            return false;
        }
        let best_idx = self
            .tensions
            .iter()
            .enumerate()
            .max_by_key(|(_, t)| t.tension_q12)
            .map(|(i, _)| i)
            .unwrap();
        let demos = self.tensions[best_idx].demos.clone();
        self.tensions[best_idx].attempts += 1;

        let use_backbone = mind
            .as_ref()
            .map(|m| m.sleep_epochs > 0 && self.distilled_count > 0)
            .unwrap_or(false);
        let out = if use_backbone {
            let guided_budget = (budget_rollouts / 2).max(16);
            let guided = deliberate_unified_puct_mcts(
                &demos,
                self,
                mind.as_deref_mut(),
                guided_budget,
                true,
                true,
            );
            if guided.demo_score_q12 == Q12_ONE {
                guided
            } else {
                // Broaden to unbiased Uniform exploration if prior-guided search did not close
                // an out-of-distribution tension (prevents prior tunnel vision!).
                let rem = budget_rollouts.saturating_sub(guided_budget).max(1);
                let unif = deliberate_unified_puct_mcts(&demos, self, None, rem, true, false);
                if unif.demo_score_q12 >= guided.demo_score_q12 {
                    unif
                } else {
                    guided
                }
            }
        } else {
            deliberate_unified_puct_mcts(&demos, self, None, budget_rollouts, true, false)
        };
        if out.demo_score_q12 == Q12_ONE && !out.best_ops.is_empty() {
            let sig = demo_structural_signature(&demos);
            self.compile_concept(
                None,
                ConjectureDomain::SpatialProgram.to_u8(),
                out.best_ops.clone(),
                sig,
            );
            if let Some(m) = mind {
                record_spatial_distillation_episodes(m, &demos, &out.best_ops, 2);
                self.distilled_count += 1;
            }
            self.actively_forget_resolved(&out.best_ops);
            self.incubation_solves += 1;
            true
        } else {
            if out.demo_score_q12 > self.tensions[best_idx].best_partial_q12 {
                self.tensions[best_idx].best_partial_q12 = out.demo_score_q12;
                self.tensions[best_idx].tension_q12 = (Q12_ONE - out.demo_score_q12).max(1);
            }
            false
        }
    }

    /// Serialize `KBank` into a deterministic pure-integer byte stream (`b"KBNK"` v2 inside `WMIND01`).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"KBNK");
        out.extend_from_slice(&2u32.to_le_bytes()); // format version 2 (unified CoreOp + hypotheses + counterexamples)
        out.extend_from_slice(&self.next_concept_id.to_le_bytes());
        out.extend_from_slice(&self.next_tension_id.to_le_bytes());
        out.extend_from_slice(&self.next_hypothesis_id.to_le_bytes());
        out.extend_from_slice(&self.next_counterexample_id.to_le_bytes());
        out.extend_from_slice(&self.compiled_count.to_le_bytes());
        out.extend_from_slice(&self.forgotten_count.to_le_bytes());
        out.extend_from_slice(&self.incubation_solves.to_le_bytes());
        out.extend_from_slice(&self.distilled_count.to_le_bytes());
        out.extend_from_slice(&self.tick.to_le_bytes());

        out.extend_from_slice(&(self.concepts.len() as u32).to_le_bytes());
        for c in &self.concepts {
            out.extend_from_slice(&c.id.to_le_bytes());
            let lb = c.label.as_bytes();
            out.extend_from_slice(&(lb.len() as u32).to_le_bytes());
            out.extend_from_slice(lb);
            out.push(c.source_domain);
            out.extend_from_slice(&(c.ops.len() as u32).to_le_bytes());
            for op in &c.ops {
                op.encode(&mut out);
            }
            for &s in &c.demo_signature {
                out.extend_from_slice(&s.to_le_bytes());
            }
            out.extend_from_slice(&c.strength_q12.to_le_bytes());
            out.extend_from_slice(&c.reuse_count.to_le_bytes());
            out.extend_from_slice(&c.compiled_tick.to_le_bytes());
        }

        out.extend_from_slice(&(self.tensions.len() as u32).to_le_bytes());
        for t in &self.tensions {
            out.extend_from_slice(&t.id.to_le_bytes());
            out.extend_from_slice(&(t.demos.len() as u32).to_le_bytes());
            for &(inp, out_g) in &t.demos {
                out.extend_from_slice(&inp);
                out.extend_from_slice(&out_g);
            }
            for &s in &t.demo_signature {
                out.extend_from_slice(&s.to_le_bytes());
            }
            out.extend_from_slice(&t.best_partial_q12.to_le_bytes());
            out.extend_from_slice(&t.tension_q12.to_le_bytes());
            out.extend_from_slice(&t.attempts.to_le_bytes());
            out.extend_from_slice(&t.created_tick.to_le_bytes());
        }

        out.extend_from_slice(&(self.competing_hypotheses.len() as u32).to_le_bytes());
        for h in &self.competing_hypotheses {
            out.extend_from_slice(&h.id.to_le_bytes());
            let lb = h.label.as_bytes();
            out.extend_from_slice(&(lb.len() as u32).to_le_bytes());
            out.extend_from_slice(lb);
            out.push(h.domain);
            out.extend_from_slice(&(h.ops.len() as u32).to_le_bytes());
            for op in &h.ops {
                op.encode(&mut out);
            }
            out.extend_from_slice(&h.score_q12.to_le_bytes());
            out.extend_from_slice(&h.counterexample_count.to_le_bytes());
            out.push(h.falsified as u8);
            out.extend_from_slice(&h.created_tick.to_le_bytes());
        }

        out.extend_from_slice(&(self.counterexamples.len() as u32).to_le_bytes());
        for ce in &self.counterexamples {
            out.extend_from_slice(&ce.id.to_le_bytes());
            out.extend_from_slice(&ce.hypothesis_id.to_le_bytes());
            out.push(ce.domain);
            out.extend_from_slice(&ce.episode_idx.to_le_bytes());
            out.extend_from_slice(&ce.predicted_val.to_le_bytes());
            out.extend_from_slice(&ce.observed_val.to_le_bytes());
            for &d in &ce.input_digest {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&ce.recorded_tick.to_le_bytes());
        }
        out
    }

    /// Fail-closed deserialization of `KBank` bytes (supports both v2 unified & legacy v1!).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 8 || &bytes[0..4] != b"KBNK" {
            return Err("KBank bad magic".into());
        }
        let mut cur = 4usize;
        let read_u32 = |c: &mut usize| -> Result<u32, String> {
            if *c + 4 > bytes.len() {
                return Err("KBank truncated u32".into());
            }
            let v = u32::from_le_bytes(bytes[*c..*c + 4].try_into().unwrap());
            *c += 4;
            Ok(v)
        };
        let read_u64 = |c: &mut usize| -> Result<u64, String> {
            if *c + 8 > bytes.len() {
                return Err("KBank truncated u64".into());
            }
            let v = u64::from_le_bytes(bytes[*c..*c + 8].try_into().unwrap());
            *c += 8;
            Ok(v)
        };
        let read_i32 = |c: &mut usize| -> Result<i32, String> { Ok(read_u32(c)? as i32) };
        let read_i16 = |c: &mut usize| -> Result<i16, String> {
            if *c + 2 > bytes.len() {
                return Err("KBank truncated i16".into());
            }
            let v = i16::from_le_bytes(bytes[*c..*c + 2].try_into().unwrap());
            *c += 2;
            Ok(v)
        };
        let ver = read_u32(&mut cur)?;
        if ver != 1 && ver != 2 {
            return Err(format!("KBank unsupported version {ver}"));
        }

        let next_concept_id = read_u32(&mut cur)?;
        let next_tension_id = read_u32(&mut cur)?;
        let (next_hypothesis_id, next_counterexample_id) = if ver == 2 {
            (read_u32(&mut cur)?, read_u32(&mut cur)?)
        } else {
            (1, 1)
        };
        let compiled_count = read_u64(&mut cur)?;
        let forgotten_count = read_u64(&mut cur)?;
        let incubation_solves = read_u64(&mut cur)?;
        let distilled_count = if ver == 2 { read_u64(&mut cur)? } else { 0 };
        let tick = read_u64(&mut cur)?;

        let n_concepts = read_u32(&mut cur)? as usize;
        if n_concepts > KBANK_MAX_CONCEPTS * 4 {
            return Err("KBank concept count out of bounds".into());
        }
        let mut concepts = Vec::with_capacity(n_concepts);
        for _ in 0..n_concepts {
            let id = read_u32(&mut cur)?;
            let llen = read_u32(&mut cur)? as usize;
            if cur + llen + 1 > bytes.len() {
                return Err("KBank truncated concept label".into());
            }
            let label = String::from_utf8(bytes[cur..cur + llen].to_vec())
                .map_err(|_| "KBank invalid UTF-8 label".to_string())?;
            cur += llen;
            let source_domain = bytes[cur];
            cur += 1;
            let n_ops = read_u32(&mut cur)? as usize;
            let mut ops = Vec::with_capacity(n_ops);
            if ver == 2 {
                for _ in 0..n_ops {
                    ops.push(CoreOp::decode(bytes, &mut cur)?);
                }
            } else {
                // Legacy v1 compatibility fallback (skip old single-byte op codes into empty/migrated)
                if cur + n_ops > bytes.len() {
                    return Err("KBank v1 truncated ops".into());
                }
                for &code in &bytes[cur..cur + n_ops] {
                    if let Some(migrated) = migrate_legacy_v1_op(code) {
                        ops.extend_from_slice(migrated);
                    }
                }
                cur += n_ops;
            }
            let mut demo_signature = [0i16; 16];
            for s in &mut demo_signature {
                *s = read_i16(&mut cur)?;
            }
            let strength_q12 = read_i32(&mut cur)?;
            let reuse_count = read_u32(&mut cur)?;
            let compiled_tick = read_u64(&mut cur)?;
            concepts.push(KBankConcept {
                id,
                label,
                source_domain,
                ops,
                demo_signature,
                strength_q12,
                reuse_count,
                compiled_tick,
            });
        }

        let n_tensions = read_u32(&mut cur)? as usize;
        if n_tensions > KBANK_MAX_TENSIONS * 4 {
            return Err("KBank tension count out of bounds".into());
        }
        let mut tensions = Vec::with_capacity(n_tensions);
        for _ in 0..n_tensions {
            let id = read_u32(&mut cur)?;
            let n_demos = read_u32(&mut cur)? as usize;
            let mut demos = Vec::with_capacity(n_demos);
            for _ in 0..n_demos {
                if cur + GRID_CELLS * 2 > bytes.len() {
                    return Err("KBank truncated tension demo".into());
                }
                let mut inp = [0u8; GRID_CELLS];
                let mut out_g = [0u8; GRID_CELLS];
                inp.copy_from_slice(&bytes[cur..cur + GRID_CELLS]);
                cur += GRID_CELLS;
                out_g.copy_from_slice(&bytes[cur..cur + GRID_CELLS]);
                cur += GRID_CELLS;
                demos.push((inp, out_g));
            }
            let mut demo_signature = [0i16; 16];
            for s in &mut demo_signature {
                *s = read_i16(&mut cur)?;
            }
            let best_partial_q12 = read_i32(&mut cur)?;
            let tension_q12 = read_i32(&mut cur)?;
            let attempts = read_u32(&mut cur)?;
            let created_tick = read_u64(&mut cur)?;
            tensions.push(UnresolvedTension {
                id,
                demos,
                demo_signature,
                best_partial_q12,
                tension_q12,
                attempts,
                created_tick,
            });
        }

        let mut competing_hypotheses = Vec::new();
        let mut counterexamples = Vec::new();
        if ver == 2 {
            let n_hyp = read_u32(&mut cur)? as usize;
            if n_hyp > KBANK_MAX_HYPOTHESES * 4 {
                return Err("KBank competing_hypotheses count out of bounds".into());
            }
            competing_hypotheses.reserve(n_hyp);
            for _ in 0..n_hyp {
                let id = read_u32(&mut cur)?;
                let llen = read_u32(&mut cur)? as usize;
                if cur + llen + 1 > bytes.len() {
                    return Err("KBank truncated hypothesis label".into());
                }
                let label = String::from_utf8(bytes[cur..cur + llen].to_vec())
                    .map_err(|_| "KBank invalid UTF-8 hypothesis label".to_string())?;
                cur += llen;
                let domain = bytes[cur];
                cur += 1;
                let n_ops = read_u32(&mut cur)? as usize;
                let mut ops = Vec::with_capacity(n_ops);
                for _ in 0..n_ops {
                    ops.push(CoreOp::decode(bytes, &mut cur)?);
                }
                let score_q12 = read_i32(&mut cur)?;
                let counterexample_count = read_u32(&mut cur)?;
                if cur >= bytes.len() {
                    return Err("KBank truncated hypothesis falsified flag".into());
                }
                let falsified = bytes[cur] != 0;
                cur += 1;
                let created_tick = read_u64(&mut cur)?;
                competing_hypotheses.push(CompetingHypothesis {
                    id,
                    label,
                    domain,
                    ops,
                    score_q12,
                    counterexample_count,
                    falsified,
                    created_tick,
                });
            }

            let n_ce = read_u32(&mut cur)? as usize;
            if n_ce > KBANK_MAX_COUNTEREXAMPLES * 4 {
                return Err("KBank counterexamples count out of bounds".into());
            }
            counterexamples.reserve(n_ce);
            for _ in 0..n_ce {
                let id = read_u32(&mut cur)?;
                let hypothesis_id = read_u32(&mut cur)?;
                if cur >= bytes.len() {
                    return Err("KBank truncated counterexample domain".into());
                }
                let domain = bytes[cur];
                cur += 1;
                let episode_idx = read_u32(&mut cur)?;
                let predicted_val = read_i32(&mut cur)?;
                let observed_val = read_i32(&mut cur)?;
                let mut input_digest = [0i16; 8];
                for d in &mut input_digest {
                    *d = read_i16(&mut cur)?;
                }
                let recorded_tick = read_u64(&mut cur)?;
                counterexamples.push(CounterexampleRecord {
                    id,
                    hypothesis_id,
                    domain,
                    episode_idx,
                    predicted_val,
                    observed_val,
                    input_digest,
                    recorded_tick,
                });
            }
        }

        if cur != bytes.len() {
            return Err("KBank trailing bytes".into());
        }
        Ok(Self {
            concepts,
            tensions,
            competing_hypotheses,
            counterexamples,
            sleep_compile_queue: Vec::new(),
            next_concept_id,
            next_tension_id,
            next_hypothesis_id,
            next_counterexample_id,
            compiled_count,
            forgotten_count,
            incubation_solves,
            distilled_count,
            o1_graduated_count: 0,
            tick,
        })
    }
}

/// Legacy `b"KBNK"` v1 op migration helper (strictly for backwards-compatible reading of older `.wmind` files).
fn migrate_legacy_v1_op(code: u8) -> Option<&'static [CoreOp]> {
    match code {
        0 => Some(&[CoreOp::ReverseAxis0]),
        1 => Some(&[CoreOp::ReverseAxis1]),
        2 => Some(&[CoreOp::Transpose, CoreOp::ReverseAxis0]),
        3 => Some(&[CoreOp::LagAxis0]),
        4 => Some(&[CoreOp::LagAxis1]),
        5 => Some(&[CoreOp::SimMergeAxis0]),
        11 => Some(&[CoreOp::Const(1), CoreOp::ModAddNonZero(5)]),
        30 => Some(&[CoreOp::SeedPerimeterZero, CoreOp::FixedPointNbrEq]),
        45 => Some(&[CoreOp::Const(5), CoreOp::WriteMaskZero]),
        _ => None,
    }
}

// ============================================================================
// Type-Directed Action Space & Main AgentMindV2 Backbone Policy/Value Guidance
// ============================================================================

/// Runtime register-type liveness tracked strictly by the typed conjecture synthesizer
/// (100% domain-general type discipline: prevents consuming unpopulated `aux`/`scalar` registers
/// or applying involutive algebraic identities twice in a row; ZERO task heuristics!).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TypeLiveness {
    has_aux: bool,
    aux_converged: bool,
    has_scalar: bool,
    scalar_conditioned: bool,
    last_op_tag: u8,
}

impl TypeLiveness {
    fn root() -> Self {
        Self {
            has_aux: false,
            aux_converged: false,
            has_scalar: false,
            scalar_conditioned: false,
            last_op_tag: 255,
        }
    }

    fn is_well_typed_op(&self, op: CoreOp) -> bool {
        match op {
            CoreOp::ReverseAxis0
            | CoreOp::ReverseAxis1
            | CoreOp::Transpose
            | CoreOp::SimMergeAxis0 => {
                // Field -> Field involutive ops only when no unconsumed intermediate Mask/Scalar is open,
                // and never applied twice in a row (f(f(x)) == x)!
                !self.has_aux && !self.has_scalar && self.last_op_tag != op.tag()
            }
            CoreOp::LagAxis0 | CoreOp::LagAxis1 => !self.has_aux && !self.has_scalar,
            CoreOp::SeedPerimeterZero | CoreOp::SeedIndexNonZero => {
                // Field -> Mask producer: only when Mask is not already open!
                !self.has_aux && !self.has_scalar
            }
            CoreOp::FixedPointNbrEq => {
                // Mask -> Mask fixed-point relaxation: requires un-converged Mask!
                self.has_aux && !self.aux_converged
            }
            CoreOp::FoldCountDistinct => {
                // Mask -> Scalar fold: requires converged Mask!
                self.has_aux && self.aux_converged && !self.has_scalar
            }
            CoreOp::FoldSum => {
                // Field -> Scalar fold: only when no open Mask/Scalar!
                !self.has_aux && !self.has_scalar
            }
            CoreOp::Const(_) => {
                // Scalar producer: allowed when scalar isn't already populated and any open Mask has converged!
                !self.has_scalar && (!self.has_aux || self.aux_converged)
            }
            CoreOp::IfGt(_, _, _) => {
                // Scalar -> Scalar conditional: requires unconditioned Scalar & no open Mask!
                self.has_scalar && !self.scalar_conditioned && !self.has_aux
            }
            CoreOp::WriteMaskZero => {
                // (Mask, Scalar) -> Field consumer: requires BOTH Mask AND Scalar!
                self.has_aux && self.has_scalar
            }
            CoreOp::WriteNonZero | CoreOp::ModAddNonZero(_) => {
                // Scalar -> Field consumer: requires Scalar and no open Mask!
                self.has_scalar && !self.has_aux
            }
            CoreOp::PairSwap | CoreOp::Add | CoreOp::SubDiff | CoreOp::Min | CoreOp::Max | CoreOp::Clamp => {
                self.has_scalar && !self.has_aux && !self.scalar_conditioned
            }
            CoreOp::SelectElem(_) => false,
        }
    }

    fn advance(&self, op: CoreOp) -> Self {
        let mut next = *self;
        next.last_op_tag = op.tag();
        match op {
            CoreOp::SeedPerimeterZero | CoreOp::SeedIndexNonZero => {
                next.has_aux = true;
                next.aux_converged = false;
            }
            CoreOp::FixedPointNbrEq => {
                next.aux_converged = true;
            }
            CoreOp::FoldCountDistinct => {
                next.has_aux = false;
                next.aux_converged = false;
                next.has_scalar = true;
                next.scalar_conditioned = false;
            }
            CoreOp::FoldSum | CoreOp::Const(_) => {
                next.has_scalar = true;
                next.scalar_conditioned = false;
            }
            CoreOp::IfGt(_, _, _) => {
                next.scalar_conditioned = true;
            }
            CoreOp::WriteMaskZero | CoreOp::WriteNonZero | CoreOp::ModAddNonZero(_) => {
                // Field write completes the sub-computation; reset register liveness for composition!
                next.has_aux = false;
                next.aux_converged = false;
                next.has_scalar = false;
                next.scalar_conditioned = false;
            }
            _ => {}
        }
        next
    }
}

/// Extract observed non-zero symbols strictly from the in-episode demonstration pairs `(demo_in, demo_out)`
/// (NEVER inspecting any held-out query!). Returns `(sorted_out_syms, novel_out_sym, alphabet_max)`.
pub fn extract_demo_symbols(demos: &[([u8; GRID_CELLS], [u8; GRID_CELLS])]) -> (Vec<u8>, u8, u8) {
    let mut in_seen = [false; GRID_COLORS];
    let mut out_seen = [false; GRID_COLORS];
    let mut max_sym = 1u8;
    for &(inp, out) in demos {
        for &v in &inp {
            if v > 0 && (v as usize) < GRID_COLORS {
                in_seen[v as usize] = true;
                max_sym = max_sym.max(v);
            }
        }
        for &v in &out {
            if v > 0 && (v as usize) < GRID_COLORS {
                out_seen[v as usize] = true;
                max_sym = max_sym.max(v);
            }
        }
    }
    let mut out_syms = Vec::new();
    let mut novel_sym = 0u8;
    for c in 1..GRID_COLORS {
        if out_seen[c] {
            out_syms.push(c as u8);
            if !in_seen[c] && novel_sym == 0 {
                novel_sym = c as u8;
            }
        }
    }
    if novel_sym == 0 {
        novel_sym = out_syms.last().copied().unwrap_or(1);
    }
    let alpha_max = max_sym.max((GRID_COLORS - 1) as u8);
    (out_syms, novel_sym, alpha_max)
}

/// Build the episode's strictly domain-agnostic candidate primitive actions from the 23 `CoreOp`s
/// parameterized solely by symbols observed in the episode's own demonstrations (ZERO hardcoded `5`, `2`, `4`!).
fn build_demo_candidate_primitives(demos: &[([u8; GRID_CELLS], [u8; GRID_CELLS])]) -> (Vec<CoreOp>, Vec<u8>) {
    let (out_syms, novel_sym, alpha_max) = extract_demo_symbols(demos);
    let sym_lo = out_syms.first().copied().unwrap_or(1) as i32;
    let sym_hi = out_syms.last().copied().unwrap_or(2) as i32;

    let mut prims = vec![
        CoreOp::ReverseAxis0,
        CoreOp::ReverseAxis1,
        CoreOp::Transpose,
        CoreOp::LagAxis0,
        CoreOp::LagAxis1,
        CoreOp::SimMergeAxis0,
        CoreOp::SeedPerimeterZero,
        CoreOp::SeedIndexNonZero,
        CoreOp::FixedPointNbrEq,
        CoreOp::FoldCountDistinct,
        CoreOp::FoldSum,
        CoreOp::WriteMaskZero,
        CoreOp::WriteNonZero,
        CoreOp::Const(1),
        CoreOp::ModAddNonZero(alpha_max),
    ];
    if novel_sym != 1 {
        prims.push(CoreOp::Const(novel_sym as i32));
    }
    if sym_hi != sym_lo {
        // Include BOTH branch polarities symmetrically so search NEVER gets told which branch maps to > 1!
        prims.push(CoreOp::IfGt(1, sym_hi, sym_lo));
        prims.push(CoreOp::IfGt(1, sym_lo, sym_hi));
    }
    (prims, out_syms)
}

/// Encode a Loop A deliberation state `(residual_demos, prefix_ops, liveness)` strictly as 2
/// standard `BlanketScope` `SensoryPacket` ticks for the main `AgentMindV2` SSM + `2*E8` MoE backbone!
pub fn encode_loop_a_packets(
    demos: &[([u8; GRID_CELLS], [u8; GRID_CELLS])],
    prefix_ops: &[CoreOp],
    obs_syms: &[u8],
) -> [SensoryPacket; 2] {
    let sig = demo_structural_signature(demos);
    let mut liveness = TypeLiveness::root();
    for &op in prefix_ops {
        liveness = liveness.advance(op);
    }

    let mut ray_features = [0i16; SENSORY_RAY_DIM];
    for i in 0..16 {
        ray_features[i] = (sig[i] as i32).clamp(-3200, 3200) as i16;
    }
    // Private deliberation register-type & prefix-step indicators inside `BlanketScope`
    ray_features[16] = if liveness.has_aux { 2048 } else { -2048 };
    ray_features[17] = if liveness.aux_converged { 2048 } else { -2048 };
    ray_features[18] = if liveness.has_scalar { 2048 } else { -2048 };
    ray_features[19] = if liveness.scalar_conditioned { 2048 } else { -2048 };
    ray_features[20] = ((prefix_ops.len().min(6) as i32) * 512 - 1024) as i16;
    for (k, &op) in prefix_ops.iter().rev().take(4).enumerate() {
        let slot = op.policy_slot(obs_syms) as i32;
        ray_features[21 + k] = ((slot - 12) * 200).clamp(-3000, 3000) as i16;
    }
    // Pair-wise demo count / novelty contrast features (strictly from demos!)
    let (out_s, novel_s, _) = extract_demo_symbols(demos);
    ray_features[25] = if out_s.len() == 2 { 2048 } else { -1024 };
    ray_features[26] = if novel_s > 0 && demos.iter().any(|&(i, _)| !i.contains(&novel_s)) {
        2048
    } else {
        -2048
    };
    ray_features[27] = if demos.len() >= 3 { 1536 } else { -1536 };

    let mut acoustic_tokens = [0u16; MAX_UTT_LEN];
    let ac_len = prefix_ops.len().min(MAX_UTT_LEN);
    for (i, &op) in prefix_ops.iter().take(ac_len).enumerate() {
        acoustic_tokens[i] = LOOP_A_TOK_BASE + (op.policy_slot(obs_syms) as u16);
    }

    let (inp0, out0) = demos
        .first()
        .copied()
        .unwrap_or(([0u8; GRID_CELLS], [0u8; GRID_CELLS]));
    let mut pkt0 = grid_to_sensory_packet(&inp0, -256, false);
    let mut pkt1 = grid_to_sensory_packet(&out0, 256, false);
    pkt0.ray_features = ray_features;
    pkt1.ray_features = ray_features;
    pkt0.acoustic_tokens = acoustic_tokens;
    pkt0.acoustic_len = ac_len as u8;
    pkt1.acoustic_tokens = acoustic_tokens;
    pkt1.acoustic_len = ac_len as u8;
    let mut prop0 = [0i16; SENSORY_PROPRIO_DIM];
    prop0[0] = -256;
    prop0[1] = 1024; // Loop A internal deliberation cue
    prop0[2] = ray_features[16];
    prop0[3] = ray_features[18];
    let mut prop1 = prop0;
    prop1[0] = 256;
    pkt0.proprioception = prop0;
    pkt1.proprioception = prop1;

    [pkt0, pkt1]
}

/// Query the **MAIN `AgentMindV2` SSM + Sparse `2*E8` MoE Backbone** (`3.25M` OR `22.57M`,
/// GPU-compatible via `MoeLayerDispatcher` and `0-LSB` deterministic!) for BOTH:
/// - `policy_probs_q12: [i32; NUM_POLICY_SLOTS]` (decoded from `BOS_LOOP_A_POLICY`), AND
/// - `value_q12: i32` (decoded from `BOS_LOOP_A_VALUE`)!
///
/// Strictly zero weight updates (`observe_tick` + `decode_utterance` only!).
pub fn backbone_loop_a_prior_and_value(
    mind: &mut BlanketEnforcedResident,
    demos: &[([u8; GRID_CELLS], [u8; GRID_CELLS])],
    prefix_ops: &[CoreOp],
    obs_syms: &[u8],
) -> ([i32; NUM_POLICY_SLOTS], i32) {
    let packets = encode_loop_a_packets(demos, prefix_ops, obs_syms);
    mind.begin_episode();
    let _ = mind.observe_tick(&packets[0]);
    let (_, tr) = mind.observe_tick(&packets[1]);

    // 1. Direct backbone policy logits over the 24 canonical CoreOp slots!
    let dec_pol = mind
        .backbone
        .decode_utterance(&tr.latent_h, BOS_LOOP_A_POLICY, 1, None, None);
    let mut slot_logits = [0i32; NUM_POLICY_SLOTS];
    let base = LOOP_A_TOK_BASE as usize;
    if let Some(logits) = dec_pol.logits_per_step.first() {
        for s in 0..NUM_POLICY_SLOTS {
            slot_logits[s] = logits[base + s];
        }
    }
    let mut grad_p = [0i32; NUM_POLICY_SLOTS];
    let _ = softmax_ce_q12(&slot_logits, 0, &mut grad_p);
    let mut probs = [0i32; NUM_POLICY_SLOTS];
    let uniform_q12 = Q12_ONE / (NUM_POLICY_SLOTS as i32);
    for s in 0..NUM_POLICY_SLOTS {
        let p_q15 = if s == 0 {
            grad_p[0] + Q15_ONE
        } else {
            grad_p[s]
        };
        let p_q12 = p_q15 >> 3;
        // Blend 85% main-backbone softmax + 15% uniform exploration floor (AlphaZero PUCT)
        probs[s] = ((p_q12 * 17 + uniform_q12 * 3) / 20).clamp(16, Q12_ONE);
    }

    // 2. Direct backbone state-value expectation over 4 Q12 bins (`BOS_LOOP_A_VALUE`)!
    let dec_val = mind
        .backbone
        .decode_utterance(&tr.latent_h, BOS_LOOP_A_VALUE, 1, None, None);
    let mut val_logits = [0i32; 4];
    let vbase = LOOP_A_VAL_BASE as usize;
    if let Some(logits) = dec_val.logits_per_step.first() {
        for b in 0..4 {
            val_logits[b] = logits[vbase + b];
        }
    }
    let mut grad_v = [0i32; 4];
    let _ = softmax_ce_q12(&val_logits, 0, &mut grad_v);
    let mut v_acc: i64 = 0;
    for b in 0..4 {
        let p_q15 = if b == 0 {
            grad_v[0] + Q15_ONE
        } else {
            grad_v[b]
        } as i64;
        v_acc += (p_q15 * VALUE_BIN_Q12[b] as i64) >> 15;
    }
    let value_q12 = (v_acc as i32).clamp(0, Q12_ONE);
    (probs, value_q12)
}

/// Record genuine awake -> sleep distillation `ReplayEpisode` traces directly into
/// `AgentMindV2`'s `EpisodicSemanticMemory` for a verified `CoreOp` spatial program!
///
/// Running `mind.sleep_bptt_epoch(...)` (`ParAD` BPTT + Integer-Muon) then distills these
/// policy & value traces directly into **`AgentMindV2`'s own `3.25M` / `22.57M` SSM + `2*E8` MoE
/// backbone weights**!
pub fn record_spatial_distillation_episodes(
    mind: &mut BlanketEnforcedResident,
    demos: &[([u8; GRID_CELLS], [u8; GRID_CELLS])],
    solved_ops: &[CoreOp],
    repeats: usize,
) -> usize {
    if demos.is_empty() || solved_ops.is_empty() {
        return 0;
    }
    let (obs_syms, _, _) = extract_demo_symbols(demos);
    let mut recorded = 0usize;

    for _rep in 0..repeats.max(1) {
        let mut prefix: Vec<CoreOp> = Vec::with_capacity(solved_ops.len());
        for &target_op in solved_ops {
            // Compute current residual demonstrations after executing `prefix`
            let residual: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> = if prefix.is_empty() {
                demos.to_vec()
            } else {
                demos
                    .iter()
                    .map(|&(inp, tgt)| (apply_grid_program(&prefix, &inp), tgt))
                    .collect()
            };
            let packets = encode_loop_a_packets(&residual, &prefix, &obs_syms);
            let ticks: Vec<ReplayTick> = packets
                .iter()
                .map(|p| ReplayTick {
                    flat_sensory: p.flatten_q12(),
                    acoustic_tokens: p.acoustic_slice().to_vec(),
                })
                .collect();
            let target_tok = LOOP_A_TOK_BASE + (target_op.policy_slot(&obs_syms) as u16);

            // 1. Policy distillation episode (`BOS_LOOP_A_POLICY -> target_tok`)
            mind.memory.record_replay_episode(ReplayEpisode {
                ticks: ticks.clone(),
                target: ReplayTarget::Utterance {
                    bos_token: BOS_LOOP_A_POLICY,
                    target_tokens: vec![target_tok, TOK_EOS],
                },
                salience_q12: Q12_ONE,
                stored_tick: mind.awake_ticks,
            });
            recorded += 1;

            // 2. Positive value distillation episode (`BOS_LOOP_A_VALUE -> high value bin 3`)
            mind.memory.record_replay_episode(ReplayEpisode {
                ticks,
                target: ReplayTarget::Utterance {
                    bos_token: BOS_LOOP_A_VALUE,
                    target_tokens: vec![LOOP_A_VAL_BASE + 3, TOK_EOS],
                },
                salience_q12: Q12_ONE,
                stored_tick: mind.awake_ticks,
            });
            recorded += 1;

            prefix.push(target_op);
        }
    }
    recorded
}

/// Immediately apply lightweight awake Online E-Prop + record sleep `ReplayEpisode`s for a
/// verified Loop A conjecture so both fast awake adaptation and full Sleep `ParAD` BPTT
/// consolidation unify cleanly inside `AgentMindV2`!
pub fn distill_conjecture_awake_and_queue_sleep(
    mind: &mut BlanketEnforcedResident,
    demos: &[([u8; GRID_CELLS], [u8; GRID_CELLS])],
    solved_ops: &[CoreOp],
    online_lr_q12: i32,
    sleep_repeats: usize,
) -> (i32, usize) {
    if demos.is_empty() || solved_ops.is_empty() {
        return (0, 0);
    }
    let (obs_syms, _, _) = extract_demo_symbols(demos);
    let mut prefix: Vec<CoreOp> = Vec::with_capacity(solved_ops.len());
    let mut loss_sum: i64 = 0;
    let mut steps = 0i64;
    for &target_op in solved_ops {
        let residual: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> = if prefix.is_empty() {
            demos.to_vec()
        } else {
            demos
                .iter()
                .map(|&(inp, tgt)| (apply_grid_program(&prefix, &inp), tgt))
                .collect()
        };
        let packets = encode_loop_a_packets(&residual, &prefix, &obs_syms);
        let target_tok = LOOP_A_TOK_BASE + (target_op.policy_slot(&obs_syms) as u16);
        if online_lr_q12 > 0 {
            let out = mind.run_utterance_episode(
                &packets,
                BOS_LOOP_A_POLICY,
                &[target_tok, TOK_EOS],
                online_lr_q12,
                false,
            );
            loss_sum += out.mean_loss_q12 as i64;
            let _ = mind.run_utterance_episode(
                &packets,
                BOS_LOOP_A_VALUE,
                &[LOOP_A_VAL_BASE + 3, TOK_EOS],
                online_lr_q12 / 2,
                false,
            );
            steps += 1;
        }
        prefix.push(target_op);
    }
    let recorded = record_spatial_distillation_episodes(mind, demos, solved_ops, sleep_repeats);
    if recorded > 0 {
        mind.kbank.distilled_count += 1;
    }
    let mean_loss = if steps > 0 {
        (loss_sum / steps) as i32
    } else {
        0
    };
    (mean_loss, recorded)
}

// ============================================================================
// Unified Type-Directed Main-Backbone PUCT-MCTS Deliberation
// ============================================================================

#[derive(Clone, Debug)]
enum MctsAction {
    Primitive(CoreOp),
    KBankMacro { concept_id: u32, ops: Vec<CoreOp> },
}

impl MctsAction {
    fn append_ops(&self, dst: &mut Vec<CoreOp>) {
        match self {
            MctsAction::Primitive(op) => dst.push(*op),
            MctsAction::KBankMacro { ops, .. } => dst.extend_from_slice(ops),
        }
    }
}

struct MctsNode {
    ops: Vec<CoreOp>,
    depth: usize,
    liveness: TypeLiveness,
    visits: u32,
    value_sum_q12: i64,
    legal_indices: Vec<usize>,
    priors_q12: Vec<i32>,
    children: Vec<Option<usize>>,
    /// Deterministic tree-search exhaustion flag: `true` once a terminal leaf has been evaluated
    /// OR every legal child subtree is exhausted (guarantees ZERO duplicate deterministic rollouts!).
    exhausted: bool,
}

/// Outcome of pure-integer unified Loop A PUCT-MCTS deliberation.
#[derive(Clone, Debug)]
pub struct DeliberationOutcome {
    pub best_ops: Vec<CoreOp>,
    pub demo_score_q12: i32,
    pub rollouts_used: usize,
    pub reused_kbank_concept_id: Option<u32>,
    pub backbone_queries: usize,
}

fn filter_legal_actions(
    actions: &[MctsAction],
    liveness: TypeLiveness,
    parent_ops: &[CoreOp],
) -> Vec<usize> {
    let mut legal = Vec::new();
    for (idx, act) in actions.iter().enumerate() {
        match act {
            MctsAction::Primitive(op) => {
                if liveness.is_well_typed_op(*op) {
                    legal.push(idx);
                }
            }
            MctsAction::KBankMacro { ops, .. } => {
                // Compiled KBank macro is a Field -> Field abstraction: legal whenever no open
                // Mask/Scalar register is mid-flight and not repeating the exact same macro!
                if !liveness.has_aux
                    && !liveness.has_scalar
                    && !ops.is_empty()
                    && !parent_ops.ends_with(ops.as_slice())
                {
                    legal.push(idx);
                }
            }
        }
    }
    legal
}

fn compute_unified_priors_and_value(
    actions: &[MctsAction],
    legal_indices: &[usize],
    demos: &[([u8; GRID_CELLS], [u8; GRID_CELLS])],
    obs_syms: &[u8],
    kbank: &KBank,
    mind: Option<&mut BlanketEnforcedResident>,
    use_backbone_prior: bool,
    prefix_ops: &[CoreOp],
    backbone_queries: &mut usize,
) -> (Vec<i32>, i32) {
    if legal_indices.is_empty() {
        return (Vec::new(), 0);
    }
    let sig = demo_structural_signature(demos);
    let (backbone_probs, backbone_val_q12) = if use_backbone_prior {
        if let Some(m) = mind {
            if legal_indices.len() > 1 {
                *backbone_queries += 1;
                let (p, v) = backbone_loop_a_prior_and_value(m, demos, prefix_ops, obs_syms);
                (Some(p), v)
            } else {
                (None, Q12_ONE / 2)
            }
        } else {
            (None, Q12_ONE / 2)
        }
    } else {
        (None, Q12_ONE / 2)
    };

    let mut raw_scores = Vec::with_capacity(legal_indices.len());
    for &ai in legal_indices {
        let sc: i64 = match &actions[ai] {
            MctsAction::KBankMacro { concept_id, .. } => {
                if let Some(c) = kbank.concepts.iter().find(|c| c.id == *concept_id) {
                    let sim = sig_similarity_q12(&sig, &c.demo_signature);
                    (256 + (sim.max(0) as i64 * 2) + (c.reuse_count.min(8) as i64 * 96)).max(32)
                } else {
                    256
                }
            }
            MctsAction::Primitive(op) => {
                if let Some(ref probs) = backbone_probs {
                    let slot = op.policy_slot(obs_syms);
                    probs[slot] as i64
                } else {
                    // Strictly UNIFORM prior across all well-typed primitives!
                    256
                }
            }
        };
        raw_scores.push(sc);
    }
    let sum_s: i64 = raw_scores.iter().sum::<i64>().max(1);
    let priors = raw_scores
        .into_iter()
        .map(|s| ((s * Q12_ONE as i64) / sum_s).clamp(16, Q12_ONE as i64) as i32)
        .collect();
    (priors, backbone_val_q12)
}

/// Run bounded pure-integer unified type-directed PUCT-MCTS deliberation over the purified 23-op
/// `CoreOp` primitive kit!
/// - `use_backbone_prior == false`: **100% Uniform-Prior Type-Directed PUCT-MCTS** (baseline!).
/// - `use_backbone_prior == true` with `mind == Some(m)`: **Direct Main `AgentMindV2` SSM + Sparse
///   `2*E8` MoE Backbone Policy & Value Guidance** (working identically at `3.25M` & `22.57M`,
///   GPU-compatible via `MoeLayerDispatcher` and `0-LSB` deterministic!).
/// - `use_kbank == true`: includes compiled `KBank` `SpatialProgram` concepts as 1-step macros.
/// - NEVER accesses any held-out query ground truth!
pub fn deliberate_unified_puct_mcts(
    demos: &[([u8; GRID_CELLS], [u8; GRID_CELLS])],
    kbank: &KBank,
    mut mind: Option<&mut BlanketEnforcedResident>,
    budget_rollouts: usize,
    use_kbank: bool,
    use_backbone_prior: bool,
) -> DeliberationOutcome {
    if budget_rollouts == 0 || demos.is_empty() {
        return DeliberationOutcome {
            best_ops: Vec::new(),
            demo_score_q12: eval_program_on_demos(&[], demos),
            rollouts_used: 0,
            reused_kbank_concept_id: None,
            backbone_queries: 0,
        };
    }

    let (prims, obs_syms) = build_demo_candidate_primitives(demos);
    let mut actions: Vec<MctsAction> = Vec::new();
    if use_kbank {
        for c in &kbank.concepts {
            if c.source_domain == ConjectureDomain::SpatialProgram.to_u8() && !c.ops.is_empty() {
                actions.push(MctsAction::KBankMacro {
                    concept_id: c.id,
                    ops: c.ops.clone(),
                });
            }
        }
    }
    for p in prims {
        actions.push(MctsAction::Primitive(p));
    }

    let mut backbone_queries = 0usize;
    let root_live = TypeLiveness::root();
    let root_legal = filter_legal_actions(&actions, root_live, &[]);
    let (root_priors, _) = compute_unified_priors_and_value(
        &actions,
        &root_legal,
        demos,
        &obs_syms,
        kbank,
        mind.as_deref_mut(),
        use_backbone_prior,
        &[],
        &mut backbone_queries,
    );
    let root_n_legal = root_legal.len();
    let mut nodes: Vec<MctsNode> = vec![MctsNode {
        ops: Vec::new(),
        depth: 0,
        liveness: root_live,
        visits: 0,
        value_sum_q12: 0,
        legal_indices: root_legal,
        priors_q12: root_priors,
        children: vec![None; root_n_legal],
        exhausted: root_n_legal == 0,
    }];

    let mut best_ops: Vec<CoreOp> = Vec::new();
    let mut best_score_q12 = eval_program_on_demos(&[], demos);
    let mut best_kbank_id: Option<u32> = None;
    let mut rollouts_used = 0usize;

    for _r in 0..budget_rollouts {
        if nodes[0].exhausted {
            break;
        }
        rollouts_used += 1;
        let mut path: Vec<usize> = vec![0];
        let mut cur = 0usize;
        let mut used_kbank_id: Option<u32> = None;
        let mut leaf_backbone_val_q12 = Q12_ONE / 2;

        // 1. PUCT Selection down the type-directed tree (skipping exhausted subtrees!)
        loop {
            if nodes[cur].depth >= MCTS_MAX_DEPTH || nodes[cur].legal_indices.is_empty() {
                nodes[cur].exhausted = true;
                break;
            }
            let parent_n = nodes[cur].visits.max(1) as u64;
            let parent_q = if nodes[cur].visits > 0 {
                nodes[cur].value_sum_q12 / nodes[cur].visits as i64
            } else {
                Q12_ONE as i64
            };
            let sqrt_n = isqrt_u64(parent_n * 16).max(1) as i64;
            let mut best_local: Option<usize> = None;
            let mut best_u = i64::MIN;
            for li in 0..nodes[cur].legal_indices.len() {
                if let Some(ci) = nodes[cur].children[li] {
                    if nodes[ci].exhausted {
                        continue;
                    }
                }
                let p_q12 = nodes[cur].priors_q12[li] as i64;
                let (q_q12, child_n) = match nodes[cur].children[li] {
                    Some(ci) => {
                        let cn = nodes[ci].visits.max(1) as i64;
                        (nodes[ci].value_sum_q12 / cn, cn)
                    }
                    None => (parent_q, 0i64),
                };
                let u_bonus = ((C_PUCT_Q12 * p_q12) >> 12) * sqrt_n / (4 * (1 + child_n));
                let score = q_q12 + u_bonus;
                if score > best_u {
                    best_u = score;
                    best_local = Some(li);
                }
            }
            let Some(best_local) = best_local else {
                nodes[cur].exhausted = true;
                break;
            };
            let act_idx = nodes[cur].legal_indices[best_local];
            if let MctsAction::KBankMacro { concept_id, .. } = actions[act_idx] {
                used_kbank_id = Some(concept_id);
            }
            if let Some(ci) = nodes[cur].children[best_local] {
                cur = ci;
                path.push(cur);
            } else {
                // 2. Expand child node with residual demos + type liveness + main-backbone prior/value!
                let mut child_ops = nodes[cur].ops.clone();
                actions[act_idx].append_ops(&mut child_ops);
                let child_depth = nodes[cur].depth + 1;
                let child_live = match &actions[act_idx] {
                    MctsAction::Primitive(op) => nodes[cur].liveness.advance(*op),
                    MctsAction::KBankMacro { .. } => TypeLiveness::root(),
                };
                let (child_legal, child_priors, child_val) = if child_depth < MCTS_MAX_DEPTH {
                    let residual: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> = demos
                        .iter()
                        .map(|&(inp, tgt)| (apply_grid_program(&child_ops, &inp), tgt))
                        .collect();
                    let legal = filter_legal_actions(&actions, child_live, &child_ops);
                    let policy_prefix: &[CoreOp] = match actions[act_idx] {
                        MctsAction::KBankMacro { .. } => &[],
                        MctsAction::Primitive(_) => &child_ops,
                    };
                    let (priors, v_q12) = compute_unified_priors_and_value(
                        &actions,
                        &legal,
                        &residual,
                        &obs_syms,
                        kbank,
                        mind.as_deref_mut(),
                        use_backbone_prior,
                        policy_prefix,
                        &mut backbone_queries,
                    );
                    (legal, priors, v_q12)
                } else {
                    (Vec::new(), Vec::new(), Q12_ONE / 2)
                };
                leaf_backbone_val_q12 = child_val;
                let n_cl = child_legal.len();
                let ci = nodes.len();
                nodes.push(MctsNode {
                    ops: child_ops,
                    depth: child_depth,
                    liveness: child_live,
                    visits: 0,
                    value_sum_q12: 0,
                    legal_indices: child_legal,
                    priors_q12: child_priors,
                    children: vec![None; n_cl],
                    exhausted: child_depth >= MCTS_MAX_DEPTH || n_cl == 0,
                });
                nodes[cur].children[best_local] = Some(ci);
                cur = ci;
                path.push(cur);
                break;
            }
        }

        // 3. Evaluation strictly on in-episode demonstrations (NEVER query target!)
        let raw_score = eval_program_on_demos(&nodes[cur].ops, demos);
        // Blend verified demo score with the main backbone's continuation value estimate gently
        // (`1/8` weight) so unverified multi-step subtrees cannot starve 1-step sibling completions
        // after a compiled `KBank` macro!
        let blended_score = if use_backbone_prior
            && (nodes[cur].liveness.has_aux || nodes[cur].liveness.has_scalar)
            && raw_score < Q12_ONE
        {
            (raw_score * 7 + leaf_backbone_val_q12) / 8
        } else {
            raw_score
        };
        let val_q12 = (blended_score - (nodes[cur].depth as i32) * 24).max(0);
        if raw_score > best_score_q12
            || (raw_score == best_score_q12 && nodes[cur].ops.len() < best_ops.len())
        {
            best_score_q12 = raw_score;
            best_ops = nodes[cur].ops.clone();
            best_kbank_id = used_kbank_id;
        }

        // 4. Backup value AND propagate deterministic subtree exhaustion upward!
        for &ni in path.iter().rev() {
            nodes[ni].visits += 1;
            nodes[ni].value_sum_q12 += val_q12 as i64;
            if !nodes[ni].exhausted && !nodes[ni].children.is_empty() {
                let all_done = nodes[ni]
                    .children
                    .iter()
                    .all(|ch| matches!(ch, Some(ci) if nodes[*ci].exhausted));
                if all_done {
                    nodes[ni].exhausted = true;
                }
            }
        }

        if best_score_q12 == Q12_ONE {
            break;
        }
    }

    DeliberationOutcome {
        best_ops,
        demo_score_q12: best_score_q12,
        rollouts_used,
        reused_kbank_concept_id: best_kbank_id,
        backbone_queries,
    }
}

/// Convenience wrapper for uniform-prior type-directed PUCT-MCTS (preserves simple call ergonomics).
pub fn deliberate_spatial_puct_mcts(
    demos: &[([u8; GRID_CELLS], [u8; GRID_CELLS])],
    kbank: &KBank,
    mind: Option<&mut BlanketEnforcedResident>,
    budget_rollouts: usize,
    use_kbank: bool,
) -> DeliberationOutcome {
    deliberate_unified_puct_mcts(demos, kbank, mind, budget_rollouts, use_kbank, false)
}

// ============================================================================
// Unified ValleyFrontier Causal Law & Costly Experiment Engine (Same CoreOp + KBank!)
// ============================================================================

/// Unified physical-law + costly-experiment controller backed by `AgentMindV2`'s OWN `KBank`
/// (`ConjectureDomain::CausalPhysicalLaw` & `ConjectureDomain::ExperimentPolicy`), executing
/// physical hidden-variable laws through the EXACT SAME fuel-metered `CoreOp` VM!
#[derive(Clone, Debug)]
pub struct UnifiedValleyConjectureEngine {
    pub planner: GenericBellmanEvoiPlanner,
    pub law_concept_id: Option<u32>,
    pub policy_concept_id: Option<u32>,
    pub discovered_protocol: Vec<usize>,
    pub discovered_channel: Option<usize>,
    pub discovered_cutpoint: i32,
    pub winning_law_ops: Vec<CoreOp>,
    pub law_accuracy_q12: i32,
    pub competing_hypotheses_logged: usize,
    pub counterexamples_logged: usize,
    pub distilled_replay_episodes: usize,
}

/// Encode a temporal sensor window + prefix depth into a `SensoryPacket` for distilling
/// `ValleyFrontier` experiment protocol steps straight into `AgentMindV2`'s main backbone!
fn encode_valley_protocol_packet(
    step_idx: usize,
    prefix_actions: &[usize],
    belief_q12: [i32; 2],
    rem_h: i32,
) -> SensoryPacket {
    let mut pkt = SensoryPacket::default();
    pkt.ray_features[0] = ((belief_q12[0] - belief_q12[1]) >> 1).clamp(-3200, 3200) as i16;
    pkt.ray_features[1] = (rem_h * 128).clamp(-3200, 3200) as i16;
    pkt.ray_features[2] = (step_idx as i32 * 512 - 512) as i16;
    for (k, &a) in prefix_actions.iter().take(4).enumerate() {
        pkt.ray_features[4 + k] = ((a as i32 - 1) * 1024) as i16;
        pkt.acoustic_tokens[k] = LOOP_A_TOK_BASE + (a as u16);
    }
    pkt.acoustic_len = prefix_actions.len().min(4) as u8;
    pkt.proprioception[0] = 512;
    pkt.proprioception[1] = -1024; // Valley causal/experiment domain cue
    pkt
}

/// Unified Loop A <-> Loop B discovery for compiled `ValleyFrontier.Wrela` (or ANY anonymous
/// multi-channel sensor-action environment!):
/// 1. Runs unsupervised latent-context EM & shifted-window relative-window discovery (`use_relative_window`),
/// 2. Synthesizes competing `CoreOp` physical-law conjectures (`[SelectElem(ch), IfGt(cut, z_hi, z_lo)]`)
///    and evaluates EVERY candidate through the **EXACT SAME fuel-metered `ConjectureState` VM**,
/// 3. Logs explicit **competing hypotheses** AND concrete **counterexamples** against falsified rivals
///    directly inside `mind.kbank`,
/// 4. Compiles both the winning `CausalPhysicalLaw` and `ExperimentPolicy` (`CoreOp` programs!) into
///    `mind.kbank`, AND records `ReplayEpisode` distillation traces into `mind.memory` so
///    `mind.sleep_bptt_epoch` distills the discovered experiment policy into `AgentMindV2`'s own
///    SSM + `2*E8` MoE backbone weights!
pub fn discover_valley_conjectures_into_kbank(
    mind: &mut BlanketEnforcedResident,
    episodes: &[ExpEpisode],
    prices: VisiblePriceSpec,
    use_relative_window: bool,
) -> UnifiedValleyConjectureEngine {
    let planner = if use_relative_window {
        GenericBellmanEvoiPlanner::learn_unsupervised_relative_window(episodes)
    } else {
        GenericBellmanEvoiPlanner::learn_unsupervised(episodes)
    };

    // Identify the highest-MI discovered `(prefix_node, action, channel)` observation law
    let best_disc = planner
        .report
        .discovered_channels
        .iter()
        .copied()
        .max_by_key(|&(_, _, _, mi)| mi);

    let mut discovered_protocol: Vec<usize> = Vec::new();
    let mut discovered_channel: Option<usize> = None;
    let mut discovered_cutpoint: i32 = 0;
    let mut winning_law_ops: Vec<CoreOp> = Vec::new();
    let mut law_concept_id: Option<u32> = None;
    let mut policy_concept_id: Option<u32> = None;
    let mut law_accuracy_q12: i32 = 0;
    let mut competing_hypotheses_logged = 0usize;
    let mut counterexamples_logged = 0usize;

    if let Some((node, act, ch, best_mi)) = best_disc {
        // Reconstruct unnamed action sequence reaching `(node, act)` in the prefix tree
        let mut seq = vec![act];
        let mut cur = node;
        while cur > 0 {
            let parent = (cur - 1) / EXP_NUM_ACTIONS;
            let pa = (cur - 1) % EXP_NUM_ACTIONS;
            seq.push(pa);
            cur = parent;
        }
        seq.reverse();
        discovered_protocol = seq.clone();
        discovered_channel = Some(ch);

        let model = &planner.obs_model[node][act];
        let cut = if model.num_bins >= 2 {
            (model.cutpoints[0] + model.cutpoints[1]) / 2
        } else {
            model.cutpoints[0]
        };
        discovered_cutpoint = cut;
        // Determine which cluster `z ∈ {0, 1}` corresponds to `raw > cut` strictly from learned likelihoods!
        let hi_is_z1 = model.probs_q12[1][1] >= model.probs_q12[0][1];
        let (hi_z, lo_z) = if hi_is_z1 { (1i32, 0i32) } else { (0i32, 1i32) };

        // Synthesize winning physical law in the EXACT SAME `CoreOp` primitive kit!
        // Tick 0 of the single-tick window holds the measurement at the protocol's readout step.
        let win_law = vec![CoreOp::SelectElem(ch as u8), CoreOp::IfGt(cut, hi_z, lo_z)];

        // Gather all unconfounded matching occurrences of `seq` in `episodes` to verify the
        // winning `CoreOp` law AND test competing channel/threshold hypotheses via `ConjectureState`!
        let mut eval_samples: Vec<(usize, ExpTickObs, i32)> = Vec::new();
        for (ei, ep) in episodes.iter().enumerate() {
            let z_true = planner.train_assignments[ei];
            if z_true >= 2 || ep.actions.len() < seq.len() {
                continue;
            }
            for start in 0..=ep.actions.len() - seq.len() {
                let unconfounded = start == 0
                    || !ep.actions[start.saturating_sub(seq.len() - 1)..start].contains(&seq[0]);
                if unconfounded && ep.actions[start..start + seq.len()] == seq[..] {
                    let read_t = start + seq.len() - 1;
                    if read_t < ep.obs.len() {
                        eval_samples.push((ei, ep.obs[read_t], z_true as i32));
                        break;
                    }
                }
            }
        }

        // Verify winning law through the fuel-metered `ConjectureState` VM!
        let mut win_hits = 0i64;
        for &(_, obs, z_true) in &eval_samples {
            let mut st = ConjectureState::from_sensor_window(&[obs], &[act], 0, 20, DEFAULT_CONJECTURE_FUEL);
            st.apply_program(&win_law);
            if !st.halted_out_of_fuel && st.acc == z_true {
                win_hits += 1;
            }
        }
        law_accuracy_q12 = if !eval_samples.is_empty() {
            ((win_hits * Q12_ONE as i64) / (eval_samples.len() as i64)) as i32
        } else {
            0
        };
        winning_law_ops = win_law.clone();

        // Test & record COMPETING HYPOTHESES (alternative channels + inverted threshold) via the
        // EXACT SAME fuel-metered `ConjectureState` VM and log concrete COUNTEREXAMPLES in `mind.kbank`!
        let mut rival_candidates: Vec<(String, Vec<CoreOp>)> = Vec::new();
        for alt_ch in 0..EXP_SENSOR_CHANNELS {
            if alt_ch == ch {
                continue;
            }
            if rival_candidates.len() >= 3 {
                break;
            }
            rival_candidates.push((
                format!("rival_ch{alt_ch}_gt_{cut}"),
                vec![CoreOp::SelectElem(alt_ch as u8), CoreOp::IfGt(cut, hi_z, lo_z)],
            ));
        }
        rival_candidates.push((
            format!("rival_ch{ch}_inverted"),
            vec![CoreOp::SelectElem(ch as u8), CoreOp::IfGt(cut, lo_z, hi_z)],
        ));

        for (rlabel, rops) in rival_candidates {
            let mut rhits = 0i64;
            let mut ce_samples: Vec<(usize, i32, i32, [i16; 8])> = Vec::new();
            for &(ei, obs, z_true) in &eval_samples {
                let mut st = ConjectureState::from_sensor_window(&[obs], &[act], 0, 20, DEFAULT_CONJECTURE_FUEL);
                st.apply_program(&rops);
                if st.acc == z_true {
                    rhits += 1;
                } else if ce_samples.len() < 3 {
                    let mut dig = [0i16; 8];
                    for k in 0..8 {
                        dig[k] = obs.channels[k].clamp(-32000, 32000) as i16;
                    }
                    ce_samples.push((ei, st.acc, z_true, dig));
                }
            }
            let rscore = if !eval_samples.is_empty() {
                ((rhits * Q12_ONE as i64) / (eval_samples.len() as i64)) as i32
            } else {
                0
            };
            let hid = mind.kbank.record_competing_hypothesis(
                rlabel,
                ConjectureDomain::CausalPhysicalLaw.to_u8(),
                rops,
                rscore,
                !ce_samples.is_empty(),
            );
            competing_hypotheses_logged += 1;
            for (ei, pred_v, obs_v, dig) in ce_samples {
                mind.kbank.record_counterexample(
                    hid,
                    ConjectureDomain::CausalPhysicalLaw.to_u8(),
                    ei as u32,
                    pred_v,
                    obs_v,
                    dig,
                );
                counterexamples_logged += 1;
            }
        }

        // Compile winning physical hidden-variable law into `mind.kbank`!
        let mut law_sig = [0i16; 16];
        law_sig[0] = best_mi.clamp(-32000, 32000) as i16;
        law_sig[1] = (ch as i16) * 256;
        law_sig[2] = cut.clamp(-32000, 32000) as i16;
        law_sig[3] = law_accuracy_q12.clamp(-32000, 32000) as i16;
        let cid_law = mind.kbank.compile_concept(
            Some(format!("valley_law_ch{ch}_mi{best_mi}")),
            ConjectureDomain::CausalPhysicalLaw.to_u8(),
            win_law,
            law_sig,
        );
        law_concept_id = Some(cid_law);

        // Compile the discovered costly experiment protocol into `mind.kbank` as a `CoreOp`
        // `ExperimentPolicy` program (encoding protocol action sequence + EVOI threshold check)!
        let mut pol_ops: Vec<CoreOp> = seq.iter().map(|&a| CoreOp::Const(a as i32)).collect();
        pol_ops.push(CoreOp::IfGt(0, 1, 0)); // EVOI > 0 => execute experiment, else skip!
        let mut pol_sig = [0i16; 16];
        pol_sig[0] = (seq.len() as i16) * 512;
        for (k, &a) in seq.iter().take(4).enumerate() {
            pol_sig[1 + k] = (a as i16 + 1) * 512;
        }
        pol_sig[5] = prices.price_per_mj.clamp(-32000, 32000) as i16;
        let cid_pol = mind.kbank.compile_concept(
            Some(format!("valley_exp_policy_len{}", seq.len())),
            ConjectureDomain::ExperimentPolicy.to_u8(),
            pol_ops,
            pol_sig,
        );
        policy_concept_id = Some(cid_pol);
    }

    // Record awake -> sleep distillation episodes for the discovered experiment protocol straight
    // into `mind.memory` so `mind.sleep_bptt_epoch` distills it into `AgentMindV2`'s own backbone!
    let mut distilled_replay_episodes = 0usize;
    if !discovered_protocol.is_empty() {
        for _rep in 0..2 {
            let mut pref = Vec::new();
            for (si, &a) in discovered_protocol.iter().enumerate() {
                let pkt = encode_valley_protocol_packet(si, &pref, planner.prior_q12, 20);
                let tk = ReplayTick {
                    flat_sensory: pkt.flatten_q12(),
                    acoustic_tokens: pkt.acoustic_slice().to_vec(),
                };
                mind.memory.record_replay_episode(ReplayEpisode {
                    ticks: vec![tk],
                    target: ReplayTarget::Utterance {
                        bos_token: BOS_LOOP_A_POLICY,
                        target_tokens: vec![LOOP_A_TOK_BASE + (a as u16), TOK_EOS],
                    },
                    salience_q12: Q12_ONE,
                    stored_tick: mind.awake_ticks,
                });
                distilled_replay_episodes += 1;
                pref.push(a);
            }
        }
        mind.kbank.distilled_count += 1;
    }

    UnifiedValleyConjectureEngine {
        planner,
        law_concept_id,
        policy_concept_id,
        discovered_protocol,
        discovered_channel,
        discovered_cutpoint,
        winning_law_ops,
        law_accuracy_q12,
        competing_hypotheses_logged,
        counterexamples_logged,
        distilled_replay_episodes,
    }
}

impl UnifiedValleyConjectureEngine {
    /// Evaluate the compiled `CoreOp` physical law stored in `mind.kbank` on a live sensor
    /// observation via the bounded fuel-metered `ConjectureState` VM!
    pub fn eval_compiled_law_on_obs(
        &self,
        mind: &BlanketEnforcedResident,
        obs: &ExpTickObs,
        action: usize,
    ) -> Option<(i32, u32)> {
        let cid = self.law_concept_id?;
        let concept = mind.kbank.concepts.iter().find(|c| c.id == cid)?;
        let mut st = ConjectureState::from_sensor_window(
            &[*obs],
            &[action],
            0,
            0,
            DEFAULT_CONJECTURE_FUEL,
        );
        st.apply_program(&concept.ops);
        if st.halted_out_of_fuel {
            None
        } else {
            Some((st.acc, st.fuel_used))
        }
    }

    pub fn initial_belief(&self) -> PlannerBeliefState {
        self.planner.initial_belief()
    }

    pub fn decide_tick(
        &self,
        belief: &PlannerBeliefState,
        rem_h: usize,
        prices: VisiblePriceSpec,
    ) -> PlannerDecision {
        self.planner.decide(belief, rem_h, &prices)
    }

    pub fn update_belief(
        &self,
        belief: &PlannerBeliefState,
        action: usize,
        obs: &ExpTickObs,
    ) -> PlannerBeliefState {
        let mut next = *belief;
        self.planner.observe_and_update(&mut next, action, obs);
        next
    }
}

// ============================================================================
// Mechanism #1: Reducibility-Gated Deliberation (`epistemic_gap > tau`)
// Mechanism #2: Compute-Weighted Sleep Compilation (`Memoize -> Refactor -> Forget`)
// ============================================================================

/// Configuration for Mechanism #1 Reducibility-Gated Deliberation (`#474` / `#457`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReducibilityGateConfig {
    /// Calibrated epistemic-gap threshold `tau` in Q12 (`4096 == 1.0`, default `1280`).
    /// When `epistemic_gap_q12 <= tau_q12` and System 1 verifies `100%` on demos, `AgentMindV2`
    /// answers in `O(1)` (`0` MCTS rollouts); otherwise escalates to paid Loop A deliberation!
    pub tau_q12: i32,
    /// Minimum paid Loop A rollout budget when `epistemic_gap_q12 > tau_q12` (default `16`).
    pub min_rollouts: usize,
    /// Maximum paid Loop A rollout budget at maximal epistemic gap (default `200`).
    pub max_rollouts: usize,
    /// Whether compiled `KBank` macros may participate in System 1 / Loop A search.
    pub use_kbank: bool,
}

impl Default for ReducibilityGateConfig {
    fn default() -> Self {
        Self {
            tau_q12: 1280,
            min_rollouts: 16,
            max_rollouts: 200,
            use_kbank: true,
        }
    }
}

/// Calibrated pure-integer epistemic-gap assessment from ONE `O(1)` pass through `AgentMindV2`'s
/// main SSM + Sparse `2*E8` MoE backbone (ZERO MCTS rollouts!).
#[derive(Clone, Debug)]
pub struct EpistemicGapEstimate {
    /// Combined calibrated epistemic gap in Q12 (`0..=4096`).
    pub epistemic_gap_q12: i32,
    /// Normalized Shannon entropy of main-backbone policy priors in Q12 (`0..=4096`).
    pub policy_entropy_q12: i32,
    /// Top-1 vs Top-2 probability margin deficit in Q12 (`0..=4096`).
    pub margin_deficit_q12: i32,
    /// `KBank` counterexample pressure in Q12.
    pub counterexample_pressure_q12: i32,
    /// `O(1)` System-1 direct greedy program produced with ZERO MCTS branching.
    pub sys1_ops: Vec<CoreOp>,
    /// Verified in-episode demo match score of `sys1_ops` in Q12 (`4096 == 100%`).
    pub sys1_demo_score_q12: i32,
}

/// Outcome of Mechanism #1 Reducibility-Gated Deliberation (`O(1)` System 1 vs paid Loop A).
#[derive(Clone, Debug)]
pub struct GatedDeliberationOutcome {
    pub best_ops: Vec<CoreOp>,
    pub demo_score_q12: i32,
    pub epistemic_gap_q12: i32,
    pub policy_entropy_q12: i32,
    /// `false` = solved in `O(1)` fast System 1 (`0` rollouts); `true` = escalated to paid Loop A!
    pub used_system2: bool,
    pub allocated_budget: usize,
    pub rollouts_used: usize,
    pub memoized_priority: Option<u64>,
}

/// Report from Mechanism #2 Compute-Weighted Sleep Compilation (`Memoize -> Refactor -> Forget`).
#[derive(Clone, Debug)]
pub struct ComputeWeightedSleepReport {
    pub entries_processed: usize,
    pub total_replay_episodes_queued: usize,
    pub sleep_episodes_replayed: usize,
    /// Entries prioritized strictly in descending `rollouts_spent * mdl_gain_q8` order:
    /// `(entry_id, rollouts_spent, mdl_gain_q8, priority_weight, replay_repeats, graduated_to_o1)`.
    pub entry_summaries: Vec<(u32, u32, u32, u64, usize, bool)>,
    pub graduated_to_o1: usize,
    pub remaining_in_queue: usize,
    pub active_forgotten_total: u64,
}

/// Compute exact pure-integer normalized Shannon entropy in Q12 (`0..=4096`) over a slice of Q12
/// probabilities summing to `~4096`.
fn normalized_entropy_q12(probs_q12: &[i32]) -> i32 {
    let n = probs_q12.len();
    if n <= 1 {
        return 0;
    }
    let sum: i64 = probs_q12.iter().map(|&p| p.max(0) as i64).sum::<i64>().max(1);
    let mut h_q12: i64 = 0;
    for &p in probs_q12 {
        if p <= 0 {
            continue;
        }
        let p_q15 = (((p as i64) * Q15_ONE as i64) / sum).clamp(1, Q15_ONE as i64) as u32;
        let nl = neg_log2_q12(p_q15) as i64;
        h_q12 += (p_q15 as i64 * nl) >> 15;
    }
    // Max entropy log2(n) in Q12 = neg_log2_q12(Q15_ONE / n)
    let max_h = neg_log2_q12((Q15_ONE as u32 / (n as u32)).max(1)).max(1) as i64;
    ((h_q12 * Q12_ONE as i64) / max_h).clamp(0, Q12_ONE as i64) as i32
}

/// Mechanism #1 (`O(1)` System 1 + Calibrated Epistemic Gap):
/// Queries `AgentMindV2`'s main SSM + Sparse `2*E8` MoE backbone greedily with ZERO MCTS branching
/// (up to `MCTS_MAX_DEPTH` well-typed steps, stopping the instant `eval_program_on_demos == 4096`),
/// computing calibrated `epistemic_gap_q12` from backbone policy entropy, top-1/top-2 margin,
/// System-1 demo verification deficit, and `KBank` counterexample pressure!
pub fn estimate_epistemic_gap_and_sys1(
    mind: &mut BlanketEnforcedResident,
    demos: &[([u8; GRID_CELLS], [u8; GRID_CELLS])],
    use_kbank: bool,
) -> EpistemicGapEstimate {
    if demos.is_empty() {
        return EpistemicGapEstimate {
            epistemic_gap_q12: 0,
            policy_entropy_q12: 0,
            margin_deficit_q12: 0,
            counterexample_pressure_q12: 0,
            sys1_ops: Vec::new(),
            sys1_demo_score_q12: Q12_ONE,
        };
    }

    let (prims, obs_syms) = build_demo_candidate_primitives(demos);
    let mut actions: Vec<MctsAction> = Vec::new();
    if use_kbank {
        for c in &mind.kbank.concepts {
            if c.source_domain == ConjectureDomain::SpatialProgram.to_u8() && !c.ops.is_empty() {
                actions.push(MctsAction::KBankMacro {
                    concept_id: c.id,
                    ops: c.ops.clone(),
                });
            }
        }
    }
    for p in prims {
        actions.push(MctsAction::Primitive(p));
    }

    // 1. O(1) Greedy System-1 rollout directly from main AgentMindV2 backbone (0 MCTS rollouts!)
    let mut sys1_ops: Vec<CoreOp> = Vec::new();
    let mut live = TypeLiveness::root();
    let mut sys1_score = eval_program_on_demos(&[], demos);
    let mut ent_sum: i64 = 0;
    let mut margin_def_sum: i64 = 0;
    let mut step_cnt: i64 = 0;

    for _depth in 0..MCTS_MAX_DEPTH {
        if sys1_score == Q12_ONE {
            break;
        }
        let legal = filter_legal_actions(&actions, live, &sys1_ops);
        if legal.is_empty() {
            break;
        }
        let residual: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> = if sys1_ops.is_empty() {
            demos.to_vec()
        } else {
            demos
                .iter()
                .map(|&(inp, tgt)| (apply_grid_program(&sys1_ops, &inp), tgt))
                .collect()
        };
        let (bb_probs, _) = backbone_loop_a_prior_and_value(mind, &residual, &sys1_ops, &obs_syms);
        let sig = demo_structural_signature(&residual);

        // Score every legal action strictly from main-backbone probs (+ KBank similarity if enabled)
        let mut legal_probs = Vec::with_capacity(legal.len());
        for &ai in &legal {
            let p = match &actions[ai] {
                MctsAction::Primitive(op) => bb_probs[op.policy_slot(&obs_syms)],
                MctsAction::KBankMacro { concept_id, .. } => {
                    if let Some(c) = mind.kbank.concepts.iter().find(|c| c.id == *concept_id) {
                        let sim = sig_similarity_q12(&sig, &c.demo_signature);
                        if sim >= 3600 {
                            sim
                        } else {
                            (sim.max(0) / 2).max(16)
                        }
                    } else {
                        16
                    }
                }
            };
            legal_probs.push(p.max(1));
        }

        let sum_p: i64 = legal_probs.iter().map(|&v| v as i64).sum::<i64>().max(1);
        let norm_probs: Vec<i32> = legal_probs
            .iter()
            .map(|&v| ((v as i64 * Q12_ONE as i64) / sum_p) as i32)
            .collect();
        ent_sum += normalized_entropy_q12(&norm_probs) as i64;
        let mut sorted_p = norm_probs.clone();
        sorted_p.sort_unstable_by(|a, b| b.cmp(a));
        let top1 = sorted_p.first().copied().unwrap_or(0);
        let top2 = sorted_p.get(1).copied().unwrap_or(0);
        margin_def_sum += (Q12_ONE - (top1 - top2).max(0)).clamp(0, Q12_ONE) as i64;
        step_cnt += 1;

        let best_li = norm_probs
            .iter()
            .enumerate()
            .max_by_key(|&(_, &p)| p)
            .map(|(i, _)| i)
            .unwrap_or(0);
        let chosen = &actions[legal[best_li]];
        chosen.append_ops(&mut sys1_ops);
        live = match chosen {
            MctsAction::Primitive(op) => live.advance(*op),
            MctsAction::KBankMacro { .. } => TypeLiveness::root(),
        };
        let sc = eval_program_on_demos(&sys1_ops, demos);
        if sc > sys1_score {
            sys1_score = sc;
        }
    }

    let policy_entropy_q12 = if step_cnt > 0 {
        (ent_sum / step_cnt) as i32
    } else {
        0
    };
    let margin_deficit_q12 = if step_cnt > 0 {
        (margin_def_sum / step_cnt) as i32
    } else {
        0
    };
    let ce_pressure_q12 = if sys1_score < Q12_ONE {
        let n_ce = mind
            .kbank
            .counterexamples
            .iter()
            .filter(|ce| ce.domain == ConjectureDomain::SpatialProgram.to_u8())
            .count()
            .min(8) as i32;
        n_ce * 64
    } else {
        0
    };

    let demo_deficit_q12 = (Q12_ONE - sys1_score).clamp(0, Q12_ONE);
    // Calibrated pure-integer epistemic gap:
    // - When System 1 solves 100% on demos (`demo_deficit == 0`), gap is purely residual policy
    //   uncertainty `(entropy + margin_deficit) / 8` (well below `tau = 1280` once distilled!).
    // - When System 1 fails (`demo_deficit > 0`), gap surges proportionally to failure + uncertainty!
    let epistemic_gap_q12 = if sys1_score == Q12_ONE {
        ((policy_entropy_q12 + margin_deficit_q12) / 8).clamp(0, Q12_ONE)
    } else {
        (((demo_deficit_q12 * 2 + policy_entropy_q12 + margin_deficit_q12) / 4)
            + 1280
            + ce_pressure_q12)
            .clamp(0, Q12_ONE)
    };

    EpistemicGapEstimate {
        epistemic_gap_q12,
        policy_entropy_q12,
        margin_deficit_q12,
        counterexample_pressure_q12: ce_pressure_q12,
        sys1_ops,
        sys1_demo_score_q12: sys1_score,
    }
}

/// Mechanism #1 + Mechanism #2 (Memoize): Reducibility-Gated Deliberation!
/// - Evaluates `epistemic_gap_q12` in `O(1)` (0 MCTS rollouts).
/// - If `epistemic_gap_q12 <= cfg.tau_q12 && sys1_demo_score_q12 == Q12_ONE`: returns immediately
///   via **System 1 `O(1)` fast path (`0` rollouts, `used_system2 = false`)**!
/// - Otherwise escalates to paid System-2 Loop A PUCT-MCTS with variable rollout budget proportional
///   to `epistemic_gap_q12` (`cfg.min_rollouts..=cfg.max_rollouts`).
/// - Whenever paid System-2 discovers a verified solution (`rollouts_used > 0 && score == 4096`),
///   automatically memoizes it into `mind.kbank` AND `mind.kbank.sleep_compile_queue` with exact
///   compute weight **`priority_weight = rollouts_spent * mdl_gain_q8`**!
pub fn deliberate_reducibility_gated(
    mind: &mut BlanketEnforcedResident,
    demos: &[([u8; GRID_CELLS], [u8; GRID_CELLS])],
    cfg: ReducibilityGateConfig,
) -> GatedDeliberationOutcome {
    let gap = estimate_epistemic_gap_and_sys1(mind, demos, cfg.use_kbank);
    if gap.epistemic_gap_q12 <= cfg.tau_q12 && gap.sys1_demo_score_q12 == Q12_ONE {
        return GatedDeliberationOutcome {
            best_ops: gap.sys1_ops,
            demo_score_q12: gap.sys1_demo_score_q12,
            epistemic_gap_q12: gap.epistemic_gap_q12,
            policy_entropy_q12: gap.policy_entropy_q12,
            used_system2: false,
            allocated_budget: 0,
            rollouts_used: 0,
            memoized_priority: None,
        };
    }

    // Variable-depth rollout budget strictly proportional to excess `epistemic_gap_q12 - tau_q12`!
    let excess = (gap.epistemic_gap_q12 - cfg.tau_q12).max(1) as usize;
    let span = (Q12_ONE - cfg.tau_q12).max(1) as usize;
    let allocated_budget = (cfg.min_rollouts
        + ((cfg.max_rollouts.saturating_sub(cfg.min_rollouts)) * excess) / span)
        .clamp(cfg.min_rollouts, cfg.max_rollouts);

    let use_backbone = mind.sleep_epochs > 0 && mind.kbank.distilled_count > 0;
    let out = if use_backbone {
        let half = (allocated_budget / 2).max(16);
        let guided = mind.deliberate_spatial(demos, half, cfg.use_kbank, true);
        if guided.demo_score_q12 == Q12_ONE {
            guided
        } else {
            let rem = allocated_budget.saturating_sub(half).max(1);
            let unif = mind.deliberate_spatial(demos, rem, cfg.use_kbank, false);
            if unif.demo_score_q12 >= guided.demo_score_q12 {
                DeliberationOutcome {
                    rollouts_used: guided.rollouts_used + unif.rollouts_used,
                    ..unif
                }
            } else {
                DeliberationOutcome {
                    rollouts_used: guided.rollouts_used + unif.rollouts_used,
                    ..guided
                }
            }
        }
    } else {
        mind.deliberate_spatial(demos, allocated_budget, cfg.use_kbank, false)
    };

    // Mechanism #2 Memoize: record expensive Loop A solution with `priority = rollouts_spent * mdl_gain_q8`!
    let mut memoized_priority = None;
    if out.demo_score_q12 == Q12_ONE && !out.best_ops.is_empty() {
        let sig = demo_structural_signature(demos);
        let cid = mind.kbank.compile_concept(
            None,
            ConjectureDomain::SpatialProgram.to_u8(),
            out.best_ops.clone(),
            sig,
        );
        let baseline_q12 = eval_program_on_demos(&[], demos);
        let gain_q12 = (Q12_ONE - baseline_q12).max(256) as u32;
        let ops_len = out.best_ops.len().max(1) as u32;
        let mdl_gain_q8 = ((gain_q12 * 256) / (ops_len * 16)).clamp(64, 4096);
        let r_spent = out.rollouts_used.max(1) as u32;
        let priority_weight = (r_spent as u64) * (mdl_gain_q8 as u64);
        let eid = mind.kbank.next_tension_id;
        mind.kbank.next_tension_id += 1;
        mind.kbank.sleep_compile_queue.push(ComputeWeightedSleepEntry {
            id: eid,
            demos: demos.to_vec(),
            ops: out.best_ops.clone(),
            rollouts_spent: r_spent,
            mdl_gain_q8,
            priority_weight,
            concept_id: cid,
        });
        memoized_priority = Some(priority_weight);
    }

    GatedDeliberationOutcome {
        best_ops: out.best_ops,
        demo_score_q12: out.demo_score_q12,
        epistemic_gap_q12: gap.epistemic_gap_q12,
        policy_entropy_q12: gap.policy_entropy_q12,
        used_system2: true,
        allocated_budget,
        rollouts_used: out.rollouts_used,
        memoized_priority,
    }
}

/// Mechanism #2 (`Refactor -> Forget`): Compute-Weighted Sleep Compilation!
/// 1. Prioritizes pending memoized Loop A solutions strictly by **`rollouts_spent * mdl_gain_q8`** descending.
/// 2. Allocates proportionally higher `ParAD` BPTT replay weight (`1..=5` repeats) to expensive
///    irreducible discoveries and distills them directly into `AgentMindV2`'s main SSM+`2*E8` MoE weights!
/// 3. Re-evaluates each compiled entry in pure `O(1)` (`use_kbank = false`, `0` MCTS rollouts!):
///    once `AgentMindV2` reproduces the solution in `O(1)` with `epistemic_gap_q12 <= tau_q12`,
///    **actively forgets (`#281`)** the raw working-memory trace from `sleep_compile_queue`!
pub fn compute_weighted_sleep_compile(
    mind: &mut BlanketEnforcedResident,
    sleep_epochs: u32,
    tau_q12: i32,
) -> ComputeWeightedSleepReport {
    let mut queue = std::mem::take(&mut mind.kbank.sleep_compile_queue);
    if queue.is_empty() {
        return ComputeWeightedSleepReport {
            entries_processed: 0,
            total_replay_episodes_queued: 0,
            sleep_episodes_replayed: 0,
            entry_summaries: Vec::new(),
            graduated_to_o1: 0,
            remaining_in_queue: 0,
            active_forgotten_total: mind.kbank.forgotten_count,
        };
    }

    // 1. Sort strictly by `rollouts_spent * mdl_gain_q8` descending!
    queue.sort_by(|a, b| b.priority_weight.cmp(&a.priority_weight).then_with(|| a.id.cmp(&b.id)));
    let max_prio = queue[0].priority_weight.max(1);

    // 1b. Mechanism #2 **Refactor** (`Memoize -> Refactor -> Forget`):
    // Prune any redundant/no-op `CoreOp`s (e.g. a KBank macro prefix that had zero effect on a
    // simpler input) whenever removing an op preserves exact `Q12_ONE` (4096) score on `demos`,
    // strictly minimizing MDL before distilling into `AgentMindV2`'s backbone!
    for entry in &mut queue {
        let mut refactored = entry.ops.clone();
        let mut improved = true;
        while improved && refactored.len() > 1 {
            improved = false;
            for drop_i in 0..refactored.len() {
                let mut cand = Vec::with_capacity(refactored.len() - 1);
                for (j, &op) in refactored.iter().enumerate() {
                    if j != drop_i {
                        cand.push(op);
                    }
                }
                if eval_program_on_demos(&cand, &entry.demos) == Q12_ONE {
                    refactored = cand;
                    improved = true;
                    break;
                }
            }
        }
        if refactored.len() < entry.ops.len() {
            entry.ops = refactored;
            if let Some(c) = mind.kbank.concepts.iter_mut().find(|c| c.id == entry.concept_id) {
                c.ops = entry.ops.clone();
            }
        }
    }

    // 2. Compute-weighted awake-bridge + sleep `ParAD` BPTT distillation into main backbone weights!
    // Distribute each entry's `repeats + 2` passes evenly across `0..max_passes` so expensive
    // high-priority discoveries get strictly more replay weight (`2..=6`) without starving cheaper
    // discoveries at the tail of the pass schedule.
    let mut total_queued = 0usize;
    let mut repeats_per_entry = Vec::with_capacity(queue.len());
    for entry in &queue {
        // Compute-weighted replay allocation (`2..=6` repeats proportional to `rollouts_spent * mdl_gain_q8`)
        let repeats = (2 + ((entry.priority_weight * 4) / max_prio) as usize).clamp(2, 6);
        repeats_per_entry.push(repeats);
    }
    let max_passes = repeats_per_entry.iter().copied().max().unwrap_or(2) + 2;
    let mut queued_once = vec![false; queue.len()];
    for pass in 0..max_passes {
        for (idx, entry) in queue.iter().enumerate() {
            let target_passes = repeats_per_entry[idx] + 2;
            // Bresenham spread of `target_passes` evenly over `0..max_passes`
            let cur_slot = ((pass + 1) * target_passes) / max_passes;
            let prev_slot = (pass * target_passes) / max_passes;
            if cur_slot > prev_slot {
                let q_rep = if !queued_once[idx] {
                    queued_once[idx] = true;
                    repeats_per_entry[idx]
                } else {
                    0
                };
                let (_, rec) = distill_conjecture_awake_and_queue_sleep(
                    mind,
                    &entry.demos,
                    &entry.ops,
                    1024,
                    q_rep,
                );
                total_queued += rec;
            }
        }
    }

    let epochs = sleep_epochs.clamp(1, 16);
    let mut sleep_replayed = 0usize;
    for ep in 0..epochs {
        let lr = if ep < 3 { 4 } else { 2 };
        let rep = mind.sleep_bptt_epoch(lr, 32, 320);
        sleep_replayed += rep.episodes_replayed;
    }

    // Targeted second-chance hippocampal rehearsal for any entry that hasn't yet crossed the O(1)
    // epistemic-gap threshold (prevents a long multi-step entry from crowding out shorter entries
    // in the shared replay buffer without inflating its compute-weighted priority).
    let mut needs_rehearsal = Vec::new();
    for (idx, entry) in queue.iter().enumerate() {
        let chk = estimate_epistemic_gap_and_sys1(mind, &entry.demos, false);
        if !(chk.sys1_demo_score_q12 == Q12_ONE && chk.epistemic_gap_q12 <= tau_q12) {
            needs_rehearsal.push(idx);
        }
    }
    if !needs_rehearsal.is_empty() {
        for _ in 0..4 {
            for &idx in &needs_rehearsal {
                let entry = &queue[idx];
                let (_, rec) =
                    distill_conjecture_awake_and_queue_sleep(mind, &entry.demos, &entry.ops, 1024, 1);
                total_queued += rec;
            }
            for (idx, entry) in queue.iter().enumerate() {
                if !needs_rehearsal.contains(&idx) {
                    let _ = distill_conjecture_awake_and_queue_sleep(
                        mind,
                        &entry.demos,
                        &entry.ops,
                        512,
                        0,
                    );
                }
            }
        }
        for _ in 0..2 {
            let rep = mind.sleep_bptt_epoch(2, 32, 320);
            sleep_replayed += rep.episodes_replayed;
        }
    }

    // 3. Verify O(1) pure-backbone reproduction (`use_kbank = false`, 0 rollouts!) & actively forget!
    let mut remaining = Vec::new();
    let mut entry_summaries = Vec::with_capacity(queue.len());
    let mut graduated = 0usize;
    for (entry, repeats) in queue.into_iter().zip(repeats_per_entry.into_iter()) {
        let check = estimate_epistemic_gap_and_sys1(mind, &entry.demos, false);
        let grad_ok = check.sys1_demo_score_q12 == Q12_ONE && check.epistemic_gap_q12 <= tau_q12;
        entry_summaries.push((
            entry.id,
            entry.rollouts_spent,
            entry.mdl_gain_q8,
            entry.priority_weight,
            repeats,
            grad_ok,
        ));
        if grad_ok {
            graduated += 1;
            mind.kbank.o1_graduated_count += 1;
            mind.kbank.forgotten_count += 1;
            mind.kbank.actively_forget_resolved(&entry.ops);
        } else {
            remaining.push(entry);
        }
    }
    let remaining_len = remaining.len();
    mind.kbank.sleep_compile_queue = remaining;

    ComputeWeightedSleepReport {
        entries_processed: entry_summaries.len(),
        total_replay_episodes_queued: total_queued,
        sleep_episodes_replayed: sleep_replayed,
        entry_summaries,
        graduated_to_o1: graduated,
        remaining_in_queue: remaining_len,
        active_forgotten_total: mind.kbank.forgotten_count,
    }
}
