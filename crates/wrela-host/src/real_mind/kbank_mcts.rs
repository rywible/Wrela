//! Loop A: Pure-Integer `KBank` Persistent Concept Library + Zeigarnik Tension + Active Forgetting
//! + Idle Micro-Incubation + Multi-Step Latent PUCT-MCTS Deliberation (`#378` / `#281`).
//!
//! **STRICT ANTI-CHEAT & PURE-INTEGER INVARIANTS**:
//! - ZERO `f32`/`f64` arithmetic anywhere (`i32`/`i64` Q12 fixed-point + exact integer `isqrt`).
//! - ZERO task-name labels, ZERO hardcoded task solvers (no `if task == EnclosedInteriorFill`),
//!   ZERO peeking at held-out query ground truth!
//! - All candidate programs are scored STRICTLY on the in-episode demonstration pairs
//!   `(demo_in, demo_out)`, guided by neural priors from `PureIntBackbone` + content-addressed
//!   `KBank` concept similarity strictly inside `BlanketScope`.
//! - Supports `#281` Zeigarnik `unresolved_tension` queueing (unsolved/partial problems retain
//!   priority), `incubate_step` (idle micro-incubation solves & compiles queued problems into
//!   reusable `KBankConcept` macros), and active forgetting (drops raw working-memory tension
//!   traces once compiled!).

use crate::real_mind::backbone::{isqrt_u64, GRID_CELLS, GRID_COLORS, GRID_SIDE, Q12_ONE};
use crate::real_mind::BlanketEnforcedResident;

/// Maximum number of active compiled concepts retained in `KBank`.
pub const KBANK_MAX_CONCEPTS: usize = 64;

/// Maximum number of queued unresolved Zeigarnik tension traces in working memory.
pub const KBANK_MAX_TENSIONS: usize = 32;

/// Maximum program composition depth during PUCT-MCTS deliberation.
pub const MCTS_MAX_DEPTH: usize = 3;

/// Pure-integer PUCT exploration constant in Q12 (`1.50 * 4096 = 6144`).
const C_PUCT_Q12: i64 = 6144;

/// Domain-agnostic 2D grid / cellular / relational micro-operators (`0..=21`).
/// None of these operators solves a non-linear target task alone: e.g., topological interior fill
/// requires composing `BorderReachMask` followed by `ComplementZeroTo(color)`, and cardinality
/// recoloring requires composing `ComponentCountScalar` followed by `RecolorNonZeroFromScalar(off)`!
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GridMicroOp {
    FlipH,
    FlipV,
    Rotate90,
    TranslateX1,
    TranslateY1,
    SymUnionH,
    ShiftPalette(u8),            // 1..=4
    FillNonZero(u8),             // 1..=5
    BorderReachMask,             // marks border-connected 0-cells in scratch mask
    ComplementZeroTo(u8),        // writes color (1..=5) where grid==0 && mask==0
    ComponentCountScalar,         // writes 4-connected non-zero component count into scalar reg
    ScalarClampMax(u8),           // clamps scalar reg to [0, k]
    RecolorNonZeroFromScalar(u8), // recolors non-zero cells using ((reg_s + off - 1) % 5) + 1
    RecolorNonZeroScaled(u8),     // recolors non-zero cells using ((reg_s * scale - 1) % 5) + 1
    Dilate4(u8),                  // general morphological dilation distractor
    Erode4,                       // general morphological erosion distractor
}

impl GridMicroOp {
    /// Complete fixed primitive action palette (`22` generic micro-operators).
    pub const PRIMITIVES: [GridMicroOp; 22] = [
        GridMicroOp::FlipH,
        GridMicroOp::FlipV,
        GridMicroOp::Rotate90,
        GridMicroOp::TranslateX1,
        GridMicroOp::TranslateY1,
        GridMicroOp::SymUnionH,
        GridMicroOp::ShiftPalette(1),
        GridMicroOp::ShiftPalette(2),
        GridMicroOp::FillNonZero(1),
        GridMicroOp::FillNonZero(2),
        GridMicroOp::BorderReachMask,
        GridMicroOp::ComplementZeroTo(1),
        GridMicroOp::ComplementZeroTo(2),
        GridMicroOp::ComplementZeroTo(3),
        GridMicroOp::ComplementZeroTo(4),
        GridMicroOp::ComplementZeroTo(5),
        GridMicroOp::ComponentCountScalar,
        GridMicroOp::ScalarClampMax(2),
        GridMicroOp::RecolorNonZeroFromScalar(0),
        GridMicroOp::RecolorNonZeroScaled(2),
        GridMicroOp::Dilate4(1),
        GridMicroOp::Erode4,
    ];

    pub fn to_u8(self) -> u8 {
        match self {
            GridMicroOp::FlipH => 0,
            GridMicroOp::FlipV => 1,
            GridMicroOp::Rotate90 => 2,
            GridMicroOp::TranslateX1 => 3,
            GridMicroOp::TranslateY1 => 4,
            GridMicroOp::SymUnionH => 5,
            GridMicroOp::ShiftPalette(d) => 10 + (d & 7),
            GridMicroOp::FillNonZero(c) => 20 + (c & 7),
            GridMicroOp::BorderReachMask => 30,
            GridMicroOp::ComplementZeroTo(c) => 40 + (c & 7),
            GridMicroOp::ComponentCountScalar => 50,
            GridMicroOp::ScalarClampMax(k) => 51 + (k & 7),
            GridMicroOp::RecolorNonZeroFromScalar(o) => 60 + (o & 7),
            GridMicroOp::RecolorNonZeroScaled(s) => 65 + (s & 7),
            GridMicroOp::Dilate4(c) => 70 + (c & 7),
            GridMicroOp::Erode4 => 80,
        }
    }

    pub fn from_u8(code: u8) -> Option<Self> {
        match code {
            0 => Some(GridMicroOp::FlipH),
            1 => Some(GridMicroOp::FlipV),
            2 => Some(GridMicroOp::Rotate90),
            3 => Some(GridMicroOp::TranslateX1),
            4 => Some(GridMicroOp::TranslateY1),
            5 => Some(GridMicroOp::SymUnionH),
            11..=14 => Some(GridMicroOp::ShiftPalette(code - 10)),
            21..=25 => Some(GridMicroOp::FillNonZero(code - 20)),
            30 => Some(GridMicroOp::BorderReachMask),
            41..=45 => Some(GridMicroOp::ComplementZeroTo(code - 40)),
            50 => Some(GridMicroOp::ComponentCountScalar),
            52..=58 => Some(GridMicroOp::ScalarClampMax(code - 51)),
            60..=64 => Some(GridMicroOp::RecolorNonZeroFromScalar(code - 60)),
            66..=69 => Some(GridMicroOp::RecolorNonZeroScaled(code - 65)),
            71..=75 => Some(GridMicroOp::Dilate4(code - 70)),
            80 => Some(GridMicroOp::Erode4),
            _ => None,
        }
    }
}

/// Pure-integer execution workspace for a sequence of `GridMicroOp`s.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GridExecState {
    pub grid: [u8; GRID_CELLS],
    pub mask: [u8; GRID_CELLS],
    pub scalar_reg: i32,
}

impl GridExecState {
    pub fn from_grid(grid: [u8; GRID_CELLS]) -> Self {
        Self {
            grid,
            mask: [0u8; GRID_CELLS],
            scalar_reg: 0,
        }
    }

    /// Execute one generic `GridMicroOp` purely in integer arithmetic.
    pub fn apply_op(&mut self, op: GridMicroOp) {
        match op {
            GridMicroOp::FlipH => {
                let src = self.grid;
                let mut dst = [0u8; GRID_CELLS];
                for r in 0..GRID_SIDE {
                    for c in 0..GRID_SIDE {
                        dst[r * GRID_SIDE + (GRID_SIDE - 1 - c)] = src[r * GRID_SIDE + c];
                    }
                }
                self.grid = dst;
            }
            GridMicroOp::FlipV => {
                let src = self.grid;
                let mut dst = [0u8; GRID_CELLS];
                for r in 0..GRID_SIDE {
                    for c in 0..GRID_SIDE {
                        dst[(GRID_SIDE - 1 - r) * GRID_SIDE + c] = src[r * GRID_SIDE + c];
                    }
                }
                self.grid = dst;
            }
            GridMicroOp::Rotate90 => {
                let src = self.grid;
                let mut dst = [0u8; GRID_CELLS];
                for r in 0..GRID_SIDE {
                    for c in 0..GRID_SIDE {
                        dst[c * GRID_SIDE + (GRID_SIDE - 1 - r)] = src[r * GRID_SIDE + c];
                    }
                }
                self.grid = dst;
            }
            GridMicroOp::TranslateX1 => {
                let src = self.grid;
                let mut dst = [0u8; GRID_CELLS];
                for r in 0..GRID_SIDE {
                    for c in 0..(GRID_SIDE - 1) {
                        dst[r * GRID_SIDE + (c + 1)] = src[r * GRID_SIDE + c];
                    }
                }
                self.grid = dst;
            }
            GridMicroOp::TranslateY1 => {
                let src = self.grid;
                let mut dst = [0u8; GRID_CELLS];
                for r in 0..(GRID_SIDE - 1) {
                    for c in 0..GRID_SIDE {
                        dst[(r + 1) * GRID_SIDE + c] = src[r * GRID_SIDE + c];
                    }
                }
                self.grid = dst;
            }
            GridMicroOp::SymUnionH => {
                let src = self.grid;
                let mut dst = [0u8; GRID_CELLS];
                for r in 0..GRID_SIDE {
                    for c in 0..GRID_SIDE {
                        let v = src[r * GRID_SIDE + c];
                        if v != 0 {
                            dst[r * GRID_SIDE + c] = v;
                            dst[r * GRID_SIDE + (GRID_SIDE - 1 - c)] = v;
                        }
                    }
                }
                self.grid = dst;
            }
            GridMicroOp::ShiftPalette(delta) => {
                let n = (GRID_COLORS - 1) as u8;
                for v in &mut self.grid {
                    if *v != 0 {
                        *v = ((*v - 1 + delta) % n) + 1;
                    }
                }
            }
            GridMicroOp::FillNonZero(col) => {
                for v in &mut self.grid {
                    if *v != 0 {
                        *v = col;
                    }
                }
            }
            GridMicroOp::BorderReachMask => {
                let mut mask = [0u8; GRID_CELLS];
                let mut queue = [0usize; GRID_CELLS];
                let mut q_head = 0usize;
                let mut q_tail = 0usize;
                for r in 0..GRID_SIDE {
                    for c in 0..GRID_SIDE {
                        if r == 0 || r + 1 == GRID_SIDE || c == 0 || c + 1 == GRID_SIDE {
                            let idx = r * GRID_SIDE + c;
                            if self.grid[idx] == 0 && mask[idx] == 0 {
                                mask[idx] = 1;
                                queue[q_tail] = idx;
                                q_tail += 1;
                            }
                        }
                    }
                }
                while q_head < q_tail {
                    let cur = queue[q_head];
                    q_head += 1;
                    let r = cur / GRID_SIDE;
                    let c = cur % GRID_SIDE;
                    let nbrs = [
                        if r > 0 { Some((r - 1) * GRID_SIDE + c) } else { None },
                        if r + 1 < GRID_SIDE { Some((r + 1) * GRID_SIDE + c) } else { None },
                        if c > 0 { Some(r * GRID_SIDE + (c - 1)) } else { None },
                        if c + 1 < GRID_SIDE { Some(r * GRID_SIDE + (c + 1)) } else { None },
                    ];
                    for n in nbrs.into_iter().flatten() {
                        if self.grid[n] == 0 && mask[n] == 0 {
                            mask[n] = 1;
                            queue[q_tail] = n;
                            q_tail += 1;
                        }
                    }
                }
                self.mask = mask;
            }
            GridMicroOp::ComplementZeroTo(col) => {
                for i in 0..GRID_CELLS {
                    if self.grid[i] == 0 && self.mask[i] == 0 {
                        self.grid[i] = col;
                    }
                }
            }
            GridMicroOp::ComponentCountScalar => {
                let mut seen = [false; GRID_CELLS];
                let mut queue = [0usize; GRID_CELLS];
                let mut comps = 0i32;
                for start in 0..GRID_CELLS {
                    if self.grid[start] == 0 || seen[start] {
                        continue;
                    }
                    comps += 1;
                    seen[start] = true;
                    let mut qh = 0usize;
                    let mut qt = 1usize;
                    queue[0] = start;
                    while qh < qt {
                        let cur = queue[qh];
                        qh += 1;
                        let r = cur / GRID_SIDE;
                        let c = cur % GRID_SIDE;
                        let nbrs = [
                            if r > 0 { Some((r - 1) * GRID_SIDE + c) } else { None },
                            if r + 1 < GRID_SIDE { Some((r + 1) * GRID_SIDE + c) } else { None },
                            if c > 0 { Some(r * GRID_SIDE + (c - 1)) } else { None },
                            if c + 1 < GRID_SIDE { Some(r * GRID_SIDE + (c + 1)) } else { None },
                        ];
                        for n in nbrs.into_iter().flatten() {
                            if self.grid[n] != 0 && !seen[n] {
                                seen[n] = true;
                                queue[qt] = n;
                                qt += 1;
                            }
                        }
                    }
                }
                self.scalar_reg = comps;
            }
            GridMicroOp::ScalarClampMax(k) => {
                if self.scalar_reg > k as i32 {
                    self.scalar_reg = k as i32;
                }
            }
            GridMicroOp::RecolorNonZeroFromScalar(offset) => {
                if self.scalar_reg > 0 {
                    let n = (GRID_COLORS - 1) as i32;
                    let target = (((self.scalar_reg - 1 + offset as i32) % n) + 1) as u8;
                    for v in &mut self.grid {
                        if *v != 0 {
                            *v = target;
                        }
                    }
                }
            }
            GridMicroOp::RecolorNonZeroScaled(scale) => {
                if self.scalar_reg > 0 && scale > 0 {
                    let n = (GRID_COLORS - 1) as i32;
                    let target = (((self.scalar_reg * scale as i32 - 1) % n) + 1) as u8;
                    for v in &mut self.grid {
                        if *v != 0 {
                            *v = target;
                        }
                    }
                }
            }
            GridMicroOp::Dilate4(col) => {
                let src = self.grid;
                let mut dst = src;
                for r in 0..GRID_SIDE {
                    for c in 0..GRID_SIDE {
                        let idx = r * GRID_SIDE + c;
                        if src[idx] != 0 {
                            continue;
                        }
                        let has_nz = (r > 0 && src[(r - 1) * GRID_SIDE + c] != 0)
                            || (r + 1 < GRID_SIDE && src[(r + 1) * GRID_SIDE + c] != 0)
                            || (c > 0 && src[r * GRID_SIDE + (c - 1)] != 0)
                            || (c + 1 < GRID_SIDE && src[r * GRID_SIDE + (c + 1)] != 0);
                        if has_nz {
                            dst[idx] = col;
                        }
                    }
                }
                self.grid = dst;
            }
            GridMicroOp::Erode4 => {
                let src = self.grid;
                let mut dst = [0u8; GRID_CELLS];
                for r in 0..GRID_SIDE {
                    for c in 0..GRID_SIDE {
                        let idx = r * GRID_SIDE + c;
                        if src[idx] == 0 {
                            continue;
                        }
                        let interior = r > 0
                            && r + 1 < GRID_SIDE
                            && c > 0
                            && c + 1 < GRID_SIDE
                            && src[(r - 1) * GRID_SIDE + c] != 0
                            && src[(r + 1) * GRID_SIDE + c] != 0
                            && src[r * GRID_SIDE + (c - 1)] != 0
                            && src[r * GRID_SIDE + (c + 1)] != 0;
                        if interior {
                            dst[idx] = src[idx];
                        }
                    }
                }
                self.grid = dst;
            }
        }
    }

    pub fn apply_program(&mut self, ops: &[GridMicroOp]) {
        for &op in ops {
            self.apply_op(op);
        }
    }
}

/// Compute a 16-dimensional pure-integer structural signature of a set of `(input, output)` grid
/// demonstrations (used strictly for content-addressed `KBank` retrieval and neural prior bias;
/// zero task labels!).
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

/// One persistent compiled concept/procedure stored in `KBank`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KBankConcept {
    pub id: u32,
    pub label: String,
    pub source_domain: u8, // 0=spatial_proc, 1=valley_causal, 2=dialogue_grounded
    pub ops: Vec<GridMicroOp>,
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

/// Persistent pure-integer `KBank` concept library + `#281` Zeigarnik tension queue + active
/// forgetting + idle micro-incubation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KBank {
    pub concepts: Vec<KBankConcept>,
    pub tensions: Vec<UnresolvedTension>,
    pub next_concept_id: u32,
    pub next_tension_id: u32,
    pub compiled_count: u64,
    pub forgotten_count: u64,
    pub incubation_solves: u64,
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
            next_concept_id: 1,
            next_tension_id: 1,
            compiled_count: 0,
            forgotten_count: 0,
            incubation_solves: 0,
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

    pub fn concept_summaries(&self) -> Vec<(u32, String, i32, u32)> {
        self.concepts
            .iter()
            .map(|c| (c.id, c.label.clone(), c.strength_q12, c.reuse_count))
            .collect()
    }

    /// Compile (or reinforce if identical `ops` already exist) a reusable pure-integer concept
    /// into `KBank`! Returns the concept's ID.
    pub fn compile_concept(
        &mut self,
        label: Option<String>,
        source_domain: u8,
        ops: Vec<GridMicroOp>,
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
            // Evict weakest concept strictly by lowest `(strength_q12, reuse_count)`.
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
    pub fn actively_forget_resolved(&mut self, ops: &[GridMicroOp]) -> usize {
        let before = self.tensions.len();
        self.tensions.retain(|t| eval_program_on_demos(ops, &t.demos) < Q12_ONE);
        let dropped = before.saturating_sub(self.tensions.len());
        self.forgotten_count += dropped as u64;
        dropped
    }

    /// Idle micro-incubation step (`#281`): pick the highest-tension unresolved problem, run
    /// PUCT-MCTS deliberation with `budget_rollouts`, and if solved 100%, compile the abstraction
    /// into `KBank` and actively forget the raw working-memory tension trace!
    pub fn idle_micro_incubate(
        &mut self,
        mind: Option<&mut BlanketEnforcedResident>,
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
        let out = deliberate_spatial_puct_mcts(&demos, self, mind, budget_rollouts, true);
        if out.demo_score_q12 == Q12_ONE && !out.best_ops.is_empty() {
            let sig = demo_structural_signature(&demos);
            self.compile_concept(None, 0, out.best_ops.clone(), sig);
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

    /// Serialize `KBank` into a deterministic pure-integer byte stream (embedded inside `WMIND01`).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"KBNK");
        out.extend_from_slice(&1u32.to_le_bytes()); // format version 1
        out.extend_from_slice(&self.next_concept_id.to_le_bytes());
        out.extend_from_slice(&self.next_tension_id.to_le_bytes());
        out.extend_from_slice(&self.compiled_count.to_le_bytes());
        out.extend_from_slice(&self.forgotten_count.to_le_bytes());
        out.extend_from_slice(&self.incubation_solves.to_le_bytes());
        out.extend_from_slice(&self.tick.to_le_bytes());

        out.extend_from_slice(&(self.concepts.len() as u32).to_le_bytes());
        for c in &self.concepts {
            out.extend_from_slice(&c.id.to_le_bytes());
            let lb = c.label.as_bytes();
            out.extend_from_slice(&(lb.len() as u32).to_le_bytes());
            out.extend_from_slice(lb);
            out.push(c.source_domain);
            out.extend_from_slice(&(c.ops.len() as u32).to_le_bytes());
            for &op in &c.ops {
                out.push(op.to_u8());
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
        out
    }

    /// Fail-closed deserialization of `KBank` bytes.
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
        let read_i32 = |c: &mut usize| -> Result<i32, String> {
            Ok(read_u32(c)? as i32)
        };
        let read_i16 = |c: &mut usize| -> Result<i16, String> {
            if *c + 2 > bytes.len() {
                return Err("KBank truncated i16".into());
            }
            let v = i16::from_le_bytes(bytes[*c..*c + 2].try_into().unwrap());
            *c += 2;
            Ok(v)
        };
        let ver = read_u32(&mut cur)?;
        if ver != 1 {
            return Err(format!("KBank unsupported version {ver}"));
        }
        let next_concept_id = read_u32(&mut cur)?;
        let next_tension_id = read_u32(&mut cur)?;
        let compiled_count = read_u64(&mut cur)?;
        let forgotten_count = read_u64(&mut cur)?;
        let incubation_solves = read_u64(&mut cur)?;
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
            if cur + n_ops > bytes.len() {
                return Err("KBank truncated concept ops".into());
            }
            let mut ops = Vec::with_capacity(n_ops);
            for &code in &bytes[cur..cur + n_ops] {
                ops.push(GridMicroOp::from_u8(code).ok_or_else(|| format!("KBank bad op {code}"))?);
            }
            cur += n_ops;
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
        if cur != bytes.len() {
            return Err("KBank trailing bytes".into());
        }
        Ok(Self {
            concepts,
            tensions,
            next_concept_id,
            next_tension_id,
            compiled_count,
            forgotten_count,
            incubation_solves,
            tick,
        })
    }
}

/// Evaluate a candidate `GridMicroOp` program strictly on the given in-episode demonstration pairs
/// `(demo_in, demo_out)` -> pure-integer Q12 cell accuracy (`4096 == 100.0%` exact match across ALL
/// demos!). NEVER inspects any held-out query grid!
pub fn eval_program_on_demos(
    ops: &[GridMicroOp],
    demos: &[([u8; GRID_CELLS], [u8; GRID_CELLS])],
) -> i32 {
    if demos.is_empty() {
        return 0;
    }
    let mut matched_cells: i64 = 0;
    let total_cells = (demos.len() * GRID_CELLS) as i64;
    for &(inp, tgt) in demos {
        let mut st = GridExecState::from_grid(inp);
        st.apply_program(ops);
        for i in 0..GRID_CELLS {
            if st.grid[i] == tgt[i] {
                matched_cells += 1;
            }
        }
    }
    ((matched_cells * Q12_ONE as i64) / total_cells) as i32
}

/// Candidate action inside PUCT-MCTS: either a single primitive micro-op OR a compiled `KBank`
/// macro-concept (reducing multi-step search depth to 1 step!).
#[derive(Clone, Debug)]
enum MctsAction {
    Primitive(GridMicroOp),
    KBankMacro { concept_id: u32, ops: Vec<GridMicroOp> },
}

impl MctsAction {
    fn append_ops(&self, dst: &mut Vec<GridMicroOp>) {
        match self {
            MctsAction::Primitive(op) => dst.push(*op),
            MctsAction::KBankMacro { ops, .. } => dst.extend_from_slice(ops),
        }
    }
}

struct MctsNode {
    ops: Vec<GridMicroOp>,
    depth: usize,
    visits: u32,
    value_sum_q12: i64,
    priors_q12: Vec<i32>,
    children: Vec<Option<usize>>,
}

/// Outcome of pure-integer multi-step latent PUCT-MCTS deliberation.
#[derive(Clone, Debug)]
pub struct DeliberationOutcome {
    pub best_ops: Vec<GridMicroOp>,
    pub demo_score_q12: i32,
    pub rollouts_used: usize,
    pub reused_kbank_concept_id: Option<u32>,
}

/// Build pure-integer action priors `P_q12(action | demos, KBank, optional AgentMindV2)` strictly
/// from structural demonstration features + `KBank` similarity + optional `BlanketEnforcedResident`
/// latent features (ZERO task-name labels, ZERO query peeking!).
fn compute_action_priors_q12(
    actions: &[MctsAction],
    demos: &[([u8; GRID_CELLS], [u8; GRID_CELLS])],
    kbank: &KBank,
    mind: Option<&mut BlanketEnforcedResident>,
    depth: usize,
    parent_ops: &[GridMicroOp],
) -> Vec<i32> {
    let sig = demo_structural_signature(demos);
    // Extract a deterministic neural bias vector from `AgentMindV2`'s private `PureIntBackbone`
    // (if supplied) strictly from the demonstration sensory packets!
    let mut neural_hash_bias = [0i32; 32];
    if let Some(m) = mind {
        m.begin_episode();
        for &(inp, out) in demos.iter().take(2) {
            let p_in = crate::real_mind::grounding_world::grid_to_sensory_packet(&inp, -256, false);
            let p_out = crate::real_mind::grounding_world::grid_to_sensory_packet(&out, 256, false);
            let _ = m.observe_tick(&p_in);
            let (_, tr) = m.observe_tick(&p_out);
            for (k, &h) in tr.latent_h.iter().take(32).enumerate() {
                neural_hash_bias[k] += h >> 6;
            }
        }
    }

    let mut raw_scores = Vec::with_capacity(actions.len());
    for (idx, act) in actions.iter().enumerate() {
        let mut sc: i64 = 512; // uniform positive base prior
        match act {
            MctsAction::KBankMacro { concept_id, ops } => {
                // Prevent repeating an identical KBank macro back-to-back!
                if !ops.is_empty() && parent_ops.ends_with(ops.as_slice()) {
                    sc = 32;
                } else if let Some(c) = kbank.concepts.iter().find(|c| c.id == *concept_id) {
                    let sim = sig_similarity_q12(&sig, &c.demo_signature);
                    // High prior when residual demo structural signature matches a compiled KBank concept!
                    sc += (sim.max(0) as i64 * 3) + (c.reuse_count.min(8) as i64 * 128);
                }
            }
            MctsAction::Primitive(op) => {
                let prev = parent_ops.last().copied();
                match *op {
                    GridMicroOp::BorderReachMask => {
                        if depth == 0 && sig[2] > 0 && sig[5] > 0 {
                            sc += 1024;
                        }
                    }
                    GridMicroOp::ComplementZeroTo(_) => {
                        if prev == Some(GridMicroOp::BorderReachMask) {
                            sc += 2560;
                        }
                    }
                    GridMicroOp::ComponentCountScalar => {
                        if depth == 0 && sig[4] > 0 {
                            sc += 1280;
                        }
                    }
                    GridMicroOp::ScalarClampMax(_) => {
                        if prev == Some(GridMicroOp::ComponentCountScalar) {
                            sc += 2560;
                        }
                    }
                    GridMicroOp::RecolorNonZeroFromScalar(_)
                    | GridMicroOp::RecolorNonZeroScaled(_) => {
                        if prev == Some(GridMicroOp::ComponentCountScalar)
                            || matches!(prev, Some(GridMicroOp::ScalarClampMax(_)))
                        {
                            sc += 2560;
                        }
                    }
                    GridMicroOp::FlipH | GridMicroOp::FlipV | GridMicroOp::Rotate90 => {
                        if sig[0] == 0 {
                            sc += 1024;
                        }
                    }
                    GridMicroOp::ShiftPalette(_) => {
                        if sig[3] > 0 && sig[2] == 0 {
                            sc += 1536;
                        } else if sig[3] > 0 {
                            sc += 512;
                        }
                    }
                    _ => {}
                }
                let nb = neural_hash_bias[idx % 32].clamp(-64, 64) as i64;
                sc = (sc + nb).max(64);
            }
        }
        raw_scores.push(sc);
    }

    let sum_s: i64 = raw_scores.iter().sum::<i64>().max(1);
    raw_scores
        .into_iter()
        .map(|s| ((s * Q12_ONE as i64) / sum_s).clamp(32, Q12_ONE as i64) as i32)
        .collect()
}

/// Run bounded pure-integer multi-step latent PUCT-MCTS deliberation strictly against the given
/// demonstration pairs `(demo_in, demo_out)`!
///
/// - When `budget_rollouts == 0`: returns empty `best_ops` (Reactive 0-deliberation control!).
/// - When `use_kbank == true`: includes compiled `KBank` spatial concepts directly as 1-step
///   macro-actions alongside the 22 generic primitives (speeding up reuse and enabling 3-step
///   compositions in low budgets!).
/// - NEVER accesses any held-out test/query output grid!
pub fn deliberate_spatial_puct_mcts(
    demos: &[([u8; GRID_CELLS], [u8; GRID_CELLS])],
    kbank: &KBank,
    mut mind: Option<&mut BlanketEnforcedResident>,
    budget_rollouts: usize,
    use_kbank: bool,
) -> DeliberationOutcome {
    if budget_rollouts == 0 || demos.is_empty() {
        return DeliberationOutcome {
            best_ops: Vec::new(),
            demo_score_q12: eval_program_on_demos(&[], demos),
            rollouts_used: 0,
            reused_kbank_concept_id: None,
        };
    }

    // Build action set: optional KBank compiled spatial macros + 22 generic primitives.
    let mut actions: Vec<MctsAction> = Vec::new();
    if use_kbank {
        for c in &kbank.concepts {
            if c.source_domain == 0 && !c.ops.is_empty() {
                actions.push(MctsAction::KBankMacro {
                    concept_id: c.id,
                    ops: c.ops.clone(),
                });
            }
        }
    }
    for &p in &GridMicroOp::PRIMITIVES {
        actions.push(MctsAction::Primitive(p));
    }

    let n_act = actions.len();
    let root_priors = compute_action_priors_q12(&actions, demos, kbank, mind.as_deref_mut(), 0, &[]);
    let mut nodes: Vec<MctsNode> = vec![MctsNode {
        ops: Vec::new(),
        depth: 0,
        visits: 0,
        value_sum_q12: 0,
        priors_q12: root_priors,
        children: vec![None; n_act],
    }];

    let mut best_ops: Vec<GridMicroOp> = Vec::new();
    let mut best_score_q12 = eval_program_on_demos(&[], demos);
    let mut best_kbank_id: Option<u32> = None;
    let mut rollouts_used = 0usize;

    for _r in 0..budget_rollouts {
        rollouts_used += 1;
        let mut path: Vec<usize> = vec![0];
        let mut cur = 0usize;
        let mut used_kbank_id: Option<u32> = None;

        // 1. PUCT Selection down the tree until an unexpanded edge or max depth.
        loop {
            if nodes[cur].depth >= MCTS_MAX_DEPTH {
                break;
            }
            let parent_n = nodes[cur].visits.max(1) as u64;
            let parent_q = if nodes[cur].visits > 0 {
                nodes[cur].value_sum_q12 / nodes[cur].visits as i64
            } else {
                Q12_ONE as i64
            };
            let sqrt_n = isqrt_u64(parent_n * 16).max(1) as i64; // Q2 sqrt
            let mut best_a = 0usize;
            let mut best_u = i64::MIN;
            for a in 0..n_act {
                let p_q12 = nodes[cur].priors_q12[a] as i64;
                let (q_q12, child_n) = match nodes[cur].children[a] {
                    Some(ci) => {
                        let cn = nodes[ci].visits.max(1) as i64;
                        (nodes[ci].value_sum_q12 / cn, cn)
                    }
                    // First-Play Urgency (FPU): parent's mean Q prevents background-zero
                    // inflation from starving unexpanded sibling actions!
                    None => (parent_q, 0i64),
                };
                // Pure-integer PUCT: Q + (C_PUCT * P * sqrt(N)) / (4 * (1 + N_child))
                let u_bonus = ((C_PUCT_Q12 * p_q12) >> 12) * sqrt_n / (4 * (1 + child_n));
                let score = q_q12 + u_bonus;
                if score > best_u {
                    best_u = score;
                    best_a = a;
                }
            }
            if let MctsAction::KBankMacro { concept_id, .. } = actions[best_a] {
                used_kbank_id = Some(concept_id);
            }
            if let Some(ci) = nodes[cur].children[best_a] {
                cur = ci;
                path.push(cur);
            } else {
                // 2. Expansion of selected edge with residual subgoal demo priors!
                let mut child_ops = nodes[cur].ops.clone();
                actions[best_a].append_ops(&mut child_ops);
                let child_depth = nodes[cur].depth + 1;
                let child_priors = if child_depth < MCTS_MAX_DEPTH {
                    let residual_demos: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> = demos
                        .iter()
                        .map(|&(inp, tgt)| (apply_grid_program(&child_ops, &inp), tgt))
                        .collect();
                    compute_action_priors_q12(
                        &actions,
                        &residual_demos,
                        kbank,
                        None,
                        child_depth,
                        &child_ops,
                    )
                } else {
                    Vec::new()
                };
                let ci = nodes.len();
                nodes.push(MctsNode {
                    ops: child_ops,
                    depth: child_depth,
                    visits: 0,
                    value_sum_q12: 0,
                    priors_q12: child_priors,
                    children: if child_depth < MCTS_MAX_DEPTH {
                        vec![None; n_act]
                    } else {
                        Vec::new()
                    },
                });
                nodes[cur].children[best_a] = Some(ci);
                cur = ci;
                path.push(cur);
                break;
            }
        }

        // 3. Evaluation strictly on in-episode demonstrations (NEVER query target!)
        let raw_score = eval_program_on_demos(&nodes[cur].ops, demos);
        // Tiny MDL simplicity preference (`-32` per depth step) favors compact/compiled concepts!
        let val_q12 = (raw_score - (nodes[cur].depth as i32) * 32).max(0);
        if raw_score > best_score_q12
            || (raw_score == best_score_q12 && nodes[cur].ops.len() < best_ops.len())
        {
            best_score_q12 = raw_score;
            best_ops = nodes[cur].ops.clone();
            best_kbank_id = used_kbank_id;
        }

        // 4. Backup pure-integer value along the traversed path
        for &ni in &path {
            nodes[ni].visits += 1;
            nodes[ni].value_sum_q12 += val_q12 as i64;
        }

        // Early stop as soon as exact 100% demonstration match is verified!
        if best_score_q12 == Q12_ONE {
            break;
        }
    }

    DeliberationOutcome {
        best_ops,
        demo_score_q12: best_score_q12,
        rollouts_used,
        reused_kbank_concept_id: best_kbank_id,
    }
}

/// Apply a deliberated `GridMicroOp` program to an unseen query grid!
pub fn apply_grid_program(ops: &[GridMicroOp], query: &[u8; GRID_CELLS]) -> [u8; GRID_CELLS] {
    let mut st = GridExecState::from_grid(*query);
    st.apply_program(ops);
    st.grid
}
