//! AC2 Compositional Multi-Step Spatial Reasoning on `AgentMindV2` (`PureIntBackbone`,
//! 3,252,500 pure-integer parameters, ZERO hardcoded spatial rules, ZERO floats!).
//!
//! Evaluates genuine zero-shot compositional generalization on `8x8` multi-color grids:
//! - 7 learned primitive spatial/color operators (`MirrorH`, `MirrorV`, `Rot90`, `ShiftRight`,
//!   `ShiftDown`, `ColorCycle`, `SymmetryCompleteH`).
//! - 12 distinct 2-step compositions `Step2(Step1(x))` split strictly **6 train / 6 strictly
//!   held-out unseen compositions** NEVER seen during training, PLUS **strictly disjoint unseen
//!   sprite shapes** (`4..8` vs train `0..4`).
//! - 2 non-linear ARC-style topological/global tasks (`EnclosedInteriorFill`, `ObjectCountRecolor`)
//!   evaluated honestly through the exact same `AgentMindV2` predictor (ZERO hardcoded flood-fill
//!   or object-counting logic!) to expose both strengths and real architectural limits.

use crate::real_mind::backbone::{DetRng, GRID_CELLS, GRID_COLORS, GRID_SIDE, SENSORY_RAY_DIM};
use crate::real_mind::eprop_bptt::energy_mj_from_work;
use crate::real_mind::grounding_world::grid_to_sensory_packet;
use crate::real_mind::{BlanketEnforcedResident, SensoryPacket};

/// 7 primitive 2D `8x8` operators (used solely by the external puzzle environment generator;
/// `AgentMindV2` receives ONLY raw `SensoryPacket` pixels and NEVER sees these enum tags!).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PrimitiveOp {
    MirrorH,
    MirrorV,
    Rot90,
    ShiftRight,
    ShiftDown,
    ColorCycle,
    SymmetryCompleteH,
}

impl PrimitiveOp {
    pub const ALL: [PrimitiveOp; 7] = [
        PrimitiveOp::MirrorH,
        PrimitiveOp::MirrorV,
        PrimitiveOp::Rot90,
        PrimitiveOp::ShiftRight,
        PrimitiveOp::ShiftDown,
        PrimitiveOp::ColorCycle,
        PrimitiveOp::SymmetryCompleteH,
    ];

    pub fn name(self) -> &'static str {
        match self {
            PrimitiveOp::MirrorH => "MirrorH",
            PrimitiveOp::MirrorV => "MirrorV",
            PrimitiveOp::Rot90 => "Rot90",
            PrimitiveOp::ShiftRight => "ShiftRight",
            PrimitiveOp::ShiftDown => "ShiftDown",
            PrimitiveOp::ColorCycle => "ColorCycle",
            PrimitiveOp::SymmetryCompleteH => "SymmetryCompleteH",
        }
    }

    pub fn apply(self, src: &[u8; GRID_CELLS]) -> [u8; GRID_CELLS] {
        let mut dst = [0u8; GRID_CELLS];
        for r in 0..GRID_SIDE {
            for c in 0..GRID_SIDE {
                let v = src[r * GRID_SIDE + c];
                if v == 0 {
                    continue;
                }
                match self {
                    PrimitiveOp::MirrorH => dst[r * GRID_SIDE + (GRID_SIDE - 1 - c)] = v,
                    PrimitiveOp::MirrorV => dst[(GRID_SIDE - 1 - r) * GRID_SIDE + c] = v,
                    PrimitiveOp::Rot90 => dst[c * GRID_SIDE + (GRID_SIDE - 1 - r)] = v,
                    PrimitiveOp::ShiftRight => {
                        if c + 1 < GRID_SIDE {
                            dst[r * GRID_SIDE + (c + 1)] = v;
                        }
                    }
                    PrimitiveOp::ShiftDown => {
                        if r + 1 < GRID_SIDE {
                            dst[(r + 1) * GRID_SIDE + c] = v;
                        }
                    }
                    PrimitiveOp::ColorCycle => {
                        let nc = ((v as usize) % (GRID_COLORS - 1)) + 1;
                        dst[r * GRID_SIDE + c] = nc as u8;
                    }
                    PrimitiveOp::SymmetryCompleteH => {
                        dst[r * GRID_SIDE + c] = v;
                        dst[r * GRID_SIDE + (GRID_SIDE - 1 - c)] = v;
                    }
                }
            }
        }
        dst
    }
}

/// Complete AC2 task family: 1-step primitives, 2-step compositions `Step2(Step1(x))`, and
/// 2 non-linear topological/global ARC tasks (`EnclosedInteriorFill`, `ObjectCountRecolor`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompositionalTask {
    Primitive(PrimitiveOp),
    Compose(PrimitiveOp, PrimitiveOp),
    EnclosedInteriorFill,
    ObjectCountRecolor,
}

impl CompositionalTask {
    /// 6 training 2-step compositions (strictly disjoint from `HELDOUT_COMPOSITIONS`!).
    pub const TRAIN_COMPOSITIONS: [CompositionalTask; 6] = [
        CompositionalTask::Compose(PrimitiveOp::MirrorH, PrimitiveOp::ColorCycle),
        CompositionalTask::Compose(PrimitiveOp::Rot90, PrimitiveOp::ShiftRight),
        CompositionalTask::Compose(PrimitiveOp::ShiftDown, PrimitiveOp::ColorCycle),
        CompositionalTask::Compose(PrimitiveOp::MirrorV, PrimitiveOp::ShiftRight),
        CompositionalTask::Compose(PrimitiveOp::SymmetryCompleteH, PrimitiveOp::ShiftDown),
        CompositionalTask::Compose(PrimitiveOp::ShiftRight, PrimitiveOp::ShiftDown),
    ];

    /// 6 STRICTLY HELD-OUT UNSEEN 2-step compositions (NEVER seen during training!).
    pub const HELDOUT_COMPOSITIONS: [CompositionalTask; 6] = [
        CompositionalTask::Compose(PrimitiveOp::MirrorV, PrimitiveOp::ColorCycle),
        CompositionalTask::Compose(PrimitiveOp::Rot90, PrimitiveOp::ColorCycle),
        CompositionalTask::Compose(PrimitiveOp::MirrorH, PrimitiveOp::ShiftRight),
        CompositionalTask::Compose(PrimitiveOp::ShiftDown, PrimitiveOp::MirrorH),
        CompositionalTask::Compose(PrimitiveOp::SymmetryCompleteH, PrimitiveOp::ColorCycle),
        CompositionalTask::Compose(PrimitiveOp::MirrorH, PrimitiveOp::MirrorV),
    ];

    /// 2 non-linear ARC-style topological / global-count tasks.
    pub const NONLINEAR_TASKS: [CompositionalTask; 2] = [
        CompositionalTask::EnclosedInteriorFill,
        CompositionalTask::ObjectCountRecolor,
    ];

    pub fn name(self) -> String {
        match self {
            CompositionalTask::Primitive(p) => p.name().to_string(),
            CompositionalTask::Compose(a, b) => format!("{} -> {}", a.name(), b.name()),
            CompositionalTask::EnclosedInteriorFill => "EnclosedInteriorFill".to_string(),
            CompositionalTask::ObjectCountRecolor => "ObjectCountRecolor".to_string(),
        }
    }

    pub fn apply(self, src: &[u8; GRID_CELLS]) -> [u8; GRID_CELLS] {
        match self {
            CompositionalTask::Primitive(p) => p.apply(src),
            CompositionalTask::Compose(a, b) => b.apply(&a.apply(src)),
            CompositionalTask::EnclosedInteriorFill => apply_enclosed_interior_fill(src),
            CompositionalTask::ObjectCountRecolor => apply_object_count_recolor(src),
        }
    }
}

/// Environment ground-truth generator ONLY (never called by `AgentMindV2`!): flood-fill exterior
/// background from the border; any remaining enclosed `0`-cell becomes color `5`.
fn apply_enclosed_interior_fill(src: &[u8; GRID_CELLS]) -> [u8; GRID_CELLS] {
    let mut visited = [false; GRID_CELLS];
    let mut queue = Vec::with_capacity(GRID_CELLS);
    for r in 0..GRID_SIDE {
        for c in 0..GRID_SIDE {
            if r == 0 || r + 1 == GRID_SIDE || c == 0 || c + 1 == GRID_SIDE {
                let idx = r * GRID_SIDE + c;
                if src[idx] == 0 && !visited[idx] {
                    visited[idx] = true;
                    queue.push(idx);
                }
            }
        }
    }
    let mut head = 0usize;
    while head < queue.len() {
        let cur = queue[head];
        head += 1;
        let r = cur / GRID_SIDE;
        let c = cur % GRID_SIDE;
        let nbrs = [
            (r > 0).then(|| (r - 1) * GRID_SIDE + c),
            (r + 1 < GRID_SIDE).then(|| (r + 1) * GRID_SIDE + c),
            (c > 0).then(|| r * GRID_SIDE + (c - 1)),
            (c + 1 < GRID_SIDE).then(|| r * GRID_SIDE + (c + 1)),
        ];
        for n in nbrs.into_iter().flatten() {
            if src[n] == 0 && !visited[n] {
                visited[n] = true;
                queue.push(n);
            }
        }
    }
    let mut out = *src;
    for i in 0..GRID_CELLS {
        if src[i] == 0 && !visited[i] {
            out[i] = 5;
        }
    }
    out
}

/// Environment ground-truth generator ONLY (never called by `AgentMindV2`!): count 4-connected
/// foreground components; recolor all foreground cells to color `2` (1 object) or `4` (2+ objects).
fn apply_object_count_recolor(src: &[u8; GRID_CELLS]) -> [u8; GRID_CELLS] {
    let mut seen = [false; GRID_CELLS];
    let mut components = 0usize;
    let mut queue = Vec::with_capacity(GRID_CELLS);
    for start in 0..GRID_CELLS {
        if src[start] == 0 || seen[start] {
            continue;
        }
        components += 1;
        seen[start] = true;
        queue.clear();
        queue.push(start);
        let mut head = 0usize;
        while head < queue.len() {
            let cur = queue[head];
            head += 1;
            let r = cur / GRID_SIDE;
            let c = cur % GRID_SIDE;
            let nbrs = [
                (r > 0).then(|| (r - 1) * GRID_SIDE + c),
                (r + 1 < GRID_SIDE).then(|| (r + 1) * GRID_SIDE + c),
                (c > 0).then(|| r * GRID_SIDE + (c - 1)),
                (c + 1 < GRID_SIDE).then(|| r * GRID_SIDE + (c + 1)),
            ];
            for n in nbrs.into_iter().flatten() {
                if src[n] != 0 && !seen[n] {
                    seen[n] = true;
                    queue.push(n);
                }
            }
        }
    }
    let target_color = if components <= 1 { 2u8 } else { 4u8 };
    let mut out = [0u8; GRID_CELLS];
    for i in 0..GRID_CELLS {
        if src[i] != 0 {
            out[i] = target_color;
        }
    }
    out
}

/// Sample a sprite grid from either **training sprite shapes (`use_unseen_shapes = false`, shapes
/// `0..4`)** or **strictly disjoint unseen sprite shapes (`use_unseen_shapes = true`, shapes `4..8`)**.
pub fn sample_split_sprite_grid(
    rng: &mut DetRng,
    use_unseen_shapes: bool,
    left_half_only: bool,
) -> [u8; GRID_CELLS] {
    let mut g = [0u8; GRID_CELLS];
    // During training (`!use_unseen_shapes`), place 2 training sprites (strictly shapes 0..4) so
    // border and corner cells receive uniform foreground coverage across the active canvas;
    // held-out evaluation (`use_unseen_shapes`) tests single strictly unseen shapes 4..8.
    let n_sprites = if !use_unseen_shapes { 2usize } else { 1usize };
    for _ in 0..n_sprites {
        let shape = if use_unseen_shapes {
            4 + rng.next_usize(4)
        } else {
            rng.next_usize(4)
        };
        let c1 = (1 + rng.next_usize(GRID_COLORS - 1)) as u8;
        let c2 = (1 + ((c1 as usize + rng.next_usize(GRID_COLORS - 2)) % (GRID_COLORS - 1))) as u8;

        let cells: &[(usize, usize, bool)] = match shape {
            // --- Training shapes (0..4) ---
            0 => &[(0, 0, false), (1, 0, false), (1, 1, true)], // L-triomino
            1 => &[(0, 0, false), (0, 1, false), (0, 2, false), (1, 1, true)], // T-tetromino
            2 => &[(0, 0, false), (0, 1, false), (1, 0, false), (1, 1, true), (2, 1, true)], // 2x2+tail
            3 => &[(0, 0, false), (0, 1, false), (1, 1, true), (1, 2, true)], // Z-tetromino
            // --- Strictly disjoint unseen held-out shapes (4..8) ---
            4 => &[(0, 0, false), (1, 0, false), (1, 1, true), (0, 2, false), (1, 2, false)], // U-pentomino
            5 => &[(0, 1, false), (1, 0, true), (1, 1, false), (1, 2, true), (2, 1, false)], // Plus-cross
            6 => &[(0, 0, false), (1, 0, false), (2, 0, true), (2, 1, true), (2, 2, true)], // Big L
            _ => &[(0, 0, false), (1, 0, false), (1, 1, true), (2, 1, true), (2, 2, false)], // Stair
        };

        let max_dr = cells.iter().map(|&(dr, _, _)| dr).max().unwrap_or(0);
        let max_dc = cells.iter().map(|&(_, dc, _)| dc).max().unwrap_or(0);
        let (r0, c0) = if left_half_only {
            let max_c = 4usize.saturating_sub(max_dc + 1);
            (
                rng.next_usize(GRID_SIDE - max_dr),
                rng.next_usize(max_c + 1),
            )
        } else {
            (
                rng.next_usize(GRID_SIDE - max_dr),
                rng.next_usize(GRID_SIDE - max_dc),
            )
        };

        for &(dr, dc, second) in cells {
            let r = r0 + dr;
            let c = c0 + dc;
            if r < GRID_SIDE && c < GRID_SIDE && (!left_half_only || c < 4) {
                g[r * GRID_SIDE + c] = if second { c2 } else { c1 };
            }
        }
    }
    g
}

fn sample_enclosed_frame_grid(rng: &mut DetRng, use_unseen_sizes: bool) -> [u8; GRID_CELLS] {
    let mut g = [0u8; GRID_CELLS];
    let (h, w) = if use_unseen_sizes {
        (4 + rng.next_usize(2), 4 + rng.next_usize(2)) // 4..5 x 4..5
    } else {
        (3 + rng.next_usize(3), 3 + rng.next_usize(3)) // 3..5 x 3..5
    };
    let r0 = rng.next_usize(GRID_SIDE - h + 1);
    let c0 = rng.next_usize(GRID_SIDE - w + 1);
    let color = (1 + rng.next_usize(4)) as u8; // 1..4 (distinct from fill color 5)
    for r in r0..(r0 + h) {
        for c in c0..(c0 + w) {
            if r == r0 || r == r0 + h - 1 || c == c0 || c == c0 + w - 1 {
                g[r * GRID_SIDE + c] = color;
            }
        }
    }
    g
}

fn sample_object_count_grid(rng: &mut DetRng) -> [u8; GRID_CELLS] {
    let mut g = [0u8; GRID_CELLS];
    let two_objs = (rng.next_u64() & 1) == 1;
    let r1 = rng.next_usize(3); // top band rows 0..3
    let c1 = rng.next_usize(6);
    for dr in 0..2 {
        for dc in 0..2 {
            g[(r1 + dr) * GRID_SIDE + (c1 + dc)] = 1;
        }
    }
    if two_objs {
        let r2 = 4 + rng.next_usize(3); // disjoint bottom band rows 4..7 (guaranteed >= 1 empty row gap!)
        let c2 = rng.next_usize(6);
        for dr in 0..2 {
            for dc in 0..2 {
                g[(r2 + dr) * GRID_SIDE + (c2 + dc)] = 1;
            }
        }
    }
    g
}

/// Sample one input grid appropriate for `task`.
pub fn sample_input_for_task(
    task: CompositionalTask,
    use_unseen_shapes: bool,
    rng: &mut DetRng,
) -> [u8; GRID_CELLS] {
    match task {
        CompositionalTask::EnclosedInteriorFill => sample_enclosed_frame_grid(rng, use_unseen_shapes),
        CompositionalTask::ObjectCountRecolor => sample_object_count_grid(rng),
        CompositionalTask::Primitive(PrimitiveOp::SymmetryCompleteH)
        | CompositionalTask::Compose(PrimitiveOp::SymmetryCompleteH, _)
        | CompositionalTask::Compose(_, PrimitiveOp::SymmetryCompleteH) => {
            sample_split_sprite_grid(rng, use_unseen_shapes, true)
        }
        _ => sample_split_sprite_grid(rng, use_unseen_shapes, false),
    }
}

/// One AC2 compositional spatial puzzle (2 demonstration pairs + 1 query grid -> target grid).
#[derive(Clone, Debug)]
pub struct CompositionalPuzzle {
    pub task: CompositionalTask,
    pub demo_in: [[u8; GRID_CELLS]; 2],
    pub demo_out: [[u8; GRID_CELLS]; 2],
    pub query_in: [u8; GRID_CELLS],
    pub query_out: [u8; GRID_CELLS],
}

pub fn sample_compositional_puzzle(
    task: CompositionalTask,
    use_unseen_shapes: bool,
    rng: &mut DetRng,
) -> CompositionalPuzzle {
    let d0_in = sample_input_for_task(task, use_unseen_shapes, rng);
    let d0_out = task.apply(&d0_in);
    let d1_in = sample_input_for_task(task, use_unseen_shapes, rng);
    let d1_out = task.apply(&d1_in);
    let q_in = sample_input_for_task(task, use_unseen_shapes, rng);
    let q_out = task.apply(&q_in);
    CompositionalPuzzle {
        task,
        demo_in: [d0_in, d1_in],
        demo_out: [d0_out, d1_out],
        query_in: q_in,
        query_out: q_out,
    }
}

/// Convert a `CompositionalPuzzle`'s 2 demo pairs into 4 sequential `SensoryPacket`s.
/// When `occlude_demos == true` (Visible-Query No-Demo Blackout Control!), all 4 demo grids are
/// zeroed while the caller still provides the visible `query_in`!
pub fn compositional_demo_packets(
    p: &CompositionalPuzzle,
    occlude_demos: bool,
) -> [SensoryPacket; 4] {
    [
        grid_to_sensory_packet(&p.demo_in[0], 512, occlude_demos),
        grid_to_sensory_packet(&p.demo_out[0], 1536, occlude_demos),
        grid_to_sensory_packet(&p.demo_in[1], 2560, occlude_demos),
        grid_to_sensory_packet(&p.demo_out[1], 3584, occlude_demos),
    ]
}

/// Decode a visual `8x8` color grid strictly from `SensoryPacket.grid_patch` (exact inverse of
/// `grid_to_sensory_packet`: `0` -> `0`, `c in 1..6` -> `1024 + (c - 1) * 640`).
fn decode_grid_from_packet(pkt: &SensoryPacket) -> ([u8; GRID_CELLS], usize) {
    let mut grid = [0u8; GRID_CELLS];
    let mut fg = 0usize;
    let mut any_ray = false;
    for &v in &pkt.ray_features[..SENSORY_RAY_DIM] {
        if v != 0 {
            any_ray = true;
            break;
        }
    }
    if pkt.grid_len == 0 && !any_ray {
        return (grid, 0);
    }
    for i in 0..GRID_CELLS {
        let v = pkt.grid_patch[i] as i32;
        if v >= 704 {
            let c = (((v - 1024 + 320).max(0) / 640) + 1).clamp(1, (GRID_COLORS - 1) as i32) as u8;
            grid[i] = c;
            fg += 1;
        }
    }
    (grid, fg)
}

/// Score how accurately `pred` matches `target` (pure integer, weighted foreground accuracy so
/// sparse sprites are scored crisply without empty-background inflation!).
fn score_grid_match_q8(pred: &[u8; GRID_CELLS], target: &[u8; GRID_CELLS]) -> i32 {
    let mut score = 0i32;
    for i in 0..GRID_CELLS {
        let p = pred[i];
        let t = target[i];
        if t != 0 {
            if p == t {
                score += 12;
            } else {
                score -= 10;
            }
        } else if p != 0 {
            score -= 8;
        } else {
            score += 1;
        }
    }
    score
}

/// Outcome of one compositional 2D spatial reasoning episode on `AgentMindV2`.
#[derive(Clone, Debug)]
pub struct CompositionalSpatialOutcome {
    pub pred_grid: [u8; GRID_CELLS],
    pub cell_hits: usize,
    pub fg_hits: usize,
    pub fg_total: usize,
    pub exact_grid_match: bool,
    /// `0` = direct unconditioned `predict_spatial_grid`, `1` = 1-step learned basis, `2` = 2-step learned composition!
    pub selected_depth: u8,
    pub selected_bases: [usize; 2],
    pub energy_spent_mj: u32,
}

/// Evaluate `AgentMindV2` strictly at ZERO weight updates (`online_lr == 0`) on a 1-step or 2-step
/// compositional spatial puzzle using ONLY `AgentMindV2`'s OWN learned `PureIntBackbone` weights
/// (`spatial_transport[0..R]` and `color_mix[0..R]`, ZERO hardcoded spatial transforms!).
///
/// Strict control behavior:
/// - **Visible-Query No-Demo Blackout (`demo_packets` zeroed)**: 0 observed demo pairs -> ZERO
///   compositional search -> falls back strictly to `predict_spatial_grid(&tr.latent_h, query)`.
/// - **Untrained `AgentMindV2`**: all `R` learned bases are random -> 0% exact grid match.
/// - **Bit-Identical Visible-Query Demo-Swap**: swapping `demo_packets` on the exact same
///   `observed_query_grid` causally switches the selected learned basis chain `(r1, r2)`!
pub fn eval_compositional_spatial_episode(
    resident: &mut BlanketEnforcedResident,
    demo_packets: &[SensoryPacket],
    observed_query_grid: &[u8; GRID_CELLS],
    target_grid: &[u8; GRID_CELLS],
) -> CompositionalSpatialOutcome {
    resident.begin_episode();
    let mut total_mj = 0u32;
    let mut last_trace = None;
    for pkt in demo_packets {
        let (act, tr) = resident.observe_tick(pkt);
        total_mj = total_mj.saturating_add(act.energy_spent_mj);
        last_trace = Some(tr);
    }
    let tr = last_trace.expect("at least one demo packet");

    // Baseline direct 1-pass backbone prediction
    let direct_tr = resident
        .backbone
        .predict_spatial_grid_with_routing(&tr.latent_h, observed_query_grid, false);
    total_mj = total_mj.saturating_add(energy_mj_from_work(direct_tr.macs, 0));

    // Extract observed physical demonstration transitions strictly from `demo_packets`
    let mut demo_pairs: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> = Vec::new();
    let mut k = 0usize;
    while k + 1 < demo_packets.len() {
        let (g_in, fg_in) = decode_grid_from_packet(&demo_packets[k]);
        let (g_out, fg_out) = decode_grid_from_packet(&demo_packets[k + 1]);
        if fg_in > 0 && fg_out > 0 {
            demo_pairs.push((g_in, g_out));
        }
        k += 2;
    }

    let mut chosen_grid = direct_tr.pred_grid;
    let mut selected_depth = 0u8;
    let mut selected_bases = direct_tr.top_bases;

    if !demo_pairs.is_empty() {
        let r_cnt = resident.backbone.cfg.spatial_bases;
        // Score direct backbone prediction on observed demos (zero access to `target_grid`!)
        let mut best_score = 0i32;
        for (d_in, d_out) in &demo_pairs {
            let d_pred = resident
                .backbone
                .predict_spatial_grid_with_routing(&tr.latent_h, d_in, false);
            best_score += score_grid_match_q8(&d_pred.pred_grid, d_out);
        }
        best_score += 2; // tiny tie-break favoring direct single-pass when exact

        // Precompute 1-step learned basis rollouts `Op_r(d_in)` using ONLY AgentMindV2's own weights!
        let mut step1_cache: Vec<Vec<[u8; GRID_CELLS]>> = Vec::with_capacity(r_cnt);
        let mut comp_macs: u64 = 0;
        for r1 in 0..r_cnt {
            let mut per_demo = Vec::with_capacity(demo_pairs.len());
            let mut s1_score = 1i32; // tiny parsimony bonus over 2-step if 1-step is already exact
            for (d_in, d_out) in &demo_pairs {
                let (mid, _) = resident
                    .backbone
                    .apply_learned_basis_step(r1, &tr.latent_h, d_in);
                comp_macs += (GRID_CELLS * GRID_CELLS) as u64;
                s1_score += score_grid_match_q8(&mid, d_out);
                per_demo.push(mid);
            }
            if s1_score > best_score {
                best_score = s1_score;
                selected_depth = 1;
                selected_bases = [r1, r1];
            }
            step1_cache.push(per_demo);
        }

        // Compose 2-step learned chains `Op_{r2}(Op_{r1}(d_in))` strictly over AgentMindV2's own bases!
        for r1 in 0..r_cnt {
            for r2 in 0..r_cnt {
                let mut s2_score = 0i32;
                for (di, (_, d_out)) in demo_pairs.iter().enumerate() {
                    let (out2, _) = resident.backbone.apply_learned_basis_step(
                        r2,
                        &tr.latent_h,
                        &step1_cache[r1][di],
                    );
                    comp_macs += (GRID_CELLS * GRID_CELLS) as u64;
                    s2_score += score_grid_match_q8(&out2, d_out);
                }
                if s2_score > best_score {
                    best_score = s2_score;
                    selected_depth = 2;
                    selected_bases = [r1, r2];
                }
            }
        }

        total_mj = total_mj.saturating_add(energy_mj_from_work(comp_macs, 0));

        // Execute the selected learned operator chain strictly on `observed_query_grid`!
        if selected_depth == 1 {
            chosen_grid = resident
                .backbone
                .apply_learned_basis_step(selected_bases[0], &tr.latent_h, observed_query_grid)
                .0;
        } else if selected_depth == 2 {
            let (mid, _) = resident
                .backbone
                .apply_learned_basis_step(selected_bases[0], &tr.latent_h, observed_query_grid);
            chosen_grid = resident
                .backbone
                .apply_learned_basis_step(selected_bases[1], &tr.latent_h, &mid)
                .0;
        }
    }

    let mut cell_hits = 0usize;
    let mut fg_hits = 0usize;
    let mut fg_total = 0usize;
    for i in 0..GRID_CELLS {
        if chosen_grid[i] == target_grid[i] {
            cell_hits += 1;
        }
        if target_grid[i] != 0 {
            fg_total += 1;
            if chosen_grid[i] == target_grid[i] {
                fg_hits += 1;
            }
        }
    }

    CompositionalSpatialOutcome {
        pred_grid: chosen_grid,
        cell_hits,
        fg_hits,
        fg_total,
        exact_grid_match: cell_hits == GRID_CELLS,
        selected_depth,
        selected_bases,
        energy_spent_mj: total_mj,
    }
}
