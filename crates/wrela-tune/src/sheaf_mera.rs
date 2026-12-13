//! Phase 18: Cellular Sheaf Cohomology (`H^1`), Discrete Morse Collapse,
//! and Holographic Octonion–Tropical MERA (`HoloTree`) solvers.
//!
//! Architecture boundary (100% syntax-blind on `.Wrela` source):
//! - Untrusted Rust solvers perform Discrete Morse collapse, exact `F_2`
//!   Gauss–Jordan elimination to solve `δ₀ s = c` or synthesize a minimal
//!   `H^1` obstruction certificate `w` (`w^T δ₀ = 0 ∧ w^T c = 1`), and
//!   bottom-up depth-`D` MERA `HoloTree` construction over 3D Morton SDF
//!   boundary fields with isometric `W(E8)` disentanglers.
//! - Every certificate and tree mirrors the exact decidable checkers proven
//!   sound in `spec/WrelaSpec/SheafMera.lean`.

use serde::{Deserialize, Serialize};

/// 8-bit vector over `F_2^8`.
pub type VecF2 = u8;

/// 8×8 binary matrix over `F_2` stored row-major (row `i` is bitmask `m[i]`,
/// column `j` is bit `j` of row `i`).
pub type MatF2 = [u8; 8];

/// Exact 8D integer vector (`OctVec8`).
pub type OctVec8 = [i64; 8];

/// Exact 8×8 integer matrix (`OctMat8`).
pub type OctMat8 = [[i64; 8]; 8];

#[inline]
pub fn dot_f2(a: VecF2, b: VecF2) -> bool {
    ((a & b).count_ones() & 1) != 0
}

#[inline]
pub fn mat_id_f2() -> MatF2 {
    [1, 2, 4, 8, 16, 32, 64, 128]
}

#[inline]
pub fn mat_vec_f2(m: &MatF2, v: VecF2) -> VecF2 {
    let mut out = 0u8;
    for (i, &row) in m.iter().enumerate() {
        if dot_f2(row, v) {
            out |= 1u8 << i;
        }
    }
    out
}

pub fn mat_transpose_f2(m: &MatF2) -> MatF2 {
    let mut out = [0u8; 8];
    for i in 0..8 {
        let mut row = 0u8;
        for (j, &mj) in m.iter().enumerate() {
            if ((mj >> i) & 1) != 0 {
                row |= 1u8 << j;
            }
        }
        out[i] = row;
    }
    out
}

pub fn mat_mul_f2(a: &MatF2, b: &MatF2) -> MatF2 {
    let bt = mat_transpose_f2(b);
    let mut out = [0u8; 8];
    for i in 0..8 {
        let mut row = 0u8;
        for j in 0..8 {
            if dot_f2(a[i], bt[j]) {
                row |= 1u8 << j;
            }
        }
        out[i] = row;
    }
    out
}

/// Exact 8×8 binary matrix inversion over `F_2` via Gauss–Jordan elimination.
/// Returns `Some(M⁻¹)` iff `M ∈ GL_8(F_2)`, else `None`.
pub fn mat_inv_f2(m: &MatF2) -> Option<MatF2> {
    let mut aug = *m;
    let mut inv = mat_id_f2();
    for col in 0..8 {
        let pivot = (col..8).find(|&r| ((aug[r] >> col) & 1) != 0)?;
        aug.swap(col, pivot);
        inv.swap(col, pivot);
        let p_row = aug[col];
        let p_inv = inv[col];
        for r in 0..8 {
            if r != col && ((aug[r] >> col) & 1) != 0 {
                aug[r] ^= p_row;
                inv[r] ^= p_inv;
            }
        }
    }
    debug_assert_eq!(mat_mul_f2(m, &inv), mat_id_f2());
    debug_assert_eq!(mat_mul_f2(&inv, m), mat_id_f2());
    Some(inv)
}

/* -------------------------------------------------------------------------- */
/* 1. Cellular Sheaf Cohomology & Discrete Morse Collapse                     */
/* -------------------------------------------------------------------------- */

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SheafEdge {
    pub src: usize,
    pub dst: usize,
    pub rho_src: MatF2,
    pub rho_dst: MatF2,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CellularSheafF2 {
    pub num_verts: usize,
    pub edges: Vec<SheafEdge>,
}

/// Coboundary `(δ₀ s)(e) = ρ_{src ≤ e}(s_src) ⊕ ρ_{dst ≤ e}(s_dst)`.
pub fn coboundary0(sh: &CellularSheafF2, s: &[VecF2]) -> Vec<VecF2> {
    sh.edges
        .iter()
        .map(|e| mat_vec_f2(&e.rho_src, s[e.src]) ^ mat_vec_f2(&e.rho_dst, s[e.dst]))
        .collect()
}

/// Adjoint coboundary `(δ₀^T w)(v)`.
pub fn coboundary0_adj(sh: &CellularSheafF2, w: &[VecF2]) -> Vec<VecF2> {
    let mut acc = vec![0u8; sh.num_verts];
    for (e, &we) in sh.edges.iter().zip(w.iter()) {
        let rs_t = mat_transpose_f2(&e.rho_src);
        let rd_t = mat_transpose_f2(&e.rho_dst);
        if e.src < sh.num_verts {
            acc[e.src] ^= mat_vec_f2(&rs_t, we);
        }
        if e.dst < sh.num_verts {
            acc[e.dst] ^= mat_vec_f2(&rd_t, we);
        }
    }
    acc
}

/// Sheaf Laplacian `L₀ = δ₀^T δ₀`.
pub fn sheaf_laplacian0(sh: &CellularSheafF2, s: &[VecF2]) -> Vec<VecF2> {
    let cb = coboundary0(sh, s);
    coboundary0_adj(sh, &cb)
}

pub fn inner1(w: &[VecF2], c: &[VecF2]) -> bool {
    let mut acc = false;
    for (&wi, &ci) in w.iter().zip(c.iter()) {
        acc ^= dot_f2(wi, ci);
    }
    acc
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct H1ObstructionCert {
    pub w: Vec<VecF2>,
}

/// Exact mirror of Lean's `verifyH1Cert`:
/// checks vertex bounds, length alignment, `w^T δ₀ = 0`, and `w^T c = 1`.
pub fn verify_h1_cert(sh: &CellularSheafF2, c: &[VecF2], cert: &H1ObstructionCert) -> bool {
    let verts_ok = sh
        .edges
        .iter()
        .all(|e| e.src < sh.num_verts && e.dst < sh.num_verts);
    let len_ok = cert.w.len() == sh.edges.len() && c.len() == sh.edges.len();
    if !verts_ok || !len_ok {
        return false;
    }
    let adj = coboundary0_adj(sh, &cert.w);
    let ker_ok = adj.iter().all(|&v| v == 0);
    let obs_ok = inner1(&cert.w, c);
    ker_ok && obs_ok
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MorseCollapseStep {
    pub edge_idx: usize,
    pub free_vert: usize,
    pub free_is_dst: bool,
    pub inv_map: MatF2,
}

/// Exact mirror of Lean's `applyMorseCollapseStep`.
pub fn apply_morse_collapse_step(
    sh: &CellularSheafF2,
    c: &[VecF2],
    step: &MorseCollapseStep,
) -> Option<(CellularSheafF2, Vec<VecF2>)> {
    if step.edge_idx >= sh.edges.len() || step.edge_idx >= c.len() {
        return None;
    }
    let e = &sh.edges[step.edge_idx];
    if e.src == e.dst {
        return None;
    }
    let matches_vert = if step.free_is_dst {
        e.dst == step.free_vert
    } else {
        e.src == step.free_vert
    };
    if !matches_vert {
        return None;
    }
    let rho = if step.free_is_dst {
        &e.rho_dst
    } else {
        &e.rho_src
    };
    let id = mat_id_f2();
    if mat_mul_f2(rho, &step.inv_map) != id || mat_mul_f2(&step.inv_map, rho) != id {
        return None;
    }
    let mut next_edges = sh.edges.clone();
    next_edges.remove(step.edge_idx);
    let free_in_rest = next_edges
        .iter()
        .all(|e2| e2.src != step.free_vert && e2.dst != step.free_vert);
    if !free_in_rest {
        return None;
    }
    let mut next_c = c.to_vec();
    next_c.remove(step.edge_idx);
    Some((
        CellularSheafF2 {
            num_verts: sh.num_verts,
            edges: next_edges,
        },
        next_c,
    ))
}

/// Exact mirror of Lean's `verifyMorseCollapseSeq`.
pub fn verify_morse_collapse_seq(
    sh: &CellularSheafF2,
    c: &[VecF2],
    steps: &[MorseCollapseStep],
) -> Option<(CellularSheafF2, Vec<VecF2>)> {
    let mut cur_sh = sh.clone();
    let mut cur_c = c.to_vec();
    for step in steps {
        let (nsh, nc) = apply_morse_collapse_step(&cur_sh, &cur_c, step)?;
        cur_sh = nsh;
        cur_c = nc;
    }
    Some((cur_sh, cur_c))
}

/// Greedy acyclic invertible Discrete Morse Collapse:
/// repeatedly peels degree-1 vertices incident to an invertible restriction map.
pub fn discrete_morse_collapse(
    sh: &CellularSheafF2,
    c: &[VecF2],
) -> (CellularSheafF2, Vec<VecF2>, Vec<MorseCollapseStep>) {
    let mut cur_sh = sh.clone();
    let mut cur_c = c.to_vec();
    let mut steps = Vec::new();
    loop {
        let mut deg = vec![0usize; cur_sh.num_verts];
        for e in &cur_sh.edges {
            if e.src < cur_sh.num_verts {
                deg[e.src] += 1;
            }
            if e.dst < cur_sh.num_verts {
                deg[e.dst] += 1;
            }
        }
        let mut found: Option<MorseCollapseStep> = None;
        for (idx, e) in cur_sh.edges.iter().enumerate() {
            if e.src == e.dst || e.src >= cur_sh.num_verts || e.dst >= cur_sh.num_verts {
                continue;
            }
            if deg[e.dst] == 1 {
                if let Some(inv) = mat_inv_f2(&e.rho_dst) {
                    found = Some(MorseCollapseStep {
                        edge_idx: idx,
                        free_vert: e.dst,
                        free_is_dst: true,
                        inv_map: inv,
                    });
                    break;
                }
            }
            if deg[e.src] == 1 {
                if let Some(inv) = mat_inv_f2(&e.rho_src) {
                    found = Some(MorseCollapseStep {
                        edge_idx: idx,
                        free_vert: e.src,
                        free_is_dst: false,
                        inv_map: inv,
                    });
                    break;
                }
            }
        }
        match found {
            Some(step) => {
                let (next_sh, next_c) = apply_morse_collapse_step(&cur_sh, &cur_c, &step)
                    .expect("synthesized Morse step must verify");
                cur_sh = next_sh;
                cur_c = next_c;
                steps.push(step);
            }
            None => break,
        }
    }
    (cur_sh, cur_c, steps)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SheafSolveResult {
    /// Global section `s` satisfying `coboundary0 sh s == c`.
    GlobalSection {
        section: Vec<VecF2>,
        morse_steps: Vec<MorseCollapseStep>,
        reduced_edges: usize,
    },
    /// Certified `H^1` obstruction `w` satisfying `verify_h1_cert sh c w == true`.
    H1Obstruction {
        cert: H1ObstructionCert,
        morse_steps: Vec<MorseCollapseStep>,
        reduced_edges: usize,
    },
}

#[inline]
fn bit_get(words: &[u64], idx: usize) -> bool {
    ((words[idx >> 6] >> (idx & 63)) & 1) != 0
}

#[inline]
fn bit_xor(words: &mut [u64], idx: usize) {
    words[idx >> 6] ^= 1u64 << (idx & 63);
}

#[inline]
fn xor_row_in_place(dst: &mut [u64], src: &[u64]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d ^= s;
    }
}

/// Exact solver over `F_2` combining Discrete Morse Collapse + Gauss–Jordan
/// elimination with left-multiplier tracking:
/// - If `∃ s, δ₀ s = c`, returns a verified `GlobalSection`.
/// - If `∄ s, δ₀ s = c` (`[c] ≠ 0 ∈ H^1`), returns a minimal left-kernel
///   `H1ObstructionCert` passing `verify_h1_cert == true`.
pub fn solve_sheaf_or_certify_h1(sh: &CellularSheafF2, c: &[VecF2]) -> SheafSolveResult {
    assert_eq!(sh.edges.len(), c.len(), "cocycle length must match edge count");
    assert!(
        sh.edges
            .iter()
            .all(|e| e.src < sh.num_verts && e.dst < sh.num_verts),
        "all edge endpoints must lie in 0..num_verts"
    );

    // Record intermediate (edge, c_val) pairs so we can lift either a solution
    // or a reduced H^1 witness back to the original sheaf.
    let mut history_edges: Vec<(usize, SheafEdge, VecF2)> = Vec::new();
    let mut cur_sh = sh.clone();
    let mut cur_c = c.to_vec();
    let (red_sh, red_c, morse_steps) = discrete_morse_collapse(sh, c);
    for step in &morse_steps {
        let e = cur_sh.edges[step.edge_idx].clone();
        let ce = cur_c[step.edge_idx];
        history_edges.push((step.edge_idx, e, ce));
        let (nsh, nc) = apply_morse_collapse_step(&cur_sh, &cur_c, step).unwrap();
        cur_sh = nsh;
        cur_c = nc;
    }
    debug_assert_eq!(cur_sh, red_sh);
    debug_assert_eq!(cur_c, red_c);

    let m_rows = red_sh.edges.len() * 8;
    let n_cols = red_sh.num_verts * 8;
    let col_words = (n_cols + 63) / 64;
    let row_words = (m_rows + 63) / 64;

    // Matrix A (m_rows x n_cols) for δ₀ on reduced sheaf, plus left transform L (m_rows x m_rows)
    // and right-hand side b (m_rows).
    let mut mat_a = vec![vec![0u64; col_words]; m_rows];
    let mut mat_l = vec![vec![0u64; row_words]; m_rows];
    let mut rhs = vec![false; m_rows];

    for (e_idx, e) in red_sh.edges.iter().enumerate() {
        for bit_out in 0..8 {
            let r = e_idx * 8 + bit_out;
            bit_xor(&mut mat_l[r], r);
            rhs[r] = ((red_c[e_idx] >> bit_out) & 1) != 0;
            let row_src = e.rho_src[bit_out];
            let row_dst = e.rho_dst[bit_out];
            for bit_in in 0..8 {
                if ((row_src >> bit_in) & 1) != 0 {
                    bit_xor(&mut mat_a[r], e.src * 8 + bit_in);
                }
                if ((row_dst >> bit_in) & 1) != 0 {
                    bit_xor(&mut mat_a[r], e.dst * 8 + bit_in);
                }
            }
        }
    }

    let mut pivot_cols: Vec<Option<usize>> = vec![None; m_rows];
    let mut pivot_row = 0usize;
    for col in 0..n_cols {
        if pivot_row >= m_rows {
            break;
        }
        let Some(found) = (pivot_row..m_rows).find(|&r| bit_get(&mat_a[r], col)) else {
            continue;
        };
        mat_a.swap(pivot_row, found);
        mat_l.swap(pivot_row, found);
        rhs.swap(pivot_row, found);
        pivot_cols[pivot_row] = Some(col);
        let p_a = mat_a[pivot_row].clone();
        let p_l = mat_l[pivot_row].clone();
        let p_b = rhs[pivot_row];
        for r in 0..m_rows {
            if r != pivot_row && bit_get(&mat_a[r], col) {
                xor_row_in_place(&mut mat_a[r], &p_a);
                xor_row_in_place(&mut mat_l[r], &p_l);
                rhs[r] ^= p_b;
            }
        }
        pivot_row += 1;
    }

    // Check for any inconsistent row `0 = 1`: its L-row is a certified H^1 obstruction!
    // Pick the one with minimum Hamming weight for compactness.
    let mut best_obs: Option<(u32, usize)> = None;
    for r in pivot_row..m_rows {
        if rhs[r] {
            let wt: u32 = mat_l[r].iter().map(|w| w.count_ones()).sum();
            if best_obs.map_or(true, |(bw, _)| wt < bw) {
                best_obs = Some((wt, r));
            }
        }
    }

    if let Some((_, obs_row)) = best_obs {
        let mut w_red = vec![0u8; red_sh.edges.len()];
        for e_idx in 0..red_sh.edges.len() {
            let mut byte = 0u8;
            for bit_out in 0..8 {
                if bit_get(&mat_l[obs_row], e_idx * 8 + bit_out) {
                    byte |= 1u8 << bit_out;
                }
            }
            w_red[e_idx] = byte;
        }
        // Lift reduced witness back to original edge indexing by inserting `0u8`
        // at each collapsed edge position in reverse Morse order.
        let mut w_full = w_red;
        for (edge_idx, _, _) in history_edges.iter().rev() {
            w_full.insert(*edge_idx, 0u8);
        }
        let cert = H1ObstructionCert { w: w_full };
        assert!(
            verify_h1_cert(sh, c, &cert),
            "synthesized H^1 obstruction certificate must pass verify_h1_cert"
        );
        return SheafSolveResult::H1Obstruction {
            cert,
            morse_steps,
            reduced_edges: red_sh.edges.len(),
        };
    }

    // Consistent system: read off particular solution on reduced sheaf.
    let mut s = vec![0u8; red_sh.num_verts];
    for r in 0..pivot_row {
        if let Some(col) = pivot_cols[r] {
            if rhs[r] {
                s[col / 8] |= 1u8 << (col % 8);
            }
        }
    }
    // Lift solution through Morse collapse steps in reverse order.
    for (step, (_, e, ce)) in morse_steps.iter().zip(history_edges.iter()).rev() {
        let other = if step.free_is_dst {
            mat_vec_f2(&e.rho_src, s[e.src])
        } else {
            mat_vec_f2(&e.rho_dst, s[e.dst])
        };
        s[step.free_vert] = mat_vec_f2(&step.inv_map, *ce ^ other);
    }
    assert_eq!(
        coboundary0(sh, &s),
        c,
        "reconstructed global section must satisfy δ₀ s = c"
    );
    SheafSolveResult::GlobalSection {
        section: s,
        morse_steps,
        reduced_edges: red_sh.edges.len(),
    }
}

/// Helper: build an `N`-agent directed cycle sheaf `0 → 1 → ... → N-1 → 0`
/// with invertible `GL_8(F_2)` restriction maps (identity or cyclic bit-rotate).
pub fn build_cyclic_agent_sheaf(n_agents: usize, twisted_gl8: bool) -> CellularSheafF2 {
    assert!(n_agents >= 3);
    let rot1: MatF2 = [
        1 << 1,
        1 << 2,
        1 << 3,
        1 << 4,
        1 << 5,
        1 << 6,
        1 << 7,
        1 << 0,
    ];
    let mut edges = Vec::with_capacity(n_agents);
    for i in 0..n_agents {
        let rho_src = if twisted_gl8 && i % 2 == 1 {
            rot1
        } else {
            mat_id_f2()
        };
        let rho_dst = if twisted_gl8 && i % 2 == 1 {
            rot1
        } else {
            mat_id_f2()
        };
        edges.push(SheafEdge {
            src: i,
            dst: (i + 1) % n_agents,
            rho_src,
            rho_dst,
        });
    }
    CellularSheafF2 {
        num_verts: n_agents,
        edges,
    }
}

/* -------------------------------------------------------------------------- */
/* 2. Unified 64-Byte `HoloNode` & Depth-D Holographic Octonion-Tropical MERA */
/* -------------------------------------------------------------------------- */

/// Grand Unification 64-byte `HoloNode` header (`repr(C)`, exact 64 bytes = 1 cache line).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HoloNode {
    pub formula_id: u32,
    pub clock_epoch: u32,
    pub defect_mask: u32,
    pub residual_ptr: u32,
    pub envelope: [i32; 8],
    pub gauge_key: [i32; 4],
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum HoloTree {
    Leaf {
        hdr: HoloNode,
        coarse: OctVec8,
        residual: OctVec8,
    },
    Node {
        hdr: HoloNode,
        u: OctMat8,
        left: Box<HoloTree>,
        right: Box<HoloTree>,
    },
}

pub fn oct_dot8(a: &OctVec8, b: &OctVec8) -> i64 {
    let mut acc = 0i64;
    for i in 0..8 {
        acc += a[i] * b[i];
    }
    acc
}

pub fn oct_norm_sq8(a: &OctVec8) -> i64 {
    oct_dot8(a, a)
}

pub fn oct_mat_vec8(m: &OctMat8, v: &OctVec8) -> OctVec8 {
    let mut out = [0i64; 8];
    for i in 0..8 {
        let mut s = 0i64;
        for j in 0..8 {
            s += m[i][j] * v[j];
        }
        out[i] = s;
    }
    out
}

pub fn oct_mat_transpose8(m: &OctMat8) -> OctMat8 {
    let mut out = [[0i64; 8]; 8];
    for i in 0..8 {
        for j in 0..8 {
            out[i][j] = m[j][i];
        }
    }
    out
}

pub fn oct_mat_mul8(a: &OctMat8, b: &OctMat8) -> OctMat8 {
    let mut out = [[0i64; 8]; 8];
    for i in 0..8 {
        for k in 0..8 {
            let mut s = 0i64;
            for j in 0..8 {
                s += a[i][j] * b[j][k];
            }
            out[i][k] = s;
        }
    }
    out
}

pub fn oct_mat_id8() -> OctMat8 {
    let mut m = [[0i64; 8]; 8];
    for i in 0..8 {
        m[i][i] = 1;
    }
    m
}

pub fn check_disentangler_isometric(u: &OctMat8) -> bool {
    let ut = oct_mat_transpose8(u);
    oct_mat_mul8(&ut, u) == oct_mat_id8()
}

pub fn check_gauge_orthogonal(g: &OctMat8) -> bool {
    let gt = oct_mat_transpose8(g);
    oct_mat_mul8(&gt, g) == oct_mat_id8() && oct_mat_mul8(g, &gt) == oct_mat_id8()
}

/// Deterministic family of orthogonal signed-permutation `W(E8)` / octonion
/// disentanglers (`U^T U = I_8`, `det U = +1`, even number of sign flips).
pub fn we8_disentangler(layer: usize, node_id: usize) -> OctMat8 {
    let shift = (layer + node_id * 3 + 1) & 7;
    let sign_pair = (layer * 5 + node_id) & 3;
    let mut m = [[0i64; 8]; 8];
    for j in 0..8 {
        let i = (j + shift) & 7;
        // Even number (4) of negative signs ⇒ inside the Weyl group W(D8) ⊂ W(E8).
        let neg = ((i ^ sign_pair) & 1) == 1;
        m[i][j] = if neg { -1 } else { 1 };
    }
    debug_assert!(check_disentangler_isometric(&m));
    m
}

/// Distinct orthogonal `W(E8)` gauge matrix (`G^T G = G G^T = I_8`).
pub fn we8_gauge(seed: usize) -> OctMat8 {
    let xor_mask = (seed % 7) + 1;
    let mut m = [[0i64; 8]; 8];
    for j in 0..8 {
        let i = j ^ xor_mask;
        let neg = (i < 4) ^ ((seed & 1) == 1);
        m[i][j] = if neg { -1 } else { 1 };
    }
    debug_assert!(check_gauge_orthogonal(&m));
    m
}

pub fn check_holo_tree_isometric(tree: &HoloTree) -> bool {
    match tree {
        HoloTree::Leaf { .. } => true,
        HoloTree::Node { u, left, right, .. } => {
            check_disentangler_isometric(u)
                && check_holo_tree_isometric(left)
                && check_holo_tree_isometric(right)
        }
    }
}

fn eval_leaf_vec(hdr: &HoloNode, coarse: &OctVec8, residual: &OctVec8) -> OctVec8 {
    if hdr.defect_mask == 0 {
        *coarse
    } else {
        let mut out = [0i64; 8];
        for i in 0..8 {
            out[i] = coarse[i] + residual[i];
        }
        out
    }
}

fn holo_root_envelope(tree: &HoloTree) -> OctVec8 {
    match tree {
        HoloTree::Leaf {
            hdr,
            coarse,
            residual,
        } => eval_leaf_vec(hdr, coarse, residual),
        HoloTree::Node { hdr, .. } => hdr.envelope.map(|x| x as i64),
    }
}

fn contract_off_cone_leakage(tree: &HoloTree, touched: &mut usize) -> i64 {
    *touched += 1;
    match tree {
        HoloTree::Leaf { .. } => 0,
        HoloTree::Node { u, left, right, .. } => {
            let vl = holo_root_envelope(left);
            let vr = holo_root_envelope(right);
            let leak_l = oct_norm_sq8(&oct_mat_vec8(u, &vl)) - oct_norm_sq8(&vl);
            let leak_r = oct_norm_sq8(&oct_mat_vec8(u, &vr)) - oct_norm_sq8(&vr);
            leak_l
                + leak_r
                + contract_off_cone_leakage(left, touched)
                + contract_off_cone_leakage(right, touched)
        }
    }
}

/// `O(log N)` causal-cone contraction; returns `(value, nodes_touched)`.
pub fn eval_holo_causal_cone(tree: &HoloTree, state: &OctVec8, idx: usize) -> (i64, usize) {
    let mut touched = 0usize;
    let val = eval_holo_causal_cone_rec(tree, state, idx, &mut touched);
    (val, touched)
}

fn eval_holo_causal_cone_rec(
    tree: &HoloTree,
    state: &OctVec8,
    idx: usize,
    touched: &mut usize,
) -> i64 {
    *touched += 1;
    match tree {
        HoloTree::Leaf {
            hdr,
            coarse,
            residual,
        } => oct_dot8(&eval_leaf_vec(hdr, coarse, residual), state),
        HoloTree::Node { u, left, right, .. } => {
            let next_state = oct_mat_vec8(u, state);
            if (idx & 1) == 0 {
                eval_holo_causal_cone_rec(left, &next_state, idx >> 1, touched)
            } else {
                eval_holo_causal_cone_rec(right, &next_state, idx >> 1, touched)
            }
        }
    }
}

/// `O(N)` full-tree contraction; returns `(value, nodes_touched)`.
pub fn eval_holo_full(tree: &HoloTree, state: &OctVec8, idx: usize) -> (i64, usize) {
    let mut touched = 0usize;
    let val = eval_holo_full_rec(tree, state, idx, &mut touched);
    (val, touched)
}

fn eval_holo_full_rec(
    tree: &HoloTree,
    state: &OctVec8,
    idx: usize,
    touched: &mut usize,
) -> i64 {
    *touched += 1;
    match tree {
        HoloTree::Leaf {
            hdr,
            coarse,
            residual,
        } => oct_dot8(&eval_leaf_vec(hdr, coarse, residual), state),
        HoloTree::Node { u, left, right, .. } => {
            let next_state = oct_mat_vec8(u, state);
            let vl = holo_root_envelope(left);
            let vr = holo_root_envelope(right);
            let node_leak = (oct_norm_sq8(&oct_mat_vec8(u, &vl)) - oct_norm_sq8(&vl))
                + (oct_norm_sq8(&oct_mat_vec8(u, &vr)) - oct_norm_sq8(&vr));
            if (idx & 1) == 0 {
                eval_holo_full_rec(left, &next_state, idx >> 1, touched)
                    + node_leak
                    + contract_off_cone_leakage(right, touched)
            } else {
                eval_holo_full_rec(right, &next_state, idx >> 1, touched)
                    + node_leak
                    + contract_off_cone_leakage(left, touched)
            }
        }
    }
}

pub fn holo_path_defect_mask(tree: &HoloTree, idx: usize) -> u32 {
    match tree {
        HoloTree::Leaf { hdr, .. } => hdr.defect_mask,
        HoloTree::Node {
            hdr, left, right, ..
        } => {
            let child = if (idx & 1) == 0 {
                holo_path_defect_mask(left, idx >> 1)
            } else {
                holo_path_defect_mask(right, idx >> 1)
            };
            hdr.defect_mask | child
        }
    }
}

pub fn eval_holo_fast_no_residual(tree: &HoloTree, state: &OctVec8, idx: usize) -> i64 {
    match tree {
        HoloTree::Leaf { coarse, .. } => oct_dot8(coarse, state),
        HoloTree::Node { u, left, right, .. } => {
            let next_state = oct_mat_vec8(u, state);
            if (idx & 1) == 0 {
                eval_holo_fast_no_residual(left, &next_state, idx >> 1)
            } else {
                eval_holo_fast_no_residual(right, &next_state, idx >> 1)
            }
        }
    }
}

pub fn gauge_transform_holo_tree(g: &OctMat8, tree: &HoloTree) -> HoloTree {
    let gt = oct_mat_transpose8(g);
    match tree {
        HoloTree::Leaf {
            hdr,
            coarse,
            residual,
        } => HoloTree::Leaf {
            hdr: *hdr,
            coarse: oct_mat_vec8(g, coarse),
            residual: oct_mat_vec8(g, residual),
        },
        HoloTree::Node {
            hdr,
            u,
            left,
            right,
        } => HoloTree::Node {
            hdr: *hdr,
            u: oct_mat_mul8(&oct_mat_mul8(g, u), &gt),
            left: Box::new(gauge_transform_holo_tree(g, left)),
            right: Box::new(gauge_transform_holo_tree(g, right)),
        },
    }
}

/// Decode 3D Morton Z-order index (`0..512` for an `8×8×8` or `8×8×4` grid) into `(x, y, z)`.
pub fn morton3d_decode(code: usize) -> (i64, i64, i64) {
    let mut x = 0i64;
    let mut y = 0i64;
    let mut z = 0i64;
    for bit in 0..8 {
        x |= (((code >> (3 * bit)) & 1) as i64) << bit;
        y |= (((code >> (3 * bit + 1)) & 1) as i64) << bit;
        z |= (((code >> (3 * bit + 2)) & 1) as i64) << bit;
    }
    (x, y, z)
}

/// Sample `2^depth` 3D Morton-ordered SDF leaves (8-lane integer tropical SDF
/// stencil per cell, with sparse nonzero residuals on boundary voxels).
pub fn sample_morton3d_sdf_leaves(depth: usize) -> Vec<(OctVec8, OctVec8, u32)> {
    let n = 1usize << depth;
    let mut out = Vec::with_capacity(n);
    for idx in 0..n {
        let (x, y, z) = morton3d_decode(idx);
        let dx = x - 3;
        let dy = y - 3;
        let dz = z - 2;
        // Exact integer SDF proxy to two primitives (box + octahedron) across 8 probe rays.
        let l1 = dx.abs() + dy.abs() + dz.abs();
        let linf = dx.abs().max(dy.abs()).max(dz.abs());
        let coarse: OctVec8 = [
            l1 - 4,
            linf - 2,
            (x - 1).abs() + (y - 5).abs() - 3,
            (z - 1).abs() * 2 + dx.abs() - 3,
            dx + dy - dz,
            dx - dy + dz,
            (x ^ y ^ z) - 3,
            (l1 - linf) + 1,
        ];
        // Boundary voxels (where |l1 - 4| <= 1) carry a fine surface residual (`defect_mask = 1`).
        let is_surface = (l1 - 4).abs() <= 1;
        let defect_mask = if is_surface { 1u32 } else { 0u32 };
        let residual = if is_surface {
            [1, -1, 2, 0, 1, -2, 1, 0]
        } else {
            [0; 8]
        };
        out.push((coarse, residual, defect_mask));
    }
    out
}

/// Bottom-up Holographic Octonion–Tropical MERA builder compressing `2^depth`
/// 3D Morton SDF leaves into a `HoloTree` with Tropical `min` coarse envelopes
/// and isometric `W(E8)` disentanglers.
///
/// Note: leaf index bit 0 selects left/right at the root (LSB-first indexing,
/// matching `evalHoloCausalCone` in `SheafMera.lean`).
pub fn build_mera_holo_tree(
    depth: usize,
    leaves: &[(OctVec8, OctVec8, u32)],
) -> HoloTree {
    assert_eq!(
        leaves.len(),
        1usize << depth,
        "leaf count must equal 2^depth"
    );
    build_mera_rec(depth, 0, leaves, 0, 1)
}

fn build_mera_rec(
    rem_depth: usize,
    node_id: usize,
    leaves: &[(OctVec8, OctVec8, u32)],
    offset: usize,
    stride: usize,
) -> HoloTree {
    if rem_depth == 0 {
        let (coarse, residual, defect_mask) = leaves[offset];
        let env = coarse.map(|x| x as i32);
        return HoloTree::Leaf {
            hdr: HoloNode {
                formula_id: 1,
                clock_epoch: 0,
                defect_mask,
                residual_ptr: if defect_mask == 0 {
                    0
                } else {
                    (offset as u32) * 32
                },
                envelope: env,
                gauge_key: [1, 0, 0, 0],
            },
            coarse,
            residual,
        };
    }
    let left = build_mera_rec(rem_depth - 1, node_id * 2 + 1, leaves, offset, stride * 2);
    let right = build_mera_rec(
        rem_depth - 1,
        node_id * 2 + 2,
        leaves,
        offset + stride,
        stride * 2,
    );
    let el = holo_root_envelope(&left);
    let er = holo_root_envelope(&right);
    // Tropical min-envelope coarse-graining across children.
    let mut coarse_env = [0i32; 8];
    for i in 0..8 {
        coarse_env[i] = el[i].min(er[i]) as i32;
    }
    let u = we8_disentangler(rem_depth, node_id);
    HoloTree::Node {
        hdr: HoloNode {
            formula_id: 2,
            clock_epoch: 0,
            defect_mask: 0,
            residual_ptr: 0,
            envelope: coarse_env,
            gauge_key: [rem_depth as i32, node_id as i32, 0, 0],
        },
        u,
        left: Box::new(left),
        right: Box::new(right),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holo_node_header_is_exactly_64_bytes() {
        assert_eq!(std::mem::size_of::<HoloNode>(), 64);
    }

    #[test]
    fn cyclic_3_and_8_agent_lies_certify_h1_obstruction() {
        for &(n, twisted) in &[(3, false), (3, true), (8, false), (8, true)] {
            let sh = build_cyclic_agent_sheaf(n, twisted);
            // Cyclic lie: every pair agrees except closing edge has nonzero parity discrepancy.
            let mut c_lie = vec![0u8; n];
            c_lie[n - 1] = 0b0000_0101;
            match solve_sheaf_or_certify_h1(&sh, &c_lie) {
                SheafSolveResult::H1Obstruction { cert, .. } => {
                    assert!(verify_h1_cert(&sh, &c_lie, &cert));
                    // Negative check: fake/consistent cocycle must reject the same H^1 witness!
                    let s_true: Vec<u8> = (0..n).map(|i| ((i * 37 + 11) & 0xff) as u8).collect();
                    let c_ok = coboundary0(&sh, &s_true);
                    assert!(!verify_h1_cert(&sh, &c_ok, &cert));
                    match solve_sheaf_or_certify_h1(&sh, &c_ok) {
                        SheafSolveResult::GlobalSection { section, .. } => {
                            assert_eq!(coboundary0(&sh, &section), c_ok);
                            // Also verify sheaf Laplacian vanishes on kernel (s - s_true).
                            let diff: Vec<u8> =
                                section.iter().zip(s_true.iter()).map(|(a, b)| a ^ b).collect();
                            assert!(sheaf_laplacian0(&sh, &diff).iter().all(|&v| v == 0));
                        }
                        other => panic!("expected GlobalSection for consistent sheaf, got {other:?}"),
                    }
                }
                other => panic!("expected H1Obstruction for {n}-agent cyclic lie, got {other:?}"),
            }
        }
    }

    #[test]
    fn discrete_morse_collapse_shrinks_trees_and_lifts_both_cases() {
        // 8-cycle core (verts 0..7) plus 8 dangling tree branches (verts 8..15).
        let mut sh = build_cyclic_agent_sheaf(8, true);
        sh.num_verts = 16;
        for branch in 0..8 {
            sh.edges.push(SheafEdge {
                src: branch,
                dst: 8 + branch,
                rho_src: mat_id_f2(),
                rho_dst: mat_id_f2(),
            });
        }
        // Inconsistent core + arbitrary branch observations.
        let mut c_lie = vec![0u8; 16];
        c_lie[7] = 0x01;
        for b in 0..8 {
            c_lie[8 + b] = ((b * 19 + 3) & 0xff) as u8;
        }
        let res = solve_sheaf_or_certify_h1(&sh, &c_lie);
        match res {
            SheafSolveResult::H1Obstruction {
                cert,
                morse_steps,
                reduced_edges,
            } => {
                assert_eq!(morse_steps.len(), 8);
                assert_eq!(reduced_edges, 8);
                assert!(verify_morse_collapse_seq(&sh, &c_lie, &morse_steps).is_some());
                assert!(verify_h1_cert(&sh, &c_lie, &cert));
                // Collapsed branch edges carry weight 0 in the lifted obstruction cert.
                assert!(cert.w[8..16].iter().all(|&w| w == 0));
            }
            other => panic!("expected H1Obstruction, got {other:?}"),
        }

        // Consistent cocycle over the same 16-vertex graph.
        let s_true: Vec<u8> = (0..16).map(|i| ((i * 23 + 7) & 0xff) as u8).collect();
        let c_ok = coboundary0(&sh, &s_true);
        match solve_sheaf_or_certify_h1(&sh, &c_ok) {
            SheafSolveResult::GlobalSection {
                section,
                morse_steps,
                reduced_edges,
            } => {
                assert_eq!(morse_steps.len(), 8);
                assert_eq!(reduced_edges, 8);
                assert_eq!(coboundary0(&sh, &section), c_ok);
            }
            other => panic!("expected GlobalSection, got {other:?}"),
        }
    }

    #[test]
    fn depth_8_mera_causal_cone_exact_and_catches_non_isometric_mutant() {
        let depth = 8usize;
        let leaves = sample_morton3d_sdf_leaves(depth);
        let tree = build_mera_holo_tree(depth, &leaves);
        assert!(check_holo_tree_isometric(&tree));

        let state: OctVec8 = [3, -2, 5, 1, -4, 2, 7, -3];
        let gauge = we8_gauge(3);
        assert!(check_gauge_orthogonal(&gauge));
        let gauged_tree = gauge_transform_holo_tree(&gauge, &tree);
        let gauged_state = oct_mat_vec8(&gauge, &state);
        assert_ne!(gauged_state, state);

        let mut clean_count = 0usize;
        let mut dirty_count = 0usize;
        for idx in 0..(1usize << depth) {
            let (cone_val, cone_nodes) = eval_holo_causal_cone(&tree, &state, idx);
            let (full_val, full_nodes) = eval_holo_full(&tree, &state, idx);
            assert_eq!(cone_val, full_val, "causal cone mismatch at leaf {idx}");
            assert_eq!(cone_nodes, depth + 1); // 9 nodes
            assert_eq!(full_nodes, (1usize << (depth + 1)) - 1); // 511 nodes

            let (g_val, _) = eval_holo_causal_cone(&gauged_tree, &gauged_state, idx);
            assert_eq!(g_val, cone_val, "gauge invariance mismatch at leaf {idx}");

            let mask = holo_path_defect_mask(&tree, idx);
            let fast_val = eval_holo_fast_no_residual(&tree, &state, idx);
            if mask == 0 {
                clean_count += 1;
                assert_eq!(fast_val, cone_val);
            } else {
                dirty_count += 1;
            }
        }
        assert!(clean_count > 50 && dirty_count > 20);

        // Negative mutant: corrupt ONE off-cone disentangler (`right` child of root) to `2 * I_8`.
        let mut mutant = tree.clone();
        if let HoloTree::Node { right, .. } = &mut mutant {
            if let HoloTree::Node { u, .. } = right.as_mut() {
                let mut bad = [[0i64; 8]; 8];
                for i in 0..8 {
                    bad[i][i] = 2;
                }
                *u = bad;
            }
        }
        assert!(!check_holo_tree_isometric(&mutant));
        let (cone_m, _) = eval_holo_causal_cone(&mutant, &state, 0);
        let (full_m, _) = eval_holo_full(&mutant, &state, 0);
        assert_ne!(
            cone_m, full_m,
            "non-isometric off-cone mutant must break causal-cone exactness"
        );
    }
}
