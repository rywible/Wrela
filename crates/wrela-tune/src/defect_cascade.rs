//! Phase 15 Part 0: Fuel-Graded Levin Cascade Synthesizer (`synth_levin_cascade`).
//!
//! Untrusted offline optimizer & certificate builder for `WrelaSpec.DefectCore`:
//! - Orders candidate `DefectM` fast-path stages by Levin optimal expected fuel:
//!   `E[fuel(p_i -> next)] = fuel(p_i) + miss_rate(p_i) * E[fuel(next)]`,
//! - Prunes dominated stages that do not strictly reduce expected fuel,
//! - Verifies candidate cascades against a sample/counterexample bank, rejecting
//!   any leaky stage where `delta(x) == 0` yet `dist(fast(x), exact(x)) > eps`.
//!
//! 100% syntax-blind and semantics-blind on `.Wrela` source.

/// Millionths scale (`1_000_000 == 1.0`) for exact integer miss-rate arithmetic.
pub const PPM_SCALE: u128 = 1_000_000;

/// Candidate speculative stage in a fuel-graded `LevinCascade`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CascadeCandidate {
    pub name: String,
    /// Measured Wasm fuel cost of running `delta(x)` + `fast(x)`.
    pub fuel_cost: u64,
    /// Empirical miss probability in parts-per-million (`0..=1_000_000`).
    /// `0` = always hits fast path; `1_000_000` = always misses.
    pub miss_rate_ppm: u32,
    /// Certified metric defect bound `eps` (`0` for bit-exact `DefectM 0`).
    pub eps_bound: u32,
    /// Symbolic tag of the `SpecSyndrome` / `DefectM` guard.
    pub syndrome_tag: String,
}

/// Certified fuel-graded `LevinCascade` plan emitted by `synth_levin_cascade`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LevinCascadeCert {
    pub ordered_stages: Vec<CascadeCandidate>,
    pub exact_fuel_cost: u64,
    pub expected_fuel_cascade: u64,
    pub eps_bound: u32,
}

/// Compute exact expected fuel (rounded up) of executing `stages` in order before `exact_fuel_cost`.
pub fn expected_cascade_fuel(stages: &[CascadeCandidate], exact_fuel_cost: u64) -> u64 {
    let mut next_fuel: u128 = exact_fuel_cost as u128;
    for st in stages.iter().rev() {
        let miss = (st.miss_rate_ppm as u128).min(PPM_SCALE);
        let fallback_contrib = (miss * next_fuel + PPM_SCALE - 1) / PPM_SCALE;
        next_fuel = (st.fuel_cost as u128) + fallback_contrib;
    }
    next_fuel as u64
}

/// Synthesize the Levin-optimal ordered `LevinCascade` from candidate speculative fast paths:
/// 1. Discards candidates with `eps_bound > max_eps` or `miss_rate_ppm >= 1_000_000`.
/// 2. Sorts by ascending Smith/Levin ratio `fuel_cost / hit_rate` (which is provably optimal
///    for independent fail-stop cascades!).
/// 3. Greedily retains only stages that strictly reduce expected fuel relative to the remaining tail.
pub fn synth_levin_cascade(
    candidates: &[CascadeCandidate],
    exact_fuel_cost: u64,
    max_eps: u32,
) -> LevinCascadeCert {
    let mut eligible: Vec<CascadeCandidate> = candidates
        .iter()
        .filter(|c| c.eps_bound <= max_eps && (c.miss_rate_ppm as u128) < PPM_SCALE)
        .cloned()
        .collect();

    // Sort ascending by `fuel_cost / hit_rate` using exact cross-multiplication:
    // `a.fuel / (1 - a.miss) < b.fuel / (1 - b.miss)` <=> `a.fuel * b.hit < b.fuel * a.hit`
    eligible.sort_by(|a, b| {
        let hit_a = PPM_SCALE - (a.miss_rate_ppm as u128);
        let hit_b = PPM_SCALE - (b.miss_rate_ppm as u128);
        let lhs = (a.fuel_cost as u128) * hit_b;
        let rhs = (b.fuel_cost as u128) * hit_a;
        lhs.cmp(&rhs)
            .then_with(|| a.fuel_cost.cmp(&b.fuel_cost))
            .then_with(|| a.name.cmp(&b.name))
    });

    // Backward dynamic pruning: include stage `c` only if placing it ahead of `tail`
    // strictly lowers expected fuel (`fuel(c) + miss(c) * tail_fuel < tail_fuel`).
    let mut selected_rev: Vec<CascadeCandidate> = Vec::new();
    let mut tail_fuel: u128 = exact_fuel_cost as u128;
    for c in eligible.into_iter().rev() {
        let miss = c.miss_rate_ppm as u128;
        let cand_fuel = (c.fuel_cost as u128) + (miss * tail_fuel + PPM_SCALE - 1) / PPM_SCALE;
        if cand_fuel < tail_fuel {
            tail_fuel = cand_fuel;
            selected_rev.push(c);
        }
    }
    selected_rev.reverse();

    let expected_fuel = expected_cascade_fuel(&selected_rev, exact_fuel_cost);
    LevinCascadeCert {
        ordered_stages: selected_rev,
        exact_fuel_cost,
        expected_fuel_cascade: expected_fuel,
        eps_bound: max_eps,
    }
}

/// Mirror of Lean `WrelaSpec.checkLevinCascadeFinite`: checks that every stage satisfies
/// `delta(x) == 0 => dist(fast(x), exact(x)) <= eps` on every sample `x` in `domain`.
/// Returns `Err((stage_idx, sample_idx))` if any stage is leaky!
pub fn verify_cascade_samples<X, Y, FExact, FDist>(
    stages: &[(Box<dyn Fn(&X) -> Y>, Box<dyn Fn(&X) -> u32>)],
    exact: FExact,
    dist: FDist,
    eps: u32,
    domain: &[X],
) -> Result<(), (usize, usize)>
where
    FExact: Fn(&X) -> Y,
    FDist: Fn(&Y, &Y) -> u32,
{
    for (s_idx, (fast, delta)) in stages.iter().enumerate() {
        for (x_idx, x) in domain.iter().enumerate() {
            if delta(x) == 0 {
                let fy = fast(x);
                let ey = exact(x);
                if dist(&fy, &ey) > eps {
                    return Err((s_idx, x_idx));
                }
            }
        }
    }
    Ok(())
}

/// Evaluate a parallel warp ballot across `deltas`: bitwise OR reduction mirroring
/// Lean `WrelaSpec.warpBallot`.
pub fn warp_ballot_or(deltas: &[u32]) -> u32 {
    deltas.iter().copied().fold(0u32, |acc, d| acc | d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levin_cascade_orders_stages_optimally_and_prunes_dominated() {
        let candidates = vec![
            CascadeCandidate {
                name: "too_slow_stage".into(),
                fuel_cost: 900,
                miss_rate_ppm: 500_000,
                eps_bound: 0,
                syndrome_tag: "slow".into(),
            },
            CascadeCandidate {
                name: "medium_narrow_flux".into(),
                fuel_cost: 40,
                miss_rate_ppm: 50_000, // 95% hit
                eps_bound: 0,
                syndrome_tag: "i8_range".into(),
            },
            CascadeCandidate {
                name: "ultra_fast_ballistic".into(),
                fuel_cost: 12,
                miss_rate_ppm: 100_000, // 90% hit
                eps_bound: 0,
                syndrome_tag: "sdf_gt_vel_margin".into(),
            },
            CascadeCandidate {
                name: "exceeds_eps_budget".into(),
                fuel_cost: 5,
                miss_rate_ppm: 0,
                eps_bound: 4, // rejected when max_eps == 0
                syndrome_tag: "approx".into(),
            },
        ];

        let cert = synth_levin_cascade(&candidates, 500, 0);
        // Must pick ultra_fast_ballistic (ratio 12/0.9=13.3) BEFORE medium_narrow_flux (40/0.95=42.1)
        // and drop both too_slow_stage and exceeds_eps_budget!
        let names: Vec<&str> = cert
            .ordered_stages
            .iter()
            .map(|c| c.name.as_str())
            .collect();
        assert_eq!(names, vec!["ultra_fast_ballistic", "medium_narrow_flux"]);
        // Expected fuel: 12 + 0.1 * (40 + 0.05 * 500) = 12 + 0.1 * 65 = 19 << 500!
        assert!(
            cert.expected_fuel_cascade <= 25,
            "expected massive Levin speedup, got {}",
            cert.expected_fuel_cascade
        );
    }

    #[test]
    fn verify_cascade_accepts_sound_and_rejects_leaky_stage() {
        let domain: Vec<i64> = (-8..=8).collect();
        let exact = |x: &i64| x * x;
        let dist = |a: &i64, b: &i64| u32::from(a != b);

        // Sound 2-stage cascade
        let good_stages: Vec<(Box<dyn Fn(&i64) -> i64>, Box<dyn Fn(&i64) -> u32>)> = vec![
            (
                Box::new(|x: &i64| *x),
                Box::new(|x: &i64| if *x == 0 || *x == 1 { 0 } else { 1 }),
            ),
            (
                Box::new(|x: &i64| x * x),
                Box::new(|x: &i64| if (-4..=4).contains(x) { 0 } else { 2 }),
            ),
        ];
        assert!(verify_cascade_samples(&good_stages, exact, dist, 0, &domain).is_ok());

        // Leaky stage claims x = 2 is safe while returning 2 != 4 -> MUST reject!
        let leaky_stages: Vec<(Box<dyn Fn(&i64) -> i64>, Box<dyn Fn(&i64) -> u32>)> = vec![(
            Box::new(|x: &i64| *x),
            Box::new(|x: &i64| if *x == 0 || *x == 1 || *x == 2 { 0 } else { 1 }),
        )];
        assert_eq!(
            verify_cascade_samples(&leaky_stages, exact, dist, 0, &domain),
            Err((0, 10))
        );

        // Warp ballot check
        assert_eq!(warp_ballot_or(&[0, 0, 0, 0]), 0);
        assert_eq!(warp_ballot_or(&[0, 0, 1, 0]), 1);
    }
}
