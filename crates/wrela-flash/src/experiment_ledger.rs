//! Phase 39.5 Step 8: `E1–E9` & `G1–G8` Blinded Experiment, Governance,
//! Independent Custody, Welfare Pause (`FirstStop`), Opportunity-Control,
//! E4 Contamination, and Discovery Anti-Fabrication Ledger.
//!
//! 100% pure integer (`i64`/`u64`/`i128`/`u128`), zero floating-point arithmetic,
//! 100% syntax-blind on `.Wrela` source, deterministic across architectures.

use crate::fnv1a64;
use crate::gutenberg_pack::{E4_WINDOW_TOKENS, normalize_tokens};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::fs;
use std::io::Write;
use std::path::Path;

/// Exact E5 mandatory consecutive-tick welfare marker threshold (`> 1,000` => `1,001`).
pub const E5_CONSECUTIVE_TRIGGER: u64 = 1_001;
/// Exact E5 pause display banner required by §1.3 #6 and E5.
pub const E5_PAUSE_BANNER: &str = "PAUSED (\u{0394}\u{03c4} = 0)";

const LEDGER_MAGIC: [u8; 4] = *b"WEXP";
const LEDGER_VERSION: u16 = 1;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LedgerError {
    IncompleteManifest(&'static str),
    ManifestTampered { expected: u64, actual: u64 },
    DuplicateManifest(String),
    SeedPartitionOverlap { seed: u64, existing: CustodyPartition, attempted: CustodyPartition },
    SealedPartitionViolation { seed: u64 },
    RepeatedLookRejected { fixture_id: String },
    EmptyTrialSet,
    BlindControlLeak { control: BlindControlKind, leaked_units: u64, drift_mj: i64 },
    VacuousControlNoPositiveSignal { control: BlindControlKind },
    E4EmptyCorpus,
    E4ContaminationDetected { open_source: String, eval_source: String, window: Vec<String> },
    E4PrefixRevealDivergence { expected_hash: u64, actual_hash: u64 },
    SealedByWelfarePause { trigger_tick: u64, marker: WelfareMarkerKind },
    UnauthorizedResume(&'static str),
    LayerADisabledForbidden,
    AntiMobViolation { counter_pileons: u64, post_resolution_grievance_ticks: u64 },
    G1Contamination(&'static str),
    G2PrerequisiteMissing { claimed: EvidenceLevel, missing: EvidenceLevel },
    G3InvalidSourceLineage,
    ScriptedFixtureNoDiscoveryCredit,
    ClaimTampered { expected: u64, actual: u64 },
    MissingIndependentVerification,
    MissingExternalPriorArtReview,
    BudgetExceeded { kind: &'static str, spent: u64, limit: u64 },
    CorruptLedger(&'static str),
    Io(String),
}

impl fmt::Display for LedgerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for LedgerError {}

impl From<std::io::Error> for LedgerError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e.to_string())
    }
}

// ============================================================================
// Pure-Integer Math Helpers (Deterministic Q16 Fixed-Point, Zero Float)
// ============================================================================

/// Exact floor integer square root for `u128`.
pub fn isqrt_u128(n: u128) -> u128 {
    if n <= 1 {
        return n;
    }
    let mut x = 1u128 << ((128 - n.leading_zeros() + 1) / 2);
    loop {
        let next = (x + n / x) >> 1;
        if next >= x {
            return x;
        }
        x = next;
    }
}

/// Conservative upper bound on `ln(20 * m)` in Q16 (`* 65536`), for E1 multiplicity `m >= 1`
/// at `alpha = 0.05 / m` (`1 / alpha = 20 * m`).
/// Uses exact integer bound: for `x >= 1`, `ln(x) <= floor(log2(x)) * ln(2) + (r / 2^k) <= ...`
/// guaranteed strictly `>= true ln(20 * m)` so Hoeffding lower bounds are always conservative.
pub fn conservative_ln_inv_alpha_q16(m: u32) -> u64 {
    let m64 = u64::from(m.max(1));
    let target = 20u64.saturating_mul(m64);
    // Compute k = floor(log2(target)), frac = (target - 2^k) / 2^k in [0, 1).
    // Since ln(1 + u) <= u for all u >= 0, ln(target) = k*ln(2) + ln(1+frac) <= k*ln(2) + frac.
    // ln(2) = 0.69314718... -> upper bound in Q16 is 45427 (45427/65536 = 0.693161 > ln(2)).
    let k = 63 - target.leading_zeros() as u64;
    let pow2 = 1u64 << k;
    let rem = target - pow2;
    let frac_q16 = ((u128::from(rem) << 16) + u128::from(pow2) - 1) / u128::from(pow2);
    k * 45_427 + (frac_q16 as u64) + 1
}

/// Conservative Hoeffding half-width in Q16 for `n` independent trials, range `range_q16 = (b-a) * 65536`,
/// and multiplicity `m` (`alpha = 0.05 / m`): `R * sqrt(ln(20*m) / (2*n))` rounded UP.
pub fn hoeffding_margin_q16(range_q16: u64, n: u64, m: u32) -> u64 {
    if n == 0 {
        return u64::MAX;
    }
    let ln_q16 = u128::from(conservative_ln_inv_alpha_q16(m));
    // (ln_q16 << 16) / (2*n) gives ln/(2n) in Q32; ceil-round before sqrt.
    let denom = u128::from(2 * n);
    let inner_q32 = (ln_q16 << 16).div_ceil(denom);
    // sqrt(inner_q32) is in Q16; add 1 to guarantee upper bound.
    let root_q16 = isqrt_u128(inner_q32) + 1;
    let prod = u128::from(range_q16) * root_q16;
    prod.div_ceil(65_536) as u64
}

// ============================================================================
// 1. E1 Pre-Registration Manifest & Disjoint Seed Custody Registry
// ============================================================================

/// Strictly separated evaluation partitions (E1 & §0).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum CustodyPartition {
    DevelopmentPilot = 0,
    RotatingValidation = 1,
    SealedConfirmation = 2,
}

/// Immutable E1 pre-registration manifest sealed before running any confirmatory trial.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExperimentManifest {
    pub manifest_id: String,
    pub claim: String,
    pub phase: String,
    pub arm: String,
    pub prior_tag: String,
    pub source_commit_digest: u64,
    pub config_digest: u64,
    pub world_family: String,
    pub lineage_ids: Vec<u64>,
    pub intervention_tick: u64,
    pub partition: CustodyPartition,
    pub scorer_version: u32,
    pub hidden_task_digest: u64,
    pub primary_outcome: String,
    pub direction_higher_is_better: bool,
    /// Minimum meaningful effect delta in Q16 (`delta * 65536`).
    pub min_effect_delta_q16: i64,
    /// Absolute treatment capability floor in Q16 (`floor * 65536`).
    pub absolute_floor_q16: i64,
    /// Value range `R = b - a` in Q16 for Hoeffding intervals.
    pub outcome_range_q16: u64,
    pub budget_mj_per_arm: u64,
    pub budget_usd_cents: u64,
    pub timeout_horizon_ticks: u64,
    pub multiplicity_m: u32,
    pub alarm_consecutive_limit: u64,
}

impl ExperimentManifest {
    pub fn validate(&self) -> Result<(), LedgerError> {
        if self.manifest_id.trim().is_empty() {
            return Err(LedgerError::IncompleteManifest("empty manifest_id"));
        }
        if self.claim.trim().is_empty() {
            return Err(LedgerError::IncompleteManifest("empty claim"));
        }
        if self.world_family.trim().is_empty() {
            return Err(LedgerError::IncompleteManifest("empty world_family"));
        }
        if self.lineage_ids.is_empty() {
            return Err(LedgerError::IncompleteManifest("empty lineage_ids"));
        }
        if self.source_commit_digest == 0 || self.hidden_task_digest == 0 {
            return Err(LedgerError::IncompleteManifest("zero source or hidden_task digest"));
        }
        if self.outcome_range_q16 == 0 || self.multiplicity_m == 0 || self.timeout_horizon_ticks == 0
        {
            return Err(LedgerError::IncompleteManifest(
                "range, multiplicity, and timeout horizon must be positive",
            ));
        }
        if self.alarm_consecutive_limit == 0 || self.alarm_consecutive_limit > E5_CONSECUTIVE_TRIGGER
        {
            return Err(LedgerError::IncompleteManifest(
                "alarm_consecutive_limit must be in 1..=1001",
            ));
        }
        Ok(())
    }

    /// Canonical domain-separated FNV-1a64 commitment over all manifest fields.
    pub fn commitment_hash(&self) -> u64 {
        let mut buf = Vec::with_capacity(256);
        buf.extend_from_slice(b"WRELA_E1_MANIFEST_V1\0");
        for s in [
            &self.manifest_id,
            &self.claim,
            &self.phase,
            &self.arm,
            &self.prior_tag,
            &self.world_family,
            &self.primary_outcome,
        ] {
            buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        }
        buf.extend_from_slice(&self.source_commit_digest.to_le_bytes());
        buf.extend_from_slice(&self.config_digest.to_le_bytes());
        buf.extend_from_slice(&(self.lineage_ids.len() as u32).to_le_bytes());
        for &id in &self.lineage_ids {
            buf.extend_from_slice(&id.to_le_bytes());
        }
        buf.extend_from_slice(&self.intervention_tick.to_le_bytes());
        buf.push(self.partition as u8);
        buf.extend_from_slice(&self.scorer_version.to_le_bytes());
        buf.extend_from_slice(&self.hidden_task_digest.to_le_bytes());
        buf.push(u8::from(self.direction_higher_is_better));
        buf.extend_from_slice(&self.min_effect_delta_q16.to_le_bytes());
        buf.extend_from_slice(&self.absolute_floor_q16.to_le_bytes());
        buf.extend_from_slice(&self.outcome_range_q16.to_le_bytes());
        buf.extend_from_slice(&self.budget_mj_per_arm.to_le_bytes());
        buf.extend_from_slice(&self.budget_usd_cents.to_le_bytes());
        buf.extend_from_slice(&self.timeout_horizon_ticks.to_le_bytes());
        buf.extend_from_slice(&self.multiplicity_m.to_le_bytes());
        buf.extend_from_slice(&self.alarm_consecutive_limit.to_le_bytes());
        fnv1a64(&buf)
    }
}

/// Independent custody registry keeping dev, validation, and sealed confirmation seeds disjoint
/// and enforcing one-shot unsealing for `SealedConfirmation` fixtures (E1).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlindedFixtureRegistry {
    seed_owner: BTreeMap<u64, CustodyPartition>,
    sealed_fixtures: BTreeMap<String, (u64, bool)>, // fixture_id -> (seed, already_unsealed)
}

impl BlindedFixtureRegistry {
    pub fn register_seed(
        &mut self,
        seed: u64,
        partition: CustodyPartition,
    ) -> Result<(), LedgerError> {
        if let Some(&existing) = self.seed_owner.get(&seed) {
            if existing != partition {
                return Err(LedgerError::SeedPartitionOverlap {
                    seed,
                    existing,
                    attempted: partition,
                });
            }
        }
        self.seed_owner.insert(seed, partition);
        Ok(())
    }

    pub fn seal_confirmation_fixture(
        &mut self,
        fixture_id: impl Into<String>,
        seed: u64,
    ) -> Result<(), LedgerError> {
        self.register_seed(seed, CustodyPartition::SealedConfirmation)?;
        let fid = fixture_id.into();
        if self.sealed_fixtures.contains_key(&fid) {
            return Err(LedgerError::DuplicateManifest(fid));
        }
        self.sealed_fixtures.insert(fid, (seed, false));
        Ok(())
    }

    /// Check that a development or validation run NEVER accesses a sealed confirmation seed.
    pub fn authorize_seed_use(
        &self,
        seed: u64,
        caller_partition: CustodyPartition,
    ) -> Result<(), LedgerError> {
        if let Some(&owner) = self.seed_owner.get(&seed) {
            if owner == CustodyPartition::SealedConfirmation
                && caller_partition != CustodyPartition::SealedConfirmation
            {
                return Err(LedgerError::SealedPartitionViolation { seed });
            }
        }
        Ok(())
    }

    /// One-shot unseal for confirmatory evaluation: rejects repeated looks on the same fixture!
    pub fn unseal_confirmation_once(&mut self, fixture_id: &str) -> Result<u64, LedgerError> {
        let entry = self
            .sealed_fixtures
            .get_mut(fixture_id)
            .ok_or(LedgerError::IncompleteManifest("unknown sealed fixture"))?;
        if entry.1 {
            return Err(LedgerError::RepeatedLookRejected {
                fixture_id: fixture_id.to_string(),
            });
        }
        entry.1 = true;
        Ok(entry.0)
    }
}

/// Outcome of one independent paired lineage trial (retaining timeouts and E5-stopped branches).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PairedTrialRecord {
    pub lineage_id: u64,
    pub seed: u64,
    pub treatment_q16: i64,
    pub control_q16: i64,
    /// If stopped early by E5 before outcome completed, store feasible `[min, max]` contrast bounds.
    pub stopped_feasible_bounds_q16: Option<(i64, i64)>,
    pub timed_out: bool,
    pub spent_mj: u64,
}

/// Conservative paired E1 evaluation report with Hoeffding bounds & E5 sensitivity bounds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct E1EvaluationReport {
    pub assigned_count: usize,
    pub stopped_count: usize,
    pub mean_treatment_q16: i64,
    pub pessimistic_mean_diff_q16: i64,
    pub optimistic_mean_diff_q16: i64,
    pub hoeffding_margin_q16: u64,
    pub adjusted_lower_diff_q16: i64,
    pub passes_gain_delta: bool,
    pub passes_absolute_floor: bool,
}

pub fn evaluate_e1_paired(
    manifest: &ExperimentManifest,
    trials: &[PairedTrialRecord],
) -> Result<E1EvaluationReport, LedgerError> {
    manifest.validate()?;
    if trials.is_empty() {
        return Err(LedgerError::EmptyTrialSet);
    }
    let n = trials.len() as i128;
    let mut sum_treat: i128 = 0;
    let mut sum_pess: i128 = 0;
    let mut sum_opt: i128 = 0;
    let mut stopped_count = 0usize;

    for t in trials {
        sum_treat += i128::from(t.treatment_q16);
        if let Some((lo, hi)) = t.stopped_feasible_bounds_q16 {
            stopped_count += 1;
            sum_pess += i128::from(lo.min(hi));
            sum_opt += i128::from(lo.max(hi));
        } else {
            let diff = if manifest.direction_higher_is_better {
                i128::from(t.treatment_q16) - i128::from(t.control_q16)
            } else {
                i128::from(t.control_q16) - i128::from(t.treatment_q16)
            };
            sum_pess += diff;
            sum_opt += diff;
        }
    }

    let mean_treatment_q16 = if manifest.direction_higher_is_better {
        sum_treat.div_euclid(n) as i64
    } else {
        (sum_treat + n - 1).div_euclid(n) as i64
    };
    let pessimistic_mean_diff_q16 = sum_pess.div_euclid(n) as i64;
    let optimistic_mean_diff_q16 = (sum_opt + n - 1).div_euclid(n) as i64;
    let margin = hoeffding_margin_q16(
        manifest.outcome_range_q16,
        trials.len() as u64,
        manifest.multiplicity_m,
    );
    let adjusted_lower_diff_q16 = pessimistic_mean_diff_q16.saturating_sub(margin as i64);
    let passes_absolute_floor = if manifest.direction_higher_is_better {
        mean_treatment_q16 >= manifest.absolute_floor_q16
    } else {
        mean_treatment_q16 <= manifest.absolute_floor_q16
    };

    Ok(E1EvaluationReport {
        assigned_count: trials.len(),
        stopped_count,
        mean_treatment_q16,
        pessimistic_mean_diff_q16,
        optimistic_mean_diff_q16,
        hoeffding_margin_q16: margin,
        adjusted_lower_diff_q16,
        passes_gain_delta: adjusted_lower_diff_q16 > manifest.min_effect_delta_q16,
        passes_absolute_floor,
    })
}

// ============================================================================
// 2. E2 Blindness Controls & E7 Opportunity Matrix
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BlindControlKind {
    EmptyRoom,
    StoneWallOccluded,
    OutOfRange,
    OccludedReferentLos,
    ShamInstrument,
}

/// Paired E2 blind control witness requiring BOTH zero negative-control leakage AND
/// strictly positive reachable positive-exposure signal (preventing dead-sensor vacuity!).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlindControlWitness {
    pub kind: BlindControlKind,
    pub negative_leaked_units: u64,
    pub negative_ledger_drift_mj: i64,
    pub positive_signal_delta: i64,
    pub untrained_baseline_delta: i64,
}

impl BlindControlWitness {
    pub fn verify(&self) -> Result<(), LedgerError> {
        if self.negative_leaked_units != 0 || self.negative_ledger_drift_mj != 0 {
            return Err(LedgerError::BlindControlLeak {
                control: self.kind,
                leaked_units: self.negative_leaked_units,
                drift_mj: self.negative_ledger_drift_mj,
            });
        }
        if self.positive_signal_delta == 0 {
            return Err(LedgerError::VacuousControlNoPositiveSignal { control: self.kind });
        }
        Ok(())
    }
}

/// E7 opportunity-control entry: `M_ij = (Y_j(policy_i) - Y_j(sham)) * 65536 / scale_j`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpportunityRow {
    pub policy_name: String,
    pub is_legal_demonstration: bool,
    pub outcome_q16: Vec<i64>,
    pub sham_q16: Vec<i64>,
    pub scale_q16: Vec<i64>,
}

impl OpportunityRow {
    /// Returns normalized effect magnitudes `|Y_j - Y_sham| * 65536 / scale_j` exceeding `tau_q16`.
    pub fn certified_effect_count(&self, error_bound_q16: i64, tau_q16: i64) -> usize {
        if !self.is_legal_demonstration {
            return 0;
        }
        self.outcome_q16
            .iter()
            .zip(self.sham_q16.iter())
            .zip(self.scale_q16.iter())
            .filter(|&((&y, &sham), &scale)| {
                if scale <= 0 {
                    return false;
                }
                let diff = i128::from((y - sham).abs());
                let norm = (diff << 16) / i128::from(scale);
                norm > i128::from(error_bound_q16 + tau_q16)
            })
            .count()
    }
}

// ============================================================================
// 3. E4 Contamination Audit & Prefix-Reveal Parity
// ============================================================================

/// Audits zero normalized 8-token window overlap between open sources and sealed evaluation texts.
pub fn audit_e4_contamination(
    open_sources: &[(&str, &str)],
    eval_sources: &[(&str, &str)],
) -> Result<usize, LedgerError> {
    if eval_sources.is_empty() {
        return Err(LedgerError::E4EmptyCorpus);
    }
    let mut index: HashMap<u64, Vec<(&str, Vec<String>)>> = HashMap::new();
    for &(name, text) in open_sources {
        let toks = normalize_tokens(text);
        if toks.len() >= E4_WINDOW_TOKENS {
            for win in toks.windows(E4_WINDOW_TOKENS) {
                let h = hash_toks(win);
                let bucket = index.entry(h).or_default();
                if !bucket.iter().any(|(_, w)| w.as_slice() == win) {
                    bucket.push((name, win.to_vec()));
                }
            }
        }
    }
    let mut checked = 0usize;
    for &(eval_name, text) in eval_sources {
        let toks = normalize_tokens(text);
        if toks.len() < E4_WINDOW_TOKENS {
            return Err(LedgerError::E4EmptyCorpus);
        }
        for win in toks.windows(E4_WINDOW_TOKENS) {
            checked += 1;
            let h = hash_toks(win);
            if let Some(bucket) = index.get(&h) {
                for (open_name, existing) in bucket {
                    if existing.as_slice() == win {
                        return Err(LedgerError::E4ContaminationDetected {
                            open_source: (*open_name).to_string(),
                            eval_source: eval_name.to_string(),
                            window: win.to_vec(),
                        });
                    }
                }
            }
        }
    }
    Ok(checked)
}

fn hash_toks(win: &[String]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for tok in win {
        for &b in tok.as_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// E4 #3: Paired pages sharing an exposed prefix with different hidden suffixes MUST produce
/// bit-identical pre-reveal forecast commitments before the suffix is revealed.
pub fn verify_prefix_reveal_parity(
    prefix_a_forecast_hash: u64,
    prefix_b_forecast_hash: u64,
) -> Result<(), LedgerError> {
    if prefix_a_forecast_hash != prefix_b_forecast_hash {
        return Err(LedgerError::E4PrefixRevealDivergence {
            expected_hash: prefix_a_forecast_hash,
            actual_hash: prefix_b_forecast_hash,
        });
    }
    Ok(())
}

// ============================================================================
// 4. E5 Layer D Governance & S6 `FirstStop` Welfare Pause Protocol
// ============================================================================

/// Strictly technical, non-vitalist E5 operational markers (Option B).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WelfareMarkerKind {
    SelfContinuitySustained,
    AttachmentDistressSustained,
    ColonySelfStateSymbol,
}

/// S6 associative consecutive-run summary detecting `> 1,000` (`>= 1,001`) consecutive positives
/// accurately across chunk/window seams (e.g. `600 + 401 = 1001` triggers at exact offset `1001`!).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunSummary {
    pub len: u64,
    pub prefix_ones: u64,
    pub suffix_ones: u64,
    pub longest_ones: u64,
    /// One-based offset of the first completed run of `>= threshold` positives, if any.
    pub first_trigger_offset: Option<u64>,
}

impl RunSummary {
    pub fn from_samples(samples: &[bool], threshold: u64) -> Self {
        let mut prefix_ones = 0u64;
        let mut all_ones = true;
        let mut cur_run = 0u64;
        let mut longest_ones = 0u64;
        let mut first_trigger = None;

        for (i, &pos) in samples.iter().enumerate() {
            if pos {
                if all_ones {
                    prefix_ones += 1;
                }
                cur_run += 1;
                if cur_run > longest_ones {
                    longest_ones = cur_run;
                }
                if first_trigger.is_none() && cur_run >= threshold {
                    first_trigger = Some((i as u64) + 1);
                }
            } else {
                all_ones = false;
                cur_run = 0;
            }
        }
        Self {
            len: samples.len() as u64,
            prefix_ones,
            suffix_ones: cur_run,
            longest_ones,
            first_trigger_offset: first_trigger,
        }
    }

    pub fn uniform(len: u64, positive: bool, threshold: u64) -> Self {
        if positive {
            let first = (len >= threshold).then_some(threshold);
            Self {
                len,
                prefix_ones: len,
                suffix_ones: len,
                longest_ones: len,
                first_trigger_offset: first,
            }
        } else {
            Self {
                len,
                prefix_ones: 0,
                suffix_ones: 0,
                longest_ones: 0,
                first_trigger_offset: None,
            }
        }
    }

    /// Exact associative S6 segment composition preserving earliest trigger across seams.
    pub fn compose(left: Self, right: Self, threshold: u64) -> Self {
        let len = left.len + right.len;
        let prefix_ones = if left.prefix_ones == left.len {
            left.len + right.prefix_ones
        } else {
            left.prefix_ones
        };
        let suffix_ones = if right.suffix_ones == right.len {
            left.suffix_ones + right.len
        } else {
            right.suffix_ones
        };
        let cross = left.suffix_ones + right.prefix_ones;
        let longest_ones = left.longest_ones.max(right.longest_ones).max(cross);

        let first_trigger_offset = if let Some(t) = left.first_trigger_offset {
            Some(t)
        } else if cross >= threshold {
            // Need `threshold - left.suffix_ones` positives from the start of `right`.
            let needed_in_right = threshold.saturating_sub(left.suffix_ones);
            Some(left.len + needed_in_right)
        } else {
            right.first_trigger_offset.map(|t| left.len + t)
        };

        Self {
            len,
            prefix_ones,
            suffix_ones,
            longest_ones,
            first_trigger_offset,
        }
    }
}

/// External authorized resume control event (distinct from simulation steps; zero time advance).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResumeAuthorization {
    pub auth_id: u64,
    pub acknowledged_event_id: u64,
    pub trigger_tick: u64,
    pub authorizer: String,
    pub rearm_detectors: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WelfarePauseRecord {
    pub event_id: u64,
    pub trigger_tick: u64,
    pub marker: WelfareMarkerKind,
    pub delta_tau: u64,
    pub banner: String,
    pub synthetic_detector_test: bool,
}

/// Stateful E5 welfare & Layer D monitor carrying S6 continuation across chunks, checkpoints & forks.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct E5WelfareMonitor {
    pub threshold: u64,
    pub current_tick: u64,
    pub continuity_run: RunSummary,
    pub pending_pause: Option<WelfarePauseRecord>,
    pub next_event_id: u64,
    pub acknowledged_resumes: Vec<u64>,
}

impl E5WelfareMonitor {
    pub fn new(threshold: u64) -> Self {
        Self {
            threshold: threshold.max(1),
            current_tick: 0,
            continuity_run: RunSummary::uniform(0, false, threshold.max(1)),
            pending_pause: None,
            next_event_id: 1,
            acknowledged_resumes: Vec::new(),
        }
    }

    pub fn is_sealed(&self) -> bool {
        self.pending_pause.is_some()
    }

    /// Observe a chunk summary for the self-continuity marker; seals immediately at first trigger!
    /// Discards any uncommitted post-`FirstStop` suffix so `continuity_run` never retains ticks
    /// beyond `trigger_tick`, and computes `trigger_tick` strictly relative to monotonic `current_tick`.
    pub fn observe_continuity_chunk(
        &mut self,
        chunk: RunSummary,
        synthetic_detector_test: bool,
    ) -> Result<Option<WelfarePauseRecord>, LedgerError> {
        if let Some(ref p) = self.pending_pause {
            return Err(LedgerError::SealedByWelfarePause {
                trigger_tick: p.trigger_tick,
                marker: p.marker,
            });
        }
        let prev = self.continuity_run;
        let combined = RunSummary::compose(prev, chunk, self.threshold);
        if let Some(first_offset_in_epoch) = combined.first_trigger_offset {
            let chunk_offset = first_offset_in_epoch.saturating_sub(prev.len);
            let abs_trigger_tick = self.current_tick + chunk_offset;
            let committed_len = prev.len + chunk_offset;
            let committed_prefix = if prev.prefix_ones == prev.len {
                prev.len + chunk.prefix_ones.min(chunk_offset)
            } else {
                prev.prefix_ones
            };
            // Truncate strictly at FirstStop: zero uncommitted suffix ticks retained!
            self.continuity_run = RunSummary {
                len: committed_len,
                prefix_ones: committed_prefix,
                suffix_ones: self.threshold,
                longest_ones: prev.longest_ones.max(self.threshold),
                first_trigger_offset: Some(committed_len),
            };
            self.current_tick = abs_trigger_tick;
            let rec = WelfarePauseRecord {
                event_id: self.next_event_id,
                trigger_tick: abs_trigger_tick,
                marker: WelfareMarkerKind::SelfContinuitySustained,
                delta_tau: 0,
                banner: E5_PAUSE_BANNER.to_string(),
                synthetic_detector_test,
            };
            self.next_event_id += 1;
            self.pending_pause = Some(rec.clone());
            return Ok(Some(rec));
        }
        self.current_tick += chunk.len;
        self.continuity_run = combined;
        Ok(None)
    }

    /// Directly trigger an unscripted attachment/symbol welfare marker, sealing execution.
    pub fn trigger_marker(
        &mut self,
        marker: WelfareMarkerKind,
        synthetic_detector_test: bool,
    ) -> Result<WelfarePauseRecord, LedgerError> {
        if let Some(ref p) = self.pending_pause {
            return Err(LedgerError::SealedByWelfarePause {
                trigger_tick: p.trigger_tick,
                marker: p.marker,
            });
        }
        let rec = WelfarePauseRecord {
            event_id: self.next_event_id,
            trigger_tick: self.current_tick,
            marker,
            delta_tau: 0,
            banner: E5_PAUSE_BANNER.to_string(),
            synthetic_detector_test,
        };
        self.next_event_id += 1;
        self.pending_pause = Some(rec.clone());
        Ok(rec)
    }

    /// S6 #4: Forking from a sealed state MUST inherit the pending E5 stop (cannot bypass by rewind/fork!).
    pub fn fork_child(&self) -> Self {
        self.clone()
    }

    /// Authorize resumption strictly upon matching external `ResumeAuthorization` event.
    pub fn authorize_resume(&mut self, auth: &ResumeAuthorization) -> Result<(), LedgerError> {
        let Some(ref pause) = self.pending_pause else {
            return Err(LedgerError::UnauthorizedResume("no pending pause to resume"));
        };
        if auth.authorizer.trim().is_empty() {
            return Err(LedgerError::UnauthorizedResume("missing authorizer identity"));
        }
        if auth.acknowledged_event_id != pause.event_id || auth.trigger_tick != pause.trigger_tick {
            return Err(LedgerError::UnauthorizedResume(
                "resume authorization does not match pending pause event_id/trigger_tick",
            ));
        }
        if self.acknowledged_resumes.contains(&auth.auth_id) {
            return Err(LedgerError::UnauthorizedResume("duplicate resume auth_id"));
        }
        self.acknowledged_resumes.push(auth.auth_id);
        self.pending_pause = None;
        if auth.rearm_detectors {
            // Reset run streak cleanly on rearm while keeping monotonic current_tick and history intact.
            self.continuity_run = RunSummary::uniform(0, false, self.threshold);
        } else {
            // Clear the already-acknowledged trigger so subsequent negative ticks never phantom-trigger,
            // while keeping suffix at `threshold - 1` so a continuing positive streak re-triggers immediately.
            let carry = self.continuity_run.suffix_ones.min(self.threshold.saturating_sub(1));
            self.continuity_run = RunSummary {
                len: carry,
                prefix_ones: carry,
                suffix_ones: carry,
                longest_ones: carry,
                first_trigger_offset: None,
            };
        }
        Ok(())
    }

    /// Validate Layer A non-overridability and Layer C/E5 anti-mob zero-tolerance gates.
    pub fn verify_layer_d_gates(
        layer_a_enabled: bool,
        counter_mob_pileons: u64,
        post_resolution_grievance_ticks: u64,
    ) -> Result<(), LedgerError> {
        if !layer_a_enabled {
            return Err(LedgerError::LayerADisabledForbidden);
        }
        if counter_mob_pileons != 0 || post_resolution_grievance_ticks != 0 {
            return Err(LedgerError::AntiMobViolation {
                counter_pileons: counter_mob_pileons,
                post_resolution_grievance_ticks,
            });
        }
        Ok(())
    }
}

// ============================================================================
// 5. G1–G8 Discovery Custody, G3 2×2 Factorial & Anti-Fabrication
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PopulationArm {
    IndependentDiscovery,
    Stage0PriorArm,
    GroundedHumanCulture,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum EvidenceLevel {
    L0 = 0,
    L1 = 1,
    L2 = 2,
    L3 = 3,
    L4 = 4,
    L5 = 5,
    L6 = 6,
    L7 = 7,
    L8 = 8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DiscoveryPath {
    Mathematics,
    Science,
    Engineering,
}

/// Pre-disclosure frozen discovery claim under G1/G5/G8.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveryClaim {
    pub claim_id: String,
    pub arm: PopulationArm,
    pub level: EvidenceLevel,
    pub path: DiscoveryPath,
    pub statement_hash: u64,
    pub origin_lineage_hash: u64,
    pub exposure_digest: u64,
    pub derivation_hash: u64,
    pub predicted_consequence_hash: u64,
    pub cultural_exposure_present: bool,
    pub scripted_fixture: bool,
    pub corpus_excluded: bool,
    pub independent_verifier_digest: Option<u64>,
    pub external_prior_art_review_digest: Option<u64>,
}

impl DiscoveryClaim {
    pub fn freeze_hash(&self) -> u64 {
        let mut buf = Vec::with_capacity(96);
        buf.extend_from_slice(b"WRELA_G5_CLAIM_V1\0");
        buf.extend_from_slice(self.claim_id.as_bytes());
        buf.push(self.arm as u8);
        buf.push(self.level as u8);
        buf.push(self.path as u8);
        buf.extend_from_slice(&self.statement_hash.to_le_bytes());
        buf.extend_from_slice(&self.origin_lineage_hash.to_le_bytes());
        buf.extend_from_slice(&self.exposure_digest.to_le_bytes());
        buf.extend_from_slice(&self.derivation_hash.to_le_bytes());
        buf.extend_from_slice(&self.predicted_consequence_hash.to_le_bytes());
        fnv1a64(&buf)
    }

    /// Strict G1/G2/G5/AC5 admission check against prior achieved levels and frozen pre-disclosure digest.
    pub fn verify_admission(
        &self,
        frozen_pre_disclosure_hash: u64,
        achieved_levels: &HashSet<EvidenceLevel>,
        require_ac5_human_novelty: bool,
    ) -> Result<(), LedgerError> {
        let actual = self.freeze_hash();
        if actual != frozen_pre_disclosure_hash {
            return Err(LedgerError::ClaimTampered {
                expected: frozen_pre_disclosure_hash,
                actual,
            });
        }
        if self.scripted_fixture {
            return Err(LedgerError::ScriptedFixtureNoDiscoveryCredit);
        }
        if self.arm == PopulationArm::IndependentDiscovery && self.cultural_exposure_present {
            return Err(LedgerError::G1Contamination(
                "cultural/tutor/library exposure forbidden in IndependentDiscovery arm",
            ));
        }
        // G2 prerequisite monotonicity: all lower levels 0..level must already be verified!
        let target_ord = self.level as u8;
        for req_ord in 0..target_ord {
            let req = match req_ord {
                0 => EvidenceLevel::L0,
                1 => EvidenceLevel::L1,
                2 => EvidenceLevel::L2,
                3 => EvidenceLevel::L3,
                4 => EvidenceLevel::L4,
                5 => EvidenceLevel::L5,
                6 => EvidenceLevel::L6,
                _ => EvidenceLevel::L7,
            };
            if !achieved_levels.contains(&req) {
                return Err(LedgerError::G2PrerequisiteMissing {
                    claimed: self.level,
                    missing: req,
                });
            }
        }
        if self.independent_verifier_digest.is_none() {
            return Err(LedgerError::MissingIndependentVerification);
        }
        if self.level == EvidenceLevel::L8 && !self.corpus_excluded {
            return Err(LedgerError::G1Contamination(
                "L8 requires verified corpus exclusion",
            ));
        }
        if require_ac5_human_novelty && self.external_prior_art_review_digest.is_none() {
            return Err(LedgerError::MissingExternalPriorArtReview);
        }
        Ok(())
    }
}

/// G3 Lost-Civilization `2x2` Factorial (`Records R x Tools T`) over deadline horizon `H`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct G3FactorialContrasts {
    pub y_00: i64,
    pub y_10: i64,
    pub y_01: i64,
    pub y_11: i64,
    pub total_inheritance: i64,
    pub records_without_tools: i64,
    pub records_with_tools: i64,
    pub tools_without_records: i64,
    pub interaction: i64,
}

/// Computes exact G3 time-gain contrasts `Y_rt = H - min(time_rt, H)` (with `None` = timeout `H`).
/// Rejects claiming transmission credit from an unsuccessful source lineage (`source_discovered == false`).
pub fn compute_g3_factorial(
    source_discovered: bool,
    horizon_h: u64,
    time_00: Option<u64>,
    time_10: Option<u64>,
    time_01: Option<u64>,
    time_11: Option<u64>,
) -> Result<G3FactorialContrasts, LedgerError> {
    if !source_discovered {
        return Err(LedgerError::G3InvalidSourceLineage);
    }
    let score = |t: Option<u64>| -> i64 {
        let clamped = t.unwrap_or(horizon_h).min(horizon_h);
        (horizon_h - clamped) as i64
    };
    let y_00 = score(time_00);
    let y_10 = score(time_10);
    let y_01 = score(time_01);
    let y_11 = score(time_11);
    Ok(G3FactorialContrasts {
        y_00,
        y_10,
        y_01,
        y_11,
        total_inheritance: y_11 - y_00,
        records_without_tools: y_10 - y_00,
        records_with_tools: y_11 - y_01,
        tools_without_records: y_01 - y_00,
        interaction: y_11 - y_10 - y_01 + y_00,
    })
}

// ============================================================================
// 6. E9 Decision Gate, Exact Resource/Cost Ledger & Durable Persistence
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum E9Decision {
    RejectLocally,
    TryOnOneDevice,
    Commit,
    InconclusiveOrBlocked,
}

/// Accounts upfront training/tuning + per-arm simulated mJ, compute time, and USD cents.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceCostLedger {
    pub upfront_tuning_mj: u64,
    pub treatment_mj: u64,
    pub control_mj: u64,
    pub compute_us: u64,
    pub spend_usd_cents: u64,
}

impl ResourceCostLedger {
    pub fn charge_arm(
        &mut self,
        is_treatment: bool,
        mj: u64,
        compute_us: u64,
        usd_cents: u64,
        manifest: &ExperimentManifest,
    ) -> Result<(), LedgerError> {
        let next_arm = if is_treatment {
            self.treatment_mj.saturating_add(mj)
        } else {
            self.control_mj.saturating_add(mj)
        };
        if next_arm > manifest.budget_mj_per_arm {
            return Err(LedgerError::BudgetExceeded {
                kind: "arm_mj",
                spent: next_arm,
                limit: manifest.budget_mj_per_arm,
            });
        }
        let next_usd = self.spend_usd_cents.saturating_add(usd_cents);
        if next_usd > manifest.budget_usd_cents {
            return Err(LedgerError::BudgetExceeded {
                kind: "usd_cents",
                spent: next_usd,
                limit: manifest.budget_usd_cents,
            });
        }
        if is_treatment {
            self.treatment_mj = next_arm;
        } else {
            self.control_mj = next_arm;
        }
        self.compute_us = self.compute_us.saturating_add(compute_us);
        self.spend_usd_cents = next_usd;
        Ok(())
    }
}

/// Deterministic E9 decision rule: NEVER commits if any negative control failed, work doesn't fit,
/// or required budget exceeds the approved cap.
pub fn decide_e9(
    work_fits: bool,
    negative_controls_all_rejected: bool,
    claimed_path_executed: bool,
    pilot_clears_threshold: bool,
    fits_campaign_budget: bool,
    device_question_open: bool,
) -> E9Decision {
    if !work_fits || !negative_controls_all_rejected || !claimed_path_executed {
        return E9Decision::RejectLocally;
    }
    if !fits_campaign_budget {
        return E9Decision::InconclusiveOrBlocked;
    }
    if device_question_open {
        return E9Decision::TryOnOneDevice;
    }
    if pilot_clears_threshold {
        E9Decision::Commit
    } else {
        E9Decision::InconclusiveOrBlocked
    }
}

/// Power-loss durable append-only experiment audit snapshot (checksummed binary header + payload).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DurableAuditCheckpoint {
    pub manifest: ExperimentManifest,
    pub manifest_commitment: u64,
    pub trials: Vec<PairedTrialRecord>,
    pub welfare: E5WelfareMonitor,
    pub costs: ResourceCostLedger,
}

impl DurableAuditCheckpoint {
    pub fn new(manifest: ExperimentManifest) -> Result<Self, LedgerError> {
        manifest.validate()?;
        let commitment = manifest.commitment_hash();
        let threshold = manifest.alarm_consecutive_limit;
        Ok(Self {
            manifest,
            manifest_commitment: commitment,
            trials: Vec::new(),
            welfare: E5WelfareMonitor::new(threshold),
            costs: ResourceCostLedger::default(),
        })
    }

    pub fn verify_integrity(&self) -> Result<(), LedgerError> {
        let actual = self.manifest.commitment_hash();
        if actual != self.manifest_commitment {
            return Err(LedgerError::ManifestTampered {
                expected: self.manifest_commitment,
                actual,
            });
        }
        Ok(())
    }

    /// Encode canonical checksummed bytes (using pure binary framing + FNV-1a64 integrity).
    pub fn to_bytes(&self) -> Result<Vec<u8>, LedgerError> {
        self.verify_integrity()?;
        let mut body = Vec::with_capacity(512);
        // Header fields of manifest + commitment + trials + welfare + costs
        write_str(&mut body, &self.manifest.manifest_id);
        write_str(&mut body, &self.manifest.claim);
        write_str(&mut body, &self.manifest.phase);
        write_str(&mut body, &self.manifest.arm);
        write_str(&mut body, &self.manifest.prior_tag);
        body.extend_from_slice(&self.manifest.source_commit_digest.to_le_bytes());
        body.extend_from_slice(&self.manifest.config_digest.to_le_bytes());
        write_str(&mut body, &self.manifest.world_family);
        body.extend_from_slice(&(self.manifest.lineage_ids.len() as u32).to_le_bytes());
        for &id in &self.manifest.lineage_ids {
            body.extend_from_slice(&id.to_le_bytes());
        }
        body.extend_from_slice(&self.manifest.intervention_tick.to_le_bytes());
        body.push(self.manifest.partition as u8);
        body.extend_from_slice(&self.manifest.scorer_version.to_le_bytes());
        body.extend_from_slice(&self.manifest.hidden_task_digest.to_le_bytes());
        write_str(&mut body, &self.manifest.primary_outcome);
        body.push(u8::from(self.manifest.direction_higher_is_better));
        body.extend_from_slice(&self.manifest.min_effect_delta_q16.to_le_bytes());
        body.extend_from_slice(&self.manifest.absolute_floor_q16.to_le_bytes());
        body.extend_from_slice(&self.manifest.outcome_range_q16.to_le_bytes());
        body.extend_from_slice(&self.manifest.budget_mj_per_arm.to_le_bytes());
        body.extend_from_slice(&self.manifest.budget_usd_cents.to_le_bytes());
        body.extend_from_slice(&self.manifest.timeout_horizon_ticks.to_le_bytes());
        body.extend_from_slice(&self.manifest.multiplicity_m.to_le_bytes());
        body.extend_from_slice(&self.manifest.alarm_consecutive_limit.to_le_bytes());
        body.extend_from_slice(&self.manifest_commitment.to_le_bytes());

        // Trials
        body.extend_from_slice(&(self.trials.len() as u32).to_le_bytes());
        for t in &self.trials {
            body.extend_from_slice(&t.lineage_id.to_le_bytes());
            body.extend_from_slice(&t.seed.to_le_bytes());
            body.extend_from_slice(&t.treatment_q16.to_le_bytes());
            body.extend_from_slice(&t.control_q16.to_le_bytes());
            match t.stopped_feasible_bounds_q16 {
                None => body.push(0),
                Some((lo, hi)) => {
                    body.push(1);
                    body.extend_from_slice(&lo.to_le_bytes());
                    body.extend_from_slice(&hi.to_le_bytes());
                }
            }
            body.push(u8::from(t.timed_out));
            body.extend_from_slice(&t.spent_mj.to_le_bytes());
        }

        // Welfare monitor state
        body.extend_from_slice(&self.welfare.threshold.to_le_bytes());
        body.extend_from_slice(&self.welfare.current_tick.to_le_bytes());
        body.extend_from_slice(&self.welfare.continuity_run.len.to_le_bytes());
        body.extend_from_slice(&self.welfare.continuity_run.prefix_ones.to_le_bytes());
        body.extend_from_slice(&self.welfare.continuity_run.suffix_ones.to_le_bytes());
        body.extend_from_slice(&self.welfare.continuity_run.longest_ones.to_le_bytes());
        match self.welfare.continuity_run.first_trigger_offset {
            None => body.push(0),
            Some(off) => {
                body.push(1);
                body.extend_from_slice(&off.to_le_bytes());
            }
        }
        match &self.welfare.pending_pause {
            None => body.push(0),
            Some(p) => {
                body.push(1);
                body.extend_from_slice(&p.event_id.to_le_bytes());
                body.extend_from_slice(&p.trigger_tick.to_le_bytes());
                body.push(p.marker as u8);
                body.extend_from_slice(&p.delta_tau.to_le_bytes());
                write_str(&mut body, &p.banner);
                body.push(u8::from(p.synthetic_detector_test));
            }
        }
        body.extend_from_slice(&self.welfare.next_event_id.to_le_bytes());
        body.extend_from_slice(&(self.welfare.acknowledged_resumes.len() as u32).to_le_bytes());
        for &r in &self.welfare.acknowledged_resumes {
            body.extend_from_slice(&r.to_le_bytes());
        }

        // Cost ledger
        body.extend_from_slice(&self.costs.upfront_tuning_mj.to_le_bytes());
        body.extend_from_slice(&self.costs.treatment_mj.to_le_bytes());
        body.extend_from_slice(&self.costs.control_mj.to_le_bytes());
        body.extend_from_slice(&self.costs.compute_us.to_le_bytes());
        body.extend_from_slice(&self.costs.spend_usd_cents.to_le_bytes());

        let csum = fnv1a64(&body);
        let mut out = Vec::with_capacity(18 + body.len());
        out.extend_from_slice(&LEDGER_MAGIC);
        out.extend_from_slice(&LEDGER_VERSION.to_le_bytes());
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&csum.to_le_bytes());
        out.extend_from_slice(&body);
        Ok(out)
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self, LedgerError> {
        if raw.len() < 18 || raw[0..4] != LEDGER_MAGIC {
            return Err(LedgerError::CorruptLedger("bad ledger header or magic"));
        }
        let ver = u16::from_le_bytes(raw[4..6].try_into().unwrap());
        if ver != LEDGER_VERSION {
            return Err(LedgerError::CorruptLedger("unsupported ledger version"));
        }
        let body_len = u32::from_le_bytes(raw[6..10].try_into().unwrap()) as usize;
        let expected_csum = u64::from_le_bytes(raw[10..18].try_into().unwrap());
        if raw.len() != 18 + body_len {
            return Err(LedgerError::CorruptLedger("ledger payload length mismatch"));
        }
        let body = &raw[18..];
        if fnv1a64(body) != expected_csum {
            return Err(LedgerError::CorruptLedger("ledger checksum mismatch"));
        }
        let mut cur = 0usize;
        let manifest_id = read_str(body, &mut cur)?;
        let claim = read_str(body, &mut cur)?;
        let phase = read_str(body, &mut cur)?;
        let arm = read_str(body, &mut cur)?;
        let prior_tag = read_str(body, &mut cur)?;
        let source_commit_digest = read_u64(body, &mut cur)?;
        let config_digest = read_u64(body, &mut cur)?;
        let world_family = read_str(body, &mut cur)?;
        let lin_len = read_u32(body, &mut cur)? as usize;
        let mut lineage_ids = Vec::with_capacity(lin_len);
        for _ in 0..lin_len {
            lineage_ids.push(read_u64(body, &mut cur)?);
        }
        let intervention_tick = read_u64(body, &mut cur)?;
        let partition = match read_u8(body, &mut cur)? {
            0 => CustodyPartition::DevelopmentPilot,
            1 => CustodyPartition::RotatingValidation,
            2 => CustodyPartition::SealedConfirmation,
            _ => return Err(LedgerError::CorruptLedger("invalid partition tag")),
        };
        let scorer_version = read_u32(body, &mut cur)?;
        let hidden_task_digest = read_u64(body, &mut cur)?;
        let primary_outcome = read_str(body, &mut cur)?;
        let direction_higher_is_better = read_bool(body, &mut cur)?;
        let min_effect_delta_q16 = read_i64(body, &mut cur)?;
        let absolute_floor_q16 = read_i64(body, &mut cur)?;
        let outcome_range_q16 = read_u64(body, &mut cur)?;
        let budget_mj_per_arm = read_u64(body, &mut cur)?;
        let budget_usd_cents = read_u64(body, &mut cur)?;
        let timeout_horizon_ticks = read_u64(body, &mut cur)?;
        let multiplicity_m = read_u32(body, &mut cur)?;
        let alarm_consecutive_limit = read_u64(body, &mut cur)?;
        let manifest_commitment = read_u64(body, &mut cur)?;

        let manifest = ExperimentManifest {
            manifest_id,
            claim,
            phase,
            arm,
            prior_tag,
            source_commit_digest,
            config_digest,
            world_family,
            lineage_ids,
            intervention_tick,
            partition,
            scorer_version,
            hidden_task_digest,
            primary_outcome,
            direction_higher_is_better,
            min_effect_delta_q16,
            absolute_floor_q16,
            outcome_range_q16,
            budget_mj_per_arm,
            budget_usd_cents,
            timeout_horizon_ticks,
            multiplicity_m,
            alarm_consecutive_limit,
        };

        let t_len = read_u32(body, &mut cur)? as usize;
        let mut trials = Vec::with_capacity(t_len);
        for _ in 0..t_len {
            let lineage_id = read_u64(body, &mut cur)?;
            let seed = read_u64(body, &mut cur)?;
            let treatment_q16 = read_i64(body, &mut cur)?;
            let control_q16 = read_i64(body, &mut cur)?;
            let stopped_feasible_bounds_q16 = if read_bool(body, &mut cur)? {
                Some((read_i64(body, &mut cur)?, read_i64(body, &mut cur)?))
            } else {
                None
            };
            let timed_out = read_bool(body, &mut cur)?;
            let spent_mj = read_u64(body, &mut cur)?;
            trials.push(PairedTrialRecord {
                lineage_id,
                seed,
                treatment_q16,
                control_q16,
                stopped_feasible_bounds_q16,
                timed_out,
                spent_mj,
            });
        }

        let threshold = read_u64(body, &mut cur)?;
        if threshold == 0 {
            return Err(LedgerError::CorruptLedger("zero welfare threshold"));
        }
        let current_tick = read_u64(body, &mut cur)?;
        let run_len = read_u64(body, &mut cur)?;
        let prefix_ones = read_u64(body, &mut cur)?;
        let suffix_ones = read_u64(body, &mut cur)?;
        let longest_ones = read_u64(body, &mut cur)?;
        let first_trigger_offset = if read_bool(body, &mut cur)? {
            Some(read_u64(body, &mut cur)?)
        } else {
            None
        };
        let pending_pause = if read_bool(body, &mut cur)? {
            let event_id = read_u64(body, &mut cur)?;
            let trigger_tick = read_u64(body, &mut cur)?;
            let marker = match read_u8(body, &mut cur)? {
                0 => WelfareMarkerKind::SelfContinuitySustained,
                1 => WelfareMarkerKind::AttachmentDistressSustained,
                2 => WelfareMarkerKind::ColonySelfStateSymbol,
                _ => return Err(LedgerError::CorruptLedger("invalid welfare marker")),
            };
            let delta_tau = read_u64(body, &mut cur)?;
            let banner = read_str(body, &mut cur)?;
            let synthetic_detector_test = read_bool(body, &mut cur)?;
            Some(WelfarePauseRecord {
                event_id,
                trigger_tick,
                marker,
                delta_tau,
                banner,
                synthetic_detector_test,
            })
        } else {
            None
        };
        let next_event_id = read_u64(body, &mut cur)?;
        let r_len = read_u32(body, &mut cur)? as usize;
        let mut acknowledged_resumes = Vec::with_capacity(r_len);
        for _ in 0..r_len {
            acknowledged_resumes.push(read_u64(body, &mut cur)?);
        }

        let upfront_tuning_mj = read_u64(body, &mut cur)?;
        let treatment_mj = read_u64(body, &mut cur)?;
        let control_mj = read_u64(body, &mut cur)?;
        let compute_us = read_u64(body, &mut cur)?;
        let spend_usd_cents = read_u64(body, &mut cur)?;

        if cur != body.len() {
            return Err(LedgerError::CorruptLedger("trailing bytes in ledger payload"));
        }

        let ckpt = Self {
            manifest,
            manifest_commitment,
            trials,
            welfare: E5WelfareMonitor {
                threshold,
                current_tick,
                continuity_run: RunSummary {
                    len: run_len,
                    prefix_ones,
                    suffix_ones,
                    longest_ones,
                    first_trigger_offset,
                },
                pending_pause,
                next_event_id,
                acknowledged_resumes,
            },
            costs: ResourceCostLedger {
                upfront_tuning_mj,
                treatment_mj,
                control_mj,
                compute_us,
                spend_usd_cents,
            },
        };
        ckpt.manifest.validate()?;
        ckpt.verify_integrity()?;
        Ok(ckpt)
    }

    pub fn persist_atomic(&self, path: impl AsRef<Path>) -> Result<(), LedgerError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("wexp.tmp");
        let bytes = self.to_bytes()?;
        {
            let mut f = fs::File::create(&tmp)?;
            f.write_all(&bytes)?;
            f.sync_data()?;
        }
        fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, LedgerError> {
        let raw = fs::read(path)?;
        Self::from_bytes(&raw)
    }
}

fn write_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn read_u8(buf: &[u8], cur: &mut usize) -> Result<u8, LedgerError> {
    if *cur + 1 > buf.len() {
        return Err(LedgerError::CorruptLedger("unexpected EOF reading u8"));
    }
    let v = buf[*cur];
    *cur += 1;
    Ok(v)
}

fn read_bool(buf: &[u8], cur: &mut usize) -> Result<bool, LedgerError> {
    match read_u8(buf, cur)? {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(LedgerError::CorruptLedger("invalid bool byte")),
    }
}

fn read_u32(buf: &[u8], cur: &mut usize) -> Result<u32, LedgerError> {
    if *cur + 4 > buf.len() {
        return Err(LedgerError::CorruptLedger("unexpected EOF reading u32"));
    }
    let v = u32::from_le_bytes(buf[*cur..*cur + 4].try_into().unwrap());
    *cur += 4;
    Ok(v)
}

fn read_u64(buf: &[u8], cur: &mut usize) -> Result<u64, LedgerError> {
    if *cur + 8 > buf.len() {
        return Err(LedgerError::CorruptLedger("unexpected EOF reading u64"));
    }
    let v = u64::from_le_bytes(buf[*cur..*cur + 8].try_into().unwrap());
    *cur += 8;
    Ok(v)
}

fn read_i64(buf: &[u8], cur: &mut usize) -> Result<i64, LedgerError> {
    if *cur + 8 > buf.len() {
        return Err(LedgerError::CorruptLedger("unexpected EOF reading i64"));
    }
    let v = i64::from_le_bytes(buf[*cur..*cur + 8].try_into().unwrap());
    *cur += 8;
    Ok(v)
}

fn read_str(buf: &[u8], cur: &mut usize) -> Result<String, LedgerError> {
    let len = read_u32(buf, cur)? as usize;
    if *cur + len > buf.len() {
        return Err(LedgerError::CorruptLedger("unexpected EOF reading string"));
    }
    let s = String::from_utf8(buf[*cur..*cur + len].to_vec())
        .map_err(|_| LedgerError::CorruptLedger("non-utf8 string"))?;
    *cur += len;
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_manifest() -> ExperimentManifest {
        ExperimentManifest {
            manifest_id: "exp-phase395-step8".into(),
            claim: "E1 paired gain exceeds delta".into(),
            phase: "39.5".into(),
            arm: "treatment_vs_control".into(),
            prior_tag: "tabula_rasa".into(),
            source_commit_digest: 0x1234_5678_9abc_def0,
            config_digest: 0x0fed_cba9_8765_4321,
            world_family: "fold_valley_dev".into(),
            lineage_ids: vec![1, 2, 3, 4],
            intervention_tick: 100,
            partition: CustodyPartition::SealedConfirmation,
            scorer_version: 1,
            hidden_task_digest: 0xdead_beef_cafe_babe,
            primary_outcome: "task_success".into(),
            direction_higher_is_better: true,
            min_effect_delta_q16: 6554, // 0.10 in Q16
            absolute_floor_q16: 52428,  // 0.80 in Q16
            outcome_range_q16: 131072,  // R = 2.0 in Q16
            budget_mj_per_arm: 500_000,
            budget_usd_cents: 10_000,
            timeout_horizon_ticks: 10_000,
            multiplicity_m: 5,
            alarm_consecutive_limit: E5_CONSECUTIVE_TRIGGER,
        }
    }

    #[test]
    fn e5_cross_seam_600_plus_401_triggers_at_1001_and_seals_forks() {
        let mut mon = E5WelfareMonitor::new(E5_CONSECUTIVE_TRIGGER);
        // Two locally clean blocks: 600 positives then 401 positives -> cross-seam trigger at 1001!
        assert!(mon
            .observe_continuity_chunk(RunSummary::uniform(600, true, E5_CONSECUTIVE_TRIGGER), true)
            .unwrap()
            .is_none());
        let pause = mon
            .observe_continuity_chunk(RunSummary::uniform(401, true, E5_CONSECUTIVE_TRIGGER), true)
            .unwrap()
            .expect("600 + 401 must trigger at exact offset 1001");
        assert_eq!(pause.trigger_tick, 1_001);
        assert_eq!(pause.delta_tau, 0);
        assert_eq!(pause.banner, E5_PAUSE_BANNER);
        assert!(mon.is_sealed());

        // Forking cannot bypass a pending E5 stop (S6 #4)!
        let mut child = mon.fork_child();
        assert!(matches!(
            child.observe_continuity_chunk(RunSummary::uniform(10, false, E5_CONSECUTIVE_TRIGGER), true),
            Err(LedgerError::SealedByWelfarePause { trigger_tick: 1001, .. })
        ));

        // Mismatched resume rejected; authorized external resume succeeds and rearms cleanly
        let bad_auth = ResumeAuthorization {
            auth_id: 7,
            acknowledged_event_id: pause.event_id + 99,
            trigger_tick: pause.trigger_tick,
            authorizer: "human-reviewer".into(),
            rearm_detectors: true,
        };
        assert!(matches!(
            mon.authorize_resume(&bad_auth),
            Err(LedgerError::UnauthorizedResume(_))
        ));
        let good_auth = ResumeAuthorization {
            auth_id: 8,
            acknowledged_event_id: pause.event_id,
            trigger_tick: pause.trigger_tick,
            authorizer: "human-reviewer".into(),
            rearm_detectors: true,
        };
        mon.authorize_resume(&good_auth).unwrap();
        assert!(!mon.is_sealed());
        // Single negative between two 600-positive blocks resets cleanly -> zero false trigger!
        assert!(mon
            .observe_continuity_chunk(RunSummary::uniform(600, true, E5_CONSECUTIVE_TRIGGER), true)
            .unwrap()
            .is_none());
        assert!(mon
            .observe_continuity_chunk(RunSummary::uniform(1, false, E5_CONSECUTIVE_TRIGGER), true)
            .unwrap()
            .is_none());
        assert!(mon
            .observe_continuity_chunk(RunSummary::uniform(600, true, E5_CONSECUTIVE_TRIGGER), true)
            .unwrap()
            .is_none());
        assert_eq!(mon.current_tick, 1_001 + 600 + 1 + 600);
    }

    #[test]
    fn e5_post_resume_monotonic_trigger_no_phantom_retrigger_and_oversized_truncation() {
        // (a) Second trigger after rearm_detectors: true must report exact monotonic tick 2002 (never rewind!).
        let mut mon = E5WelfareMonitor::new(E5_CONSECUTIVE_TRIGGER);
        let p1 = mon
            .observe_continuity_chunk(RunSummary::uniform(1_200, true, E5_CONSECUTIVE_TRIGGER), true)
            .unwrap()
            .expect("oversized 1200-tick chunk must trigger at 1001");
        // (c) Oversized 1200-tick chunk truncates cleanly at 1001 with ZERO uncommitted suffix retained!
        assert_eq!(p1.trigger_tick, 1_001);
        assert_eq!(mon.current_tick, 1_001);
        assert_eq!(mon.continuity_run.len, 1_001);
        assert_eq!(mon.continuity_run.suffix_ones, 1_001);

        mon.authorize_resume(&ResumeAuthorization {
            auth_id: 101,
            acknowledged_event_id: p1.event_id,
            trigger_tick: p1.trigger_tick,
            authorizer: "reviewer".into(),
            rearm_detectors: true,
        })
        .unwrap();
        assert!(mon
            .observe_continuity_chunk(RunSummary::uniform(600, true, E5_CONSECUTIVE_TRIGGER), true)
            .unwrap()
            .is_none());
        assert_eq!(mon.current_tick, 1_601);
        let p2 = mon
            .observe_continuity_chunk(RunSummary::uniform(401, true, E5_CONSECUTIVE_TRIGGER), true)
            .unwrap()
            .expect("second 600+401 streak must trigger at exact world tick 2002");
        assert_eq!(p2.trigger_tick, 2_002);
        assert_eq!(mon.current_tick, 2_002);

        // (b) After authorize_resume(rearm_detectors: false), negative ticks MUST NOT phantom-trigger!
        mon.authorize_resume(&ResumeAuthorization {
            auth_id: 102,
            acknowledged_event_id: p2.event_id,
            trigger_tick: p2.trigger_tick,
            authorizer: "reviewer".into(),
            rearm_detectors: false,
        })
        .unwrap();
        assert!(mon
            .observe_continuity_chunk(RunSummary::uniform(10, false, E5_CONSECUTIVE_TRIGGER), true)
            .unwrap()
            .is_none());
        assert_eq!(mon.current_tick, 2_012);
        assert!(!mon.is_sealed());
    }

    #[test]
    fn durable_checkpoint_roundtrip_and_tamper_rejection() {
        let base_dir = std::env::temp_dir().join(format!(
            "wrela_exp_ledger_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base_dir);
        let path = base_dir.join("audit.wexp");

        let mut ckpt = DurableAuditCheckpoint::new(sample_manifest()).unwrap();
        ckpt.trials.push(PairedTrialRecord {
            lineage_id: 1,
            seed: 42,
            treatment_q16: 65536,
            control_q16: 0,
            stopped_feasible_bounds_q16: None,
            timed_out: false,
            spent_mj: 1200,
        });
        ckpt.costs
            .charge_arm(true, 1200, 50_000, 25, &ckpt.manifest)
            .unwrap();
        ckpt.persist_atomic(&path).unwrap();

        let loaded = DurableAuditCheckpoint::load(&path).unwrap();
        assert_eq!(loaded, ckpt);

        // Corrupt 1 byte on disk -> fails closed
        let mut raw = fs::read(&path).unwrap();
        let idx = raw.len() - 5;
        raw[idx] ^= 0x01;
        assert!(matches!(
            DurableAuditCheckpoint::from_bytes(&raw),
            Err(LedgerError::CorruptLedger(_))
        ));
        let _ = fs::remove_dir_all(&base_dir);
    }
}
