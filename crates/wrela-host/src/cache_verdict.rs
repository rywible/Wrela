//! Generic, world-agnostic fail-closed host cache-key soundness verdicts.
//!
//! Refines Lean's `WrelaVerify.NecessaryDistinction` (`ObsEquiv A H B`):
//! - Equivalence is ALWAYS relative to an explicit `(action_set, horizon_ticks, budget_mj)` scope.
//! - Host cache admission (`HostCacheKeyPolicy::admit_from_verdict`) is strictly 3-valued and
//!   **fails closed** on BOTH concrete `Separated` witnesses AND incomplete-search `Unknown`
//!   verdicts (`CacheRejection::UnknownMustFailClosed`).
//! - Monotone reuse (`AdmittedCacheKey::check_reuse`): a proof for scope `S1` remains valid only
//!   for narrower/equal scopes `S2 <= S1`. Widening the permitted action set, horizon, or energy
//!   budget IMMEDIATELY invalidates the cached key (`CacheRejection::ScopeWidenedMustInvalidate`).

/// Bitmask of permitted experiment / intervention action classes (world-agnostic).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PermittedActionSet(u64);

impl PermittedActionSet {
    /// Passive observation only (no physical actuation / intervention).
    pub const PASSIVE_ONLY: Self = Self(1 << 0);
    /// Passive observation plus reversible physical actuation.
    pub const PASSIVE_WITH_ACTUATION: Self = Self((1 << 0) | (1 << 1));
    /// Passive observation, reversible actuation, and full spatial/upstream probing.
    pub const FULL_INTERVENTION: Self = Self((1 << 0) | (1 << 1) | (1 << 2));

    #[inline]
    pub const fn from_bits(bits: u64) -> Self {
        Self(bits)
    }

    #[inline]
    pub const fn bits(self) -> u64 {
        self.0
    }

    /// True iff every action class permitted in `self` is also permitted in `wider`.
    #[inline]
    pub const fn is_subset_of(self, wider: Self) -> bool {
        (self.0 & !wider.0) == 0
    }

    /// Union of two permitted action sets.
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// Explicit bounded experiment scope `(A, H, B)` for observational equivalence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EquivalenceScope {
    pub action_set: PermittedActionSet,
    pub horizon_ticks: u32,
    pub budget_mj: u32,
}

impl EquivalenceScope {
    #[inline]
    pub const fn new(action_set: PermittedActionSet, horizon_ticks: u32, budget_mj: u32) -> Self {
        Self {
            action_set,
            horizon_ticks,
            budget_mj,
        }
    }

    /// Returns `true` iff a proof established for `self` soundly covers `requested`
    /// (`requested.action_set ⊆ self.action_set`, `requested.horizon <= self.horizon`,
    /// `requested.budget <= self.budget`).
    #[inline]
    pub const fn covers(self, requested: Self) -> bool {
        requested.action_set.is_subset_of(self.action_set)
            && requested.horizon_ticks <= self.horizon_ticks
            && requested.budget_mj <= self.budget_mj
    }
}

/// Positive certificate establishing observational equivalence across a bounded scope.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundedEquivalenceProof {
    pub merged_key: u64,
    pub scope: EquivalenceScope,
    pub justification: &'static str,
}

/// Concrete counterexample witnessing divergence of two states merged under `merged_key`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeparatingWitnessSummary {
    pub merged_key: u64,
    pub scope: EquivalenceScope,
    pub divergence_tick: u32,
    pub action_count: usize,
    pub digest_a: u64,
    pub digest_b: u64,
}

/// Strictly 3-valued equivalence verdict (`ProvenEquivalent` | `Separated` | `Unknown`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EquivalenceVerdict {
    ProvenEquivalent(BoundedEquivalenceProof),
    Separated(SeparatingWitnessSummary),
    Unknown {
        scope: EquivalenceScope,
        merged_key: u64,
        searched_paths: usize,
        max_search_steps: usize,
    },
}

/// Fail-closed host cache-key rejection reasons.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CacheRejection {
    Separated(SeparatingWitnessSummary),
    UnknownMustFailClosed {
        scope: EquivalenceScope,
        merged_key: u64,
        searched_paths: usize,
        max_search_steps: usize,
    },
    ScopeWidenedMustInvalidate {
        merged_key: u64,
        proved: EquivalenceScope,
        requested: EquivalenceScope,
    },
}

/// Host cache key admitted ONLY by a sound `BoundedEquivalenceProof`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdmittedCacheKey {
    proof: BoundedEquivalenceProof,
}

impl AdmittedCacheKey {
    #[inline]
    pub fn merged_key(&self) -> u64 {
        self.proof.merged_key
    }

    #[inline]
    pub fn scope(&self) -> EquivalenceScope {
        self.proof.scope
    }

    #[inline]
    pub fn proof(&self) -> &BoundedEquivalenceProof {
        &self.proof
    }

    /// Enforce monotone scope soundness before reusing a cached key under `requested`.
    /// Any widening of action set, horizon, or budget fails closed.
    pub fn check_reuse(&self, requested: EquivalenceScope) -> Result<(), CacheRejection> {
        if self.proof.scope.covers(requested) {
            Ok(())
        } else {
            Err(CacheRejection::ScopeWidenedMustInvalidate {
                merged_key: self.proof.merged_key,
                proved: self.proof.scope,
                requested,
            })
        }
    }
}

/// World-agnostic fail-closed host cache-key admission policy.
pub struct HostCacheKeyPolicy;

impl HostCacheKeyPolicy {
    /// Admit a merged cache key ONLY when `EquivalenceVerdict::ProvenEquivalent` is supplied.
    /// Both `Separated` AND `Unknown` (incomplete search) fail closed!
    pub fn admit_from_verdict(
        verdict: EquivalenceVerdict,
    ) -> Result<AdmittedCacheKey, CacheRejection> {
        match verdict {
            EquivalenceVerdict::ProvenEquivalent(proof) => Ok(AdmittedCacheKey { proof }),
            EquivalenceVerdict::Separated(witness) => Err(CacheRejection::Separated(witness)),
            EquivalenceVerdict::Unknown {
                scope,
                merged_key,
                searched_paths,
                max_search_steps,
            } => Err(CacheRejection::UnknownMustFailClosed {
                scope,
                merged_key,
                searched_paths,
                max_search_steps,
            }),
        }
    }

    /// Admit a merged cache key AND verify that its proved scope covers `requested`.
    pub fn admit_for_scope(
        verdict: EquivalenceVerdict,
        requested: EquivalenceScope,
    ) -> Result<AdmittedCacheKey, CacheRejection> {
        let admitted = Self::admit_from_verdict(verdict)?;
        admitted.check_reuse(requested)?;
        Ok(admitted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_verdict_fails_closed() {
        let scope = EquivalenceScope::new(PermittedActionSet::PASSIVE_WITH_ACTUATION, 16, 80);
        let verdict = EquivalenceVerdict::Unknown {
            scope,
            merged_key: 0xDEAD_BEEF,
            searched_paths: 4,
            max_search_steps: 12,
        };
        assert_eq!(
            HostCacheKeyPolicy::admit_from_verdict(verdict),
            Err(CacheRejection::UnknownMustFailClosed {
                scope,
                merged_key: 0xDEAD_BEEF,
                searched_paths: 4,
                max_search_steps: 12,
            })
        );
    }

    #[test]
    fn separated_witness_fails_closed() {
        let scope = EquivalenceScope::new(PermittedActionSet::PASSIVE_WITH_ACTUATION, 16, 80);
        let witness = SeparatingWitnessSummary {
            merged_key: 0xCAFE_1234,
            scope,
            divergence_tick: 6,
            action_count: 6,
            digest_a: 0x1111,
            digest_b: 0x2222,
        };
        assert_eq!(
            HostCacheKeyPolicy::admit_from_verdict(EquivalenceVerdict::Separated(witness.clone())),
            Err(CacheRejection::Separated(witness))
        );
    }

    #[test]
    fn proven_equivalent_admits_and_allows_narrowing() {
        let wide = EquivalenceScope::new(PermittedActionSet::FULL_INTERVENTION, 32, 120);
        let narrow = EquivalenceScope::new(PermittedActionSet::PASSIVE_ONLY, 16, 60);
        let proof = BoundedEquivalenceProof {
            merged_key: 0x1234_5678,
            scope: wide,
            justification: "exhaustive bounded quotient",
        };
        let admitted =
            HostCacheKeyPolicy::admit_for_scope(EquivalenceVerdict::ProvenEquivalent(proof), narrow)
                .expect("narrower scope must be covered");
        assert_eq!(admitted.merged_key(), 0x1234_5678);
        assert!(admitted.check_reuse(narrow).is_ok());
        assert!(admitted.check_reuse(wide).is_ok());
    }

    #[test]
    fn action_set_widening_invalidates_cached_key() {
        let passive = EquivalenceScope::new(PermittedActionSet::PASSIVE_ONLY, 32, 120);
        let actuated = EquivalenceScope::new(PermittedActionSet::PASSIVE_WITH_ACTUATION, 32, 120);
        let proof = BoundedEquivalenceProof {
            merged_key: 0xABCD_0001,
            scope: passive,
            justification: "shuttered passive equivalence",
        };
        let admitted =
            HostCacheKeyPolicy::admit_from_verdict(EquivalenceVerdict::ProvenEquivalent(proof))
                .unwrap();
        assert_eq!(
            admitted.check_reuse(actuated),
            Err(CacheRejection::ScopeWidenedMustInvalidate {
                merged_key: 0xABCD_0001,
                proved: passive,
                requested: actuated,
            })
        );
    }

    #[test]
    fn horizon_or_budget_widening_invalidates_cached_key() {
        let base = EquivalenceScope::new(PermittedActionSet::PASSIVE_WITH_ACTUATION, 16, 40);
        let proof = BoundedEquivalenceProof {
            merged_key: 0xABCD_0002,
            scope: base,
            justification: "bounded horizon/budget proof",
        };
        let admitted =
            HostCacheKeyPolicy::admit_from_verdict(EquivalenceVerdict::ProvenEquivalent(proof))
                .unwrap();
        let longer = EquivalenceScope::new(PermittedActionSet::PASSIVE_WITH_ACTUATION, 32, 40);
        let richer = EquivalenceScope::new(PermittedActionSet::PASSIVE_WITH_ACTUATION, 16, 80);
        assert!(matches!(
            admitted.check_reuse(longer),
            Err(CacheRejection::ScopeWidenedMustInvalidate { .. })
        ));
        assert!(matches!(
            admitted.check_reuse(richer),
            Err(CacheRejection::ScopeWidenedMustInvalidate { .. })
        ));
    }
}
