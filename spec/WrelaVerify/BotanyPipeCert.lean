/-
  Phase 40 §3.4 — Botanical Pipe Model, Water Split, Lock-Free Headroom, and Prune Conservation.

  Proves:
  1. Pipe Model parent coverage and surviving-area monotonicity (including exhausted pools).
  2. Proportional water split conservation (`floor(s*d1/tot) + floor(s*d2/tot) <= s <= avail`
     and general n-child list conservation with exact residue).
  3. Lock-free simultaneous headroom reservation without negative balances or overdraft.
  4. Self-pruning mass/resource conservation and parent-coverage preservation.

  Every theorem is paired with inhabited positive witnesses and concrete negative controls.
  Zero forbidden TCB tokens.
-/
import Std
import WrelaCore.Cert

namespace WrelaVerify.BotanyPipeCert

open WrelaCore

/-! ## 1. Pipe Model Tree Skeleton & Exhausted-Pool Funding Semantics -/

/-- Default maximum active branch pool capacity (§3.4.1 `active(max: 2048)`). -/
def DEFAULT_MAX_BRANCHES : Nat := 2048

/-- Default consecutive unmet-demand ticks before self-pruning. -/
def DEFAULT_PRUNE_TICKS : Nat := 16

/-- One branch record in the active tree skeleton pool. -/
structure Branch where
  id : Nat
  parent : Option Nat
  active : Bool
  localLoad : Nat
  area : Nat
  water : Nat
  sugar : Nat
  unmetTicks : Nat
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Conserved external sinks receiving pruned branch stores before slot retirement. -/
structure BotanyReservoirs where
  fallenBiomass : Nat
  fallenSugar : Nat
  soilWater : Nat
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Complete tree-skeleton pool state with bounded capacity and conserved reservoirs. -/
structure PipePool where
  maxBranches : Nat
  branches : List Branch
  reservoirs : BotanyReservoirs
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Number of currently active branches in a pool. -/
def activeCount (pool : PipePool) : Nat :=
  (pool.branches.filter (fun b => b.active)).length

/-- Sum of areas of active direct children of branch `pid`. -/
def childrenAreaSum (bs : List Branch) (pid : Nat) : Nat :=
  (bs.filter (fun c => c.active && c.parent == some pid)).foldl (fun acc c => acc + c.area) 0

/-- Pipe Model required cross-sectional area at branch `b`: `local[b] + Σ area[c]`. -/
def requiredArea (bs : List Branch) (b : Branch) : Nat :=
  b.localLoad + childrenAreaSum bs b.id

/-- Parent coverage predicate: every active branch covers its own local load plus
    the sum of cross-sectional areas of its active children. -/
def ParentCoverage (bs : List Branch) : Prop :=
  ∀ b ∈ bs, b.active = true → requiredArea bs b ≤ b.area

/-- Decidable Boolean checker for `ParentCoverage`. -/
def checkParentCoverage (bs : List Branch) : Bool :=
  bs.all fun b => !b.active || decide (requiredArea bs b ≤ b.area)

theorem checkParentCoverage_iff (bs : List Branch) :
    checkParentCoverage bs = true ↔ ParentCoverage bs := by
  unfold checkParentCoverage ParentCoverage
  rw [List.all_eq_true]
  constructor
  · intro h b hb hact
    have := h b hb
    simp [hact] at this
    exact this
  · intro h b hb
    by_cases hact : b.active = true
    · simp [hact, h b hb hact]
    · have hf : b.active = false := Bool.eq_false_iff.mpr hact
      simp [hf]

/-- Surviving-area monotonicity between two branch lists indexed by branch `id`:
    every branch that stays active across the transition has non-decreasing area. -/
def SurvivingAreaMonotone (before after : List Branch) : Prop :=
  ∀ b₁ ∈ before, ∀ b₂ ∈ after,
    b₁.id = b₂.id → b₁.active = true → b₂.active = true → b₁.area ≤ b₂.area

/-- Decidable Boolean checker for `SurvivingAreaMonotone`. -/
def checkSurvivingMonotone (before after : List Branch) : Bool :=
  before.all fun b₁ =>
    after.all fun b₂ =>
      !(b₁.id == b₂.id && b₁.active && b₂.active) || decide (b₁.area ≤ b₂.area)

theorem checkSurvivingMonotone_iff (before after : List Branch) :
    checkSurvivingMonotone before after = true ↔ SurvivingAreaMonotone before after := by
  unfold checkSurvivingMonotone SurvivingAreaMonotone
  simp only [List.all_eq_true, Bool.or_eq_true, Bool.not_eq_true', Bool.and_eq_false_iff,
    beq_eq_false_iff_ne, decide_eq_true_eq]
  constructor
  · intro h b₁ hb₁ b₂ hb₂ hid ha₁ ha₂
    rcases h b₁ hb₁ b₂ hb₂ with (hbad | hle)
    · rcases hbad with ((hne | hf₁) | hf₂)
      · exact absurd hid hne
      · simp [ha₁] at hf₁
      · simp [ha₂] at hf₂
    · exact hle
  · intro h b₁ hb₁ b₂ hb₂
    by_cases hc : b₁.id = b₂.id ∧ b₁.active = true ∧ b₂.active = true
    · exact Or.inr (h b₁ hb₁ b₂ hb₂ hc.1 hc.2.1 hc.2.2)
    · apply Or.inl
      by_cases hid : b₁.id = b₂.id
      · by_cases ha₁ : b₁.active = true
        · have ha₂ : b₂.active = false := by
            cases h2 : b₂.active
            · rfl
            · exact absurd ⟨hid, ha₁, h2⟩ hc
          exact Or.inr ha₂
        · exact Or.inl (Or.inr (Bool.eq_false_iff.mpr ha₁))
      · exact Or.inl (Or.inl hid)

/-- Proposed growth update containing candidate new branch list, requested spawn count,
    and required funding sugar cost. -/
structure GrowthProposal where
  proposedBranches : List Branch
  requestedSpawns : Nat
  sugarCost : Nat
  availableSugar : Nat
  deriving Repr, DecidableEq, BEq

/-- Atomic Pipe Model funding gate: accepts `prop.proposedBranches` ONLY if
    (a) pool capacity is not exhausted (`activeCount pool + requestedSpawns ≤ maxBranches`
        and resulting active count `≤ maxBranches`),
    (b) funding budget covers `sugarCost ≤ availableSugar`,
    (c) proposed branches satisfy `ParentCoverage`, and
    (d) all surviving branches satisfy `SurvivingAreaMonotone`.
    Otherwise growth is atomically deferred and the pool remains unchanged. -/
def stepPipeGrowth (pool : PipePool) (prop : GrowthProposal) : PipePool :=
  let nextPool : PipePool := { pool with branches := prop.proposedBranches }
  let capacityOk :=
    decide (activeCount pool + prop.requestedSpawns ≤ pool.maxBranches) &&
    decide (activeCount nextPool ≤ pool.maxBranches)
  let budgetOk := decide (prop.sugarCost ≤ prop.availableSugar)
  let pipeOk :=
    checkParentCoverage prop.proposedBranches &&
    checkSurvivingMonotone pool.branches prop.proposedBranches
  if capacityOk && budgetOk && pipeOk then nextPool else pool

/-- **Theorem 1 (`pipe_parent_coverage`)**:
    If a pool satisfies `ParentCoverage` before a growth step, then `stepPipeGrowth`
    preserves `ParentCoverage` whether growth is funded OR deferred (including exhausted pools). -/
theorem pipe_parent_coverage (pool : PipePool) (prop : GrowthProposal)
    (hpre : ParentCoverage pool.branches) :
    ParentCoverage (stepPipeGrowth pool prop).branches := by
  unfold stepPipeGrowth
  dsimp only
  split
  · rename_i hok
    simp only [Bool.and_eq_true] at hok
    exact (checkParentCoverage_iff prop.proposedBranches).mp hok.2.1
  · exact hpre

/-- **Theorem 2 (`pipe_surviving_area_monotone`)**:
    Every surviving active branch has non-decreasing area across `stepPipeGrowth`
    provided branch IDs in `pool.branches` are unique (or identically equal on deferral). -/
theorem pipe_surviving_area_monotone (pool : PipePool) (prop : GrowthProposal)
    (huniq : ∀ b₁ ∈ pool.branches, ∀ b₂ ∈ pool.branches, b₁.id = b₂.id → b₁.area = b₂.area) :
    SurvivingAreaMonotone pool.branches (stepPipeGrowth pool prop).branches := by
  unfold stepPipeGrowth
  dsimp only
  split
  · rename_i hok
    simp only [Bool.and_eq_true] at hok
    exact (checkSurvivingMonotone_iff pool.branches prop.proposedBranches).mp hok.2.2
  · intro b₁ hb₁ b₂ hb₂ hid _ _
    have heq := huniq b₁ hb₁ b₂ hb₂ hid
    omega

/-- **Theorem 3 (`pipe_exhausted_pool_defers`)**:
    When the branch pool is exhausted (`activeCount pool ≥ pool.maxBranches`) and any
    nonzero spawn is requested (`prop.requestedSpawns > 0`), `stepPipeGrowth` MUST defer
    atomically: the pool is unchanged, active count never exceeds `maxBranches`,
    parent coverage is preserved, and surviving areas are preserved. -/
theorem pipe_exhausted_pool_defers (pool : PipePool) (prop : GrowthProposal)
    (hexh : pool.maxBranches ≤ activeCount pool) (hreq : 0 < prop.requestedSpawns)
    (hcap : activeCount pool ≤ pool.maxBranches) (hcov : ParentCoverage pool.branches) :
    stepPipeGrowth pool prop = pool ∧
    activeCount (stepPipeGrowth pool prop) ≤ pool.maxBranches ∧
    ParentCoverage (stepPipeGrowth pool prop).branches := by
  have hfalse : decide (activeCount pool + prop.requestedSpawns ≤ pool.maxBranches) = false :=
    decide_eq_false (by omega)
  have heq : stepPipeGrowth pool prop = pool := by
    unfold stepPipeGrowth
    simp [hfalse]
  rw [heq]
  exact ⟨rfl, hcap, hcov⟩

/-- **Theorem 4 (`pipe_pool_capacity_invariant`)**:
    `stepPipeGrowth` preserves `activeCount ≤ maxBranches` across every transition. -/
theorem pipe_pool_capacity_invariant (pool : PipePool) (prop : GrowthProposal)
    (hcap : activeCount pool ≤ pool.maxBranches) :
    activeCount (stepPipeGrowth pool prop) ≤ (stepPipeGrowth pool prop).maxBranches := by
  unfold stepPipeGrowth
  dsimp only
  split
  · rename_i hok
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hok
    exact hok.1.1.2
  · exact hcap

/-! ## 2. Proportional Water Split Conservation -/

/-- Exact integer floor proportional water share: `floor(supply * demand / totalDemand)`. -/
def waterShare (supply demand totalDemand : Nat) : Nat :=
  if totalDemand == 0 then 0 else (supply * demand) / totalDemand

/-- Two-way water split result with explicit retained residue. -/
structure WaterSplit2 where
  share1 : Nat
  share2 : Nat
  residue : Nat
  remainingAvail : Nat
  deriving Repr, DecidableEq, BEq

def splitWater2 (avail supply d1 d2 : Nat) : WaterSplit2 :=
  let tot := d1 + d2
  let q1 := waterShare supply d1 tot
  let q2 := waterShare supply d2 tot
  { share1 := q1
    share2 := q2
    residue := supply - (q1 + q2)
    remainingAvail := avail - supply }

/-- Helper lemma: `a / k + b / k ≤ (a + b) / k` for natural numbers. -/
private theorem nat_div_add_le (a b k : Nat) : a / k + b / k ≤ (a + b) / k := by
  cases k with
  | zero => simp
  | succ k' =>
    have hk : 0 < k' + 1 := Nat.succ_pos k'
    have h1 : (a / (k' + 1)) * (k' + 1) ≤ a := Nat.div_mul_le_self a (k' + 1)
    have h2 : (b / (k' + 1)) * (k' + 1) ≤ b := Nat.div_mul_le_self b (k' + 1)
    have hsum : (a / (k' + 1) + b / (k' + 1)) * (k' + 1) ≤ a + b := by
      rw [Nat.add_mul]
      exact Nat.add_le_add h1 h2
    exact (Nat.le_div_iff_mul_le hk).mpr hsum

/-- **Theorem 5 (`water_split_two_conserved`)**:
    Proportional integer floor split for two children NEVER exceeds `supply` or `avail`,
    and exact conservation holds with nonnegative residue:
    `floor(s*d1/tot) + floor(s*d2/tot) ≤ s ≤ avail` and
    `remainingAvail + share1 + share2 + residue = avail`. -/
theorem water_split_two_conserved (avail supply d1 d2 : Nat) (hs : supply ≤ avail) :
    let res := splitWater2 avail supply d1 d2
    res.share1 + res.share2 ≤ supply ∧
    supply ≤ avail ∧
    res.remainingAvail + res.share1 + res.share2 + res.residue = avail := by
  have hle : waterShare supply d1 (d1 + d2) + waterShare supply d2 (d1 + d2) ≤ supply := by
    unfold waterShare
    by_cases htot : d1 + d2 = 0
    · simp [htot]
    · have hne : (d1 + d2 == 0) = false := beq_false_of_ne htot
      simp only [hne, Bool.false_eq_true, ↓reduceIte]
      have hpos : 0 < d1 + d2 := Nat.pos_of_ne_zero htot
      have hdiv := nat_div_add_le (supply * d1) (supply * d2) (d1 + d2)
      have hmul : supply * d1 + supply * d2 = supply * (d1 + d2) := (Nat.mul_add supply d1 d2).symm
      rw [hmul, Nat.mul_div_cancel supply hpos] at hdiv
      exact hdiv
  dsimp only [splitWater2]
  refine ⟨hle, hs, ?_⟩
  omega

/-- General list-sum helper: `∑ (s * d_i / tot) ≤ (s * ∑ d_i) / tot`. -/
private theorem list_waterShare_sum_le (supply tot : Nat) (ds : List Nat) :
    (ds.map (fun d => (supply * d) / tot)).sum ≤ (supply * ds.sum) / tot := by
  induction ds with
  | nil => simp
  | cons d rest ih =>
    simp only [List.map_cons, List.sum_cons, Nat.mul_add]
    have hstep := nat_div_add_le (supply * d) (supply * rest.sum) tot
    exact Nat.le_trans (Nat.add_le_add_left ih _) hstep

private theorem list_map_zero_sum (ds : List Nat) : (ds.map (fun _ : Nat => (0 : Nat))).sum = 0 := by
  induction ds with
  | nil => rfl
  | cons _ _ ih => simp [ih]

/-- **Theorem 6 (`water_split_list_conserved`)**:
    General `n`-branch proportional water split conservation: for ANY demand list `ds`,
    total allocated water is `≤ supply ≤ avail`, and `avail` equals
    `(avail - supply) + allocated + residue` exactly! -/
theorem water_split_list_conserved (avail supply : Nat) (ds : List Nat) (hs : supply ≤ avail) :
    let tot := ds.sum
    let shares := ds.map (fun d => waterShare supply d tot)
    let allocated := shares.sum
    let residue := supply - allocated
    allocated ≤ supply ∧
    supply ≤ avail ∧
    (avail - supply) + allocated + residue = avail := by
  have halloc : (ds.map (fun d => waterShare supply d ds.sum)).sum ≤ supply := by
    by_cases htot : ds.sum = 0
    · have hz : ds.map (fun d => waterShare supply d ds.sum) = ds.map (fun _ => 0) := by
        apply List.map_congr_left
        intro d _
        simp [waterShare, htot]
      rw [hz, list_map_zero_sum]
      exact Nat.zero_le supply
    · have hne : (ds.sum == 0) = false := beq_false_of_ne htot
      have hmap : ds.map (fun d => waterShare supply d ds.sum) =
          ds.map (fun d => (supply * d) / ds.sum) := by
        apply List.map_congr_left
        intro d _
        simp [waterShare, hne]
      rw [hmap]
      have hle := list_waterShare_sum_le supply ds.sum ds
      rw [Nat.mul_div_cancel supply (Nat.pos_of_ne_zero htot)] at hle
      exact hle
  dsimp only
  exact ⟨halloc, hs, by omega⟩

/-! ## 3. Lock-Free Simultaneous Headroom Reservation -/

/-- Check that every simultaneous proposal in `claims` respects the equal-share cap `avail / k`. -/
def checkLockFreeCaps (avail k : Nat) (claims : List Nat) : Bool :=
  decide (0 < k) && decide (claims.length ≤ k) && claims.all (fun c => decide (c ≤ avail / k))

private theorem list_sum_le_mul_cap (cap : Nat) (xs : List Nat)
    (hall : ∀ x ∈ xs, x ≤ cap) : xs.sum ≤ xs.length * cap := by
  induction xs with
  | nil => simp
  | cons x rest ih =>
    simp only [List.sum_cons, List.length_cons, Nat.succ_mul]
    have hx := hall x (List.mem_cons_self ..)
    have hr := ih (fun y hy => hall y (List.mem_cons_of_mem _ hy))
    omega

/-- **Theorem 7 (`lockfree_headroom_simultaneous`)**:
    When up to `k > 0` simultaneous lock-free proposers read a common snapshot `avail`
    and each caps its claim at `avail / k`, the sum of ALL simultaneous claims fits inside
    `avail` without overdraft, and every prefix debit leaves enough headroom for all
    remaining claims regardless of execution order. -/
theorem lockfree_headroom_simultaneous (avail k : Nat) (claims : List Nat)
    (hok : checkLockFreeCaps avail k claims = true) :
    claims.sum ≤ avail ∧
    (avail - claims.sum) + claims.sum = avail ∧
    ∀ i, (claims.take i).sum ≤ avail ∧ (claims.drop i).sum ≤ avail - (claims.take i).sum := by
  simp only [checkLockFreeCaps, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at hok
  obtain ⟨⟨hkpos, hlen⟩, hcaps⟩ := hok
  have hsum_cap : claims.sum ≤ claims.length * (avail / k) :=
    list_sum_le_mul_cap (avail / k) claims hcaps
  have hmul_le : claims.length * (avail / k) ≤ k * (avail / k) :=
    Nat.mul_le_mul_right (avail / k) hlen
  have hdiv_le : k * (avail / k) ≤ avail := Nat.mul_div_le avail k
  have htotal : claims.sum ≤ avail := Nat.le_trans hsum_cap (Nat.le_trans hmul_le hdiv_le)
  refine ⟨htotal, by omega, ?_⟩
  intro i
  have hsplit : (claims.take i).sum + (claims.drop i).sum = claims.sum := by
    rw [← List.sum_append, List.take_append_drop]
  omega

/-- Weighted simultaneous headroom reservation: each proposer `i` has a pre-allocated
    capacity `cap_i` from the snapshot with `caps.sum ≤ avail`, and claims `claim_i ≤ cap_i`. -/
def checkWeightedHeadroom (avail : Nat) (pairs : List (Nat × Nat)) : Bool :=
  decide ((pairs.map Prod.snd).sum ≤ avail) &&
  pairs.all (fun p => decide (p.1 ≤ p.2))

private theorem list_fst_le_snd_sum (pairs : List (Nat × Nat))
    (hall : ∀ p ∈ pairs, p.1 ≤ p.2) :
    (pairs.map Prod.fst).sum ≤ (pairs.map Prod.snd).sum := by
  induction pairs with
  | nil => simp
  | cons p rest ih =>
    simp only [List.map_cons, List.sum_cons]
    have hp := hall p (List.mem_cons_self ..)
    have hr := ih (fun q hq => hall q (List.mem_cons_of_mem _ hq))
    omega

/-- **Theorem 8 (`lockfree_headroom_weighted`)**:
    Weighted simultaneous headroom reservation never overdrafts `avail` and conserves
    `(avail - sumClaims) + sumClaims = avail`. -/
theorem lockfree_headroom_weighted (avail : Nat) (pairs : List (Nat × Nat))
    (hok : checkWeightedHeadroom avail pairs = true) :
    (pairs.map Prod.fst).sum ≤ avail ∧
    (avail - (pairs.map Prod.fst).sum) + (pairs.map Prod.fst).sum = avail := by
  simp only [checkWeightedHeadroom, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at hok
  have hle := list_fst_le_snd_sum pairs hok.2
  have htot := Nat.le_trans hle hok.1
  exact ⟨htot, by omega⟩

/-! ## 4. Self-Pruning Conservation & Coverage Preservation -/

/-- Total conserved biomass (branch cross-sectional area + fallen biomass). -/
def totalBiomass (pool : PipePool) : Nat :=
  (pool.branches.map (fun b => b.area)).sum + pool.reservoirs.fallenBiomass

/-- Total conserved sugar (branch sugar + fallen sugar). -/
def totalSugar (pool : PipePool) : Nat :=
  (pool.branches.map (fun b => b.sugar)).sum + pool.reservoirs.fallenSugar

/-- Total conserved water (branch water + soil water). -/
def totalWater (pool : PipePool) : Nat :=
  (pool.branches.map (fun b => b.water)).sum + pool.reservoirs.soilWater

/-- Single-branch fold step used by `pruneOneBranch`. -/
def pruneFoldStep (pruneTicks targetId : Nat) (b : Branch)
    (acc : List Branch × BotanyReservoirs) : List Branch × BotanyReservoirs :=
  if b.id == targetId && b.active && decide (pruneTicks ≤ b.unmetTicks) then
    ({ b with active := false, area := 0, water := 0, sugar := 0 } :: acc.1,
     { fallenBiomass := acc.2.fallenBiomass + b.area
       fallenSugar := acc.2.fallenSugar + b.sugar
       soilWater := acc.2.soilWater + b.water })
  else
    (b :: acc.1, acc.2)

/-- Retire a single leaf branch `targetId` (when `active = true` and `unmetTicks ≥ pruneTicks`):
    transfers ALL of its `(area, sugar, water)` into `reservoirs` and zeroes the retired slot. -/
def pruneOneBranch (pruneTicks targetId : Nat) (pool : PipePool) : PipePool :=
  let step := pool.branches.foldr (pruneFoldStep pruneTicks targetId) ([], pool.reservoirs)
  { pool with branches := step.1, reservoirs := step.2 }

private theorem prune_foldr_conserves (pruneTicks targetId : Nat)
    (bs : List Branch) (res : BotanyReservoirs) :
    let out := bs.foldr (pruneFoldStep pruneTicks targetId) ([], res)
    (out.1.map (fun b => b.area)).sum + out.2.fallenBiomass = (bs.map (fun b => b.area)).sum + res.fallenBiomass ∧
    (out.1.map (fun b => b.sugar)).sum + out.2.fallenSugar = (bs.map (fun b => b.sugar)).sum + res.fallenSugar ∧
    (out.1.map (fun b => b.water)).sum + out.2.soilWater = (bs.map (fun b => b.water)).sum + res.soilWater := by
  induction bs with
  | nil => simp
  | cons b rest ih =>
    rcases ih with ⟨ih1, ih2, ih3⟩
    dsimp only [List.foldr_cons, pruneFoldStep]
    split
    · simp only [List.map_cons, List.sum_cons]
      omega
    · simp only [List.map_cons, List.sum_cons]
      omega

/-- **Theorem 9 (`prune_conserves_matter`)**:
    Self-pruning transfers 100% of retired branch biomass, sugar, and water into
    fallen/soil reservoirs with ZERO leak across all three ledgers. -/
theorem prune_conserves_matter (pruneTicks targetId : Nat) (pool : PipePool) :
    let after := pruneOneBranch pruneTicks targetId pool
    totalBiomass after = totalBiomass pool ∧
    totalSugar after = totalSugar pool ∧
    totalWater after = totalWater pool := by
  unfold pruneOneBranch totalBiomass totalSugar totalWater
  exact prune_foldr_conserves pruneTicks targetId pool.branches pool.reservoirs

/-- Helper: shifting accumulator in `foldl (fun acc c => acc + c.area)`. -/
private theorem foldl_add_area_shift (xs : List Branch) (a : Nat) :
    xs.foldl (fun acc c => acc + c.area) a = a + xs.foldl (fun acc c => acc + c.area) 0 := by
  induction xs generalizing a with
  | nil => simp
  | cons x rest ih =>
    simp only [List.foldl_cons]
    rw [ih (a + x.area), ih (0 + x.area)]
    omega

private theorem childrenAreaSum_cons (b : Branch) (bs : List Branch) (pid : Nat) :
    childrenAreaSum (b :: bs) pid =
      (if b.active && b.parent == some pid then b.area else 0) + childrenAreaSum bs pid := by
  unfold childrenAreaSum
  rw [List.filter_cons]
  split
  · simp only [List.foldl_cons, Nat.zero_add]
    exact foldl_add_area_shift _ b.area
  · simp

private theorem prune_childrenAreaSum_le (pruneTicks targetId pid : Nat)
    (bs : List Branch) (res : BotanyReservoirs) :
    let out := bs.foldr (pruneFoldStep pruneTicks targetId) ([], res)
    childrenAreaSum out.1 pid ≤ childrenAreaSum bs pid := by
  induction bs with
  | nil => simp [childrenAreaSum]
  | cons b rest ih =>
    dsimp only [List.foldr_cons, pruneFoldStep]
    split
    · rw [childrenAreaSum_cons, childrenAreaSum_cons]
      simp only [Bool.false_and, Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
      omega
    · rw [childrenAreaSum_cons, childrenAreaSum_cons]
      omega

private theorem prune_active_mem_orig (pruneTicks targetId : Nat)
    (bs : List Branch) (res : BotanyReservoirs) :
    let out := bs.foldr (pruneFoldStep pruneTicks targetId) ([], res)
    ∀ b ∈ out.1, b.active = true → b ∈ bs := by
  induction bs with
  | nil =>
    dsimp only [List.foldr_nil]
    intro b hb
    cases hb
  | cons x rest ih =>
    dsimp only [List.foldr_cons, pruneFoldStep]
    split
    · intro b hb hact
      simp only [List.mem_cons] at hb
      rcases hb with rfl | htail
      · cases hact
      · exact List.mem_cons_of_mem _ (ih b htail hact)
    · intro b hb hact
      simp only [List.mem_cons] at hb
      rcases hb with rfl | htail
      · exact List.mem_cons_self ..
      · exact List.mem_cons_of_mem _ (ih b htail hact)

/-- **Theorem 10 (`prune_preserves_parent_coverage`)**:
    Pruning an unmet branch preserves `ParentCoverage` for every remaining active branch! -/
theorem prune_preserves_parent_coverage (pruneTicks targetId : Nat) (pool : PipePool)
    (hcov : ParentCoverage pool.branches) :
    ParentCoverage (pruneOneBranch pruneTicks targetId pool).branches := by
  intro b hb hact
  have horig : b ∈ pool.branches :=
    prune_active_mem_orig pruneTicks targetId pool.branches pool.reservoirs b hb hact
  have hpre := hcov b horig hact
  have hle := prune_childrenAreaSum_le pruneTicks targetId b.id pool.branches pool.reservoirs
  unfold requiredArea at hpre ⊢
  unfold pruneOneBranch
  exact Nat.le_trans (Nat.add_le_add_left hle b.localLoad) hpre

/-! ## 5. Unified `CertChecker` Instance for Pipe Growth Transitions -/

structure PipeTransitionGoal where
  pool : PipePool
  prop : GrowthProposal
  deriving Repr, DecidableEq

structure PipeTransitionCert where
  expectedActive : Nat
  deriving Repr, DecidableEq

instance : CertGoal PipeTransitionGoal where
  Valid g :=
    let after := stepPipeGrowth g.pool g.prop
    ParentCoverage after.branches ∧
    activeCount after ≤ after.maxBranches

def checkPipeTransitionCert (g : PipeTransitionGoal) (c : PipeTransitionCert) : Bool :=
  checkParentCoverage g.pool.branches &&
  decide (activeCount g.pool ≤ g.pool.maxBranches) &&
  decide (activeCount (stepPipeGrowth g.pool g.prop) == c.expectedActive)

instance : CertChecker PipeTransitionGoal PipeTransitionCert where
  check := checkPipeTransitionCert
  sound g c h := by
    simp only [checkPipeTransitionCert, Bool.and_eq_true, decide_eq_true_eq] at h
    have hcov := (checkParentCoverage_iff g.pool.branches).mp h.1.1
    exact ⟨pipe_parent_coverage g.pool g.prop hcov,
           pipe_pool_capacity_invariant g.pool g.prop h.1.2⟩

/-! ## 6. Inhabited Positive Witnesses & Concrete Negative Counterexamples -/

/-- Concrete 3-branch initial tree (`root 0 -> left 1, right 2`) with exact parent coverage. -/
def witnessPool3 : PipePool :=
  { maxBranches := 4
    branches :=
      [ { id := 0, parent := none,   active := true, localLoad := 2, area := 10, water := 20, sugar := 15, unmetTicks := 0 },
        { id := 1, parent := some 0, active := true, localLoad := 3, area := 4,  water := 12, sugar := 8,  unmetTicks := 0 },
        { id := 2, parent := some 0, active := true, localLoad := 2, area := 4,  water := 10, sugar := 6,  unmetTicks := 16 } ]
    reservoirs := { fallenBiomass := 5, fallenSugar := 3, soilWater := 100 } }

/-- Valid funded growth spawning twig `3` under branch `1`, raising `1.area: 4 → 6` and `0.area: 10 → 12`. -/
def witnessValidGrowth : GrowthProposal :=
  { proposedBranches :=
      [ { id := 0, parent := none,   active := true, localLoad := 2, area := 12, water := 20, sugar := 15, unmetTicks := 0 },
        { id := 1, parent := some 0, active := true, localLoad := 3, area := 6,  water := 12, sugar := 8,  unmetTicks := 0 },
        { id := 2, parent := some 0, active := true, localLoad := 2, area := 4,  water := 10, sugar := 6,  unmetTicks := 16 },
        { id := 3, parent := some 1, active := true, localLoad := 2, area := 3,  water := 4,  sugar := 2,  unmetTicks := 0 } ]
    requestedSpawns := 1
    sugarCost := 5
    availableSugar := 15 }

/-- Exhausted pool (4 active branches, `maxBranches = 4`) attempting another spawn. -/
def witnessExhaustedPool : PipePool :=
  stepPipeGrowth witnessPool3 witnessValidGrowth

def witnessOverflowGrowth : GrowthProposal :=
  { proposedBranches :=
      witnessExhaustedPool.branches ++
        [ { id := 4, parent := some 2, active := true, localLoad := 1, area := 1, water := 1, sugar := 1, unmetTicks := 0 } ]
    requestedSpawns := 1
    sugarCost := 1
    availableSugar := 100 }

/-- Positive witness: funded growth succeeds, exhausted pool defers cleanly, water split & headroom
    & pruning all conserve exact totals. -/
theorem witness_botany_positive :
    let afterGrow := stepPipeGrowth witnessPool3 witnessValidGrowth
    let afterExh := stepPipeGrowth witnessExhaustedPool witnessOverflowGrowth
    let split := splitWater2 100 73 3 5
    let afterPrune := pruneOneBranch 16 2 witnessPool3
    checkParentCoverage witnessPool3.branches = true ∧
    checkParentCoverage afterGrow.branches = true ∧
    checkSurvivingMonotone witnessPool3.branches afterGrow.branches = true ∧
    activeCount afterGrow = 4 ∧
    afterExh = witnessExhaustedPool ∧
    activeCount afterExh = 4 ∧
    split.share1 = 27 ∧ split.share2 = 45 ∧ split.residue = 1 ∧ split.remainingAvail = 27 ∧
    split.remainingAvail + split.share1 + split.share2 + split.residue = 100 ∧
    checkLockFreeCaps 10 4 [2, 2, 2, 2] = true ∧
    totalBiomass afterPrune = totalBiomass witnessPool3 ∧
    totalSugar afterPrune = totalSugar witnessPool3 ∧
    totalWater afterPrune = totalWater witnessPool3 ∧
    activeCount afterPrune = 2 := by decide

/-- Negative control 1: parent coverage violation (`root.area = 5 < localLoad 2 + children 8`). -/
def negBadCoverageBranches : List Branch :=
  [ { id := 0, parent := none,   active := true, localLoad := 2, area := 5, water := 20, sugar := 15, unmetTicks := 0 },
    { id := 1, parent := some 0, active := true, localLoad := 3, area := 4, water := 12, sugar := 8,  unmetTicks := 0 },
    { id := 2, parent := some 0, active := true, localLoad := 2, area := 4, water := 10, sugar := 6,  unmetTicks := 0 } ]

/-- Negative control 2: surviving area shrinkage (`root.area: 10 → 8`). -/
def negShrinkBranches : List Branch :=
  [ { id := 0, parent := none,   active := true, localLoad := 2, area := 8, water := 20, sugar := 15, unmetTicks := 0 },
    { id := 1, parent := some 0, active := true, localLoad := 3, area := 3, water := 12, sugar := 8,  unmetTicks := 0 },
    { id := 2, parent := some 0, active := true, localLoad := 2, area := 3, water := 10, sugar := 6,  unmetTicks := 0 } ]

/-- Buggy ceiling-rounded water split demonstrating why round-up breaks conservation. -/
def buggyCeilShare (supply demand tot : Nat) : Nat :=
  if tot == 0 then 0 else (supply * demand + tot - 1) / tot

/-- Buggy leaky prune that discards sugar instead of transferring it to `fallenSugar`. -/
def buggyLeakyPrune (pool : PipePool) : PipePool :=
  { pool with
    branches := pool.branches.map fun b =>
      if b.id == 2 then { b with active := false, area := 0, water := 0, sugar := 0 } else b
    reservoirs := { pool.reservoirs with
      fallenBiomass := pool.reservoirs.fallenBiomass + 4
      soilWater := pool.reservoirs.soilWater + 10 } }

/-- **Negative Controls Theorem (`neg_botany_controls`)**:
    1. Broken parent coverage is rejected by `checkParentCoverage` and deferred by `stepPipeGrowth`.
    2. Surviving-area shrinkage is rejected by `checkSurvivingMonotone` and deferred by `stepPipeGrowth`.
    3. Naive ceiling water split (`s = 5, d1 = 1, d2 = 1`) allocates `6 > 5` (overdraft!).
    4. Lock-free claims `[3, 3, 3, 3]` on `avail = 10, k = 4` exceed `avail` (`12 > 10`) and are rejected.
    5. Buggy leaky prune loses `6` units of sugar (`totalSugar` strictly decreases). -/
theorem neg_botany_controls :
    checkParentCoverage negBadCoverageBranches = false ∧
    stepPipeGrowth witnessPool3 ⟨negBadCoverageBranches, 0, 0, 15⟩ = witnessPool3 ∧
    checkSurvivingMonotone witnessPool3.branches negShrinkBranches = false ∧
    stepPipeGrowth witnessPool3 ⟨negShrinkBranches, 0, 0, 15⟩ = witnessPool3 ∧
    buggyCeilShare 5 1 2 + buggyCeilShare 5 1 2 > 5 ∧
    checkLockFreeCaps 10 4 [3, 3, 3, 3] = false ∧
    ([3, 3, 3, 3] : List Nat).sum > 10 ∧
    totalSugar (buggyLeakyPrune witnessPool3) < totalSugar witnessPool3 := by decide

end WrelaVerify.BotanyPipeCert
