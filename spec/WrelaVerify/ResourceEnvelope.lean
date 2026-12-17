/- Phase 39.5 Step 7: Machine-checked R1–R9 Frontier Resource Envelope & First
   R9 Obstruction Theorems.
   Formalizes the exact integer/Nat capacity, 16,384 B workgroup SRAM, halo,
   mutable-learning, sensor/audio, replica-sharing, seed-bundle, Amdahl speedup,
   speculative break-even, extensive-quantity width, and Blackwell century-in-an-hour
   / century-in-a-minute feasibility & obstruction bounds from
   `docs/WRELA_FRONTIER_RESOURCE_MODEL.md`. -/
import Std

namespace WrelaVerify.ResourceEnvelope

/-! ### R1 / R8 / R9: Exact 20 Hz horizon ticks & AC8 century rate boundaries -/

def ticksPerSec : Nat := 20
def dayTicks : Nat := 86400 * ticksPerSec
def monthTicks : Nat := 30 * dayTicks
def yearTicks : Nat := 365 * dayTicks
def decadeTicks : Nat := 10 * yearTicks
def thirtyYearTicks : Nat := 30 * yearTicks
def centuryTicks : Nat := 100 * yearTicks
def workgroupCap : Nat := 16384
def seedBundleCap : Nat := 2000000

/-- R1 & R8 exact committed tick counts at 20 Hz (50 ms/tick). -/
theorem r1_r8_horizon_ticks :
    dayTicks = 1728000 ∧
    monthTicks = 51840000 ∧
    yearTicks = 630720000 ∧
    decadeTicks = 6307200000 ∧
    thirtyYearTicks = 18921600000 ∧
    centuryTicks = 63072000000 ∧
    64 * centuryTicks = 4036608000000 := by
  decide

/-- R9 & AC8 exact century throughput boundaries (ticks/s for 1h, 10m, 1m). -/
theorem r9_century_rate_boundaries :
    centuryTicks / 3600 = 17520000 ∧
    centuryTicks % 3600 = 0 ∧
    centuryTicks / 600 = 105120000 ∧
    centuryTicks % 600 = 0 ∧
    centuryTicks / 60 = 1051200000 ∧
    centuryTicks % 60 = 0 := by
  decide

/-- R8 minimum deliberation ticks: a project costing `W` charged instructions
    under per-tick cap `b > 0` CANNOT complete in strictly fewer than `ceil(W/b)` ticks. -/
theorem r8_thought_budget_lower_bound (W b t : Nat) (hb : 0 < b)
    (hlt : t < (W + b - 1) / b) :
    t * b < W := by
  have h1 : t + 1 ≤ (W + b - 1) / b := hlt
  have h2 : (t + 1) * b ≤ ((W + b - 1) / b) * b := Nat.mul_le_mul_right b h1
  have h3 : ((W + b - 1) / b) * b ≤ W + b - 1 := Nat.div_mul_le_self (W + b - 1) b
  have h4 : (t + 1) * b = t * b + b := Nat.succ_mul t b
  omega

/-! ### R2: Replica sharing ceiling & dense chunk rejection -/

/-- R2 replica-sharing ceiling: for `M` replicas sharing fraction `p / q` (`0 ≤ p ≤ q`, `q > 0`),
    the logical-to-physical ratio `R = M * q / (p + M * (q - p))` CANNOT exceed `M`,
    and whenever `p < q`, `R * (q - p) ≤ q`. -/
theorem r2_replica_sharing_ceiling (M p q : Nat) (hM : 0 < M) (hpq : p ≤ q) (hq : 0 < q) :
    let denom := p + M * (q - p)
    0 < denom ∧
    M * q ≤ M * denom ∧
    (M * q / denom) ≤ M ∧
    (M * q / denom) * (q - p) ≤ q := by
  dsimp only
  have hdenom : 0 < p + M * (q - p) := by
    by_cases heq : p = q
    · omega
    · have hpos : 0 < q - p := by omega
      have hmul : 0 < M * (q - p) := Nat.mul_pos hM hpos
      omega
  have hqle : q ≤ p + M * (q - p) := by
    have h1 : 1 * (q - p) ≤ M * (q - p) := Nat.mul_le_mul_right (q - p) hM
    omega
  have hMq : M * q ≤ M * (p + M * (q - p)) := Nat.mul_le_mul_left M hqle
  have hdivM : M * q / (p + M * (q - p)) ≤ M := by
    have hcomm : M * q ≤ (p + M * (q - p)) * M := by
      rw [Nat.mul_comm (p + M * (q - p)) M]
      exact hMq
    exact Nat.div_le_of_le_mul hcomm
  have hdivFrac : (M * q / (p + M * (q - p))) * (q - p) ≤ q := by
    have hdm : (M * q / (p + M * (q - p))) * (p + M * (q - p)) ≤ M * q :=
      Nat.div_mul_le_self (M * q) (p + M * (q - p))
    have hstep : M * ((M * q / (p + M * (q - p))) * (q - p)) ≤ M * q := by
      have hdist : (M * q / (p + M * (q - p))) * (M * (q - p)) ≤
          (M * q / (p + M * (q - p))) * (p + M * (q - p)) :=
        Nat.mul_le_mul_left _ (Nat.le_add_left _ _)
      have hassoc : M * ((M * q / (p + M * (q - p))) * (q - p)) =
          (M * q / (p + M * (q - p))) * (M * (q - p)) := by
        rw [Nat.mul_left_comm]
      omega
    exact Nat.le_of_mul_le_mul_left hstep hM
  exact ⟨hdenom, hMq, hdivM, hdivFrac⟩

/-- R2 concrete refutation: 16 replicas alone CANNOT achieve 36× sharing for any `p ≤ q`. -/
theorem r2_16_replicas_cannot_reach_36x (p q : Nat) (hpq : p ≤ q) (hq : 0 < q) :
    16 * q / (p + 16 * (q - p)) < 36 := by
  have h := (r2_replica_sharing_ceiling 16 p q (by decide) hpq hq).2.2.1
  omega

/-- R2/R3 dense-chunk refutation: a 16³ chunk with 20 bytes/voxel exceeds the
    16,384-byte portable workgroup cap (`81,920 > 16,384`). -/
theorem r2_dense_chunk_exceeds_sram :
    16 * 16 * 16 * 20 = 81920 ∧ workgroupCap < 81920 := by
  decide

/-! ### R3: Portable 16,384-byte workgroup SRAM, TT optical, sensor/audio & packed SSM bounds -/

theorem r3_workgroup_and_optical_bounds :
    -- 3D ping-pong stencil (b=8, K=2, r=1, w=4): 2*4*(8+4)^3 = 13,824 <= 16,384
    2 * 4 * (8 + 2 * 2 * 1) ^ 3 = 13824 ∧
    13824 ≤ workgroupCap ∧
    -- 6-mode 32-bin rank-8 Tensor-Train: 10,496 bytes, 80 <= 96 dot ops, peak 129,032
    1 * 32 * 8 + 5 * 8 * 32 * 8 = 10496 ∧
    5 * 8 * 2 = 80 ∧ 80 ≤ 96 ∧
    8 * 127 * 127 = 129032 ∧ 129032 < 2 ^ 31 ∧
    -- Sharp packed 548-byte Elias-Fano SRAM boundary: 3 maps × 9 lanes fits, 10 lanes overflows!
    3 * 9 * 548 = 14796 ∧ 14796 ≤ workgroupCap ∧
    3 * 10 * 548 = 16440 ∧ workgroupCap < 16440 ∧
    -- R3 integrated 64-agent 64×64 sensor @ 20 Hz & 48 kHz audio (2,400 stereo frames/tick)
    64 * 64 * 64 * 20 = 5242880 ∧
    48000 / 20 = 2400 := by
  decide

/-- R3 additive reuse break-even: for one-time build cost `B`, serial cost `S`,
    and validated lookup cost `Q` (`Q < S`), reuse beats serial iff `B < uses * (S - Q)`. -/
theorem r3_reuse_breakeven (B S Q uses : Nat) (hlt : Q < S) :
    B + uses * Q < uses * S ↔ B < uses * (S - Q) := by
  have hmul : uses * (S - Q) + uses * Q = uses * S := by
    rw [← Nat.mul_add, Nat.sub_add_cancel (Nat.le_of_lt hlt)]
  omega

/-! ### R4 / R6: Exact Amdahl ceiling & speculative batch break-even -/

/-- R4 / R6 exact integer Amdahl ceiling:
    If the unaccelerated serial time share is `u / D` (`0 < u ≤ D`), then ANY
    claimed speedup factor `K` (even with infinite speedup on the remaining
    `(D - u) / D` share and zero overhead!) MUST satisfy `K * u ≤ D`. -/
theorem r4_amdahl_ceiling (D u accel K : Nat) (_hrem : u + accel ≤ D)
    (hspeed : K * (u + accel) ≤ D) :
    K * u ≤ D := by
  have hle : K * u ≤ K * (u + accel) := Nat.mul_le_mul_left K (Nat.le_add_right u accel)
  exact Nat.le_trans hle hspeed

/-- R4 concrete ceilings: 95% eligible ⇒ `K ≤ 20`; 99% eligible ⇒ `K ≤ 100`;
    99.9% eligible ⇒ `K ≤ 1000` (even at infinite local speed & zero overhead). -/
theorem r4_amdahl_concrete_ceilings :
    (∀ K, K * 5 ≤ 100 → K ≤ 20) ∧
    (∀ K, K * 1 ≤ 100 → K ≤ 100) ∧
    (∀ K, K * 1 ≤ 1000 → K ≤ 1000) := by
  refine ⟨fun K h => by omega, fun K h => by omega, fun K h => by omega⟩

/-- R4 speculative batch break-even: with batch cost `B`, acceptance probability `p / q`
    (`p ≤ q`), and full-replay / serial cost `S`, expected cost is strictly below serial
    iff `B * q < p * S`. -/
theorem r4_speculative_breakeven (B S p q : Nat) (hpq : p ≤ q) :
    B * q + (q - p) * S < q * S ↔ B * q < p * S := by
  have hsub : (q - p) * S + p * S = q * S := by
    rw [← Nat.add_mul, Nat.sub_add_cancel hpq]
  omega


/-! ### R3/R4/R9: Fuel payback with paired observation and fallback -/

/-- Ledger for **one** boundary. `pairedSubstituteFuel` may be supplied only for
    a fully equivalent, admitted pair on that actual input. `none` means retain
    the incumbent, including non-probed, rejected and skipped attempts.
    Equivalence is established outside this cost model. `probeCharge` is
    additional observation work, even on a rejection (bill conservative trap
    reserve when exact consumption is unavailable). All costs are in the
    same guest-fuel metric. -/
structure ScoutFuelFrame where
  incumbentFuel : Nat
  pairedSubstituteFuel : Option Nat
  probeCharge : Nat

def ScoutFuelFrame.replayFuel (f : ScoutFuelFrame) : Nat :=
  f.pairedSubstituteFuel.getD f.incumbentFuel

def ScoutFuelFrame.paired (f : ScoutFuelFrame) : Bool :=
  f.pairedSubstituteFuel.isSome

/-- A cost test only: hypothetical substitution on the admitted paired rows,
    with one-off and recurring observation billed exactly once. A tie doesn't
    pay. Aggregate whole-arm sums retain losses from more expensive pairs. -/
def scoutWouldRepay (oneOffCharge : Nat) (frames : List ScoutFuelFrame) : Bool :=
  decide (
    oneOffCharge + (frames.map ScoutFuelFrame.probeCharge).sum +
      (frames.map ScoutFuelFrame.replayFuel).sum <
      (frames.map ScoutFuelFrame.incumbentFuel).sum)

private theorem scout_operating_floor (frames : List ScoutFuelFrame) (g : Nat)
    (bounded : ∀ f ∈ frames, ∀ a, f.pairedSubstituteFuel = some a →
      a + g ≤ f.incumbentFuel) :
    (frames.map ScoutFuelFrame.replayFuel).sum + (frames.countP ScoutFuelFrame.paired) * g ≤
      (frames.map ScoutFuelFrame.incumbentFuel).sum := by
  induction frames with
  | nil => simp
  | cons f tail ih =>
    have tailBound := ih (fun k hk a ha => bounded k (List.mem_cons_of_mem f hk) a ha)
    cases hk : f.pairedSubstituteFuel with
    | none =>
      simp [ScoutFuelFrame.replayFuel, ScoutFuelFrame.paired, hk, Nat.add_assoc]
      omega
    | some a =>
      have headBound := bounded f List.mem_cons_self a hk
      simp [ScoutFuelFrame.replayFuel, ScoutFuelFrame.paired, hk, Nat.succ_mul, Nat.add_assoc]
      omega

/-- The least number needed by the uniform-floor condition. This depends on the
    *whole interval's* observation debt; continuing probes can grow that debt.
    No positive floor or number of qualifying future observations is inferred. -/
theorem scout_payback_count_iff (observationDebt g qualified : Nat) (positive : 0 < g) :
    observationDebt < qualified * g ↔ observationDebt / g + 1 ≤ qualified := by
  rw [Nat.add_one_le_iff, Nat.div_lt_iff_lt_mul positive]

/-- A sufficient condition on a finite actual or independently bounded trace.
    `g` is an independently established lower bound on *each* admitted
    substitution's operating fuel saving, not a measured mean, a minimum on past
    samples extrapolated into the future, or a bound on end-to-end time.
    The ceiling includes one-off debt and all per-frame observation (including
    on ordinary fallbacks). The conclusion is only this trace's
    counterfactual guest-fuel payback. -/
theorem scout_payback_of_floor (frames : List ScoutFuelFrame)
    (oneOffCharge observationCeiling g : Nat) (positive : 0 < g)
    (bounded : ∀ f ∈ frames, ∀ a, f.pairedSubstituteFuel = some a →
      a + g ≤ f.incumbentFuel)
    (ceiling : oneOffCharge + (frames.map ScoutFuelFrame.probeCharge).sum ≤ observationCeiling)
    (count : observationCeiling / g + 1 ≤ frames.countP ScoutFuelFrame.paired) :
    scoutWouldRepay oneOffCharge frames = true := by
  have charge := (scout_payback_count_iff _ _ _ positive).2 count
  have operating := scout_operating_floor frames g bounded
  simp only [scoutWouldRepay, decide_eq_true_eq]
  omega

-- A rejected probe still costs fuel. A 1-unit cheaper pair and 1-unit recurring
-- check tie. Losses from slower admitted pairs are not individually truncated.
#guard
  !(scoutWouldRepay 0 [⟨100, some 95, 0⟩, ⟨100, none, 5⟩]) &&
  scoutWouldRepay 0 [⟨100, some 95, 0⟩, ⟨100, none, 4⟩] &&
  !(scoutWouldRepay 0 [⟨100, none, 0⟩]) &&
  !(scoutWouldRepay 0 [⟨100, some 99, 1⟩]) &&
  !(scoutWouldRepay 16 [⟨100, some 80, 0⟩, ⟨100, some 105, 0⟩]) &&
  !(scoutWouldRepay 6 [⟨100, some 98, 0⟩, ⟨100, some 98, 0⟩, ⟨100, some 98, 0⟩]) &&
  scoutWouldRepay 6 [⟨100, some 98, 0⟩, ⟨100, some 98, 0⟩, ⟨100, some 98, 0⟩, ⟨100, some 98, 0⟩]

/-- Directly re-running every candidate in a charged observer and then
    hypothetically replaying the same candidate is not free. If no pair
    saves its own trial cost, no longer trace can buy back the overhead.
    No statement about future programs, mJ, or wall time. -/
theorem scout_fully_metered_obstruction (oneOff : Nat) (frames : List ScoutFuelFrame)
    (underDouble : ∀ f ∈ frames, ∀ a, f.pairedSubstituteFuel = some a →
      a ≤ f.probeCharge ∧ f.incumbentFuel ≤ 2 * a) :
    scoutWouldRepay oneOff frames = false := by
  have over : (frames.map ScoutFuelFrame.incumbentFuel).sum ≤
      (frames.map ScoutFuelFrame.replayFuel).sum +
      (frames.map ScoutFuelFrame.probeCharge).sum := by
    clear oneOff
    induction frames with
    | nil => simp
    | cons f fs ih =>
      have tail := ih (fun k hk => underDouble k (List.mem_cons_of_mem f hk))
      cases hs : f.pairedSubstituteFuel with
      | none =>
        simp only [List.map_cons, List.sum_cons, ScoutFuelFrame.replayFuel, hs, Option.getD_none]
        omega
      | some fuel =>
        obtain ⟨charge, old⟩ := underDouble f List.mem_cons_self fuel hs
        simp only [List.map_cons, List.sum_cons, ScoutFuelFrame.replayFuel, hs, Option.getD_some]
        omega
  simp [scoutWouldRepay]
  omega

#guard !(scoutWouldRepay 0 [⟨100, some 50, 50⟩])
#guard scoutWouldRepay 0 [⟨100, some 49, 49⟩]
#guard !(scoutWouldRepay 2 [⟨100, some 49, 49⟩])


/-! ### R7: Connected-world halo & extensive-quantity bit-width bounds -/

/-- R7 halo cells (`66³ - 64³ = 25,352`) and extensive-quantity overflow proof:
    at 10,000 kg/m³ = 10,000,000 g/m³, one `2^38` m³ coarse volume holds
    `2,748,779,069,440,000,000` grams, and across `2^62` m³ total mass exceeds
    `2^64` (proving `u64` overflows and 86-bit multiword integers are mandatory). -/
theorem r7_halo_and_extensive_width :
    66 ^ 3 - 64 ^ 3 = 25352 ∧
    2 ^ 38 * 10000000 = 2748779069440000000 ∧
    2 ^ 64 < 2 ^ 62 * 10000000 ∧
    2 ^ 62 * 10000000 < 2 ^ 86 := by
  decide

/-! ### R1–R9 Unified Hardware/Workload Envelope & First R9 Obstruction Theorem -/

/-- Pinned hardware & deadline envelope (exact integer units). -/
structure HardwareProfile where
  sramCapBytes : Nat           -- portable workgroup SRAM cap (16,384 B)
  deviceMemCapBytes : Nat      -- resident device VRAM cap
  peakBwBytesPerSec : Nat      -- peak device memory bandwidth (B/s)
  wallBudgetUs : Nat           -- total wall-clock budget (µs)
  targetTicks : Nat            -- required committed world ticks
  seedCapBytes : Nat           -- R5 portable SeedBundle cap (2,000,000 B)
  deriving Repr, DecidableEq

/-- Measured or projected workload envelope for a candidate schedule. -/
structure WorkloadEnvelope where
  workgroupSramBytes : Nat     -- live double-buffered workgroup tile + scratch
  residentBytes : Nat          -- total resident mutable + immutable + halo + log bytes
  deviceBytesPerTick : Nat     -- physical device bytes crossing memory per committed tick
  fixedOverheadUs : Nat        -- fixed compile/init/publish overhead (µs)
  globalStallCount : Nat       -- non-overlapping mandatory global stalls
  stallUs : Nat                -- latency per global stall (µs)
  seedBundleBytes : Nat        -- gzipped SeedBundle size (B)
  deriving Repr, DecidableEq

inductive Obstruction where
  | sramOverflow
  | deviceMemoryOverflow
  | bandwidthOverflow
  | stallFloorOverflow
  | seedBundleOverflow
  deriving Repr, DecidableEq

/-- Exact R1–R9 feasibility predicate (all arithmetic integer-exact, zero rounding loss):
    1. `workgroupSramBytes ≤ sramCapBytes` (R3),
    2. `residentBytes ≤ deviceMemCapBytes` (R2/R7),
    3. `targetTicks * deviceBytesPerTick * 1000000 ≤ peakBwBytesPerSec * wallBudgetUs` (R9 traffic),
    4. `fixedOverheadUs + globalStallCount * stallUs < wallBudgetUs` (R9 serial stall floor),
    5. `seedBundleBytes ≤ seedCapBytes` (R5). -/
def Feasible (hw : HardwareProfile) (wl : WorkloadEnvelope) : Prop :=
  wl.workgroupSramBytes ≤ hw.sramCapBytes ∧
  wl.residentBytes ≤ hw.deviceMemCapBytes ∧
  hw.targetTicks * wl.deviceBytesPerTick * 1000000 ≤ hw.peakBwBytesPerSec * hw.wallBudgetUs ∧
  wl.fixedOverheadUs + wl.globalStallCount * wl.stallUs < hw.wallBudgetUs ∧
  wl.seedBundleBytes ≤ hw.seedCapBytes

/-- Deterministic first-obstruction detector identifying the exact first violated
    R1–R9 boundary on a given hardware profile. -/
def firstObstruction (hw : HardwareProfile) (wl : WorkloadEnvelope) : Option Obstruction :=
  if hw.sramCapBytes < wl.workgroupSramBytes then some .sramOverflow
  else if hw.deviceMemCapBytes < wl.residentBytes then some .deviceMemoryOverflow
  else if hw.peakBwBytesPerSec * hw.wallBudgetUs <
          hw.targetTicks * wl.deviceBytesPerTick * 1000000 then some .bandwidthOverflow
  else if hw.wallBudgetUs ≤ wl.fixedOverheadUs + wl.globalStallCount * wl.stallUs then
    some .stallFloorOverflow
  else if hw.seedCapBytes < wl.seedBundleBytes then some .seedBundleOverflow
  else none

/-- Soundness & completeness of the R1–R9 first-obstruction detector:
    `firstObstruction hw wl = none ↔ Feasible hw wl`, and any reported
    obstruction certifies `¬ Feasible hw wl`. -/
theorem firstObstruction_iff_feasible (hw : HardwareProfile) (wl : WorkloadEnvelope) :
    firstObstruction hw wl = none ↔ Feasible hw wl := by
  unfold firstObstruction Feasible
  split
  · rename_i h1; simp only [reduceCtorEq, false_iff]; omega
  · rename_i h1
    split
    · rename_i h2; simp only [reduceCtorEq, false_iff]; omega
    · rename_i h2
      split
      · rename_i h3; simp only [reduceCtorEq, false_iff]; omega
      · rename_i h3
        split
        · rename_i h4; simp only [reduceCtorEq, false_iff]; omega
        · rename_i h4
          split
          · rename_i h5; simp only [reduceCtorEq, false_iff]; omega
          · rename_i h5
            simp only [true_iff]
            omega

theorem firstObstruction_refutes (hw : HardwareProfile) (wl : WorkloadEnvelope)
    (obs : Obstruction) (h : firstObstruction hw wl = some obs) :
    ¬ Feasible hw wl := by
  intro hf
  have hnone := (firstObstruction_iff_feasible hw wl).mpr hf
  rw [h] at hnone
  cases hnone

/-- Concrete hardware profiles from `docs/WRELA_FRONTIER_RESOURCE_MODEL.md`:
    RTX PRO 6000 Blackwell (96 GB VRAM, 1,597 GB/s peak bandwidth, 16,384 B workgroup SRAM)
    at the 1-hour R9 boundary and 1-minute AC8 boundary. -/
def blackwell1Hour : HardwareProfile :=
  ⟨workgroupCap, 96000000000, 1597000000000, 3600000000, centuryTicks, seedBundleCap⟩

def blackwell1Min : HardwareProfile :=
  ⟨workgroupCap, 96000000000, 1597000000000, 60000000, centuryTicks, seedBundleCap⟩

/-- First R9 Obstruction Theorems on real Blackwell profiles:
    1. Streaming 2 GiB/tick local interiors (`2,147,483,648 B/tick`) violates the
       1-hour Blackwell bandwidth ceiling (`firstObstruction = some .bandwidthOverflow`, `¬ Feasible`).
    2. 3,600,000 non-overlapping 1 ms global stalls violates the 1-hour stall floor
       (`firstObstruction = some .stallFloorOverflow`, `¬ Feasible`).
    3. Exceeding the 16,384 B SRAM cap (10 packed SSM lanes = `16,440 B`) violates R3
       (`firstObstruction = some .sramOverflow`, `¬ Feasible`).
    4. Positive inhabited witness: a compacted/reused 1-minute AC8 workload
       (`13,824 B` SRAM, `71.21 GB` resident, `1,024 B/tick` physical device traffic,
       `100` stalls × `100 µs`, `1.5 MB` seed bundle) IS strictly `Feasible`! -/
theorem r9_obstructions_and_feasible_witness :
    let streaming2GiB : WorkloadEnvelope :=
      ⟨13824, 71210450944, 2147483648, 1000000, 100, 100, 1500000⟩
    let stallBound : WorkloadEnvelope :=
      ⟨13824, 71210450944, 1024, 0, 3600000, 1000, 1500000⟩
    let sramOver : WorkloadEnvelope :=
      ⟨16440, 71210450944, 1024, 1000000, 100, 100, 1500000⟩
    let compactedAC8 : WorkloadEnvelope :=
      ⟨13824, 71210450944, 1024, 1000000, 100, 100, 1500000⟩
    firstObstruction blackwell1Hour streaming2GiB = some .bandwidthOverflow ∧
    ¬ Feasible blackwell1Hour streaming2GiB ∧
    firstObstruction blackwell1Hour stallBound = some .stallFloorOverflow ∧
    ¬ Feasible blackwell1Hour stallBound ∧
    firstObstruction blackwell1Min sramOver = some .sramOverflow ∧
    ¬ Feasible blackwell1Min sramOver ∧
    firstObstruction blackwell1Min compactedAC8 = none ∧
    Feasible blackwell1Min compactedAC8 := by
  refine ⟨by decide,
    firstObstruction_refutes _ _ .bandwidthOverflow (by decide),
    by decide,
    firstObstruction_refutes _ _ .stallFloorOverflow (by decide),
    by decide,
    firstObstruction_refutes _ _ .sramOverflow (by decide),
    by decide,
    (firstObstruction_iff_feasible _ _).mp (by decide)⟩

end WrelaVerify.ResourceEnvelope
