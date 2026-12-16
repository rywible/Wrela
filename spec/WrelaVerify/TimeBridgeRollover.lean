/- S2 full TimeBridge closure:
   1. 64-bit `(hi, lo)` split-word tick rollover with checked overflow stop.
   2. Disjoint header-slot `MemLens` encoding for `(lo, hi)`.
   3. Periodic-clock low-word invariance (`1, 4, 16, 64` divide `2^32`).
   4. Full-word delay comparisons and queued work across `2^32 - 1 -> 2^32`,
      with negative controls exposing 32-bit wrap failures.
   5. Exact palette conversion without rounding fractional credit, plus
      the six-tick regression vector and abrupt-ramp i32 overflow witness.
   6. Archive / suspended-interval split refinement into `History.Segment`.

   ZERO forbidden TCB tokens. -/
import WrelaVerify.TimeBridge
import WrelaVerify.ClockGate
import WrelaVerify.HistoryRun
import WrelaVerify.HistoryArtifact

namespace WrelaVerify.TimeBridgeRollover
open WrelaCore WrelaLang WrelaIR WrelaVerify.TimeBridge WrelaVerify.History

/-! ## 1. 64-bit Split-Word Tick `(hi, lo)` and Rollover -/

/-- Two unsigned 32-bit words encoding `t = hi * 2^32 + lo < 2^64`. -/
structure SplitTick where
  hi : BitVec 32
  lo : BitVec 32
  deriving Repr, DecidableEq, BEq, Inhabited

def SplitTick.value (t : SplitTick) : Nat :=
  t.hi.toNat * 2 ^ 32 + t.lo.toNat

def SplitTick.ofNat (n : Nat) : SplitTick :=
  ⟨BitVec.ofNat 32 (n / 2 ^ 32), BitVec.ofNat 32 (n % 2 ^ 32)⟩

theorem SplitTick.value_lt (t : SplitTick) : t.value < 2 ^ 64 := by
  have hhi := t.hi.isLt
  have hlo := t.lo.isLt
  unfold SplitTick.value
  omega

theorem SplitTick.ofNat_value {n : Nat} (hn : n < 2 ^ 64) :
    (SplitTick.ofNat n).value = n := by
  unfold SplitTick.ofNat SplitTick.value
  simp only [BitVec.toNat_ofNat]
  have hdiv : n / 2 ^ 32 < 2 ^ 32 := by omega
  have hmod : n % 2 ^ 32 < 2 ^ 32 := Nat.mod_lt n (by decide)
  rw [Nat.mod_eq_of_lt hdiv, Nat.mod_eq_of_lt hmod]
  omega

theorem SplitTick.value_inj {a b : SplitTick} (h : a.value = b.value) : a = b := by
  have ahi := a.hi.isLt
  have alo := a.lo.isLt
  have bhi := b.hi.isLt
  have blo := b.lo.isLt
  unfold SplitTick.value at h
  have hhi : a.hi.toNat = b.hi.toNat := by omega
  have hlo : a.lo.toNat = b.lo.toNat := by omega
  cases a
  cases b
  congr 1
  · exact BitVec.eq_of_toNat_eq hhi
  · exact BitVec.eq_of_toNat_eq hlo

/-- Checked 64-bit increment: carries low-word wrap into `hi` and stops
    before full 64-bit overflow `(2^32 - 1, 2^32 - 1)`. -/
def SplitTick.succ? (t : SplitTick) : Option SplitTick :=
  if t.lo == BitVec.allOnes 32 then
    if t.hi == BitVec.allOnes 32 then none
    else some ⟨t.hi + 1#32, 0#32⟩
  else
    some ⟨t.hi, t.lo + 1#32⟩

theorem SplitTick.succ?_sound (t t' : SplitTick) :
    t.succ? = some t' ↔ t.value + 1 < 2 ^ 64 ∧ t'.value = t.value + 1 := by
  have hhi := t.hi.isLt
  have hlo := t.lo.isLt
  have allOnes_val : (BitVec.allOnes 32).toNat = 2 ^ 32 - 1 := by decide
  constructor
  · intro h
    unfold SplitTick.succ? at h
    by_cases hloMax : t.lo = BitVec.allOnes 32
    · rw [beq_iff_eq.mpr hloMax] at h
      simp only [↓reduceIte] at h
      by_cases hhiMax : t.hi = BitVec.allOnes 32
      · rw [beq_iff_eq.mpr hhiMax] at h
        simp at h
      · have hhiNe : (t.hi == BitVec.allOnes 32) = false := beq_false_of_ne hhiMax
        rw [hhiNe] at h
        simp only [Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at h
        subst h
        have hloN : t.lo.toNat = 2 ^ 32 - 1 := by rw [hloMax, allOnes_val]
        have hhiLt : t.hi.toNat < 2 ^ 32 - 1 := by
          have : t.hi.toNat ≠ 2 ^ 32 - 1 := by
            intro eq
            exact hhiMax (BitVec.eq_of_toNat_eq (by rw [eq, allOnes_val]))
          omega
        unfold SplitTick.value
        simp only [BitVec.toNat_add, BitVec.toNat_ofNat]
        omega
    · have hloNe : (t.lo == BitVec.allOnes 32) = false := beq_false_of_ne hloMax
      rw [hloNe] at h
      simp only [Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at h
      subst h
      have hloLt : t.lo.toNat < 2 ^ 32 - 1 := by
        have : t.lo.toNat ≠ 2 ^ 32 - 1 := by
          intro eq
          exact hloMax (BitVec.eq_of_toNat_eq (by rw [eq, allOnes_val]))
        omega
      unfold SplitTick.value
      simp only [BitVec.toNat_add, BitVec.toNat_ofNat]
      omega
  · rintro ⟨hlt, hval⟩
    unfold SplitTick.succ?
    by_cases hloMax : t.lo = BitVec.allOnes 32
    · have hloN : t.lo.toNat = 2 ^ 32 - 1 := by rw [hloMax, allOnes_val]
      have hhiLt : t.hi.toNat < 2 ^ 32 - 1 := by
        unfold SplitTick.value at hlt
        omega
      have hhiNe : t.hi ≠ BitVec.allOnes 32 := by
        intro eq
        have : t.hi.toNat = 2 ^ 32 - 1 := by rw [eq, allOnes_val]
        omega
      rw [beq_iff_eq.mpr hloMax, beq_false_of_ne hhiNe]
      simp only [↓reduceIte, Bool.false_eq_true, Option.some.injEq]
      apply SplitTick.value_inj
      rw [hval]
      unfold SplitTick.value
      simp only [BitVec.toNat_add, BitVec.toNat_ofNat]
      omega
    · have hloLt : t.lo.toNat < 2 ^ 32 - 1 := by
        have : t.lo.toNat ≠ 2 ^ 32 - 1 := by
          intro eq
          exact hloMax (BitVec.eq_of_toNat_eq (by rw [eq, allOnes_val]))
        omega
      rw [beq_false_of_ne hloMax]
      simp only [Bool.false_eq_true, ↓reduceIte, Option.some.injEq]
      apply SplitTick.value_inj
      rw [hval]
      unfold SplitTick.value
      simp only [BitVec.toNat_add, BitVec.toNat_ofNat]
      omega

theorem SplitTick.succ?_none_iff (t : SplitTick) :
    t.succ? = none ↔ t.value = 2 ^ 64 - 1 := by
  have hlt := t.value_lt
  cases h : t.succ? with
  | none =>
    simp only [true_iff]
    by_cases hne : t.value = 2 ^ 64 - 1
    · exact hne
    · have hlt1 : t.value + 1 < 2 ^ 64 := by omega
      have hsome := (SplitTick.succ?_sound t (SplitTick.ofNat (t.value + 1))).mpr
        ⟨hlt1, SplitTick.ofNat_value hlt1⟩
      rw [h] at hsome
      cases hsome
  | some t' =>
    have h1 := (SplitTick.succ?_sound t t').mp h
    constructor
    · intro bad; cases bad
    · intro eq; omega

/-- Checked addition of a non-negative delay `d` to a 64-bit split tick. -/
def SplitTick.addDelay? (t : SplitTick) (d : Nat) : Option SplitTick :=
  if t.value + d < 2 ^ 64 then some (SplitTick.ofNat (t.value + d)) else none

theorem SplitTick.addDelay?_sound (t t' : SplitTick) (d : Nat) :
    t.addDelay? d = some t' ↔ t.value + d < 2 ^ 64 ∧ t'.value = t.value + d := by
  unfold SplitTick.addDelay?
  by_cases h : t.value + d < 2 ^ 64
  · rw [ite_eq_left h]
    simp only [Option.some.injEq]
    constructor
    · intro eq; subst eq; exact ⟨h, SplitTick.ofNat_value h⟩
    · rintro ⟨_, hval⟩
      exact SplitTick.value_inj ((SplitTick.ofNat_value h).trans hval.symm)
  · rw [ite_eq_right h]
    simp only [reduceCtorEq, false_iff, not_and]
    intro hlt; exact False.elim (h hlt)

/-- Concrete inhabited rollover witness: `2^32 - 1 -> 2^32`. -/
theorem rollover_boundary_witness :
    let t0 : SplitTick := ⟨0#32, BitVec.ofNat 32 (2 ^ 32 - 1)⟩
    let t1 : SplitTick := ⟨1#32, 0#32⟩
    t0.value = 2 ^ 32 - 1 ∧
    t0.succ? = some t1 ∧
    t1.value = 2 ^ 32 := by
  decide

/-- Concrete inhabited 100-year (20 Hz) witness: `63,072,000,000 = (14, 2942457856)`. -/
theorem century_witness :
    let t : SplitTick := ⟨14#32, 2942457856#32⟩
    SplitTick.ofNat 63072000000 = t ∧
    t.value = 63072000000 := by
  decide

/-- Concrete overflow-stop witness: full 64-bit ceiling halts increment. -/
theorem overflow_stop_witness :
    (⟨BitVec.allOnes 32, BitVec.allOnes 32⟩ : SplitTick).succ? = none ∧
    (⟨BitVec.allOnes 32, BitVec.allOnes 32⟩ : SplitTick).value = 2 ^ 64 - 1 := by
  decide

/-! ## 2. Disjoint Header-Slot Encoding in `WrelaCore.Mem` -/

def loTickLens : MemLens (BitVec 32) := MemLens.u32Lens .state 0
def hiTickLens (hiOff : Nat) : MemLens (BitVec 32) := MemLens.u32Lens .state hiOff

theorem header_slots_disjoint {hiOff : Nat} (hge : 4 ≤ hiOff) :
    loTickLens.span.disjoint (hiTickLens hiOff).span = true := by
  apply ByteSpan.disjoint_of_range
  left
  simp [loTickLens, hiTickLens, MemLens.u32Lens]
  omega

def writeSplitTick (hiOff : Nat) (m : Mem) (t : SplitTick) : Option Mem :=
  (loTickLens.write m t.lo).bind (fun m1 => (hiTickLens hiOff).write m1 t.hi)

def readSplitTick (hiOff : Nat) (m : Mem) : Option SplitTick := do
  let lo ← loTickLens.read m
  let hi ← (hiTickLens hiOff).read m
  return ⟨hi, lo⟩

theorem readSplitTick_writeSplitTick {hiOff : Nat} (hge : 4 ≤ hiOff)
    {m m' : Mem} {t : SplitTick} (hw : writeSplitTick hiOff m t = some m') :
    readSplitTick hiOff m' = some t := by
  unfold writeSplitTick at hw
  obtain ⟨m1, hw1, hw2⟩ := Option.bind_eq_some_iff.mp hw
  have hdisj := ByteSpan.disjoint_symm loTickLens.span (hiTickLens hiOff).span ▸
    header_slots_disjoint hge
  have rlo : loTickLens.read m' = some t.lo := by
    rw [MemLens.read_write_disjoint (hiTickLens hiOff) loTickLens hw2 hdisj]
    exact MemLens.read_write_same loTickLens hw1
  have rhi : (hiTickLens hiOff).read m' = some t.hi :=
    MemLens.read_write_same (hiTickLens hiOff) hw2
  simp [readSplitTick, rlo, rhi]

theorem writeSplitTick_preserves_WFLayout {hiOff : Nat} {L : MemoryLayout}
    {m m' : Mem} {t : SplitTick} (hm : m.WFLayout L)
    (hw : writeSplitTick hiOff m t = some m') :
    m'.WFLayout L := by
  unfold writeSplitTick at hw
  obtain ⟨m1, hw1, hw2⟩ := Option.bind_eq_some_iff.mp hw
  exact MemLens.write_preserves_WFLayout (hiTickLens hiOff)
    (MemLens.write_preserves_WFLayout loTickLens hm hw1) hw2

/-- Compact 16-byte memory for fast kernel-decidable rollover witnesses. -/
def smallMem : Mem where
  state := zeroBytes 16
  input := zeroBytes 4
  table := zeroBytes 0
  output := zeroBytes 0
  evalSeg := zeroBytes 0
  scratch := zeroBytes 0

/-- Inhabited header-slot round-trip witness at century tick `(14, 2942457856)`. -/
theorem header_slot_rollover_witness :
    let t : SplitTick := ⟨14#32, 2942457856#32⟩
    (writeSplitTick 4 smallMem t).bind (readSplitTick 4) = some t := by
  decide

/-! ## 3. Periodic-Clock Low-Word Invariance -/

theorem periodic_divides_two32 {p : Nat}
    (hp : p = 1 ∨ p = 4 ∨ p = 16 ∨ p = 64) : p ∣ 2 ^ 32 := by
  rcases hp with rfl | rfl | rfl | rfl <;> decide

/-- Because `1, 4, 16, 64` divide `2^32`, the low 32-bit word alone determines
    periodic clock firing for all 64-bit ticks `t = hi * 2^32 + lo`. -/
theorem periodic_low_word_invariant (t : SplitTick) {p : Nat}
    (hp : p = 1 ∨ p = 4 ∨ p = 16 ∨ p = 64) :
    (t.value % p == 0) = (t.lo.toNat % p == 0) := by
  obtain ⟨k, hk⟩ := periodic_divides_two32 hp
  have hmod : t.value % p = t.lo.toNat % p := by
    unfold SplitTick.value
    rw [hk]
    have : t.hi.toNat * (p * k) = p * (t.hi.toNat * k) := by ac_rfl
    rw [this, Nat.mul_add_mod]
  rw [hmod]

/-- Direct link to `WordRegion.fires`: for every periodic clock (`startTick = 0`),
    firing at full 64-bit `t.value` equals firing at `t.lo.toNat`, and equals
    testing `t.lo &&& (period - 1) = 0`. -/
theorem periodic_fires_low_word (r : WordRegion) (hvalid : r.validClock = true)
    (hper : r.startTick = 0) (t : SplitTick) :
    r.fires t.value = r.fires t.lo.toNat ∧
    (t.lo &&& BitVec.ofNat 32 (r.period - 1) = 0#32 ↔ r.fires t.value = true) := by
  have hp : r.period = 1 ∨ r.period = 4 ∨ r.period = 16 ∨ r.period = 64 := by
    simpa [WordRegion.validClock, hper] using hvalid
  have hinv := periodic_low_word_invariant t hp
  have hfire : r.fires t.value = r.fires t.lo.toNat := by
    simp [WordRegion.fires, hper, hinv]
  refine ⟨hfire, ?_⟩
  rw [hfire]
  simp only [WordRegion.fires, hper, ← BitVec.toNat_inj,
    BitVec.toNat_and, BitVec.toNat_ofNat]
  have hlt : r.period - 1 < 2 ^ 32 := by rcases hp with h | h | h | h <;> omega
  rw [Nat.mod_eq_of_lt hlt]
  have hpow : ∃ k, r.period = 2 ^ k := by
    rcases hp with h | h | h | h
    · exact ⟨0, h⟩
    · exact ⟨2, h⟩
    · exact ⟨4, h⟩
    · exact ⟨6, h⟩
  obtain ⟨k, hk⟩ := hpow
  rw [hk, Nat.and_two_pow_sub_one_eq_mod]
  simp

/-! ## 4. Full-Word Delay Comparisons & Queued Work Across Rollover -/

def SplitTick.le (a b : SplitTick) : Bool :=
  decide (a.hi.toNat < b.hi.toNat ∨ (a.hi = b.hi ∧ a.lo.toNat ≤ b.lo.toNat))

def SplitTick.lt (a b : SplitTick) : Bool :=
  decide (a.hi.toNat < b.hi.toNat ∨ (a.hi = b.hi ∧ a.lo.toNat < b.lo.toNat))

theorem SplitTick.le_iff (a b : SplitTick) :
    a.le b = true ↔ a.value ≤ b.value := by
  have alo := a.lo.isLt
  have blo := b.lo.isLt
  unfold SplitTick.le SplitTick.value
  simp only [decide_eq_true_eq]
  constructor
  · rintro (hlt | ⟨heq, hle⟩)
    · omega
    · rw [heq]; omega
  · intro hle
    by_cases hhi : a.hi.toNat < b.hi.toNat
    · exact Or.inl hhi
    · right
      have hhiEq : a.hi.toNat = b.hi.toNat := by omega
      exact ⟨BitVec.eq_of_toNat_eq hhiEq, by omega⟩

theorem SplitTick.lt_iff (a b : SplitTick) :
    a.lt b = true ↔ a.value < b.value := by
  have alo := a.lo.isLt
  have blo := b.lo.isLt
  unfold SplitTick.lt SplitTick.value
  simp only [decide_eq_true_eq]
  constructor
  · rintro (hlt | ⟨heq, hltLo⟩)
    · omega
    · rw [heq]; omega
  · intro hlt
    by_cases hhi : a.hi.toNat < b.hi.toNat
    · exact Or.inl hhi
    · right
      have hhiEq : a.hi.toNat = b.hi.toNat := by omega
      exact ⟨BitVec.eq_of_toNat_eq hhiEq, by omega⟩

structure DelayedItem (α : Type) where
  release : SplitTick
  payload : α
  deriving Repr, DecidableEq, BEq

def DelayedItem.due {α : Type} (now : SplitTick) (item : DelayedItem α) : Bool :=
  item.release.le now

def drainQueue {α : Type} (now : SplitTick) (q : List (DelayedItem α)) :
    List (DelayedItem α) × List (DelayedItem α) :=
  q.partition (DelayedItem.due now)

theorem drainQueue_exact {α : Type} (now : SplitTick) (q : List (DelayedItem α)) :
    let (delivered, remaining) := drainQueue now q
    (∀ x ∈ delivered, x.release.value ≤ now.value) ∧
    (∀ x ∈ remaining, now.value < x.release.value) ∧
    delivered.length + remaining.length = q.length := by
  unfold drainQueue
  rw [List.partition_eq_filter_filter]
  refine ⟨?_, ?_, ?_⟩
  · intro x hx
    have hdue := (List.mem_filter.mp hx).2
    exact (SplitTick.le_iff x.release now).mp hdue
  · intro x hx
    have hndue := (List.mem_filter.mp hx).2
    simp only [Function.comp, Bool.not_eq_true'] at hndue
    by_cases hle : x.release.value ≤ now.value
    · have ht := (SplitTick.le_iff x.release now).mpr hle
      rw [DelayedItem.due] at hndue
      rw [ht] at hndue
      cases hndue
    · omega
  · induction q with
    | nil => simp
    | cons x xs ih =>
      simp only [List.filter_cons, Function.comp, List.length_cons]
      by_cases h : DelayedItem.due now x = true
      · simp [h]; omega
      · have hf : DelayedItem.due now x = false := by cases hc : DelayedItem.due now x <;> simp_all
        simp [hf]; omega

/-- Positive witness: an item queued at `2^32 - 1` with delay `2` releases at
    `(1, 1)`, staying queued across both `2^32 - 1` and `2^32`. -/
theorem delay_across_rollover_witness :
    let tPre  : SplitTick := ⟨0#32, BitVec.ofNat 32 (2 ^ 32 - 1)⟩
    let tWrap : SplitTick := ⟨1#32, 0#32⟩
    let tDue  : SplitTick := ⟨1#32, 1#32⟩
    let item  : DelayedItem Nat := ⟨tDue, 42⟩
    tPre.addDelay? 2 = some tDue ∧
    drainQueue tPre [item] = ([], [item]) ∧
    drainQueue tWrap [item] = ([], [item]) ∧
    drainQueue tDue [item] = ([item], []) := by
  decide

/-- Buggy 32-bit low-word comparison used as a negative control. -/
def buggyLowWordLe (a b : SplitTick) : Bool :=
  decide (a.lo.toNat ≤ b.lo.toNat)

/-- Negative control 1 (early fire across rollover): `buggyLowWordLe` fires a
    future item `(1, 1)` prematurely at `(0, 2^32 - 1)` because `1 ≤ 2^32 - 1`.
    Full-word `SplitTick.le` catches the error and holds the item. -/
theorem low_word_early_fire_bug_witness :
    let now     : SplitTick := ⟨0#32, BitVec.ofNat 32 (2 ^ 32 - 1)⟩
    let release : SplitTick := ⟨1#32, 1#32⟩
    now.value < release.value ∧
    buggyLowWordLe release now = true ∧
    release.le now = false := by
  decide

/-- Negative control 2 (stalled overdue item across rollover): `buggyLowWordLe`
    fails to deliver an overdue item `(0, 2^32 - 1)` at `(1, 0)` because
    `2^32 - 1 > 0`. Full-word `SplitTick.le` delivers it properly. -/
theorem low_word_missed_due_bug_witness :
    let now     : SplitTick := ⟨1#32, 0#32⟩
    let release : SplitTick := ⟨0#32, BitVec.ofNat 32 (2 ^ 32 - 1)⟩
    release.value ≤ now.value ∧
    buggyLowWordLe release now = false ∧
    release.le now = true := by
  decide

/-! ## 5. Exact Palette Conversion & S2 Regression / Overflow Controls -/

/-- Exact rational credit conversion from denominator `l1` to denominator `l2`
    without rounding or resetting fractional credit. -/
def convertCredit (l1 u1 l2 : Nat) : Option Nat :=
  if 0 < l1 ∧ 0 < l2 ∧ u1 < l1 ∧ (u1 * l2) % l1 == 0 then
    some ((u1 * l2) / l1)
  else
    none

theorem convertCredit_exact {l1 u1 l2 u2 : Nat}
    (ok : convertCredit l1 u1 l2 = some u2) :
    u2 < l2 ∧ u2 * l1 = u1 * l2 ∧ reduce u2 l2 = reduce u1 l1 := by
  unfold convertCredit at ok
  split at ok <;> try contradiction
  rename_i cond
  obtain ⟨hl1, hl2, hu1, hmod⟩ := cond
  rw [beq_iff_eq] at hmod
  simp only [Option.some.injEq] at ok
  subst ok
  have hmul : (u1 * l2) / l1 * l1 = u1 * l2 :=
    Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero hmod)
  have hlt : (u1 * l2) / l1 < l2 := by
    apply (Nat.div_lt_iff_lt_mul hl1).mpr
    rw [Nat.mul_comm l2 l1]
    exact Nat.mul_lt_mul_of_pos_right hu1 hl2
  refine ⟨hlt, hmul, ?_⟩
  have r1 := reduce_exact u1 l1 hu1
  have r2 := reduce_exact ((u1 * l2) / l1) l2 hlt
  let c1 := reduce u1 l1
  let c2 := reduce ((u1 * l2) / l1) l2
  have hcross : c2.p * c1.q = c1.p * c2.q := by
    have h1 : c1.p * l1 = u1 * c1.q := r1.2
    have h2 : c2.p * l2 = ((u1 * l2) / l1) * c2.q := r2.2
    have hscale : c2.p * c1.q * (l1 * l2) = c1.p * c2.q * (l1 * l2) := by
      calc
        c2.p * c1.q * (l1 * l2) = (c2.p * l2) * (c1.q * l1) := by ac_rfl
        _ = (((u1 * l2) / l1) * c2.q) * (c1.q * l1) := by rw [h2]
        _ = (((u1 * l2) / l1) * l1) * c1.q * c2.q := by ac_rfl
        _ = (u1 * l2) * c1.q * c2.q := by rw [hmul]
        _ = (u1 * c1.q) * (c2.q * l2) := by ac_rfl
        _ = (c1.p * l1) * (c2.q * l2) := by rw [← h1]
        _ = c1.p * c2.q * (l1 * l2) := by ac_rfl
    exact Nat.mul_right_cancel (Nat.mul_pos hl1 hl2) hscale
  have hg1 : Nat.gcd c1.p c1.q = 1 := by
    have := r1.1
    simp [Credit.valid] at this
    exact this.2
  have hg2 : Nat.gcd c2.p c2.q = 1 := by
    have := r2.1
    simp [Credit.valid] at this
    exact this.2
  have hq1_dvd : c1.q ∣ c2.q := by
    have hd : c1.q ∣ c1.p * c2.q := ⟨c2.p, by rw [← hcross]; ac_rfl⟩
    have hc : Nat.Coprime c1.q c1.p := by
      unfold Nat.Coprime
      rw [Nat.gcd_comm]
      exact hg1
    exact hc.dvd_of_dvd_mul_left hd
  have hq2_dvd : c2.q ∣ c1.q := by
    have hd : c2.q ∣ c2.p * c1.q := ⟨c1.p, by rw [hcross]; ac_rfl⟩
    have hc : Nat.Coprime c2.q c2.p := by
      unfold Nat.Coprime
      rw [Nat.gcd_comm]
      exact hg2
    exact hc.dvd_of_dvd_mul_left hd
  have hqEq : c2.q = c1.q := Nat.dvd_antisymm hq2_dvd hq1_dvd
  have hqPos : 0 < c1.q := by
    have hval := r1.1
    simp only [Credit.valid, Bool.and_eq_true, decide_eq_true_eq] at hval
    change 0 < (reduce u1 l1).q
    omega
  have hpEq : c2.p = c1.p := by
    rw [hqEq] at hcross
    exact Nat.mul_right_cancel hqPos hcross
  have hc1 : c1 = ⟨c1.p, c1.q⟩ := rfl
  have hc2 : c2 = ⟨c2.p, c2.q⟩ := rfl
  change c2 = c1
  rw [hc2, hc1, hpEq, hqEq]

/-- Exact augmented conservation across a palette switch from `l1` to `l2`:
    total scheduled integer microseconds plus ending credit equals starting
    credit plus the exact sum of ideal increments in the common denominator `l1 * l2`. -/
theorem palette_switch_integral {l1 l2 u0 u2 : Nat} (gs1 gs2 : List Nat)
    (hu0 : u0 < l1)
    (hconv : convertCredit l1 (runCredit l1 u0 gs1).2 l2 = some u2) :
    let r1 := runCredit l1 u0 gs1
    let r2 := runCredit l2 u2 gs2
    r2.2 < l2 ∧
    (r1.1 + r2.1) * (l1 * l2) + r2.2 * l1 =
      u0 * l2 + (gs1.map (increment l1)).sum * l2 + (gs2.map (increment l2)).sum * l1 := by
  have h1 := integral l1 u0 gs1 hu0
  obtain ⟨hu2, hcross, _⟩ := convertCredit_exact hconv
  have h2 := integral l2 u2 gs2 hu2
  dsimp only at h1 h2 ⊢
  refine ⟨h2.1, ?_⟩
  calc
    ((runCredit l1 u0 gs1).1 + (runCredit l2 u2 gs2).1) * (l1 * l2) +
        (runCredit l2 u2 gs2).2 * l1
      = (runCredit l1 u0 gs1).1 * l1 * l2 +
        ((runCredit l2 u2 gs2).1 * l2 + (runCredit l2 u2 gs2).2) * l1 := by
          rw [Nat.add_mul, Nat.add_mul]
          ac_rfl
    _ = (runCredit l1 u0 gs1).1 * l1 * l2 +
        (u2 + (gs2.map (increment l2)).sum) * l1 := by rw [h2.2]
    _ = (runCredit l1 u0 gs1).1 * l1 * l2 + u2 * l1 +
        (gs2.map (increment l2)).sum * l1 := by
          rw [Nat.add_mul, Nat.add_assoc]
    _ = (runCredit l1 u0 gs1).1 * l1 * l2 + (runCredit l1 u0 gs1).2 * l2 +
        (gs2.map (increment l2)).sum * l1 := by rw [hcross]
    _ = ((runCredit l1 u0 gs1).1 * l1 + (runCredit l1 u0 gs1).2) * l2 +
        (gs2.map (increment l2)).sum * l1 := by rw [Nat.add_mul]
    _ = (u0 + (gs1.map (increment l1)).sum) * l2 +
        (gs2.map (increment l2)).sum * l1 := by rw [h1.2]
    _ = u0 * l2 + (gs1.map (increment l1)).sum * l2 +
        (gs2.map (increment l2)).sum * l1 := by rw [Nat.add_mul]

/-- Positive & negative palette conversion witnesses (`1/7` fits `21`, rejected by `3`). -/
theorem palette_switch_witness :
    convertCredit 7 1 21 = some 3 ∧
    convertCredit 7 1 3 = none ∧
    covers 21 ⟨1, 7⟩ = true ∧
    covers 3 ⟨1, 7⟩ = false := by
  decide

/-- S2 six-tick alternating-rate regression witness (`3x, 1x` three times = `200000` us). -/
def stepBatchList (c : Credit) : List Nat → List Nat × Credit
  | [] => ([], c)
  | g :: gs =>
    let (dt, c') := batch c g 1
    let (rest, fin) := stepBatchList c' gs
    (dt :: rest, fin)

theorem six_tick_regression_witness :
    let rates := [3 * one, one, 3 * one, one, 3 * one, one]
    stepBatchList ⟨0, 1⟩ rates = ([16666, 50000, 16667, 50000, 16667, 50000], ⟨0, 1⟩) ∧
    runCredit 3 0 rates = (200000, 0) := by
  decide

/-- S2 negative control: a direct `100x -> 1x` jump implies derivative
    `-12,976,128,000` in Q16, which overflows signed 32-bit `i32` (`[-2^31, 2^31)`). -/
theorem abrupt_accel_overflow_witness :
    let s : TimeBridge.Cursor := ⟨1000, 0, 1, 500, 100 * one, false⟩
    let v : Int := derivative s one
    v / (C : Int) = -12976128000 ∧
    v / (C : Int) < -(2 ^ 31 : Int) := by
  decide

/-! ## 6. Archive & Suspended-Interval Split Refinement into `History.Segment` -/

theorem tape_append (es1 es2 : List TimeBridge.Event) :
    tape (es1 ++ es2) = tape es1 ++ tape es2 := by
  simp [tape, List.filterMap_append]

theorem tape_gap (start : UInt64) (f : TimeFrame) :
    tape [.gap start f] = [] := rfl

theorem play_append (step : Mem → Mem) (l : Law) (s : TimeBridge.Cursor) (m : Mem)
    (es1 es2 : List TimeBridge.Event) :
    play step l s m (es1 ++ es2) =
      (play step l s m es1).bind fun (ms1, mid) =>
        (play step l mid (ms1.getLastD m) es2).map fun (ms2, last) =>
          (ms1 ++ ms2, last) := by
  induction es1 generalizing s m with
  | nil =>
    simp [play, List.getLastD]
  | cons e xs ih =>
    simp only [List.cons_append, play]
    cases hp : e.pace l s with
    | none => rfl
    | some r =>
      cases hw : e.wire? with
      | none =>
        simpa [Bind.bind, Option.bind] using ih r m
      | some b =>
        change (play step l r (step { m with input := b }) (xs ++ es2)).bind
            (fun x => some (step { m with input := b } :: x.1, x.2)) =
          ((play step l r (step { m with input := b }) xs).bind
            (fun x => some (step { m with input := b } :: x.1, x.2))).bind
            (fun y => (play step l y.2 (y.1.getLastD m) es2).map fun z => (y.1 ++ z.1, z.2))
        rw [ih r (step { m with input := b })]
        cases h1 : play step l r (step { m with input := b }) xs with
        | none => rfl
        | some res1 =>
          obtain ⟨ms1, mid⟩ := res1
          have hlast : (step { m with input := b } :: ms1).getLastD m =
              ms1.getLastD (step { m with input := b }) := by
            cases ms1 <;> simp [List.getLastD]
          simp only [Option.bind_some, hlast]
          cases h2 : play step l mid (ms1.getLastD (step { m with input := b })) es2 with
          | none => rfl
          | some res2 =>
            obtain ⟨ms2, last⟩ := res2
            rfl

/-- Complete archive snapshot at a cut (including suspended pause boundary):
    binds canonical world memory, 64-bit split tick, host time cursor,
    history/monitor cursor, and any in-flight delayed queue. -/
structure ArchiveCheckpoint (D F R α : Type) where
  world : Mem
  tick : SplitTick
  timeCursor : TimeBridge.Cursor
  histCursor : History.Cursor Mem D F R
  queue : List (DelayedItem α)

def ArchiveCheckpoint.aligned {D F R α : Type} (l : Law) (cp : ArchiveCheckpoint D F R α) : Prop :=
  TimeBridge.valid l cp.timeCursor ∧
  cp.tick.value = cp.timeCursor.ticks ∧
  cp.histCursor.state.world = cp.world

/-- Suspending an archive checkpoint across a verified `.gap` pause updates only
    the host time cursor (`last` and `gaps`), preserving `world`, `tick`,
    `deadline`, `rate`, `histCursor`, and in-flight `queue`. -/
def ArchiveCheckpoint.suspend {D F R α : Type} (l : Law)
    (cp : ArchiveCheckpoint D F R α) (start : UInt64) (gapFrame : TimeFrame) :
    Option (ArchiveCheckpoint D F R α) :=
  (TimeBridge.resume l cp.timeCursor start gapFrame).map fun r =>
    { cp with timeCursor := r }

theorem ArchiveCheckpoint.suspend_preserves {D F R α : Type} {l : Law}
    {cp cp' : ArchiveCheckpoint D F R α} {start : UInt64} {gapFrame : TimeFrame}
    (hal : cp.aligned l) (hsus : cp.suspend l start gapFrame = some cp') :
    cp'.aligned l ∧
    cp'.world = cp.world ∧
    cp'.tick = cp.tick ∧
    cp'.histCursor = cp.histCursor ∧
    cp'.queue = cp.queue ∧
    cp'.timeCursor.deadline % l.scale = cp.timeCursor.deadline % l.scale ∧
    cp'.timeCursor.rate = cp.timeCursor.rate := by
  unfold ArchiveCheckpoint.suspend at hsus
  cases hr : TimeBridge.resume l cp.timeCursor start gapFrame with
  | none => simp [hr] at hsus
  | some r =>
    simp [hr] at hsus
    subst hsus
    have hres := TimeBridge.resume_exact hal.1 hr
    refine ⟨⟨hres.1, by rw [hres.2.1]; exact hal.2.1, hal.2.2⟩,
      rfl, rfl, rfl, rfl, by rw [hres.2.2.1], hres.2.2.2.1⟩

/-- Archive / suspended-interval split refinement into `History.Segment`:
    a paced run with an archive cut and suspended `.gap` interval produces the
    exact same committed `History.Segment` as the unsplit run, and splits into
    two composable `History.Segment` pieces meeting at the exact checkpoint. -/
theorem archive_split_refines_segment {D F R : Type}
    (step : Mem → Mem) (p : Policy Mem D F R)
    {l : Law} {s0 s1 sRes s2 : TimeBridge.Cursor}
    {m0 : Mem} {es1 es2 : List TimeBridge.Event} {ms1 ms2 : List Mem}
    {start : UInt64} {gapFrame : TimeFrame}
    (hvalid0 : TimeBridge.valid l s0)
    (hplay1 : play step l s0 m0 es1 = some (ms1, s1))
    (hgap : TimeBridge.resume l s1 start gapFrame = some sRes)
    (hplay2 : play step l sRes (ms1.getLastD m0) es2 = some (ms2, s2))
    (h0 : History.Cursor Mem D F R) (_hworld : h0.state.world = m0)
    (hMid hEnd : History.Cursor Mem D F R)
    (hSeg1 : Segment p (load step) h0 (tape es1) hMid)
    (hSeg2 : Segment p (load step) hMid (tape es2) hEnd) :
    let fullEvents := es1 ++ [.gap start gapFrame] ++ es2
    play step l s0 m0 fullEvents = some (ms1 ++ ms2, s2) ∧
    tape fullEvents = tape es1 ++ tape es2 ∧
    Segment p (load step) h0 (tape fullEvents) hEnd ∧
    (SplitTick.ofNat sRes.ticks).value = s0.ticks + ms1.length ∧
    (SplitTick.ofNat s2.ticks).value = s0.ticks + ms1.length + ms2.length ∧
    sRes.deadline % l.scale = s1.deadline % l.scale ∧
    sRes.rate = s1.rate := by
  have hcnt1 := TimeBridge.counted hvalid0 hplay1
  have hres := TimeBridge.resume_exact hcnt1.1 hgap
  have hcnt2 := TimeBridge.counted hres.1 hplay2
  have hgapPlay : play step l s1 (ms1.getLastD m0) ([.gap start gapFrame] ++ es2) =
      some (ms2, s2) := by
    simp only [List.cons_append, List.nil_append, play, Event.pace, Event.wire?, hgap]
    exact hplay2
  have hfullPlay : play step l s0 m0 (es1 ++ [.gap start gapFrame] ++ es2) =
      some (ms1 ++ ms2, s2) := by
    rw [List.append_assoc, play_append, hplay1]
    simp only [Option.bind_some, hgapPlay, Option.map_some]
  have hfullTape : tape (es1 ++ [.gap start gapFrame] ++ es2) = tape es1 ++ tape es2 := by
    rw [List.append_assoc, tape_append, tape_append, tape_gap, List.nil_append]
  have hfullSeg : Segment p (load step) h0 (tape (es1 ++ [.gap start gapFrame] ++ es2)) hEnd := by
    rw [hfullTape]
    exact History.compose p (load step) hSeg1 hSeg2
  have htick1 : (SplitTick.ofNat sRes.ticks).value = s0.ticks + ms1.length := by
    rw [SplitTick.ofNat_value hres.1.2.2.1, hres.2.1, hcnt1.2.1]
  have htick2 : (SplitTick.ofNat s2.ticks).value = s0.ticks + ms1.length + ms2.length := by
    rw [SplitTick.ofNat_value hcnt2.1.2.2.1, hcnt2.2.1, hres.2.1, hcnt1.2.1]
  exact ⟨hfullPlay, hfullTape, hfullSeg, htick1, htick2,
    by rw [hres.2.2.1], hres.2.2.2.1⟩

/-- Concrete inhabited rollover + suspended-pause + delayed-queue witness
    refining `History.Segment` across `2^32 - 1 -> 2^32 -> 2^32 + 1`. -/
def rolloverLaw : Law := ⟨0, 1000000, 1, 50000, 50000, 0, 0, 0, 1, ⟨0, 1⟩⟩

def rolloverStartCursor : TimeBridge.Cursor :=
  ⟨0, 0, 2 ^ 32 - 1, 0, one, true⟩

def rolloverFrame1 : TimeFrame := ⟨50000, 50000, UInt32.ofNat one, 0, .realtime, 0⟩
def rolloverGapFrame : TimeFrame := ⟨51000, 0, UInt32.ofNat one, 0, .pausedResume, 1000⟩
def rolloverFrame2 : TimeFrame := ⟨101000, 50000, UInt32.ofNat one, 0, .realtime, 0⟩

def rolloverStep (m : Mem) : Mem :=
  match readSplitTick 4 m with
  | some t =>
    match t.succ? with
    | some t' => (writeSplitTick 4 m t').getD m
    | none => m
  | none => m

theorem rollover_archive_segment_witness :
    let t0 : SplitTick := ⟨0#32, BitVec.ofNat 32 (2 ^ 32 - 1)⟩
    let t1 : SplitTick := ⟨1#32, 0#32⟩
    let t2 : SplitTick := ⟨1#32, 1#32⟩
    let m0 : Mem := (writeSplitTick 4 smallMem t0).getD smallMem
    let s1 := TimeBridge.advance rolloverLaw rolloverStartCursor rolloverFrame1
    let sRes := (TimeBridge.resume rolloverLaw s1 50000 rolloverGapFrame).getD s1
    let s2 := TimeBridge.advance rolloverLaw sRes rolloverFrame2
    let e1 : TimeBridge.Event := .step ⟨rolloverFrame1, s1, false⟩ m0.input
    let eGap : TimeBridge.Event := .gap 50000 rolloverGapFrame
    let e2 : TimeBridge.Event := .step ⟨rolloverFrame2, s2, false⟩ m0.input
    let pol : Policy Mem Nat Unit Unit := ⟨fun _ _ => none, fun n _ _ => (n + 1, [])⟩
    let h0 : History.Cursor Mem Nat Unit Unit := ⟨⟨m0, 0, []⟩, [], []⟩
    let hMid := History.advance pol (load rolloverStep) h0 [m0.input]
    let hEnd := History.advance pol (load rolloverStep) hMid [m0.input]
    let item : DelayedItem Nat := ⟨t2, 99⟩
    (play rolloverStep rolloverLaw rolloverStartCursor m0 [e1, eGap, e2]).isSome = true ∧
    History.check ⟨pol, load rolloverStep, h0, tape [e1, eGap, e2], hEnd⟩ = true ∧
    readSplitTick 4 hMid.state.world = some t1 ∧
    readSplitTick 4 hEnd.state.world = some t2 ∧
    s1.ticks = 2 ^ 32 ∧ sRes.ticks = 2 ^ 32 ∧ s2.ticks = 2 ^ 32 + 1 ∧
    drainQueue t1 [item] = ([], [item]) ∧
    drainQueue t2 [item] = ([item], []) := by
  decide

end WrelaVerify.TimeBridgeRollover
