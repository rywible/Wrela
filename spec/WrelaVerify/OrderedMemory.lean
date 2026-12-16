/- S4, exact ordered composition for integer memory (diagonal Q15 lanes).
   Proves unit-step monotonicity, exact dense bitset composition, exact
   sparse threshold composition without replaying steps, sharp contraction
   width bound (<= 481 after 2,642 steps), fixed 548-byte Elias-Fano codec
   round-trip and injectivity, endpoint coalescing, reset/hold replay,
   causal cost sufficiency, and all S4 counterexamples. -/
import WrelaVerify.History

namespace WrelaVerify.OrderedMemory
open WrelaVerify.History

def domMin : Int := -32768
def domMax : Int := 32767
def denom : Int := 32768
def maxA : Int := 32700
def domWidth : Nat := 65535

def clamp16 (z : Int) : Int := min domMax (max domMin z)

/-- Exact single-step integer recurrence using mathematical floor division. -/
def laneStep (a b x : Int) : Int := clamp16 ((a * x) / denom + b)

def InDom (x : Int) : Prop := domMin ≤ x ∧ x ≤ domMax

/-- A map on `[-32768, 32767]` whose adjacent increments lie in `{0, 1}`. -/
structure UnitStep (f : Int → Int) : Prop where
  range : ∀ x, InDom x → InDom (f x)
  step : ∀ x, domMin ≤ x → x < domMax → f (x + 1) = f x ∨ f (x + 1) = f x + 1

theorem clamp16_inDom (z : Int) : InDom (clamp16 z) := by
  unfold InDom clamp16 domMin domMax
  omega

theorem clamp16_unit {x y : Int} (h0 : x ≤ y) (h1 : y ≤ x + 1) :
    clamp16 y = clamp16 x ∨ clamp16 y = clamp16 x + 1 := by
  unfold clamp16 domMin domMax
  omega

/-- Mathematical floor division by `denom = 32768` increases by at most 1
    when the numerator increases by `a ∈ [0, 32768]`. -/
theorem ediv_unit {a z : Int} (ha0 : 0 ≤ a) (ha1 : a ≤ denom) :
    z / denom ≤ (z + a) / denom ∧ (z + a) / denom ≤ z / denom + 1 := by
  have hd : (0 : Int) < denom := by decide
  have r1 := Int.emod_nonneg z (by omega : denom ≠ 0)
  have r2 := Int.emod_lt_of_pos z hd
  have eq1 := Int.emod_add_mul_ediv z denom
  have r3 := Int.emod_nonneg (z + a) (by omega : denom ≠ 0)
  have r4 := Int.emod_lt_of_pos (z + a) hd
  have eq2 := Int.emod_add_mul_ediv (z + a) denom
  constructor
  · apply Classical.byContradiction
    intro h
    have lt : (z + a) / denom + 1 ≤ z / denom := by omega
    have mul := Int.mul_le_mul_of_nonneg_left lt (Int.le_of_lt hd)
    rw [Int.mul_add, Int.mul_one] at mul
    omega
  · apply Classical.byContradiction
    intro h
    have gt : z / denom + 2 ≤ (z + a) / denom := by omega
    have mul := Int.mul_le_mul_of_nonneg_left gt (Int.le_of_lt hd)
    rw [Int.mul_add] at mul
    omega

theorem laneStep_unitStep {a b : Int} (ha0 : 0 ≤ a) (ha1 : a ≤ denom) :
    UnitStep (laneStep a b) where
  range _ _ := clamp16_inDom _
  step x _ _ := by
    unfold laneStep
    have hmul : a * (x + 1) = a * x + a := by rw [Int.mul_add, Int.mul_one]
    rw [hmul]
    obtain ⟨lo, hi⟩ := ediv_unit (z := a * x) ha0 ha1
    exact clamp16_unit (by omega) (by omega)

theorem unitStep_id : UnitStep id where
  range _ hx := hx
  step _ _ _ := Or.inr rfl

theorem unitStep_const {v : Int} (hv : InDom v) : UnitStep (fun _ => v) where
  range _ _ := hv
  step _ _ _ := Or.inl rfl

theorem unitStep_comp {f g : Int → Int} (hf : UnitStep f) (hg : UnitStep g) :
    UnitStep (fun x => g (f x)) where
  range x hx := hg.range _ (hf.range x hx)
  step x hx0 hx1 := by
    have hfx : InDom (f x) := hf.range x ⟨hx0, by omega⟩
    have hfx1 : InDom (f (x + 1)) := hf.range (x + 1) ⟨by omega, by omega⟩
    unfold InDom at hfx hfx1
    rcases hf.step x hx0 hx1 with eq | inc
    · rw [eq]; exact Or.inl rfl
    · rw [inc]
      exact hg.step (f x) hfx.1 (by omega)

theorem unitStep_mono {f : Int → Int} (hf : UnitStep f) {x y : Int}
    (hx : domMin ≤ x) (hxy : x ≤ y) (hy : y ≤ domMax) :
    f x ≤ f y ∧ f y - f x ≤ y - x := by
  have hnat : ∀ (d : Nat) (x : Int), domMin ≤ x → x + (d : Int) ≤ domMax →
      f x ≤ f (x + (d : Int)) ∧ f (x + (d : Int)) - f x ≤ (d : Int) := by
    intro d
    induction d with
    | zero => intro x _ _; simp
    | succ d ih =>
      intro x hx0 hxd
      obtain ⟨h1, h2⟩ := ih x hx0 (by omega)
      have hstep := hf.step (x + (d : Int)) (by omega) (by omega)
      have heq : x + ((d + 1 : Nat) : Int) = x + (d : Int) + 1 := by omega
      rw [heq]
      rcases hstep with e | e <;> omega
  have hd : y = x + ((y - x).toNat : Int) := by omega
  have h := hnat (y - x).toNat x hx (by omega)
  rw [← hd] at h
  omega

/-- Discrete Intermediate Value Theorem for unit-step maps:
    every integer between `f lo` and `f hi` is attained in `[lo, hi]`. -/
theorem unitStep_ivt {f : Int → Int} (hf : UnitStep f) {lo hi y : Int}
    (hlo : domMin ≤ lo) (hle : lo ≤ hi) (hhi : hi ≤ domMax)
    (hy0 : f lo ≤ y) (hy1 : y ≤ f hi) :
    ∃ x, lo ≤ x ∧ x ≤ hi ∧ f x = y := by
  have aux : ∀ (d : Nat) (lo : Int), domMin ≤ lo → lo + (d : Int) ≤ domMax →
      f lo ≤ y → y ≤ f (lo + (d : Int)) → ∃ x, lo ≤ x ∧ x ≤ lo + (d : Int) ∧ f x = y := by
    intro d
    induction d with
    | zero =>
      intro lo _ _ h0 h1
      simp only [Int.ofNat_zero, Int.add_zero] at h1 ⊢
      exact ⟨lo, Int.le_refl _, Int.le_refl _, by omega⟩
    | succ d ih =>
      intro lo hlo0 hhi0 h0 h1
      have heq : lo + ((d + 1 : Nat) : Int) = lo + (d : Int) + 1 := by omega
      rw [heq] at h1
      by_cases hy : y ≤ f (lo + (d : Int))
      · obtain ⟨x, hx0, hx1, hfx⟩ := ih lo hlo0 (by omega) h0 hy
        exact ⟨x, hx0, by omega, hfx⟩
      · have hstep := hf.step (lo + (d : Int)) (by omega) (by omega)
        rcases hstep with e | e
        · omega
        · exact ⟨lo + (d : Int) + 1, by omega, by omega, by omega⟩
  have hd : hi = lo + ((hi - lo).toNat : Int) := by omega
  have h := aux (hi - lo).toNat lo hlo (by omega) hy0 (by rw [← hd]; exact hy1)
  rw [← hd] at h
  exact h

/-- Endpoint coalescing: if a monotone unit-step map agrees on the two
    endpoints of an interval, it is constant on the entire interval. -/
theorem endpoint_coalesce {f : Int → Int} (hf : UnitStep f) {lo hi : Int}
    (hlo : domMin ≤ lo) (_hle : lo ≤ hi) (hhi : hi ≤ domMax)
    (same : f lo = f hi) :
    ∀ x, lo ≤ x → x ≤ hi → f x = f lo := by
  intro x hx0 hx1
  have h1 := (unitStep_mono hf hlo hx0 (by omega)).1
  have h2 := (unitStep_mono hf (by omega) hx1 hhi).1
  omega

/-! ### Dense bitset representation and ordered composition -/

structure DenseMap where
  base : Int
  bits : List Bool
  deriving Repr, DecidableEq

def rank (bits : List Bool) (k : Nat) : Nat :=
  (bits.take k).countP id

def DenseMap.Valid (d : DenseMap) : Prop :=
  d.bits.length = domWidth ∧ domMin ≤ d.base ∧ d.base + (rank d.bits domWidth : Int) ≤ domMax

def DenseMap.eval (d : DenseMap) (x : Int) : Int :=
  d.base + (rank d.bits (x - domMin).toNat : Int)

theorem rank_zero (bits : List Bool) : rank bits 0 = 0 := rfl

theorem rank_succ (bits : List Bool) {k : Nat} (hk : k < bits.length) :
    rank bits (k + 1) = rank bits k + if bits[k] then 1 else 0 := by
  unfold rank
  rw [List.take_succ_eq_append_getElem hk, List.countP_append, List.countP_cons, List.countP_nil]
  simp only [id_eq, Nat.zero_add]

theorem rank_mono (bits : List Bool) {a b : Nat} (h : a ≤ b) :
    rank bits a ≤ rank bits b := by
  have aux : ∀ d, rank bits a ≤ rank bits (a + d) := by
    intro d
    induction d with
    | zero => exact Nat.le_refl _
    | succ d ih =>
      by_cases hlt : a + d < bits.length
      · rw [← Nat.add_assoc, rank_succ bits hlt]; omega
      · apply Nat.le_trans ih
        unfold rank
        rw [List.take_of_length_le (by omega), List.take_of_length_le (by omega)]
        exact Nat.le_refl _
  have := aux (b - a)
  rwa [Nat.add_sub_of_le h] at this

theorem dense_unitStep {d : DenseMap} (hd : d.Valid) : UnitStep d.eval where
  range x hx := by
    obtain ⟨_, hbase, htop⟩ := hd
    unfold DenseMap.eval InDom at *
    have hle : (x - domMin).toNat ≤ domWidth := by unfold domMin domMax domWidth at *; omega
    have hrm := rank_mono d.bits hle
    omega
  step x hx0 hx1 := by
    obtain ⟨hlen, _, _⟩ := hd
    unfold DenseMap.eval
    have hk : (x - domMin).toNat < d.bits.length := by
      rw [hlen]; unfold domMin domMax domWidth at *; omega
    have hsucc : (x + 1 - domMin).toNat = (x - domMin).toNat + 1 := by omega
    rw [hsucc, rank_succ d.bits hk]
    cases d.bits[(x - domMin).toNat] with
    | false => exact Or.inl (by simp)
    | true => exact Or.inr (by simp; omega)

def denseOfFn (f : Int → Int) : DenseMap :=
  ⟨f domMin, (List.range domWidth).map fun (i : Nat) =>
    decide (f (domMin + (i : Int) + 1) = f (domMin + (i : Int)) + 1)⟩

theorem denseOfFn_eval {f : Int → Int} (hf : UnitStep f) :
    (denseOfFn f).Valid ∧ ∀ x, InDom x → (denseOfFn f).eval x = f x := by
  have hbits : ∀ k ≤ domWidth,
      (denseOfFn f).base + (rank (denseOfFn f).bits k : Int) = f (domMin + (k : Int)) := by
    intro k
    induction k with
    | zero => intro _; simp [denseOfFn, rank_zero]
    | succ k ih =>
      intro hk
      have hlen : (denseOfFn f).bits.length = domWidth := by simp [denseOfFn]
      have hk' : k < (denseOfFn f).bits.length := by rw [hlen]; omega
      rw [rank_succ _ hk']
      have hget : (denseOfFn f).bits[k] =
          decide (f (domMin + (k : Int) + 1) = f (domMin + (k : Int)) + 1) := by
        simp [denseOfFn]
      rw [hget]
      have prev := ih (by omega)
      have hstep := hf.step (domMin + (k : Int)) (by omega) (by unfold domMin domMax domWidth at *; omega)
      have heq : domMin + ((k + 1 : Nat) : Int) = domMin + (k : Int) + 1 := by omega
      rw [heq]
      rcases hstep with e | e
      · have hne : f (domMin + (k : Int) + 1) ≠ f (domMin + (k : Int)) + 1 := by omega
        simp [hne]; omega
      · simp [e]; omega
  have htop := hbits domWidth (Nat.le_refl _)
  have htopDom : domMin + (domWidth : Int) = domMax := by decide
  rw [htopDom] at htop
  refine ⟨⟨by simp [denseOfFn], (hf.range domMin (by unfold InDom domMin domMax; omega)).1, ?_⟩, ?_⟩
  · have hM := (hf.range domMax (by unfold InDom domMin domMax; omega)).2
    omega
  · intro x hx
    unfold DenseMap.eval
    have hle : (x - domMin).toNat ≤ domWidth := by unfold InDom domMin domMax domWidth at *; omega
    have h := hbits (x - domMin).toNat hle
    have hx' : domMin + ((x - domMin).toNat : Int) = x := by unfold InDom at hx; omega
    rwa [hx'] at h

/-- Ordered dense composition `later ∘ earlier` matching S4 lines 189–191. -/
def DenseMap.compose (earlier later : DenseMap) : DenseMap :=
  ⟨later.eval earlier.base,
   (List.range domWidth).map fun i =>
     if earlier.bits.getD i false then
       later.bits.getD (earlier.eval (domMin + (i : Int)) - domMin).toNat false
     else false⟩

private theorem dense_eval_step {l : DenseMap} {y : Int} (hy : InDom y)
    (hjLt : (y - domMin).toNat < l.bits.length) :
    l.eval (y + 1) = l.eval y + if l.bits[(y - domMin).toNat] then (1 : Int) else 0 := by
  unfold DenseMap.eval
  have hsucc : (y + 1 - domMin).toNat = (y - domMin).toNat + 1 := by
    unfold InDom at hy; omega
  rw [hsucc, rank_succ l.bits hjLt]
  cases l.bits[(y - domMin).toNat] <;> simp <;> omega

theorem dense_compose_exact {e l : DenseMap} (he : e.Valid) (hl : l.Valid) :
    (DenseMap.compose e l).Valid ∧
    ∀ x, InDom x → (DenseMap.compose e l).eval x = l.eval (e.eval x) := by
  have hfe := dense_unitStep he
  have hfl := dense_unitStep hl
  have hcomp := unitStep_comp hfe hfl
  have eqBits : DenseMap.compose e l = denseOfFn (fun x => l.eval (e.eval x)) := by
    unfold DenseMap.compose denseOfFn
    dsimp only
    have hbase : e.eval domMin = e.base := by simp [DenseMap.eval, rank_zero]
    rw [hbase]
    apply congrArg (DenseMap.mk (l.eval e.base))
    apply List.map_congr_left
    intro i hi
    have hiLt : i < domWidth := List.mem_range.mp hi
    have heLen : i < e.bits.length := by rw [he.1]; exact hiLt
    have hgetE : e.bits.getD i false = e.bits[i] := by simp [List.getD, heLen]
    rw [hgetE]
    have hstepE : e.eval (domMin + (i : Int) + 1) =
        e.eval (domMin + (i : Int)) + if e.bits[i] then 1 else 0 := by
      unfold DenseMap.eval
      have h1 : (domMin + (i : Int) - domMin).toNat = i := by omega
      have h2 : (domMin + (i : Int) + 1 - domMin).toNat = i + 1 := by omega
      rw [h1, h2, rank_succ e.bits heLen]
      split <;> omega
    cases hb : e.bits[i] with
    | false =>
      simp only [hb, Bool.false_eq_true, ↓reduceIte, Int.add_zero] at hstepE ⊢
      have hne : l.eval (e.eval (domMin + (i : Int) + 1)) ≠ l.eval (e.eval (domMin + (i : Int))) + 1 := by
        rw [hstepE]; omega
      exact (decide_eq_false hne).symm
    | true =>
      simp only [hb, ↓reduceIte] at hstepE ⊢
      have hfx : InDom (e.eval (domMin + (i : Int))) :=
        hfe.range _ (by unfold InDom domMin domMax domWidth at *; omega)
      have hfx1 : InDom (e.eval (domMin + (i : Int)) + 1) := by
        rw [← hstepE]; exact hfe.range _ (by unfold InDom domMin domMax domWidth at *; omega)
      have hjLt : (e.eval (domMin + (i : Int)) - domMin).toNat < l.bits.length := by
        rw [hl.1]; unfold InDom at hfx hfx1; unfold domMin domMax domWidth at *; omega
      have hgetL : l.bits.getD (e.eval (domMin + (i : Int)) - domMin).toNat false =
          l.bits[(e.eval (domMin + (i : Int)) - domMin).toNat] := by
        simp [List.getD, hjLt]
      rw [hgetL]
      have hstepL : l.eval (e.eval (domMin + (i : Int) + 1)) =
          l.eval (e.eval (domMin + (i : Int))) +
          if l.bits[(e.eval (domMin + (i : Int)) - domMin).toNat] then (1 : Int) else 0 := by
        rw [hstepE]
        exact dense_eval_step hfx hjLt
      cases hlBit : l.bits[(e.eval (domMin + (i : Int)) - domMin).toNat] with
      | false =>
        have hne : l.eval (e.eval (domMin + (i : Int) + 1)) ≠ l.eval (e.eval (domMin + (i : Int))) + 1 := by
          rw [hstepL, hlBit]; simp; omega
        exact (decide_eq_false hne).symm
      | true =>
        have heq : l.eval (e.eval (domMin + (i : Int) + 1)) = l.eval (e.eval (domMin + (i : Int))) + 1 := by
          rw [hstepL, hlBit]; simp
        exact (decide_eq_true heq).symm
  rw [eqBits]
  exact denseOfFn_eval hcomp

/-- Telescoping injectivity: two valid dense maps agreeing on `[-32768, 32767]`
    have identical `base` and `bits`. -/
theorem dense_injective {a b : DenseMap} (ha : a.Valid) (hb : b.Valid)
    (ext : ∀ x, InDom x → a.eval x = b.eval x) : a = b := by
  have hbase : a.base = b.base := by
    have h := ext domMin (by unfold InDom domMin domMax; omega)
    simpa [DenseMap.eval, rank_zero] using h
  have hbits : a.bits = b.bits := by
    apply List.ext_getElem (ha.1.trans hb.1.symm)
    intro i hi1 hi2
    have hiDom : i < domWidth := by rw [← ha.1]; exact hi1
    have h0 := ext (domMin + (i : Int)) (by unfold InDom domMin domMax domWidth at *; omega)
    have h1 := ext (domMin + (i : Int) + 1) (by unfold InDom domMin domMax domWidth at *; omega)
    unfold DenseMap.eval at h0 h1
    have eq0 : (domMin + (i : Int) - domMin).toNat = i := by omega
    have eq1 : (domMin + (i : Int) + 1 - domMin).toNat = i + 1 := by omega
    rw [eq0] at h0
    rw [eq1, rank_succ a.bits hi1, rank_succ b.bits hi2] at h1
    rw [hbase] at h0 h1
    cases ha_i : a.bits[i] <;> cases hb_i : b.bits[i]
    · rfl
    · simp [ha_i, hb_i] at h1; omega
    · simp [ha_i, hb_i] at h1; omega
    · rfl
  cases a; cases b
  simp_all

/-- Ordered dense composition is strictly associative on valid maps. -/
theorem dense_compose_assoc {a b c : DenseMap} (ha : a.Valid) (hb : b.Valid) (hc : c.Valid) :
    DenseMap.compose (DenseMap.compose a b) c = DenseMap.compose a (DenseMap.compose b c) := by
  obtain ⟨habV, habE⟩ := dense_compose_exact ha hb
  obtain ⟨hbcV, hbcE⟩ := dense_compose_exact hb hc
  obtain ⟨hlV, hlE⟩ := dense_compose_exact habV hc
  obtain ⟨hrV, hrE⟩ := dense_compose_exact ha hbcV
  apply dense_injective hlV hrV
  intro x hx
  have hax : InDom (a.eval x) := (dense_unitStep ha).range x hx
  rw [hlE x hx, habE x hx, hrE x hx, hbcE (a.eval x) hax]

/-! ### Sparse threshold representation and composition without replay -/

def StrictlyInc : List Int → Prop
  | [] => True
  | [_] => True
  | x :: y :: rest => x < y ∧ StrictlyInc (y :: rest)

theorem strictlyInc_head_lt {x : Int} {xs : List Int} (h : StrictlyInc (x :: xs)) :
    ∀ y ∈ xs, x < y := by
  induction xs generalizing x with
  | nil => intro _ hy; cases hy
  | cons z zs ih =>
    intro y hy
    obtain ⟨hxz, hrest⟩ := h
    rcases List.mem_cons.mp hy with rfl | hmem
    · exact hxz
    · exact Int.lt_trans hxz (ih hrest y hmem)

theorem strictlyInc_tail {x : Int} {xs : List Int} (h : StrictlyInc (x :: xs)) :
    StrictlyInc xs := by
  cases xs with
  | nil => trivial
  | cons _ _ => exact h.2

theorem strictlyInc_index_mono {ts : List Int} (h : StrictlyInc ts) {i j : Nat}
    (hij : i < j) (hj : j < ts.length) : ts[i] < ts[j] := by
  induction ts generalizing i j with
  | nil => simp at hj
  | cons x xs ih =>
    cases i with
    | zero =>
      cases j with
      | zero => omega
      | succ j =>
        simp only [List.getElem_cons_zero, List.getElem_cons_succ]
        exact strictlyInc_head_lt h _ (List.getElem_mem _)
    | succ i =>
      cases j with
      | zero => omega
      | succ j =>
        simp only [List.getElem_cons_succ]
        exact ih (strictlyInc_tail h) (by omega) (by simp at hj; omega)

def upperBound (ts : List Int) (x : Int) : Nat :=
  ts.countP (fun t => decide (t ≤ x))

theorem upperBound_le_length (ts : List Int) (x : Int) :
    upperBound ts x ≤ ts.length := List.countP_le_length

theorem upperBound_step {ts : List Int} (h : StrictlyInc ts) (x : Int) :
    upperBound ts (x + 1) = upperBound ts x + if (x + 1) ∈ ts then 1 else 0 := by
  induction ts with
  | nil => simp [upperBound]
  | cons t ts ih =>
    have ih' := ih (strictlyInc_tail h)
    have hgt := strictlyInc_head_lt h
    simp only [upperBound, List.countP_cons, List.mem_cons] at ih' ⊢
    by_cases heq : x + 1 = t
    · have hnotin : x + 1 ∉ ts := fun mem => Int.lt_irrefl _ (heq ▸ hgt _ mem)
      have h1 : decide (t ≤ x + 1) = true := decide_eq_true (by omega)
      have h2 : decide (t ≤ x) = false := decide_eq_false (by omega)
      rw [h1, h2]
      simp only [heq, true_or, ↓reduceIte, Bool.false_eq_true, Nat.add_zero]
      rw [heq] at hnotin ih'
      simp only [hnotin, ↓reduceIte, Nat.add_zero] at ih'
      omega
    · have hsame : decide (t ≤ x + 1) = decide (t ≤ x) := by
        by_cases hle : t ≤ x
        · simp [hle, show t ≤ x + 1 by omega]
        · simp [hle, show ¬ (t ≤ x + 1) by omega]
      simp only [heq, false_or, hsame] at ih' ⊢
      split <;> omega

theorem upperBound_iff {ts : List Int} (h : StrictlyInc ts) (x : Int) (k : Nat)
    (hk : k < ts.length) :
    k < upperBound ts x ↔ ts[k] ≤ x := by
  induction ts generalizing k with
  | nil => simp at hk
  | cons t ts ih =>
    have hgt := strictlyInc_head_lt h
    simp only [upperBound, List.countP_cons]
    cases k with
    | zero =>
      simp only [List.getElem_cons_zero]
      by_cases htx : t ≤ x
      · simp [htx]
      · have hzero : ts.countP (fun u => decide (u ≤ x)) = 0 := by
          rw [List.countP_eq_zero]
          intro u hu
          have hlt := hgt u hu
          simp [show ¬ (u ≤ x) by omega]
        simp [htx, hzero]
    | succ k =>
      simp only [List.getElem_cons_succ]
      have hk' : k < ts.length := by simp at hk; omega
      have hlt : t < ts[k] := hgt _ (List.getElem_mem hk')
      by_cases htx : t ≤ x
      · simp only [decide_eq_true htx, ↓reduceIte]
        have := ih (strictlyInc_tail h) k hk'
        unfold upperBound at this
        omega
      · simp only [decide_eq_false htx, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
        have hzero : ts.countP (fun u => decide (u ≤ x)) = 0 := by
          rw [List.countP_eq_zero]
          intro u hu
          have hlu := hgt u hu
          simp [show ¬ (u ≤ x) by omega]
        rw [hzero]
        omega

/-- Sparse threshold summary: `base = f(-32768)` and sorted input thresholds
    where `f` jumps by +1. -/
structure SparseMap where
  base : Int
  thresholds : List Int
  deriving Repr, DecidableEq

def SparseMap.width (s : SparseMap) : Nat := s.thresholds.length

def SparseMap.Valid (s : SparseMap) : Prop :=
  StrictlyInc s.thresholds ∧
  (∀ t ∈ s.thresholds, domMin < t ∧ t ≤ domMax) ∧
  domMin ≤ s.base ∧ s.base + (s.thresholds.length : Int) ≤ domMax

def SparseMap.eval (s : SparseMap) (x : Int) : Int :=
  s.base + (upperBound s.thresholds x : Int)

theorem sparse_unitStep {s : SparseMap} (hs : s.Valid) : UnitStep s.eval where
  range x _ := by
    obtain ⟨_, _, hbase, htop⟩ := hs
    unfold SparseMap.eval InDom
    have hle := upperBound_le_length s.thresholds x
    omega
  step x _ _ := by
    obtain ⟨hinc, _, _, _⟩ := hs
    unfold SparseMap.eval
    rw [upperBound_step hinc x]
    split <;> omega

theorem sparse_eval_min {s : SparseMap} (hs : s.Valid) : s.eval domMin = s.base := by
  obtain ⟨_, hmem, _, _⟩ := hs
  unfold SparseMap.eval upperBound
  have hz : s.thresholds.countP (fun t => decide (t ≤ domMin)) = 0 := by
    rw [List.countP_eq_zero]
    intro t ht
    have := (hmem t ht).1
    simp [show ¬ (t ≤ domMin) by omega]
  rw [hz]
  omega

theorem sparse_eval_max {s : SparseMap} (hs : s.Valid) :
    s.eval domMax = s.base + (s.thresholds.length : Int) := by
  obtain ⟨_, hmem, _, _⟩ := hs
  unfold SparseMap.eval upperBound
  have hall : s.thresholds.countP (fun t => decide (t ≤ domMax)) = s.thresholds.length := by
    rw [List.countP_eq_length]
    intro t ht
    exact decide_eq_true (hmem t ht).2
  rw [hall]

/-- Backward single-step threshold rule `τ_f(y)` matching S4 lines 214–218. -/
def tauStep (a b y : Int) : Int :=
  if y ≤ domMin then domMin
  else if y > domMax then domMax + 1
  else if a = 0 then (if b ≥ y then domMin else domMax + 1)
  else
    let q := -((-((y - b) * denom)) / a)
    min (domMax + 1) (max domMin q)

theorem ceil_div_iff {z a x : Int} (ha : 0 < a) :
    -((-z) / a) ≤ x ↔ z ≤ a * x := by
  have r1 := Int.emod_nonneg (-z) (by omega : a ≠ 0)
  have r2 := Int.emod_lt_of_pos (-z) ha
  have eq := Int.emod_add_mul_ediv (-z) a
  constructor
  · intro h
    have mul := Int.mul_le_mul_of_nonneg_left (show -x ≤ (-z) / a by omega) (Int.le_of_lt ha)
    rw [Int.mul_neg] at mul
    omega
  · intro h
    apply Classical.byContradiction
    intro hlt
    have le : (-z) / a ≤ -x - 1 := by omega
    have mul := Int.mul_le_mul_of_nonneg_left le (Int.le_of_lt ha)
    rw [Int.mul_sub, Int.mul_neg, Int.mul_one] at mul
    omega

/-- Exact Galois connection for `tauStep`: `laneStep a b x ≥ y ↔ tauStep a b y ≤ x`. -/
theorem tauStep_iff {a b x y : Int} (ha0 : 0 ≤ a) (hx : InDom x) (hy : InDom y) :
    y ≤ laneStep a b x ↔ tauStep a b y ≤ x := by
  unfold InDom at hx hy
  unfold tauStep laneStep clamp16
  by_cases hyMin : y ≤ domMin
  · simp only [hyMin, ↓reduceIte]
    have h1 : domMin ≤ min domMax (max domMin ((a * x) / denom + b)) := by unfold domMin domMax; omega
    omega
  · have hyGt : ¬ (y > domMax) := by omega
    simp only [hyMin, hyGt, ↓reduceIte]
    have hclamp : y ≤ min domMax (max domMin ((a * x) / denom + b)) ↔ y ≤ (a * x) / denom + b := by
      unfold domMin domMax at *; omega
    rw [hclamp]
    by_cases ha : a = 0
    · subst ha
      have hz : (0 * x) / denom + b = b := by simp
      rw [hz]
      simp only [↓reduceIte]
      by_cases hby : y ≤ b
      · simp only [ge_iff_le, hby, ↓reduceIte, true_iff]
        exact hx.1
      · simp only [ge_iff_le, hby, ↓reduceIte, false_iff]
        omega
    · have haPos : 0 < a := by omega
      simp only [ha, ↓reduceIte]
      have hd : (0 : Int) < denom := by decide
      have hdiv : y - b ≤ (a * x) / denom ↔ (y - b) * denom ≤ a * x := by
        have r1 := Int.emod_nonneg (a * x) (by omega : denom ≠ 0)
        have r2 := Int.emod_lt_of_pos (a * x) hd
        have eq := Int.emod_add_mul_ediv (a * x) denom
        constructor
        · intro h
          have mul := Int.mul_le_mul_of_nonneg_right h (Int.le_of_lt hd)
          rw [Int.mul_comm ((a * x) / denom) denom] at mul
          omega
        · intro h
          apply Classical.byContradiction
          intro hlt
          have le : (a * x) / denom + 1 ≤ y - b := by omega
          have mul := Int.mul_le_mul_of_nonneg_right le (Int.le_of_lt hd)
          rw [Int.add_mul, Int.one_mul, Int.mul_comm ((a * x) / denom) denom] at mul
          omega
      have hceil := ceil_div_iff (z := (y - b) * denom) (x := x) haPos
      have hmin : min (domMax + 1) (max domMin (-((-((y - b) * denom)) / a))) ≤ x ↔
          -((-((y - b) * denom)) / a) ≤ x := by omega
      rw [hmin, hceil, ← hdiv]
      omega

/-- Sparse composition WITHOUT replaying steps (S4 lines 230–233):
    `base = later.eval (earlier.base)` and for each `t ∈ later.thresholds`
    with `l < t ≤ h`, gather `earlier.thresholds[t - l - 1]`. -/
def SparseMap.compose (earlier later : SparseMap) : SparseMap :=
  let l := earlier.base
  let h := earlier.base + (earlier.thresholds.length : Int)
  let slice := later.thresholds.filter fun t => decide (l < t ∧ t ≤ h)
  ⟨later.eval l, slice.map fun t => earlier.thresholds.getD (t - l - 1).toNat domMin⟩

theorem strictlyInc_filter {ts : List Int} (h : StrictlyInc ts) (p : Int → Bool) :
    StrictlyInc (ts.filter p) := by
  induction ts with
  | nil => simp [StrictlyInc]
  | cons x xs ih =>
    simp only [List.filter_cons]
    split
    · cases hfx : xs.filter p with
      | nil => trivial
      | cons y ys =>
        have hyMem : y ∈ xs := (List.mem_filter.mp (hfx ▸ List.mem_cons_self ..)).1
        refine ⟨strictlyInc_head_lt h y hyMem, ?_⟩
        rw [← hfx]
        exact ih (strictlyInc_tail h)
    · exact ih (strictlyInc_tail h)

theorem strictlyInc_map {ts : List Int} (h : StrictlyInc ts) {f : Int → Int}
    (mono : ∀ x ∈ ts, ∀ y ∈ ts, x < y → f x < f y) :
    StrictlyInc (ts.map f) := by
  induction ts with
  | nil => simp [StrictlyInc]
  | cons x xs ih =>
    cases xs with
    | nil => simp [StrictlyInc]
    | cons y ys =>
      simp only [List.map_cons, StrictlyInc]
      exact ⟨mono x (List.mem_cons_self ..) y (by simp) h.1,
        ih h.2 (fun a ha b hb => mono a (List.mem_cons_of_mem _ ha) b (List.mem_cons_of_mem _ hb))⟩

/-- Main S4 Sparse Composition Theorem:
    Composing two valid sparse maps without replaying steps produces a valid
    sparse map whose width never exceeds `min earlier.width later.width` and
    whose evaluation equals `later.eval (earlier.eval x)` on all of `[-32768, 32767]`. -/
theorem sparse_compose_exact {e l : SparseMap} (he : e.Valid) (hl : l.Valid) :
    let c := SparseMap.compose e l
    c.Valid ∧ c.width ≤ min e.width l.width ∧
    ∀ x, InDom x → c.eval x = l.eval (e.eval x) := by
  obtain ⟨heInc, heMem, heBase, heTop⟩ := he
  obtain ⟨hlInc, hlMem, hlBase, hlTop⟩ := hl
  let low := e.base
  let hi := e.base + (e.thresholds.length : Int)
  let slice := l.thresholds.filter fun t => decide (low < t ∧ t ≤ hi)
  have hSliceInc : StrictlyInc slice := strictlyInc_filter hlInc _
  have hSliceMem : ∀ t ∈ slice, low < t ∧ t ≤ hi := fun t ht =>
    of_decide_eq_true (List.mem_filter.mp ht).2
  have hSliceIdx : ∀ t ∈ slice, (t - low - 1).toNat < e.thresholds.length := by
    intro t ht
    have ⟨h1, h2⟩ := hSliceMem t ht
    omega
  have hGet : ∀ t (ht : t ∈ slice),
      e.thresholds.getD (t - low - 1).toNat domMin = e.thresholds[(t - low - 1).toNat]'(hSliceIdx t ht) := by
    intro t ht
    simp only [List.getD, List.getElem?_eq_getElem (hSliceIdx t ht), Option.getD_some]
  have hEval : ∀ x, InDom x → (SparseMap.compose e l).eval x = l.eval (e.eval x) := by
    intro x _
    unfold SparseMap.compose SparseMap.eval upperBound
    dsimp only
    rw [List.countP_map]
    have hsplit : ∀ ts : List Int,
        (ts.filter (fun t => decide (low < t ∧ t ≤ hi))).countP
          (fun t => decide (e.thresholds.getD (t - low - 1).toNat domMin ≤ x)) +
        ts.countP (fun t => decide (t ≤ low)) =
        ts.countP (fun t => decide (t ≤ e.base + (upperBound e.thresholds x : Int))) := by
      intro ts
      induction ts with
      | nil => simp
      | cons t ts ih =>
        have hubLe : upperBound e.thresholds x ≤ e.thresholds.length := upperBound_le_length _ _
        simp only [List.filter_cons, List.countP_cons]
        by_cases hlow : t ≤ low
        · have hfilt : decide (low < t ∧ t ≤ hi) = false := decide_eq_false (by omega)
          have hle : t ≤ e.base + (upperBound e.thresholds x : Int) := by omega
          simp only [hfilt, Bool.false_eq_true, ↓reduceIte, decide_eq_true hlow, decide_eq_true hle]
          omega
        · by_cases hhi : t ≤ hi
          · have hfilt : decide (low < t ∧ t ≤ hi) = true := decide_eq_true ⟨by omega, hhi⟩
            have hlt : (t - low - 1).toNat < e.thresholds.length := by omega
            have hgetT : e.thresholds.getD (t - low - 1).toNat domMin = e.thresholds[(t - low - 1).toNat]'hlt := by
              simp only [List.getD, List.getElem?_eq_getElem hlt, Option.getD_some]
            have hiff : e.thresholds[(t - low - 1).toNat]'hlt ≤ x ↔
                t ≤ e.base + (upperBound e.thresholds x : Int) := by
              rw [← upperBound_iff heInc x (t - low - 1).toNat hlt]
              omega
            simp only [hfilt, ↓reduceIte, List.countP_cons, hgetT, decide_eq_false hlow,
              Bool.false_eq_true, Nat.add_zero]
            have hdec : decide (e.thresholds[(t - low - 1).toNat]'hlt ≤ x) =
                decide (t ≤ e.base + (upperBound e.thresholds x : Int)) := by
              by_cases h1 : e.thresholds[(t - low - 1).toNat]'hlt ≤ x
              · rw [decide_eq_true h1, decide_eq_true (hiff.mp h1)]
              · rw [decide_eq_false h1, decide_eq_false (fun h2 => h1 (hiff.mpr h2))]
            rw [hdec]
            omega
          · have hfilt : decide (low < t ∧ t ≤ hi) = false := decide_eq_false (by omega)
            have hnot : ¬ (t ≤ e.base + (upperBound e.thresholds x : Int)) := by omega
            simp only [hfilt, Bool.false_eq_true, ↓reduceIte, decide_eq_false hlow,
              decide_eq_false hnot, Nat.add_zero]
            exact ih
    have hs := hsplit l.thresholds
    change l.base + (l.thresholds.countP (fun t => decide (t ≤ low)) : Int) +
      ((slice.countP fun t => decide (e.thresholds.getD (t - low - 1).toNat domMin ≤ x)) : Int) =
      l.base + (l.thresholds.countP fun t => decide (t ≤ e.base + (upperBound e.thresholds x : Int)) : Int)
    dsimp only [slice]
    omega
  have hIncC : StrictlyInc (SparseMap.compose e l).thresholds := by
    unfold SparseMap.compose
    dsimp only
    apply strictlyInc_map hSliceInc
    intro a ha b hb hab
    rw [hGet a ha, hGet b hb]
    have ha' := hSliceMem a ha
    have hb' := hSliceMem b hb
    exact strictlyInc_index_mono heInc (by omega) (hSliceIdx b hb)
  have hMemC : ∀ t ∈ (SparseMap.compose e l).thresholds, domMin < t ∧ t ≤ domMax := by
    intro t ht
    unfold SparseMap.compose at ht
    obtain ⟨u, hu, rfl⟩ := List.mem_map.mp ht
    rw [hGet u hu]
    exact heMem _ (List.getElem_mem (hSliceIdx u hu))
  have hBaseRange : InDom (l.eval low) :=
    (sparse_unitStep ⟨hlInc, hlMem, hlBase, hlTop⟩).range low ⟨heBase, by omega⟩
  have hMaxEval := hEval domMax (by unfold InDom domMin domMax; omega)
  have hMaxRange : InDom (l.eval (e.eval domMax)) :=
    (sparse_unitStep ⟨hlInc, hlMem, hlBase, hlTop⟩).range _
      ((sparse_unitStep ⟨heInc, heMem, heBase, heTop⟩).range domMax (by unfold InDom domMin domMax; omega))
  have hCMax : (SparseMap.compose e l).eval domMax =
      (SparseMap.compose e l).base + ((SparseMap.compose e l).thresholds.length : Int) := by
    unfold SparseMap.eval upperBound
    have hall : (SparseMap.compose e l).thresholds.countP (fun t => decide (t ≤ domMax)) =
        (SparseMap.compose e l).thresholds.length := by
      rw [List.countP_eq_length]
      intro t ht
      exact decide_eq_true (hMemC t ht).2
    rw [hall]
  have hValidC : (SparseMap.compose e l).Valid :=
    ⟨hIncC, hMemC, hBaseRange.1, by rw [← hCMax, hMaxEval]; exact hMaxRange.2⟩
  have hWidthL : (SparseMap.compose e l).width ≤ l.width := by
    unfold SparseMap.compose SparseMap.width
    simp only [List.length_map]
    exact List.length_filter_le ..
  have hWidthE : (SparseMap.compose e l).width ≤ e.width := by
    have hEMin := sparse_eval_min ⟨heInc, heMem, heBase, heTop⟩
    have hEMax := sparse_eval_max ⟨heInc, heMem, heBase, heTop⟩
    have hCMin := sparse_eval_min hValidC
    have hLE := (unitStep_mono (sparse_unitStep ⟨hlInc, hlMem, hlBase, hlTop⟩)
      (x := e.eval domMin) (y := e.eval domMax)
      (by rw [hEMin]; exact heBase) (by rw [hEMin, hEMax]; omega)
      (by rw [hEMax]; exact heTop)).2
    have hEvalMin := hEval domMin (by unfold InDom domMin domMax; omega)
    unfold SparseMap.width
    omega
  exact ⟨hValidC, Nat.le_min.mpr ⟨hWidthE, hWidthL⟩, hEval⟩

theorem sparse_dense_equiv {s : SparseMap} (hs : s.Valid) :
    let d := denseOfFn s.eval
    d.Valid ∧ ∀ x, InDom x → d.eval x = s.eval x :=
  denseOfFn_eval (sparse_unitStep hs)

/-! ### Sharp output width contraction bound (<= 481 after 2,642 steps) -/

def widthStep (w : Nat) : Nat := (32700 * w + 32767) / 32768

theorem laneStep_width_bound {a b lo hi : Int} (ha0 : 0 ≤ a) (ha1 : a ≤ maxA)
    (hle : lo ≤ hi) :
    (laneStep a b hi - laneStep a b lo).toNat ≤ widthStep (hi - lo).toNat := by
  unfold laneStep maxA widthStep denom at *
  have hd : (0 : Int) < 32768 := by decide
  have r1 := Int.emod_nonneg (a * lo) (by omega : (32768 : Int) ≠ 0)
  have r2 := Int.emod_lt_of_pos (a * lo) hd
  have e1 := Int.emod_add_mul_ediv (a * lo) 32768
  have r3 := Int.emod_nonneg (a * hi) (by omega : (32768 : Int) ≠ 0)
  have r4 := Int.emod_lt_of_pos (a * hi) hd
  have e2 := Int.emod_add_mul_ediv (a * hi) 32768
  have hmono : (a * lo) / 32768 ≤ (a * hi) / 32768 := by
    have hmul : a * lo ≤ a * hi := Int.mul_le_mul_of_nonneg_left hle ha0
    apply Classical.byContradiction
    intro hlt
    have gt : (a * hi) / 32768 + 1 ≤ (a * lo) / 32768 := by omega
    have m := Int.mul_le_mul_of_nonneg_left gt (Int.le_of_lt hd)
    rw [Int.mul_add, Int.mul_one] at m
    omega
  have hclamp : clamp16 ((a * hi) / 32768 + b) - clamp16 ((a * lo) / 32768 + b) ≤
      (a * hi) / 32768 - (a * lo) / 32768 := by
    unfold clamp16 domMin domMax
    omega
  have hdiv : (a * hi) / 32768 - (a * lo) / 32768 ≤ (32700 * (hi - lo) + 32767) / 32768 := by
    have hdiff : a * hi - a * lo = a * (hi - lo) := (Int.mul_sub a hi lo).symm
    have hmul : a * (hi - lo) ≤ 32700 * (hi - lo) :=
      Int.mul_le_mul_of_nonneg_right ha1 (by omega)
    have r5 := Int.emod_nonneg (32700 * (hi - lo) + 32767) (by omega : (32768 : Int) ≠ 0)
    have r6 := Int.emod_lt_of_pos (32700 * (hi - lo) + 32767) hd
    have e3 := Int.emod_add_mul_ediv (32700 * (hi - lo) + 32767) 32768
    apply Classical.byContradiction
    intro hlt
    have ge : (32700 * (hi - lo) + 32767) / 32768 + 1 ≤ (a * hi) / 32768 - (a * lo) / 32768 := by omega
    have m := Int.mul_le_mul_of_nonneg_left ge (Int.le_of_lt hd)
    rw [Int.mul_add, Int.mul_one, Int.mul_sub] at m
    omega
  have hnat : ((32700 * (hi - lo) + 32767) / 32768).toNat = (32700 * (hi - lo).toNat + 32767) / 32768 := by
    have hcast : hi - lo = ((hi - lo).toNat : Int) := by omega
    rw [hcast]
    omega
  omega

def iterateWidth : Nat → Nat → Nat
  | 0, w => w
  | n + 1, w => iterateWidth n (widthStep w)

private theorem iterateWidth_add (a b w : Nat) :
    iterateWidth (a + b) w = iterateWidth b (iterateWidth a w) := by
  induction a generalizing w with
  | zero => simp [iterateWidth]
  | succ a ih =>
    rw [Nat.succ_add, iterateWidth, iterateWidth, ih]

section
set_option maxRecDepth 2048
private theorem step100_1 : iterateWidth 100 65535 = 53288 := rfl
private theorem step100_2 : iterateWidth 100 53288 = 43337 := rfl
private theorem step100_3 : iterateWidth 100 43337 = 35254 := rfl
private theorem step100_4 : iterateWidth 100 35254 = 28686 := rfl
private theorem step100_5 : iterateWidth 100 28686 = 23350 := rfl
private theorem step100_6 : iterateWidth 100 23350 = 19016 := rfl
private theorem step100_7 : iterateWidth 100 19016 = 15494 := rfl
private theorem step100_8 : iterateWidth 100 15494 = 12634 := rfl
private theorem step100_9 : iterateWidth 100 12634 = 10309 := rfl
private theorem step100_10 : iterateWidth 100 10309 = 8420 := rfl
private theorem step100_11 : iterateWidth 100 8420 = 6886 := rfl
private theorem step100_12 : iterateWidth 100 6886 = 5640 := rfl
private theorem step100_13 : iterateWidth 100 5640 = 4629 := rfl
private theorem step100_14 : iterateWidth 100 4629 = 3803 := rfl
private theorem step100_15 : iterateWidth 100 3803 = 3141 := rfl
private theorem step100_16 : iterateWidth 100 3141 = 2599 := rfl
private theorem step100_17 : iterateWidth 100 2599 = 2161 := rfl
private theorem step100_18 : iterateWidth 100 2161 = 1802 := rfl
private theorem step100_19 : iterateWidth 100 1802 = 1502 := rfl
private theorem step100_20 : iterateWidth 100 1502 = 1283 := rfl
private theorem step100_21 : iterateWidth 100 1283 = 1083 := rfl
private theorem step100_22 : iterateWidth 100 1083 = 923 := rfl
private theorem step100_23 : iterateWidth 100 923 = 823 := rfl
private theorem step100_24 : iterateWidth 100 823 = 723 := rfl
private theorem step100_25 : iterateWidth 100 723 = 623 := rfl
private theorem step100_26 : iterateWidth 100 623 = 523 := rfl
private theorem step42_end : iterateWidth 42 523 = 481 := rfl
end

/-- After 2,642 qualifying steps, the worst-case output width contracts from
    65,535 to 481 and stabilizes there. -/
theorem width_contraction_2642 :
    iterateWidth 2642 65535 = 481 ∧ widthStep 481 = 481 := by
  constructor
  · have h : 2642 = 100 + 100 + 100 + 100 + 100 + 100 + 100 + 100 + 100 + 100 +
                    100 + 100 + 100 + 100 + 100 + 100 + 100 + 100 + 100 + 100 +
                    100 + 100 + 100 + 100 + 100 + 100 + 42 := rfl
    rw [h]
    simp only [iterateWidth_add,
      step100_1, step100_2, step100_3, step100_4, step100_5, step100_6, step100_7,
      step100_8, step100_9, step100_10, step100_11, step100_12, step100_13, step100_14,
      step100_15, step100_16, step100_17, step100_18, step100_19, step100_20, step100_21,
      step100_22, step100_23, step100_24, step100_25, step100_26, step42_end]
  · rfl

/-- Sharpness witness: with `a = 32700` and `b = 0`, every integer in
    `[-481, 0]` is a fixed point, so width 481 cannot be improved. -/
theorem width_sharp_witness (x : Int) (hx0 : -481 ≤ x) (hx1 : x ≤ 0) :
    laneStep 32700 0 x = x := by
  unfold laneStep clamp16 domMin domMax denom
  have hd : (0 : Int) < 32768 := by decide
  have hdiv : (32700 * x) / 32768 = x := by
    apply (Int.ediv_eq_iff_of_pos hd).mpr
    omega
  rw [hdiv]
  omega

/-! ### Fixed 548-byte Elias-Fano codec (S4 lines 237–239) -/

def efMaxCount : Nat := 481
def efLowBits : Nat := 7
def efHighBits : Nat := 992

theorem ef_bit_layout :
    16 + 9 + efMaxCount * efLowBits + efHighBits = 4384 ∧
    4384 = 137 * 32 ∧ 137 * 4 = 548 := by decide

structure EFFrame where
  base : Int
  count : Nat
  lows : List Nat
  highBits : List Bool
  deriving Repr, DecidableEq

def efPos (ts : List Int) : List Nat :=
  ts.zipIdx.map fun (t, i) => (t - domMin - 1).toNat / 128 + i

def encodeEF (s : SparseMap) : EFFrame :=
  let zs := s.thresholds.map fun t => (t - domMin - 1).toNat
  let lows := zs.map (· % 128) ++ List.replicate (efMaxCount - s.thresholds.length) 0
  let pos := efPos s.thresholds
  let highBits := (List.range efHighBits).map fun b => decide (b ∈ pos)
  ⟨s.base, s.thresholds.length, lows, highBits⟩

def setPositions (bits : List Bool) : List Nat :=
  (bits.zipIdx.filter (fun p => p.1)).map Prod.snd

def decodeEF (f : EFFrame) : Option SparseMap :=
  if domMin ≤ f.base ∧ f.count ≤ efMaxCount ∧ f.base + (f.count : Int) ≤ domMax ∧
      f.lows.length = efMaxCount ∧ f.highBits.length = efHighBits then
    let pos := setPositions f.highBits
    let usedLows := f.lows.take f.count
    let padLows := f.lows.drop f.count
    if pos.length == f.count &&
        usedLows.all (· < 128) &&
        padLows.all (· == 0) then
      let zs : List Nat := (pos.zipIdx.zip usedLows).map fun x =>
        128 * (x.1.1 - x.1.2) + x.2
      let ts : List Int := zs.map fun (z : Nat) => domMin + 1 + (z : Int)
      if zs.all (· < 65535) &&
          (List.range (ts.length - 1)).all (fun i => decide (ts.getD i 0 < ts.getD (i + 1) 0)) then
        some ⟨f.base, ts⟩
      else none
    else none
  else none

theorem efPos_strict_mono {ts : List Int} (hinc : StrictlyInc ts)
    (hmem : ∀ t ∈ ts, domMin < t ∧ t ≤ domMax) (hlen : ts.length ≤ efMaxCount) :
    (∀ i j (hi : i < ts.length) (hj : j < ts.length), i < j →
      (ts[i] - domMin - 1).toNat / 128 + i < (ts[j] - domMin - 1).toNat / 128 + j) ∧
    (∀ i (hi : i < ts.length), (ts[i] - domMin - 1).toNat / 128 + i < efHighBits) := by
  constructor
  · intro i j hi hj hij
    have hlt := strictlyInc_index_mono hinc hij hj
    have h0 := hmem _ (List.getElem_mem hi)
    have h1 := hmem _ (List.getElem_mem hj)
    have hle : (ts[i] - domMin - 1).toNat ≤ (ts[j] - domMin - 1).toNat := by omega
    have hdiv := Nat.div_le_div_right (c := 128) hle
    omega
  · intro i hi
    have h0 := hmem _ (List.getElem_mem hi)
    have hle : (ts[i] - domMin - 1).toNat ≤ 65534 := by unfold domMin domMax at *; omega
    unfold efMaxCount efHighBits at *
    omega

private theorem range_map_split (start d k : Nat) :
    (List.range (d + 1 + k)).map (start + ·) =
    (List.range d).map (start + ·) ++ (start + d) :: (List.range k).map ((start + d + 1) + ·) := by
  induction k with
  | zero =>
    simp [List.range_succ]
  | succ k ih =>
    rw [show d + 1 + (k + 1) = (d + 1 + k) + 1 by omega, List.range_succ, List.map_append,
      List.map_singleton, ih, List.range_succ, List.map_append, List.map_singleton]
    simp only [List.append_assoc, List.cons_append, show start + (d + 1 + k) = start + d + 1 + k by omega]

private theorem range_filter_sorted :
    ∀ (ps : List Nat) (start n : Nat),
      (∀ i j (hi : i < ps.length) (hj : j < ps.length), i < j → ps[i] < ps[j]) →
      (∀ p ∈ ps, start ≤ p ∧ p < start + n) →
      ((List.range n).map (start + ·)).filter (fun b => decide (b ∈ ps)) = ps := by
  intro ps
  induction ps with
  | nil =>
    intro start n _ _
    rw [List.filter_eq_nil_iff]
    intro _ _
    simp
  | cons x xs ih =>
    intro start n hmono hbounds
    have hx := hbounds x (List.mem_cons_self ..)
    have hxLt : ∀ y ∈ xs, x < y := by
      intro y hy
      obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hy
      have h := hmono 0 (i + 1) (by simp) (by simp; omega) (by omega)
      simpa using h
    have hxsMono : ∀ i j (hi : i < xs.length) (hj : j < xs.length), i < j → xs[i] < xs[j] := by
      intro i j hi hj hij
      have h := hmono (i + 1) (j + 1) (by simp; omega) (by simp; omega) (by omega)
      simpa using h
    let d := x - start
    have hn : n = d + 1 + (start + n - (x + 1)) := by omega
    have hsd : start + d = x := by omega
    have hsplit : (List.range n).map (start + ·) =
        ((List.range d).map (start + ·)) ++ x :: ((List.range (start + n - (x + 1))).map ((x + 1) + ·)) := by
      conv => lhs; rw [hn, range_map_split, hsd]
    have hleft : ((List.range d).map (start + ·)).filter (fun b => decide (b ∈ x :: xs)) = [] := by
      rw [List.filter_eq_nil_iff]
      intro b hb
      obtain ⟨k, hk, rfl⟩ := List.mem_map.mp hb
      have hklt := List.mem_range.mp hk
      simp only [List.mem_cons, decide_eq_true_eq, not_or]
      refine ⟨by omega, fun mem => ?_⟩
      have := hxLt _ mem
      omega
    have hright : ((List.range (start + n - (x + 1))).map ((x + 1) + ·)).filter
        (fun b => decide (b ∈ x :: xs)) =
        ((List.range (start + n - (x + 1))).map ((x + 1) + ·)).filter (fun b => decide (b ∈ xs)) := by
      apply List.filter_congr
      intro b hb
      obtain ⟨k, _, rfl⟩ := List.mem_map.mp hb
      have hne : (x + 1) + k ≠ x := by omega
      simp [hne]
    rw [hsplit, List.filter_append, List.filter_cons, hleft, List.nil_append]
    have hxMem : decide (x ∈ x :: xs) = true := decide_eq_true (List.mem_cons_self ..)
    rw [hxMem]
    simp only [↓reduceIte]
    have hrec := ih (x + 1) (start + n - (x + 1)) hxsMono (fun y hy => by
      have h1 := hxLt y hy
      have h2 := hbounds y (List.mem_cons_of_mem _ hy)
      omega)
    rw [hright, hrec]

private theorem setPositions_range_map (n : Nat) (ps : List Nat)
    (hinc : ∀ i j (hi : i < ps.length) (hj : j < ps.length), i < j → ps[i] < ps[j])
    (hlt : ∀ p ∈ ps, p < n) :
    setPositions ((List.range n).map fun b => decide (b ∈ ps)) = ps := by
  have hzip : ∀ (m : Nat) (p : Nat → Bool),
      setPositions ((List.range m).map p) = (List.range m).filter p := by
    intro m p
    unfold setPositions
    have aux : ∀ (l : List Nat) (off : Nat),
        (∀ i (hi : i < l.length), l[i] = off + i) →
        (((l.map p).zipIdx off).filter (fun q => q.1)).map Prod.snd = l.filter p := by
      intro l
      induction l with
      | nil => intro _ _; simp
      | cons a l ih =>
        intro off hoff
        have ha : a = off := by
          have h0 := hoff 0 (by simp)
          simpa using h0
        have htail : ∀ i (hi : i < l.length), l[i] = (off + 1) + i := by
          intro i hi
          have h := hoff (i + 1) (by simp; omega)
          simp only [List.getElem_cons_succ] at h
          omega
        simp only [List.map_cons, List.zipIdx_cons, List.filter_cons]
        cases hpa : p a with
        | false =>
          simp only [Bool.false_eq_true, ↓reduceIte]
          exact ih (off + 1) htail
        | true =>
          simp only [↓reduceIte, List.map_cons, ha]
          exact congrArg (off :: ·) (ih (off + 1) htail)
    exact aux (List.range m) 0 (fun i hi => by simp)
  rw [hzip]
  have h0 : List.range n = (List.range n).map (0 + ·) := by simp
  rw [h0]
  exact range_filter_sorted ps 0 n hinc (fun p hp => ⟨Nat.zero_le _, by simpa using hlt p hp⟩)

/-- Exact round-trip soundness for the fixed 548-byte Elias-Fano codec:
    every valid `SparseMap` with `width ≤ 481` round-trips identically. -/
theorem ef_roundtrip {s : SparseMap} (hs : s.Valid) (hcap : s.width ≤ efMaxCount) :
    decodeEF (encodeEF s) = some s := by
  obtain ⟨hinc, hmem, hbase, htop⟩ := hs
  obtain ⟨hposMono, hposLt⟩ := efPos_strict_mono hinc hmem hcap
  have hPosLen : (efPos s.thresholds).length = s.thresholds.length := by simp [efPos]
  have hPosInc : ∀ i j (hi : i < (efPos s.thresholds).length) (hj : j < (efPos s.thresholds).length),
      i < j → (efPos s.thresholds)[i] < (efPos s.thresholds)[j] := by
    intro i j hi hj hij
    rw [hPosLen] at hi hj
    simp only [efPos, List.getElem_map, List.getElem_zipIdx, Nat.zero_add]
    exact hposMono i j hi hj hij
  have hPosBound : ∀ p ∈ efPos s.thresholds, p < efHighBits := by
    intro p hp
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hp
    rw [hPosLen] at hi
    simp only [efPos, List.getElem_map, List.getElem_zipIdx, Nat.zero_add]
    exact hposLt i hi
  have hSetPos : setPositions (encodeEF s).highBits = efPos s.thresholds := by
    unfold encodeEF
    dsimp only
    exact setPositions_range_map efHighBits (efPos s.thresholds) hPosInc hPosBound
  have hLowsLen : (encodeEF s).lows.length = efMaxCount := by
    simp [encodeEF]
    unfold SparseMap.width at hcap
    omega
  have hHighLen : (encodeEF s).highBits.length = efHighBits := by simp [encodeEF]
  have hTakeLows : (encodeEF s).lows.take s.thresholds.length =
      (s.thresholds.map fun t => (t - domMin - 1).toNat).map (· % 128) := by
    unfold encodeEF; dsimp only; rw [List.take_left' (by simp)]
  have hDropLows : (encodeEF s).lows.drop s.thresholds.length =
      List.replicate (efMaxCount - s.thresholds.length) 0 := by
    unfold encodeEF; dsimp only; rw [List.drop_left' (by simp)]
  have hRecoverZ : (((efPos s.thresholds).zipIdx.zip
      ((s.thresholds.map fun t => (t - domMin - 1).toNat).map (· % 128))).map
      fun x => 128 * (x.1.1 - x.1.2) + x.2) =
      s.thresholds.map fun t => (t - domMin - 1).toNat := by
    apply List.ext_getElem (by simp [efPos])
    intro i hi1 hi2
    simp only [List.length_map] at hi2
    simp only [List.getElem_map, List.getElem_zip, List.getElem_zipIdx, efPos, Nat.zero_add,
      Nat.add_sub_cancel]
    exact Nat.div_add_mod _ 128
  have hRecoverT : (s.thresholds.map fun t => (t - domMin - 1).toNat).map
      (fun (z : Nat) => domMin + 1 + (z : Int)) = s.thresholds := by
    rw [List.map_map]
    conv => rhs; rw [← List.map_id (l := s.thresholds)]
    apply List.map_congr_left
    intro t ht
    have h0 := (hmem t ht).1
    simp only [Function.comp_apply, id_eq]
    omega
  have hZBound : (s.thresholds.map fun t => (t - domMin - 1).toNat).all (· < 65535) = true := by
    rw [List.all_eq_true]
    intro z hz
    obtain ⟨t, ht, rfl⟩ := List.mem_map.mp hz
    have ⟨h0, h1⟩ := hmem t ht
    simp only [decide_eq_true_eq]
    unfold domMin domMax at *
    omega
  have hIncCheck : (List.range (s.thresholds.length - 1)).all
      (fun i => decide (s.thresholds.getD i 0 < s.thresholds.getD (i + 1) 0)) = true := by
    rw [List.all_eq_true]
    intro i hi
    have hilt : i < s.thresholds.length - 1 := List.mem_range.mp hi
    simp only [decide_eq_true_eq, List.getD,
      List.getElem?_eq_getElem (show i < s.thresholds.length by omega),
      List.getElem?_eq_getElem (show i + 1 < s.thresholds.length by omega),
      Option.getD_some]
    exact strictlyInc_index_mono hinc (by omega) (by omega)
  have hUsedLows : ((s.thresholds.map fun t => (t - domMin - 1).toNat).map (· % 128)).all (· < 128) = true := by
    rw [List.all_eq_true]
    intro lo hlo
    obtain ⟨_, _, rfl⟩ := List.mem_map.mp hlo
    exact decide_eq_true (Nat.mod_lt _ (by decide))
  have hPadLows : (List.replicate (efMaxCount - s.thresholds.length) 0).all (· == 0) = true := by
    rw [List.all_eq_true]
    intro x hx
    rw [List.eq_of_mem_replicate hx]
    rfl
  unfold decodeEF
  have hGuard1 : domMin ≤ (encodeEF s).base ∧ (encodeEF s).count ≤ efMaxCount ∧
      (encodeEF s).base + ((encodeEF s).count : Int) ≤ domMax ∧
      (encodeEF s).lows.length = efMaxCount ∧ (encodeEF s).highBits.length = efHighBits :=
    ⟨hbase, hcap, htop, hLowsLen, hHighLen⟩
  rw [ite_eq_left hGuard1]
  dsimp only
  have hCountEq : (encodeEF s).count = s.thresholds.length := rfl
  have hBaseEq : (encodeEF s).base = s.base := rfl
  rw [hSetPos, hCountEq, hPosLen, hTakeLows, hDropLows, beq_self_eq_true, hUsedLows, hPadLows]
  simp only [Bool.and_self, ↓reduceIte]
  rw [hRecoverZ]
  rw [hRecoverT]
  rw [hZBound]
  rw [hIncCheck]
  rw [hBaseEq]
  rfl

theorem ef_injective {a b : SparseMap} (ha : a.Valid) (hb : b.Valid)
    (hca : a.width ≤ efMaxCount) (hcb : b.width ≤ efMaxCount)
    (eq : encodeEF a = encodeEF b) : a = b := by
  have h := congrArg decodeEF eq
  rw [ef_roundtrip ha hca, ef_roundtrip hb hcb] at h
  exact Option.some.inj h

/-! ### Reset, held-tick exactness, and causal cost preservation -/

inductive LaneEvent where
  | step (a b : Int)
  | hold
  | reset (v : Int)
  deriving Repr, DecidableEq

def LaneEvent.Valid : LaneEvent → Prop
  | .step a _ => 0 ≤ a ∧ a ≤ denom
  | .hold => True
  | .reset v => InDom v

def evalEvent (x : Int) : LaneEvent → Int
  | .step a b => laneStep a b x
  | .hold => x
  | .reset v => v

def replayEvents (x : Int) (es : List LaneEvent) : Int :=
  es.foldl evalEvent x

def sparseOfEvent : LaneEvent → SparseMap
  | .hold => ⟨domMin, (List.range domWidth).map fun (i : Nat) => domMin + 1 + (i : Int)⟩
  | .reset v => ⟨v, []⟩
  | .step a b =>
    let lo := laneStep a b domMin
    let hi := laneStep a b domMax
    let k := (hi - lo).toNat
    ⟨lo, (List.range k).map fun (i : Nat) => tauStep a b (lo + 1 + (i : Int))⟩

def sparseId : SparseMap := sparseOfEvent .hold

private theorem strictlyInc_of_getElem {ts : List Int}
    (h : ∀ i (hi : i + 1 < ts.length), ts[i] < ts[i + 1]) : StrictlyInc ts := by
  induction ts with
  | nil => trivial
  | cons x xs ih =>
    cases xs with
    | nil => trivial
    | cons y ys =>
      refine ⟨h 0 (by simp), ih ?_⟩
      intro i hi
      exact h (i + 1) (by simp at hi ⊢; omega)

private theorem sparseRange_valid (n : Nat) (lo : Int)
    (hlo : domMin ≤ lo) (hhi : lo + (n : Int) ≤ domMax) :
    (SparseMap.mk lo ((List.range n).map fun (i : Nat) => lo + 1 + (i : Int))).Valid := by
  refine ⟨?_, ?_, hlo, ?_⟩
  · apply strictlyInc_of_getElem
    intro i hi
    simp only [List.length_map, List.length_range] at hi
    simp only [List.getElem_map, List.getElem_range]
    omega
  · intro t ht
    obtain ⟨i, hi, rfl⟩ := List.mem_map.mp ht
    have hilt := List.mem_range.mp hi
    omega
  · simp only [List.length_map, List.length_range]
    exact hhi

theorem sparseId_exact : sparseId.Valid ∧ ∀ x, InDom x → sparseId.eval x = x := by
  have hValid : sparseId.Valid :=
    sparseRange_valid domWidth domMin (Int.le_refl _) (by unfold domMin domMax domWidth; omega)
  refine ⟨hValid, ?_⟩
  intro x hx
  have aux : ∀ (n : Nat) (s y : Int), s ≤ y + 1 → y ≤ s + (n : Int) - 1 →
      upperBound ((List.range n).map fun (i : Nat) => s + (i : Int)) y = (y + 1 - s).toNat := by
    intro n
    induction n with
    | zero => intro s y h0 h1; simp [upperBound]; omega
    | succ n ih =>
      intro s y h0 h1
      rw [List.range_succ, List.map_append, List.map_singleton]
      unfold upperBound
      rw [List.countP_append, List.countP_cons, List.countP_nil]
      by_cases hlast : s + (n : Int) ≤ y
      · have hall : ((List.range n).map fun (i : Nat) => s + (i : Int)).countP (fun t => decide (t ≤ y)) =
            ((List.range n).map fun (i : Nat) => s + (i : Int)).length := by
          rw [List.countP_eq_length]
          intro t ht
          obtain ⟨i, hi, rfl⟩ := List.mem_map.mp ht
          have := List.mem_range.mp hi
          exact decide_eq_true (by omega)
        simp only [List.length_map, List.length_range] at hall
        rw [hall, decide_eq_true hlast]
        simp only [↓reduceIte]
        omega
      · rw [decide_eq_false hlast]
        simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
        have := ih s y h0 (by omega)
        unfold upperBound at this
        omega
  unfold sparseId sparseOfEvent SparseMap.eval
  dsimp only
  rw [aux domWidth (domMin + 1) x (by unfold InDom at hx; omega)
    (by unfold InDom domMin domMax domWidth at *; omega)]
  unfold InDom at hx
  omega

theorem sparseReset_exact {v : Int} (hv : InDom v) :
    (sparseOfEvent (.reset v)).Valid ∧ ∀ x, InDom x → (sparseOfEvent (.reset v)).eval x = v := by
  refine ⟨⟨trivial, ?_, hv.1, ?_⟩, ?_⟩
  · intro t ht; cases ht
  · unfold sparseOfEvent; simp; exact hv.2
  · intro x _; simp [sparseOfEvent, SparseMap.eval, upperBound]

theorem sparseStep_exact {a b : Int} (ha0 : 0 ≤ a) (ha1 : a ≤ denom) :
    (sparseOfEvent (.step a b)).Valid ∧
    ∀ x, InDom x → (sparseOfEvent (.step a b)).eval x = laneStep a b x := by
  have hf := laneStep_unitStep (b := b) ha0 ha1
  let lo := laneStep a b domMin
  let hi := laneStep a b domMax
  let k := (hi - lo).toNat
  have hloDom : InDom lo := hf.range domMin (by unfold InDom domMin domMax; omega)
  have hhiDom : InDom hi := hf.range domMax (by unfold InDom domMin domMax; omega)
  have hle : lo ≤ hi := (unitStep_mono hf (Int.le_refl _) (by decide) (Int.le_refl _)).1
  have htauIn : ∀ (i : Nat), i < k → domMin < tauStep a b (lo + 1 + (i : Int)) ∧
      tauStep a b (lo + 1 + (i : Int)) ≤ domMax := by
    intro i hiLt
    have hyDom : InDom (lo + 1 + (i : Int)) :=
      ⟨by unfold InDom at hloDom; omega, by unfold InDom at hhiDom; omega⟩
    have hgtMin : domMin < tauStep a b (lo + 1 + (i : Int)) := by
      apply Classical.byContradiction
      intro hleMin
      have h1 := (tauStep_iff (a := a) (b := b) (x := domMin) ha0
        (by unfold InDom domMin domMax; omega) hyDom).mpr (by omega)
      change lo + 1 + (i : Int) ≤ lo at h1
      omega
    have hleMax : tauStep a b (lo + 1 + (i : Int)) ≤ domMax :=
      (tauStep_iff (a := a) (b := b) (x := domMax) ha0
        (by unfold InDom domMin domMax; omega) hyDom).mp
        (by change lo + 1 + (i : Int) ≤ hi; omega)
    exact ⟨hgtMin, hleMax⟩
  have htauStrict : ∀ (i : Nat), i + 1 < k →
      tauStep a b (lo + 1 + (i : Int)) < tauStep a b (lo + 1 + ((i + 1 : Nat) : Int)) := by
    intro i hjLt
    have hiDom : InDom (lo + 1 + (i : Int)) :=
      ⟨by unfold InDom at hloDom; omega, by unfold InDom at hhiDom; omega⟩
    have hjDom : InDom (lo + 1 + ((i + 1 : Nat) : Int)) :=
      ⟨by unfold InDom at hloDom; omega, by unfold InDom at hhiDom; omega⟩
    have htj := htauIn (i + 1) hjLt
    have htjDom : InDom (tauStep a b (lo + 1 + ((i + 1 : Nat) : Int))) := ⟨by omega, htj.2⟩
    have hvalJ : lo + 1 + ((i + 1 : Nat) : Int) ≤ laneStep a b (tauStep a b (lo + 1 + ((i + 1 : Nat) : Int))) :=
      (tauStep_iff (a := a) (b := b) ha0 htjDom hjDom).mpr (Int.le_refl _)
    have hprevDom : InDom (tauStep a b (lo + 1 + ((i + 1 : Nat) : Int)) - 1) := ⟨by omega, by omega⟩
    have hprevLt : laneStep a b (tauStep a b (lo + 1 + ((i + 1 : Nat) : Int)) - 1) <
        lo + 1 + ((i + 1 : Nat) : Int) := by
      apply Classical.byContradiction
      intro hge
      have := (tauStep_iff (a := a) (b := b) ha0 hprevDom hjDom).mp (by omega)
      omega
    have hstep := hf.step (tauStep a b (lo + 1 + ((i + 1 : Nat) : Int)) - 1) hprevDom.1 (by omega)
    have heq : tauStep a b (lo + 1 + ((i + 1 : Nat) : Int)) - 1 + 1 =
        tauStep a b (lo + 1 + ((i + 1 : Nat) : Int)) := by omega
    rw [heq] at hstep
    have hprevEq : laneStep a b (tauStep a b (lo + 1 + ((i + 1 : Nat) : Int)) - 1) = lo + 1 + (i : Int) := by
      rcases hstep with e | e <;> omega
    have hlePrev : tauStep a b (lo + 1 + (i : Int)) ≤ tauStep a b (lo + 1 + ((i + 1 : Nat) : Int)) - 1 :=
      (tauStep_iff (a := a) (b := b) ha0 hprevDom hiDom).mp (by omega)
    omega
  have hInc : StrictlyInc (sparseOfEvent (.step a b)).thresholds := by
    apply strictlyInc_of_getElem
    intro i hiLt
    unfold sparseOfEvent at hiLt ⊢
    simp only [List.length_map, List.length_range] at hiLt
    simp only [List.getElem_map, List.getElem_range]
    exact htauStrict i hiLt
  have hMem : ∀ t ∈ (sparseOfEvent (.step a b)).thresholds, domMin < t ∧ t ≤ domMax := by
    intro t ht
    unfold sparseOfEvent at ht
    obtain ⟨i, hi, rfl⟩ := List.mem_map.mp ht
    exact htauIn i (List.mem_range.mp hi)
  have hValid : (sparseOfEvent (.step a b)).Valid := by
    refine ⟨hInc, hMem, hloDom.1, ?_⟩
    unfold sparseOfEvent
    simp only [List.length_map, List.length_range]
    unfold InDom at hhiDom
    omega
  refine ⟨hValid, ?_⟩
  intro x hx
  have hfxLo : lo ≤ laneStep a b x := (unitStep_mono hf (Int.le_refl _) hx.1 hx.2).1
  have hfxHi : laneStep a b x ≤ hi := (unitStep_mono hf hx.1 hx.2 (Int.le_refl _)).1
  have hCount : upperBound (sparseOfEvent (.step a b)).thresholds x = (laneStep a b x - lo).toNat := by
    unfold sparseOfEvent upperBound
    dsimp only
    rw [List.countP_map]
    have aux : ∀ n (hn : n ≤ k),
        (List.range n).countP (fun (i : Nat) => decide (tauStep a b (lo + 1 + (i : Int)) ≤ x)) =
        min n (laneStep a b x - lo).toNat := by
      intro n
      induction n with
      | zero => intro _; simp
      | succ n ih =>
        intro hn
        rw [List.range_succ, List.countP_append, List.countP_cons, List.countP_nil, ih (by omega)]
        have hyDom : InDom (lo + 1 + (n : Int)) :=
          ⟨by unfold InDom at hloDom; omega, by unfold InDom at hhiDom; omega⟩
        have hiff := tauStep_iff (a := a) (b := b) ha0 hx hyDom
        by_cases hle' : lo + 1 + (n : Int) ≤ laneStep a b x
        · rw [decide_eq_true (hiff.mp hle')]
          simp only [↓reduceIte]
          omega
        · rw [decide_eq_false (fun h => hle' (hiff.mpr h))]
          simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
          omega
    simp only [Function.comp_def]
    rw [aux k (Nat.le_refl _)]
    omega
  unfold SparseMap.eval
  rw [hCount]
  change lo + ((laneStep a b x - lo).toNat : Int) = laneStep a b x
  omega

def compileEvents (es : List LaneEvent) : SparseMap :=
  es.foldl (fun acc e => SparseMap.compose acc (sparseOfEvent e)) sparseId

/-- Exact replay theorem for mixed step/hold/reset event traces. -/
theorem event_trace_exact (es : List LaneEvent) (ok : ∀ e ∈ es, e.Valid) :
    (compileEvents es).Valid ∧
    ∀ x, InDom x → (compileEvents es).eval x = replayEvents x es := by
  have aux : ∀ (es : List LaneEvent) (acc : SparseMap), acc.Valid →
      (∀ e ∈ es, e.Valid) →
      (es.foldl (fun a e => SparseMap.compose a (sparseOfEvent e)) acc).Valid ∧
      ∀ x, InDom x →
        (es.foldl (fun a e => SparseMap.compose a (sparseOfEvent e)) acc).eval x =
        replayEvents (acc.eval x) es := by
    intro es
    induction es with
    | nil => intro acc ha _; exact ⟨ha, fun _ _ => rfl⟩
    | cons e es ih =>
      intro acc ha hvalid
      have he := hvalid e (List.mem_cons_self ..)
      have hEv : (sparseOfEvent e).Valid ∧ ∀ y, InDom y → (sparseOfEvent e).eval y = evalEvent y e := by
        cases e with
        | hold => exact sparseId_exact
        | reset v => exact sparseReset_exact he
        | step a b => exact sparseStep_exact he.1 he.2
      obtain ⟨hcompV, _, hcompE⟩ := sparse_compose_exact ha hEv.1
      obtain ⟨hfinV, hfinE⟩ := ih (SparseMap.compose acc (sparseOfEvent e)) hcompV
        (fun u hu => hvalid u (List.mem_cons_of_mem _ hu))
      refine ⟨hfinV, fun x hx => ?_⟩
      simp only [List.foldl_cons]
      rw [hfinE x hx, hcompE x hx, hEv.2 (acc.eval x) ((sparse_unitStep ha).range x hx)]
      rfl
  obtain ⟨hV, hE⟩ := aux es sparseId sparseId_exact.1 ok
  exact ⟨hV, fun x hx => by rw [compileEvents, hE x hx, sparseId_exact.2 x hx]⟩

/-! ### Causal cost preservation via `History.Sufficient` -/

def traceCost (x : Int) : List LaneEvent → Nat
  | [] => 0
  | e :: es =>
    let cost := match e with
      | .hold => 0
      | .step _ _ => 1 + x.natAbs
      | .reset _ => 1
    cost + traceCost (evalEvent x e) es

/-- Endpoint-only summary is NOT sufficient for trajectory-dependent metabolic
    cost (proved via `History.impossible`). -/
theorem endpoint_insufficient_for_cost :
    ¬ Sufficient (fun h : Int × List LaneEvent => replayEvents h.1 h.2)
      (fun h : Int × List LaneEvent => traceCost h.1 h.2) := by
  apply History.impossible
    (view := fun h : Int × List LaneEvent => replayEvents h.1 h.2)
    (key := fun h : Int × List LaneEvent => replayEvents h.1 h.2)
    (fun _ _ eq => eq)
    (a := (0, [.step 24576 0, .reset 0]))
    (b := (100, [.step 24576 0, .reset 0]))
  · decide
  · decide

/-- Pairing the compiled sparse summary with the trajectory cost accumulator
    restores `History.Sufficient` on valid event sequences. -/
theorem summary_with_cost_sufficient {es : List LaneEvent} (ok : ∀ e ∈ es, e.Valid) :
    Sufficient
      (fun x : {x : Int // InDom x} => ((compileEvents es).eval x.val, traceCost x.val es))
      (fun x : {x : Int // InDom x} => (replayEvents x.val es, traceCost x.val es)) := by
  intro a b eq
  dsimp only at eq ⊢
  have h := (event_trace_exact es ok).2
  rw [← h a.val a.property, ← h b.val b.property]
  exact eq

/-! ### S4 Counterexamples (WRELA_FRONTIER_SEMANTIC_CONTRACTS.md §§S4) -/

theorem affine_scan_counterexample :
    laneStep 24576 0 (laneStep 24576 0 2) = 0 ∧
    laneStep 18432 0 2 = 1 ∧
    laneStep 24576 0 (laneStep 24576 0 2) ≠ laneStep 18432 0 2 := by decide

theorem discrete_nonforgetting_counterexample :
    laneStep 24576 0 (-1) = -1 ∧ laneStep 24576 0 0 = 0 := by decide

theorem saturation_regroup_counterexample :
    clamp16 (clamp16 (32767 + 10) + (-10)) = 32757 ∧
    clamp16 (32767 + clamp16 (10 + (-10))) = 32767 ∧
    clamp16 (clamp16 (32767 + 10) + (-10)) ≠ clamp16 (32767 + clamp16 (10 + (-10))) := by decide

end WrelaVerify.OrderedMemory
