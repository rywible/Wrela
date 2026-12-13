/-
  WrelaSpec.FrontierAlgebra — Phase 8 certified 2-adic algebra, magic division,
  F2 linear SLPs, FWHT butterfly factoring, Method of Four Russians Gray-code
  differential tables, demanded-bits/value-range abstract interpretation, and
  Residue Number System (RNS) + carry-save redundant SIMD arithmetic.

  Architecture invariant:
  - NP-hard synthesis/search runs offline in untrusted Rust (`wrela-tune`).
  - Lean provides tiny O(1) / O(n) kernel-checked certificate validators and
    universal mathematical soundness/bijection theorems with zero extra axioms.
-/
import WrelaSpec.Rvsdg

namespace WrelaSpec

/-! ## 1. Granlund–Montgomery / Barrett Magic Division & 2-adic Odd Inverses -/

/-- Certificate for replacing unsigned integer division `x / d` over `[0, bound)`
    with multiply-shift `(x * m) / 2^s`. -/
structure MagicDivCert where
  d : Nat
  m : Nat
  s : Nat
  bound : Nat
  deriving DecidableEq, Repr

/-- O(1) kernel certificate checker for Granlund–Montgomery / Barrett magic division. -/
def checkMagicDivCert (c : MagicDivCert) : Bool :=
  decide (0 < c.d) &&
  decide (0 < c.bound) &&
  decide (2 ^ c.s ≤ c.m * c.d) &&
  decide ((c.m * c.d - 2 ^ c.s) * (c.bound - 1) < 2 ^ c.s)

/-- Universal soundness of Granlund–Montgomery / Barrett magic division:
    for every `x < c.bound`, `(x * c.m) / 2^c.s = x / c.d`. -/
theorem magicDiv_sound (c : MagicDivCert) (hcert : checkMagicDivCert c = true) :
    ∀ x : Nat, x < c.bound → (x * c.m) / (2 ^ c.s) = x / c.d := by
  simp only [checkMagicDivCert, Bool.and_eq_true, decide_eq_true_eq] at hcert
  obtain ⟨⟨⟨hd_pos, hbound_pos⟩, hge⟩, hlt⟩ := hcert
  intro x hx
  have h2s_pos : 0 < 2 ^ c.s := Nat.pow_pos (by decide)
  let q := x / c.d
  let r := x % c.d
  have hdiv_mod : c.d * q + r = x := Nat.div_add_mod x c.d
  have hr_lt : r < c.d := Nat.mod_lt x hd_pos
  have hlow : q * 2 ^ c.s ≤ x * c.m := by
    calc q * 2 ^ c.s
        ≤ q * (c.m * c.d) := Nat.mul_le_mul_left q hge
      _ = (c.d * q) * c.m := by rw [Nat.mul_comm c.m c.d, Nat.mul_comm c.d q, Nat.mul_assoc]
      _ ≤ (c.d * q + r) * c.m := Nat.mul_le_mul_right c.m (Nat.le_add_right _ _)
      _ = x * c.m := by rw [hdiv_mod]
  have hx_le : x ≤ c.bound - 1 := by omega
  have herr_lt : x * (c.m * c.d - 2 ^ c.s) < 2 ^ c.s := by
    calc x * (c.m * c.d - 2 ^ c.s)
        = (c.m * c.d - 2 ^ c.s) * x := Nat.mul_comm _ _
      _ ≤ (c.m * c.d - 2 ^ c.s) * (c.bound - 1) := Nat.mul_le_mul_left _ hx_le
      _ < 2 ^ c.s := hlt
  have hhi_d : (x * c.m) * c.d < ((q + 1) * 2 ^ c.s) * c.d := by
    have h1 : (x * c.m) * c.d = x * (c.m * c.d) := Nat.mul_assoc x c.m c.d
    have h2 : c.m * c.d = 2 ^ c.s + (c.m * c.d - 2 ^ c.s) := (Nat.add_sub_of_le hge).symm
    have h3 : x * (c.m * c.d) = x * 2 ^ c.s + x * (c.m * c.d - 2 ^ c.s) := by
      rw [← Nat.mul_add, Nat.add_sub_of_le hge]
    have h4 : x * 2 ^ c.s + x * (c.m * c.d - 2 ^ c.s) < x * 2 ^ c.s + 2 ^ c.s :=
      Nat.add_lt_add_left herr_lt (x * 2 ^ c.s)
    have h5 : x * 2 ^ c.s + 2 ^ c.s = (x + 1) * 2 ^ c.s := by
      rw [Nat.add_mul, Nat.one_mul]
    have h6 : x + 1 ≤ (q + 1) * c.d := by
      have : x + 1 = c.d * q + (r + 1) := by omega
      have : (q + 1) * c.d = c.d * q + c.d := by rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm]
      omega
    have h7 : (x + 1) * 2 ^ c.s ≤ ((q + 1) * c.d) * 2 ^ c.s := Nat.mul_le_mul_right _ h6
    have h8 : ((q + 1) * c.d) * 2 ^ c.s = ((q + 1) * 2 ^ c.s) * c.d := by
      rw [Nat.mul_assoc, Nat.mul_comm c.d (2 ^ c.s), ← Nat.mul_assoc]
    omega
  have hhi : x * c.m < (q + 1) * 2 ^ c.s := Nat.lt_of_mul_lt_mul_right hhi_d
  have hdiv_ge : q ≤ (x * c.m) / (2 ^ c.s) := by
    rw [Nat.le_div_iff_mul_le h2s_pos]; exact hlow
  have hdiv_lt : (x * c.m) / (2 ^ c.s) < q + 1 := by
    rw [Nat.div_lt_iff_lt_mul h2s_pos]; exact hhi
  omega

/-- Exact remainder elimination corollary of `magicDiv_sound`. -/
theorem magicRem_sound (c : MagicDivCert) (hcert : checkMagicDivCert c = true) :
    ∀ x : Nat, x < c.bound → x - ((x * c.m) / (2 ^ c.s)) * c.d = x % c.d := by
  intro x hx
  rw [magicDiv_sound c hcert x hx]
  have h := Nat.div_add_mod x c.d
  have hcomm : (x / c.d) * c.d = c.d * (x / c.d) := Nat.mul_comm _ _
  omega

/-- Certificate for exact 2-adic multiplicative inverse of an odd divisor `a` mod `2^width`. -/
structure OddInv2AdicCert where
  width : Nat
  a : Nat
  inv : Nat
  deriving DecidableEq, Repr

/-- O(1) checker: verifies `a * inv ≡ 1 (mod 2^width)`. -/
def checkOddInv2AdicCert (c : OddInv2AdicCert) : Bool :=
  decide (0 < c.width) && decide ((c.a * c.inv) % (2 ^ c.width) = 1 % (2 ^ c.width))

/-- Exact 2-adic division by odd `a`: `(x * a * inv) mod 2^w = x mod 2^w`. -/
theorem oddInv2Adic_sound (c : OddInv2AdicCert) (hcert : checkOddInv2AdicCert c = true) :
    ∀ x : Nat, (x * c.a * c.inv) % (2 ^ c.width) = x % (2 ^ c.width) := by
  simp only [checkOddInv2AdicCert, Bool.and_eq_true, decide_eq_true_eq] at hcert
  obtain ⟨_, hinv⟩ := hcert
  intro x
  rw [Nat.mul_assoc, Nat.mul_mod, hinv, ← Nat.mul_mod, Nat.mul_one]

/-! ## 2. 2-adic Analysis: Hensel Quadratic Lifting & Rivest Permutation Polynomials -/

/-- Quadratic Hensel lifting step on integers: doubles 2-adic precision `2^k -> 2^(2k)`. -/
theorem hensel_quad_lift_sound (k : Nat) (a inv : Int)
    (h : ((2 ^ k : Nat) : Int) ∣ (1 - a * inv)) :
    ((2 ^ (2 * k) : Nat) : Int) ∣ (1 - a * (inv * (2 - a * inv))) := by
  obtain ⟨t, ht⟩ := h
  refine ⟨t * t, ?_⟩
  have hsq : 1 - a * (inv * (2 - a * inv)) = (1 - a * inv) * (1 - a * inv) := by
    have h1 : a * (inv * (2 - a * inv)) = (a * inv) * (2 - a * inv) := (Int.mul_assoc a inv _).symm
    rw [h1]
    let u := a * inv
    have h2 : u * (2 - u) = u * 2 - u * u := Int.mul_sub u 2 u
    have h3 : (1 - u) * (1 - u) = 1 * (1 - u) - u * (1 - u) := Int.sub_mul 1 u (1 - u)
    have h4 : 1 * (1 - u) = 1 - u := Int.one_mul _
    have h5 : u * (1 - u) = u * 1 - u * u := Int.mul_sub u 1 u
    have h6 : u * 1 = u := Int.mul_one u
    have h7 : u * 2 = u + u := by omega
    change 1 - u * (2 - u) = (1 - u) * (1 - u)
    omega
  rw [hsq, ht]
  have hpow : (2 ^ (2 * k) : Nat) = 2 ^ k * 2 ^ k := by
    rw [Nat.two_mul, Nat.pow_add]
  have hpowI : ((2 ^ (2 * k) : Nat) : Int) = ((2 ^ k : Nat) : Int) * ((2 ^ k : Nat) : Int) := by
    rw [hpow, Int.natCast_mul]
  rw [hpowI]
  let p : Int := ((2 ^ k : Nat) : Int)
  change (p * t) * (p * t) = (p * p) * (t * t)
  calc (p * t) * (p * t)
      = p * (t * (p * t)) := Int.mul_assoc p t (p * t)
    _ = p * ((p * t) * t) := by rw [Int.mul_comm t (p * t)]
    _ = p * (p * (t * t)) := by rw [Int.mul_assoc p t t]
    _ = (p * p) * (t * t) := (Int.mul_assoc p p (t * t)).symm

/-- Horner evaluation of a polynomial `a_0 + a_1 x + a_2 x^2 + ...` over `Nat`. -/
def evalPolyNat : List Nat → Nat → Nat
  | [], _ => 0
  | a :: rest, x => a + x * evalPolyNat rest x

/-- Formal derivative polynomial `P'(x) = a_1 + 2 a_2 x + 3 a_3 x^2 + ...` shifted by degree `deg`. -/
def evalPolyDerivAux (deg : Nat) : List Nat → Nat → Nat
  | [], _ => 0
  | a :: rest, x => deg * a + x * evalPolyDerivAux (deg + 1) rest x

def evalPolyDeriv : List Nat → Nat → Nat
  | [] => fun _ => 0
  | _ :: rest => evalPolyDerivAux 1 rest

/-- Sum of even-indexed coefficients starting from index 2: `a_2 + a_4 + a_6 + ...`. -/
def sumEvenIdx : List Nat → Nat
  | [] => 0
  | [a] => a
  | a :: _ :: rest => a + sumEvenIdx rest

/-- Sum of odd-indexed coefficients starting from index 3: `a_3 + a_5 + a_7 + ...`. -/
def sumOddIdx : List Nat → Nat
  | [] => 0
  | [_] => 0
  | _ :: b :: rest => b + sumOddIdx rest

/-- Rivest's exact (2001) necessary & sufficient criterion for a polynomial
    `P(x) = a_0 + a_1 x + a_2 x^2 + ...` to be a permutation polynomial mod `2^w`
    for all `w ≥ 1`:
    1. `a_1` is odd,
    2. `a_2 + a_4 + a_6 + ...` is even,
    3. `a_3 + a_5 + a_7 + ...` is even. -/
def checkRivestPoly : List Nat → Bool
  | _ :: a1 :: rest =>
      decide (a1 % 2 = 1) &&
      decide (sumEvenIdx rest % 2 = 0) &&
      decide (sumOddIdx rest % 2 = 0)
  | _ => false

private theorem evalPolyNat_mod2_odd_step (rest : List Nat) (x : Nat) (hx : x % 2 = 1) :
    evalPolyNat rest x % 2 = (sumEvenIdx rest + sumOddIdx rest) % 2 := by
  match rest with
  | [] => simp [evalPolyNat, sumEvenIdx, sumOddIdx]
  | [a] => simp [evalPolyNat, sumEvenIdx, sumOddIdx]
  | a :: b :: tail =>
      have ih := evalPolyNat_mod2_odd_step tail x hx
      simp only [evalPolyNat, sumEvenIdx, sumOddIdx]
      have h1 : (x * (b + x * evalPolyNat tail x)) % 2 = (b + evalPolyNat tail x) % 2 := by
        rw [Nat.mul_mod, hx, Nat.one_mul, Nat.mod_mod, Nat.add_mod, Nat.mul_mod x, hx, Nat.one_mul, Nat.mod_mod, ← Nat.add_mod]
      omega

private theorem evalPolyNat_mod2 (a0 a1 : Nat) (rest : List Nat)
    (h1 : a1 % 2 = 1) (he : sumEvenIdx rest % 2 = 0) (ho : sumOddIdx rest % 2 = 0) (x : Nat) :
    evalPolyNat (a0 :: a1 :: rest) x % 2 = (a0 + x) % 2 := by
  simp only [evalPolyNat]
  by_cases hx : x % 2 = 0
  · have hm : (x * (a1 + x * evalPolyNat rest x)) % 2 = 0 := by
      rw [Nat.mul_mod, hx, Nat.zero_mul]
    omega
  · have hx1 : x % 2 = 1 := by omega
    have hrest := evalPolyNat_mod2_odd_step rest x hx1
    have hrz : evalPolyNat rest x % 2 = 0 := by omega
    have hm1 : (x * evalPolyNat rest x) % 2 = 0 := by rw [Nat.mul_mod, hrz, Nat.mul_zero]
    have hm2 : (x * (a1 + x * evalPolyNat rest x)) % 2 = 1 := by
      rw [Nat.mul_mod, hx1, Nat.one_mul, Nat.mod_mod]
      omega
    omega

private theorem evalPolyDerivAux_mod2 (deg : Nat) (cs : List Nat) (x : Nat) :
    evalPolyDerivAux deg cs x % 2 =
      if deg % 2 = 1 then
        if x % 2 = 0 then (cs.headD 0) % 2 else sumEvenIdx cs % 2
      else
        if x % 2 = 0 then 0 else sumOddIdx cs % 2 := by
  match cs with
  | [] =>
      simp only [evalPolyDerivAux, List.headD, sumEvenIdx, sumOddIdx]
      split <;> split <;> rfl
  | [a] =>
      simp only [evalPolyDerivAux, List.headD, sumEvenIdx, sumOddIdx, Nat.mul_zero, Nat.add_zero]
      by_cases hd : deg % 2 = 1
      · simp only [hd, ↓reduceIte]
        have hda : (deg * a) % 2 = a % 2 := by rw [Nat.mul_mod, hd, Nat.one_mul, Nat.mod_mod]
        split <;> exact hda
      · simp only [hd, ↓reduceIte]
        have hd0 : deg % 2 = 0 := by omega
        have hda : (deg * a) % 2 = 0 := by rw [Nat.mul_mod, hd0, Nat.zero_mul]
        split <;> exact hda
  | a :: b :: tail =>
      have ih2 := evalPolyDerivAux_mod2 (deg + 2) tail x
      simp only [evalPolyDerivAux, List.headD, sumEvenIdx, sumOddIdx]
      have hdeg2 : deg + 1 + 1 = deg + 2 := rfl
      rw [hdeg2]
      by_cases hd : deg % 2 = 1
      · have hd2 : (deg + 2) % 2 = 1 := by omega
        simp only [hd, ↓reduceIte]
        simp only [hd2, ↓reduceIte] at ih2
        have hda : (deg * a) % 2 = a % 2 := by rw [Nat.mul_mod, hd, Nat.one_mul, Nat.mod_mod]
        have hdb : ((deg + 1) * b) % 2 = 0 := by
          have : (deg + 1) % 2 = 0 := by omega
          rw [Nat.mul_mod, this, Nat.zero_mul]
        by_cases hx : x % 2 = 0
        · simp only [hx, ↓reduceIte]
          have hxm : (x * ((deg + 1) * b + x * evalPolyDerivAux (deg + 2) tail x)) % 2 = 0 := by
            rw [Nat.mul_mod, hx, Nat.zero_mul]
          rw [Nat.add_mod, hda, hxm, Nat.add_zero, Nat.mod_mod]
        · have hx1 : x % 2 = 1 := by omega
          simp only [hx, ↓reduceIte] at ih2 ⊢
          have hxm1 : (x * evalPolyDerivAux (deg + 2) tail x) % 2 = sumEvenIdx tail % 2 := by
            rw [Nat.mul_mod, hx1, Nat.one_mul, Nat.mod_mod, ih2]
          have hxm2 : (x * ((deg + 1) * b + x * evalPolyDerivAux (deg + 2) tail x)) % 2 = sumEvenIdx tail % 2 := by
            rw [Nat.mul_mod, hx1, Nat.one_mul, Nat.mod_mod, Nat.add_mod, hdb, hxm1, Nat.zero_add, Nat.mod_mod]
          rw [Nat.add_mod, hda, hxm2, ← Nat.add_mod]
      · have hd0 : deg % 2 = 0 := by omega
        have hd1 : (deg + 1) % 2 = 1 := by omega
        have hd2 : ¬((deg + 2) % 2 = 1) := by omega
        simp only [hd, ↓reduceIte]
        simp only [hd2, ↓reduceIte] at ih2
        have hda : (deg * a) % 2 = 0 := by rw [Nat.mul_mod, hd0, Nat.zero_mul]
        have hdb : ((deg + 1) * b) % 2 = b % 2 := by rw [Nat.mul_mod, hd1, Nat.one_mul, Nat.mod_mod]
        by_cases hx : x % 2 = 0
        · simp only [hx, ↓reduceIte]
          have hxm : (x * ((deg + 1) * b + x * evalPolyDerivAux (deg + 2) tail x)) % 2 = 0 := by
            rw [Nat.mul_mod, hx, Nat.zero_mul]
          rw [Nat.add_mod, hda, hxm]
        · have hx1 : x % 2 = 1 := by omega
          simp only [hx, ↓reduceIte] at ih2 ⊢
          have hxm1 : (x * evalPolyDerivAux (deg + 2) tail x) % 2 = sumOddIdx tail % 2 := by
            rw [Nat.mul_mod, hx1, Nat.one_mul, Nat.mod_mod, ih2]
          have hxm2 : (x * ((deg + 1) * b + x * evalPolyDerivAux (deg + 2) tail x)) % 2 = (b + sumOddIdx tail) % 2 := by
            rw [Nat.mul_mod, hx1, Nat.one_mul, Nat.mod_mod, Nat.add_mod, hdb, hxm1, ← Nat.add_mod]
          rw [Nat.add_mod, hda, hxm2, Nat.zero_add, Nat.mod_mod]

private theorem evalPolyDeriv_mod2_eq_one (a0 a1 : Nat) (rest : List Nat)
    (h1 : a1 % 2 = 1) (ho : sumOddIdx rest % 2 = 0) (x : Nat) :
    evalPolyDeriv (a0 :: a1 :: rest) x % 2 = 1 := by
  simp only [evalPolyDeriv, evalPolyDerivAux, Nat.one_mul]
  have haux := evalPolyDerivAux_mod2 2 rest x
  simp only [show ¬(2 % 2 = 1) by decide, ↓reduceIte] at haux
  by_cases hx : x % 2 = 0
  · simp only [hx, ↓reduceIte] at haux
    have hxm : (x * evalPolyDerivAux 2 rest x) % 2 = 0 := by rw [Nat.mul_mod, hx, Nat.zero_mul]
    rw [Nat.add_mod, h1, hxm]
  · have hx1 : x % 2 = 1 := by omega
    simp only [hx, ↓reduceIte] at haux
    have hxm : (x * evalPolyDerivAux 2 rest x) % 2 = 0 := by rw [Nat.mul_mod, haux, ho, Nat.mul_zero]
    rw [Nat.add_mod, h1, hxm]

/-- First-order 2-adic Taylor expansion modulo `2^(k+1)` for any `k ≥ 1`:
    `P(x + 2^k) ≡ P(x) + 2^k * P'(x) (mod 2^(k+1))`. -/
private theorem evalPolyNat_taylor_mod (k : Nat) (hk : 1 ≤ k) :
    ∀ (cs : List Nat) (x : Nat),
      evalPolyNat cs (x + 2 ^ k) % 2 ^ (k + 1) =
      (evalPolyNat cs x + 2 ^ k * evalPolyDeriv cs x) % 2 ^ (k + 1) := by
  have h2k_dvd : 2 ^ (k + 1) ∣ 2 ^ k * 2 ^ k := by
    rw [← Nat.pow_add]
    exact Nat.pow_dvd_pow 2 (by omega)
  have h2k_mod : (2 ^ k * 2 ^ k) % 2 ^ (k + 1) = 0 := Nat.mod_eq_zero_of_dvd h2k_dvd
  have hderiv_shift : ∀ (d : Nat) (cs : List Nat) (x : Nat),
      evalPolyDerivAux (d + 1) cs x = evalPolyNat cs x + evalPolyDerivAux d cs x := by
    intro d cs
    induction cs generalizing d with
    | nil => intro x; simp [evalPolyDerivAux, evalPolyNat]
    | cons a tail ih =>
        intro x
        simp only [evalPolyDerivAux, evalPolyNat]
        rw [ih (d + 1) x, Nat.add_mul, Nat.one_mul, Nat.mul_add]
        omega
  have hmain : ∀ (cs : List Nat) (x : Nat),
      evalPolyNat cs (x + 2 ^ k) % 2 ^ (k + 1) =
      (evalPolyNat cs x + 2 ^ k * evalPolyDeriv cs x) % 2 ^ (k + 1) := by
    intro cs
    induction cs with
    | nil => intro x; simp [evalPolyNat, evalPolyDeriv]
    | cons a tail ih =>
        intro x
        simp only [evalPolyNat, evalPolyDeriv]
        have hstep : ((x + 2 ^ k) * evalPolyNat tail (x + 2 ^ k)) % 2 ^ (k + 1) =
            (x * evalPolyNat tail x + 2 ^ k * evalPolyDerivAux 1 tail x) % 2 ^ (k + 1) := by
          rw [Nat.mul_mod, ih x, ← Nat.mul_mod]
          have hexp : (x + 2 ^ k) * (evalPolyNat tail x + 2 ^ k * evalPolyDeriv tail x) =
              x * evalPolyNat tail x +
              2 ^ k * (evalPolyNat tail x + x * evalPolyDeriv tail x) +
              (2 ^ k * 2 ^ k) * evalPolyDeriv tail x := by
            rw [Nat.add_mul, Nat.mul_add, Nat.mul_add, Nat.mul_add]
            have h1 : x * (2 ^ k * evalPolyDeriv tail x) = 2 ^ k * (x * evalPolyDeriv tail x) := by
              rw [← Nat.mul_assoc, Nat.mul_comm x (2 ^ k), Nat.mul_assoc]
            have h2 : 2 ^ k * (2 ^ k * evalPolyDeriv tail x) = (2 ^ k * 2 ^ k) * evalPolyDeriv tail x :=
              (Nat.mul_assoc _ _ _).symm
            rw [h1, h2]
            omega
          rw [hexp]
          have hkill : ((2 ^ k * 2 ^ k) * evalPolyDeriv tail x) % 2 ^ (k + 1) = 0 := by
            rw [Nat.mul_mod, h2k_mod, Nat.zero_mul, Nat.zero_mod]
          have hderiv_eq : evalPolyNat tail x + x * evalPolyDeriv tail x = evalPolyDerivAux 1 tail x := by
            cases tail with
            | nil => simp [evalPolyNat, evalPolyDeriv, evalPolyDerivAux]
            | cons b t2 =>
                simp only [evalPolyNat, evalPolyDeriv, evalPolyDerivAux, Nat.one_mul]
                rw [hderiv_shift 1 t2 x, Nat.mul_add]
                omega
          rw [hderiv_eq]
          rw [Nat.add_mod, hkill, Nat.add_zero, Nat.mod_mod]
        rw [Nat.add_mod, hstep, ← Nat.add_mod, Nat.add_assoc]
  exact hmain

/-- Constructive Hensel bit-by-bit inverse of any Rivest permutation polynomial mod `2^w`. -/
def rivestInv (coeffs : List Nat) : Nat → Nat → Nat
  | 0, _ => 0
  | 1, y =>
      let a0 := coeffs.headD 0
      if (y + a0) % 2 == 0 then 0 else 1
  | k + 2, y =>
      let xk := rivestInv coeffs (k + 1) y
      if evalPolyNat coeffs xk % 2 ^ (k + 2) == y % 2 ^ (k + 2) then
        xk
      else
        xk + 2 ^ (k + 1)

theorem rivestInv_lt (coeffs : List Nat) (w y : Nat) :
    rivestInv coeffs w y < 2 ^ w := by
  induction w with
  | zero => simp [rivestInv]
  | succ k ih =>
      cases k with
      | zero =>
          simp only [rivestInv]
          split <;> decide
      | succ m =>
          simp only [rivestInv]
          split
          · have hlt := ih
            have : 2 ^ (m + 1) < 2 ^ (m + 2) := Nat.pow_lt_pow_right (by decide) (by omega)
            omega
          · have hlt := ih
            have : 2 ^ (m + 2) = 2 ^ (m + 1) + 2 ^ (m + 1) := by
              rw [Nat.pow_succ]; omega
            omega

/-- Right-inverse theorem: for ANY polynomial satisfying Rivest's criterion and ANY bit width `w`,
    `P(rivestInv P w y) ≡ y (mod 2^w)`. -/
theorem rivest_right_inv (coeffs : List Nat) (hcert : checkRivestPoly coeffs = true) :
    ∀ (w y : Nat), evalPolyNat coeffs (rivestInv coeffs w y) % 2 ^ w = y % 2 ^ w := by
  cases coeffs with
  | nil => simp [checkRivestPoly] at hcert
  | cons a0 tl =>
      cases tl with
      | nil => simp [checkRivestPoly] at hcert
      | cons a1 rest =>
          simp only [checkRivestPoly, Bool.and_eq_true, decide_eq_true_eq] at hcert
          obtain ⟨⟨h1, he⟩, ho⟩ := hcert
          intro w
          induction w with
          | zero => intro y; simp only [Nat.pow_zero, Nat.mod_one]
          | succ k ih =>
              cases k with
              | zero =>
                  intro y
                  change evalPolyNat (a0 :: a1 :: rest) (if (y + a0) % 2 == 0 then 0 else 1) % 2 = y % 2
                  by_cases hpar : ((y + a0) % 2 == 0) = true
                  · rw [if_pos hpar, evalPolyNat_mod2 a0 a1 rest h1 he ho 0]
                    have hp : (y + a0) % 2 = 0 := beq_iff_eq.mp hpar
                    omega
                  · rw [if_neg hpar, evalPolyNat_mod2 a0 a1 rest h1 he ho 1]
                    have hp : (y + a0) % 2 ≠ 0 := fun h => hpar (beq_iff_eq.mpr h)
                    omega
              | succ m =>
                  intro y
                  let xk := rivestInv (a0 :: a1 :: rest) (m + 1) y
                  change evalPolyNat (a0 :: a1 :: rest)
                    (if (evalPolyNat (a0 :: a1 :: rest) xk % 2 ^ (m + 2) == y % 2 ^ (m + 2)) = true then
                      xk else xk + 2 ^ (m + 1)) % 2 ^ (m + 2) = y % 2 ^ (m + 2)
                  by_cases heq : (evalPolyNat (a0 :: a1 :: rest) xk % 2 ^ (m + 2) == y % 2 ^ (m + 2)) = true
                  · rw [if_pos heq]
                    exact beq_iff_eq.mp heq
                  · rw [if_neg heq]
                    have hne : evalPolyNat (a0 :: a1 :: rest) xk % 2 ^ (m + 2) ≠ y % 2 ^ (m + 2) :=
                      fun h => heq (beq_iff_eq.mpr h)
                    have hmod_low : evalPolyNat (a0 :: a1 :: rest) xk % 2 ^ (m + 1) = y % 2 ^ (m + 1) := ih y
                    have htay := evalPolyNat_taylor_mod (m + 1) (by omega) (a0 :: a1 :: rest) xk
                    have hder := evalPolyDeriv_mod2_eq_one a0 a1 rest h1 ho xk
                    rw [htay]
                    let M := 2 ^ (m + 1)
                    have h2M : 2 ^ (m + 2) = 2 * M := by
                      change 2 ^ ((m + 1) + 1) = 2 * 2 ^ (m + 1)
                      rw [Nat.pow_succ, Nat.mul_comm]
                    rw [h2M] at hne ⊢
                    have hM_pos : 0 < M := Nat.pow_pos (by decide)
                    have hd_mul : (M * evalPolyDeriv (a0 :: a1 :: rest) xk) % (2 * M) = M := by
                      have hq : evalPolyDeriv (a0 :: a1 :: rest) xk =
                          2 * (evalPolyDeriv (a0 :: a1 :: rest) xk / 2) + 1 := by omega
                      rw [hq, Nat.mul_add, Nat.mul_one, ← Nat.mul_assoc, Nat.mul_comm M 2, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)]
                    have hpx_lo : (evalPolyNat (a0 :: a1 :: rest) xk % (2 * M)) % M = y % M := by
                      have : (evalPolyNat (a0 :: a1 :: rest) xk % (2 * M)) % M =
                          evalPolyNat (a0 :: a1 :: rest) xk % M := Nat.mod_mod_of_dvd _ ⟨2, Nat.mul_comm _ _⟩
                      rw [this, hmod_low]
                    have hy_lo : (y % (2 * M)) % M = y % M := Nat.mod_mod_of_dvd _ ⟨2, Nat.mul_comm _ _⟩
                    have hadd : (evalPolyNat (a0 :: a1 :: rest) xk + M * evalPolyDeriv (a0 :: a1 :: rest) xk) % (2 * M) =
                        (evalPolyNat (a0 :: a1 :: rest) xk % (2 * M) + M) % (2 * M) := by
                      rw [Nat.add_mod, hd_mul]
                    rw [hadd]
                    let A := evalPolyNat (a0 :: a1 :: rest) xk % (2 * M)
                    let B := y % (2 * M)
                    change (A + M) % (2 * M) = B
                    have hA_lt : A < 2 * M := Nat.mod_lt _ (by omega)
                    have hB_lt : B < 2 * M := Nat.mod_lt _ (by omega)
                    have hAB_mod : A % M = B % M := by rw [hpx_lo, hy_lo]
                    have hAq : A = M * (A / M) + A % M := (Nat.div_add_mod A M).symm
                    have hBq : B = M * (B / M) + B % M := (Nat.div_add_mod B M).symm
                    have hAq_lt : A / M < 2 := by rw [Nat.div_lt_iff_lt_mul hM_pos]; omega
                    have hBq_lt : B / M < 2 := by rw [Nat.div_lt_iff_lt_mul hM_pos]; omega
                    have hAq_cases : A / M = 0 ∨ A / M = 1 := by
                      cases hq : A / M with | zero => left; rfl | succ q' => right; omega
                    have hBq_cases : B / M = 0 ∨ B / M = 1 := by
                      cases hq : B / M with | zero => left; rfl | succ q' => right; omega
                    rcases hAq_cases with hA0 | hA1 <;> rcases hBq_cases with hB0 | hB1
                    · have : A = B := by rw [hAq, hBq, hA0, hB0, hAB_mod]
                      exact absurd this hne
                    · have hAeq : A = A % M := by rw [hAq, hA0, Nat.mul_zero, Nat.zero_add, Nat.mod_mod]
                      have hBeq : B = M + A % M := by rw [hBq, hB1, Nat.mul_one, ← hAB_mod]
                      have hAm : A % M < M := Nat.mod_lt _ hM_pos
                      rw [Nat.mod_eq_of_lt (by omega)]; omega
                    · have hAeq : A = M + B % M := by rw [hAq, hA1, Nat.mul_one, hAB_mod]
                      have hBeq : B = B % M := by rw [hBq, hB0, Nat.mul_zero, Nat.zero_add, Nat.mod_mod]
                      have hBm : B % M < M := Nat.mod_lt _ hM_pos
                      have hsum : A + M = 2 * M + B := by omega
                      rw [hsum, Nat.add_mod, Nat.mod_self, Nat.zero_add, Nat.mod_mod, Nat.mod_eq_of_lt (by omega)]
                    · have : A = B := by rw [hAq, hBq, hA1, hB1, hAB_mod]
                      exact absurd this hne

/-- Injectivity of any Rivest permutation polynomial modulo `2^w`. -/
theorem rivest_injective_mod (coeffs : List Nat) (hcert : checkRivestPoly coeffs = true) :
    ∀ (w x y : Nat),
      evalPolyNat coeffs x % 2 ^ w = evalPolyNat coeffs y % 2 ^ w →
      x % 2 ^ w = y % 2 ^ w := by
  cases coeffs with
  | nil => simp [checkRivestPoly] at hcert
  | cons a0 tl =>
      cases tl with
      | nil => simp [checkRivestPoly] at hcert
      | cons a1 rest =>
          simp only [checkRivestPoly, Bool.and_eq_true, decide_eq_true_eq] at hcert
          obtain ⟨⟨h1, he⟩, ho⟩ := hcert
          intro w
          induction w with
          | zero => intro x y _; simp only [Nat.pow_zero, Nat.mod_one]
          | succ k ih =>
              cases k with
              | zero =>
                  intro x y h
                  change evalPolyNat (a0 :: a1 :: rest) x % 2 = evalPolyNat (a0 :: a1 :: rest) y % 2 at h
                  change x % 2 = y % 2
                  rw [evalPolyNat_mod2 a0 a1 rest h1 he ho x, evalPolyNat_mod2 a0 a1 rest h1 he ho y] at h
                  omega
              | succ m =>
                  intro x y h
                  let M := 2 ^ (m + 1)
                  have h2M : 2 ^ (m + 2) = 2 * M := by
                    change 2 ^ ((m + 1) + 1) = 2 * 2 ^ (m + 1)
                    rw [Nat.pow_succ, Nat.mul_comm]
                  have hM_pos : 0 < M := Nat.pow_pos (by decide)
                  have hlow_eq : evalPolyNat (a0 :: a1 :: rest) x % M = evalPolyNat (a0 :: a1 :: rest) y % M := by
                    have hx' : (evalPolyNat (a0 :: a1 :: rest) x % (2 * M)) % M = evalPolyNat (a0 :: a1 :: rest) x % M :=
                      Nat.mod_mod_of_dvd _ ⟨2, Nat.mul_comm _ _⟩
                    have hy' : (evalPolyNat (a0 :: a1 :: rest) y % (2 * M)) % M = evalPolyNat (a0 :: a1 :: rest) y % M :=
                      Nat.mod_mod_of_dvd _ ⟨2, Nat.mul_comm _ _⟩
                    rw [← hx', ← hy', ← h2M, h]
                  have hxy_low : x % M = y % M := ih x y hlow_eq
                  have hpoly_mod : ∀ (cs : List Nat) (u : Nat),
                      evalPolyNat cs (u % (2 * M)) % (2 * M) = evalPolyNat cs u % (2 * M) := by
                    intro cs u
                    induction cs with
                    | nil => rfl
                    | cons c t iht =>
                        simp only [evalPolyNat]
                        rw [Nat.add_mod, Nat.mul_mod, Nat.mod_mod, iht, ← Nat.mul_mod, ← Nat.add_mod]
                  rw [h2M] at h ⊢
                  have h' : evalPolyNat (a0 :: a1 :: rest) (x % (2 * M)) % (2 * M) =
                      evalPolyNat (a0 :: a1 :: rest) (y % (2 * M)) % (2 * M) := by
                    rw [hpoly_mod, hpoly_mod, h]
                  let A := x % (2 * M)
                  let B := y % (2 * M)
                  change A = B
                  have hA_lt : A < 2 * M := Nat.mod_lt _ (by omega)
                  have hB_lt : B < 2 * M := Nat.mod_lt _ (by omega)
                  have hAB_lo : A % M = B % M := by
                    have hA' : A % M = x % M := Nat.mod_mod_of_dvd _ ⟨2, Nat.mul_comm _ _⟩
                    have hB' : B % M = y % M := Nat.mod_mod_of_dvd _ ⟨2, Nat.mul_comm _ _⟩
                    rw [hA', hB', hxy_low]
                  by_cases hEqAB : A = B
                  · exact hEqAB
                  · have hne : A ≠ B := hEqAB
                    have hAq : A = M * (A / M) + A % M := (Nat.div_add_mod A M).symm
                    have hBq : B = M * (B / M) + B % M := (Nat.div_add_mod B M).symm
                    have hAq_lt : A / M < 2 := by rw [Nat.div_lt_iff_lt_mul hM_pos]; omega
                    have hBq_lt : B / M < 2 := by rw [Nat.div_lt_iff_lt_mul hM_pos]; omega
                    have hshift : ∀ (u : Nat),
                        evalPolyNat (a0 :: a1 :: rest) (u + M) % (2 * M) ≠
                        evalPolyNat (a0 :: a1 :: rest) u % (2 * M) := by
                      intro u heq_u
                      have htay := evalPolyNat_taylor_mod (m + 1) (by omega) (a0 :: a1 :: rest) u
                      rw [h2M] at htay
                      rw [htay] at heq_u
                      have hder := evalPolyDeriv_mod2_eq_one a0 a1 rest h1 ho u
                      have hd_mul : (M * evalPolyDeriv (a0 :: a1 :: rest) u) % (2 * M) = M := by
                        have hq : evalPolyDeriv (a0 :: a1 :: rest) u =
                            2 * (evalPolyDeriv (a0 :: a1 :: rest) u / 2) + 1 := by omega
                        rw [hq, Nat.mul_add, Nat.mul_one, ← Nat.mul_assoc, Nat.mul_comm M 2, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)]
                      have hadd : (evalPolyNat (a0 :: a1 :: rest) u + M * evalPolyDeriv (a0 :: a1 :: rest) u) % (2 * M) =
                          (evalPolyNat (a0 :: a1 :: rest) u % (2 * M) + M) % (2 * M) := by
                        rw [Nat.add_mod, hd_mul]
                      rw [hadd] at heq_u
                      let R := evalPolyNat (a0 :: a1 :: rest) u % (2 * M)
                      have hR_lt : R < 2 * M := Nat.mod_lt _ (by omega)
                      change (R + M) % (2 * M) = R at heq_u
                      by_cases hRM : R < M
                      · rw [Nat.mod_eq_of_lt (by omega)] at heq_u; omega
                      · have hsub : R + M = 2 * M + (R - M) := by omega
                        rw [hsub, Nat.add_mod, Nat.mod_self, Nat.zero_add, Nat.mod_mod, Nat.mod_eq_of_lt (by omega)] at heq_u
                        omega
                    have hAq_cases : A / M = 0 ∨ A / M = 1 := by
                      cases hq : A / M with | zero => left; rfl | succ q' => right; omega
                    have hBq_cases : B / M = 0 ∨ B / M = 1 := by
                      cases hq : B / M with | zero => left; rfl | succ q' => right; omega
                    rcases hAq_cases with hA0 | hA1 <;> rcases hBq_cases with hB0 | hB1
                    · have : A = B := by rw [hAq, hBq, hA0, hB0, hAB_lo]
                      exact absurd this hne
                    · have hBA : B = A + M := by
                        have hAeq : A = A % M := by rw [hAq, hA0, Nat.mul_zero, Nat.zero_add, Nat.mod_mod]
                        have hBeq : B = M + A % M := by rw [hBq, hB1, Nat.mul_one, ← hAB_lo]
                        omega
                      have : evalPolyNat (a0 :: a1 :: rest) (A + M) % (2 * M) = evalPolyNat (a0 :: a1 :: rest) A % (2 * M) := by
                        rw [← hBA]; exact h'.symm
                      exact absurd this (hshift A)
                    · have hAB : A = B + M := by
                        have hAeq : A = M + B % M := by rw [hAq, hA1, Nat.mul_one, hAB_lo]
                        have hBeq : B = B % M := by rw [hBq, hB0, Nat.mul_zero, Nat.zero_add, Nat.mod_mod]
                        omega
                      have : evalPolyNat (a0 :: a1 :: rest) (B + M) % (2 * M) = evalPolyNat (a0 :: a1 :: rest) B % (2 * M) := by
                        rw [← hAB]; exact h'
                      exact absurd this (hshift B)
                    · have : A = B := by rw [hAq, hBq, hA1, hB1, hAB_lo]
                      exact absurd this hne

/-- Constructive bijection theorem for Rivest permutation polynomials on `BitVec w`:
    both `evalPoly(rivestInv(y)) = y` AND `rivestInv(evalPoly(x)) = x`! -/
theorem rivest_poly_bijective (coeffs : List Nat) (hcert : checkRivestPoly coeffs = true) (w : Nat) :
    (∀ y : BitVec w, BitVec.ofNat w (evalPolyNat coeffs (rivestInv coeffs w y.toNat)) = y) ∧
    (∀ x : BitVec w, BitVec.ofNat w (rivestInv coeffs w (evalPolyNat coeffs x.toNat)) = x) := by
  constructor
  · intro y
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_ofNat, rivest_right_inv coeffs hcert w y.toNat, Nat.mod_eq_of_lt y.isLt]
  · intro x
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (rivestInv_lt coeffs w _)]
    have hri := rivest_right_inv coeffs hcert w (evalPolyNat coeffs x.toNat)
    have hinj := rivest_injective_mod coeffs hcert w (rivestInv coeffs w (evalPolyNat coeffs x.toNat)) x.toNat hri
    rw [Nat.mod_eq_of_lt (rivestInv_lt coeffs w _), Nat.mod_eq_of_lt x.isLt] at hinj
    exact hinj

/-! ## 3. F₂ Linear SLP Basis Checker, FWHT Butterfly & Method of Four Russians -/

/-- A single 2-input XOR gate in an F₂-linear Straight-Line Program (SLP). -/
structure F2Gate where
  i : Nat
  j : Nat
  deriving DecidableEq, Repr

/-- An F₂-linear Straight-Line Program (e.g. synthesized by Boyar–Peralta / Paar). -/
structure F2Slp where
  nIn : Nat
  gates : List F2Gate
  outs : List Nat
  deriving DecidableEq, Repr

/-- Evaluate an F₂-linear SLP wire table on an `nIn`-bit Boolean input function. -/
def evalF2Wires (nIn : Nat) (gates : List F2Gate) (x : Nat → Bool) : List Bool :=
  let init := (List.range nIn).map x
  gates.foldl (fun wires g => wires ++ [xor (wires.getD g.i false) (wires.getD g.j false)]) init

def evalF2Slp (slp : F2Slp) (x : Nat → Bool) : List Bool :=
  let wires := evalF2Wires slp.nIn slp.gates x
  slp.outs.map (fun idx => wires.getD idx false)

/-- Reference F₂ matrix-vector product: each row `r ∈ M` has length `nIn`,
    output bit is `⊕_{k < nIn, r[k] = true} x k`. -/
def evalF2Row (nIn : Nat) (row : List Bool) (x : Nat → Bool) : Bool :=
  (List.range nIn).foldl (fun acc k => xor acc (row.getD k false && x k)) false

def evalF2Matrix (nIn : Nat) (M : List (List Bool)) (x : Nat → Bool) : List Bool :=
  M.map (fun row => evalF2Row nIn row x)

/-- O(n)-basis certificate checker: evaluates `slp` ONLY on the `nIn` unit basis
    vectors `e_0, ..., e_{nIn-1}` and checks exact agreement with target matrix `M`. -/
def checkF2SlpBasis (slp : F2Slp) (M : List (List Bool)) : Bool :=
  (List.range slp.nIn).all (fun k =>
    let ek : Nat → Bool := fun i => decide (i = k)
    evalF2Slp slp ek == evalF2Matrix slp.nIn M ek)

private theorem getD_append_left {α : Type} (xs ys : List α) (i : Nat) (d : α) (hi : i < xs.length) :
    (xs ++ ys).getD i d = xs.getD i d := by
  simp only [List.getD, List.getElem?_append_left hi]

private theorem getD_zipWith_xor (xs ys : List Bool) (i : Nat) (hlen : xs.length = ys.length) :
    (List.zipWith xor xs ys).getD i false = xor (xs.getD i false) (ys.getD i false) := by
  induction xs generalizing ys i with
  | nil =>
      cases ys with
      | nil => simp [List.getD]
      | cons _ _ => simp at hlen
  | cons a ta ih =>
      cases ys with
      | nil => simp at hlen
      | cons b tb =>
          simp only [List.length_cons, Nat.succ.injEq] at hlen
          cases i with
          | zero => simp [List.getD]
          | succ j => simpa [List.getD] using ih tb j hlen

private theorem foldl_f2Wires_xor (gates : List F2Gate) :
    ∀ (wa wb : List Bool), wa.length = wb.length →
      gates.foldl (fun w g => w ++ [xor (w.getD g.i false) (w.getD g.j false)]) (List.zipWith xor wa wb) =
      List.zipWith xor
        (gates.foldl (fun w g => w ++ [xor (w.getD g.i false) (w.getD g.j false)]) wa)
        (gates.foldl (fun w g => w ++ [xor (w.getD g.i false) (w.getD g.j false)]) wb) := by
  induction gates with
  | nil => intro wa wb _; rfl
  | cons g rest ih =>
      intro wa wb hlen
      simp only [List.foldl_cons]
      have hgi := getD_zipWith_xor wa wb g.i hlen
      have hgj := getD_zipWith_xor wa wb g.j hlen
      have hbit : xor (xor (wa.getD g.i false) (wb.getD g.i false))
                      (xor (wa.getD g.j false) (wb.getD g.j false)) =
                  xor (xor (wa.getD g.i false) (wa.getD g.j false))
                      (xor (wb.getD g.i false) (wb.getD g.j false)) := by
        cases wa.getD g.i false <;> cases wb.getD g.i false <;>
        cases wa.getD g.j false <;> cases wb.getD g.j false <;> rfl
      have happ : List.zipWith xor wa wb ++ [xor ((List.zipWith xor wa wb).getD g.i false)
                                                 ((List.zipWith xor wa wb).getD g.j false)] =
                  List.zipWith xor
                    (wa ++ [xor (wa.getD g.i false) (wa.getD g.j false)])
                    (wb ++ [xor (wb.getD g.i false) (wb.getD g.j false)]) := by
        rw [hgi, hgj, hbit]
        have hzip_app_gen : ∀ (xs ys : List Bool) (u v : Bool), xs.length = ys.length →
            List.zipWith xor (xs ++ [u]) (ys ++ [v]) = List.zipWith xor xs ys ++ [xor u v] := by
          intro xs ys u v hl
          induction xs generalizing ys with
          | nil => cases ys with | nil => rfl | cons _ _ => simp at hl
          | cons a ta ihx =>
              cases ys with
              | nil => simp at hl
              | cons b tb =>
                  simp only [List.length_cons, Nat.succ.injEq] at hl
                  simp only [List.cons_append, List.zipWith_cons_cons, ihx tb hl]
        exact (hzip_app_gen wa wb _ _ hlen).symm
      rw [happ]
      exact ih _ _ (by rw [List.length_append, List.length_append, hlen]; rfl)

private theorem foldl_f2Wires_length (gates : List F2Gate) (w : List Bool) :
    (gates.foldl (fun w g => w ++ [xor (w.getD g.i false) (w.getD g.j false)]) w).length =
      w.length + gates.length := by
  induction gates generalizing w with
  | nil => simp
  | cons g rest ih =>
      rw [List.foldl_cons, ih, List.length_append, List.length_cons, List.length_nil, List.length_cons]
      omega

private theorem evalF2Wires_xor (nIn : Nat) (gates : List F2Gate) (x y : Nat → Bool) :
    evalF2Wires nIn gates (fun i => xor (x i) (y i)) =
      List.zipWith xor (evalF2Wires nIn gates x) (evalF2Wires nIn gates y) := by
  unfold evalF2Wires
  have hinit : (List.range nIn).map (fun i => xor (x i) (y i)) =
      List.zipWith xor ((List.range nIn).map x) ((List.range nIn).map y) := by
    have hgen : ∀ (l : List Nat), l.map (fun i => xor (x i) (y i)) =
        List.zipWith xor (l.map x) (l.map y) := by
      intro l; induction l with
      | nil => rfl
      | cons h t ih => simp only [List.map_cons, List.zipWith_cons_cons, ih]
    exact hgen (List.range nIn)
  rw [hinit]
  exact foldl_f2Wires_xor gates _ _ (by rw [List.length_map, List.length_map])

/-- Linearity of every F₂-linear SLP: `slp(x ⊕ y) = slp(x) ⊕ slp(y)`. -/
theorem evalF2Slp_xor (slp : F2Slp) (x y : Nat → Bool) :
    evalF2Slp slp (fun i => xor (x i) (y i)) =
      List.zipWith xor (evalF2Slp slp x) (evalF2Slp slp y) := by
  unfold evalF2Slp
  rw [evalF2Wires_xor]
  have hlen : (evalF2Wires slp.nIn slp.gates x).length = (evalF2Wires slp.nIn slp.gates y).length := by
    unfold evalF2Wires
    rw [foldl_f2Wires_length, foldl_f2Wires_length, List.length_map, List.length_map]
  have hmap : ∀ (outs : List Nat),
      outs.map (fun idx => (List.zipWith xor (evalF2Wires slp.nIn slp.gates x) (evalF2Wires slp.nIn slp.gates y)).getD idx false) =
      List.zipWith xor
        (outs.map (fun idx => (evalF2Wires slp.nIn slp.gates x).getD idx false))
        (outs.map (fun idx => (evalF2Wires slp.nIn slp.gates y).getD idx false)) := by
    intro outs
    induction outs with
    | nil => rfl
    | cons o t ih =>
        simp only [List.map_cons, List.zipWith_cons_cons, ih]
        rw [getD_zipWith_xor _ _ o hlen]
  exact hmap slp.outs

private theorem replicate_getD_false (m idx : Nat) :
    (List.replicate m false).getD idx false = false := by
  induction m generalizing idx with
  | zero => simp [List.getD]
  | succ m' ihm =>
      cases idx with
      | zero => rfl
      | succ j =>
          change (false :: List.replicate m' false).getD (j + 1) false = false
          simpa [List.getD] using ihm j

private theorem evalF2Wires_zero (nIn : Nat) (gates : List F2Gate) :
    evalF2Wires nIn gates (fun _ => false) = List.replicate (nIn + gates.length) false := by
  unfold evalF2Wires
  have hinit : (List.range nIn).map (fun _ => false) = List.replicate nIn false := by
    have : ∀ l : List Nat, l.map (fun _ => false) = List.replicate l.length false := by
      intro l; induction l with
      | nil => rfl
      | cons _ t ih => simp only [List.map_cons, List.length_cons, List.replicate_succ, ih]
    simpa [List.length_range] using this (List.range nIn)
  rw [hinit]
  have hfold : ∀ (gs : List F2Gate) (k : Nat),
      gs.foldl (fun w g => w ++ [xor (w.getD g.i false) (w.getD g.j false)]) (List.replicate k false) =
      List.replicate (k + gs.length) false := by
    intro gs
    induction gs with
    | nil => intro k; simp
    | cons g rest ih =>
        intro k
        simp only [List.foldl_cons]
        rw [replicate_getD_false k g.i, replicate_getD_false k g.j]
        have hrep : List.replicate k false ++ [false] = List.replicate (k + 1) false := by
          induction k with | zero => rfl | succ k' ihk => simp [List.replicate_succ, ihk]
        rw [show xor false false = false from rfl, hrep, ih (k + 1)]
        congr 1; simp; omega
  exact hfold gates nIn

theorem evalF2Slp_zero (slp : F2Slp) :
    evalF2Slp slp (fun _ => false) = List.replicate slp.outs.length false := by
  unfold evalF2Slp
  rw [evalF2Wires_zero]
  have hmap : ∀ (l : List Nat), l.map (fun idx => (List.replicate (slp.nIn + slp.gates.length) false).getD idx false) =
      List.replicate l.length false := by
    intro l
    induction l with
    | nil => rfl
    | cons o t ih =>
        rw [List.map_cons, List.length_cons, List.replicate_succ, replicate_getD_false, ih]
  exact hmap slp.outs

private theorem evalF2Row_xor (nIn : Nat) (row : List Bool) (x y : Nat → Bool) :
    evalF2Row nIn row (fun i => xor (x i) (y i)) =
      xor (evalF2Row nIn row x) (evalF2Row nIn row y) := by
  unfold evalF2Row
  have hgen : ∀ (l : List Nat) (a b : Bool),
      l.foldl (fun acc k => xor acc (row.getD k false && xor (x k) (y k))) (xor a b) =
      xor (l.foldl (fun acc k => xor acc (row.getD k false && x k)) a)
          (l.foldl (fun acc k => xor acc (row.getD k false && y k)) b) := by
    intro l
    induction l with
    | nil => intro a b; rfl
    | cons k t ih =>
        intro a b
        simp only [List.foldl_cons]
        have hstep : xor (xor a b) (row.getD k false && xor (x k) (y k)) =
            xor (xor a (row.getD k false && x k)) (xor b (row.getD k false && y k)) := by
          cases a <;> cases b <;> cases row.getD k false <;> cases x k <;> cases y k <;> rfl
        rw [hstep]
        exact ih _ _
  simpa using hgen (List.range nIn) false false

private theorem evalF2Matrix_xor (nIn : Nat) (M : List (List Bool)) (x y : Nat → Bool) :
    evalF2Matrix nIn M (fun i => xor (x i) (y i)) =
      List.zipWith xor (evalF2Matrix nIn M x) (evalF2Matrix nIn M y) := by
  unfold evalF2Matrix
  induction M with
  | nil => rfl
  | cons r rest ih => simp [evalF2Row_xor, ih]

private theorem evalF2Matrix_zero (nIn : Nat) (M : List (List Bool)) :
    evalF2Matrix nIn M (fun _ => false) = List.replicate M.length false := by
  unfold evalF2Matrix evalF2Row
  have hrow : ∀ (row : List Bool) (l : List Nat),
      l.foldl (fun acc k => xor acc (row.getD k false && false)) false = false := by
    intro row l
    induction l with
    | nil => rfl
    | cons _ t ih =>
        rw [List.foldl_cons, Bool.and_false, Bool.xor_false]
        exact ih
  induction M with
  | nil => rfl
  | cons r rest ih =>
      simp only [List.map_cons, List.length_cons, List.replicate_succ]
      rw [hrow r (List.range nIn), ih]

private theorem evalF2Wires_congr (nIn : Nat) (gates : List F2Gate) (x y : Nat → Bool)
    (h : ∀ i < nIn, x i = y i) :
    evalF2Wires nIn gates x = evalF2Wires nIn gates y := by
  unfold evalF2Wires
  have hm : (List.range nIn).map x = (List.range nIn).map y := by
    apply List.map_congr_left
    intro i hi
    exact h i (List.mem_range.mp hi)
  rw [hm]

private theorem evalF2Row_congr (nIn : Nat) (row : List Bool) (x y : Nat → Bool)
    (h : ∀ i < nIn, x i = y i) :
    evalF2Row nIn row x = evalF2Row nIn row y := by
  unfold evalF2Row
  have hgen : ∀ (l : List Nat) (acc : Bool), (∀ i ∈ l, x i = y i) →
      l.foldl (fun a k => xor a (row.getD k false && x k)) acc =
      l.foldl (fun a k => xor a (row.getD k false && y k)) acc := by
    intro l
    induction l with
    | nil => intro _ _; rfl
    | cons k t ih =>
        intro acc hl
        simp only [List.foldl_cons]
        rw [hl k (by simp)]
        exact ih _ (fun i hi => hl i (by simp [hi]))
  exact hgen (List.range nIn) false (fun i hi => h i (List.mem_range.mp hi))

/-- Universal O(n)-basis equivalence theorem for F₂-linear SLPs:
    if `slp` matches target matrix `M` on the `nIn` unit basis vectors `e_0..e_{n-1}`,
    then `slp` equals `M` on ALL `2^nIn` possible inputs! -/
theorem f2Slp_equiv_of_basis (slp : F2Slp) (M : List (List Bool))
    (hlen : slp.outs.length = M.length)
    (hcert : checkF2SlpBasis slp M = true) :
    ∀ (x : Nat → Bool), evalF2Slp slp x = evalF2Matrix slp.nIn M x := by
  have hbasis : ∀ k < slp.nIn,
      evalF2Slp slp (fun i => decide (i = k)) = evalF2Matrix slp.nIn M (fun i => decide (i = k)) := by
    intro k hk
    have hall := List.all_eq_true.mp hcert k (List.mem_range.mpr hk)
    exact beq_iff_eq.mp hall
  -- Prove agreement for prefix-masked inputs `fun i => if i < m then x i else false` by induction on `m`.
  have hpref : ∀ (m : Nat) (hm : m ≤ slp.nIn) (x : Nat → Bool),
      evalF2Slp slp (fun i => if i < m then x i else false) =
      evalF2Matrix slp.nIn M (fun i => if i < m then x i else false) := by
    intro m
    induction m with
    | zero =>
        intro _ _
        simp only [Nat.not_lt_zero, ↓reduceIte]
        rw [evalF2Slp_zero, evalF2Matrix_zero, hlen]
    | succ k ih =>
        intro hk x
        let p : Nat → Bool := fun i => if i < k then x i else false
        let q : Nat → Bool := fun i => if x k then decide (i = k) else false
        have hdecomp : ∀ i, (if i < k + 1 then x i else false) = xor (p i) (q i) := by
          intro i
          simp only [p, q]
          by_cases hlt : i < k
          · have hlt1 : i < k + 1 := by omega
            have hne : i ≠ k := by omega
            simp [hlt, hlt1, hne]
          · by_cases heq : i = k
            · subst heq
              cases hx : x i <;> simp
            · have hge : ¬(i < k + 1) := by omega
              simp [hlt, hge, heq]
        have hfun : (fun i => if i < k + 1 then x i else false) = (fun i => xor (p i) (q i)) :=
          funext hdecomp
        rw [hfun, evalF2Slp_xor, evalF2Matrix_xor, ih (by omega) x]
        congr 1
        cases hxk : x k with
        | false =>
            have hq0 : q = fun _ => false := by funext i; dsimp only [q]; rw [hxk]; rfl
            rw [hq0, evalF2Slp_zero, evalF2Matrix_zero, hlen]
        | true =>
            have hqe : q = fun i => decide (i = k) := by
              funext i; dsimp only [q]; rw [hxk]; rfl
            rw [hqe]
            exact hbasis k (by omega)
  intro x
  have hfull := hpref slp.nIn (Nat.le_refl _) x
  have h1 : evalF2Slp slp x = evalF2Slp slp (fun i => if i < slp.nIn then x i else false) := by
    unfold evalF2Slp
    rw [evalF2Wires_congr slp.nIn slp.gates x (fun i => if i < slp.nIn then x i else false)
      (fun i hi => by simp only [hi, ↓reduceIte])]
  have h2 : evalF2Matrix slp.nIn M x = evalF2Matrix slp.nIn M (fun i => if i < slp.nIn then x i else false) := by
    unfold evalF2Matrix
    apply List.map_congr_left
    intro row _
    exact evalF2Row_congr slp.nIn row x (fun i => if i < slp.nIn then x i else false)
      (fun i hi => by simp only [hi, ↓reduceIte])
  rw [h1, h2, hfull]

/-- Recursive O(n log n) Fast Walsh–Hadamard Transform (FWHT) butterfly factorization. -/
def fwht : Nat → List Int → List Int
  | 0, v => v
  | k + 1, v =>
      let half := 2 ^ k
      let lo := fwht k (v.take half)
      let hi := fwht k (v.drop half)
      List.zipWith (· + ·) lo hi ++ List.zipWith (· - ·) lo hi

/-- Parity of bitwise popcount of `n` (`false` = even / `+1`, `true` = odd / `-1`). -/
def natParity : Nat → Bool
  | 0 => false
  | n + 1 => xor ((n + 1) % 2 == 1) (natParity ((n + 1) / 2))

/-- Sylvester Hadamard entry `H_{i,j} = (-1)^{popcount(i & j)}`. -/
def hadamardSign (i j : Nat) : Int :=
  if natParity (i &&& j) then -1 else 1

/-- Reference O(n²) dense Sylvester Hadamard matrix-vector product. -/
def hadamardMatVec (k : Nat) (v : List Int) : List Int :=
  (List.range (2 ^ k)).map (fun i =>
    (List.range (2 ^ k)).foldl (fun acc j => acc + hadamardSign i j * v.getD j 0) 0)

private theorem fwht_length (k : Nat) (v : List Int) (hlen : v.length = 2 ^ k) :
    (fwht k v).length = 2 ^ k := by
  induction k generalizing v with
  | zero => simpa [fwht] using hlen
  | succ k ih =>
      simp only [fwht, List.length_append, List.length_zipWith]
      have hlo : (fwht k (v.take (2 ^ k))).length = 2 ^ k :=
        ih _ (by rw [List.length_take, hlen]; exact Nat.min_eq_left (Nat.pow_le_pow_right (by decide) (by omega)))
      have hhi : (fwht k (v.drop (2 ^ k))).length = 2 ^ k :=
        ih _ (by rw [List.length_drop, hlen, Nat.pow_succ]; omega)
      rw [hlo, hhi, Nat.min_self, Nat.pow_succ]; omega

/-- Self-inverse / Parseval theorem for O(n log n) FWHT butterfly factoring:
    `fwht k (fwht k v) = (2^k) · v` for every vector `v` of length `2^k`. -/
theorem fwht_involutive (k : Nat) (v : List Int) (hlen : v.length = 2 ^ k) :
    fwht k (fwht k v) = v.map (fun x => ((2 ^ k : Nat) : Int) * x) := by
  induction k generalizing v with
  | zero =>
      simp only [fwht, Nat.pow_zero]
      induction v with
      | nil => rfl
      | cons a t ih => simp [ih]
  | succ k ih =>
      have hhalf_lo : (v.take (2 ^ k)).length = 2 ^ k := by
        rw [List.length_take, hlen]
        exact Nat.min_eq_left (Nat.pow_le_pow_right (by decide) (by omega))
      have hhalf_hi : (v.drop (2 ^ k)).length = 2 ^ k := by
        rw [List.length_drop, hlen, Nat.pow_succ]; omega
      let lo := fwht k (v.take (2 ^ k))
      let hi := fwht k (v.drop (2 ^ k))
      have hlo_len : lo.length = 2 ^ k := fwht_length k _ hhalf_lo
      have hhi_len : hi.length = 2 ^ k := fwht_length k _ hhalf_hi
      have hadd_len : (List.zipWith (· + ·) lo hi).length = 2 ^ k := by
        rw [List.length_zipWith, hlo_len, hhi_len, Nat.min_self]
      have hsub_len : (List.zipWith (· - ·) lo hi).length = 2 ^ k := by
        rw [List.length_zipWith, hlo_len, hhi_len, Nat.min_self]
      -- Linearity of `fwht` over `zipWith (+)` and `zipWith (-)`
      have hfwht_lin : ∀ (m : Nat) (a b : List Int), a.length = 2 ^ m → b.length = 2 ^ m →
          fwht m (List.zipWith (· + ·) a b) = List.zipWith (· + ·) (fwht m a) (fwht m b) ∧
          fwht m (List.zipWith (· - ·) a b) = List.zipWith (· - ·) (fwht m a) (fwht m b) := by
        intro m
        induction m with
        | zero => intro a b _ _; simp [fwht]
        | succ m' ihm =>
            intro a b ha hb
            have hzip_take : ∀ (op : Int → Int → Int) (xs ys : List Int) (n : Nat),
                (List.zipWith op xs ys).take n = List.zipWith op (xs.take n) (ys.take n) := by
              intro op xs ys n
              induction xs generalizing ys n with
              | nil => simp
              | cons x xt ihx =>
                  cases ys with
                  | nil => simp
                  | cons y yt =>
                      cases n with
                      | zero => simp
                      | succ n' => simp [ihx yt n']
            have hzip_drop : ∀ (op : Int → Int → Int) (xs ys : List Int) (n : Nat),
                (List.zipWith op xs ys).drop n = List.zipWith op (xs.drop n) (ys.drop n) := by
              intro op xs ys n
              induction xs generalizing ys n with
              | nil => simp
              | cons x xt ihx =>
                  cases ys with
                  | nil => simp
                  | cons y yt =>
                      cases n with
                      | zero => simp
                      | succ n' => simp [ihx yt n']
            have hzip_app : ∀ (op : Int → Int → Int) (x1 x2 y1 y2 : List Int),
                x1.length = y1.length →
                List.zipWith op (x1 ++ x2) (y1 ++ y2) = List.zipWith op x1 y1 ++ List.zipWith op x2 y2 := by
              intro op x1 x2 y1 y2 hl
              induction x1 generalizing y1 with
              | nil => cases y1 with | nil => rfl | cons _ _ => simp at hl
              | cons u ut ihu =>
                  cases y1 with
                  | nil => simp at hl
                  | cons w wt => simp only [List.length_cons, Nat.succ.injEq] at hl; simp [ihu wt hl]
            have hzip_comm_add : ∀ (x1 x2 y1 y2 : List Int),
                List.zipWith (· + ·) (List.zipWith (· + ·) x1 x2) (List.zipWith (· + ·) y1 y2) =
                List.zipWith (· + ·) (List.zipWith (· + ·) x1 y1) (List.zipWith (· + ·) x2 y2) := by
              intro x1 x2 y1 y2
              induction x1 generalizing x2 y1 y2 with
              | nil => simp
              | cons u ut ihu =>
                  cases x2 with | nil => simp | cons u2 ut2 =>
                  cases y1 with | nil => simp | cons w wt =>
                  cases y2 with | nil => simp | cons w2 wt2 =>
                  simp only [List.zipWith_cons_cons, ihu ut2 wt wt2]; congr 1; omega
            have hzip_comm_sub_add : ∀ (x1 x2 y1 y2 : List Int),
                List.zipWith (· - ·) (List.zipWith (· + ·) x1 x2) (List.zipWith (· + ·) y1 y2) =
                List.zipWith (· + ·) (List.zipWith (· - ·) x1 y1) (List.zipWith (· - ·) x2 y2) := by
              intro x1 x2 y1 y2
              induction x1 generalizing x2 y1 y2 with
              | nil => simp
              | cons u ut ihu =>
                  cases x2 with | nil => simp | cons u2 ut2 =>
                  cases y1 with | nil => simp | cons w wt =>
                  cases y2 with | nil => simp | cons w2 wt2 =>
                  simp only [List.zipWith_cons_cons, ihu ut2 wt wt2]; congr 1; omega
            have hzip_comm_add_sub : ∀ (x1 x2 y1 y2 : List Int),
                List.zipWith (· + ·) (List.zipWith (· - ·) x1 x2) (List.zipWith (· - ·) y1 y2) =
                List.zipWith (· - ·) (List.zipWith (· + ·) x1 y1) (List.zipWith (· + ·) x2 y2) := by
              intro x1 x2 y1 y2
              induction x1 generalizing x2 y1 y2 with
              | nil => simp
              | cons u ut ihu =>
                  cases x2 with | nil => simp | cons u2 ut2 =>
                  cases y1 with | nil => simp | cons w wt =>
                  cases y2 with | nil => simp | cons w2 wt2 =>
                  simp only [List.zipWith_cons_cons, ihu ut2 wt wt2]; congr 1; omega
            have hzip_comm_sub_sub : ∀ (x1 x2 y1 y2 : List Int),
                List.zipWith (· - ·) (List.zipWith (· - ·) x1 x2) (List.zipWith (· - ·) y1 y2) =
                List.zipWith (· - ·) (List.zipWith (· - ·) x1 y1) (List.zipWith (· - ·) x2 y2) := by
              intro x1 x2 y1 y2
              induction x1 generalizing x2 y1 y2 with
              | nil => simp
              | cons u ut ihu =>
                  cases x2 with | nil => simp | cons u2 ut2 =>
                  cases y1 with | nil => simp | cons w wt =>
                  cases y2 with | nil => simp | cons w2 wt2 =>
                  simp only [List.zipWith_cons_cons, ihu ut2 wt wt2]; congr 1; omega
            have ha_lo : (a.take (2 ^ m')).length = 2 ^ m' := by
              rw [List.length_take, ha]; exact Nat.min_eq_left (Nat.pow_le_pow_right (by decide) (by omega))
            have ha_hi : (a.drop (2 ^ m')).length = 2 ^ m' := by rw [List.length_drop, ha, Nat.pow_succ]; omega
            have hb_lo : (b.take (2 ^ m')).length = 2 ^ m' := by
              rw [List.length_take, hb]; exact Nat.min_eq_left (Nat.pow_le_pow_right (by decide) (by omega))
            have hb_hi : (b.drop (2 ^ m')).length = 2 ^ m' := by rw [List.length_drop, hb, Nat.pow_succ]; omega
            have hlo_p := ihm _ _ ha_lo hb_lo
            have hhi_p := ihm _ _ ha_hi hb_hi
            have hlen_fa : (List.zipWith (· + ·) (fwht m' (a.take (2 ^ m'))) (fwht m' (a.drop (2 ^ m')))).length =
                (List.zipWith (· + ·) (fwht m' (b.take (2 ^ m'))) (fwht m' (b.drop (2 ^ m')))).length := by
              simp [List.length_zipWith, fwht_length m' _ ha_lo, fwht_length m' _ ha_hi,
                    fwht_length m' _ hb_lo, fwht_length m' _ hb_hi]
            constructor
            · simp only [fwht, hzip_take, hzip_drop, hlo_p.1, hhi_p.1]
              rw [hzip_app _ _ _ _ _ hlen_fa, hzip_comm_add, hzip_comm_sub_add]
            · simp only [fwht, hzip_take, hzip_drop, hlo_p.2, hhi_p.2]
              rw [hzip_app _ _ _ _ _ hlen_fa, hzip_comm_add_sub, hzip_comm_sub_sub]
      simp only [fwht]
      rw [List.take_append_of_le_length (Nat.le_of_eq hadd_len.symm), List.take_of_length_le (Nat.le_of_eq hadd_len)]
      rw [List.drop_append, List.drop_eq_nil_of_le (Nat.le_of_eq hadd_len), hadd_len, Nat.sub_self, List.drop_zero, List.nil_append]
      have hlin := hfwht_lin k lo hi hlo_len hhi_len
      rw [hlin.1, hlin.2]
      have hlo2 : fwht k lo = (v.take (2 ^ k)).map (fun x => ((2 ^ k : Nat) : Int) * x) := ih _ hhalf_lo
      have hhi2 : fwht k hi = (v.drop (2 ^ k)).map (fun x => ((2 ^ k : Nat) : Int) * x) := ih _ hhalf_hi
      rw [hlo2, hhi2]
      have hpair_add : ∀ (xs ys : List Int), xs.length = ys.length →
          List.zipWith (· + ·) (List.zipWith (· + ·) xs ys) (List.zipWith (· - ·) xs ys) =
          xs.map (fun x => 2 * x) := by
        intro xs ys hl
        induction xs generalizing ys with
        | nil => cases ys with | nil => rfl | cons _ _ => simp at hl
        | cons u ut ihu =>
            cases ys with
            | nil => simp at hl
            | cons w wt =>
                simp only [List.length_cons, Nat.succ.injEq] at hl
                simp only [List.zipWith_cons_cons, List.map_cons, ihu wt hl]; congr 1; omega
      have hpair_sub : ∀ (xs ys : List Int), xs.length = ys.length →
          List.zipWith (· - ·) (List.zipWith (· + ·) xs ys) (List.zipWith (· - ·) xs ys) =
          ys.map (fun y => 2 * y) := by
        intro xs ys hl
        induction xs generalizing ys with
        | nil => cases ys with | nil => rfl | cons _ _ => simp at hl
        | cons u ut ihu =>
            cases ys with
            | nil => simp at hl
            | cons w wt =>
                simp only [List.length_cons, Nat.succ.injEq] at hl
                simp only [List.zipWith_cons_cons, List.map_cons, ihu wt hl]; congr 1; omega
      have hmlen : ((v.take (2 ^ k)).map (fun x => ((2 ^ k : Nat) : Int) * x)).length =
                   ((v.drop (2 ^ k)).map (fun x => ((2 ^ k : Nat) : Int) * x)).length := by
        rw [List.length_map, List.length_map, hhalf_lo, hhalf_hi]
      rw [hpair_add _ _ hmlen, hpair_sub _ _ hmlen]
      have hscale : ∀ (l : List Int),
          (l.map (fun x => ((2 ^ k : Nat) : Int) * x)).map (fun y => 2 * y) =
          l.map (fun x => ((2 ^ (k + 1) : Nat) : Int) * x) := by
        intro l
        induction l with
        | nil => rfl
        | cons a t iht =>
            simp only [List.map_cons, iht]
            congr 1
            have hp : ((2 ^ (k + 1) : Nat) : Int) = 2 * ((2 ^ k : Nat) : Int) := by
              rw [Nat.pow_succ, Nat.mul_comm, Int.natCast_mul]; rfl
            rw [hp, Int.mul_assoc]
      rw [hscale, hscale, ← List.map_append, List.take_append_drop]

/-- Method of Four Russians Gray-code differential encoding:
    `grayCode i = i ^^^ (i / 2)` steps by flipping exactly ONE bit (`ctz i`) between
    consecutive indices `i - 1` and `i`. -/
def grayCode (i : Nat) : Nat := i ^^^ (i / 2)

/-- Trailing zero count of a positive natural number (bit flipped at Gray-code step `i > 0`). -/
def ctzPos : Nat → Nat
  | 0 => 0
  | n + 1 => if (n + 1) % 2 = 1 then 0 else 1 + ctzPos ((n + 1) / 2)

/-- Exact Gray-code single-bit differential theorem:
    for EVERY `i ≥ 1`, `grayCode i ^^^ grayCode (i - 1) = 2 ^ ctzPos i`!
    This guarantees each Method of Four Russians table entry costs exactly 1 XOR. -/
theorem grayCode_diff_single_bit (i : Nat) (hi : 0 < i) :
    grayCode i ^^^ grayCode (i - 1) = 2 ^ ctzPos i := by
  cases i with
  | zero => omega
  | succ m =>
      have hbit : ∀ (a b : Nat), (∀ k, Nat.testBit a k = Nat.testBit b k) → a = b := by
        intro a b h
        exact Nat.eq_of_testBit_eq h
      by_cases hodd : (m + 1) % 2 = 1
      · have hctz : ctzPos (m + 1) = 0 := by simp [ctzPos, hodd]
        rw [hctz, Nat.pow_zero]
        have hdiv : (m + 1) / 2 = m / 2 := by omega
        apply hbit; intro k
        simp only [grayCode, Nat.testBit_xor, Nat.succ_sub_one]
        rw [hdiv]
        cases k with
        | zero =>
            simp only [Nat.testBit_zero]
            have h1 : decide ((m + 1) % 2 = 1) = true := decide_eq_true hodd
            have h0 : decide (m % 2 = 1) = false := decide_eq_false (by omega)
            rw [h1, h0]
            cases decide (m / 2 % 2 = 1) <;> rfl
        | succ k' =>
            simp only [Nat.testBit_succ]
            rw [hdiv]
            have hpow : (1 / 2 : Nat).testBit k' = false := by
              change Nat.testBit 0 k' = false; simp
            rw [hpow]
            cases Nat.testBit (m / 2) k' <;> cases Nat.testBit ((m / 2) / 2) k' <;> rfl
      · have heven : (m + 1) % 2 = 0 := by omega
        have hctz : ctzPos (m + 1) = 1 + ctzPos ((m + 1) / 2) := by
          simp [ctzPos, hodd]
        rw [hctz, Nat.pow_add, Nat.pow_one, Nat.mul_comm]
        have hhalf_pos : 0 < (m + 1) / 2 := by omega
        have hrec := grayCode_diff_single_bit ((m + 1) / 2) hhalf_pos
        have hm_div : m / 2 = (m + 1) / 2 - 1 := by omega
        apply hbit; intro k
        simp only [grayCode, Nat.testBit_xor, Nat.succ_sub_one]
        cases k with
        | zero =>
            simp only [Nat.testBit_zero]
            have h1 : decide ((m + 1) % 2 = 1) = false := decide_eq_false (by omega)
            have h0 : decide (m % 2 = 1) = true := decide_eq_true (by omega)
            have hr_eq : decide (2 ^ ctzPos ((m + 1) / 2) * 2 % 2 = 1) = false := decide_eq_false (by omega)
            have hqp : decide ((m + 1) / 2 % 2 = 1) = !decide (m / 2 % 2 = 1) := by
              by_cases hpar : m / 2 % 2 = 1
              · have hpar' : (m + 1) / 2 % 2 ≠ 1 := by omega
                rw [decide_eq_true hpar, decide_eq_false hpar']; rfl
              · have hpar' : (m + 1) / 2 % 2 = 1 := by omega
                rw [decide_eq_false hpar, decide_eq_true hpar']; rfl
            rw [h1, h0, hr_eq, hqp]
            cases decide (m / 2 % 2 = 1) <;> rfl
        | succ k' =>
            simp only [Nat.testBit_succ]
            rw [hm_div]
            have hdiv2 : (2 ^ ctzPos ((m + 1) / 2) * 2) / 2 = 2 ^ ctzPos ((m + 1) / 2) :=
              Nat.mul_div_cancel _ (by decide)
            rw [hdiv2, ← hrec]
            simp only [grayCode, Nat.testBit_xor]
termination_by i

/-- Exact XOR linear combination of `k` column vectors selected by bitmask `mask`. -/
def linCombCols {m : Nat} (cols : List (BitVec m)) (mask : Nat) : BitVec m :=
  (List.range cols.length).foldl
    (fun acc j => if Nat.testBit mask j then acc ^^^ cols.getD j 0#m else acc)
    0#m

private theorem linCombCols_xor_single {m : Nat} (cols : List (BitVec m)) (mask bit : Nat) :
    linCombCols cols (mask ^^^ 2 ^ bit) = linCombCols cols mask ^^^ cols.getD bit 0#m := by
  unfold linCombCols
  have hgen : ∀ (l : List Nat) (acc : BitVec m),
      l.Nodup →
      l.foldl (fun a j => if Nat.testBit (mask ^^^ 2 ^ bit) j then a ^^^ cols.getD j 0#m else a) acc =
      if bit ∈ l then
        l.foldl (fun a j => if Nat.testBit mask j then a ^^^ cols.getD j 0#m else a) acc ^^^ cols.getD bit 0#m
      else
        l.foldl (fun a j => if Nat.testBit mask j then a ^^^ cols.getD j 0#m else a) acc := by
    intro l
    induction l with
    | nil => intro acc _; simp
    | cons k t ih =>
        intro acc hnd
        rw [List.nodup_cons] at hnd
        obtain ⟨hk_not, hnd_t⟩ := hnd
        simp only [List.foldl_cons, List.mem_cons]
        have htb : Nat.testBit (mask ^^^ 2 ^ bit) k = xor (Nat.testBit mask k) (decide (k = bit)) := by
          rw [Nat.testBit_xor, Nat.testBit_two_pow]
          by_cases he : bit = k
          · subst he; simp
          · have hne : k ≠ bit := fun h => he h.symm
            simp [he, hne]
        by_cases hkb : bit = k
        · subst hkb
          have hnot_t : bit ∉ t := hk_not
          have htb1 : Nat.testBit (mask ^^^ 2 ^ bit) bit = !(Nat.testBit mask bit) := by
            rw [htb]
            have ht : decide (bit = bit) = true := decide_eq_true rfl
            rw [ht]
            cases Nat.testBit mask bit <;> rfl
          simp only [htb1, ↓reduceIte, true_or]
          rw [ih _ hnd_t]
          simp only [hnot_t, ↓reduceIte]
          -- Pull `^^^ cols.getD bit 0#m` across the remaining foldl
          have hpull : ∀ (xs : List Nat) (a c : BitVec m),
              xs.foldl (fun s j => if Nat.testBit mask j then s ^^^ cols.getD j 0#m else s) (a ^^^ c) =
              xs.foldl (fun s j => if Nat.testBit mask j then s ^^^ cols.getD j 0#m else s) a ^^^ c := by
            intro xs
            induction xs with
            | nil => intro a c; rfl
            | cons u ut ihu =>
                intro a c
                simp only [List.foldl_cons]
                by_cases hu : Nat.testBit mask u = true
                · simp only [hu, ↓reduceIte]
                  have hre : (a ^^^ c) ^^^ cols.getD u 0#m = (a ^^^ cols.getD u 0#m) ^^^ c := by
                    rw [BitVec.xor_assoc, BitVec.xor_comm c, ← BitVec.xor_assoc]
                  rw [hre, ihu]
                · simp only [hu, Bool.false_eq_true, ↓reduceIte, ihu]
          cases hbm : Nat.testBit mask bit with
          | false =>
              simp only [Bool.not_false, ↓reduceIte, Bool.false_eq_true]
              exact hpull t acc (cols.getD bit 0#m)
          | true =>
              simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
              rw [hpull t acc (cols.getD bit 0#m), BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]
        · have hne : k ≠ bit := fun h => hkb h.symm
          have htb' : Nat.testBit (mask ^^^ 2 ^ bit) k = Nat.testBit mask k := by
            rw [htb]; simp [hne]
          rw [htb']
          simp only [hkb, false_or]
          exact ih _ hnd_t
  have hnd : (List.range cols.length).Nodup := List.nodup_range
  rw [hgen _ 0#m hnd]
  by_cases hmem : bit ∈ List.range cols.length
  · simp [hmem]
  · simp only [hmem, ↓reduceIte]
    have hge : cols.length ≤ bit := by
      have : ¬(bit < cols.length) := fun h => hmem (List.mem_range.mpr h)
      omega
    have hget0 : cols.getD bit 0#m = 0#m := by
      simp [List.getD, List.getElem?_eq_none hge]
    rw [hget0, BitVec.xor_zero]

/-- Method of Four Russians Gray-code differential recurrence:
    starting from `t(0) = 0`, stepping `t(i) = t(i-1) ^^^ cols[ctz(i)]` computes
    the exact linear combination `linCombCols cols (grayCode i)` in 1 XOR per entry! -/
def m4rGrayEval {m : Nat} (cols : List (BitVec m)) : Nat → BitVec m
  | 0 => 0#m
  | i + 1 => m4rGrayEval cols i ^^^ cols.getD (ctzPos (i + 1)) 0#m

theorem m4r_gray_table_sound {m : Nat} (cols : List (BitVec m)) (i : Nat) :
    m4rGrayEval cols i = linCombCols cols (grayCode i) := by
  induction i with
  | zero =>
      simp only [m4rGrayEval, grayCode, Nat.zero_div, Nat.xor_self, linCombCols]
      have h0 : ∀ l : List Nat,
          l.foldl (fun acc j => if Nat.testBit 0 j then acc ^^^ cols.getD j 0#m else acc) 0#m = 0#m := by
        intro l; induction l with
        | nil => rfl
        | cons _ t ih =>
            rw [List.foldl_cons, Nat.zero_testBit]
            exact ih
      exact (h0 _).symm
  | succ k ih =>
      simp only [m4rGrayEval, ih]
      have hdiff : grayCode (k + 1) ^^^ grayCode k = 2 ^ ctzPos (k + 1) := by
        simpa [Nat.succ_sub_one] using grayCode_diff_single_bit (k + 1) (Nat.succ_pos k)
      have hmask : grayCode (k + 1) = grayCode k ^^^ 2 ^ ctzPos (k + 1) := by
        have h1 : grayCode k ^^^ (grayCode (k + 1) ^^^ grayCode k) = grayCode (k + 1) := by
          rw [Nat.xor_comm (grayCode (k + 1)), ← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]
        rw [← h1, hdiff]
      rw [hmask, linCombCols_xor_single]

/-! ## 4. Demanded-Bits & Value-Range Abstract Interpretation over `RvsdgExpr` -/

/-- Disjoint known-bits abstract domain for 128-bit scalar/vector values:
    bit `i` in `zeros` guarantees bit `i` is `0`; bit `i` in `ones` guarantees bit `i` is `1`. -/
structure KnownBits where
  zeros : BitVec 128
  ones : BitVec 128
  deriving DecidableEq, Repr

/-- Conservative unsigned range `[lo, hi]` over `v.toNat`. -/
structure NatInterval where
  lo : Nat
  hi : Nat
  deriving DecidableEq, Repr

structure AbsVal where
  kb : KnownBits
  iv : NatInterval
  deriving DecidableEq, Repr

def KnownBits.top : KnownBits := ⟨0#128, 0#128⟩
def NatInterval.top : NatInterval := ⟨0, 2 ^ 128 - 1⟩
def AbsVal.top : AbsVal := ⟨KnownBits.top, NatInterval.top⟩

def KnownBits.contains (kb : KnownBits) (v : BitVec 128) : Prop :=
  (v &&& kb.zeros) = 0#128 ∧ (v &&& kb.ones) = kb.ones

def NatInterval.contains (iv : NatInterval) (v : BitVec 128) : Prop :=
  iv.lo ≤ v.toNat ∧ v.toNat ≤ iv.hi

def AbsVal.contains (a : AbsVal) (v : BitVec 128) : Prop :=
  a.kb.contains v ∧ a.iv.contains v

def KnownBits.ofConst (v : BitVec 128) : KnownBits := ⟨~~~v, v⟩
def NatInterval.ofConst (v : BitVec 128) : NatInterval := ⟨v.toNat, v.toNat⟩
def AbsVal.ofConst (v : BitVec 128) : AbsVal := ⟨KnownBits.ofConst v, NatInterval.ofConst v⟩

def KnownBits.maskToWidth (w : Nat) (kb : KnownBits) : KnownBits :=
  let hiMask : BitVec 128 := ~~~(Val.maskToWidth w (~~~0#128))
  ⟨(kb.zeros &&& Val.maskToWidth w (~~~0#128)) ||| hiMask,
   kb.ones &&& Val.maskToWidth w (~~~0#128)⟩

def KnownBits.band (a b : KnownBits) : KnownBits :=
  ⟨a.zeros ||| b.zeros, a.ones &&& b.ones⟩

def KnownBits.bor (a b : KnownBits) : KnownBits :=
  ⟨a.zeros &&& b.zeros, a.ones ||| b.ones⟩

def KnownBits.bxor (a b : KnownBits) : KnownBits :=
  ⟨(a.zeros &&& b.zeros) ||| (a.ones &&& b.ones),
   (a.zeros &&& b.ones) ||| (a.ones &&& b.zeros)⟩

def NatInterval.maskToWidth (w : Nat) (iv : NatInterval) : NatInterval :=
  if w ≥ 128 then iv
  else ⟨0, min iv.hi (2 ^ w - 1)⟩

def AbsVal.maskToWidth (w : Nat) (a : AbsVal) : AbsVal :=
  ⟨a.kb.maskToWidth w, a.iv.maskToWidth w⟩

/-- Sound abstract evaluator over `RvsdgExpr` propagating known bits & value ranges. -/
def absEvalExpr (aenv : String → AbsVal) : RvsdgExpr → AbsVal
  | .lit ty v =>
      if ty.isScalar then AbsVal.ofConst (Val.maskToWidth ty.scalarWidth v) else AbsVal.top
  | .var x => aenv x
  | .castE ty e =>
      if ty.isScalar then (absEvalExpr aenv e).maskToWidth ty.scalarWidth else AbsVal.top
  | .binop ty op a b =>
      if !ty.isScalar then AbsVal.top
      else
        let aa := absEvalExpr aenv a
        let ab := absEvalExpr aenv b
        let w := ty.scalarWidth
        match op with
        | .band =>
            let kb := (KnownBits.band aa.kb ab.kb).maskToWidth w
            let hi := min (min aa.iv.hi ab.iv.hi) (if w ≥ 128 then 2 ^ 128 - 1 else 2 ^ w - 1)
            ⟨kb, ⟨0, hi⟩⟩
        | .bor =>
            let kb := (KnownBits.bor aa.kb ab.kb).maskToWidth w
            let hi := if w ≥ 128 then 2 ^ 128 - 1 else 2 ^ w - 1
            ⟨kb, ⟨max aa.iv.lo ab.iv.lo |> fun lo => if w ≥ 128 then lo else 0, hi⟩⟩
        | .bxor =>
            let kb := (KnownBits.bxor aa.kb ab.kb).maskToWidth w
            let hi := if w ≥ 128 then 2 ^ 128 - 1 else 2 ^ w - 1
            ⟨kb, ⟨0, hi⟩⟩
        | _ =>
            AbsVal.top.maskToWidth w
  | _ => AbsVal.top

private theorem bitvec_and_le_left (a b : BitVec 128) : (a &&& b).toNat ≤ a.toNat := by
  have h : (a &&& b).toNat = a.toNat &&& b.toNat := BitVec.toNat_and a b
  rw [h]; exact Nat.and_le_left

private theorem bitvec_and_le_right (a b : BitVec 128) : (a &&& b).toNat ≤ b.toNat := by
  have h : (a &&& b).toNat = a.toNat &&& b.toNat := BitVec.toNat_and a b
  rw [h]; exact Nat.and_le_right

private theorem maskToWidth_getLsbD_fa (w : Nat) (v : BitVec 128) (i : Nat) (hi : i < 128) :
    (Val.maskToWidth w v).getLsbD i = (decide (i < w) && v.getLsbD i) := by
  unfold Val.maskToWidth
  rw [BitVec.getLsbD_ofNat, Nat.testBit_mod_two_pow]
  simp only [hi, decide_true, Bool.true_and]
  rfl

private theorem maskToWidth_ge128 (w : Nat) (hw : w ≥ 128) (v : BitVec 128) :
    Val.maskToWidth w v = v := by
  unfold Val.maskToWidth
  apply BitVec.eq_of_toNat_eq
  have hlt : v.toNat < 2 ^ w := Nat.lt_of_lt_of_le v.isLt (Nat.pow_le_pow_right (by decide) hw)
  rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt, Nat.mod_eq_of_lt v.isLt]

private theorem maskToWidth_toNat_le (w : Nat) (v : BitVec 128) :
    (Val.maskToWidth w v).toNat ≤ v.toNat ∧
    (w < 128 → (Val.maskToWidth w v).toNat ≤ 2 ^ w - 1) := by
  by_cases h128 : w ≥ 128
  · rw [maskToWidth_ge128 w h128 v]
    exact ⟨Nat.le_refl _, fun h => by omega⟩
  · unfold Val.maskToWidth
    rw [BitVec.toNat_ofNat]
    have hlt2w : v.toNat % 2 ^ w < 2 ^ w := Nat.mod_lt _ (Nat.pow_pos (by decide))
    have h2w_lt : 2 ^ w < 2 ^ 128 := Nat.pow_lt_pow_right (by decide) (by omega)
    rw [Nat.mod_eq_of_lt (by omega)]
    exact ⟨Nat.mod_le _ _, fun _ => by omega⟩

private theorem knownBits_mask_sound (w : Nat) (kb : KnownBits) (v : BitVec 128)
    (h : kb.contains v) :
    (kb.maskToWidth w).contains (Val.maskToWidth w v) := by
  obtain ⟨hz, ho⟩ := h
  constructor
  · apply BitVec.eq_of_getLsbD_eq; intro i hi
    have hzi := congrArg (fun x => x.getLsbD i) hz
    simp only [BitVec.getLsbD_and, BitVec.getLsbD_zero] at hzi
    simp only [KnownBits.maskToWidth, BitVec.getLsbD_and, BitVec.getLsbD_or, BitVec.getLsbD_not,
      maskToWidth_getLsbD_fa _ _ i hi, BitVec.getLsbD_zero, hi, decide_true, Bool.true_and]
    by_cases hw : i < w
    · simp [hw, hzi]
    · simp [hw]
  · apply BitVec.eq_of_getLsbD_eq; intro i hi
    have hoi := congrArg (fun x => x.getLsbD i) ho
    simp only [BitVec.getLsbD_and] at hoi
    simp only [KnownBits.maskToWidth, BitVec.getLsbD_and, BitVec.getLsbD_not,
      maskToWidth_getLsbD_fa _ _ i hi, BitVec.getLsbD_zero, hi, decide_true, Bool.true_and]
    by_cases hw : i < w
    · simp [hw, hoi]
    · simp [hw]

private theorem absVal_top_contains (v : BitVec 128) : AbsVal.top.contains v := by
  refine ⟨⟨?_, ?_⟩, ⟨Nat.zero_le _, ?_⟩⟩
  · simp [AbsVal.top, KnownBits.top]
  · simp [AbsVal.top, KnownBits.top]
  · have hlt := v.isLt; simp [AbsVal.top, NatInterval.top]; omega

private theorem absVal_mask_sound (w : Nat) (a : AbsVal) (v : BitVec 128)
    (h : a.contains v) : (a.maskToWidth w).contains (Val.maskToWidth w v) := by
  refine ⟨knownBits_mask_sound w a.kb v h.1, ?_⟩
  unfold AbsVal.maskToWidth NatInterval.maskToWidth NatInterval.contains
  by_cases h128 : w ≥ 128
  · simp only [h128, ↓reduceIte]
    rw [maskToWidth_ge128 w h128 v]; exact h.2
  · simp only [h128, ↓reduceIte]
    have hle := maskToWidth_toNat_le w v
    exact ⟨Nat.zero_le _, Nat.le_min.mpr ⟨Nat.le_trans hle.1 h.2.2, hle.2 (by omega)⟩⟩

private theorem clampPack_masked (w : Nat) (hw : w ≤ 128) (sgn : Bool) (z : Int) :
    Val.maskToWidth w (BitVec.ofNat 128 (clampPack w sgn z).toNat) =
      BitVec.ofNat 128 (clampPack w sgn z).toNat := by
  unfold Val.maskToWidth
  apply BitVec.eq_of_toNat_eq
  have hlt_w : (clampPack w sgn z).toNat < 2 ^ w := (clampPack w sgn z).isLt
  have hle_128 : 2 ^ w ≤ 2 ^ 128 := Nat.pow_le_pow_right (by decide) hw
  have hlt_128 : (clampPack w sgn z).toNat < 2 ^ 128 := Nat.lt_of_lt_of_le hlt_w hle_128
  rw [BitVec.toNat_ofNat, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt_128, Nat.mod_eq_of_lt hlt_w, Nat.mod_eq_of_lt hlt_128]

private theorem evalBinop_masked (ty : Ty) (hsc : ty.isScalar = true) (op : BinOp) (ba bb : BitVec 128) :
    Val.maskToWidth ty.scalarWidth (evalBinop ty op ba bb).1 = (evalBinop ty op ba bb).1 := by
  have hwne : ty.scalarWidth ≠ 0 := by
    cases ty <;> simp [Ty.isScalar] at hsc <;> decide
  have hw128 : ty.scalarWidth ≤ 128 := by
    cases ty <;> simp [Ty.isScalar] at hsc <;> decide
  have hlt1 : 1 < 2 ^ ty.scalarWidth := by
    cases ty <;> simp [Ty.isScalar] at hsc <;> decide
  have hm0 : Val.maskToWidth ty.scalarWidth 0#128 = 0#128 := by
    unfold Val.maskToWidth; apply BitVec.eq_of_toNat_eq; simp
  have hm1 : Val.maskToWidth ty.scalarWidth 1#128 = 1#128 := by
    unfold Val.maskToWidth; apply BitVec.eq_of_toNat_eq
    simp [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt1]
  have hm_idemp : ∀ w x, Val.maskToWidth w (Val.maskToWidth w x) = Val.maskToWidth w x := by
    intro w x; apply BitVec.eq_of_getLsbD_eq; intro i hi
    simp [maskToWidth_getLsbD_fa _ _ i hi]
  cases op with
  | add =>
      simp only [evalBinop, satAdd, hwne, hsc, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      exact clampPack_masked ty.scalarWidth hw128 _ _
  | sub =>
      simp only [evalBinop, satSub, hwne, hsc, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      exact clampPack_masked ty.scalarWidth hw128 _ _
  | mul =>
      simp only [evalBinop, fixMul, hwne, hsc, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      exact clampPack_masked ty.scalarWidth hw128 _ _
  | div =>
      simp only [evalBinop, safeDiv, hwne, hsc, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      split
      · exact hm0
      · exact clampPack_masked ty.scalarWidth hw128 _ _
  | rem =>
      simp only [evalBinop, safeRem, hwne, hsc, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      split
      · exact hm0
      · exact clampPack_masked ty.scalarWidth hw128 _ _
  | band => simp only [evalBinop]; exact hm_idemp _ _
  | bor => simp only [evalBinop]; exact hm_idemp _ _
  | bxor => simp only [evalBinop]; exact hm_idemp _ _
  | shl => simp only [evalBinop]; exact hm_idemp _ _
  | shr =>
      simp only [evalBinop]
      split
      · exact clampPack_masked ty.scalarWidth hw128 _ _
      · exact hm_idemp _ _
  | eq => simp only [evalBinop]; split <;> first | exact hm1 | exact hm0
  | ne => simp only [evalBinop]; split <;> first | exact hm1 | exact hm0
  | lt => simp only [evalBinop]; split <;> first | exact hm1 | exact hm0
  | gt => simp only [evalBinop]; split <;> first | exact hm1 | exact hm0
  | le => simp only [evalBinop]; split <;> first | exact hm1 | exact hm0
  | ge => simp only [evalBinop]; split <;> first | exact hm1 | exact hm0

/-- Concrete environment agrees with abstract environment `aenv`. -/
def AbsEnvOk (aenv : String → AbsVal) (env : Env) : Prop :=
  ∀ x v, envLookup env x = some (.scalar v) → (aenv x).contains v

/-- Universal soundness of `absEvalExpr` over `RvsdgExpr` (KnownBits + Value Range). -/
theorem absEvalExpr_sound (aenv : String → AbsVal) (k : FnKind) (slices : List SliceRef)
    (env : Env) (mem : Mem) (henv : AbsEnvOk aenv env) :
    ∀ (e : RvsdgExpr) (v : BitVec 128) (c : CovMask),
      evalRvsdgExpr k slices env mem e = some (.scalar v, c) →
      (absEvalExpr aenv e).contains v
  | .lit ty raw, v, c, h => by
      simp only [evalRvsdgExpr, liftExpr, evalExpr, absEvalExpr] at h ⊢
      by_cases hsc : ty.isScalar = true
      · simp only [hsc, ↓reduceIte]
        cases hty : Val.ofTy ty raw with
        | none => simp [hty] at h
        | some vv =>
            simp only [hty, Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
            obtain ⟨rfl, _⟩ := h
            have hof : Val.ofTy ty raw = some (.scalar (Val.maskToWidth ty.scalarWidth raw)) := by
              cases ty <;> simp [Ty.isScalar] at hsc <;> rfl
            rw [hof] at hty; injection hty with hveq; injection hveq with hveq'
            subst hveq'
            refine ⟨⟨?_, ?_⟩, ⟨Nat.le_refl _, Nat.le_refl _⟩⟩
            · apply BitVec.eq_of_getLsbD_eq; intro i hi
              simp [AbsVal.ofConst, KnownBits.ofConst, BitVec.getLsbD_and, BitVec.getLsbD_not, hi]
            · apply BitVec.eq_of_getLsbD_eq; intro i hi
              simp [AbsVal.ofConst, KnownBits.ofConst, BitVec.getLsbD_and]
      · simp only [hsc, Bool.false_eq_true, ↓reduceIte]
        exact absVal_top_contains v
  | .var x, v, c, h => by
      simp only [evalRvsdgExpr, liftExpr, evalExpr] at h
      cases hl : envLookup env x with
      | none => simp [hl] at h
      | some vv =>
          simp only [hl, Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
          obtain ⟨rfl, _⟩ := h
          exact henv x v hl
  | .castE ty a, v, c, h => by
      simp only [evalRvsdgExpr, liftExpr, evalExpr, absEvalExpr] at h ⊢
      by_cases hsc : ty.isScalar = true
      · simp only [hsc, ↓reduceIte]
        cases ha : evalExpr k slices env mem (liftExpr a) with
        | none => simp [ha] at h
        | some pa =>
            obtain ⟨va, ca⟩ := pa
            simp only [ha] at h
            cases va with
            | scalar ba =>
                simp only [scalarOf, Option.bind_some] at h
                have hof : Val.ofTy ty ba = some (.scalar (Val.maskToWidth ty.scalarWidth ba)) := by
                  cases ty <;> simp [Ty.isScalar] at hsc <;> rfl
                rw [hof] at h
                simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq, Val.scalar.injEq] at h
                obtain ⟨rfl, _⟩ := h
                have hba := absEvalExpr_sound aenv k slices env mem henv a ba ca ha
                exact absVal_mask_sound ty.scalarWidth _ ba hba
            | _ => simp [scalarOf] at h
      · simp only [hsc, Bool.false_eq_true, ↓reduceIte]
        exact absVal_top_contains v
  | .binop ty op a b, v, c, h => by
      simp only [evalRvsdgExpr, liftExpr, evalExpr, absEvalExpr] at h ⊢
      by_cases hsc : ty.isScalar = true
      · simp only [hsc, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
        cases ha : evalExpr k slices env mem (liftExpr a) with
        | none => simp [ha] at h
        | some pa =>
            obtain ⟨va, ca⟩ := pa
            cases hb : evalExpr k slices env mem (liftExpr b) with
            | none => simp [ha, hb] at h
            | some pb =>
                obtain ⟨vb, cb⟩ := pb
                simp only [ha, hb] at h
                cases va with
                | scalar ba =>
                    cases vb with
                    | scalar bb =>
                        simp only [scalarOf, Option.some.injEq, Prod.mk.injEq, Val.scalar.injEq] at h
                        obtain ⟨hv, _⟩ := h
                        have hba := absEvalExpr_sound aenv k slices env mem henv a ba ca ha
                        have hbb := absEvalExpr_sound aenv k slices env mem henv b bb cb hb
                        subst hv
                        cases op with
                        | band =>
                            have hkb : (KnownBits.band (absEvalExpr aenv a).kb (absEvalExpr aenv b).kb).contains (ba &&& bb) := by
                              obtain ⟨hza, hoa⟩ := hba.1; obtain ⟨hzb, hob⟩ := hbb.1
                              constructor
                              · apply BitVec.eq_of_getLsbD_eq; intro i hi
                                have h1 := congrArg (fun x => x.getLsbD i) hza
                                have h2 := congrArg (fun x => x.getLsbD i) hzb
                                simp only [BitVec.getLsbD_and, BitVec.getLsbD_zero] at h1 h2
                                simp only [KnownBits.band, BitVec.getLsbD_and, BitVec.getLsbD_or, BitVec.getLsbD_zero]
                                cases hba_i : ba.getLsbD i <;> cases hbb_i : bb.getLsbD i <;>
                                cases hza_i : (absEvalExpr aenv a).kb.zeros.getLsbD i <;>
                                cases hzb_i : (absEvalExpr aenv b).kb.zeros.getLsbD i <;> simp_all
                              · apply BitVec.eq_of_getLsbD_eq; intro i hi
                                have h1 := congrArg (fun x => x.getLsbD i) hoa
                                have h2 := congrArg (fun x => x.getLsbD i) hob
                                simp only [BitVec.getLsbD_and] at h1 h2
                                simp only [KnownBits.band, BitVec.getLsbD_and]
                                cases hba_i : ba.getLsbD i <;> cases hbb_i : bb.getLsbD i <;>
                                cases hoa_i : (absEvalExpr aenv a).kb.ones.getLsbD i <;>
                                cases hob_i : (absEvalExpr aenv b).kb.ones.getLsbD i <;> simp_all
                            refine ⟨knownBits_mask_sound ty.scalarWidth _ (ba &&& bb) hkb, ⟨Nat.zero_le _, ?_⟩⟩
                            simp only [evalBinop]
                            have hle := maskToWidth_toNat_le ty.scalarWidth (ba &&& bb)
                            have ha_le : (ba &&& bb).toNat ≤ (absEvalExpr aenv a).iv.hi :=
                              Nat.le_trans (bitvec_and_le_left ba bb) hba.2.2
                            have hb_le : (ba &&& bb).toNat ≤ (absEvalExpr aenv b).iv.hi :=
                              Nat.le_trans (bitvec_and_le_right ba bb) hbb.2.2
                            apply Nat.le_min.mpr
                            refine ⟨Nat.le_min.mpr ⟨Nat.le_trans hle.1 ha_le, Nat.le_trans hle.1 hb_le⟩, ?_⟩
                            by_cases hw : ty.scalarWidth ≥ 128
                            · simp only [hw, ↓reduceIte]; have := (Val.maskToWidth ty.scalarWidth (ba &&& bb)).isLt; omega
                            · simp only [hw, ↓reduceIte]; exact hle.2 (by omega)
                        | bor =>
                            have hkb : (KnownBits.bor (absEvalExpr aenv a).kb (absEvalExpr aenv b).kb).contains (ba ||| bb) := by
                              obtain ⟨hza, hoa⟩ := hba.1; obtain ⟨hzb, hob⟩ := hbb.1
                              constructor
                              · apply BitVec.eq_of_getLsbD_eq; intro i hi
                                have h1 := congrArg (fun x => x.getLsbD i) hza
                                have h2 := congrArg (fun x => x.getLsbD i) hzb
                                simp only [BitVec.getLsbD_and, BitVec.getLsbD_zero] at h1 h2
                                simp only [KnownBits.bor, BitVec.getLsbD_and, BitVec.getLsbD_or, BitVec.getLsbD_zero]
                                cases hba_i : ba.getLsbD i <;> cases hbb_i : bb.getLsbD i <;>
                                cases hza_i : (absEvalExpr aenv a).kb.zeros.getLsbD i <;>
                                cases hzb_i : (absEvalExpr aenv b).kb.zeros.getLsbD i <;> simp_all
                              · apply BitVec.eq_of_getLsbD_eq; intro i hi
                                have h1 := congrArg (fun x => x.getLsbD i) hoa
                                have h2 := congrArg (fun x => x.getLsbD i) hob
                                simp only [BitVec.getLsbD_and] at h1 h2
                                simp only [KnownBits.bor, BitVec.getLsbD_and, BitVec.getLsbD_or]
                                cases hba_i : ba.getLsbD i <;> cases hbb_i : bb.getLsbD i <;>
                                cases hoa_i : (absEvalExpr aenv a).kb.ones.getLsbD i <;>
                                cases hob_i : (absEvalExpr aenv b).kb.ones.getLsbD i <;> simp_all
                            refine ⟨knownBits_mask_sound ty.scalarWidth _ (ba ||| bb) hkb, ?_⟩
                            simp only [evalBinop, NatInterval.contains]
                            by_cases hw : ty.scalarWidth ≥ 128
                            · simp only [hw, ↓reduceIte]
                              rw [maskToWidth_ge128 ty.scalarWidth hw (ba ||| bb)]
                              have hor_l : ba.toNat ≤ (ba ||| bb).toNat := by
                                rw [BitVec.toNat_or]; exact Nat.left_le_or
                              have hor_r : bb.toNat ≤ (ba ||| bb).toNat := by
                                rw [BitVec.toNat_or]; exact Nat.right_le_or
                              refine ⟨Nat.max_le.mpr ⟨Nat.le_trans hba.2.1 hor_l, Nat.le_trans hbb.2.1 hor_r⟩, ?_⟩
                              have := (ba ||| bb).isLt; omega
                            · simp only [hw, ↓reduceIte]
                              exact ⟨Nat.zero_le _, (maskToWidth_toNat_le ty.scalarWidth _).2 (by omega)⟩
                        | bxor =>
                            have hkb : (KnownBits.bxor (absEvalExpr aenv a).kb (absEvalExpr aenv b).kb).contains (ba ^^^ bb) := by
                              obtain ⟨hza, hoa⟩ := hba.1; obtain ⟨hzb, hob⟩ := hbb.1
                              constructor
                              · apply BitVec.eq_of_getLsbD_eq; intro i hi
                                have h1 := congrArg (fun x => x.getLsbD i) hza
                                have h2 := congrArg (fun x => x.getLsbD i) hzb
                                have h3 := congrArg (fun x => x.getLsbD i) hoa
                                have h4 := congrArg (fun x => x.getLsbD i) hob
                                simp only [BitVec.getLsbD_and, BitVec.getLsbD_zero] at h1 h2 h3 h4
                                simp only [KnownBits.bxor, BitVec.getLsbD_and, BitVec.getLsbD_or, BitVec.getLsbD_xor, BitVec.getLsbD_zero]
                                cases hba_i : ba.getLsbD i <;> cases hbb_i : bb.getLsbD i <;>
                                cases hza_i : (absEvalExpr aenv a).kb.zeros.getLsbD i <;>
                                cases hzb_i : (absEvalExpr aenv b).kb.zeros.getLsbD i <;>
                                cases hoa_i : (absEvalExpr aenv a).kb.ones.getLsbD i <;>
                                cases hob_i : (absEvalExpr aenv b).kb.ones.getLsbD i <;> simp_all
                              · apply BitVec.eq_of_getLsbD_eq; intro i hi
                                have h1 := congrArg (fun x => x.getLsbD i) hza
                                have h2 := congrArg (fun x => x.getLsbD i) hzb
                                have h3 := congrArg (fun x => x.getLsbD i) hoa
                                have h4 := congrArg (fun x => x.getLsbD i) hob
                                simp only [BitVec.getLsbD_and, BitVec.getLsbD_zero] at h1 h2 h3 h4
                                simp only [KnownBits.bxor, BitVec.getLsbD_and, BitVec.getLsbD_or, BitVec.getLsbD_xor]
                                cases hba_i : ba.getLsbD i <;> cases hbb_i : bb.getLsbD i <;>
                                cases hza_i : (absEvalExpr aenv a).kb.zeros.getLsbD i <;>
                                cases hzb_i : (absEvalExpr aenv b).kb.zeros.getLsbD i <;>
                                cases hoa_i : (absEvalExpr aenv a).kb.ones.getLsbD i <;>
                                cases hob_i : (absEvalExpr aenv b).kb.ones.getLsbD i <;> simp_all
                            refine ⟨knownBits_mask_sound ty.scalarWidth _ (ba ^^^ bb) hkb, ⟨Nat.zero_le _, ?_⟩⟩
                            simp only [evalBinop]
                            by_cases hw : ty.scalarWidth ≥ 128
                            · simp only [hw, ↓reduceIte]; have := (Val.maskToWidth ty.scalarWidth (ba ^^^ bb)).isLt; omega
                            · simp only [hw, ↓reduceIte]; exact (maskToWidth_toNat_le ty.scalarWidth _).2 (by omega)
                        | _ =>
                            rw [← evalBinop_masked ty hsc _ ba bb]
                            exact absVal_mask_sound ty.scalarWidth AbsVal.top _ (absVal_top_contains _)
                    | _ => simp [scalarOf] at h
                | _ => simp [scalarOf] at h
      · simp only [hsc, Bool.not_false, ↓reduceIte]
        exact absVal_top_contains v
  | .unop _ _ _, v, _, _ => absVal_top_contains v
  | .loadE _ _ _, v, _, _ => absVal_top_contains v
  | .sizeOfE _, v, _, _ => absVal_top_contains v
  | .alignOfE _, v, _, _ => absVal_top_contains v
  | .offsetOfE _ _, v, _, _ => absVal_top_contains v
  | .laneE _ _ _, v, _, _ => absVal_top_contains v
  | .enumMk _ _ _, v, _, _ => absVal_top_contains v
  | .structMk _ _, v, _, _ => absVal_top_contains v

/-- Demanded-bits redundant mask elimination corollary:
    if `KnownBits` proves every bit outside `mask` is already `0`, then `v &&& mask = v`. -/
theorem demandedMask_elim_sound (kb : KnownBits) (v mask : BitVec 128)
    (h : kb.contains v)
    (hdem : (kb.zeros &&& (~~~mask)) = ~~~mask) :
    v &&& mask = v := by
  obtain ⟨hz, _⟩ := h
  apply BitVec.eq_of_getLsbD_eq; intro i hi
  have hzi := congrArg (fun x => x.getLsbD i) hz
  have hdi := congrArg (fun x => x.getLsbD i) hdem
  simp only [BitVec.getLsbD_and, BitVec.getLsbD_not, BitVec.getLsbD_zero, hi, decide_true, Bool.true_and] at hzi hdi ⊢
  cases hm : mask.getLsbD i with
  | true => simp
  | false =>
      simp only [hm, Bool.not_false, Bool.and_true] at hdi
      rw [hdi, Bool.and_true] at hzi
      simp [hzi]

/-- Dead saturation/bounds clamp elimination corollary:
    if `NatInterval` proves `lo ≤ v.toNat ≤ hi`, clamping to `[lo, hi]` is the identity. -/
theorem deadClamp_elim_sound (iv : NatInterval) (v : BitVec 128) (lo hi : Nat)
    (h : iv.contains v) (hlo : lo ≤ iv.lo) (hhi : iv.hi ≤ hi) :
    min hi (max lo v.toNat) = v.toNat := by
  obtain ⟨h1, h2⟩ := h; omega

/-- Certified `i16x8 → i8x16` lane demotion theorem:
    whenever two signed `i16` values `a, b` satisfy `-64 ≤ a ≤ 63` and `-64 ≤ b ≤ 63`,
    signed saturating 8-bit addition (`i8x16.add_sat_s`) produces the EXACT same
    integer result as signed saturating 16-bit addition (`i16x8.add_sat_s`) —
    enabling 2× SIMD lane packing (`i16x8 → i8x16`) with zero precision loss! -/
theorem laneNarrow_i16_to_i8_satAdd_exact (a b : Int)
    (ha : -64 ≤ a ∧ a ≤ 63) (hb : -64 ≤ b ∧ b ≤ 63) :
    max (-128) (min 127 (a + b)) = max (-32768) (min 32767 (a + b)) ∧
    max (-128) (min 127 (a + b)) = a + b := by
  omega

/-! ## 5. Residue Number Systems (RNS) & Carry-Save Redundant SIMD Lanes -/

/-- Certificate for a 3-modulus coprime RNS basis `(m1, m2, m3)` with Garner CRT
    inverses `inv12` (`m1 * inv12 ≡ 1 mod m2`) and `inv12_3` (`m1*m2 * inv12_3 ≡ 1 mod m3`). -/
structure RnsBasisCert where
  m1 : Nat
  m2 : Nat
  m3 : Nat
  inv12 : Nat
  inv12_3 : Nat
  deriving DecidableEq, Repr

def RnsBasisCert.modulus (c : RnsBasisCert) : Nat := c.m1 * c.m2 * c.m3

/-- O(1) kernel checker for a 3-modulus RNS CRT basis certificate. -/
def checkRnsBasisCert (c : RnsBasisCert) : Bool :=
  decide (1 < c.m1) &&
  decide (1 < c.m2) &&
  decide (1 < c.m3) &&
  decide ((c.m1 * c.inv12) % c.m2 = 1) &&
  decide (((c.m1 * c.m2) * c.inv12_3) % c.m3 = 1)

/-- Encode an integer into 3 independent carry-free SIMD residue lanes. -/
def rnsEncode (c : RnsBasisCert) (x : Nat) : Nat × Nat × Nat :=
  (x % c.m1, x % c.m2, x % c.m3)

/-- Carry-free per-lane RNS addition. -/
def rnsAdd (c : RnsBasisCert) (a b : Nat × Nat × Nat) : Nat × Nat × Nat :=
  ((a.1 + b.1) % c.m1, (a.2.1 + b.2.1) % c.m2, (a.2.2 + b.2.2) % c.m3)

/-- Carry-free per-lane RNS multiplication. -/
def rnsMul (c : RnsBasisCert) (a b : Nat × Nat × Nat) : Nat × Nat × Nat :=
  ((a.1 * b.1) % c.m1, (a.2.1 * b.2.1) % c.m2, (a.2.2 * b.2.2) % c.m3)

/-- Exact Garner CRT decode recovering `x ∈ [0, m1 * m2 * m3)` from `(r1, r2, r3)`. -/
def rnsDecode (c : RnsBasisCert) (r : Nat × Nat × Nat) : Nat :=
  let r1 := r.1 % c.m1
  let r2 := r.2.1 % c.m2
  let r3 := r.2.2 % c.m3
  let u2 := ((r2 + c.m2 - r1 % c.m2) * c.inv12) % c.m2
  let x12 := r1 + c.m1 * u2
  let u3 := ((r3 + c.m3 - x12 % c.m3) * c.inv12_3) % c.m3
  x12 + (c.m1 * c.m2) * u3

private theorem rnsDecode_props (c : RnsBasisCert) (hcert : checkRnsBasisCert c = true)
    (r : Nat × Nat × Nat) :
    let x := rnsDecode c r
    x < c.modulus ∧
    x % c.m1 = r.1 % c.m1 ∧
    x % c.m2 = r.2.1 % c.m2 ∧
    x % c.m3 = r.2.2 % c.m3 := by
  simp only [checkRnsBasisCert, Bool.and_eq_true, decide_eq_true_eq] at hcert
  obtain ⟨⟨⟨⟨hm1, hm2⟩, hm3⟩, hinv12⟩, hinv123⟩ := hcert
  have hm1_pos : 0 < c.m1 := by omega
  have hm2_pos : 0 < c.m2 := by omega
  have hm3_pos : 0 < c.m3 := by omega
  let r1 := r.1 % c.m1
  let r2 := r.2.1 % c.m2
  let r3 := r.2.2 % c.m3
  have hr1 : r1 < c.m1 := Nat.mod_lt _ hm1_pos
  have hr2 : r2 < c.m2 := Nat.mod_lt _ hm2_pos
  have hr3 : r3 < c.m3 := Nat.mod_lt _ hm3_pos
  let u2 := ((r2 + c.m2 - r1 % c.m2) * c.inv12) % c.m2
  have hu2 : u2 < c.m2 := Nat.mod_lt _ hm2_pos
  let x12 := r1 + c.m1 * u2
  have hx12_lt : x12 < c.m1 * c.m2 := by
    calc r1 + c.m1 * u2 < c.m1 + c.m1 * u2 := Nat.add_lt_add_right hr1 _
      _ = c.m1 * (u2 + 1) := by rw [Nat.mul_add, Nat.mul_one, Nat.add_comm]
      _ ≤ c.m1 * c.m2 := Nat.mul_le_mul_left c.m1 hu2
  let u3 := ((r3 + c.m3 - x12 % c.m3) * c.inv12_3) % c.m3
  have hu3 : u3 < c.m3 := Nat.mod_lt _ hm3_pos
  let x := x12 + (c.m1 * c.m2) * u3
  have hx_lt : x < c.modulus := by
    unfold RnsBasisCert.modulus
    calc x12 + (c.m1 * c.m2) * u3
        < c.m1 * c.m2 + (c.m1 * c.m2) * u3 := Nat.add_lt_add_right hx12_lt _
      _ = (c.m1 * c.m2) * (u3 + 1) := by rw [Nat.mul_add, Nat.mul_one, Nat.add_comm]
      _ ≤ (c.m1 * c.m2) * c.m3 := Nat.mul_le_mul_left _ hu3
  have hx_m1 : x % c.m1 = r1 := by
    have hmul : c.m1 * u2 + (c.m1 * c.m2) * u3 = c.m1 * (u2 + c.m2 * u3) := by
      rw [Nat.mul_add, Nat.mul_assoc]
    have hx_eq : x = r1 + c.m1 * (u2 + c.m2 * u3) := by
      change r1 + c.m1 * u2 + c.m1 * c.m2 * u3 = r1 + c.m1 * (u2 + c.m2 * u3)
      omega
    rw [hx_eq, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hr1]
  have hx12_m2 : x12 % c.m2 = r2 := by
    have hstep : (c.m1 * u2) % c.m2 = (r2 + c.m2 - r1 % c.m2) % c.m2 := by
      rw [Nat.mul_mod, Nat.mod_mod, ← Nat.mul_mod]
      have hassoc : c.m1 * ((r2 + c.m2 - r1 % c.m2) * c.inv12) =
          (c.m1 * c.inv12) * (r2 + c.m2 - r1 % c.m2) := by
        rw [Nat.mul_comm (r2 + c.m2 - r1 % c.m2) c.inv12, Nat.mul_assoc]
      rw [hassoc, Nat.mul_mod, hinv12, Nat.one_mul, Nat.mod_mod]
    have hadd : (r1 + c.m1 * u2) % c.m2 = (r1 % c.m2 + (r2 + c.m2 - r1 % c.m2)) % c.m2 := by
      calc (r1 + c.m1 * u2) % c.m2
          = (r1 % c.m2 + (c.m1 * u2) % c.m2) % c.m2 := Nat.add_mod _ _ _
        _ = (r1 % c.m2 + (r2 + c.m2 - r1 % c.m2) % c.m2) % c.m2 := by rw [hstep]
        _ = (r1 % c.m2 % c.m2 + (r2 + c.m2 - r1 % c.m2) % c.m2) % c.m2 := by rw [Nat.mod_mod]
        _ = (r1 % c.m2 + (r2 + c.m2 - r1 % c.m2)) % c.m2 := (Nat.add_mod _ _ _).symm
    have hr1m : r1 % c.m2 < c.m2 := Nat.mod_lt _ hm2_pos
    have hsum : r1 % c.m2 + (r2 + c.m2 - r1 % c.m2) = r2 + c.m2 := by omega
    rw [show x12 = r1 + c.m1 * u2 from rfl, hadd, hsum, Nat.add_mod_right, Nat.mod_eq_of_lt hr2]
  have hx_m2 : x % c.m2 = r2 := by
    have hmul : (c.m1 * c.m2) * u3 = c.m2 * (c.m1 * u3) := by
      rw [Nat.mul_comm c.m1 c.m2, Nat.mul_assoc]
    have hx_eq : x = x12 + c.m2 * (c.m1 * u3) := by
      change x12 + c.m1 * c.m2 * u3 = x12 + c.m2 * (c.m1 * u3)
      rw [hmul]
    rw [hx_eq, Nat.add_mul_mod_self_left, hx12_m2]
  have hx_m3 : x % c.m3 = r3 := by
    have hstep : ((c.m1 * c.m2) * u3) % c.m3 = (r3 + c.m3 - x12 % c.m3) % c.m3 := by
      rw [Nat.mul_mod, Nat.mod_mod, ← Nat.mul_mod]
      have hassoc : (c.m1 * c.m2) * ((r3 + c.m3 - x12 % c.m3) * c.inv12_3) =
          ((c.m1 * c.m2) * c.inv12_3) * (r3 + c.m3 - x12 % c.m3) := by
        rw [Nat.mul_comm (r3 + c.m3 - x12 % c.m3) c.inv12_3, ← Nat.mul_assoc]
      rw [hassoc, Nat.mul_mod, hinv123, Nat.one_mul, Nat.mod_mod]
    have hadd : (x12 + (c.m1 * c.m2) * u3) % c.m3 = (x12 % c.m3 + (r3 + c.m3 - x12 % c.m3)) % c.m3 := by
      calc (x12 + (c.m1 * c.m2) * u3) % c.m3
          = (x12 % c.m3 + ((c.m1 * c.m2) * u3) % c.m3) % c.m3 := Nat.add_mod _ _ _
        _ = (x12 % c.m3 + (r3 + c.m3 - x12 % c.m3) % c.m3) % c.m3 := by rw [hstep]
        _ = (x12 % c.m3 % c.m3 + (r3 + c.m3 - x12 % c.m3) % c.m3) % c.m3 := by rw [Nat.mod_mod]
        _ = (x12 % c.m3 + (r3 + c.m3 - x12 % c.m3)) % c.m3 := (Nat.add_mod _ _ _).symm
    have hx12m : x12 % c.m3 < c.m3 := Nat.mod_lt _ hm3_pos
    have hsum : x12 % c.m3 + (r3 + c.m3 - x12 % c.m3) = r3 + c.m3 := by omega
    rw [show x = x12 + (c.m1 * c.m2) * u3 from rfl, hadd, hsum, Nat.add_mod_right, Nat.mod_eq_of_lt hr3]
  exact ⟨hx_lt, hx_m1, hx_m2, hx_m3⟩

private theorem crt_unique_pair (m1 m2 inv12 a b : Nat)
    (hm1 : 0 < m1) (hm2 : 0 < m2) (hinv : (m1 * inv12) % m2 = 1)
    (ha : a < m1 * m2) (hb : b < m1 * m2)
    (h1 : a % m1 = b % m1) (h2 : a % m2 = b % m2) : a = b := by
  have hqa_lt : a / m1 < m2 := by rw [Nat.div_lt_iff_lt_mul hm1]; rwa [Nat.mul_comm]
  have hqb_lt : b / m1 < m2 := by rw [Nat.div_lt_iff_lt_mul hm1]; rwa [Nat.mul_comm]
  have ha_eq : a = m1 * (a / m1) + a % m1 := (Nat.div_add_mod a m1).symm
  have hb_eq : b = m1 * (b / m1) + b % m1 := (Nat.div_add_mod b m1).symm
  have hdiff_mod : (m1 * (a / m1)) % m2 = (m1 * (b / m1)) % m2 := by
    have h2a : (m1 * (a / m1) + a % m1) % m2 = (m1 * (b / m1) + a % m1) % m2 := by
      rw [← ha_eq, h1, ← hb_eq, h2]
    have h2b : ((m1 * (a / m1)) % m2 + (a % m1) % m2) % m2 =
               ((m1 * (b / m1)) % m2 + (a % m1) % m2) % m2 := by
      rw [← Nat.add_mod, ← Nat.add_mod]; exact h2a
    have hlt1 := Nat.mod_lt (m1 * (a / m1)) hm2
    have hlt2 := Nat.mod_lt (m1 * (b / m1)) hm2
    have hlt3 := Nat.mod_lt (a % m1) hm2
    have hcancel : ∀ (p q r m : Nat), p < m → q < m → r < m → (p + r) % m = (q + r) % m → p = q := by
      intro p q r m hp hq hr heq
      have hwrap : ∀ (u : Nat), m ≤ u → u < 2 * m → u % m = u - m := by
        intro u hge hlt
        calc u % m = ((u - m) + m) % m := by congr 1; omega
          _ = (u - m) % m := Nat.add_mod_right _ _
          _ = u - m := Nat.mod_eq_of_lt (by omega)
      by_cases hpr : p + r < m
      · by_cases hqr : q + r < m
        · rw [Nat.mod_eq_of_lt hpr, Nat.mod_eq_of_lt hqr] at heq; omega
        · rw [Nat.mod_eq_of_lt hpr, hwrap (q + r) (by omega) (by omega)] at heq; omega
      · by_cases hqr : q + r < m
        · rw [hwrap (p + r) (by omega) (by omega), Nat.mod_eq_of_lt hqr] at heq; omega
        · rw [hwrap (p + r) (by omega) (by omega), hwrap (q + r) (by omega) (by omega)] at heq; omega
    exact hcancel _ _ _ m2 hlt1 hlt2 hlt3 h2b
  have hq_eq : (a / m1) % m2 = (b / m1) % m2 := by
    have mul_inv : ∀ q, ((m1 * q) * inv12) % m2 = q % m2 := by
      intro q
      rw [Nat.mul_comm m1 q, Nat.mul_assoc, Nat.mul_mod, hinv, Nat.mul_one, Nat.mod_mod]
    rw [← mul_inv (a / m1), ← mul_inv (b / m1), Nat.mul_mod (m1 * (a / m1)), hdiff_mod, ← Nat.mul_mod]
  rw [Nat.mod_eq_of_lt hqa_lt, Nat.mod_eq_of_lt hqb_lt] at hq_eq
  rw [ha_eq, hb_eq, hq_eq, h1]

/-- Exact Chinese Remainder Theorem (CRT) round-trip for any certified 3-modulus RNS basis. -/
theorem rns_crt_roundtrip (c : RnsBasisCert) (hcert : checkRnsBasisCert c = true) :
    ∀ x : Nat, x < c.modulus → rnsDecode c (rnsEncode c x) = x := by
  have hprops := rnsDecode_props c hcert
  simp only [checkRnsBasisCert, Bool.and_eq_true, decide_eq_true_eq] at hcert
  obtain ⟨⟨⟨⟨hm1, hm2⟩, hm3⟩, hinv12⟩, hinv123⟩ := hcert
  intro x hx
  obtain ⟨hd_lt, hd1, hd2, hd3⟩ := hprops (rnsEncode c x)
  simp only [rnsEncode, Nat.mod_mod] at hd1 hd2 hd3
  have hm12_pos : 0 < c.m1 * c.m2 := Nat.mul_pos (by omega) (by omega)
  have hmod12 : rnsDecode c (rnsEncode c x) % (c.m1 * c.m2) = x % (c.m1 * c.m2) := by
    apply crt_unique_pair c.m1 c.m2 c.inv12 _ _ (by omega) (by omega) hinv12
      (Nat.mod_lt _ hm12_pos) (Nat.mod_lt _ hm12_pos)
    · rw [Nat.mod_mod_of_dvd _ ⟨c.m2, rfl⟩, Nat.mod_mod_of_dvd _ ⟨c.m2, rfl⟩]
      exact hd1
    · rw [Nat.mod_mod_of_dvd _ ⟨c.m1, Nat.mul_comm _ _⟩, Nat.mod_mod_of_dvd _ ⟨c.m1, Nat.mul_comm _ _⟩]
      exact hd2
  exact crt_unique_pair (c.m1 * c.m2) c.m3 c.inv12_3 (rnsDecode c (rnsEncode c x)) x hm12_pos (by omega) hinv123 hd_lt hx hmod12 hd3

/-- RNS ring homomorphism for addition: carry-free per-lane add decodes to `(a + b) % M`. -/
theorem rns_homomorphism_add (c : RnsBasisCert) (hcert : checkRnsBasisCert c = true) (a b : Nat) :
    rnsDecode c (rnsAdd c (rnsEncode c a) (rnsEncode c b)) = (a + b) % c.modulus := by
  have henc : rnsAdd c (rnsEncode c a) (rnsEncode c b) = rnsEncode c ((a + b) % c.modulus) := by
    simp only [rnsAdd, rnsEncode, RnsBasisCert.modulus]
    have hd1 : c.m1 ∣ c.m1 * c.m2 * c.m3 := ⟨c.m2 * c.m3, Nat.mul_assoc c.m1 c.m2 c.m3⟩
    have hd2 : c.m2 ∣ c.m1 * c.m2 * c.m3 := ⟨c.m1 * c.m3, by rw [Nat.mul_comm c.m1 c.m2, Nat.mul_assoc]⟩
    have hd3 : c.m3 ∣ c.m1 * c.m2 * c.m3 := ⟨c.m1 * c.m2, Nat.mul_comm _ _⟩
    rw [Nat.mod_mod_of_dvd _ hd1, Nat.mod_mod_of_dvd _ hd2, Nat.mod_mod_of_dvd _ hd3]
    simp only [← Nat.add_mod]
  rw [henc]
  simp only [checkRnsBasisCert, Bool.and_eq_true, decide_eq_true_eq] at hcert
  have hM_pos : 0 < c.modulus := by
    unfold RnsBasisCert.modulus
    exact Nat.mul_pos (Nat.mul_pos (by omega) (by omega)) (by omega)
  exact rns_crt_roundtrip c (by
    simp only [checkRnsBasisCert, Bool.and_eq_true, decide_eq_true_eq]
    exact hcert) _ (Nat.mod_lt _ hM_pos)

/-- RNS ring homomorphism for multiplication: carry-free per-lane mul decodes to `(a * b) % M`. -/
theorem rns_homomorphism_mul (c : RnsBasisCert) (hcert : checkRnsBasisCert c = true) (a b : Nat) :
    rnsDecode c (rnsMul c (rnsEncode c a) (rnsEncode c b)) = (a * b) % c.modulus := by
  have henc : rnsMul c (rnsEncode c a) (rnsEncode c b) = rnsEncode c ((a * b) % c.modulus) := by
    simp only [rnsMul, rnsEncode, RnsBasisCert.modulus]
    have hd1 : c.m1 ∣ c.m1 * c.m2 * c.m3 := ⟨c.m2 * c.m3, Nat.mul_assoc c.m1 c.m2 c.m3⟩
    have hd2 : c.m2 ∣ c.m1 * c.m2 * c.m3 := ⟨c.m1 * c.m3, by rw [Nat.mul_comm c.m1 c.m2, Nat.mul_assoc]⟩
    have hd3 : c.m3 ∣ c.m1 * c.m2 * c.m3 := ⟨c.m1 * c.m2, Nat.mul_comm _ _⟩
    rw [Nat.mod_mod_of_dvd _ hd1, Nat.mod_mod_of_dvd _ hd2, Nat.mod_mod_of_dvd _ hd3]
    simp only [← Nat.mul_mod]
  rw [henc]
  simp only [checkRnsBasisCert, Bool.and_eq_true, decide_eq_true_eq] at hcert
  have hM_pos : 0 < c.modulus := by
    unfold RnsBasisCert.modulus
    exact Nat.mul_pos (Nat.mul_pos (by omega) (by omega)) (by omega)
  exact rns_crt_roundtrip c (by
    simp only [checkRnsBasisCert, Bool.and_eq_true, decide_eq_true_eq]
    exact hcert) _ (Nat.mod_lt _ hM_pos)

/-- Carry-save adder (CSA) single step on `BitVec w`:
    deferred carry resolution without ripple-carry propagation inside loop bodies. -/
def csaStep {w : Nat} (sc : BitVec w × BitVec w) (x : BitVec w) : BitVec w × BitVec w :=
  let s := sc.1
  let c := sc.2
  (s ^^^ c ^^^ x, ((s &&& c) ||| (s &&& x) ||| (c &&& x)) <<< 1)

private theorem nat_xor_add_two_and (a b : Nat) :
    (a ^^^ b) + 2 * (a &&& b) = a + b := by
  by_cases ha : a = 0
  · subst ha; simp
  · have hrec := nat_xor_add_two_and (a / 2) (b / 2)
    have ha2 : a % 2 = 0 ∨ a % 2 = 1 := by omega
    have hb2 : b % 2 = 0 ∨ b % 2 = 1 := by omega
    have hlt_x : a % 2 ^^^ b % 2 < 2 := by
      rcases ha2 with h | h <;> rcases hb2 with g | g <;> rw [h, g] <;> decide
    have hlt_a : a % 2 &&& b % 2 < 2 := by
      rcases ha2 with h | h <;> rcases hb2 with g | g <;> rw [h, g] <;> decide
    have hx : a ^^^ b = 2 * ((a / 2) ^^^ (b / 2)) + ((a % 2) ^^^ (b % 2)) := by
      apply Nat.eq_of_testBit_eq; intro k
      cases k with
      | zero =>
          have h1 : (2 * ((a / 2) ^^^ (b / 2)) + (a % 2 ^^^ b % 2)) % 2 = (a % 2 ^^^ b % 2) % 2 := by
            rw [Nat.add_mod, Nat.mul_mod_right, Nat.zero_add, Nat.mod_mod]
          rw [Nat.testBit_xor, Nat.testBit_zero, Nat.testBit_zero, Nat.testBit_zero, h1]
          rcases ha2 with h | h <;> rcases hb2 with g | g <;> rw [h, g] <;> decide
      | succ k' =>
          have h2 : (2 * ((a / 2) ^^^ (b / 2)) + (a % 2 ^^^ b % 2)) / 2 = (a / 2) ^^^ (b / 2) := by omega
          rw [Nat.testBit_xor, Nat.testBit_succ, Nat.testBit_succ, Nat.testBit_succ, h2, Nat.testBit_xor]
    have hand : a &&& b = 2 * ((a / 2) &&& (b / 2)) + ((a % 2) &&& (b % 2)) := by
      apply Nat.eq_of_testBit_eq; intro k
      cases k with
      | zero =>
          have h1 : (2 * ((a / 2) &&& (b / 2)) + (a % 2 &&& b % 2)) % 2 = (a % 2 &&& b % 2) % 2 := by
            rw [Nat.add_mod, Nat.mul_mod_right, Nat.zero_add, Nat.mod_mod]
          rw [Nat.testBit_and, Nat.testBit_zero, Nat.testBit_zero, Nat.testBit_zero, h1]
          rcases ha2 with h | h <;> rcases hb2 with g | g <;> rw [h, g] <;> decide
      | succ k' =>
          have h2 : (2 * ((a / 2) &&& (b / 2)) + (a % 2 &&& b % 2)) / 2 = (a / 2) &&& (b / 2) := by omega
          rw [Nat.testBit_and, Nat.testBit_succ, Nat.testBit_succ, Nat.testBit_succ, h2, Nat.testBit_and]
    have hbit : (a % 2 ^^^ b % 2) + 2 * (a % 2 &&& b % 2) = a % 2 + b % 2 := by
      rcases ha2 with h | h <;> rcases hb2 with g | g <;> rw [h, g] <;> decide
    rw [hx, hand]
    omega
termination_by a

/-- Exact single-step carry-save soundness on arbitrary-width `BitVec w`:
    `(s' + c') = s + c + x (mod 2^w)` with zero carry propagation! -/
theorem carrySave_step_sound {w : Nat} (s c x : BitVec w) :
    let sc' := csaStep (s, c) x
    sc'.1 + sc'.2 = s + c + x := by
  simp only [csaStep]
  apply BitVec.eq_of_toNat_eq
  have hmaj : ((s &&& c) ||| (s &&& x) ||| (c &&& x)) = (s &&& c) ||| ((s ^^^ c) &&& x) := by
    apply BitVec.eq_of_getLsbD_eq; intro i _
    simp only [BitVec.getLsbD_or, BitVec.getLsbD_and, BitVec.getLsbD_xor]
    cases s.getLsbD i <;> cases c.getLsbD i <;> cases x.getLsbD i <;> rfl
  have hdisj : ((s &&& c) &&& ((s ^^^ c) &&& x)) = 0#w := by
    apply BitVec.eq_of_getLsbD_eq; intro i _
    simp only [BitVec.getLsbD_and, BitVec.getLsbD_xor, BitVec.getLsbD_zero]
    cases s.getLsbD i <;> cases c.getLsbD i <;> cases x.getLsbD i <;> rfl
  have hor_add : ((s &&& c) ||| ((s ^^^ c) &&& x)).toNat =
      (s &&& c).toNat + ((s ^^^ c) &&& x).toNat := by
    have h1 := nat_xor_add_two_and (s &&& c).toNat ((s ^^^ c) &&& x).toNat
    have hdisj_n : (s &&& c).toNat &&& ((s ^^^ c) &&& x).toNat = 0 := by
      have := congrArg BitVec.toNat hdisj
      simpa [BitVec.toNat_and] using this
    have hxor_eq_or : ((s &&& c) ^^^ ((s ^^^ c) &&& x)) = ((s &&& c) ||| ((s ^^^ c) &&& x)) := by
      apply BitVec.eq_of_getLsbD_eq; intro i _
      simp only [BitVec.getLsbD_xor, BitVec.getLsbD_or, BitVec.getLsbD_and]
      cases s.getLsbD i <;> cases c.getLsbD i <;> cases x.getLsbD i <;> rfl
    have h2 : (s &&& c).toNat ^^^ ((s ^^^ c) &&& x).toNat = ((s &&& c) ||| ((s ^^^ c) &&& x)).toNat := by
      rw [← hxor_eq_or, BitVec.toNat_xor]
    omega
  rw [hmaj]
  simp only [BitVec.toNat_add, BitVec.toNat_shiftLeft, Nat.shiftLeft_eq, Nat.pow_one]
  rw [hor_add, BitVec.toNat_xor, BitVec.toNat_xor, BitVec.toNat_and, BitVec.toNat_and, BitVec.toNat_xor]
  have h1 := nat_xor_add_two_and (s.toNat ^^^ c.toNat) x.toNat
  have h2 := nat_xor_add_two_and s.toNat c.toNat
  have hlhs : ((s.toNat ^^^ c.toNat ^^^ x.toNat) + ((s.toNat &&& c.toNat) + ((s.toNat ^^^ c.toNat) &&& x.toNat)) * 2 % 2 ^ w) % 2 ^ w =
      ((s.toNat ^^^ c.toNat ^^^ x.toNat) + ((s.toNat &&& c.toNat) + ((s.toNat ^^^ c.toNat) &&& x.toNat)) * 2) % 2 ^ w := by
    rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
  have hrhs : ((s.toNat + c.toNat) % 2 ^ w + x.toNat) % 2 ^ w = (s.toNat + c.toNat + x.toNat) % 2 ^ w := by
    rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
  rw [hlhs, hrhs]
  congr 1
  omega

/-- Exact carry-save loop-body theorem: deferring carry resolution across an arbitrary
    list of inputs `xs` and resolving once at loop exit equals the exact sum. -/
theorem carrySave_fold_sound {w : Nat} (xs : List (BitVec w)) (s0 c0 : BitVec w) :
    let fin := xs.foldl csaStep (s0, c0)
    fin.1 + fin.2 = xs.foldl (· + ·) (s0 + c0) := by
  induction xs generalizing s0 c0 with
  | nil => rfl
  | cons x rest ih =>
      simp only [List.foldl_cons]
      rw [ih (csaStep (s0, c0) x).1 (csaStep (s0, c0) x).2, carrySave_step_sound s0 c0 x]

/-! ## 6. Concrete Positive & Negative Anti-Vacuity Witnesses (Phase 8) -/

/-- Positive witness: Granlund–Montgomery magic division by 10 over `[0, 65536)`
    (`m = 52429, s = 19`) passes the kernel checker AND proves exactness for all `x < 65536`. -/
def magicDiv10Cert : MagicDivCert := { d := 10, m := 52429, s := 19, bound := 65536 }
def badMagicDiv10Cert : MagicDivCert := { d := 10, m := 52428, s := 19, bound := 65536 }

/-- Positive witness: 2-adic inverse of 3 mod 2^32 (`inv = 0xAAAAAAAB`). -/
def oddInv3Cert : OddInv2AdicCert := { width := 32, a := 3, inv := 2863311531 }
def badOddInv3Cert : OddInv2AdicCert := { width := 32, a := 3, inv := 2863311530 }

/-- Positive witness: Rivest permutation polynomial `P(x) = 1 + 3x + 2x^2 + 4x^3`
    vs negative non-permutation polynomial `Q(x) = 1 + 3x + 3x^2` (even-index sum odd). -/
def rivestMixPoly : List Nat := [1, 3, 2, 4]
def badRivestPoly : List Nat := [1, 3, 3]

/-- Positive witness: 3-modulus coprime RNS basis `(251, 253, 255)` with dynamic range
    `M = 16,193,265` (every residue fits in 1 byte!) vs invalid inverse mutant. -/
def rns251_253_255 : RnsBasisCert :=
  { m1 := 251, m2 := 253, m3 := 255, inv12 := 126, inv12_3 := 32 }
def badRnsCert : RnsBasisCert :=
  { m1 := 251, m2 := 253, m3 := 255, inv12 := 125, inv12_3 := 32 }

/-- Positive & negative F₂ SLP witness for the Hamming `[8,4,4]` parity-check generator
    matrix (4 inputs -> 4 parity bits computed in 5 XOR gates via shared subexpression `x0^x1`). -/
def hamming4ParityMat : List (List Bool) :=
  [ [true,  true,  false, true ],
    [true,  false, true,  true ],
    [false, true,  true,  true ],
    [true,  true,  true,  false] ]

def hamming4SharedSlp : F2Slp :=
  { nIn := 4,
    gates := [ ⟨0, 1⟩, ⟨2, 3⟩, ⟨4, 3⟩, ⟨0, 5⟩, ⟨1, 5⟩, ⟨4, 2⟩ ],
    outs := [6, 7, 8, 9] }

def badHamming4Slp : F2Slp :=
  { nIn := 4,
    gates := [ ⟨0, 1⟩, ⟨2, 3⟩, ⟨4, 3⟩, ⟨0, 5⟩, ⟨1, 5⟩, ⟨4, 2⟩ ],
    outs := [6, 7, 8, 6] }

/-- Zero-hypothesis Phase 8 anti-vacuity witness proving EVERY Phase 8 checker
    accepts valid certificates AND rejects invalid/mutated certificates. -/
theorem phase8_anti_vacuity_witnesses :
    checkMagicDivCert magicDiv10Cert = true ∧
    checkMagicDivCert badMagicDiv10Cert = false ∧
    checkOddInv2AdicCert oddInv3Cert = true ∧
    checkOddInv2AdicCert badOddInv3Cert = false ∧
    checkRivestPoly rivestMixPoly = true ∧
    checkRivestPoly badRivestPoly = false ∧
    checkF2SlpBasis hamming4SharedSlp hamming4ParityMat = true ∧
    checkF2SlpBasis badHamming4Slp hamming4ParityMat = false ∧
    checkRnsBasisCert rns251_253_255 = true ∧
    checkRnsBasisCert badRnsCert = false := by
  decide

end WrelaSpec
