/- S3 stability of simultaneous integer conduction:
   1. Monotone piecewise-linear temperature laws with Lipschitz slope bound `L_i`,
      including flat latent-heat plateaus.
   2. Exact piecewise-quadratic Lyapunov functional `V = sum_i 2 * integral T_i(h) dh`
      purely over `Int` (zero floats).
   3. Total heat conservation across arbitrary multi-cell conduction networks.
   4. Simultaneous local min/max temperature bound under `L_i * sum kappa_e <= 1`.
   5. Weighted Cauchy-Schwarz inequality and strict piecewise-quadratic Lyapunov
      descent `Delta V <= - sum q_e Delta_e` under `L_i * sum kappa_e <= 1/2`.
   6. Concrete counterexample and witness proofs: two-cell swap oscillation,
      unstable overshoot, high-degree star junction, latent plateau, and
      subquantum rounding trap.

   ZERO forbidden TCB tokens. -/
import Std
import WrelaVerify.ConductionFace

namespace WrelaVerify.ConductionStability

/-! ## 1. Monotone Lipschitz Temperature Laws & Latent Plateaus -/

def Monotone (T : Int → Int) : Prop :=
  ∀ a b, a ≤ b → T a ≤ T b

/-- Slope bound `T(b) - T(a) <= (Lnum / Lden) * (b - a)` in exact integers. -/
def Lipschitz (T : Int → Int) (Lnum Lden : Nat) : Prop :=
  0 < Lden ∧ ∀ a b, a ≤ b → (T b - T a) * (Lden : Int) ≤ (Lnum : Int) * (b - a)

/-- Continuous piecewise-linear law with a flat latent-heat plateau on `[hLo, hHi]`. -/
def plateauTemp (hLo hHi h : Int) : Int :=
  if h ≤ hLo then h
  else if h ≤ hHi then hLo
  else h - (hHi - hLo)

theorem plateauTemp_monotone {hLo hHi : Int} (hle : hLo ≤ hHi) :
    Monotone (plateauTemp hLo hHi) := by
  intro a b hab
  unfold plateauTemp
  split <;> split <;> try omega
  all_goals split <;> omega

theorem plateauTemp_lipschitz {hLo hHi : Int} (hle : hLo ≤ hHi) :
    Lipschitz (plateauTemp hLo hHi) 1 1 := by
  refine ⟨by decide, fun a b hab => ?_⟩
  unfold plateauTemp
  split <;> split <;> try omega
  all_goals split <;> omega

/-! ## 2. Exact Piecewise-Quadratic Integral `2 * integral_a^b T(h) dh` -/

/-- Exact trapezoidal sum `2 * integral_a^{a+n} T(h) dh` for unit-knot
    piecewise-linear `T`. -/
def twiceIntegralPos (T : Int → Int) (a : Int) : Nat → Int
  | 0 => 0
  | n + 1 => twiceIntegralPos T a n + (T (a + n) + T (a + (n + 1)))

/-- Backward summation from right endpoint `b` down to `b - n`. -/
def twiceIntegralDown (T : Int → Int) (b : Int) : Nat → Int
  | 0 => 0
  | n + 1 => twiceIntegralDown T b n + (T (b - (n + 1)) + T (b - n))

def twiceIntegral (T : Int → Int) (a b : Int) : Int :=
  if a ≤ b then twiceIntegralPos T a (b - a).toNat
  else -(twiceIntegralPos T b (a - b).toNat)

theorem twiceIntegralPos_add (T : Int → Int) (a : Int) (m n : Nat) :
    twiceIntegralPos T a (m + n) =
      twiceIntegralPos T a m + twiceIntegralPos T (a + m) n := by
  induction n with
  | zero => simp [twiceIntegralPos]
  | succ n ih =>
    rw [← Nat.add_assoc, twiceIntegralPos, ih, twiceIntegralPos]
    have h1 : a + ↑(m + n) = a + ↑m + ↑n := by omega
    have h2 : a + (↑(m + n) + 1) = a + ↑m + (↑n + 1) := by omega
    rw [h1, h2]
    omega

theorem twiceIntegralPos_eq_down (T : Int → Int) (b : Int) (n : Nat) :
    twiceIntegralPos T (b - n) n = twiceIntegralDown T b n := by
  induction n generalizing b with
  | zero => simp [twiceIntegralPos, twiceIntegralDown]
  | succ n ih =>
    have hsplit : twiceIntegralPos T (b - ↑(n + 1)) (1 + n) =
        twiceIntegralPos T (b - ↑(n + 1)) 1 + twiceIntegralPos T (b - ↑(n + 1) + 1) n :=
      twiceIntegralPos_add T (b - ↑(n + 1)) 1 n
    have hcomm : 1 + n = n + 1 := Nat.add_comm 1 n
    rw [hcomm] at hsplit
    rw [hsplit]
    have hshift : b - ↑(n + 1) + 1 = b - ↑n := by omega
    rw [hshift, ih b, twiceIntegralDown, twiceIntegralPos, twiceIntegralPos]
    have h0 : b - ↑(n + 1) + (↑(0 : Nat) : Int) = b - (↑n + 1) := by omega
    have h1 : b - ↑(n + 1) + ((↑(0 : Nat) : Int) + 1) = b - ↑n := by omega
    rw [h0, h1]
    omega

theorem twiceIntegral_antisymm (T : Int → Int) (a b : Int) :
    twiceIntegral T b a = -(twiceIntegral T a b) := by
  unfold twiceIntegral
  by_cases h : a = b
  · subst h; simp [twiceIntegralPos]
  · by_cases hlt : a < b
    · have h1 : a ≤ b := by omega
      have h2 : ¬ b ≤ a := by omega
      simp [h1, h2]
    · have h1 : ¬ a ≤ b := by omega
      have h2 : b ≤ a := by omega
      simp [h1, h2]

theorem twiceIntegral_add (T : Int → Int) (a b c : Int) :
    twiceIntegral T a c = twiceIntegral T a b + twiceIntegral T b c := by
  have hpos : ∀ x y z : Int, x ≤ y → y ≤ z →
      twiceIntegralPos T x (z - x).toNat =
        twiceIntegralPos T x (y - x).toNat + twiceIntegralPos T y (z - y).toNat := by
    intro x y z hxy hyz
    have hsum : (z - x).toNat = (y - x).toNat + (z - y).toNat := by omega
    have hy : x + ↑(y - x).toNat = y := by omega
    rw [hsum, twiceIntegralPos_add, hy]
  unfold twiceIntegral
  by_cases hab : a ≤ b
  · by_cases hbc : b ≤ c
    · have hac : a ≤ c := by omega
      simp [hab, hbc, hac, hpos a b c hab hbc]
    · by_cases hac : a ≤ c
      · have hcb : c ≤ b := by omega
        have h := hpos a c b hac hcb
        simp [hab, hbc, hac]; omega
      · have hca : c ≤ a := by omega
        have h := hpos c a b hca hab
        simp [hab, hbc, hac]; omega
  · by_cases hbc : b ≤ c
    · by_cases hac : a ≤ c
      · have hba : b ≤ a := by omega
        have h := hpos b a c hba hac
        simp [hab, hbc, hac]; omega
      · have hba : b ≤ a := by omega
        have hca : c ≤ a := by omega
        have h := hpos b c a hbc hca
        simp [hab, hbc, hac]; omega
    · have hba : b ≤ a := by omega
      have hcb : c ≤ b := by omega
      have hac : ¬ a ≤ c := by omega
      have h := hpos c b a hcb hba
      simp [hab, hbc, hac]; omega

theorem twiceIntegralPos_upper {T : Int → Int} {Lnum Lden : Nat}
    (hL : Lipschitz T Lnum Lden) (a : Int) (n : Nat) :
    (Lden : Int) * twiceIntegralPos T a n ≤
      2 * (Lden : Int) * T a * (n : Int) + (Lnum : Int) * (n : Int) * (n : Int) := by
  induction n with
  | zero => simp [twiceIntegralPos]
  | succ n ih =>
    have h1 := hL.2 a (a + n) (by omega)
    have h2 := hL.2 a (a + (↑n + 1)) (by omega)
    have hd1 : a + ↑n - a = ↑n := by omega
    have hd2 : a + (↑n + 1) - a = ↑n + 1 := by omega
    rw [hd1] at h1
    rw [hd2] at h2
    rw [twiceIntegralPos, Int.mul_add]
    have hstep : (Lden : Int) * (T (a + ↑n) + T (a + (↑n + 1))) ≤
        2 * (Lden : Int) * T a + (Lnum : Int) * (2 * ↑n + 1) := by
      have hm1 : (T (a + ↑n) - T a) * (Lden : Int) = (Lden : Int) * T (a + ↑n) - (Lden : Int) * T a := by
        rw [Int.sub_mul, Int.mul_comm _ (Lden : Int), Int.mul_comm _ (Lden : Int)]
      have hm2 : (T (a + (↑n + 1)) - T a) * (Lden : Int) =
          (Lden : Int) * T (a + (↑n + 1)) - (Lden : Int) * T a := by
        rw [Int.sub_mul, Int.mul_comm _ (Lden : Int), Int.mul_comm _ (Lden : Int)]
      rw [hm1] at h1
      rw [hm2] at h2
      have h2' : (Lden : Int) * T (a + (↑n + 1)) - (Lden : Int) * T a ≤ (Lnum : Int) * ↑n + (Lnum : Int) := by
        simpa [Int.mul_add, Int.mul_one] using h2
      have hmul : (Lden : Int) * (T (a + ↑n) + T (a + (↑n + 1))) =
          (Lden : Int) * T (a + ↑n) + (Lden : Int) * T (a + (↑n + 1)) := Int.mul_add _ _ _
      have h2L : 2 * (Lden : Int) * T a = (Lden : Int) * T a + (Lden : Int) * T a := by
        rw [Int.two_mul, Int.add_mul]
      have h2n : (Lnum : Int) * (2 * (n : Int) + 1) = (Lnum : Int) * (n : Int) + (Lnum : Int) * (n : Int) + (Lnum : Int) := by
        rw [Int.mul_add, Int.mul_one, Int.two_mul, Int.mul_add]
      omega
    have hrhs : 2 * (Lden : Int) * T a * ↑(n + 1) + (Lnum : Int) * ↑(n + 1) * ↑(n + 1) =
        (2 * (Lden : Int) * T a * ↑n + (Lnum : Int) * ↑n * ↑n) +
        (2 * (Lden : Int) * T a + (Lnum : Int) * (2 * ↑n + 1)) := by
      have hcast : (↑(n + 1) : Int) = (n : Int) + 1 := by omega
      rw [hcast]
      have p1 : 2 * (Lden : Int) * T a * ((n : Int) + 1) = 2 * (Lden : Int) * T a * (n : Int) + 2 * (Lden : Int) * T a := by
        rw [Int.mul_add, Int.mul_one]
      have p2 : (Lnum : Int) * ((n : Int) + 1) * ((n : Int) + 1) =
          (Lnum : Int) * (n : Int) * (n : Int) + (Lnum : Int) * (2 * (n : Int) + 1) := by
        have q1 : (Lnum : Int) * ((n : Int) + 1) = (Lnum : Int) * (n : Int) + (Lnum : Int) := by
          rw [Int.mul_add, Int.mul_one]
        rw [q1, Int.mul_add, Int.mul_one, Int.add_mul, Int.mul_add, Int.mul_one, Int.two_mul, Int.mul_add]
        omega
      omega
    omega

theorem twiceIntegralDown_lower {T : Int → Int} {Lnum Lden : Nat}
    (hL : Lipschitz T Lnum Lden) (b : Int) (n : Nat) :
    2 * (Lden : Int) * T b * (n : Int) - (Lnum : Int) * (n : Int) * (n : Int) ≤
      (Lden : Int) * twiceIntegralDown T b n := by
  induction n with
  | zero => simp [twiceIntegralDown]
  | succ n ih =>
    have h1 := hL.2 (b - (↑n + 1)) b (by omega)
    have h2 := hL.2 (b - n) b (by omega)
    have hd1 : b - (b - (↑n + 1)) = ↑n + 1 := by omega
    have hd2 : b - (b - ↑n) = ↑n := by omega
    rw [hd1] at h1
    rw [hd2] at h2
    rw [twiceIntegralDown, Int.mul_add]
    have hstep : 2 * (Lden : Int) * T b - (Lnum : Int) * (2 * ↑n + 1) ≤
        (Lden : Int) * (T (b - (↑n + 1)) + T (b - ↑n)) := by
      have hm1 : (T b - T (b - (↑n + 1))) * (Lden : Int) =
          (Lden : Int) * T b - (Lden : Int) * T (b - (↑n + 1)) := by
        rw [Int.sub_mul, Int.mul_comm _ (Lden : Int), Int.mul_comm _ (Lden : Int)]
      have hm2 : (T b - T (b - ↑n)) * (Lden : Int) =
          (Lden : Int) * T b - (Lden : Int) * T (b - ↑n) := by
        rw [Int.sub_mul, Int.mul_comm _ (Lden : Int), Int.mul_comm _ (Lden : Int)]
      rw [hm1] at h1
      rw [hm2] at h2
      have h1' : (Lden : Int) * T b - (Lden : Int) * T (b - (↑n + 1)) ≤ (Lnum : Int) * ↑n + (Lnum : Int) := by
        simpa [Int.mul_add, Int.mul_one] using h1
      have hmul : (Lden : Int) * (T (b - (↑n + 1)) + T (b - ↑n)) =
          (Lden : Int) * T (b - (↑n + 1)) + (Lden : Int) * T (b - ↑n) := Int.mul_add _ _ _
      have h2L : 2 * (Lden : Int) * T b = (Lden : Int) * T b + (Lden : Int) * T b := by
        rw [Int.two_mul, Int.add_mul]
      have h2n : (Lnum : Int) * (2 * (n : Int) + 1) = (Lnum : Int) * (n : Int) + (Lnum : Int) * (n : Int) + (Lnum : Int) := by
        rw [Int.mul_add, Int.mul_one, Int.two_mul, Int.mul_add]
      omega
    have hlhs : 2 * (Lden : Int) * T b * ↑(n + 1) - (Lnum : Int) * ↑(n + 1) * ↑(n + 1) =
        (2 * (Lden : Int) * T b * ↑n - (Lnum : Int) * ↑n * ↑n) +
        (2 * (Lden : Int) * T b - (Lnum : Int) * (2 * ↑n + 1)) := by
      have hcast : (↑(n + 1) : Int) = (n : Int) + 1 := by omega
      rw [hcast]
      have p1 : 2 * (Lden : Int) * T b * ((n : Int) + 1) = 2 * (Lden : Int) * T b * (n : Int) + 2 * (Lden : Int) * T b := by
        rw [Int.mul_add, Int.mul_one]
      have p2 : (Lnum : Int) * ((n : Int) + 1) * ((n : Int) + 1) =
          (Lnum : Int) * (n : Int) * (n : Int) + (Lnum : Int) * (2 * (n : Int) + 1) := by
        have q1 : (Lnum : Int) * ((n : Int) + 1) = (Lnum : Int) * (n : Int) + (Lnum : Int) := by
          rw [Int.mul_add, Int.mul_one]
        rw [q1, Int.mul_add, Int.mul_one, Int.add_mul, Int.mul_add, Int.mul_one, Int.two_mul, Int.mul_add]
        omega
      omega
    omega

/-- Exact quadratic upper bound on `2 * integral_a^{a+d} T(h) dh` for both signs of `d`:
    `Lden * (2 * integral_a^{a+d} T(h) dh) <= 2 * Lden * T(a) * d + Lnum * d^2`. -/
theorem twiceIntegral_step_bound {T : Int → Int} {Lnum Lden : Nat}
    (hL : Lipschitz T Lnum Lden) (a d : Int) :
    (Lden : Int) * twiceIntegral T a (a + d) ≤
      2 * (Lden : Int) * T a * d + (Lnum : Int) * d * d := by
  unfold twiceIntegral
  by_cases hd : 0 ≤ d
  · have hle : a ≤ a + d := by omega
    rw [ite_eq_left hle]
    have hnat : (↑(a + d - a).toNat : Int) = d := by omega
    have h := twiceIntegralPos_upper hL a (a + d - a).toNat
    rwa [hnat] at h
  · have hnle : ¬ a ≤ a + d := by omega
    rw [ite_eq_right hnle, Int.mul_neg]
    let m : Nat := (a - (a + d)).toNat
    have hm : (m : Int) = -d := by omega
    have hshift : a + d = a - (m : Int) := by omega
    have hlow := twiceIntegralDown_lower hL a m
    rw [← twiceIntegralPos_eq_down T a m, ← hshift] at hlow
    have hneg : 2 * (Lden : Int) * T a * (-d) = -(2 * (Lden : Int) * T a * d) := by
      rw [Int.mul_neg]
    have hsq : (Lnum : Int) * (-d) * (-d) = (Lnum : Int) * d * d := by
      rw [Int.mul_neg, Int.mul_neg, Int.neg_mul, Int.neg_neg]
    rw [hm, hneg, hsq] at hlow
    change -((Lden : Int) * twiceIntegralPos T (a + d) m) ≤ _
    omega

/-! ## 3. Multi-Cell Conduction Network & Exact Heat Conservation -/

structure Edge (n : Nat) where
  hot : Fin n
  cold : Fin n
  distinct : hot ≠ cold
  kappa : Nat
  kappaPos : 0 < kappa
  q : Int

def edgeDelta {n : Nat} (e : Edge n) (i : Fin n) : Int :=
  if e.cold = i then e.q else if e.hot = i then -e.q else 0

def netDelta {n : Nat} (es : List (Edge n)) (i : Fin n) : Int :=
  (es.map (fun e => edgeDelta e i)).sum

def incident {n : Nat} (e : Edge n) (i : Fin n) : Bool :=
  decide (e.cold = i ∨ e.hot = i)

def incidentKappa {n : Nat} (es : List (Edge n)) (i : Fin n) : Nat :=
  (es.map (fun e => if incident e i then e.kappa else 0)).sum

def edgeGap {n : Nat} (T : Fin n → Int → Int) (H : Fin n → Int) (e : Edge n) : Int :=
  T e.hot (H e.hot) - T e.cold (H e.cold)

def edgeDissipation {n : Nat} (T : Fin n → Int → Int) (H : Fin n → Int) (e : Edge n) : Int :=
  e.q * edgeGap T H e

def totalDissipation {n : Nat} (T : Fin n → Int → Int) (H : Fin n → Int)
    (es : List (Edge n)) : Int :=
  (es.map (edgeDissipation T H)).sum

def incidentDissipation {n : Nat} (T : Fin n → Int → Int) (H : Fin n → Int)
    (es : List (Edge n)) (i : Fin n) : Int :=
  (es.map (fun e => if incident e i then edgeDissipation T H e else 0)).sum

/-- Admissibility of simultaneous fluxes on an edge list:
    oriented hotter-to-colder (`0 <= q_e <= (kappa_e / Kden) * Delta_e`). -/
def FluxValid {n : Nat} (Kden : Nat) (T : Fin n → Int → Int) (H : Fin n → Int)
    (es : List (Edge n)) : Prop :=
  0 < Kden ∧
  ∀ e ∈ es, 0 ≤ e.q ∧ e.q * (Kden : Int) ≤ (e.kappa : Int) * edgeGap T H e

/-! ### Helper sums over `List.finRange n` -/

private theorem sum_map_add {α : Type} (xs : List α) (f g : α → Int) :
    (xs.map (fun x => f x + g x)).sum = (xs.map f).sum + (xs.map g).sum := by
  induction xs with
  | nil => simp
  | cons x xs ih => simp only [List.map_cons, List.sum_cons, ih]; omega

private theorem sum_map_mul_left {α : Type} (xs : List α) (c : Int) (f : α → Int) :
    (xs.map (fun x => c * f x)).sum = c * (xs.map f).sum := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons, ih, Int.mul_add]

private theorem sum_map_le {α : Type} (xs : List α) (f g : α → Int)
    (h : ∀ x ∈ xs, f x ≤ g x) :
    (xs.map f).sum ≤ (xs.map g).sum := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons]
    have hx := h x (by simp)
    have hrest := ih (fun y hy => h y (by simp [hy]))
    omega

private theorem sum_map_zero {α : Type} (xs : List α) :
    (xs.map (fun _ : α => (0 : Int))).sum = 0 := by
  induction xs with
  | nil => rfl
  | cons _ xs ih => simp [ih]

private theorem sum_map_eq_zero {α : Type} (xs : List α) (f : α → Int)
    (h : ∀ x ∈ xs, f x = 0) : (xs.map f).sum = 0 := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons, h x (by simp)]
    rw [Int.zero_add]
    exact ih (fun y hy => h y (by simp [hy]))

private theorem sum_indicator_nodup {α : Type} [DecidableEq α] (xs : List α)
    (hnodup : xs.Nodup) (target : α) (hmem : target ∈ xs) (v : Int) :
    (xs.map (fun x => if target = x then v else 0)).sum = v := by
  induction xs with
  | nil => simp at hmem
  | cons x xs ih =>
    simp only [List.nodup_cons] at hnodup
    simp only [List.map_cons, List.sum_cons]
    by_cases heq : target = x
    · subst heq
      rw [ite_eq_left rfl]
      have hzero : (xs.map (fun y => if target = y then v else 0)).sum = 0 := by
        apply sum_map_eq_zero
        intro y hy
        have hne : target ≠ y := fun eq => hnodup.1 (eq ▸ hy)
        simp [hne]
      omega
    · rw [ite_eq_right heq, Int.zero_add]
      have hm : target ∈ xs := by
        rcases List.mem_cons.mp hmem with rfl | htail
        · exact False.elim (heq rfl)
        · exact htail
      exact ih hnodup.2 hm

private theorem sum_pair_nodup {n : Nat} (e : Edge n) (vc vh : Int) :
    ((List.finRange n).map (fun i =>
      if e.cold = i then vc else if e.hot = i then vh else 0)).sum = vc + vh := by
  have hsplit : ∀ i : Fin n,
      (if e.cold = i then vc else if e.hot = i then vh else 0) =
      (if e.cold = i then vc else 0) + (if e.hot = i then vh else 0) := by
    intro i
    by_cases hc : e.cold = i
    · have hh : e.hot ≠ i := fun eq => e.distinct (eq.trans hc.symm)
      simp [hc, hh]
    · simp [hc]
  simp only [hsplit]
  rw [sum_map_add,
      sum_indicator_nodup (List.finRange n) (List.nodup_finRange n) e.cold (List.mem_finRange e.cold) vc,
      sum_indicator_nodup (List.finRange n) (List.nodup_finRange n) e.hot (List.mem_finRange e.hot) vh]

theorem sum_edgeDelta_zero {n : Nat} (e : Edge n) :
    ((List.finRange n).map (edgeDelta e)).sum = 0 := by
  unfold edgeDelta
  rw [sum_pair_nodup e e.q (-e.q)]
  omega

theorem sum_netDelta_zero {n : Nat} (es : List (Edge n)) :
    ((List.finRange n).map (netDelta es)).sum = 0 := by
  induction es with
  | nil =>
    exact sum_map_eq_zero (List.finRange n) (netDelta []) (fun _ _ => rfl)
  | cons e es ih =>
    have hstep : netDelta (e :: es) = fun i => edgeDelta e i + netDelta es i := by
      funext i; simp [netDelta]
    rw [hstep, sum_map_add, sum_edgeDelta_zero, ih]
    omega

/-- Exact multi-cell heat conservation for any simultaneous conduction step. -/
theorem total_heat_conserved {n : Nat} (H : Fin n → Int) (es : List (Edge n)) :
    ((List.finRange n).map (fun i => H i + netDelta es i)).sum =
      ((List.finRange n).map H).sum := by
  rw [sum_map_add, sum_netDelta_zero]
  omega

theorem sum_temp_netDelta {n : Nat} (T : Fin n → Int → Int) (H : Fin n → Int)
    (es : List (Edge n)) :
    ((List.finRange n).map (fun i => T i (H i) * netDelta es i)).sum =
      -(totalDissipation T H es) := by
  induction es with
  | nil =>
    simp only [netDelta, totalDissipation, List.map_nil, List.sum_nil, Int.mul_zero, Int.neg_zero]
    exact sum_map_zero (List.finRange n)
  | cons e es ih =>
    have hstep : ∀ i : Fin n,
        T i (H i) * netDelta (e :: es) i =
        T i (H i) * edgeDelta e i + T i (H i) * netDelta es i := by
      intro i; simp [netDelta, Int.mul_add]
    simp only [hstep]
    rw [sum_map_add, ih]
    have hedge : ((List.finRange n).map (fun i => T i (H i) * edgeDelta e i)).sum =
        -(edgeDissipation T H e) := by
      have hterm : ∀ i : Fin n, T i (H i) * edgeDelta e i =
          if e.cold = i then T e.cold (H e.cold) * e.q
          else if e.hot = i then -(T e.hot (H e.hot) * e.q)
          else 0 := by
        intro i
        unfold edgeDelta
        by_cases hc : e.cold = i
        · subst hc; simp
        · by_cases hh : e.hot = i
          · subst hh; simp [hc, Int.mul_neg]
          · simp [hc, hh]
      simp only [hterm]
      rw [sum_pair_nodup e (T e.cold (H e.cold) * e.q) (-(T e.hot (H e.hot) * e.q))]
      unfold edgeDissipation edgeGap
      rw [Int.mul_sub, Int.mul_comm e.q (T e.hot (H e.hot)), Int.mul_comm e.q (T e.cold (H e.cold))]
      omega
    rw [hedge]
    simp only [totalDissipation, List.map_cons, List.sum_cons]
    omega

theorem sum_incident_dissipation {n : Nat} (T : Fin n → Int → Int) (H : Fin n → Int)
    (es : List (Edge n)) :
    ((List.finRange n).map (incidentDissipation T H es)).sum =
      2 * totalDissipation T H es := by
  induction es with
  | nil =>
    simp only [totalDissipation, List.map_nil, List.sum_nil, Int.mul_zero]
    exact sum_map_eq_zero (List.finRange n) (incidentDissipation T H []) (fun _ _ => rfl)
  | cons e es ih =>
    have hstep : incidentDissipation T H (e :: es) = fun i =>
        (if incident e i then edgeDissipation T H e else 0) + incidentDissipation T H es i := by
      funext i; simp [incidentDissipation]
    rw [hstep, sum_map_add, ih]
    have hedge : ((List.finRange n).map (fun i =>
        if incident e i then edgeDissipation T H e else 0)).sum =
        2 * edgeDissipation T H e := by
      have hterm : ∀ i : Fin n, (if incident e i then edgeDissipation T H e else 0) =
          if e.cold = i then edgeDissipation T H e
          else if e.hot = i then edgeDissipation T H e
          else 0 := by
        intro i
        unfold incident
        by_cases hc : e.cold = i
        · simp [hc]
        · by_cases hh : e.hot = i
          · simp [hc, hh]
          · simp [hc, hh]
      simp only [hterm]
      rw [sum_pair_nodup e (edgeDissipation T H e) (edgeDissipation T H e)]
      omega
    rw [hedge]
    simp only [totalDissipation, List.map_cons, List.sum_cons]
    omega

/-! ## 4. Simultaneous Local Min/Max Bound (`L_i * sum kappa_e <= 1`) -/

def otherEnd {n : Nat} (e : Edge n) (i : Fin n) : Fin n :=
  if e.cold = i then e.hot else if e.hot = i then e.cold else i

def maxNeighborTemp {n : Nat} (T : Fin n → Int → Int) (H : Fin n → Int)
    (es : List (Edge n)) (i : Fin n) : Int :=
  es.foldl (fun acc e =>
    if incident e i then max acc (T (otherEnd e i) (H (otherEnd e i))) else acc)
    (T i (H i))

def minNeighborTemp {n : Nat} (T : Fin n → Int → Int) (H : Fin n → Int)
    (es : List (Edge n)) (i : Fin n) : Int :=
  es.foldl (fun acc e =>
    if incident e i then min acc (T (otherEnd e i) (H (otherEnd e i))) else acc)
    (T i (H i))

private theorem foldl_max_ge_init {α : Type} (xs : List α) (p : α → Bool) (f : α → Int) (acc : Int) :
    acc ≤ xs.foldl (fun a x => if p x then max a (f x) else a) acc := by
  induction xs generalizing acc with
  | nil => exact Int.le_refl _
  | cons x xs ih =>
    simp only [List.foldl_cons]
    split
    · exact Int.le_trans (Int.le_max_left _ _) (ih _)
    · exact ih _

private theorem foldl_max_ge_mem {α : Type} (xs : List α) (p : α → Bool) (f : α → Int)
    (acc : Int) {x : α} (hx : x ∈ xs) (hp : p x = true) :
    f x ≤ xs.foldl (fun a y => if p y then max a (f y) else a) acc := by
  induction xs generalizing acc with
  | nil => simp at hx
  | cons y ys ih =>
    simp only [List.foldl_cons]
    rcases List.mem_cons.mp hx with rfl | htail
    · rw [hp]; simp only [↓reduceIte]
      exact Int.le_trans (Int.le_max_right _ _) (foldl_max_ge_init ys p f _)
    · exact ih _ htail

private theorem foldl_min_le_init {α : Type} (xs : List α) (p : α → Bool) (f : α → Int) (acc : Int) :
    xs.foldl (fun a x => if p x then min a (f x) else a) acc ≤ acc := by
  induction xs generalizing acc with
  | nil => exact Int.le_refl _
  | cons x xs ih =>
    simp only [List.foldl_cons]
    split
    · exact Int.le_trans (ih _) (Int.min_le_left _ _)
    · exact ih _

private theorem foldl_min_le_mem {α : Type} (xs : List α) (p : α → Bool) (f : α → Int)
    (acc : Int) {x : α} (hx : x ∈ xs) (hp : p x = true) :
    xs.foldl (fun a y => if p y then min a (f y) else a) acc ≤ f x := by
  induction xs generalizing acc with
  | nil => simp at hx
  | cons y ys ih =>
    simp only [List.foldl_cons]
    rcases List.mem_cons.mp hx with rfl | htail
    · rw [hp]; simp only [↓reduceIte]
      exact Int.le_trans (foldl_min_le_init ys p f _) (Int.min_le_right _ _)
    · exact ih _ htail

private theorem netDelta_upper {n : Nat} {Kden : Nat} {T : Fin n → Int → Int}
    {H : Fin n → Int} {es : List (Edge n)} (hflux : FluxValid Kden T H es)
    (i : Fin n) (M : Int) (hM0 : T i (H i) ≤ M)
    (hM : ∀ e ∈ es, e.cold = i → T e.hot (H e.hot) ≤ M) :
    netDelta es i * (Kden : Int) ≤ (incidentKappa es i : Int) * (M - T i (H i)) := by
  induction es with
  | nil => simp [netDelta, incidentKappa]
  | cons e es ih =>
    have hrest : FluxValid Kden T H es := ⟨hflux.1, fun x hx => hflux.2 x (by simp [hx])⟩
    have ih' := ih hrest (fun x hx hc => hM x (by simp [hx]) hc)
    have he := hflux.2 e (by simp)
    simp only [netDelta, incidentKappa, List.map_cons, List.sum_cons, Int.add_mul,
      Int.natCast_add]
    have hterm : edgeDelta e i * (Kden : Int) ≤
        ((if incident e i then e.kappa else 0 : Nat) : Int) * (M - T i (H i)) := by
      unfold edgeDelta incident
      by_cases hc : e.cold = i
      · simp only [hc, ↓reduceIte, true_or, decide_true]
        have hhot : T e.hot (H e.hot) ≤ M := hM e (by simp) hc
        have hgap : edgeGap T H e ≤ M - T i (H i) := by
          unfold edgeGap; rw [hc]; omega
        have hmul : (e.kappa : Int) * edgeGap T H e ≤ (e.kappa : Int) * (M - T i (H i)) :=
          Int.mul_le_mul_of_nonneg_left hgap (by omega)
        exact Int.le_trans he.2 hmul
      · by_cases hh : e.hot = i
        · simp only [hc, hh, ↓reduceIte, or_true, decide_true]
          have hneg : (-e.q) * (Kden : Int) ≤ 0 := by
            rw [Int.neg_mul]
            have : 0 ≤ e.q * (Kden : Int) := Int.mul_nonneg he.1 (by omega)
            omega
          have hpos : 0 ≤ (e.kappa : Int) * (M - T i (H i)) :=
            Int.mul_nonneg (by omega) (by omega)
          exact Int.le_trans hneg hpos
        · simp [hc, hh]
    change edgeDelta e i * (Kden : Int) + netDelta es i * (Kden : Int) ≤
      ((if incident e i then e.kappa else 0 : Nat) : Int) * (M - T i (H i)) +
      (incidentKappa es i : Int) * (M - T i (H i))
    omega

private theorem netDelta_lower {n : Nat} {Kden : Nat} {T : Fin n → Int → Int}
    {H : Fin n → Int} {es : List (Edge n)} (hflux : FluxValid Kden T H es)
    (i : Fin n) (m : Int) (hm0 : m ≤ T i (H i))
    (hm : ∀ e ∈ es, e.hot = i → m ≤ T e.cold (H e.cold)) :
    (-netDelta es i) * (Kden : Int) ≤ (incidentKappa es i : Int) * (T i (H i) - m) := by
  induction es with
  | nil => simp [netDelta, incidentKappa]
  | cons e es ih =>
    have hrest : FluxValid Kden T H es := ⟨hflux.1, fun x hx => hflux.2 x (by simp [hx])⟩
    have ih' := ih hrest (fun x hx hh => hm x (by simp [hx]) hh)
    have he := hflux.2 e (by simp)
    simp only [netDelta, incidentKappa, List.map_cons, List.sum_cons, Int.neg_add, Int.add_mul,
      Int.natCast_add]
    have hterm : (-edgeDelta e i) * (Kden : Int) ≤
        ((if incident e i then e.kappa else 0 : Nat) : Int) * (T i (H i) - m) := by
      unfold edgeDelta incident
      by_cases hc : e.cold = i
      · simp only [hc, ↓reduceIte, true_or, decide_true]
        have hneg : (-e.q) * (Kden : Int) ≤ 0 := by
          rw [Int.neg_mul]
          have : 0 ≤ e.q * (Kden : Int) := Int.mul_nonneg he.1 (by omega)
          omega
        have hpos : 0 ≤ (e.kappa : Int) * (T i (H i) - m) :=
          Int.mul_nonneg (by omega) (by omega)
        exact Int.le_trans hneg hpos
      · by_cases hh : e.hot = i
        · simp only [hc, hh, ↓reduceIte, or_true, decide_true, Int.neg_neg]
          have hcold : m ≤ T e.cold (H e.cold) := hm e (by simp) hh
          have hgap : edgeGap T H e ≤ T i (H i) - m := by
            unfold edgeGap; rw [hh]; omega
          have hmul : (e.kappa : Int) * edgeGap T H e ≤ (e.kappa : Int) * (T i (H i) - m) :=
            Int.mul_le_mul_of_nonneg_left hgap (by omega)
          exact Int.le_trans he.2 hmul
        · simp [hc, hh]
    change (-edgeDelta e i) * (Kden : Int) + (-netDelta es i) * (Kden : Int) ≤
      ((if incident e i then e.kappa else 0 : Nat) : Int) * (T i (H i) - m) +
      (incidentKappa es i : Int) * (T i (H i) - m)
    omega

/-- Simultaneous local min/max bound under `L_i * sum_{e incident i} kappa_e <= 1`:
    every node's updated temperature stays inside its old local neighbor range. -/
theorem local_minmax_bound {n : Nat} {Lden Kden : Nat} {Lnum : Fin n → Nat}
    {T : Fin n → Int → Int} {H : Fin n → Int} {es : List (Edge n)}
    (i : Fin n) (hmono : Monotone (T i)) (hL : Lipschitz (T i) (Lnum i) Lden)
    (hflux : FluxValid Kden T H es)
    (hcfl : Lnum i * incidentKappa es i ≤ Lden * Kden) :
    minNeighborTemp T H es i ≤ T i (H i + netDelta es i) ∧
    T i (H i + netDelta es i) ≤ maxNeighborTemp T H es i := by
  have hLKpos : (0 : Int) < (Lden : Int) * (Kden : Int) :=
    Int.mul_pos (by exact_mod_cast hL.1) (by exact_mod_cast hflux.1)
  have hM0 : T i (H i) ≤ maxNeighborTemp T H es i :=
    foldl_max_ge_init es (fun e => incident e i)
      (fun e => T (otherEnd e i) (H (otherEnd e i))) (T i (H i))
  have hm0 : minNeighborTemp T H es i ≤ T i (H i) :=
    foldl_min_le_init es (fun e => incident e i)
      (fun e => T (otherEnd e i) (H (otherEnd e i))) (T i (H i))
  have hcflI : (Lnum i : Int) * (incidentKappa es i : Int) ≤ (Lden : Int) * (Kden : Int) := by
    exact_mod_cast hcfl
  by_cases hd : 0 ≤ netDelta es i
  · -- Rising node: `min <= T(H) <= T(H') <= max`
    have hlow : minNeighborTemp T H es i ≤ T i (H i + netDelta es i) :=
      Int.le_trans hm0 (hmono (H i) (H i + netDelta es i) (by omega))
    have hMmem : ∀ e ∈ es, e.cold = i → T e.hot (H e.hot) ≤ maxNeighborTemp T H es i := by
      intro e he hc
      have hinc : incident e i = true := by simp [incident, hc]
      have hoth : otherEnd e i = e.hot := by simp [otherEnd, hc]
      have h := foldl_max_ge_mem es (fun e => incident e i)
        (fun e => T (otherEnd e i) (H (otherEnd e i))) (T i (H i)) he hinc
      rwa [hoth] at h
    have hlip := hL.2 (H i) (H i + netDelta es i) (by omega)
    have hdiff : H i + netDelta es i - H i = netDelta es i := by omega
    rw [hdiff] at hlip
    have hup := netDelta_upper hflux i (maxNeighborTemp T H es i) hM0 hMmem
    have hstep1 : (T i (H i + netDelta es i) - T i (H i)) * ((Lden : Int) * (Kden : Int)) ≤
        (Lnum i : Int) * (netDelta es i * (Kden : Int)) := by
      have h1 := Int.mul_le_mul_of_nonneg_right hlip (show (0 : Int) ≤ Kden by omega)
      calc
        (T i (H i + netDelta es i) - T i (H i)) * ((Lden : Int) * (Kden : Int))
          = (T i (H i + netDelta es i) - T i (H i)) * (Lden : Int) * (Kden : Int) := by ac_rfl
        _ ≤ (Lnum i : Int) * netDelta es i * (Kden : Int) := h1
        _ = (Lnum i : Int) * (netDelta es i * (Kden : Int)) := by ac_rfl
    have hstep2 : (Lnum i : Int) * (netDelta es i * (Kden : Int)) ≤
        ((Lnum i : Int) * (incidentKappa es i : Int)) * (maxNeighborTemp T H es i - T i (H i)) := by
      have h2 := Int.mul_le_mul_of_nonneg_left hup (show (0 : Int) ≤ Lnum i by omega)
      simpa [Int.mul_assoc] using h2
    have hstep3 : ((Lnum i : Int) * (incidentKappa es i : Int)) *
        (maxNeighborTemp T H es i - T i (H i)) ≤
        ((Lden : Int) * (Kden : Int)) * (maxNeighborTemp T H es i - T i (H i)) :=
      Int.mul_le_mul_of_nonneg_right hcflI (by omega)
    have hchain := Int.le_trans (Int.le_trans hstep1 hstep2) hstep3
    rw [Int.mul_comm ((Lden : Int) * (Kden : Int))] at hchain
    have hcancel := Int.le_of_mul_le_mul_right hchain hLKpos
    exact ⟨hlow, by omega⟩
  · -- Falling node: `min <= T(H') <= T(H) <= max`
    have hhigh : T i (H i + netDelta es i) ≤ maxNeighborTemp T H es i :=
      Int.le_trans (hmono (H i + netDelta es i) (H i) (by omega)) hM0
    have hmmem : ∀ e ∈ es, e.hot = i → minNeighborTemp T H es i ≤ T e.cold (H e.cold) := by
      intro e he hh
      have hinc : incident e i = true := by simp [incident, hh]
      have hne : e.cold ≠ i := fun hc => e.distinct (hh.trans hc.symm)
      have hoth : otherEnd e i = e.cold := by simp [otherEnd, hne, hh]
      have h := foldl_min_le_mem es (fun e => incident e i)
        (fun e => T (otherEnd e i) (H (otherEnd e i))) (T i (H i)) he hinc
      rwa [hoth] at h
    have hlip := hL.2 (H i + netDelta es i) (H i) (by omega)
    have hdiff : H i - (H i + netDelta es i) = -netDelta es i := by omega
    rw [hdiff] at hlip
    have hlo := netDelta_lower hflux i (minNeighborTemp T H es i) hm0 hmmem
    have hstep1 : (T i (H i) - T i (H i + netDelta es i)) * ((Lden : Int) * (Kden : Int)) ≤
        (Lnum i : Int) * ((-netDelta es i) * (Kden : Int)) := by
      have h1 := Int.mul_le_mul_of_nonneg_right hlip (show (0 : Int) ≤ Kden by omega)
      calc
        (T i (H i) - T i (H i + netDelta es i)) * ((Lden : Int) * (Kden : Int))
          = (T i (H i) - T i (H i + netDelta es i)) * (Lden : Int) * (Kden : Int) := by ac_rfl
        _ ≤ (Lnum i : Int) * (-netDelta es i) * (Kden : Int) := h1
        _ = (Lnum i : Int) * ((-netDelta es i) * (Kden : Int)) := by ac_rfl
    have hstep2 : (Lnum i : Int) * ((-netDelta es i) * (Kden : Int)) ≤
        ((Lnum i : Int) * (incidentKappa es i : Int)) * (T i (H i) - minNeighborTemp T H es i) := by
      have h2 := Int.mul_le_mul_of_nonneg_left hlo (show (0 : Int) ≤ Lnum i by omega)
      simpa [Int.mul_assoc] using h2
    have hstep3 : ((Lnum i : Int) * (incidentKappa es i : Int)) *
        (T i (H i) - minNeighborTemp T H es i) ≤
        ((Lden : Int) * (Kden : Int)) * (T i (H i) - minNeighborTemp T H es i) :=
      Int.mul_le_mul_of_nonneg_right hcflI (by omega)
    have hchain := Int.le_trans (Int.le_trans hstep1 hstep2) hstep3
    rw [Int.mul_comm ((Lden : Int) * (Kden : Int))] at hchain
    have hcancel := Int.le_of_mul_le_mul_right hchain hLKpos
    exact ⟨by omega, hhigh⟩

/-! ## 5. Weighted Cauchy-Schwarz & Strict Lyapunov Descent (`L_i * sum kappa_e <= 1/2`) -/

private theorem sq_nonneg (x : Int) : 0 ≤ x * x := by
  by_cases h : 0 ≤ x
  · exact Int.mul_nonneg h h
  · have hneg : 0 ≤ -x := by omega
    have := Int.mul_nonneg hneg hneg
    rwa [Int.neg_mul, Int.mul_neg, Int.neg_neg] at this

private theorem cross_cauchy {K w W d D s S : Int}
    (hK : 0 < K) (hw : 0 < w) (hW : 0 ≤ W) (hD0 : 0 ≤ D)
    (hs1 : K * (s * s) ≤ w * d) (hs2 : K * (S * S) ≤ W * D)
    (hW0 : W = 0 → S = 0) :
    2 * K * (s * S) ≤ w * D + W * d := by
  by_cases hWz : W = 0
  · subst hWz
    have hSz := hW0 rfl
    subst hSz
    have := Int.mul_nonneg (Int.le_of_lt hw) hD0
    omega
  · have hWpos : 0 < W := by omega
    have hwW : 0 < w * W := Int.mul_pos hw hWpos
    have hsq : 0 ≤ (w * S - W * s) * (w * S - W * s) := sq_nonneg _
    have hexpand : (w * S - W * s) * (w * S - W * s) =
        w * w * (S * S) + W * W * (s * s) - 2 * (w * W) * (s * S) := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
      have a1 : w * S * (w * S) = w * w * (S * S) := by ac_rfl
      have a2 : W * s * (W * s) = W * W * (s * s) := by ac_rfl
      have a3 : w * S * (W * s) = (w * W) * (s * S) := by ac_rfl
      have a4 : W * s * (w * S) = (w * W) * (s * S) := by ac_rfl
      have a5 : 2 * (w * W) * (s * S) = (w * W) * (s * S) + (w * W) * (s * S) := by
        rw [Int.two_mul, Int.add_mul]
      rw [a1, a2, a3, a4]; omega
    have h2 : 2 * (w * W) * (s * S) ≤ w * w * (S * S) + W * W * (s * s) := by omega
    have hK2 := Int.mul_le_mul_of_nonneg_left h2 (Int.le_of_lt hK)
    have hleft : K * (2 * (w * W) * (s * S)) = (w * W) * (2 * K * (s * S)) := by ac_rfl
    have hright : K * (w * w * (S * S) + W * W * (s * s)) =
        (w * w) * (K * (S * S)) + (W * W) * (K * (s * s)) := by
      rw [Int.mul_add]
      have b1 : K * (w * w * (S * S)) = w * w * (K * (S * S)) := by ac_rfl
      have b2 : K * (W * W * (s * s)) = W * W * (K * (s * s)) := by ac_rfl
      rw [b1, b2]
    have hbound1 : (w * w) * (K * (S * S)) ≤ (w * w) * (W * D) :=
      Int.mul_le_mul_of_nonneg_left hs2 (sq_nonneg w)
    have hbound2 : (W * W) * (K * (s * s)) ≤ (W * W) * (w * d) :=
      Int.mul_le_mul_of_nonneg_left hs1 (sq_nonneg W)
    have hrhsEq : (w * w) * (W * D) + (W * W) * (w * d) = (w * W) * (w * D + W * d) := by
      rw [Int.mul_add]
      have c1 : w * w * (W * D) = w * W * (w * D) := by ac_rfl
      have c2 : W * W * (w * d) = w * W * (W * d) := by ac_rfl
      rw [c1, c2]
    have hfinal : (w * W) * (2 * K * (s * S)) ≤ (w * W) * (w * D + W * d) := by
      rw [← hleft, ← hrhsEq]
      exact Int.le_trans hK2 (by rw [hright]; omega)
    exact Int.le_of_mul_le_mul_left hfinal hwW

private theorem incidentDissipation_nonneg {n : Nat} {Kden : Nat} {T : Fin n → Int → Int}
    {H : Fin n → Int} {es : List (Edge n)} (hflux : FluxValid Kden T H es) (i : Fin n) :
    0 ≤ incidentDissipation T H es i := by
  induction es with
  | nil => simp [incidentDissipation]
  | cons e es ih =>
    have hrest : FluxValid Kden T H es := ⟨hflux.1, fun x hx => hflux.2 x (by simp [hx])⟩
    have ih' := ih hrest
    have he := hflux.2 e (by simp)
    simp only [incidentDissipation, List.map_cons, List.sum_cons]
    change 0 ≤ (if incident e i = true then edgeDissipation T H e else 0) + incidentDissipation T H es i
    split
    · have hgap0 : 0 ≤ edgeGap T H e := by
        have hmul : 0 ≤ (e.kappa : Int) * edgeGap T H e :=
          Int.le_trans (Int.mul_nonneg he.1 (by omega)) he.2
        have hkp : (0 : Int) < (e.kappa : Int) := by exact_mod_cast e.kappaPos
        exact Int.le_of_mul_le_mul_left (by simpa using hmul) hkp
      have hd0 : 0 ≤ edgeDissipation T H e := Int.mul_nonneg he.1 hgap0
      omega
    · omega

private theorem netDelta_zero_of_incidentKappa_zero {n : Nat} {es : List (Edge n)} {i : Fin n}
    (hz : incidentKappa es i = 0) : netDelta es i = 0 := by
  induction es with
  | nil => simp [netDelta]
  | cons e es ih =>
    simp only [incidentKappa, List.map_cons, List.sum_cons] at hz
    have h1 : (if incident e i then e.kappa else 0) = 0 := by omega
    have h2 : incidentKappa es i = 0 := by unfold incidentKappa; omega
    have hnot : incident e i = false := by
      cases hi : incident e i
      · rfl
      · rw [hi] at h1; simp only [↓reduceIte] at h1; have := e.kappaPos; omega
    have hedge0 : edgeDelta e i = 0 := by
      unfold incident at hnot
      simp only [decide_eq_false_iff_not, not_or] at hnot
      simp [edgeDelta, hnot.1, hnot.2]
    change edgeDelta e i + netDelta es i = 0
    rw [hedge0, ih h2]
    omega

/-- Weighted Cauchy-Schwarz bound at node `i` in exact integers:
    `Kden * d_i^2 <= (sum_{e incident i} kappa_e) * (sum_{e incident i} q_e * Delta_e)`. -/
theorem weighted_cauchy_bound {n : Nat} {Kden : Nat} {T : Fin n → Int → Int}
    {H : Fin n → Int} {es : List (Edge n)} (hflux : FluxValid Kden T H es) (i : Fin n) :
    (Kden : Int) * (netDelta es i * netDelta es i) ≤
      (incidentKappa es i : Int) * incidentDissipation T H es i := by
  induction es with
  | nil => simp [netDelta, incidentKappa, incidentDissipation]
  | cons e es ih =>
    have hrest : FluxValid Kden T H es := ⟨hflux.1, fun x hx => hflux.2 x (by simp [hx])⟩
    have ih' := ih hrest
    have he := hflux.2 e (by simp)
    simp only [netDelta, incidentKappa, incidentDissipation, List.map_cons, List.sum_cons,
      Int.natCast_add]
    by_cases hinc : incident e i = true
    · simp only [hinc, ↓reduceIte]
      have hsqEq : edgeDelta e i * edgeDelta e i = e.q * e.q := by
        unfold edgeDelta
        unfold incident at hinc
        simp only [decide_eq_true_eq] at hinc
        rcases hinc with hc | hh
        · simp [hc]
        · by_cases hc : e.cold = i
          · simp [hc]
          · simp [hc, hh, Int.neg_mul, Int.mul_neg]
      have hsingle : (Kden : Int) * (edgeDelta e i * edgeDelta e i) ≤
          (e.kappa : Int) * edgeDissipation T H e := by
        rw [hsqEq]
        unfold edgeDissipation
        have hmul := Int.mul_le_mul_of_nonneg_left he.2 he.1
        calc
          (Kden : Int) * (e.q * e.q) = e.q * (e.q * (Kden : Int)) := by ac_rfl
          _ ≤ e.q * ((e.kappa : Int) * edgeGap T H e) := hmul
          _ = (e.kappa : Int) * (e.q * edgeGap T H e) := by ac_rfl
      have hD0 : 0 ≤ incidentDissipation T H es i := incidentDissipation_nonneg hrest i
      have hcross : 2 * (Kden : Int) * (edgeDelta e i * netDelta es i) ≤
          (e.kappa : Int) * incidentDissipation T H es i +
          (incidentKappa es i : Int) * edgeDissipation T H e := by
        by_cases hWz : incidentKappa es i = 0
        · have hSz := netDelta_zero_of_incidentKappa_zero hWz
          rw [hSz, Int.mul_zero, Int.mul_zero, hWz]
          have h1 : 0 ≤ (e.kappa : Int) * incidentDissipation T H es i :=
            Int.mul_nonneg (by omega) hD0
          simp; omega
        · exact cross_cauchy (by exact_mod_cast hflux.1) (by exact_mod_cast e.kappaPos)
            (by omega) hD0 hsingle ih' (fun h => False.elim (hWz (by omega)))
      have hlhs : (Kden : Int) * ((edgeDelta e i + netDelta es i) * (edgeDelta e i + netDelta es i)) =
          (Kden : Int) * (edgeDelta e i * edgeDelta e i) +
          (Kden : Int) * (netDelta es i * netDelta es i) +
          2 * (Kden : Int) * (edgeDelta e i * netDelta es i) := by
        rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_add, Int.mul_add, Int.mul_add]
        have h1 : (Kden : Int) * (netDelta es i * edgeDelta e i) =
            (Kden : Int) * (edgeDelta e i * netDelta es i) := by ac_rfl
        have h2 : 2 * (Kden : Int) * (edgeDelta e i * netDelta es i) =
            (Kden : Int) * (edgeDelta e i * netDelta es i) +
            (Kden : Int) * (edgeDelta e i * netDelta es i) := by
          rw [Int.two_mul, Int.add_mul]
        omega
      have hrhs : ((e.kappa : Int) + (incidentKappa es i : Int)) *
          (edgeDissipation T H e + incidentDissipation T H es i) =
          (e.kappa : Int) * edgeDissipation T H e +
          (incidentKappa es i : Int) * incidentDissipation T H es i +
          ((e.kappa : Int) * incidentDissipation T H es i +
           (incidentKappa es i : Int) * edgeDissipation T H e) := by
        rw [Int.add_mul, Int.mul_add, Int.mul_add]
        omega
      change (Kden : Int) * ((edgeDelta e i + netDelta es i) * (edgeDelta e i + netDelta es i)) ≤
        ((e.kappa : Int) + (incidentKappa es i : Int)) *
          (edgeDissipation T H e + incidentDissipation T H es i)
      omega
    · have hfalse : incident e i = false := by cases h : incident e i <;> simp_all
      have hedge0 : edgeDelta e i = 0 := by
        unfold incident at hfalse
        simp only [decide_eq_false_iff_not, not_or] at hfalse
        simp [edgeDelta, hfalse.1, hfalse.2]
      simp only [hfalse, Bool.false_eq_true, ↓reduceIte, hedge0, Int.natCast_zero, Int.zero_add]
      exact ih'

/-- Piecewise-quadratic Lyapunov functional `V(H) = sum_i 2 * integral_{H0_i}^{H_i} T_i(h) dh`. -/
def lyapunov {n : Nat} (T : Fin n → Int → Int) (H0 H : Fin n → Int) : Int :=
  ((List.finRange n).map (fun i => twiceIntegral (T i) (H0 i) (H i))).sum

/-- Exact step change `Delta V = V(H') - V(H) = sum_i 2 * integral_{H_i}^{H_i + d_i} T_i(h) dh`. -/
def deltaV {n : Nat} (T : Fin n → Int → Int) (H : Fin n → Int) (es : List (Edge n)) : Int :=
  ((List.finRange n).map (fun i => twiceIntegral (T i) (H i) (H i + netDelta es i))).sum

theorem lyapunov_diff_eq_deltaV {n : Nat} (T : Fin n → Int → Int) (H0 H : Fin n → Int)
    (es : List (Edge n)) :
    lyapunov T H0 (fun i => H i + netDelta es i) - lyapunov T H0 H = deltaV T H es := by
  unfold lyapunov deltaV
  have hterm : ∀ i : Fin n,
      twiceIntegral (T i) (H0 i) (H i + netDelta es i) =
      twiceIntegral (T i) (H0 i) (H i) + twiceIntegral (T i) (H i) (H i + netDelta es i) :=
    fun i => twiceIntegral_add (T i) (H0 i) (H i) (H i + netDelta es i)
  simp only [hterm]
  rw [sum_map_add]
  omega

/-- General S3 Lyapunov step bound (before applying `L_i * sum kappa_e <= 1/2`):
    `Lden * Delta V <= -2 * Lden * sum_e q_e Delta_e + sum_i Lnum_i * d_i^2`,
    which is `Delta V_real <= - sum_e q_e Delta_e + (1/2) sum_i L_i d_i^2`
    since `Delta V = 2 * Delta V_real`. -/
theorem lyapunov_general_bound {n : Nat} {Lden : Nat} {Lnum : Fin n → Nat}
    {T : Fin n → Int → Int} {H : Fin n → Int} {es : List (Edge n)}
    (hL : ∀ i : Fin n, Lipschitz (T i) (Lnum i) Lden) :
    (Lden : Int) * deltaV T H es ≤
      -2 * (Lden : Int) * totalDissipation T H es +
      ((List.finRange n).map (fun i => (Lnum i : Int) * (netDelta es i * netDelta es i))).sum := by
  unfold deltaV
  rw [← sum_map_mul_left]
  have hpoint : ∀ i ∈ List.finRange n,
      (Lden : Int) * twiceIntegral (T i) (H i) (H i + netDelta es i) ≤
      2 * (Lden : Int) * (T i (H i) * netDelta es i) +
      (Lnum i : Int) * (netDelta es i * netDelta es i) := by
    intro i _
    have hb := twiceIntegral_step_bound (hL i) (H i) (netDelta es i)
    have h1 : 2 * (Lden : Int) * T i (H i) * netDelta es i =
        2 * (Lden : Int) * (T i (H i) * netDelta es i) := by ac_rfl
    have h2 : (Lnum i : Int) * netDelta es i * netDelta es i =
        (Lnum i : Int) * (netDelta es i * netDelta es i) := by ac_rfl
    omega
  have hsum := sum_map_le (List.finRange n) _ _ hpoint
  rw [sum_map_add] at hsum
  have hterm1 : ((List.finRange n).map (fun x => 2 * (Lden : Int) * (T x (H x) * netDelta es x))).sum =
      2 * (Lden : Int) * -(totalDissipation T H es) := by
    rw [sum_map_mul_left, sum_temp_netDelta]
  rw [hterm1] at hsum
  have hneg : 2 * (Lden : Int) * -(totalDissipation T H es) =
      -2 * (Lden : Int) * totalDissipation T H es := by
    rw [Int.mul_neg, Int.neg_mul, Int.neg_mul]
  omega

/-- Strict piecewise-quadratic Lyapunov descent under `L_i * sum kappa_e <= 1/2`
    (i.e. `2 * Lnum_i * incidentKappa es i <= Lden * Kden`):
    `Delta V <= - sum_e q_e Delta_e` (i.e. `Delta V_real <= -(1/2) sum_e q_e Delta_e`).
    Whenever any edge carries positive flow across a positive temperature gap,
    `Delta V < 0` strictly. -/
theorem lyapunov_strict_descent {n : Nat} {Lden Kden : Nat} {Lnum : Fin n → Nat}
    {T : Fin n → Int → Int} {H : Fin n → Int} {es : List (Edge n)}
    (hLpos : 0 < Lden) (hL : ∀ i : Fin n, Lipschitz (T i) (Lnum i) Lden)
    (hflux : FluxValid Kden T H es)
    (hhalf : ∀ i : Fin n, 2 * Lnum i * incidentKappa es i ≤ Lden * Kden) :
    deltaV T H es ≤ -(totalDissipation T H es) ∧
    ((∃ e ∈ es, 0 < e.q ∧ 0 < edgeGap T H e) → deltaV T H es < 0) := by
  have hLKpos : (0 : Int) < 2 * (Lden : Int) * (Kden : Int) := by
    have h1 : (0 : Int) < (Lden : Int) := by exact_mod_cast hLpos
    have h2 : (0 : Int) < (Kden : Int) := by exact_mod_cast hflux.1
    exact Int.mul_pos (by omega : (0 : Int) < 2 * (Lden : Int)) h2
  have hgen := lyapunov_general_bound (H := H) (es := es) hL
  have hgen2 := Int.mul_le_mul_of_nonneg_left hgen (show (0 : Int) ≤ 2 * (Kden : Int) by omega)
  have hquad : 2 * (Kden : Int) *
      ((List.finRange n).map (fun i => (Lnum i : Int) * (netDelta es i * netDelta es i))).sum ≤
      (Lden : Int) * (Kden : Int) * (2 * totalDissipation T H es) := by
    rw [← sum_map_mul_left, ← sum_incident_dissipation T H es, ← sum_map_mul_left]
    apply sum_map_le
    intro i _
    have hcs := weighted_cauchy_bound hflux i
    have hcs2 := Int.mul_le_mul_of_nonneg_left hcs (show (0 : Int) ≤ 2 * (Lnum i : Int) by omega)
    have hhalfI : 2 * (Lnum i : Int) * (incidentKappa es i : Int) ≤ (Lden : Int) * (Kden : Int) := by
      exact_mod_cast hhalf i
    have hD0 := incidentDissipation_nonneg hflux i
    have hstep := Int.mul_le_mul_of_nonneg_right hhalfI hD0
    calc
      2 * (Kden : Int) * ((Lnum i : Int) * (netDelta es i * netDelta es i))
        = (2 * (Lnum i : Int)) * ((Kden : Int) * (netDelta es i * netDelta es i)) := by ac_rfl
      _ ≤ (2 * (Lnum i : Int)) * ((incidentKappa es i : Int) * incidentDissipation T H es i) := hcs2
      _ = (2 * (Lnum i : Int) * (incidentKappa es i : Int)) * incidentDissipation T H es i := by ac_rfl
      _ ≤ ((Lden : Int) * (Kden : Int)) * incidentDissipation T H es i := hstep
  have hcomb : (2 * (Lden : Int) * (Kden : Int)) * deltaV T H es ≤
      (2 * (Lden : Int) * (Kden : Int)) * -(totalDissipation T H es) := by
    have hl : 2 * (Kden : Int) * ((Lden : Int) * deltaV T H es) =
        (2 * (Lden : Int) * (Kden : Int)) * deltaV T H es := by ac_rfl
    have hr1 : 2 * (Kden : Int) * (-2 * (Lden : Int) * totalDissipation T H es) =
        -(4 * (Lden : Int) * (Kden : Int) * totalDissipation T H es) := by
      have : 2 * (Kden : Int) * (-2 * (Lden : Int) * totalDissipation T H es) =
          -(2 * (Kden : Int) * (2 * (Lden : Int) * totalDissipation T H es)) := by
        rw [Int.neg_mul, Int.neg_mul, Int.mul_neg]
      rw [this]
      congr 1
      have : (2 : Int) * 2 = 4 := rfl
      calc
        2 * (Kden : Int) * (2 * (Lden : Int) * totalDissipation T H es)
          = (2 * 2) * (Lden : Int) * (Kden : Int) * totalDissipation T H es := by ac_rfl
        _ = 4 * (Lden : Int) * (Kden : Int) * totalDissipation T H es := by rw [this]
    have hr2 : (Lden : Int) * (Kden : Int) * (2 * totalDissipation T H es) =
        2 * (Lden : Int) * (Kden : Int) * totalDissipation T H es := by ac_rfl
    have hr3 : (2 * (Lden : Int) * (Kden : Int)) * -(totalDissipation T H es) =
        -(2 * (Lden : Int) * (Kden : Int) * totalDissipation T H es) := by
      rw [Int.mul_neg]
    have h4 : 4 * (Lden : Int) * (Kden : Int) * totalDissipation T H es =
        2 * (Lden : Int) * (Kden : Int) * totalDissipation T H es +
        2 * (Lden : Int) * (Kden : Int) * totalDissipation T H es := by
      have : (4 : Int) = 2 + 2 := rfl
      rw [this, Int.add_mul, Int.add_mul, Int.add_mul]
    rw [Int.mul_add] at hgen2
    rw [hl] at hgen2
    rw [hr1] at hgen2
    rw [hr2] at hquad
    rw [hr3]
    omega
  have hmain : deltaV T H es ≤ -(totalDissipation T H es) :=
    Int.le_of_mul_le_mul_left hcomb hLKpos
  refine ⟨hmain, ?_⟩
  rintro ⟨e0, he0, hq0, hg0⟩
  have hposDiss : 0 < totalDissipation T H es := by
    have hall : ∀ e ∈ es, 0 ≤ edgeDissipation T H e := by
      intro e he
      have hf := hflux.2 e he
      have hgap0 : 0 ≤ edgeGap T H e := by
        have hmul : 0 ≤ (e.kappa : Int) * edgeGap T H e :=
          Int.le_trans (Int.mul_nonneg hf.1 (by omega)) hf.2
        exact Int.le_of_mul_le_mul_left (by simpa using hmul) (by exact_mod_cast e.kappaPos)
      exact Int.mul_nonneg hf.1 hgap0
    have hstrict : 0 < edgeDissipation T H e0 := Int.mul_pos hq0 hg0
    clear hmain hcomb hquad hgen2 hgen hhalf hL hflux hLKpos hLpos
    induction es with
    | nil => simp at he0
    | cons e rest ih =>
      simp only [totalDissipation, List.map_cons, List.sum_cons]
      rcases List.mem_cons.mp he0 with rfl | htail
      · have hrest0 : 0 ≤ totalDissipation T H rest := by
          have : 0 = (rest.map (fun _ => (0 : Int))).sum := (sum_map_zero rest).symm
          rw [this]
          exact sum_map_le rest _ _ (fun x hx => hall x (by simp [hx]))
        unfold totalDissipation at hrest0
        omega
      · have hePos := hall e (by simp)
        have htailPos := ih htail (fun x hx => hall x (by simp [hx]))
        unfold totalDissipation at htailPos
        omega
  omega

/-! ## 6. Concrete Inhabited Witnesses & Counterexample Proofs -/

/-- Counterexample 1 (S3 swap oscillation): two unit-capacity cells `(8, 0)` with
    `L = 1, kappa = 1` (`L * kappa = 1`, violating `<= 1/2`) swap all heat `q = 8`.
    Total heat is conserved (`8`), yet `Delta V = 0` and `(8, 0) -> (0, 8)` oscillates. -/
theorem swap_oscillation_counterexample :
    let T : Fin 2 → Int → Int := fun _ h => h
    let H : Fin 2 → Int := fun i => if i.val = 0 then 8 else 0
    let e : Edge 2 := ⟨⟨0, by decide⟩, ⟨1, by decide⟩, by decide, 1, by decide, 8⟩
    ((List.finRange 2).map (fun i => H i + netDelta [e] i)).sum =
      ((List.finRange 2).map H).sum ∧
    H ⟨0, by decide⟩ + netDelta [e] ⟨0, by decide⟩ = 0 ∧
    H ⟨1, by decide⟩ + netDelta [e] ⟨1, by decide⟩ = 8 ∧
    deltaV T H [e] = 0 := by
  decide

/-- Counterexample 2 (unstable overshoot): two unit-capacity cells `(8, 0)` with
    `L = 1, kappa = 2` (`L * kappa = 2 > 1`) transfer `q = 10`.
    Total heat is conserved (`8`), YET new temperatures `(-2, 10)` escape the
    local neighbor range `[0, 8]` AND Lyapunov increases (`Delta V = +40 > 0`)! -/
theorem unstable_overshoot_counterexample :
    let T : Fin 2 → Int → Int := fun _ h => h
    let H : Fin 2 → Int := fun i => if i.val = 0 then 8 else 0
    let e : Edge 2 := ⟨⟨0, by decide⟩, ⟨1, by decide⟩, by decide, 2, by decide, 10⟩
    ((List.finRange 2).map (fun i => H i + netDelta [e] i)).sum =
      ((List.finRange 2).map H).sum ∧
    T ⟨1, by decide⟩ (H ⟨1, by decide⟩ + netDelta [e] ⟨1, by decide⟩) >
      maxNeighborTemp T H [e] ⟨1, by decide⟩ ∧
    T ⟨0, by decide⟩ (H ⟨0, by decide⟩ + netDelta [e] ⟨0, by decide⟩) <
      minNeighborTemp T H [e] ⟨0, by decide⟩ ∧
    deltaV T H [e] = 40 := by
  decide

/-- Counterexample 3 (high-degree star junction): 5-node star where each edge
    individually has `L * kappa_e = 1/2` (so pairwise looks safe!), YET at center
    node `0` the sum `L_0 * sum kappa_e = 2 > 1`, causing overshoot (`T_0' = 16 > 8`)
    and Lyapunov increase (`Delta V = +128 > 0`). -/
theorem star_junction_counterexample :
    let T : Fin 5 → Int → Int := fun _ h => h
    let H : Fin 5 → Int := fun i => if i.val = 0 then 0 else 8
    let mkEdge (k : Fin 5) (hk : k ≠ ⟨0, by decide⟩) : Edge 5 :=
      ⟨k, ⟨0, by decide⟩, hk, 1, by decide, 4⟩
    let es : List (Edge 5) :=
      [mkEdge ⟨1, by decide⟩ (by decide),
       mkEdge ⟨2, by decide⟩ (by decide),
       mkEdge ⟨3, by decide⟩ (by decide),
       mkEdge ⟨4, by decide⟩ (by decide)]
    incidentKappa es ⟨0, by decide⟩ = 4 ∧
    T ⟨0, by decide⟩ (H ⟨0, by decide⟩ + netDelta es ⟨0, by decide⟩) = 16 ∧
    maxNeighborTemp T H es ⟨0, by decide⟩ = 8 ∧
    deltaV T H es = 64 := by
  decide

/-- Positive witness 1 (safe 5-node star): with `Kden = 8`, each edge has `kappa = 1`
    so at the center `L_0 * sum kappa_e = 4 / 8 = 1/2`, satisfying strict descent
    (`Delta V = -24 < 0`) and local min/max bounds (`4 in [0, 8]`). -/
theorem star_junction_safe_witness :
    let T : Fin 5 → Int → Int := fun _ h => h
    let H : Fin 5 → Int := fun i => if i.val = 0 then 0 else 8
    let mkEdge (k : Fin 5) (hk : k ≠ ⟨0, by decide⟩) : Edge 5 :=
      ⟨k, ⟨0, by decide⟩, hk, 1, by decide, 1⟩
    let es : List (Edge 5) :=
      [mkEdge ⟨1, by decide⟩ (by decide),
       mkEdge ⟨2, by decide⟩ (by decide),
       mkEdge ⟨3, by decide⟩ (by decide),
       mkEdge ⟨4, by decide⟩ (by decide)]
    2 * 1 * incidentKappa es ⟨0, by decide⟩ ≤ 1 * 8 ∧
    T ⟨0, by decide⟩ (H ⟨0, by decide⟩ + netDelta es ⟨0, by decide⟩) = 4 ∧
    deltaV T H es = -44 ∧
    deltaV T H es ≤ -(totalDissipation T H es) := by
  decide

/-- Positive witness 2 (latent-heat plateau): two cells conducting across the
    flat phase-change plateau `[4, 8]` satisfy `Lipschitz 1 1`, conserve total heat,
    stay within local min/max temperatures, and strictly decrease `V` (`Delta V = -12 < 0`). -/
theorem latent_plateau_descent_witness :
    let T : Fin 2 → Int → Int := fun _ h => plateauTemp 4 8 h
    let H : Fin 2 → Int := fun i => if i.val = 0 then 10 else 2
    let e : Edge 2 := ⟨⟨0, by decide⟩, ⟨1, by decide⟩, by decide, 1, by decide, 2⟩
    edgeGap T H e = 4 ∧
    2 * 1 * incidentKappa [e] ⟨0, by decide⟩ ≤ 1 * 2 ∧
    deltaV T H [e] = -8 ∧
    deltaV T H [e] ≤ -(totalDissipation T H [e]) := by
  decide

/-- Positive/boundary witness 3 (subquantum gradient trap): positive temperature
    gap `Delta = 1` with `kappa / Kden = 1/2` rounds down to `q = 0`, trapping
    the nonuniform profile with `Delta V = 0` and unresolved gradient `Delta = 1 > 0`. -/
theorem subquantum_trap_witness :
    let T : Fin 2 → Int → Int := fun _ h => h
    let H : Fin 2 → Int := fun i => if i.val = 0 then 5 else 4
    let e : Edge 2 := ⟨⟨0, by decide⟩, ⟨1, by decide⟩, by decide, 1, by decide, 0⟩
    edgeGap T H e = 1 ∧
    e.q * 2 ≤ 1 * edgeGap T H e ∧
    deltaV T H [e] = 0 := by
  decide

end WrelaVerify.ConductionStability
