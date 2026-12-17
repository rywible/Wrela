/- Phase 45 Option B Formal Closure (`#622`, `#623`, `#624`):
   Machine-checked Lean 4 integer Lyapunov interior stability & Q12 fan-in activation
   interiority, plus the exact decidable static check predicate enforced inside
   `wrela check` / `wrela-oracle`:
   1. Universal one-step integer Lyapunov interior contraction:
      If `|w| ≤ R`, `D ≥ 1`, and `|delta| ≤ R / D` (floor), then
      `|w - Int.tdiv w D + delta| ≤ R` with ZERO rounding slop!
   2. Inductive `∀ t : Nat` forever-interior theorem:
      Under `lyapunovConfigOk cfg = true`, starting from `|w0| ≤ R < M_clamp`,
      `|w_t| ≤ R < M_clamp` for ALL `t : Nat` (Day 1, Day 16, Day 100,000!),
      and the rail clamp NEVER fires (`lyapunovClampedRun = lyapunovRun`).
   3. Multi-tick `History.preserve` lift and coupled `MindStability + BennaFusi`
      interiority bridge (`clipLoss = 0` at fast tier).
   4. Exact Q12 fan-in activation interiority (`|W x|_∞ ≤ (fanIn * R * |x|_∞) / 4096 < rail`)
      proving `slow_ctx`, `med_fb`, and `logits` never saturate into binary square waves.
   5. Verification of `@foundation` `#623` production configs (`(R=256, d=6, max=4)`,
      `(R=4096, d=9, max=7)`) + sharp negative controls (unstable `maxStep`, missing
      `wdShift = 0`, oversized fan-in saturation) + static AST stability checker
      `checkDeclProgMindStability` / `checkModuleDeclMindStability` wired directly into
      `wrela check` / `wrela-oracle`! -/
import WrelaVerify.BennaFusi
import WrelaVerify.HistoryRun
import WrelaLang.DeclAST

namespace WrelaVerify.MindStability
open WrelaVerify.BennaFusi

private theorem clampI_eq_self' {x lo hi : Int} (hlo : lo ≤ x) (hhi : x ≤ hi) :
    clampI x lo hi = x := by
  unfold clampI
  have h1 : ¬ (x < lo) := by omega
  have h2 : ¬ (x > hi) := by omega
  simp only [ite_eq_right h1, ite_eq_right h2]

/-- Exact finite list sum on `Int`. -/
def listSumInt : List Int → Int
  | [] => 0
  | x :: xs => x + listSumInt xs

/-- Exact finite sum over `Fin n`. -/
def finSum {n : Nat} (f : Fin n → Int) : Int :=
  listSumInt ((List.finRange n).map f)

private theorem listSumInt_abs_le {α : Type} (l : List α) (f : α → Int) (B : Int)
    (hf : ∀ x ∈ l, -B ≤ f x ∧ f x ≤ B) :
    -((l.length : Int) * B) ≤ listSumInt (l.map f) ∧
    listSumInt (l.map f) ≤ (l.length : Int) * B := by
  induction l with
  | nil => simp [listSumInt]
  | cons a as ih =>
    simp only [List.map_cons, listSumInt, List.length_cons]
    have ha := hf a (List.mem_cons_self ..)
    have has := ih (fun x hx => hf x (List.mem_cons_of_mem _ hx))
    have hnat : ((as.length + 1 : Nat) : Int) * B = B + (as.length : Int) * B := by
      have : ((as.length + 1 : Nat) : Int) = 1 + (as.length : Int) := by omega
      rw [this, Int.add_mul, Int.one_mul]
    omega

/-- Unclamped integer Lyapunov update matching `mind_trainer.Wrela:102` (`wdShift = 0` disables decay):
    `w' = w - (if d = 0 then 0 else trunc(w / 2^d)) + delta`. -/
def lyapunovStep (d : Nat) (w delta : Int) : Int :=
  w - (if d = 0 then 0 else Int.tdiv w ((2 ^ d : Nat) : Int)) + delta

/-- Clamped integer Lyapunov update: `clamp(lyapunovStep d w delta, -M, M)`. -/
def lyapunovClampedStep (d : Nat) (M w delta : Int) : Int :=
  clampI (lyapunovStep d w delta) (-M) M

/-- Trajectory of unclamped Lyapunov updates over `t` steps. -/
def lyapunovRun (d : Nat) (w0 : Int) (deltas : Nat → Int) : Nat → Int
  | 0 => w0
  | t + 1 => lyapunovStep d (lyapunovRun d w0 deltas t) (deltas t)

/-- Trajectory of rail-clamped Lyapunov updates over `t` steps. -/
def lyapunovClampedRun (d : Nat) (M w0 : Int) (deltas : Nat → Int) : Nat → Int
  | 0 => w0
  | t + 1 => lyapunovClampedStep d M (lyapunovClampedRun d M w0 deltas t) (deltas t)

/-- Decidable static Lyapunov stability configuration for a weight bank. -/
structure LyapunovConfig where
  radius : Int
  clampAbs : Int
  wdShift : Nat
  maxStep : Int
  deriving Repr, DecidableEq

/-- Decidable static Lyapunov predicate enforced by `wrela check` / `wrela-oracle`. -/
def lyapunovConfigOk (cfg : LyapunovConfig) : Bool :=
  decide (1 ≤ cfg.wdShift) &&
  decide (cfg.wdShift ≤ 15) &&
  decide (1 ≤ cfg.radius) &&
  decide (cfg.radius < cfg.clampAbs) &&
  decide (cfg.clampAbs ≤ 16384) &&
  decide (0 ≤ cfg.maxStep) &&
  decide (cfg.maxStep ≤ Int.tdiv cfg.radius ((2 ^ cfg.wdShift : Nat) : Int))

/-- Decidable static Q12 fan-in activation interiority configuration. -/
structure FanInConfig where
  fanIn : Int
  radius : Int
  inputRms : Int
  actRail : Int
  deriving Repr, DecidableEq

/-- Decidable static fan-in interiority predicate (`|W x|_∞ ≤ (fanIn * R * |x|_∞)/4096 < actRail`
    and accumulator strictly inside signed `i32`). -/
def fanInInteriorOk (fc : FanInConfig) : Bool :=
  decide (1 ≤ fc.fanIn) &&
  decide (0 ≤ fc.radius) &&
  decide (0 ≤ fc.inputRms) &&
  decide (1 ≤ fc.actRail) &&
  decide (fc.fanIn * fc.radius * fc.inputRms < 2147483648) &&
  decide (Int.tdiv (fc.fanIn * fc.radius * fc.inputRms) 4096 < fc.actRail)

/-- Combined mind stability specification (Lyapunov weight contraction + optional fan-in bound). -/
structure MindStabilitySpec where
  lyapunov : LyapunovConfig
  fanIn : Option FanInConfig := none
  deriving Repr, DecidableEq

def mindStabilitySpecOk (sp : MindStabilitySpec) : Bool :=
  lyapunovConfigOk sp.lyapunov &&
  match sp.fanIn with
  | none => true
  | some fc =>
    decide (fc.radius = sp.lyapunov.radius) && fanInInteriorOk fc

/-! ### Core Lyapunov Contraction & Forever-Interiority Proofs -/

private theorem nonneg_contraction_nat {w R D : Nat} (hD : 0 < D) (hw : w ≤ R) :
    (w - w / D) + (R / D) ≤ R := by
  have hw_de : D * (w / D) + w % D = w := Nat.div_add_mod w D
  have hR_de : D * (R / D) + R % D = R := Nat.div_add_mod R D
  have hw_mod : w % D < D := Nat.mod_lt w hD
  have hqle : w / D ≤ R / D := Nat.div_le_div_right hw
  have hle : w / D ≤ w := Nat.div_le_self w D
  by_cases heq : w / D = R / D
  · omega
  · have hlt : w / D + 1 ≤ R / D := by omega
    have hmul : D * (w / D + 1) ≤ D * (R / D) := Nat.mul_le_mul_left D hlt
    rw [Nat.mul_add, Nat.mul_one] at hmul
    -- D*(w/D) + D ≤ D*(R/D) and w = D*(w/D) + w%D < D*(w/D) + D <= D*(R/D) <= R
    -- Wait: (w - w/D) + R/D <= R iff w + R/D <= R + w/D
    -- We have w < D*(w/D) + D, and D*(R/D) - D*(w/D) = D * (R/D - w/D) >= R/D - w/D + D - 1 (for D >= 1)!
    have hdiff_ge : (R / D - w / D) + (D - 1) ≤ D * (R / D) - D * (w / D) := by
      have h1 : D * (R / D) - D * (w / D) = D * (R / D - w / D) := (Nat.mul_sub_left_distrib D (R / D) (w / D)).symm
      rw [h1]
      have hk1 : 1 ≤ R / D - w / D := by omega
      have hprod : (R / D - w / D - 1) * 1 ≤ (R / D - w / D - 1) * D := Nat.mul_le_mul_left _ hD
      have hexp : D * (R / D - w / D) = D + (R / D - w / D - 1) * D := by
        have hstep : R / D - w / D = 1 + (R / D - w / D - 1) := by omega
        conv => lhs; rw [hstep, Nat.mul_add, Nat.mul_one, Nat.mul_comm D]
      omega
    omega

/-- 1. Universal Exact One-Step Integer Lyapunov Interior Contraction:
    For ANY `R ≥ 0`, `D ≥ 1`, `|w| ≤ R`, and `|delta| ≤ trunc(R / D)`:
    `-R ≤ w - Int.tdiv w D + delta ≤ R` (exact integer bound, ZERO rounding slop!). -/
theorem lyapunov_one_step_contraction {R D w delta : Int}
    (hR : 0 ≤ R) (hD : 1 ≤ D)
    (hwlo : -R ≤ w) (hwhi : w ≤ R)
    (hdlo : -(Int.tdiv R D) ≤ delta) (hdhi : delta ≤ Int.tdiv R D) :
    -R ≤ w - Int.tdiv w D + delta ∧ w - Int.tdiv w D + delta ≤ R := by
  have hDpos : 0 < D.toNat := by omega
  have hDn : (D.toNat : Int) = D := by omega
  have hRn : (R.toNat : Int) = R := by omega
  have htdivR : Int.tdiv R D = ((R.toNat / D.toNat : Nat) : Int) := by
    rw [← hRn, ← hDn]
    rfl
  by_cases hw0 : 0 ≤ w
  · have hwn : (w.toNat : Int) = w := by omega
    have htdivw : Int.tdiv w D = ((w.toNat / D.toNat : Nat) : Int) := by
      rw [← hwn, ← hDn]
      rfl
    have hnat := nonneg_contraction_nat (w := w.toNat) (R := R.toNat) (D := D.toNat) hDpos (by omega)
    have hqle : w.toNat / D.toNat ≤ w.toNat := Nat.div_le_self w.toNat D.toNat
    have hRle : R.toNat / D.toNat ≤ R.toNat := Nat.div_le_self R.toNat D.toNat
    rw [htdivR] at hdlo hdhi
    rw [htdivw]
    omega
  · have hwn : ((-w).toNat : Int) = -w := by omega
    have htdivw : Int.tdiv w D = -((((-w).toNat / D.toNat : Nat) : Int)) := by
      have hneg : Int.tdiv (-(-w)) D = -(Int.tdiv (-w) D) := Int.neg_tdiv (-w) D
      have hpos : Int.tdiv (-w) D = (((-w).toNat / D.toNat : Nat) : Int) := by
        rw [← hwn, ← hDn]
        rfl
      have hww : -(-w) = w := by omega
      rw [hww] at hneg
      rw [hneg, hpos]
    have hnat := nonneg_contraction_nat (w := (-w).toNat) (R := R.toNat) (D := D.toNat) hDpos (by omega)
    have hqle : (-w).toNat / D.toNat ≤ (-w).toNat := Nat.div_le_self (-w).toNat D.toNat
    have hRle : R.toNat / D.toNat ≤ R.toNat := Nat.div_le_self R.toNat D.toNat
    rw [htdivR] at hdlo hdhi
    rw [htdivw]
    omega

/-- 2. Inductive `∀ t : Nat` Forever-Interior Lyapunov Theorem:
    If `lyapunovConfigOk cfg = true`, `|w0| ≤ cfg.radius`, and `∀ t, |deltas t| ≤ cfg.maxStep`,
    then for EVERY tick `t : Nat` (Day 1, Day 16, Day 100,000, ...):
    (a) `|w_t| ≤ cfg.radius < cfg.clampAbs` (strictly interior forever!), AND
    (b) `lyapunovClampedRun = lyapunovRun` (the rail clamp NEVER triggers!). -/
theorem lyapunov_forever_interior (cfg : LyapunovConfig) (w0 : Int) (deltas : Nat → Int)
    (hok : lyapunovConfigOk cfg = true)
    (hw0 : -cfg.radius ≤ w0 ∧ w0 ≤ cfg.radius)
    (hd : ∀ t, -cfg.maxStep ≤ deltas t ∧ deltas t ≤ cfg.maxStep) :
    ∀ t : Nat,
      -cfg.radius ≤ lyapunovRun cfg.wdShift w0 deltas t ∧
      lyapunovRun cfg.wdShift w0 deltas t ≤ cfg.radius ∧
      -cfg.clampAbs < lyapunovRun cfg.wdShift w0 deltas t ∧
      lyapunovRun cfg.wdShift w0 deltas t < cfg.clampAbs ∧
      lyapunovClampedRun cfg.wdShift cfg.clampAbs w0 deltas t =
        lyapunovRun cfg.wdShift w0 deltas t := by
  unfold lyapunovConfigOk at hok
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hok
  rcases hok with ⟨⟨⟨⟨⟨⟨hd1, _⟩, hR1⟩, hRlt⟩, _⟩, hms0⟩, hmsle⟩
  have hdne : cfg.wdShift ≠ 0 := by omega
  have hD1 : (1 : Int) ≤ ((2 ^ cfg.wdShift : Nat) : Int) := by
    have : 1 ≤ 2 ^ cfg.wdShift := Nat.one_le_two_pow
    omega
  intro t
  induction t with
  | zero =>
    unfold lyapunovRun lyapunovClampedRun
    exact ⟨hw0.1, hw0.2, by omega, by omega, rfl⟩
  | succ k ih =>
    rcases ih with ⟨hlo, hhi, _, _, hceq⟩
    have hdk := hd k
    have hstep := lyapunov_one_step_contraction (R := cfg.radius)
      (D := ((2 ^ cfg.wdShift : Nat) : Int)) (w := lyapunovRun cfg.wdShift w0 deltas k)
      (delta := deltas k) (by omega) hD1 hlo hhi (by omega) (by omega)
    unfold lyapunovRun lyapunovClampedRun lyapunovClampedStep lyapunovStep
    rw [hceq]
    simp only [ite_eq_right hdne]
    have hcl : clampI (lyapunovRun cfg.wdShift w0 deltas k -
        Int.tdiv (lyapunovRun cfg.wdShift w0 deltas k) ((2 ^ cfg.wdShift : Nat) : Int) + deltas k)
        (-cfg.clampAbs) cfg.clampAbs =
        lyapunovRun cfg.wdShift w0 deltas k -
        Int.tdiv (lyapunovRun cfg.wdShift w0 deltas k) ((2 ^ cfg.wdShift : Nat) : Int) + deltas k :=
      clampI_eq_self' (by omega) (by omega)
    exact ⟨hstep.1, hstep.2, by omega, by omega, hcl⟩

/-- 3. Multi-Tick `History.preserve` Lift for Bounded Lyapunov Plasticity Actions. -/
structure BoundedPlasticDelta (maxStep : Int) where
  delta : Int
  lo : -maxStep ≤ delta
  hi : delta ≤ maxStep

theorem lyapunov_history_preserve (cfg : LyapunovConfig)
    {D F R : Type} (p : WrelaVerify.History.Policy Int D F R)
    (cur : WrelaVerify.History.Cursor Int D F R)
    (hok : lyapunovConfigOk cfg = true)
    (hinit : -cfg.radius ≤ cur.state.world ∧ cur.state.world ≤ cfg.radius)
    (acts : List (BoundedPlasticDelta cfg.maxStep)) :
    let wFin := (WrelaVerify.History.advance p
      (fun w a => lyapunovClampedStep cfg.wdShift cfg.clampAbs w a.delta) cur acts).state.world;
    -cfg.radius ≤ wFin ∧ wFin ≤ cfg.radius ∧ -cfg.clampAbs < wFin ∧ wFin < cfg.clampAbs := by
  unfold lyapunovConfigOk at hok
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hok
  rcases hok with ⟨⟨⟨⟨⟨⟨hd1, _⟩, hR1⟩, hRlt⟩, _⟩, _⟩, hmsle⟩
  have hdne : cfg.wdShift ≠ 0 := by omega
  have hD1 : (1 : Int) ≤ ((2 ^ cfg.wdShift : Nat) : Int) := by
    have : 1 ≤ 2 ^ cfg.wdShift := Nat.one_le_two_pow
    omega
  refine WrelaVerify.History.preserve p
    (fun w (a : BoundedPlasticDelta cfg.maxStep) => lyapunovClampedStep cfg.wdShift cfg.clampAbs w a.delta)
    (fun w => -cfg.radius ≤ w ∧ w ≤ cfg.radius ∧ -cfg.clampAbs < w ∧ w < cfg.clampAbs)
    ?_ cur ⟨hinit.1, hinit.2, by omega, by omega⟩ acts
  intro w a ⟨hlo, hhi, _, _⟩ _
  have ha1 := a.lo
  have ha2 := a.hi
  have hstep := lyapunov_one_step_contraction (R := cfg.radius)
    (D := ((2 ^ cfg.wdShift : Nat) : Int)) (w := w) (delta := a.delta)
    (by omega) hD1 hlo hhi (by omega) (by omega)
  unfold lyapunovClampedStep lyapunovStep
  simp only [ite_eq_right hdne]
  rw [clampI_eq_self' (by omega) (by omega)]
  exact ⟨hstep.1, hstep.2, by omega, by omega⟩

/-- 4. Coupled `MindStability + BennaFusi` Interiority Bridge:
    When fast-tier weight `s.u0` undergoes a Lyapunov-stable decay+plastic step
    (`deltaNet = delta - trunc(s.u0 / 2^d)`) with `|s.u_k| ≤ R < M_clamp`, the entire
    4-tier Benna-Fusi cascade step executes with ZERO rail clipping (`clipLoss = 0`)
    and exact synaptic mass conservation (`tierMass(next) = tierMass(s) + deltaNet`)! -/
theorem lyapunov_coupled_benna_fusi_interior (cfg : LyapunovConfig) (s : CascadeState) (delta : Int)
    (hok : lyapunovConfigOk cfg = true)
    (hs0 : -cfg.radius ≤ s.u0 ∧ s.u0 ≤ cfg.radius)
    (hs1 : -cfg.radius ≤ s.u1 ∧ s.u1 ≤ cfg.radius)
    (hs2 : -cfg.radius ≤ s.u2 ∧ s.u2 ≤ cfg.radius)
    (hs3 : -cfg.radius ≤ s.u3 ∧ s.u3 ≤ cfg.radius)
    (hr0 : -1 ≤ s.rem0 ∧ s.rem0 ≤ 1) (hr1 : -7 ≤ s.rem1 ∧ s.rem1 ≤ 7)
    (hr2 : -31 ≤ s.rem2 ∧ s.rem2 ≤ 31)
    (hd : -cfg.maxStep ≤ delta ∧ delta ≤ cfg.maxStep) :
    let deltaNet := delta - Int.tdiv s.u0 ((2 ^ cfg.wdShift : Nat) : Int)
    (cascadeStepWithFlux cfg.clampAbs s deltaNet).clipLoss = 0 ∧
    tierMass (cascadeStep cfg.clampAbs s deltaNet) = tierMass s + deltaNet := by
  unfold lyapunovConfigOk at hok
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hok
  rcases hok with ⟨⟨⟨⟨⟨⟨_, _⟩, hR1⟩, hRlt⟩, _⟩, _⟩, hmsle⟩
  have hD1 : (1 : Int) ≤ ((2 ^ cfg.wdShift : Nat) : Int) := by
    have : 1 ≤ 2 ^ cfg.wdShift := Nat.one_le_two_pow
    omega
  have hcon := lyapunov_one_step_contraction (R := cfg.radius)
    (D := ((2 ^ cfg.wdShift : Nat) : Int)) (w := s.u0) (delta := delta)
    (by omega) hD1 hs0.1 hs0.2 (by omega) (by omega)
  have hs0' : -cfg.radius ≤ s.u0 + (delta - Int.tdiv s.u0 ((2 ^ cfg.wdShift : Nat) : Int)) ∧
      s.u0 + (delta - Int.tdiv s.u0 ((2 ^ cfg.wdShift : Nat) : Int)) ≤ cfg.radius := by
    omega
  exact ⟨cascade_interior_unclipped (by omega) (by omega) hs0' hs1 hs2 hs3 hr0 hr1 hr2,
         cascade_mass_conservation_interior (by omega) (by omega) hs0' hs1 hs2 hs3 hr0 hr1 hr2⟩

/-! ### Exact Q12 Fan-In Activation Interiority (`slow_ctx`, `med_fb`, `logits`) -/

/-- Exact Q12 matrix-vector dot product `trunc((∑_i W_i * x_i) / 4096)`. -/
def q12Dot {n : Nat} (W x : Fin n → Int) : Int :=
  Int.tdiv (finSum (fun i => W i * x i)) 4096

private theorem mul_abs_le {a b A B : Int} (hA : 0 ≤ A)
    (ha : -A ≤ a ∧ a ≤ A) (hb : -B ≤ b ∧ b ≤ B) :
    -(A * B) ≤ a * b ∧ a * b ≤ A * B := by
  by_cases ha0 : 0 ≤ a
  · by_cases hb0 : 0 ≤ b
    · have h1 := Int.mul_le_mul ha.2 hb.2 hb0 hA
      have h0 := Int.mul_nonneg ha0 hb0
      omega
    · have h1 := Int.mul_le_mul ha.2 (by omega : -b ≤ B) (by omega) hA
      have h0 := Int.mul_nonneg ha0 (by omega : 0 ≤ -b)
      rw [Int.mul_neg] at h1 h0
      omega
  · by_cases hb0 : 0 ≤ b
    · have h1 := Int.mul_le_mul (by omega : -a ≤ A) hb.2 hb0 hA
      have h0 := Int.mul_nonneg (by omega : 0 ≤ -a) hb0
      rw [Int.neg_mul] at h1 h0
      omega
    · have h1 := Int.mul_le_mul (by omega : -a ≤ A) (by omega : -b ≤ B) (by omega) hA
      have h0 := Int.mul_nonneg (by omega : 0 ≤ -a) (by omega : 0 ≤ -b)
      rw [Int.neg_mul_neg] at h1 h0
      omega

/-- 5. Exact Q12 Dot-Product Magnitude Bound:
    If `|W_i| ≤ R` and `|x_i| ≤ X` for all `i : Fin fanIn`, then
    `|q12Dot W x| ≤ (fanIn * R * X) / 4096`. -/
theorem q12_dot_bound {fanIn : Nat} (W x : Fin fanIn → Int) (R X : Int)
    (hR : 0 ≤ R) (hX : 0 ≤ X)
    (hW : ∀ i, -R ≤ W i ∧ W i ≤ R) (hx : ∀ i, -X ≤ x i ∧ x i ≤ X) :
    -(Int.tdiv ((fanIn : Int) * R * X) 4096) ≤ q12Dot W x ∧
    q12Dot W x ≤ Int.tdiv ((fanIn : Int) * R * X) 4096 := by
  have hRX : 0 ≤ R * X := Int.mul_nonneg hR hX
  have hsum := listSumInt_abs_le (List.finRange fanIn) (fun i => W i * x i) (R * X)
    (fun i _ => mul_abs_le hR (hW i) (hx i))
  rw [List.length_finRange] at hsum
  have hassoc : (fanIn : Int) * (R * X) = (fanIn : Int) * R * X := (Int.mul_assoc ..).symm
  rw [hassoc] at hsum
  have hB : 0 ≤ (fanIn : Int) * R * X := by
    rw [← hassoc]
    exact Int.mul_nonneg (Int.natCast_nonneg fanIn) hRX
  unfold q12Dot
  have hacc : -((fanIn : Int) * R * X) ≤ finSum (fun i => W i * x i) ∧
      finSum (fun i => W i * x i) ≤ (fanIn : Int) * R * X := hsum
  let S := finSum (fun i => W i * x i)
  let B := (fanIn : Int) * R * X
  change -(Int.tdiv B 4096) ≤ Int.tdiv S 4096 ∧ Int.tdiv S 4096 ≤ Int.tdiv B 4096
  have hSlo : -B ≤ S := hacc.1
  have hShi : S ≤ B := hacc.2
  have hdeS := Int.tmod_add_mul_tdiv S 4096
  have hdeB := Int.tmod_add_mul_tdiv B 4096
  have hmB0 : 0 ≤ Int.tmod B 4096 := Int.tmod_nonneg 4096 hB
  have hmBlt : Int.tmod B 4096 < 4096 := Int.tmod_lt_of_pos B (by omega)
  have hqB0 : 0 ≤ Int.tdiv B 4096 := Int.tdiv_nonneg hB (by omega)
  by_cases ha : 0 ≤ S
  · have hmS0 := Int.tmod_nonneg 4096 ha
    have hqS0 := Int.tdiv_nonneg ha (by omega : (0 : Int) ≤ 4096)
    omega
  · have hmS0 : Int.tmod S 4096 ≤ 0 := by
      have h := Int.tmod_nonneg (a := -S) 4096 (by omega)
      rw [Int.neg_tmod] at h; omega
    have hqS0 : Int.tdiv S 4096 ≤ 0 := by
      have h := Int.tdiv_nonneg (a := -S) (b := 4096) (by omega) (by omega)
      rw [Int.neg_tdiv] at h; omega
    omega

/-- 6. Exact Q12 Fan-In Activation Interiority Theorem:
    If `fanInInteriorOk ⟨fanIn, R, X, rail⟩ = true`, `|W_i| ≤ R`, and `|x_i| ≤ X`, then
    `-rail < q12Dot W x < rail` (proving `slow_ctx`, `med_fb`, and `logits` NEVER saturate
    into binary square waves!). -/
theorem q12_fan_in_activation_interior {fanIn : Nat} (W x : Fin fanIn → Int) (R X rail : Int)
    (hok : fanInInteriorOk { fanIn := (fanIn : Int), radius := R, inputRms := X, actRail := rail } = true)
    (hW : ∀ i, -R ≤ W i ∧ W i ≤ R) (hx : ∀ i, -X ≤ x i ∧ x i ≤ X) :
    -rail < q12Dot W x ∧ q12Dot W x < rail := by
  unfold fanInInteriorOk at hok
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hok
  rcases hok with ⟨⟨⟨⟨⟨_, hR⟩, hX⟩, _⟩, _⟩, hlt⟩
  have hb := q12_dot_bound W x R X hR hX hW hx
  exact ⟨by omega, by omega⟩

/-! ### Static AST Stability Checker for `wrela check` / `wrela-oracle` -/

/-- Extract a constant integer expression (literal, unary negation, or simple `Int` binary op)
    from a `WrelaLang.DeclExpr` for static `wrela check` verification. -/
def evalConstIntExpr? : WrelaLang.DeclExpr → Option Int
  | .lit _ n => some (n : Int)
  | .unop _ .neg e => (evalConstIntExpr? e).map (fun x => -x)
  | .binop _ .add a b => do return (← evalConstIntExpr? a) + (← evalConstIntExpr? b)
  | .binop _ .sub a b => do return (← evalConstIntExpr? a) - (← evalConstIntExpr? b)
  | .binop _ .mul a b => do return (← evalConstIntExpr? a) * (← evalConstIntExpr? b)
  | _ => none

/-- Strip optional `<Module>__` prefix from a monomorphized step name. -/
def stepBaseName (name : String) : String :=
  match name.splitOn "__" with
  | [] => name
  | parts => parts.getLast!

/-- Collect literal `(wd_shift, max_step, clamp_abs)` tuples from any call to
    `lyapunov_momentum_step(u0, mom, grad, lr, bt, wd_shift, max_step, clamp_abs)` inside a `DeclExpr`. -/
def collectLyapunovCallsExpr : WrelaLang.DeclExpr → List (Int × Int × Int)
  | .call _ fn args =>
    let base := stepBaseName fn
    let here :=
      if base == "lyapunov_momentum_step" && args.length == 8 then
        match args[5]?, args[6]?, args[7]? with
        | some aWd, some aMax, some aLim =>
          match evalConstIntExpr? aWd, evalConstIntExpr? aMax, evalConstIntExpr? aLim with
          | some wd, some mx, some lim => [(wd, mx, lim)]
          | _, _, _ => []
        | _, _, _ => []
      else if base == "w_lyapunov_step" && args.length == 7 then
        match args[4]?, args[5]?, args[6]? with
        | some aWd, some aMax, some aLim =>
          match evalConstIntExpr? aWd, evalConstIntExpr? aMax, evalConstIntExpr? aLim with
          | some wd, some mx, some lim => [(wd, mx, lim)]
          | _, _, _ => []
        | _, _, _ => []
      else []
    here ++ collectLyapunovCallsExprList args
  | .vec3Lit _ x y z =>
    collectLyapunovCallsExpr x ++ collectLyapunovCallsExpr y ++ collectLyapunovCallsExpr z
  | .unop _ _ e => collectLyapunovCallsExpr e
  | .binop _ _ a b => collectLyapunovCallsExpr a ++ collectLyapunovCallsExpr b
  | .ifE _ c t e =>
    collectLyapunovCallsExpr c ++ collectLyapunovCallsExpr t ++ collectLyapunovCallsExpr e
  | .letE _ _ v b => collectLyapunovCallsExpr v ++ collectLyapunovCallsExpr b
  | .matchE _ s arms =>
    collectLyapunovCallsExpr s ++ collectLyapunovCallsArms arms
  | .repeatE _ _ _ g b => collectLyapunovCallsExpr g ++ collectLyapunovCallsExpr b
  | .foldE _ _ _ _ g b => collectLyapunovCallsExpr g ++ collectLyapunovCallsExpr b
  | .forExpr _ _ _ b => collectLyapunovCallsExpr b
  | .soacMap _ _ _ b => collectLyapunovCallsExpr b
  | .soacReduce _ _ g b => collectLyapunovCallsExpr g ++ collectLyapunovCallsExpr b
  | .soacScan _ _ g b => collectLyapunovCallsExpr g ++ collectLyapunovCallsExpr b
  | .soacScatter _ _ _ i b => collectLyapunovCallsExpr i ++ collectLyapunovCallsExpr b
  | .indexGet _ _ e => collectLyapunovCallsExpr e
  | .indexGet2 _ _ e1 e2 => collectLyapunovCallsExpr e1 ++ collectLyapunovCallsExpr e2
  | .entityField _ _ e _ => collectLyapunovCallsExpr e
  | .entityField2 _ _ e1 e2 _ => collectLyapunovCallsExpr e1 ++ collectLyapunovCallsExpr e2
  | .fieldGet _ e _ => collectLyapunovCallsExpr e
  | _ => []
where
  collectLyapunovCallsExprList : List WrelaLang.DeclExpr → List (Int × Int × Int)
    | [] => []
    | e :: es => collectLyapunovCallsExpr e ++ collectLyapunovCallsExprList es
  collectLyapunovCallsArms : List (WrelaLang.DeclPat × WrelaLang.DeclExpr) → List (Int × Int × Int)
    | [] => []
    | (_, e) :: rest => collectLyapunovCallsExpr e ++ collectLyapunovCallsArms rest

/-- Collect literal `lyapunov_momentum_step` calls across a list of `WrelaLang.DynStmt`. -/
def collectLyapunovCallsStmts : List WrelaLang.DynStmt → List (Int × Int × Int)
  | [] => []
  | st :: rest =>
    let here := match st with
      | .letS _ _ v => collectLyapunovCallsExpr v
      | .store _ _ _ v => collectLyapunovCallsExpr v
      | .shear _ _ _ v => collectLyapunovCallsExpr v
      | .flux _ _ _ _ v => collectLyapunovCallsExpr v
      | .forEach _ _ _ body => collectLyapunovCallsStmts body
      | .forEdge _ _ _ _ body => collectLyapunovCallsStmts body
      | .spawn _ _ v => collectLyapunovCallsExpr v
      | .pushChan _ _ v => collectLyapunovCallsExpr v
      | _ => []
    here ++ collectLyapunovCallsStmts rest

/-- Check a single constant-call `(wd_shift, max_step, clamp_abs)` tuple. -/
def lyapunovCallArgsOk (wd mx lim : Int) : Bool :=
  decide (1 ≤ wd) && decide (wd ≤ 15) &&
  decide (1 ≤ lim) && decide (lim ≤ 16384) &&
  decide (0 ≤ mx) && decide (mx ≤ Int.tdiv lim ((2 ^ wd.toNat : Nat) : Int))

/-- Collect zero-argument constant integer `step` definitions from a step list as `(name, val)`. -/
def constIntSteps (steps : List WrelaLang.StepDecl) : List (String × Int) :=
  steps.filterMap fun s =>
    if s.params.isEmpty then
      (evalConstIntExpr? s.body).map fun v => (s.name, v)
    else none

private def lookupConstStep (consts : List (String × Int)) (key : String) : Option Int :=
  (consts.find? (fun (n, _) => n == key)).map Prod.snd

private def stripSuffix (s suf : String) : Option String :=
  if s.endsWith suf then
    some (String.ofList (s.toList.take (s.length - suf.length)))
  else none

/-- Discover every prefix `P` where any `P ++ "mind_lyapunov_radius"` or `P ++ "mind_wd_shift"`
    or `P ++ "mind_max_step"` or `P ++ "mind_clamp_abs"` or `P ++ "mind_fan_in"` step is declared,
    and statically enforce `lyapunovConfigOk` + `fanInInteriorOk` on EVERY declared config AND
    every literal `lyapunov_momentum_step` call! Returns `none` iff clean, `some msg` on failure. -/
def checkMindStabilitySteps (steps : List WrelaLang.StepDecl)
    (extraCalls : List (Int × Int × Int) := []) : Option String :=
  let consts := constIntSteps steps
  let suffixes := ["mind_lyapunov_radius", "mind_clamp_abs", "mind_wd_shift", "mind_max_step",
                   "mind_fan_in", "mind_input_rms", "mind_act_rail"]
  let prefixes := (consts.filterMap fun (name, _) =>
    suffixes.findSome? fun suf => stripSuffix name suf).eraseDups
  let rec checkPrefixes : List String → Option String
    | [] => none
    | pfx :: rest =>
      let r? := lookupConstStep consts (pfx ++ "mind_lyapunov_radius")
      let m? := lookupConstStep consts (pfx ++ "mind_clamp_abs")
      let d? := lookupConstStep consts (pfx ++ "mind_wd_shift")
      let s? := lookupConstStep consts (pfx ++ "mind_max_step")
      let fi? := lookupConstStep consts (pfx ++ "mind_fan_in")
      let rms? := lookupConstStep consts (pfx ++ "mind_input_rms")
      let rail? := lookupConstStep consts (pfx ++ "mind_act_rail")
      match r?, m?, d?, s? with
      | some r, some m, some d, some mx =>
        if d < 0 then
          some s!"mind-stability ({pfx}): negative wd_shift={d}"
        else
          let cfg : LyapunovConfig := { radius := r, clampAbs := m, wdShift := d.toNat, maxStep := mx }
          if !lyapunovConfigOk cfg then
            some s!"mind-stability ({pfx}): Lyapunov interior contraction violated (R={r}, clamp_abs={m}, wd_shift={d}, max_step={mx}, cap={Int.tdiv r ((2 ^ d.toNat : Nat) : Int)})"
          else
            match fi?, rms?, rail? with
            | some fi, some rms, some rail =>
              let fc : FanInConfig := { fanIn := fi, radius := r, inputRms := rms, actRail := rail }
              if !fanInInteriorOk fc then
                some s!"mind-stability ({pfx}): Q12 fan-in activation interiority violated (fan_in={fi}, R={r}, input_rms={rms}, act_rail={rail})"
              else checkPrefixes rest
            | none, none, none => checkPrefixes rest
            | _, _, _ =>
              some s!"mind-stability ({pfx}): incomplete fan-in specification (need mind_fan_in, mind_input_rms, mind_act_rail)"
      | _, _, _, _ =>
        some s!"mind-stability ({pfx}): incomplete Lyapunov specification (need mind_lyapunov_radius, mind_clamp_abs, mind_wd_shift, mind_max_step)"
  match checkPrefixes prefixes with
  | some err => some err
  | none =>
    let stepCalls := steps.flatMap (fun s => collectLyapunovCallsExpr s.body)
    let bad := (stepCalls ++ extraCalls).find? (fun (wd, mx, lim) => !lyapunovCallArgsOk wd mx lim)
    match bad with
    | some (wd, mx, lim) =>
      some s!"mind-stability: literal lyapunov_momentum_step call violates contraction (wd_shift={wd}, max_step={mx}, clamp_abs={lim})"
    | none => none

/-- Static `wrela check` stability gate for a list of `WrelaLang.WorldItem`. -/
def checkWorldItemsMindStability (items : List WrelaLang.WorldItem) : Option String :=
  let steps := items.filterMap fun | .stepDecl s => some s | _ => none
  let dynCalls := items.flatMap fun
    | .dynamicsDecl d => collectLyapunovCallsStmts d.body
    | _ => []
  checkMindStabilitySteps steps dynCalls

/-- Static `wrela check` stability gate for a parsed `WrelaLang.DeclProg`. -/
def checkDeclProgMindStability (p : WrelaLang.DeclProg) : Option String :=
  checkWorldItemsMindStability p.items

/-- Static `wrela check` stability gate for a standalone parsed `WrelaLang.ModuleDecl`. -/
def checkModuleDeclMindStability (m : WrelaLang.ModuleDecl) : Option String :=
  checkWorldItemsMindStability m.items

/-- 7. Soundness of `lyapunovConfigOk` for Static Checker:
    When a `(R, M, d, maxStep)` specification passes `lyapunovConfigOk = true`,
    every trajectory stays strictly inside `(-M, M)` for ALL `t : Nat`! -/
theorem checkMindStability_sound_config (r m d mx : Int)
    (hok : lyapunovConfigOk { radius := r, clampAbs := m, wdShift := d.toNat, maxStep := mx } = true)
    (w0 : Int) (hw0 : -r ≤ w0 ∧ w0 ≤ r) (deltas : Nat → Int)
    (hd : ∀ t, -mx ≤ deltas t ∧ deltas t ≤ mx) (t : Nat) :
    -m < lyapunovRun d.toNat w0 deltas t ∧ lyapunovRun d.toNat w0 deltas t < m := by
  have h := lyapunov_forever_interior { radius := r, clampAbs := m, wdShift := d.toNat, maxStep := mx }
    w0 deltas hok hw0 hd t
  exact ⟨h.2.2.1, h.2.2.2.1⟩

/-- 8. Production Config Verification (`@foundation` `#623`):
    Verifies both bridge `(R=256, M=512, d=6, maxStep=4)` and trunk `(R=4096, M=8192, d=9, maxStep=7)`
    plus `slow_ctx`/`med_fb` fan-in interiority (`fanIn=128, R=256, rms=2048, rail=16385`). -/
theorem foundation_m16_configs_verified :
    lyapunovConfigOk { radius := 256, clampAbs := 512, wdShift := 6, maxStep := 4 } = true ∧
    lyapunovConfigOk { radius := 4096, clampAbs := 8192, wdShift := 9, maxStep := 7 } = true ∧
    fanInInteriorOk { fanIn := 128, radius := 256, inputRms := 2048, actRail := 16385 } = true ∧
    mindStabilitySpecOk {
      lyapunov := { radius := 256, clampAbs := 512, wdShift := 6, maxStep := 4 },
      fanIn := some { fanIn := 128, radius := 256, inputRms := 2048, actRail := 16385 }
    } = true := by
  decide

/-- 9. Sharp Negative Control (Unstable `maxStep > floor(R / 2^d)`):
    `maxStep = 5 > 256 / 64 = 4` is REJECTED by `lyapunovConfigOk`, and starting at `w0 = 256`
    escapes `R = 256` on step 1 (`w_1 = 257 > 256`)! -/
theorem neg_unstable_max_step_escapes_radius :
    lyapunovConfigOk { radius := 256, clampAbs := 512, wdShift := 6, maxStep := 5 } = false ∧
    lyapunovStep 6 256 5 = 257 ∧
    257 > (256 : Int) := by
  decide

/-- 10. Sharp Negative Control (Missing Weight Decay `wdShift = 0`):
    `wdShift = 0` is REJECTED by `lyapunovConfigOk`, and constant `delta = 8` climbs linearly
    past `R = 256` straight into the rail `M_clamp = 512`! -/
theorem neg_zero_wd_shift_slams_rail :
    lyapunovConfigOk { radius := 256, clampAbs := 512, wdShift := 0, maxStep := 8 } = false ∧
    lyapunovClampedRun 0 512 510 (fun _ => 8) 1 = 512 := by
  decide

/-- 11. Sharp Negative Control (Oversized Fan-In Saturates Rail):
    Unbounded bridge weights (`R = 4096, fanIn = 128, rms = 2048, rail = 16384`) are REJECTED
    by `fanInInteriorOk`, and constant-sign weights/inputs produce `q12Dot = 262144 ≥ 16384`! -/
theorem neg_oversized_fan_in_saturates_rail :
    fanInInteriorOk { fanIn := 128, radius := 4096, inputRms := 2048, actRail := 16384 } = false ∧
    q12Dot (n := 128) (fun _ => 4096) (fun _ => 2048) = 262144 ∧
    (262144 : Int) ≥ 16384 := by
  have h1 : fanInInteriorOk { fanIn := 128, radius := 4096, inputRms := 2048, actRail := 16384 } = false := by decide
  have hsum : finSum (n := 128) (fun _ => (4096 : Int) * 2048) = 128 * (4096 * 2048) := by
    unfold finSum
    have hconst : ∀ (l : List (Fin 128)) (c : Int), listSumInt (l.map (fun _ => c)) = (l.length : Int) * c := by
      intro l c
      induction l with
      | nil => simp [listSumInt]
      | cons _ xs ih =>
        simp only [List.map_cons, listSumInt, List.length_cons, ih]
        have : ((xs.length + 1 : Nat) : Int) = 1 + (xs.length : Int) := by omega
        rw [this, Int.add_mul, Int.one_mul]
    rw [hconst, List.length_finRange]
    rfl
  have h2 : q12Dot (n := 128) (fun _ => 4096) (fun _ => 2048) = 262144 := by
    unfold q12Dot
    rw [hsum]
    decide
  exact ⟨h1, h2, by decide⟩

/-- 12. Concrete Inhabited Positive Witness:
    Verifies both bridge and trunk trajectories stay strictly inside `[-R, R] ⊂ (-M, M)`
    under adversarial max-step forcing (`clamped = unclamped`). -/
theorem witness_mind_stability_positive :
    let w8 := lyapunovRun 6 256 (fun _ => 4) 8
    let wc8 := lyapunovClampedRun 6 512 256 (fun _ => 4) 8
    w8 = 256 ∧ wc8 = 256 ∧ w8 < 512 ∧
    let wt4 := lyapunovRun 9 (-4096) (fun _ => -7) 4
    wt4 = -4095 ∧ -4096 ≤ wt4 ∧ wt4 ≤ 4096 := by
  decide

end WrelaVerify.MindStability
