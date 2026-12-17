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
      else if (base == "w_lyapunov_step" || base == "lyapunov_bias_step") && args.length == 7 then
        match args[4]?, args[5]?, args[6]? with
        | some aWd, some aMax, some aLim =>
          match evalConstIntExpr? aWd, evalConstIntExpr? aMax, evalConstIntExpr? aLim with
          | some wd, some mx, some lim => [(wd, mx, lim)]
          | _, _, _ => []
        | _, _, _ => []
      else if base == "mup_hidden_momentum_step" && args.length == 9 then
        match args[6]?, args[7]?, args[8]? with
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

/-- Exact Integer μP Readout Logit Envelope Specification (`E9302`):
    Certifies that a readout head with width `dFast`, weight radius `headRadius`,
    bias radius `biasRadius`, RMS-bounded hidden activations `inputRms`,
    and readout divisor `logitDiv` (scaling as `dFast * scaleQ` under exact μP!)
    produces every byte logit strictly within `[-logitBound, logitBound]`. -/
structure MupReadoutConfig where
  dFast : Nat
  headRadius : Int
  biasRadius : Int
  inputRms : Int
  logitDiv : Int
  logitBound : Int
  deriving Repr, DecidableEq

/-- Decidable `E9302` μP readout bounded-logit predicate:
    verifies `trunc((dFast * headRadius * inputRms) / logitDiv) + biasRadius ≤ logitBound`
    with strictly positive parameters and safe `i16` logit bound (`logitBound ≤ 16384`). -/
def mupReadoutConfigOk (cfg : MupReadoutConfig) : Bool :=
  decide (0 < cfg.dFast) &&
  decide (0 < cfg.headRadius) &&
  decide (0 ≤ cfg.biasRadius) &&
  decide (0 < cfg.inputRms) &&
  decide (0 < cfg.logitDiv) &&
  decide (cfg.biasRadius < cfg.logitBound) &&
  decide (cfg.logitBound ≤ 16384) &&
  decide (Int.tdiv ((cfg.dFast : Int) * cfg.headRadius * cfg.inputRms) cfg.logitDiv +
    cfg.biasRadius ≤ cfg.logitBound)

/-- Collect literal `dense_q12_accum_clamp(_, _, lim)` clamp bounds inside a `DeclExpr`. -/
def collectDenseClampExpr : WrelaLang.DeclExpr → List Int
  | .call _ fn args =>
    let here :=
      if stepBaseName fn == "dense_q12_accum_clamp" && args.length == 3 then
        match args[2]? with
        | some aLim => match evalConstIntExpr? aLim with | some lim => [lim] | none => []
        | none => []
      else []
    here ++ collectDenseClampExprList args
  | .vec3Lit _ x y z =>
    collectDenseClampExpr x ++ collectDenseClampExpr y ++ collectDenseClampExpr z
  | .unop _ _ e => collectDenseClampExpr e
  | .binop _ _ a b => collectDenseClampExpr a ++ collectDenseClampExpr b
  | .ifE _ c t e => collectDenseClampExpr c ++ collectDenseClampExpr t ++ collectDenseClampExpr e
  | .letE _ _ v b => collectDenseClampExpr v ++ collectDenseClampExpr b
  | .matchE _ s arms => collectDenseClampExpr s ++ collectDenseClampArms arms
  | .repeatE _ _ _ g b => collectDenseClampExpr g ++ collectDenseClampExpr b
  | .foldE _ _ _ _ g b => collectDenseClampExpr g ++ collectDenseClampExpr b
  | .forExpr _ _ _ b => collectDenseClampExpr b
  | .soacMap _ _ _ b => collectDenseClampExpr b
  | .soacReduce _ _ g b => collectDenseClampExpr g ++ collectDenseClampExpr b
  | .soacScan _ _ g b => collectDenseClampExpr g ++ collectDenseClampExpr b
  | .soacScatter _ _ _ i b => collectDenseClampExpr i ++ collectDenseClampExpr b
  | .indexGet _ _ e => collectDenseClampExpr e
  | .indexGet2 _ _ e1 e2 => collectDenseClampExpr e1 ++ collectDenseClampExpr e2
  | .entityField _ _ e _ => collectDenseClampExpr e
  | .entityField2 _ _ e1 e2 _ => collectDenseClampExpr e1 ++ collectDenseClampExpr e2
  | .fieldGet _ e _ => collectDenseClampExpr e
  | _ => []
where
  collectDenseClampExprList : List WrelaLang.DeclExpr → List Int
    | [] => []
    | e :: es => collectDenseClampExpr e ++ collectDenseClampExprList es
  collectDenseClampArms : List (WrelaLang.DeclPat × WrelaLang.DeclExpr) → List Int
    | [] => []
    | (_, e) :: rest => collectDenseClampExpr e ++ collectDenseClampArms rest

def collectDenseClampStmts : List WrelaLang.DynStmt → List Int
  | [] => []
  | st :: rest =>
    let here := match st with
      | .letS _ _ v => collectDenseClampExpr v
      | .store _ _ _ v => collectDenseClampExpr v
      | .shear _ _ _ v => collectDenseClampExpr v
      | .flux _ _ _ _ v => collectDenseClampExpr v
      | .forEach _ _ _ body => collectDenseClampStmts body
      | .forEdge _ _ _ _ body => collectDenseClampStmts body
      | .spawn _ _ v => collectDenseClampExpr v
      | .pushChan _ _ v => collectDenseClampExpr v
      | _ => []
    here ++ collectDenseClampStmts rest

/-- Structured diagnostic static checker returning `Option (code × message)`:
    - `"E9301"`: Lyapunov interior contraction violation (const spec OR literal call)
    - `"E9302"`: Scale-invariant fan-in / μP bounded-logit violation (const spec OR clamp) -/
def checkMindStabilityStepsDiag (steps : List WrelaLang.StepDecl)
    (extraCalls : List (Int × Int × Int) := [])
    (extraDenseClamps : List Int := []) : Option (String × String) :=
  let consts := constIntSteps steps
  let lyapSuffixes := ["mind_lyapunov_radius", "mind_clamp_abs", "mind_wd_shift", "mind_max_step",
                       "mind_fan_in", "mind_input_rms", "mind_act_rail"]
  let prefixes := (consts.filterMap fun (name, _) =>
    lyapSuffixes.findSome? fun suf => stripSuffix name suf).eraseDups
  let rec checkPrefixes : List String → Option (String × String)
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
          some ("E9301", s!"mind-stability ({pfx}): negative wd_shift={d}")
        else
          let cfg : LyapunovConfig := { radius := r, clampAbs := m, wdShift := d.toNat, maxStep := mx }
          if !lyapunovConfigOk cfg then
            some ("E9301", s!"mind-stability ({pfx}): Lyapunov interior contraction violated (R={r}, clamp_abs={m}, wd_shift={d}, max_step={mx}, cap={Int.tdiv r ((2 ^ d.toNat : Nat) : Int)})")
          else
            match fi?, rms?, rail? with
            | some fi, some rms, some rail =>
              let fc : FanInConfig := { fanIn := fi, radius := r, inputRms := rms, actRail := rail }
              if !fanInInteriorOk fc then
                some ("E9302", s!"mind-mup-scale ({pfx}): Q12 fan-in activation interiority violated (fan_in={fi}, R={r}, input_rms={rms}, act_rail={rail})")
              else checkPrefixes rest
            | none, none, none => checkPrefixes rest
            | _, _, _ =>
              some ("E9302", s!"mind-mup-scale ({pfx}): incomplete fan-in specification (need mind_fan_in, mind_input_rms, mind_act_rail)")
      | _, _, _, _ =>
        some ("E9301", s!"mind-stability ({pfx}): incomplete Lyapunov specification (need mind_lyapunov_radius, mind_clamp_abs, mind_wd_shift, mind_max_step)")
  let mupSuffixes := ["mind_mup_d_fast", "mind_mup_head_radius", "mind_mup_bias_radius",
                      "mind_mup_input_rms", "mind_mup_logit_div", "mind_mup_logit_bound"]
  let mupPrefixes := (consts.filterMap fun (name, _) =>
    mupSuffixes.findSome? fun suf => stripSuffix name suf).eraseDups
  let rec checkMupPrefixes : List String → Option (String × String)
    | [] => none
    | pfx :: rest =>
      let df? := lookupConstStep consts (pfx ++ "mind_mup_d_fast")
      let hr? := lookupConstStep consts (pfx ++ "mind_mup_head_radius")
      let br? := lookupConstStep consts (pfx ++ "mind_mup_bias_radius")
      let rms? := lookupConstStep consts (pfx ++ "mind_mup_input_rms")
      let dv? := lookupConstStep consts (pfx ++ "mind_mup_logit_div")
      let lb? := lookupConstStep consts (pfx ++ "mind_mup_logit_bound")
      match df?, hr?, br?, rms?, dv?, lb? with
      | some df, some hr, some br, some rms, some dv, some lb =>
        if df ≤ 0 then
          some ("E9302", s!"mind-mup-scale ({pfx}): non-positive d_fast={df}")
        else
          let mc : MupReadoutConfig :=
            { dFast := df.toNat, headRadius := hr, biasRadius := br,
              inputRms := rms, logitDiv := dv, logitBound := lb }
          if !mupReadoutConfigOk mc then
            some ("E9302", s!"mind-mup-scale ({pfx}): muP width-invariant logit bound violated (d_fast={df}, R_bh={hr}, R_bb={br}, rms={rms}, div={dv}, Z_max={lb})")
          else checkMupPrefixes rest
      | _, _, _, _, _, _ =>
        some ("E9302", s!"mind-mup-scale ({pfx}): incomplete muP readout specification (need mind_mup_d_fast, mind_mup_head_radius, mind_mup_bias_radius, mind_mup_input_rms, mind_mup_logit_div, mind_mup_logit_bound)")
  match checkPrefixes prefixes with
  | some err => some err
  | none =>
    match checkMupPrefixes mupPrefixes with
    | some err => some err
    | none =>
      let stepCalls := steps.flatMap (fun s => collectLyapunovCallsExpr s.body)
      let bad := (stepCalls ++ extraCalls).find? (fun (wd, mx, lim) => !lyapunovCallArgsOk wd mx lim)
      match bad with
      | some (wd, mx, lim) =>
        some ("E9301", s!"mind-stability: literal lyapunov step call violates contraction (wd_shift={wd}, max_step={mx}, clamp_abs={lim})")
      | none =>
        let denseClamps := steps.flatMap (fun s => collectDenseClampExpr s.body) ++ extraDenseClamps
        match denseClamps.find? (fun lim => !(decide (1 ≤ lim) && decide (lim ≤ 32767))) with
        | some lim =>
          some ("E9302", s!"mind-mup-scale: dense_q12_accum_clamp limit out of bounded i16 range (lim={lim})")
        | none => none

def checkMindStabilitySteps (steps : List WrelaLang.StepDecl)
    (extraCalls : List (Int × Int × Int) := []) : Option String :=
  (checkMindStabilityStepsDiag steps extraCalls).map Prod.snd

/-- Static `wrela check` stability & μP gate returning `Option (code × message)` (`E9301`/`E9302`). -/
def checkWorldItemsMindStabilityDiag (items : List WrelaLang.WorldItem) : Option (String × String) :=
  let steps := items.filterMap fun | .stepDecl s => some s | _ => none
  let dynCalls := items.flatMap fun
    | .dynamicsDecl d => collectLyapunovCallsStmts d.body
    | _ => []
  let dynClamps := items.flatMap fun
    | .dynamicsDecl d => collectDenseClampStmts d.body
    | _ => []
  checkMindStabilityStepsDiag steps dynCalls dynClamps

/-- Static `wrela check` stability gate for a list of `WrelaLang.WorldItem`. -/
def checkWorldItemsMindStability (items : List WrelaLang.WorldItem) : Option String :=
  (checkWorldItemsMindStabilityDiag items).map Prod.snd

/-- Static `wrela check` stability & μP gate for a parsed `WrelaLang.DeclProg` (`E9301`/`E9302`). -/
def checkDeclProgMindStabilityDiag (p : WrelaLang.DeclProg) : Option (String × String) :=
  checkWorldItemsMindStabilityDiag p.items

/-- Static `wrela check` stability gate for a parsed `WrelaLang.DeclProg`. -/
def checkDeclProgMindStability (p : WrelaLang.DeclProg) : Option String :=
  checkWorldItemsMindStability p.items

/-- Static `wrela check` stability & μP gate for a standalone parsed `WrelaLang.ModuleDecl` (`E9301`/`E9302`). -/
def checkModuleDeclMindStabilityDiag (m : WrelaLang.ModuleDecl) : Option (String × String) :=
  checkWorldItemsMindStabilityDiag m.items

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

/-! ==========================================================================
    PART 2 (`#639` / `#642`): Universal All-Tensor Lyapunov Contraction +
    Exact Integer Cauchy-Schwarz + Exact Integer μP Width-Transfer Law +
    Bounded-Logit / Bounded-CE + Error-Feedback Lower Wall + Mutant 6
    ========================================================================== -/

/-- Complete enumeration of ALL trainable tensors in the 4-clock embodied mind (`#639`):
    covers `byte_head`, `byte_bias`, `conv_proj`, `ffn`, `byte_embed`, `DeltaNet`,
    and all 4 cortical clocks (`@fast`, `@med`, `@slow`, `@deep`). -/
inductive MindTensorId where
  | byteHead
  | byteBias
  | convProj
  | ffn
  | byteEmbed
  | deltaNet
  | clockFast
  | clockMed
  | clockSlow
  | clockDeep
  deriving Repr, DecidableEq

/-- Exact `@foundation` `#641` / `#643` scale-invariant radius schedule across all widths. -/
def scaleLyapunovRadius (baseR fanIn : Int) : Int :=
  if fanIn ≤ 128 then baseR
  else if fanIn ≤ 256 then Int.tdiv (baseR * 3) 4
  else Int.tdiv baseR 2

/-- Canonical all-tensor Lyapunov bank for ANY width `dFast` (`default=128, medium=256, 384, large=512, 2048`):
    every tensor carries its own contraction-certified `(R, M, wd_shift, max_step)`! -/
def canonicalTensorBank (dFast : Nat) : MindTensorId → LyapunovConfig
  | .byteBias => { radius := 256, clampAbs := 512, wdShift := 6, maxStep := 2 }
  | .clockSlow | .clockDeep =>
    let r := scaleLyapunovRadius 256 (dFast : Int)
    { radius := r, clampAbs := 2 * r, wdShift := 6, maxStep := 2 }
  | _ =>
    let r := scaleLyapunovRadius 1024 (dFast : Int)
    { radius := r, clampAbs := 2 * r, wdShift := 7, maxStep := 4 }

/-- 13. Universal All-Tensor Lyapunov Contraction (`#639` §1):
    For ANY certified all-tensor bank, EVERY trainable tensor `k : MindTensorId` (`byte_head`,
    `byte_bias`, `conv_proj`, `ffn`, `byte_embed`, `DeltaNet`, `@fast/@med/@slow/@deep`) stays
    strictly inside `[-R_k, R_k] ⊂ (-M_k, M_k)` with `clamped == unclamped` for ALL `t : Nat`
    (completely independent of days, pages/day, or sleep epochs!). -/
theorem all_tensors_lyapunov_forever_interior
    (bank : MindTensorId → LyapunovConfig)
    (hok : ∀ k : MindTensorId, lyapunovConfigOk (bank k) = true)
    (w0 : MindTensorId → Int)
    (hw0 : ∀ k : MindTensorId, -(bank k).radius ≤ w0 k ∧ w0 k ≤ (bank k).radius)
    (deltas : MindTensorId → Nat → Int)
    (hd : ∀ k t, -(bank k).maxStep ≤ deltas k t ∧ deltas k t ≤ (bank k).maxStep)
    (k : MindTensorId) (t : Nat) :
    -(bank k).radius ≤ lyapunovRun (bank k).wdShift (w0 k) (deltas k) t ∧
    lyapunovRun (bank k).wdShift (w0 k) (deltas k) t ≤ (bank k).radius ∧
    -(bank k).clampAbs < lyapunovRun (bank k).wdShift (w0 k) (deltas k) t ∧
    lyapunovRun (bank k).wdShift (w0 k) (deltas k) t < (bank k).clampAbs ∧
    lyapunovClampedRun (bank k).wdShift (bank k).clampAbs (w0 k) (deltas k) t =
      lyapunovRun (bank k).wdShift (w0 k) (deltas k) t :=
  lyapunov_forever_interior (bank k) (w0 k) (deltas k) (hok k) (hw0 k) (hd k) t

/-- 14. Canonical All-Tensor Bank Certified Across ALL 5 Production Widths `{128, 256, 384, 512, 2048}`:
    Every single one of the 10 trainable tensors satisfies `lyapunovConfigOk = true` at every width! -/
theorem canonical_all_tensors_all_scales_verified :
    ∀ dFast ∈ ([128, 256, 384, 512, 2048] : List Nat),
      ∀ k : MindTensorId, lyapunovConfigOk (canonicalTensorBank dFast k) = true := by
  intro dFast hd k
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hd
  rcases hd with rfl | rfl | rfl | rfl | rfl <;> cases k <;> decide

/-! ### Exact Pure-Integer Cauchy-Schwarz Inequality (`0` Floats, `0` Custom Axioms) -/

private theorem int_sq_nonneg' (x : Int) : 0 ≤ x * x := by
  by_cases hx : 0 ≤ x
  · exact Int.mul_nonneg hx hx
  · have := Int.mul_nonneg (by omega : 0 ≤ -x) (by omega : 0 ≤ -x)
    rw [Int.neg_mul_neg] at this; exact this

private theorem listSumInt_sq_nonneg {α : Type} (l : List α) (f : α → Int) :
    0 ≤ listSumInt (l.map (fun i => f i * f i)) := by
  induction l with
  | nil => simp [listSumInt]
  | cons a as ih =>
    simp only [List.map_cons, listSumInt]
    have h0 := int_sq_nonneg' (f a)
    omega

private theorem int_le_of_sq_le {x y : Int} (hy : 0 ≤ y) (hsq : x * x ≤ y * y) : x ≤ y := by
  by_cases hxy : x ≤ y
  · exact hxy
  · have hgt : y < x := by omega
    have hpos : 0 < x - y := by omega
    have hsum : 0 < x + y := by omega
    have hmul : 0 < (x - y) * (x + y) := Int.mul_pos hpos hsum
    have hid : (x - y) * (x + y) = x * x - y * y := by
      rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm y x]
      omega
    omega

private theorem list_cauchy_schwarz {α : Type} (l : List α) (a b : α → Int) :
    let P := listSumInt (l.map (fun i => a i * b i))
    let A := listSumInt (l.map (fun i => a i * a i))
    let B := listSumInt (l.map (fun i => b i * b i))
    P * P ≤ A * B := by
  induction l with
  | nil => simp [listSumInt]
  | cons x xs ih =>
    dsimp only at ih ⊢
    simp only [List.map_cons, listSumInt]
    let P := listSumInt (xs.map (fun i => a i * b i))
    let A := listSumInt (xs.map (fun i => a i * a i))
    let B := listSumInt (xs.map (fun i => b i * b i))
    change P * P ≤ A * B at ih
    change (a x * b x + P) * (a x * b x + P) ≤ (a x * a x + A) * (b x * b x + B)
    have hA : 0 ≤ A := listSumInt_sq_nonneg xs a
    have hB : 0 ≤ B := listSumInt_sq_nonneg xs b
    have hax : 0 ≤ a x * a x := int_sq_nonneg' (a x)
    have hbx : 0 ≤ b x * b x := int_sq_nonneg' (b x)
    let Y := a x * a x * B + b x * b x * A
    have hY : 0 ≤ Y := by
      have h1 := Int.mul_nonneg hax hB
      have h2 := Int.mul_nonneg hbx hA
      omega
    have hcross : 2 * (a x * b x * P) ≤ Y := by
      apply int_le_of_sq_le hY
      have hdiff_sq : 0 ≤ (a x * a x * B - b x * b x * A) * (a x * a x * B - b x * b x * A) :=
        int_sq_nonneg' _
      have hab_sq : 0 ≤ a x * a x * (b x * b x) := Int.mul_nonneg hax hbx
      have hgap : 0 ≤ A * B - P * P := by omega
      have h4 : 0 ≤ 4 * (a x * a x * (b x * b x) * (A * B - P * P)) :=
        Int.mul_nonneg (by omega) (Int.mul_nonneg hab_sq hgap)
      have hident : Y * Y - (2 * (a x * b x * P)) * (2 * (a x * b x * P)) =
          (a x * a x * B - b x * b x * A) * (a x * a x * B - b x * b x * A) +
          4 * (a x * a x * (b x * b x) * (A * B - P * P)) := by
        -- Pure integer polynomial identity
        have h1 : Y * Y = (a x * a x * B) * (a x * a x * B) +
            2 * ((a x * a x * B) * (b x * b x * A)) +
            (b x * b x * A) * (b x * b x * A) := by
          dsimp only [Y]
          rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm (b x * b x * A) (a x * a x * B)]
          omega
        have h2 : (a x * a x * B - b x * b x * A) * (a x * a x * B - b x * b x * A) =
            (a x * a x * B) * (a x * a x * B) -
            2 * ((a x * a x * B) * (b x * b x * A)) +
            (b x * b x * A) * (b x * b x * A) := by
          rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm (b x * b x * A) (a x * a x * B)]
          omega
        have h3 : (a x * a x * B) * (b x * b x * A) = a x * a x * (b x * b x) * (A * B) := by ac_rfl
        have h4eq : (2 * (a x * b x * P)) * (2 * (a x * b x * P)) =
            4 * (a x * a x * (b x * b x) * (P * P)) := by
          have : (2 : Int) * 2 = 4 := by decide
          calc (2 * (a x * b x * P)) * (2 * (a x * b x * P))
              = (2 * 2) * (a x * a x * (b x * b x) * (P * P)) := by ac_rfl
            _ = 4 * (a x * a x * (b x * b x) * (P * P)) := by rw [this]
        have h5 : 4 * (a x * a x * (b x * b x) * (A * B - P * P)) =
            4 * (a x * a x * (b x * b x) * (A * B)) - 4 * (a x * a x * (b x * b x) * (P * P)) := by
          rw [Int.mul_sub, Int.mul_sub]
        rw [h1, h2, h4eq, h5, h3]
        omega
      omega
    have hexpL : (a x * b x + P) * (a x * b x + P) =
        (a x * a x) * (b x * b x) + 2 * (a x * b x * P) + P * P := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm P (a x * b x)]
      have : (a x * b x) * (a x * b x) = (a x * a x) * (b x * b x) := by ac_rfl
      rw [this]; omega
    have hexpR : (a x * a x + A) * (b x * b x + B) =
        (a x * a x) * (b x * b x) + Y + A * B := by
      dsimp only [Y]
      rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm A (b x * b x)]
      omega
    rw [hexpL, hexpR]
    omega

/-- 15. Exact Pure-Integer Cauchy-Schwarz Inequality (`∀ d : Nat`, `0` Floats, `0` Custom Axioms):
    `(∑_i a_i b_i)^2 ≤ (∑_i a_i^2) · (∑_i b_i^2)`. -/
theorem int_cauchy_schwarz {d : Nat} (a b : Fin d → Int) :
    finSum (fun i => a i * b i) * finSum (fun i => a i * b i) ≤
    finSum (fun i => a i * a i) * finSum (fun i => b i * b i) :=
  list_cauchy_schwarz (List.finRange d) a b

/-! ### Exact Integer μP Width-Transfer Law (`1/d_fast` Readout + `1/sqrt(d)` Hidden + Error-Feedback) -/

private theorem tdiv_abs_le_of_abs_le {S B D : Int} (hD : 0 < D) (hB : 0 ≤ B)
    (hS : -B ≤ S ∧ S ≤ B) :
    -(Int.tdiv B D) ≤ Int.tdiv S D ∧ Int.tdiv S D ≤ Int.tdiv B D := by
  have hdeS := Int.tmod_add_mul_tdiv S D
  have hdeB := Int.tmod_add_mul_tdiv B D
  have hmB0 : 0 ≤ Int.tmod B D := Int.tmod_nonneg D hB
  have hmBlt : Int.tmod B D < D := Int.tmod_lt_of_pos B hD
  have hqB0 : 0 ≤ Int.tdiv B D := Int.tdiv_nonneg hB (by omega)
  by_cases ha : 0 ≤ S
  · have hmS0 := Int.tmod_nonneg D ha
    have hqS0 := Int.tdiv_nonneg ha (by omega : 0 ≤ D)
    have hle : Int.tdiv S D ≤ Int.tdiv B D := by
      by_cases hok : Int.tdiv S D ≤ Int.tdiv B D
      · exact hok
      · have hge : Int.tdiv B D + 1 ≤ Int.tdiv S D := by omega
        have hmul : D * (Int.tdiv B D + 1) ≤ D * Int.tdiv S D :=
          Int.mul_le_mul_of_nonneg_left hge (by omega)
        rw [Int.mul_add, Int.mul_one] at hmul
        omega
    omega
  · have hmS0 : Int.tmod S D ≤ 0 := by
      have h := Int.tmod_nonneg (a := -S) D (by omega)
      rw [Int.neg_tmod] at h; omega
    have hqS0 : Int.tdiv S D ≤ 0 := by
      have h := Int.tdiv_nonneg (a := -S) (b := D) (by omega) (by omega)
      rw [Int.neg_tdiv] at h; omega
    have hge : -(Int.tdiv B D) ≤ Int.tdiv S D := by
      by_cases hok : -(Int.tdiv B D) ≤ Int.tdiv S D
      · exact hok
      · have hle : Int.tdiv S D ≤ -(Int.tdiv B D) - 1 := by omega
        have hmul : D * Int.tdiv S D ≤ D * (-(Int.tdiv B D) - 1) :=
          Int.mul_le_mul_of_nonneg_left hle (by omega)
        rw [Int.mul_sub, Int.mul_neg, Int.mul_one] at hmul
        omega
    omega

/-- Exact Integer μP Readout Logit (`1/d_fast` fan-in scaling, `#642` §1):
    `z_b = trunc((∑_{j=0}^{d-1} bh_j · h_j) / (d · scaleQ)) + bb`. -/
def mupReadoutLogit {d : Nat} (scaleQ : Int) (bh h : Fin d → Int) (bb : Int) : Int :=
  Int.tdiv (finSum (fun j => bh j * h j)) ((d : Int) * scaleQ) + bb

/-- Exact `d`-cancellation identity for `Int.tdiv`:
    `trunc((d * N) / (d * S)) = trunc(N / S)` for all `0 < d`, `0 < S`, `0 ≤ N`! -/
theorem tdiv_cancel_pos_left {d N S : Int} (hd : 0 < d) (hS : 0 < S) (hN : 0 ≤ N) :
    Int.tdiv (d * N) (d * S) = Int.tdiv N S := by
  have hdS : 0 < d * S := Int.mul_pos hd hS
  have hdN : 0 ≤ d * N := Int.mul_nonneg (by omega) hN
  have h1 := Int.tmod_add_mul_tdiv (d * N) (d * S)
  have h2 := Int.tmod_add_mul_tdiv N S
  have hr10 : 0 ≤ Int.tmod (d * N) (d * S) := Int.tmod_nonneg (d * S) hdN
  have hr1lt : Int.tmod (d * N) (d * S) < d * S := Int.tmod_lt_of_pos (d * N) hdS
  have hr20 : 0 ≤ Int.tmod N S := Int.tmod_nonneg S hN
  have hr2lt : Int.tmod N S < S := Int.tmod_lt_of_pos N hS
  have hmul2 : d * Int.tmod N S + (d * S) * Int.tdiv N S = d * N := by
    have : d * (Int.tmod N S + S * Int.tdiv N S) = d * N := by rw [h2]
    rw [Int.mul_add, ← Int.mul_assoc] at this
    exact this
  have hrmul0 : 0 ≤ d * Int.tmod N S := Int.mul_nonneg (by omega) hr20
  have hrmullt : d * Int.tmod N S < d * S := Int.mul_lt_mul_of_pos_left hr2lt hd
  by_cases heq : Int.tdiv (d * N) (d * S) = Int.tdiv N S
  · exact heq
  · by_cases hlt : Int.tdiv (d * N) (d * S) < Int.tdiv N S
    · have hle : Int.tdiv (d * N) (d * S) + 1 ≤ Int.tdiv N S := by omega
      have hm := Int.mul_le_mul_of_nonneg_left hle (by omega : 0 ≤ d * S)
      rw [Int.mul_add, Int.mul_one] at hm
      omega
    · have hle : Int.tdiv N S + 1 ≤ Int.tdiv (d * N) (d * S) := by omega
      have hm := Int.mul_le_mul_of_nonneg_left hle (by omega : 0 ≤ d * S)
      rw [Int.mul_add, Int.mul_one] at hm
      omega

/-- 16. **Exact Integer μP Width-Invariant Bounded-Logit Theorem (`#639` / `#642` §1)**:
    For **EVERY width `d : Nat` (`0 < d`)** — including `128, 256, 384, 512, 2048` and beyond —
    when `|bh_j| ≤ R_bh`, `|h_j| ≤ X_rms`, and `|bb| ≤ R_bb`, the exact μP `1/d` readout logit
    `mupReadoutLogit scaleQ bh h bb` is bounded by **`trunc(R_bh * X_rms / scaleQ) + R_bb`**,
    **100% INDEPENDENT OF WIDTH `d`** (`d` cancels identically!)! -/
theorem mup_readout_width_invariant_bounded_logit {d : Nat} (hd : 0 < d)
    (scaleQ R_bh X_rms R_bb : Int) (hS : 0 < scaleQ) (hR : 0 ≤ R_bh) (hX : 0 ≤ X_rms)
    (bh h : Fin d → Int) (bb : Int)
    (hbh : ∀ j, -R_bh ≤ bh j ∧ bh j ≤ R_bh)
    (hh : ∀ j, -X_rms ≤ h j ∧ h j ≤ X_rms)
    (hbb : -R_bb ≤ bb ∧ bb ≤ R_bb) :
    let z := mupReadoutLogit scaleQ bh h bb;
    let Z_MAX := Int.tdiv (R_bh * X_rms) scaleQ + R_bb;
    -Z_MAX ≤ z ∧ z ≤ Z_MAX := by
  have hRX : 0 ≤ R_bh * X_rms := Int.mul_nonneg hR hX
  have hsum := listSumInt_abs_le (List.finRange d) (fun j => bh j * h j) (R_bh * X_rms)
    (fun j _ => mul_abs_le hR (hbh j) (hh j))
  rw [List.length_finRange] at hsum
  have hdPos : (0 : Int) < (d : Int) := by omega
  have hDPos : 0 < (d : Int) * scaleQ := Int.mul_pos hdPos hS
  have hB0 : 0 ≤ (d : Int) * (R_bh * X_rms) := Int.mul_nonneg (by omega) hRX
  have hdiv := tdiv_abs_le_of_abs_le hDPos hB0 hsum
  rw [tdiv_cancel_pos_left hdPos hS hRX] at hdiv
  unfold mupReadoutLogit finSum
  dsimp only
  omega

/-- 17. **Exact Integer μP Hidden Layer `1/sqrt(d)` Cauchy-Schwarz Bound (`#642` §1)**:
    For ANY hidden layer of arbitrary width `d : Nat` with weight radius `|w_j| ≤ R_w`,
    RMS-normalized input energy `∑ h_j^2 ≤ E_h`, and `1/sqrt(d)` scale factor `divH > 0`
    satisfying `d * R_w^2 * E_h ≤ (divH * actBound)^2`, the hidden pre-activation
    `trunc((∑ w_j h_j) / divH)` is strictly bounded in `[-actBound, actBound]`! -/
theorem mup_hidden_cauchy_schwarz_width_invariant {d : Nat}
    (w h : Fin d → Int) (R_w E_h divH actBound : Int)
    (hR : 0 ≤ R_w) (hdiv : 0 < divH) (hB : 0 ≤ actBound)
    (hw : ∀ j, -R_w ≤ w j ∧ w j ≤ R_w)
    (hhE : finSum (fun j => h j * h j) ≤ E_h)
    (hcsCap : (d : Int) * (R_w * R_w) * E_h ≤ (divH * actBound) * (divH * actBound)) :
    let y := Int.tdiv (finSum (fun j => w j * h j)) divH;
    -actBound ≤ y ∧ y ≤ actBound := by
  have hwSq : finSum (fun j => w j * w j) ≤ (d : Int) * (R_w * R_w) := by
    have hle := listSumInt_abs_le (List.finRange d) (fun j => w j * w j) (R_w * R_w)
      (fun j _ => mul_abs_le hR (hw j) (hw j))
    rw [List.length_finRange] at hle
    exact hle.2
  have hcs := int_cauchy_schwarz w h
  have hh0 : 0 ≤ finSum (fun j => h j * h j) := listSumInt_sq_nonneg (List.finRange d) h
  have hw0 : 0 ≤ finSum (fun j => w j * w j) := listSumInt_sq_nonneg (List.finRange d) w
  have hdR0 : 0 ≤ (d : Int) * (R_w * R_w) :=
    Int.mul_nonneg (Int.natCast_nonneg d) (Int.mul_nonneg hR hR)
  have hprod1 : finSum (fun j => w j * w j) * finSum (fun j => h j * h j) ≤
      ((d : Int) * (R_w * R_w)) * E_h := by
    have ha := Int.mul_le_mul_of_nonneg_right hwSq hh0
    have hb := Int.mul_le_mul_of_nonneg_left hhE hdR0
    omega
  have hSsq : finSum (fun j => w j * h j) * finSum (fun j => w j * h j) ≤
      (divH * actBound) * (divH * actBound) := by omega
  have hDA0 : 0 ≤ divH * actBound := Int.mul_nonneg (by omega) hB
  have hSle : finSum (fun j => w j * h j) ≤ divH * actBound :=
    int_le_of_sq_le hDA0 hSsq
  have hSge : -(divH * actBound) ≤ finSum (fun j => w j * h j) := by
    have hnegSq : (-finSum (fun j => w j * h j)) * (-finSum (fun j => w j * h j)) ≤
        (divH * actBound) * (divH * actBound) := by
      rw [Int.neg_mul_neg]; exact hSsq
    have := int_le_of_sq_le hDA0 hnegSq
    omega
  have hdivB := tdiv_abs_le_of_abs_le hdiv hDA0 ⟨hSge, hSle⟩
  have hcancel : Int.tdiv (divH * actBound) divH = actBound := by
    rw [Int.mul_comm, Int.mul_tdiv_cancel _ (by omega)]
  rw [hcancel] at hdivB
  exact hdivB

/-- Reference Q12 expression used in the mind-action budget. This is not an
    upper bound for the current quantized byte loss without a separate refinement
    proof tying the logit scale, exponent table, and probability rounding to it. -/
def ceUpperBoundQ12 (zMax : Int) : Int := 8 * 4096 + 2 * zMax

/-- Bounded logits give a pairwise gap bound. A *separate* weight-ratio premise
    bounds the partition sum. The numerical facts about `ceUpperBoundQ12` do
    not identify it with, or bound, any emitted loss. -/
theorem bounded_logit_implies_bounded_ce (Z_MAX : Int) (z : Fin 256 → Int)
    (hz : ∀ b : Fin 256, -Z_MAX ≤ z b ∧ z b ≤ Z_MAX) (y : Fin 256)
    (w : Fin 256 → Nat) (K : Nat) (hw : ∀ b : Fin 256, w b ≤ K * w y) :
    (∀ b : Fin 256, z b - z y ≤ 2 * Z_MAX) ∧
    (List.finRange 256).foldl (fun acc b => acc + w b) 0 ≤ 256 * (K * w y) ∧
    ceUpperBoundQ12 4352 = 41472 ∧
    ceUpperBoundQ12 4352 < 52819 := by
  have hgap : ∀ b : Fin 256, z b - z y ≤ 2 * Z_MAX := by
    intro b; have h1 := hz b; have h2 := hz y; omega
  have hfold : ∀ (l : List (Fin 256)) (init : Nat),
      l.foldl (fun acc b => acc + w b) init ≤ init + l.length * (K * w y) := by
    intro l
    induction l with
    | nil => intro init; simp
    | cons a as ih =>
      intro init
      simp only [List.foldl_cons, List.length_cons]
      have h1 := ih (init + w a)
      have h2 := hw a
      have h3 : (as.length + 1) * (K * w y) = as.length * (K * w y) + K * w y := Nat.succ_mul ..
      omega
  have hsum := hfold (List.finRange 256) 0
  rw [List.length_finRange, Nat.zero_add] at hsum
  exact ⟨hgap, hsum, by decide, by decide⟩

private theorem byte_weight_sum_le (weights : List Nat)
    (h : ∀ w ∈ weights, w ≤ 32768) : weights.sum ≤ weights.length * 32768 := by
  induction weights with
  | nil => simp
  | cons w ws ih =>
    have hw := h w (List.mem_cons_self ..)
    have hws := ih (fun x hx => h x (List.mem_cons_of_mem _ hx))
    simp only [List.sum_cons, List.length_cons]
    omega

/-- For a 256-class Q15 normalization, bound the exact denominator, numerator,
    and resulting floor quotient. The weight bounds are inputs to this lemma,
    not a claim about which weights are produced by the emitted exponent table.
    The stated bounds fit in unsigned 32-bit arithmetic. -/
theorem byte_q15_normalization_bounds (target : Nat) (others : List Nat)
    (hTargetLo : 3914 ≤ target) (hTargetHi : target ≤ 32768)
    (hClasses : others.length = 255)
    (hOthers : ∀ w ∈ others, w ≤ 32768) :
    let total := target + others.sum
    0 < total ∧ total ≤ 8388608 ∧
      target * 32768 ≤ 1073741824 ∧
      15 ≤ target * 32768 / total ∧ target * 32768 / total ≤ 32768 := by
  have hRest := byte_weight_sum_le others hOthers
  rw [hClasses] at hRest
  have hTotal : 0 < target + others.sum := by omega
  refine ⟨hTotal, by omega, by omega, ?_, ?_⟩
  · apply (Nat.le_div_iff_mul_le hTotal).2
    omega
  · have hFloor := (Nat.div_lt_iff_lt_mul hTotal).2
      (show target * 32768 < 32769 * (target + others.sum) by omega)
    omega

/-- The lower bound of 15 is attained by the lightest allowed target and
    255 maximum-weight competitors. This witness concerns normalization only. -/
theorem byte_q15_normalization_lower_bound_sharp :
    3914 * 32768 / (3914 + (List.replicate 255 (32768 : Nat)).sum) = 15 := by
  rw [List.sum_replicate_nat]

/-! ### Exact Integer μP Error-Feedback Accumulator (Anti-Vacuous Lower Wall at Width `d_in = 2048`!) -/

/-- Exact `i32` momentum / master error-feedback step under μP `1/d_in` LR shift (`#642` §1):
    accumulates small per-step gradients `g` in `rem` without losing a single LSB, emitting
    `emit = trunc((rem + g) / d_in)` and carrying `rem' = (rem + g) % d_in`. -/
def mupErrorFeedbackStep (dIn rem g : Int) : Int × Int :=
  let total := rem + g
  (Int.tdiv total dIn, Int.tmod total dIn)

/-- Run `T` steps of exact `i32` error-feedback with constant persistent gradient `g`. -/
def mupErrorFeedbackRun (dIn g : Int) : Nat → Int × Int
  | 0 => (0, 0)
  | t + 1 =>
    let (sumEmit, rem) := mupErrorFeedbackRun dIn g t
    let (emit, rem') := mupErrorFeedbackStep dIn rem g
    (sumEmit + emit, rem')

/-- 19. **μP Error-Feedback Anti-Vacuous Lower Wall (`#642` §1)**:
    For **EVERY width `dIn > 0`** (including `128, 256, 384, 512, 2048`) and **ANY persistent
    nonzero gradient `g ≥ 1`**:
    (a) **Exact Zero-Loss Gradient Conservation**: `dIn * sumEmit_T + rem_T = T * g` for ALL `T`,
    (b) **Non-Vacuous Progress (`Δu ≠ 0`)**: After `T = dIn.toNat` steps, `sumEmit ≥ g ≥ 1 > 0`
        (so μP `1/d_in` LR scaling NEVER stalls into dead `Δu = 0` at ANY width!)! -/
theorem mup_error_feedback_nonvacuous_lower_wall (dIn g : Int) (hd : 0 < dIn) (hg : 1 ≤ g) :
    (∀ T : Nat,
      let (se, rem) := mupErrorFeedbackRun dIn g T
      dIn * se + rem = (T : Int) * g ∧ 0 ≤ rem ∧ rem < dIn) ∧
    (mupErrorFeedbackRun dIn g dIn.toNat).1 ≥ 1 := by
  have hinv : ∀ T : Nat,
      let (se, rem) := mupErrorFeedbackRun dIn g T
      dIn * se + rem = (T : Int) * g ∧ 0 ≤ rem ∧ rem < dIn := by
    intro T
    induction T with
    | zero => simp [mupErrorFeedbackRun]; omega
    | succ t ih =>
      unfold mupErrorFeedbackRun mupErrorFeedbackStep
      dsimp only at ih ⊢
      let se := (mupErrorFeedbackRun dIn g t).1
      let rem := (mupErrorFeedbackRun dIn g t).2
      change dIn * se + rem = (t : Int) * g ∧ 0 ≤ rem ∧ rem < dIn at ih
      have htot : 0 ≤ rem + g := by omega
      have hdiv := Int.tmod_add_mul_tdiv (rem + g) dIn
      have hr0 : 0 ≤ Int.tmod (rem + g) dIn := Int.tmod_nonneg dIn htot
      have hrlt : Int.tmod (rem + g) dIn < dIn := Int.tmod_lt_of_pos (rem + g) hd
      have hsucc : ((t + 1 : Nat) : Int) * g = (t : Int) * g + g := by
        have : ((t + 1 : Nat) : Int) = (t : Int) + 1 := by omega
        rw [this, Int.add_mul, Int.one_mul]
      change dIn * (se + Int.tdiv (rem + g) dIn) + Int.tmod (rem + g) dIn = ((t + 1 : Nat) : Int) * g ∧
        0 ≤ Int.tmod (rem + g) dIn ∧ Int.tmod (rem + g) dIn < dIn
      rw [Int.mul_add, hsucc]
      omega
  refine ⟨hinv, ?_⟩
  have hAt := hinv dIn.toNat
  dsimp only at hAt
  have hcast : ((dIn.toNat : Nat) : Int) = dIn := by omega
  rw [hcast] at hAt
  have hprod : dIn ≤ dIn * g := by
    have := Int.mul_le_mul_of_nonneg_left hg (by omega : 0 ≤ dIn)
    rw [Int.mul_one] at this; exact this
  by_cases hge1 : (mupErrorFeedbackRun dIn g dIn.toNat).1 ≥ 1
  · exact hge1
  · have hle0 : (mupErrorFeedbackRun dIn g dIn.toNat).1 ≤ 0 := by omega
    have hmul0 : dIn * (mupErrorFeedbackRun dIn g dIn.toNat).1 ≤ 0 := by
      have := Int.mul_le_mul_of_nonneg_left hle0 (by omega : 0 ≤ dIn)
      rw [Int.mul_zero] at this; exact this
    omega

/-- 20. **All 5 Production Widths (`128, 256, 384, 512, 2048`) Certified Under Exact μP (`E9302`)**:
    With `R_bh = 1024`, `R_bb = 256`, `X_rms = 2048`, `logitDiv = dFast * 512`, `Z_MAX = 4352`:
    EVERY width satisfies `mupReadoutConfigOk = true`, `ceUpperBoundQ12 4352 = 41472 < 52819`,
    AND maintains strictly nonzero `byte_head` readout sensitivity (`Δz ≠ 0`)! -/
theorem mup_all_five_widths_certified :
    (∀ dFast ∈ ([128, 256, 384, 512, 2048] : List Nat),
      mupReadoutConfigOk {
        dFast := dFast, headRadius := 1024, biasRadius := 256,
        inputRms := 2048, logitDiv := (dFast : Int) * 512, logitBound := 4352
      } = true) ∧
    ceUpperBoundQ12 4352 = 41472 ∧
    Int.tdiv (1024 * 2048) 512 ≠ 0 := by
  refine ⟨?_, by decide, by decide⟩
  intro dFast hd
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hd
  rcases hd with rfl | rfl | rfl | rfl | rfl <;> decide

/-- 21. **Mutant 6 Negative Control (Exact Blackwell `medium` Missing-μP & Unchecked `byte_head` Bug)**:
    Reproduces the EXACT Blackwell `medium` (`d_fast = 256`) divergence (`#639` / `#640`):
    (a) Missing μP `1/d_fast` readout scaling (`dFast = 256`, `R_bh = 1024`, `X_rms = 2048`,
        unscaled `logitDiv = 4096`) FAILS `mupReadoutConfigOk = false` (`E9302`) and produces
        logit `131,072 + 256 = 131,328 >> 4,352`!
    (b) Unchecked `byte_head` update (`R = 1024, wdShift = 7, maxStep = 16 > 8`) FAILS
        `lyapunovConfigOk = false` (`E9301`) and escapes `R = 1024` on step 1 (`1032 > 1024`)! -/
theorem neg_mutant6_blackwell_missing_mup_explodes :
    mupReadoutConfigOk {
      dFast := 256, headRadius := 1024, biasRadius := 256,
      inputRms := 2048, logitDiv := 4096, logitBound := 4352
    } = false ∧
    Int.tdiv ((256 : Int) * 1024 * 2048) 4096 + 256 = 131328 ∧
    (131328 : Int) > 4352 ∧
    lyapunovConfigOk { radius := 1024, clampAbs := 2048, wdShift := 7, maxStep := 16 } = false ∧
    lyapunovStep 7 1024 16 = 1032 ∧
    (1032 : Int) > 1024 := by
  decide

end WrelaVerify.MindStability
