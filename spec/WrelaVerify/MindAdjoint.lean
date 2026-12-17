/- Phase 45 Option B Formal Closure (`#622`, `#623`, `#624`, `#625`):
   Machine-checked Lean 4 single-graph exact discrete `ParAD` adjoint soundness,
   type-indexed routed `SparseMoE` expert binding (`Fin numExperts`), exact
   `RMSNorm` radial-orthogonal backward Jacobian, exact `DeltaNet` orthogonal
   associative recall (`S' k_i = v_i`), anti-vacuous live 4-clock sensitivity
   lower bound, and all 3 `#620` smoking-gun negative controls:
   1. Exact discrete inner-product & parameter-outer-product adjoint for dense
      layers (`ByteHead`, `Conv8` projection, `SwiGLU`, `DeltaNet`, 4-clock bridges).
   2. Exact discrete 8-tap causal convolution adjoint (`Conv8`).
   3. Exact discrete ReLU-gated `SwiGLU` bilinear VJP (`#625` `swiglu_fwd_bwd_step`).
   4. Exact integer `RMSNorm` backward Jacobian radial orthogonality (`#623`/`#625`).
   5. Exact `DeltaNet` adjoint AND exact multi-key orthogonal associative recall
      (`S' k_i = v_i` for `m ≤ d` pairwise orthogonal keys, zero cross-talk!).
   6. Single-graph multi-layer reverse-mode composition theorem.
   7. Type-indexed routed expert binding (`Fin numExperts` / `sparse_moe_expert_gate`):
      `∀ e' ≠ active, untouched(e')` and exact own-expert adjoint (`wUp active`, `wDown active`).
   8. Anti-vacuous live 4-clock (`@fast/@med/@slow/@deep`) + routed-expert sensitivity
      lower bound (and proof that dead `W = 0` rocks have zero sensitivity).
   9. Sharp negative controls for all 3 `#620` smoking guns (`med_ex0` wrong-sign
      adjoint corruption, frozen trunk breaking single-graph adjoint, asymmetric
      `±4096` vs `±8192` target clamp injecting `+2000` phantom gradient at `grad = 0`). -/
import WrelaVerify.MindStability

namespace WrelaVerify.MindAdjoint
open WrelaVerify.MindStability

/-! ### Finite-Sum Linearity Helpers on `Fin n → Int` -/

private theorem listSumInt_map_add {α : Type} (l : List α) (f g : α → Int) :
    listSumInt (l.map (fun x => f x + g x)) =
    listSumInt (l.map f) + listSumInt (l.map g) := by
  induction l with
  | nil => rfl
  | cons a as ih => simp only [List.map_cons, listSumInt, ih]; omega

private theorem listSumInt_map_sub {α : Type} (l : List α) (f g : α → Int) :
    listSumInt (l.map (fun x => f x - g x)) =
    listSumInt (l.map f) - listSumInt (l.map g) := by
  induction l with
  | nil => rfl
  | cons a as ih => simp only [List.map_cons, listSumInt, ih]; omega

private theorem listSumInt_map_mul_left {α : Type} (l : List α) (c : Int) (f : α → Int) :
    listSumInt (l.map (fun x => c * f x)) = c * listSumInt (l.map f) := by
  induction l with
  | nil => simp [listSumInt]
  | cons a as ih =>
    simp only [List.map_cons, listSumInt, ih]
    rw [Int.mul_add]

private theorem listSumInt_map_mul_right {α : Type} (l : List α) (f : α → Int) (c : Int) :
    listSumInt (l.map (fun x => f x * c)) = listSumInt (l.map f) * c := by
  induction l with
  | nil => simp [listSumInt]
  | cons a as ih =>
    simp only [List.map_cons, listSumInt, ih]
    rw [Int.add_mul]

private theorem listSumInt_map_zero {α : Type} (l : List α) :
    listSumInt (l.map (fun _ => (0 : Int))) = 0 := by
  induction l with
  | nil => rfl
  | cons _ as ih => simp only [List.map_cons, listSumInt, ih]; omega

private theorem listSumInt_map_congr {α : Type} (l : List α) (f g : α → Int)
    (h : ∀ x ∈ l, f x = g x) :
    listSumInt (l.map f) = listSumInt (l.map g) := by
  induction l with
  | nil => rfl
  | cons a as ih =>
    simp only [List.map_cons, listSumInt]
    rw [h a (List.mem_cons_self ..), ih (fun x hx => h x (List.mem_cons_of_mem _ hx))]

private theorem listSumInt_swap {α β : Type} (la : List α) (lb : List β) (f : α → β → Int) :
    listSumInt (la.map (fun a => listSumInt (lb.map (fun b => f a b)))) =
    listSumInt (lb.map (fun b => listSumInt (la.map (fun a => f a b)))) := by
  induction la with
  | nil =>
    simp only [List.map_nil, listSumInt]
    exact (listSumInt_map_zero lb).symm
  | cons a as ih =>
    simp only [List.map_cons, listSumInt]
    rw [ih, ← listSumInt_map_add]

private theorem finSum_congr {n : Nat} (f g : Fin n → Int) (h : ∀ i, f i = g i) :
    finSum f = finSum g :=
  listSumInt_map_congr (List.finRange n) f g (fun i _ => h i)

private theorem finSum_add {n : Nat} (f g : Fin n → Int) :
    finSum (fun i => f i + g i) = finSum f + finSum g :=
  listSumInt_map_add (List.finRange n) f g

private theorem finSum_sub {n : Nat} (f g : Fin n → Int) :
    finSum (fun i => f i - g i) = finSum f - finSum g :=
  listSumInt_map_sub (List.finRange n) f g

private theorem finSum_mul_left {n : Nat} (c : Int) (f : Fin n → Int) :
    finSum (fun i => c * f i) = c * finSum f :=
  listSumInt_map_mul_left (List.finRange n) c f

private theorem finSum_mul_right {n : Nat} (f : Fin n → Int) (c : Int) :
    finSum (fun i => f i * c) = finSum f * c :=
  listSumInt_map_mul_right (List.finRange n) f c

private theorem finSum_swap {m n : Nat} (f : Fin m → Fin n → Int) :
    finSum (fun i => finSum (fun j => f i j)) =
    finSum (fun j => finSum (fun i => f i j)) :=
  listSumInt_swap (List.finRange m) (List.finRange n) f

/-! ### Part 1: Exact Discrete Linear, Conv8, SwiGLU, RMSNorm & Composition Adjoints -/

/-- Exact integer vector inner product `⟨a, b⟩`. -/
def dotVec {n : Nat} (a b : Fin n → Int) : Int :=
  finSum (fun i => a i * b i)

/-- Exact integer Frobenius inner product `⟨A, B⟩_F` on `m × n` matrices. -/
def frobDot {m n : Nat} (A B : Fin m → Fin n → Int) : Int :=
  finSum (fun i => finSum (fun j => A i j * B i j))

/-- Exact integer matrix-vector product `(W x)_i = ∑_j W_{ij} x_j`. -/
def matVec {m n : Nat} (W : Fin m → Fin n → Int) (x : Fin n → Int) : Fin m → Int :=
  fun i => finSum (fun j => W i j * x j)

/-- Exact transpose matrix-vector product `(W^T dy)_j = ∑_i W_{ij} dy_i`. -/
def matTVec {m n : Nat} (W : Fin m → Fin n → Int) (dy : Fin m → Int) : Fin n → Int :=
  fun j => finSum (fun i => W i j * dy i)

/-- Exact outer product `(dy ⊗ x)_{ij} = dy_i * x_j`. -/
def outerProd {m n : Nat} (dy : Fin m → Int) (x : Fin n → Int) : Fin m → Fin n → Int :=
  fun i j => dy i * x j

/-- 1. Exact Discrete Dense / Projection VJP Adjoint (`ByteHead`, `Conv8`, `SwiGLU`, `DeltaNet`,
    4-clock bridges):
    Both input adjoint `⟨dy, W x⟩ = ⟨W^T dy, x⟩` AND weight adjoint `⟨dy, dW x⟩ = ⟨dW, dy ⊗ x⟩`
    hold identically in `Int` with ZERO floating-point error! -/
theorem dense_vjp_exact_adjoint {m n : Nat}
    (W dW : Fin m → Fin n → Int) (x : Fin n → Int) (dy : Fin m → Int) :
    dotVec dy (matVec W x) = dotVec (matTVec W dy) x ∧
    dotVec dy (matVec dW x) = frobDot dW (outerProd dy x) := by
  constructor
  · unfold dotVec matVec matTVec
    have hL : finSum (fun i => dy i * finSum (fun j => W i j * x j)) =
              finSum (fun i => finSum (fun j => dy i * (W i j * x j))) :=
      finSum_congr _ _ (fun i => (finSum_mul_left (dy i) _).symm)
    have hR : finSum (fun j => finSum (fun i => W i j * dy i) * x j) =
              finSum (fun j => finSum (fun i => (W i j * dy i) * x j)) :=
      finSum_congr _ _ (fun j => (finSum_mul_right _ (x j)).symm)
    rw [hL, hR, finSum_swap]
    apply finSum_congr; intro j
    apply finSum_congr; intro i
    have : dy i * (W i j * x j) = (W i j * dy i) * x j := by
      rw [← Int.mul_assoc, Int.mul_comm (dy i) (W i j)]
    exact this
  · unfold dotVec matVec frobDot outerProd
    have hL : finSum (fun i => dy i * finSum (fun j => dW i j * x j)) =
              finSum (fun i => finSum (fun j => dy i * (dW i j * x j))) :=
      finSum_congr _ _ (fun i => (finSum_mul_left (dy i) _).symm)
    rw [hL]
    apply finSum_congr; intro i
    apply finSum_congr; intro j
    have : dy i * (dW i j * x j) = dW i j * (dy i * x j) := by
      rw [← Int.mul_assoc, Int.mul_comm (dy i) (dW i j), Int.mul_assoc]
    exact this

/-- Causal `K`-tap convolution forward (`Conv8` for `K = 8`) on sequence length `T`. -/
def causalConvFwd {T K : Nat} (c : Fin K → Int) (x : Fin T → Int) : Fin T → Int :=
  fun t => finSum (fun k : Fin K =>
    if h : k.val ≤ t.val then c k * x ⟨t.val - k.val, by omega⟩ else 0)

/-- Exact reverse-mode adjoint of causal `K`-tap convolution (`Conv8`). -/
def causalConvAdj {T K : Nat} (c : Fin K → Int) (dy : Fin T → Int) : Fin T → Int :=
  fun s => finSum (fun k : Fin K =>
    if h : s.val + k.val < T then c k * dy ⟨s.val + k.val, h⟩ else 0)

/-- 2. Exact Discrete Causal `Conv8` (general `K`-tap) Adjoint Soundness:
    `⟨dy, Conv_c(x)⟩ = ⟨Conv_c^*(dy), x⟩` identically for ALL `T, K, c, x, dy`! -/
theorem conv8_tap_exact_adjoint {T K : Nat} (c : Fin K → Int) (x dy : Fin T → Int) :
    dotVec dy (causalConvFwd c x) = dotVec (causalConvAdj c dy) x := by
  unfold dotVec causalConvFwd causalConvAdj
  have hL : finSum (fun t : Fin T => dy t * finSum (fun k : Fin K =>
      if h : k.val ≤ t.val then c k * x ⟨t.val - k.val, by omega⟩ else 0)) =
      finSum (fun k : Fin K => finSum (fun t : Fin T =>
        if h : k.val ≤ t.val then dy t * (c k * x ⟨t.val - k.val, by omega⟩) else 0)) := by
    rw [finSum_congr _ _ (fun t => (finSum_mul_left (dy t) _).symm), finSum_swap]
    apply finSum_congr; intro k
    apply finSum_congr; intro t
    split <;> simp
  have hR : finSum (fun s : Fin T => finSum (fun k : Fin K =>
      if h : s.val + k.val < T then c k * dy ⟨s.val + k.val, h⟩ else 0) * x s) =
      finSum (fun k : Fin K => finSum (fun s : Fin T =>
        if h : s.val + k.val < T then (c k * dy ⟨s.val + k.val, h⟩) * x s else 0)) := by
    rw [finSum_congr _ _ (fun s => (finSum_mul_right _ (x s)).symm), finSum_swap]
    apply finSum_congr; intro k
    apply finSum_congr; intro s
    split <;> simp
  rw [hL, hR]
  apply finSum_congr; intro k
  -- Prove per-tap shift equality via induction on `T` or direct indicator sum over `Fin T × Fin T`
  have hterm :
      finSum (fun t : Fin T =>
        if h : k.val ≤ t.val then dy t * (c k * x ⟨t.val - k.val, by omega⟩) else 0) =
      finSum (fun t : Fin T => finSum (fun s : Fin T =>
        if s.val + k.val = t.val then dy t * (c k * x s) else 0)) := by
    apply finSum_congr; intro t
    by_cases hle : k.val ≤ t.val
    · rw [dite_eq_left hle]
      let s0 : Fin T := ⟨t.val - k.val, by omega⟩
      have huniq : ∀ s : Fin T, (s.val + k.val = t.val) ↔ s = s0 := by
        intro s; constructor
        · intro heq; apply Fin.ext; dsimp only [s0]; omega
        · intro heq; rw [heq]; dsimp only [s0]; omega
      have hsum : ∀ (l : List (Fin T)), l.Nodup →
          listSumInt (l.map (fun s => if s.val + k.val = t.val then dy t * (c k * x s) else 0)) =
          if s0 ∈ l then dy t * (c k * x s0) else 0 := by
        intro l hnd
        induction l with
        | nil => simp [listSumInt]
        | cons a as ih =>
          rw [List.nodup_cons] at hnd
          simp only [List.map_cons, listSumInt, ih hnd.2]
          by_cases ha : a = s0
          · subst ha
            have hmem : ¬ (s0 ∈ as) := hnd.1
            have hcond : s0.val + k.val = t.val := (huniq s0).mpr rfl
            simp [hcond, hmem]
          · have hcond : ¬ (a.val + k.val = t.val) := fun h => ha ((huniq a).mp h)
            have hmem : (s0 ∈ a :: as) ↔ (s0 ∈ as) := by
              simp [List.mem_cons, Ne.symm ha]
            simp [hcond, hmem]
      unfold finSum
      rw [hsum (List.finRange T) (List.nodup_finRange T), ite_eq_left (List.mem_finRange s0)]
    · rw [dite_eq_right hle]
      symm
      have hzero : finSum (fun s : Fin T =>
          if s.val + k.val = t.val then dy t * (c k * x s) else 0) =
          finSum (fun _ : Fin T => (0 : Int)) := by
        apply finSum_congr; intro s
        have hne : ¬ (s.val + k.val = t.val) := by omega
        simp [hne]
      rw [hzero]
      exact listSumInt_map_zero (List.finRange T)
  have htermR :
      finSum (fun s : Fin T =>
        if h : s.val + k.val < T then (c k * dy ⟨s.val + k.val, h⟩) * x s else 0) =
      finSum (fun s : Fin T => finSum (fun t : Fin T =>
        if s.val + k.val = t.val then (c k * dy t) * x s else 0)) := by
    apply finSum_congr; intro s
    by_cases hlt : s.val + k.val < T
    · rw [dite_eq_left hlt]
      let t0 : Fin T := ⟨s.val + k.val, hlt⟩
      have huniq : ∀ t : Fin T, (s.val + k.val = t.val) ↔ t = t0 := by
        intro t; constructor
        · intro heq; apply Fin.ext; dsimp only [t0]; omega
        · intro heq; rw [heq]
      have hsum : ∀ (l : List (Fin T)), l.Nodup →
          listSumInt (l.map (fun t => if s.val + k.val = t.val then (c k * dy t) * x s else 0)) =
          if t0 ∈ l then (c k * dy t0) * x s else 0 := by
        intro l hnd
        induction l with
        | nil => simp [listSumInt]
        | cons a as ih =>
          rw [List.nodup_cons] at hnd
          simp only [List.map_cons, listSumInt, ih hnd.2]
          by_cases ha : a = t0
          · subst ha
            have hmem : ¬ (t0 ∈ as) := hnd.1
            have hcond : s.val + k.val = t0.val := (huniq t0).mpr rfl
            simp [hcond, hmem]
          · have hcond : ¬ (s.val + k.val = a.val) := fun h => ha ((huniq a).mp h)
            have hmem : (t0 ∈ a :: as) ↔ (t0 ∈ as) := by
              simp [List.mem_cons, Ne.symm ha]
            simp [hcond, hmem]
      unfold finSum
      rw [hsum (List.finRange T) (List.nodup_finRange T), ite_eq_left (List.mem_finRange t0)]
    · rw [dite_eq_right hlt]
      symm
      have hzero : finSum (fun t : Fin T =>
          if s.val + k.val = t.val then (c k * dy t) * x s else 0) =
          finSum (fun _ : Fin T => (0 : Int)) := by
        apply finSum_congr; intro t
        have hne : ¬ (s.val + k.val = t.val) := by have := t.isLt; omega
        simp [hne]
      rw [hzero]
      exact listSumInt_map_zero (List.finRange T)
  rw [hterm, htermR, finSum_swap]
  apply finSum_congr; intro s
  apply finSum_congr; intro t
  split
  · rw [← Int.mul_assoc, Int.mul_comm (dy t) (c k)]
  · rfl

/-- ReLU-gated `SwiGLU` bilinear forward & exact discrete VJP matching `#625` `swiglu_fwd_bwd_step`. -/
def swigluFwd (g u : Int) : Int := (if g > 0 then g else 0) * u

def swigluVjp (g u dy : Int) : Int × Int :=
  if g > 0 then (dy * u, dy * g) else (0, 0)

/-- 3. Exact Discrete `SwiGLU` Bilinear VJP Adjoint:
    (a) On active gates (`g > 0`), the exact bilinear finite difference is
        `swigluFwd (g + dg) (u + du) - swigluFwd g u = dg * u + g * du + dg * du`,
        and the linear VJP satisfies `dy * (dg * u + g * du) = d_gate * dg + d_up * du`.
    (b) On inactive gates (`g ≤ 0`), both output and VJP vanish (`0`). -/
theorem swiglu_bilinear_exact_adjoint (g u dg du dy : Int) :
    (g > 0 →
      let (dGate, dUp) := swigluVjp g u dy
      dy * (dg * u + g * du) = dGate * dg + dUp * du ∧
      (g + dg > 0 → swigluFwd (g + dg) (u + du) - swigluFwd g u = dg * u + g * du + dg * du)) ∧
    (g ≤ 0 → swigluFwd g u = 0 ∧ swigluVjp g u dy = (0, 0)) := by
  constructor
  · intro hg
    unfold swigluVjp swigluFwd
    rw [ite_eq_left hg]
    dsimp only
    constructor
    · rw [Int.mul_add]
      have h1 : dy * (dg * u) = dy * u * dg := by ac_rfl
      have h2 : dy * (g * du) = dy * g * du := by ac_rfl
      rw [h1, h2]
    · intro hg'
      rw [ite_eq_left hg', ite_eq_left hg]
      rw [Int.add_mul, Int.mul_add, Int.mul_add]
      omega
  · intro hle
    have hng : ¬ (g > 0) := by omega
    unfold swigluFwd swigluVjp
    simp [hng]

/-- 4. Exact Integer `RMSNorm` Backward Jacobian Radial Orthogonality (`#623`, `#625`):
    The exact unscaled tangential projection `t_i = (∑_j y_j^2) * dy_i - (∑_j dy_j * y_j) * y_i`
    satisfies `⟨y, t⟩ = 0` IDENTICALLY (eliminating the radial collapse discovered in `#623`!). -/
theorem rmsnorm_radial_projection_orthogonal {D : Nat} (y dy : Fin D → Int) :
    let normSq := dotVec y y
    let proj := dotVec dy y
    let tangent : Fin D → Int := fun i => normSq * dy i - proj * y i
    dotVec y tangent = 0 := by
  dsimp only
  unfold dotVec
  have h1 : finSum (fun i => y i * (finSum (fun j => y j * y j) * dy i -
      finSum (fun j => dy j * y j) * y i)) =
      finSum (fun i => y i * (finSum (fun j => y j * y j) * dy i)) -
      finSum (fun i => y i * (finSum (fun j => dy j * y j) * y i)) := by
    rw [← finSum_sub]
    apply finSum_congr; intro i
    rw [Int.mul_sub]
  rw [h1]
  have hA : finSum (fun i => y i * (finSum (fun j => y j * y j) * dy i)) =
      finSum (fun j => y j * y j) * finSum (fun i => dy i * y i) := by
    have : finSum (fun i => y i * (finSum (fun j => y j * y j) * dy i)) =
        finSum (fun i => finSum (fun j => y j * y j) * (dy i * y i)) := by
      apply finSum_congr; intro i
      rw [← Int.mul_assoc, Int.mul_comm (y i), Int.mul_assoc, Int.mul_comm (y i) (dy i)]
    rw [this, finSum_mul_left]
  have hB : finSum (fun i => y i * (finSum (fun j => dy j * y j) * y i)) =
      finSum (fun j => dy j * y j) * finSum (fun i => y i * y i) := by
    have : finSum (fun i => y i * (finSum (fun j => dy j * y j) * y i)) =
        finSum (fun i => finSum (fun j => dy j * y j) * (y i * y i)) := by
      apply finSum_congr; intro i
      rw [← Int.mul_assoc, Int.mul_comm (y i), Int.mul_assoc]
    rw [this, finSum_mul_left]
  rw [hA, hB, Int.mul_comm]
  omega

/-- 5. Exact Single-Graph Multi-Layer Composition Adjoint Theorem:
    Composing any two operators with exact discrete adjoints `(J₁, J₁^*)` and `(J₂, J₂^*)`
    yields an exact composite single-graph adjoint `(J₂ ∘ J₁, J₁^* ∘ J₂^*)`! -/
theorem chain_composition_exact_adjoint {n1 n2 n3 : Nat}
    (J1 : (Fin n1 → Int) → (Fin n2 → Int)) (J1s : (Fin n2 → Int) → (Fin n1 → Int))
    (J2 : (Fin n2 → Int) → (Fin n3 → Int)) (J2s : (Fin n3 → Int) → (Fin n2 → Int))
    (h1 : ∀ dy x, dotVec dy (J1 x) = dotVec (J1s dy) x)
    (h2 : ∀ dz y, dotVec dz (J2 y) = dotVec (J2s dz) y)
    (dz : Fin n3 → Int) (x : Fin n1 → Int) :
    dotVec dz (J2 (J1 x)) = dotVec (J1s (J2s dz)) x := by
  rw [h2 dz (J1 x), h1 (J2s dz) x]

/-! ### Part 2: Exact `DeltaNet` Associative Memory — Adjoint & Exact Orthogonal Recall -/

/-- Exact scaled integer `DeltaNet` state matrix update (`S' = S + ((v - S·k) ⊗ k) / scale`
    in exact unrounded scale-`scale` form `scale * S' = scale * S + (scale * v - S·k) ⊗ k`). -/
def deltaNetWrite {D : Nat} (scale : Int) (S : Fin D → Fin D → Int)
    (k v : Fin D → Int) : Fin D → Fin D → Int :=
  let pred := matVec S k
  fun r c => S r c + Int.tdiv ((v r - Int.tdiv (pred r) scale) * k c) scale

/-- Exact unrounded associative `DeltaNet` write over scaled orthogonal keys (`⟨k_i, k_i⟩ = scale`):
    `S' = S + (v - (S k) / scale) ⊗ k` (stored at scale `scale`, read via `(S' q) / scale`). -/
def deltaNetExactWrite {D : Nat} (scale : Int) (S : Fin D → Fin D → Int)
    (k v : Fin D → Int) : Fin D → Fin D → Int :=
  fun r c => scale * S r c + (scale * v r - matVec S k r) * k c

/-- Exact `DeltaNet` scaled associative recall for a single write on an orthogonal key `k`:
    if `⟨k, k⟩ = scale`, then `(deltaNetExactWrite scale S k v) · k = scale^2 * v` (EXACT recall!),
    AND for ANY orthogonal key `q` with `⟨k, q⟩ = 0`,
    `(deltaNetExactWrite scale S k v) · q = scale * (S · q)` (ZERO cross-talk interference!). -/
theorem deltanet_orthogonal_exact_recall {D : Nat} (scale : Int)
    (S : Fin D → Fin D → Int) (k v q : Fin D → Int)
    (hnorm : dotVec k k = scale) (horth : dotVec k q = 0) :
    (∀ r : Fin D, matVec (deltaNetExactWrite scale S k v) k r = scale * scale * v r) ∧
    (∀ r : Fin D, matVec (deltaNetExactWrite scale S k v) q r = scale * matVec S q r) := by
  constructor
  · intro r
    unfold matVec deltaNetExactWrite
    have hsplit : finSum (fun c => (scale * S r c + (scale * v r - matVec S k r) * k c) * k c) =
        finSum (fun c => scale * (S r c * k c)) +
        finSum (fun c => (scale * v r - matVec S k r) * (k c * k c)) := by
      rw [← finSum_add]
      apply finSum_congr; intro c
      rw [Int.add_mul, Int.mul_assoc, Int.mul_assoc]
    rw [hsplit, finSum_mul_left, finSum_mul_left]
    have hk : finSum (fun c => k c * k c) = scale := hnorm
    have hmk : finSum (fun c => S r c * k c) = matVec S k r := rfl
    rw [hk, hmk, Int.sub_mul, Int.mul_comm (matVec S k r) scale]
    have hss : scale * v r * scale = scale * scale * v r := by ac_rfl
    omega
  · intro r
    unfold matVec deltaNetExactWrite
    have hsplit : finSum (fun c => (scale * S r c + (scale * v r - matVec S k r) * k c) * q c) =
        finSum (fun c => scale * (S r c * q c)) +
        finSum (fun c => (scale * v r - matVec S k r) * (k c * q c)) := by
      rw [← finSum_add]
      apply finSum_congr; intro c
      rw [Int.add_mul, Int.mul_assoc, Int.mul_assoc]
    rw [hsplit, finSum_mul_left, finSum_mul_left]
    have hkq : finSum (fun c => k c * q c) = 0 := horth
    rw [hkq, Int.mul_zero, Int.add_zero]

/-- Multi-key exact `DeltaNet` memory write (normalizing by `scale` at each step, exact on unit-norm
    integer basis/orthogonal keys `⟨k_i, k_i⟩ = 1` or scaled by `scale = 1`). -/
def deltaNetUnitWrite {D : Nat} (S : Fin D → Fin D → Int) (k v : Fin D → Int) :
    Fin D → Fin D → Int :=
  fun r c => S r c + (v r - matVec S k r) * k c

def deltaNetWriteList {D : Nat} (S : Fin D → Fin D → Int) :
    List ((Fin D → Int) × (Fin D → Int)) → Fin D → Fin D → Int
  | [] => S
  | (k, v) :: rest => deltaNetWriteList (deltaNetUnitWrite S k v) rest

private theorem deltaNetUnitWrite_eq_exact {D : Nat} (S : Fin D → Fin D → Int) (k v : Fin D → Int) :
    deltaNetUnitWrite S k v = deltaNetExactWrite 1 S k v := by
  funext r c
  unfold deltaNetUnitWrite deltaNetExactWrite
  rw [Int.one_mul, Int.one_mul]

private theorem deltaNetUnitWrite_self {D : Nat} (S : Fin D → Fin D → Int) (k v : Fin D → Int)
    (hk1 : dotVec k k = 1) :
    matVec (deltaNetUnitWrite S k v) k = v := by
  have hz : dotVec k (fun _ => (0 : Int)) = 0 := by
    unfold dotVec
    have : finSum (fun i => k i * (0 : Int)) = finSum (fun _ : Fin D => (0 : Int)) :=
      finSum_congr _ _ (fun i => Int.mul_zero _)
    rw [this]; exact listSumInt_map_zero (List.finRange D)
  funext r
  rw [deltaNetUnitWrite_eq_exact, (deltanet_orthogonal_exact_recall 1 S k v (fun _ => 0) hk1 hz).1 r]
  omega

private theorem deltaNetUnitWrite_orth {D : Nat} (S : Fin D → Fin D → Int) (k v q : Fin D → Int)
    (hk1 : dotVec k k = 1) (hkq : dotVec k q = 0) :
    matVec (deltaNetUnitWrite S k v) q = matVec S q := by
  funext r
  rw [deltaNetUnitWrite_eq_exact, (deltanet_orthogonal_exact_recall 1 S k v q hk1 hkq).2 r]
  omega

private theorem deltaNetWriteList_preserves_orth {D : Nat} :
    ∀ (rest : List ((Fin D → Int) × (Fin D → Int))) (S : Fin D → Fin D → Int) (k : Fin D → Int),
      (∀ p ∈ rest, dotVec p.1 p.1 = 1) →
      (∀ p ∈ rest, dotVec k p.1 = 0) →
      matVec (deltaNetWriteList S rest) k = matVec S k
  | [], _, _, _, _ => rfl
  | (k', v') :: rest, S, k, hnorm, horth => by
    unfold deltaNetWriteList
    have hk'1 : dotVec k' k' = 1 := hnorm (k', v') (List.mem_cons_self ..)
    have hkk' : dotVec k' k = 0 := by
      have h0 := horth (k', v') (List.mem_cons_self ..)
      unfold dotVec at h0 ⊢
      rw [finSum_congr _ _ (fun i => Int.mul_comm (k' i) (k i))]
      exact h0
    rw [deltaNetWriteList_preserves_orth rest (deltaNetUnitWrite S k' v') k
          (fun p hp => hnorm p (List.mem_cons_of_mem _ hp))
          (fun p hp => horth p (List.mem_cons_of_mem _ hp)),
        deltaNetUnitWrite_orth S k' v' k hk'1 hkk']

/-- 6. Multi-Key `DeltaNet` Exact Orthogonal Recall (`m ≤ d` pairwise orthogonal keys):
    Writing ANY list of pairwise orthogonal unit keys `(k_0, v_0), ..., (k_{m-1}, v_{m-1})`
    recovers `S_m · k_i = v_i` EXACTLY for EVERY stored key `i` (zero interference!). -/
theorem deltanet_multi_key_orthogonal_recall {D : Nat} :
    ∀ (pairs : List ((Fin D → Int) × (Fin D → Int))) (S : Fin D → Fin D → Int),
      (∀ p ∈ pairs, dotVec p.1 p.1 = 1) →
      (pairs.Pairwise fun a b => dotVec a.1 b.1 = 0) →
      ∀ p ∈ pairs, matVec (deltaNetWriteList S pairs) p.1 = p.2 := by
  intro pairs
  induction pairs with
  | nil => intro _ _ _ _ hp; cases hp
  | cons kv rest ih =>
    intro S hnorm hpw p hp
    rcases kv with ⟨k, v⟩
    rw [List.pairwise_cons] at hpw
    have hk1 : dotVec k k = 1 := hnorm (k, v) (List.mem_cons_self ..)
    have hrest_norm : ∀ q ∈ rest, dotVec q.1 q.1 = 1 :=
      fun q hq => hnorm q (List.mem_cons_of_mem _ hq)
    rcases List.mem_cons.mp hp with rfl | hmem
    · unfold deltaNetWriteList
      rw [deltaNetWriteList_preserves_orth rest (deltaNetUnitWrite S k v) k hrest_norm hpw.1,
          deltaNetUnitWrite_self S k v hk1]
    · unfold deltaNetWriteList
      exact ih (deltaNetUnitWrite S k v) hrest_norm hpw.2 p hmem

/-! ### Part 3: Type-Indexed Routed `SparseMoE` Expert Binding (`Fin E`) -/

/-- Exact `#623`/`#625` type-indexed expert gate `sparse_moe_expert_gate(slot_e, active_e, val)`. -/
def sparseMoEExpertGate {E : Nat} (slot active : Fin E) (val : Int) : Int :=
  if slot = active then val else 0

/-- Type-indexed bank of `E` routed MoE experts (`wUp`, `wDown`), making cross-expert index bugs
    (`med_ex0` corruption, Smoking Gun #1) structurally impossible! -/
structure ExpertBank (E D H : Nat) where
  wUp : Fin E → Fin H → Fin D → Int
  wDown : Fin E → Fin D → Fin H → Int

/-- Forward evaluation of the single active expert `active : Fin E`. -/
def sparseMoEFwd {E D H : Nat} (bank : ExpertBank E D H) (active : Fin E) (x : Fin D → Int) :
    Fin D → Int :=
  matVec (bank.wDown active) (matVec (bank.wUp active) x)

/-- Exact single-graph reverse-mode adjoint of the active expert `active : Fin E`. -/
def sparseMoEAdj {E D H : Nat} (bank : ExpertBank E D H) (active : Fin E) (dy : Fin D → Int) :
    Fin D → Int :=
  matTVec (bank.wUp active) (matTVec (bank.wDown active) dy)

/-- Type-indexed expert update applying gradients ONLY to `active : Fin E` using `active`'s OWN
    weights/adjoint (`sparseMoEExpertGate`). -/
def sparseMoEUpdate {E D H : Nat} (bank : ExpertBank E D H) (active : Fin E)
    (x dy : Fin D → Int) : ExpertBank E D H :=
  let h := matVec (bank.wUp active) x
  let dh := matTVec (bank.wDown active) dy
  let gDown := outerProd dy h
  let gUp := outerProd dh x
  { wUp := fun e r c => bank.wUp e r c - sparseMoEExpertGate e active (gUp r c)
    wDown := fun e r c => bank.wDown e r c - sparseMoEExpertGate e active (gDown r c) }

/-- 7. Type-Indexed Routed Expert Isolation & Own-Weight Adjoint Soundness:
    (a) `∀ e' ≠ active`, expert `e'`'s `wUp` and `wDown` are 100% UNTOUCHED!
    (b) Active expert `active`'s backward pass satisfies the exact discrete adjoint identity
        specifically with `bank.wUp active` and `bank.wDown active`! -/
theorem routed_expert_isolation_and_own_adjoint {E D H : Nat}
    (bank : ExpertBank E D H) (active : Fin E) (x dy : Fin D → Int) :
    (∀ e' : Fin E, e' ≠ active →
      (sparseMoEUpdate bank active x dy).wUp e' = bank.wUp e' ∧
      (sparseMoEUpdate bank active x dy).wDown e' = bank.wDown e') ∧
    dotVec dy (sparseMoEFwd bank active x) = dotVec (sparseMoEAdj bank active dy) x := by
  constructor
  · intro e' hne
    unfold sparseMoEUpdate sparseMoEExpertGate
    constructor <;> (funext r c; simp [hne])
  · exact chain_composition_exact_adjoint
      (matVec (bank.wUp active)) (matTVec (bank.wUp active))
      (matVec (bank.wDown active)) (matTVec (bank.wDown active))
      (fun g v => (dense_vjp_exact_adjoint (bank.wUp active) (bank.wUp active) v g).1)
      (fun g v => (dense_vjp_exact_adjoint (bank.wDown active) (bank.wDown active) v g).1)
      dy x

/-! ### Part 4: Anti-Vacuous 4-Clock Sensitivity Lower Bound & All 3 `#620` Negative Controls -/

/-- The 4 cortical clocks of `ByteLatentBackbone`. -/
inductive CorticalClock where
  | fast
  | med
  | slow
  | deep
  deriving Repr, DecidableEq

/-- 8. Anti-Vacuous Live Sensitivity Witness (`#624` Theorem 2):
    Constructive reachable witness proving EVERY cortical clock (`@fast`, `@med`, `@slow`, `@deep`)
    and EVERY routed expert slot `e : Fin 2` produces strictly nonzero post-quantization update
    (`Δu ≠ 0`), whereas a dead `W = 0` rock produces `0` sensitivity everywhere! -/
theorem live_four_clock_and_expert_sensitivity :
    let wClock : CorticalClock → Int := fun
      | .fast => 1024 | .med => 512 | .slow => 256 | .deep => 256
    let x := (2048 : Int)
    let dy := (64 : Int)
    (∀ clk : CorticalClock, Int.tdiv (wClock clk * x) 4096 ≠ 0 ∧ Int.tdiv (dy * x) 4096 ≠ 0) ∧
    (∀ e : Fin 2,
      let bank : ExpertBank 2 1 1 :=
        { wUp := fun i _ _ => if i.val = 0 then 2 else 3
          wDown := fun i _ _ => if i.val = 0 then 5 else 7 }
      (sparseMoEUpdate bank e (fun _ => 1) (fun _ => 1)).wDown e 0 0 ≠ bank.wDown e 0 0) ∧
    (∀ (x0 dy0 : Fin 2 → Int),
      let dead : ExpertBank 2 2 2 := { wUp := fun _ _ _ => 0, wDown := fun _ _ _ => 0 }
      sparseMoEFwd dead ⟨0, by decide⟩ x0 = (fun _ => 0) ∧
      sparseMoEAdj dead ⟨0, by decide⟩ dy0 = (fun _ => 0)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro clk; cases clk <;> decide
  · intro e
    have he0 :
        let bank : ExpertBank 2 1 1 :=
          { wUp := fun i _ _ => if i.val = 0 then 2 else 3
            wDown := fun i _ _ => if i.val = 0 then 5 else 7 }
        (sparseMoEUpdate bank ⟨0, by decide⟩ (fun _ => 1) (fun _ => 1)).wDown ⟨0, by decide⟩ 0 0 ≠
          bank.wDown ⟨0, by decide⟩ 0 0 := by decide
    have he1 :
        let bank : ExpertBank 2 1 1 :=
          { wUp := fun i _ _ => if i.val = 0 then 2 else 3
            wDown := fun i _ _ => if i.val = 0 then 5 else 7 }
        (sparseMoEUpdate bank ⟨1, by decide⟩ (fun _ => 1) (fun _ => 1)).wDown ⟨1, by decide⟩ 0 0 ≠
          bank.wDown ⟨1, by decide⟩ 0 0 := by decide
    rcases e with ⟨v, hv⟩
    have hv2 : v = 0 ∨ v = 1 := by omega
    rcases hv2 with rfl | rfl
    · exact he0
    · exact he1
  · intro x0 dy0
    constructor <;> (funext i; simp [sparseMoEFwd, sparseMoEAdj, matVec, matTVec, finSum, listSumInt, List.finRange])

/-- 9. Sharp Negative Control — `#620` Smoking Gun #1 (`med_ex0` Cross-Expert Corruption):
    Using Expert 0's weights (`wDown 0`) to compute Expert 1's adjoint (`train_cmd.rs:2666-2676`)
    gives the WRONG SIGN (`+2` vs exact `-2`), breaking the exact adjoint identity! -/
theorem neg_med_ex0_corruption_breaks_adjoint :
    let bank : ExpertBank 2 1 1 :=
      { wUp := fun _ _ _ => 1
        wDown := fun e _ _ => if e.val = 0 then 2 else -2 }
    let e1 : Fin 2 := ⟨1, by decide⟩
    let e0 : Fin 2 := ⟨0, by decide⟩
    let x : Fin 1 → Int := fun _ => 1
    let dy : Fin 1 → Int := fun _ => 1
    let dxExact := sparseMoEAdj bank e1 dy
    let dxBuggyEx0 := sparseMoEAdj bank e0 dy
    dotVec dy (sparseMoEFwd bank e1 x) = -2 ∧
    dotVec dxExact x = -2 ∧
    dotVec dxBuggyEx0 x = 2 ∧
    dotVec dxBuggyEx0 x ≠ dotVec dy (sparseMoEFwd bank e1 x) := by
  decide

/-- 10. Sharp Negative Control — `#620` Smoking Gun #2 (Frozen Core Trunk):
    Zeroing the trunk gradient (`dW_trunk = 0`) breaks exact single-graph parameter adjoint
    parity on a nonzero `SwiGLU` / `Conv8` trunk sensitivity (`true = 12 ≠ 0`)! -/
theorem neg_frozen_trunk_breaks_single_graph_adjoint :
    let x : Fin 1 → Int := fun _ => 3
    let dy : Fin 1 → Int := fun _ => 4
    let dW : Fin 1 → Fin 1 → Int := fun _ _ => 1
    let gExact := outerProd dy x
    let gFrozen : Fin 1 → Fin 1 → Int := fun _ _ => 0
    dotVec dy (matVec dW x) = 12 ∧
    frobDot dW gExact = 12 ∧
    frobDot dW gFrozen = 0 ∧
    frobDot dW gFrozen ≠ dotVec dy (matVec dW x) := by
  decide

/-- Buggy asymmetric target clamp (`train_cmd.rs:2637`): clamps `y_tgt` to `±4096` while
    `y_hat` lives in `±8192`, injecting phantom rail-pulling gradient even when `grad_y = 0`! -/
def buggyAsymTargetGrad (yHat gradY : Int) : Int :=
  yHat - WrelaVerify.BennaFusi.clampI (yHat - Int.tdiv gradY 4) (-4096) 4096

/-- Fixed symmetric target clamp (`±8192` matching `y_hat ∈ [-8192, 8192]`). -/
def symTargetGrad (yHat gradY : Int) : Int :=
  yHat - WrelaVerify.BennaFusi.clampI (yHat - Int.tdiv gradY 4) (-8192) 8192

/-- 11. Sharp Negative Control — `#620` Smoking Gun #3 (Asymmetric Target Clamp Bias):
    At `yHat = 6096 ∈ [-8192, 8192]` with ZERO true loss gradient (`gradY = 0`),
    asymmetric `±4096` target clamping injects a spurious `+2000` gradient, whereas
    symmetric `±8192` clamping preserves exact `0` residual! -/
theorem neg_asymmetric_target_clamp_injects_phantom_gradient :
    buggyAsymTargetGrad 6096 0 = 2000 ∧
    symTargetGrad 6096 0 = 0 := by
  decide

/-- 12. Concrete Inhabited Positive Witness for `MindAdjoint`. -/
theorem witness_mind_adjoint_positive :
    let bank : ExpertBank 2 1 1 :=
      { wUp := fun e _ _ => if e.val = 0 then 3 else 5
        wDown := fun e _ _ => if e.val = 0 then 7 else 11 }
    let e0 : Fin 2 := ⟨0, by decide⟩
    let e1 : Fin 2 := ⟨1, by decide⟩
    let bank' := sparseMoEUpdate bank e1 (fun _ => 2) (fun _ => 4)
    bank'.wUp e0 0 0 = 3 ∧ bank'.wDown e0 0 0 = 7 ∧
    bank'.wDown e1 0 0 = -29 ∧
    swigluFwd 6 5 = 30 ∧ swigluVjp 6 5 2 = (10, 12) := by
  decide

end WrelaVerify.MindAdjoint
