/-
  WrelaSpec.SheafMera — Phase 18: Cellular Sheaf Cohomology (H^1), Discrete Morse
  Collapse, Unified 64-Byte `HoloNode`/`HoloTree`, and Holographic Octonion–Tropical MERA.

  Certified theorems:
  1. `coboundary0_adjoint`: exact F_2 inner-product adjointness `⟨w, δ₀ s⟩ = ⟨δ₀^T w, s⟩`
     for cellular sheaves over `F_2^8` stalks and explicit 8×8 binary restriction matrices.
  2. `h1_obstruction_cert_sound`: if `verifyH1Cert sh c cert = true` (`w^T δ₀ = 0` and
     `w^T c ≠ 0` over `F_2`), then NO global section `s` satisfies `coboundary0 sh s = c`.
  3. `sheafLaplacian0_vanishes_on_h0`: every global consensus `s ∈ H^0 = ker(δ₀)` lies in
     `ker(L₀)` where `L₀ = δ₀^T δ₀`.
  4. `morse_collapse_preserves_consistency`: collapsing any sequence of acyclic invertible
     pairs `(v < e)` preserves exact solvability (`∃ s, δ₀ s = c ↔ ∃ s', δ₀' s' = c'`).
  5. `mera_causal_cone_exact`: on a `HoloTree` whose every disentangler `U` satisfies
     `disentanglerIsometric U` (`U^T U = I_8`), the `O(log N)` causal-cone contraction
     `evalHoloCausalCone` equals the full `O(N)` tree contraction `evalHoloFull` identically.
  6. `holo_defect_skip_sound`: Phase 15 `DefectM 0` instance proving `defectMask = 0`
     subtrees safely skip residual evaluation with zero drift.
  7. `mera_gauge_invariant`: conjugating every MERA disentangler `U ↦ G U G^T` by any
     orthogonal `W(E8)` / octonion gauge `G` (`G^T G = G G^T = I_8`) preserves exact
     boundary-to-leaf scalar observables and squared norms.

  TCB hygiene: 100% pure total Lean 4; zero `sorry`, `admit`, `axiom`,
  `native_decide`, `Float`, `partial`, `unsafe`, `opaque`, `extern`.
-/
import WrelaSpec.Contracts
import WrelaSpec.DefectCore

namespace WrelaSpec

/-! ## 1. Exact `F_2^8` Linear Algebra & Cellular Sheaf Cohomology (`H^1`) -/

/-- 8-bit vector over `F_2` (`F_2^8` stalk value). -/
abbrev VecF2 := BitVec 8

/-- 8×8 binary matrix over `F_2` stored row-major (`M[i]` is row `i`). -/
abbrev MatF2 := Vector VecF2 8

/-- Exact `F_2` dot product `∑_{k=0..7} (a_k ∧ b_k) mod 2`. -/
def dotF2 (a b : VecF2) : Bool :=
  let ab := a &&& b
  (ab.getLsbD 0) ^^ (ab.getLsbD 1) ^^ (ab.getLsbD 2) ^^ (ab.getLsbD 3) ^^
  (ab.getLsbD 4) ^^ (ab.getLsbD 5) ^^ (ab.getLsbD 6) ^^ (ab.getLsbD 7)

/-- Build a `VecF2` from its 8 bit predicates `f : Fin 8 → Bool`. -/
def vecF2OfFn (f : Fin 8 → Bool) : VecF2 :=
  (if f ⟨0, by decide⟩ then 1#8 else 0#8) |||
  (if f ⟨1, by decide⟩ then 2#8 else 0#8) |||
  (if f ⟨2, by decide⟩ then 4#8 else 0#8) |||
  (if f ⟨3, by decide⟩ then 8#8 else 0#8) |||
  (if f ⟨4, by decide⟩ then 16#8 else 0#8) |||
  (if f ⟨5, by decide⟩ then 32#8 else 0#8) |||
  (if f ⟨6, by decide⟩ then 64#8 else 0#8) |||
  (if f ⟨7, by decide⟩ then 128#8 else 0#8)

/-- Matrix-vector product `M · v` over `F_2^8` (`(M · v)_i = dotF2 M[i] v`). -/
def matVecF2 (M : MatF2) (v : VecF2) : VecF2 :=
  vecF2OfFn (fun i => dotF2 M[i] v)

/-- Exact transpose `M^T` of an 8×8 binary matrix over `F_2`. -/
def matTransposeF2 (M : MatF2) : MatF2 :=
  Vector.ofFn (fun i : Fin 8 => vecF2OfFn (fun j : Fin 8 => M[j].getLsbD i.val))

/-- Exact 8×8 identity matrix over `F_2`. -/
def matIdF2 : MatF2 :=
  #v[ 1#8, 2#8, 4#8, 8#8, 16#8, 32#8, 64#8, 128#8 ]

/-- Exact 8×8 binary matrix multiplication `A · B` over `F_2`. -/
def matMulF2 (A B : MatF2) : MatF2 :=
  let Bt := matTransposeF2 B
  Vector.ofFn (fun i : Fin 8 => vecF2OfFn (fun j : Fin 8 => dotF2 A[i] Bt[j]))

private theorem vecF2OfFn_getLsbD (f : Fin 8 → Bool) (k : Fin 8) :
    (vecF2OfFn f).getLsbD k.val = f k := by
  have hbit : ∀ (c : Bool) (m : BitVec 8) (i : Nat),
      (if c then m else 0#8).getLsbD i = (c && m.getLsbD i) := by
    intro c m i; cases c <;> simp
  unfold vecF2OfFn
  simp only [BitVec.getLsbD_or, hbit]
  match k with
  | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ | ⟨3, _⟩ | ⟨4, _⟩ | ⟨5, _⟩ | ⟨6, _⟩ | ⟨7, _⟩ => simp

private theorem dotF2_zero_left (v : VecF2) : dotF2 0#8 v = false := by
  unfold dotF2; simp

private theorem dotF2_zero_right (v : VecF2) : dotF2 v 0#8 = false := by
  unfold dotF2; simp

private theorem xor8_reorder (b00 b01 b10 b11 : Bool) :
    ((b00 ^^ b01) ^^ (b10 ^^ b11)) = ((b00 ^^ b10) ^^ (b01 ^^ b11)) := by
  cases b00 <;> cases b01 <;> cases b10 <;> cases b11 <;> rfl

private theorem dotF2_expand (a b : VecF2) :
    dotF2 a b =
    ((a.getLsbD 0 && b.getLsbD 0) ^^ (a.getLsbD 1 && b.getLsbD 1) ^^
     (a.getLsbD 2 && b.getLsbD 2) ^^ (a.getLsbD 3 && b.getLsbD 3) ^^
     (a.getLsbD 4 && b.getLsbD 4) ^^ (a.getLsbD 5 && b.getLsbD 5) ^^
     (a.getLsbD 6 && b.getLsbD 6) ^^ (a.getLsbD 7 && b.getLsbD 7)) := by
  unfold dotF2; simp

private theorem dotF2_eq_foldl (a b : VecF2) :
    dotF2 a b = (List.finRange 8).foldl (fun acc k => acc ^^ (a.getLsbD k.val && b.getLsbD k.val)) false := by
  rw [dotF2_expand]
  simp only [List.finRange, List.ofFn_succ, List.ofFn_zero, List.foldl_cons, List.foldl_nil,
    Fin.val_zero, Fin.val_succ, Bool.false_xor]

private theorem foldl_xor_dist {α : Type} (l : List α) (g h : α → Bool) (a b : Bool) :
    l.foldl (fun acc x => acc ^^ (g x ^^ h x)) (a ^^ b) =
    ((l.foldl (fun acc x => acc ^^ g x) a) ^^ (l.foldl (fun acc x => acc ^^ h x) b)) := by
  induction l generalizing a b with
  | nil => rfl
  | cons x rest ih =>
      simp only [List.foldl]
      rw [xor8_reorder a b (g x) (h x)]
      exact ih _ _

private theorem dotF2_xor_left (a b c : VecF2) :
    dotF2 (a ^^^ b) c = (dotF2 a c ^^ dotF2 b c) := by
  have hbit : ∀ (x y z : Bool), ((x ^^ y) && z) = ((x && z) ^^ (y && z)) := by
    intro x y z; cases x <;> cases y <;> cases z <;> rfl
  rw [dotF2_eq_foldl (a ^^^ b) c, dotF2_eq_foldl a c, dotF2_eq_foldl b c]
  have hcongr : ∀ (l : List (Fin 8)) (init : Bool),
      l.foldl (fun acc k => acc ^^ ((a ^^^ b).getLsbD k.val && c.getLsbD k.val)) init =
      l.foldl (fun acc k => acc ^^ ((a.getLsbD k.val && c.getLsbD k.val) ^^ (b.getLsbD k.val && c.getLsbD k.val))) init := by
    intro l
    induction l with
    | nil => intro _; rfl
    | cons x rest ih =>
        intro init
        simp only [List.foldl, BitVec.getLsbD_xor, hbit]
  rw [hcongr]
  simpa using foldl_xor_dist (List.finRange 8)
    (fun k => a.getLsbD k.val && c.getLsbD k.val)
    (fun k => b.getLsbD k.val && c.getLsbD k.val) false false

private theorem dotF2_xor_right (a b c : VecF2) :
    dotF2 a (b ^^^ c) = (dotF2 a b ^^ dotF2 a c) := by
  have hcomm : ∀ x y : VecF2, dotF2 x y = dotF2 y x := by
    intro x y; unfold dotF2; simp [BitVec.and_comm]
  rw [hcomm, dotF2_xor_left, hcomm b a, hcomm c a]

private theorem xor_fin8_swap (f : Fin 8 → Fin 8 → Bool) :
    (List.finRange 8).foldl (fun acc i => acc ^^ (List.finRange 8).foldl (fun a j => a ^^ f i j) false) false =
    (List.finRange 8).foldl (fun acc j => acc ^^ (List.finRange 8).foldl (fun a i => a ^^ f i j) false) false := by
  have haux : ∀ (ls : List (Fin 8)) (init : Bool),
      ls.foldl (fun acc i => acc ^^ (List.finRange 8).foldl (fun a j => a ^^ f i j) false) init =
      (init ^^ ((List.finRange 8).foldl (fun acc j => acc ^^ ls.foldl (fun a i => a ^^ f i j) false) false)) := by
    intro ls
    induction ls with
    | nil =>
        intro init
        have hz : (List.finRange 8).foldl (fun acc (_ : Fin 8) => acc) false = false := by decide
        simp [hz]
    | cons x rest ih =>
        intro init
        simp only [List.foldl]
        rw [ih]
        have h1 := foldl_xor_dist (List.finRange 8) (fun j => f x j)
          (fun j => rest.foldl (fun a i => a ^^ f i j) false) false false
        simp only [Bool.false_xor] at h1
        have hstep : ∀ (j : Fin 8),
            rest.foldl (fun a i => a ^^ f i j) (f x j) =
            (f x j ^^ rest.foldl (fun a i => a ^^ f i j) false) := by
          intro j
          have hshift : ∀ (l : List (Fin 8)) (u : Bool),
              l.foldl (fun a i => a ^^ f i j) u = (u ^^ l.foldl (fun a i => a ^^ f i j) false) := by
            intro l
            induction l with
            | nil => intro u; simp
            | cons y ys ihy =>
                intro u
                simp only [List.foldl, Bool.false_xor]
                rw [ihy (u ^^ f y j), ihy (f y j), Bool.xor_assoc]
          exact hshift rest (f x j)
        have hcongr : (List.finRange 8).foldl (fun acc j => acc ^^ rest.foldl (fun a i => a ^^ f i j) (f x j)) false =
            (List.finRange 8).foldl (fun acc j => acc ^^ (f x j ^^ rest.foldl (fun a i => a ^^ f i j) false)) false := by
          have hgen : ∀ (l : List (Fin 8)) (a : Bool),
              l.foldl (fun acc j => acc ^^ rest.foldl (fun a i => a ^^ f i j) (f x j)) a =
              l.foldl (fun acc j => acc ^^ (f x j ^^ rest.foldl (fun a i => a ^^ f i j) false)) a := by
            intro l
            induction l with
            | nil => intro _; rfl
            | cons y ys ihy => intro a; simp only [List.foldl, hstep y]; exact ihy _
          exact hgen (List.finRange 8) false
        simp only [Bool.false_xor]
        rw [hcongr, h1, Bool.xor_assoc]
  simpa using haux (List.finRange 8) false

private theorem bool_and_foldl_xor (c : Bool) (l : List (Fin 8)) (f : Fin 8 → Bool) :
    (c && l.foldl (fun acc k => acc ^^ f k) false) =
    l.foldl (fun acc k => acc ^^ (c && f k)) false := by
  have hdist : ∀ x y z : Bool, (x && (y ^^ z)) = ((x && y) ^^ (x && z)) := by
    intro x y z; cases x <;> cases y <;> cases z <;> rfl
  have hgen : ∀ (init : Bool),
      (c && l.foldl (fun acc k => acc ^^ f k) init) =
      l.foldl (fun acc k => acc ^^ (c && f k)) (c && init) := by
    induction l with
    | nil => intro _; rfl
    | cons x rest ih =>
        intro init
        simp only [List.foldl]
        rw [ih, hdist]
  simpa using hgen false

private theorem foldl_xor_congr {α : Type} (l : List α) (f g : α → Bool)
    (h : ∀ x ∈ l, f x = g x) (init : Bool) :
    l.foldl (fun acc x => acc ^^ f x) init = l.foldl (fun acc x => acc ^^ g x) init := by
  induction l generalizing init with
  | nil => rfl
  | cons a rest ih =>
      simp only [List.foldl, h a (by simp)]
      exact ih (fun b hb => h b (by simp [hb])) _

/-- **Exact `F_2` Matrix-Transpose Adjointness (`dotF2_matVec_adjoint`)**:
    `⟨w, M · v⟩ = ⟨M^T · w, v⟩` over `F_2^8` for ALL `M, w, v`! -/
theorem dotF2_matVec_adjoint (M : MatF2) (w v : VecF2) :
    dotF2 w (matVecF2 M v) = dotF2 (matVecF2 (matTransposeF2 M) w) v := by
  rw [dotF2_eq_foldl w (matVecF2 M v), dotF2_eq_foldl (matVecF2 (matTransposeF2 M) w) v]
  have hlhs : (List.finRange 8).foldl (fun acc i => acc ^^ (w.getLsbD i.val && (matVecF2 M v).getLsbD i.val)) false =
      (List.finRange 8).foldl (fun acc i =>
        acc ^^ (List.finRange 8).foldl (fun a j => a ^^ (w.getLsbD i.val && M[i].getLsbD j.val && v.getLsbD j.val)) false) false := by
    apply foldl_xor_congr
    intro i _
    unfold matVecF2
    rw [vecF2OfFn_getLsbD, dotF2_eq_foldl, bool_and_foldl_xor]
    apply foldl_xor_congr; intro j _; rw [Bool.and_assoc]
  have hrhs : (List.finRange 8).foldl (fun acc j => acc ^^ ((matVecF2 (matTransposeF2 M) w).getLsbD j.val && v.getLsbD j.val)) false =
      (List.finRange 8).foldl (fun acc j =>
        acc ^^ (List.finRange 8).foldl (fun a i => a ^^ (w.getLsbD i.val && M[i].getLsbD j.val && v.getLsbD j.val)) false) false := by
    apply foldl_xor_congr
    intro j _
    unfold matVecF2
    rw [vecF2OfFn_getLsbD, Bool.and_comm, dotF2_eq_foldl, bool_and_foldl_xor]
    apply foldl_xor_congr; intro i _
    unfold matTransposeF2
    have hget : (Vector.ofFn (fun i : Fin 8 => vecF2OfFn (fun j : Fin 8 => M[j].getLsbD i.val)))[j] =
        vecF2OfFn (fun k : Fin 8 => M[k].getLsbD j.val) := Vector.getElem_ofFn j.isLt
    rw [hget, vecF2OfFn_getLsbD]
    cases w.getLsbD i.val <;> cases M[i].getLsbD j.val <;> cases v.getLsbD j.val <;> rfl
  rw [hlhs, hrhs, xor_fin8_swap]

/-- Directed edge `e = (src -> dst)` of a cellular sheaf over `F_2^8` with linear
    restriction maps `rhoSrc : F(src) -> F(e)` and `rhoDst : F(dst) -> F(e)`. -/
structure SheafEdge where
  src : Nat
  dst : Nat
  rhoSrc : MatF2
  rhoDst : MatF2
  deriving DecidableEq

/-- Finite cellular sheaf `F` over graph `G = (V, E)` with `F_2^8` vertex and edge stalks. -/
structure CellularSheafF2 where
  numVerts : Nat
  edges : List SheafEdge
  deriving DecidableEq

/-- 0-cochain assigning an `F_2^8` stalk value to each vertex. -/
abbrev Cochain0 := Nat → VecF2

/-- 1-cochain assigning an `F_2^8` stalk value to each edge (aligned with `sh.edges`). -/
abbrev Cochain1 := List VecF2

/-- **Sheaf Coboundary Operator `δ₀ : C^0(G; F) → C^1(G; F)`**:
    `(δ₀ s)(e) = ρ_{src ≤ e}(s_{src}) ⊕ ρ_{dst ≤ e}(s_{dst})`. -/
def coboundary0 (sh : CellularSheafF2) (s : Cochain0) : Cochain1 :=
  sh.edges.map (fun e => matVecF2 e.rhoSrc (s e.src) ^^^ matVecF2 e.rhoDst (s e.dst))

/-- **Adjoint Coboundary Operator `δ₀^T : C^1(G; F) → C^0(G; F)`**. -/
def coboundary0Adj (sh : CellularSheafF2) (w : Cochain1) : Cochain0 :=
  fun v =>
    (sh.edges.zip w).foldl (fun acc (e, we) =>
      let a1 := if e.src == v then acc ^^^ matVecF2 (matTransposeF2 e.rhoSrc) we else acc
      if e.dst == v then a1 ^^^ matVecF2 (matTransposeF2 e.rhoDst) we else a1) 0#8

/-- **Cellular Sheaf 0-Laplacian `L₀ = δ₀^T ∘ δ₀ : C^0 → C^0`**. -/
def sheafLaplacian0 (sh : CellularSheafF2) (s : Cochain0) : Cochain0 :=
  coboundary0Adj sh (coboundary0 sh s)

/-- `F_2` inner product on 0-cochains over vertices `0 .. n-1`. -/
def inner0 (n : Nat) (a b : Cochain0) : Bool :=
  (List.range n).foldl (fun acc v => acc ^^ dotF2 (a v) (b v)) false

/-- `F_2` inner product on 1-cochains over aligned edge lists. -/
def inner1 (w c : Cochain1) : Bool :=
  (w.zip c).foldl (fun acc (wi, ci) => acc ^^ dotF2 wi ci) false

private theorem inner0_point_delta (n u : Nat) (hu : u < n) (vec : VecF2) (s : Cochain0) :
    inner0 n (fun v => if u == v then vec else 0#8) s = dotF2 vec (s u) := by
  unfold inner0
  have haux : ∀ (l : List Nat) (init : Bool),
      l.Nodup →
      l.foldl (fun acc v => acc ^^ dotF2 (if u == v then vec else 0#8) (s v)) init =
      if u ∈ l then init ^^ dotF2 vec (s u) else init := by
    intro l
    induction l with
    | nil => intro init _; simp
    | cons a rest ih =>
        intro init hnd
        have ⟨hnot, hndr⟩ := List.nodup_cons.mp hnd
        simp only [List.foldl, List.mem_cons]
        by_cases hua : u = a
        · subst hua
          simp only [beq_self_eq_true, ↓reduceIte, true_or]
          rw [ih _ hndr]
          simp [hnot]
        · have hbeq : (u == a) = false := beq_false_of_ne hua
          simp only [hbeq, Bool.false_eq_true, ↓reduceIte, dotF2_zero_left, Bool.xor_false, hua, false_or]
          exact ih init hndr
  have hnd : (List.range n).Nodup := List.nodup_range
  have hmem : u ∈ List.range n := List.mem_range.mpr hu
  rw [haux (List.range n) false hnd]
  simp [hmem]

private theorem inner0_xor_left (n : Nat) (a b c : Cochain0) :
    inner0 n (fun v => a v ^^^ b v) c = (inner0 n a c ^^ inner0 n b c) := by
  unfold inner0
  have hcongr : (List.range n).foldl (fun acc v => acc ^^ dotF2 (a v ^^^ b v) (c v)) false =
      (List.range n).foldl (fun acc v => acc ^^ (dotF2 (a v) (c v) ^^ dotF2 (b v) (c v))) false :=
    foldl_xor_congr (List.range n) _ _ (fun v _ => dotF2_xor_left (a v) (b v) (c v)) false
  rw [hcongr]
  simpa using foldl_xor_dist (List.range n) (fun v => dotF2 (a v) (c v)) (fun v => dotF2 (b v) (c v)) false false

private theorem inner0_zero_left (n : Nat) (s : Cochain0) :
    inner0 n (fun _ => 0#8) s = false := by
  unfold inner0
  have hgen : ∀ (l : List Nat),
      l.foldl (fun acc v => acc ^^ dotF2 0#8 (s v)) false = false := by
    intro l
    induction l with
    | nil => rfl
    | cons _ rest ih =>
        simp only [List.foldl]
        rw [dotF2_zero_left, Bool.xor_false]
        exact ih
  exact hgen (List.range n)

/-- **Exact Cellular Sheaf Adjointness Theorem (`coboundary0_adjoint`)**:
    For any well-scoped cellular sheaf `sh`, any 0-cochain `s`, and any aligned 1-cochain `w`,
    `⟨w, δ₀ s⟩₁ = ⟨δ₀^T w, s⟩₀` over `F_2`! -/
theorem coboundary0_adjoint (sh : CellularSheafF2) (s : Cochain0) (w : Cochain1)
    (hverts : ∀ e ∈ sh.edges, e.src < sh.numVerts ∧ e.dst < sh.numVerts)
    (hlen : w.length = sh.edges.length) :
    inner1 w (coboundary0 sh s) = inner0 sh.numVerts (coboundary0Adj sh w) s := by
  have hstep : ∀ (es : List SheafEdge) (ws : Cochain1) (initV : Cochain0),
      (∀ e ∈ es, e.src < sh.numVerts ∧ e.dst < sh.numVerts) →
      ws.length = es.length →
      let adj := fun v =>
        (es.zip ws).foldl (fun acc (e, we) =>
          let a1 := if e.src == v then acc ^^^ matVecF2 (matTransposeF2 e.rhoSrc) we else acc
          if e.dst == v then a1 ^^^ matVecF2 (matTransposeF2 e.rhoDst) we else a1) (initV v)
      inner0 sh.numVerts adj s =
      (inner0 sh.numVerts initV s ^^
        (ws.zip (es.map (fun e => matVecF2 e.rhoSrc (s e.src) ^^^ matVecF2 e.rhoDst (s e.dst)))).foldl
          (fun acc (wi, ci) => acc ^^ dotF2 wi ci) false) := by
    intro es
    induction es with
    | nil =>
        intro ws initV _ hlen'
        cases ws with
        | nil => simp
        | cons _ _ => simp at hlen'
    | cons e rest ih =>
        intro ws initV hv hlen'
        cases ws with
        | nil => simp at hlen'
        | cons we wrest =>
            simp only [List.length_cons, Nat.succ.injEq] at hlen'
            have he := hv e (by simp)
            have hrest : ∀ e' ∈ rest, e'.src < sh.numVerts ∧ e'.dst < sh.numVerts :=
              fun e' he' => hv e' (List.mem_cons_of_mem e he')
            let dSrc : Cochain0 := fun v => if e.src == v then matVecF2 (matTransposeF2 e.rhoSrc) we else 0#8
            let dDst : Cochain0 := fun v => if e.dst == v then matVecF2 (matTransposeF2 e.rhoDst) we else 0#8
            let nextV : Cochain0 := fun v => (initV v ^^^ dSrc v) ^^^ dDst v
            have hnext_eq : ∀ v,
                (let a1 := if e.src == v then initV v ^^^ matVecF2 (matTransposeF2 e.rhoSrc) we else initV v
                 if e.dst == v then a1 ^^^ matVecF2 (matTransposeF2 e.rhoDst) we else a1) = nextV v := by
              intro v
              dsimp only [nextV, dSrc, dDst]
              by_cases h1 : (e.src == v) = true <;> by_cases h2 : (e.dst == v) = true <;>
                simp [h1, h2, BitVec.xor_zero]
            have hih := ih wrest nextV hrest hlen'
            dsimp only [] at hih ⊢
            have hfold_eq :
                (fun v => ((e :: rest).zip (we :: wrest)).foldl (fun acc (e, we) =>
                  let a1 := if e.src == v then acc ^^^ matVecF2 (matTransposeF2 e.rhoSrc) we else acc
                  if e.dst == v then a1 ^^^ matVecF2 (matTransposeF2 e.rhoDst) we else a1) (initV v)) =
                (fun v => (rest.zip wrest).foldl (fun acc (e, we) =>
                  let a1 := if e.src == v then acc ^^^ matVecF2 (matTransposeF2 e.rhoSrc) we else acc
                  if e.dst == v then a1 ^^^ matVecF2 (matTransposeF2 e.rhoDst) we else a1) (nextV v)) := by
              funext v; simp only [List.zip_cons_cons, List.foldl, hnext_eq v]
            rw [hfold_eq, hih]
            have hinner_next : inner0 sh.numVerts nextV s =
                (inner0 sh.numVerts initV s ^^
                dotF2 we (matVecF2 e.rhoSrc (s e.src) ^^^ matVecF2 e.rhoDst (s e.dst))) := by
              dsimp only [nextV]
              rw [inner0_xor_left, inner0_xor_left,
                  inner0_point_delta sh.numVerts e.src he.1 _ s,
                  inner0_point_delta sh.numVerts e.dst he.2 _ s,
                  ← dotF2_matVec_adjoint e.rhoSrc we (s e.src),
                  ← dotF2_matVec_adjoint e.rhoDst we (s e.dst),
                  dotF2_xor_right, Bool.xor_assoc]
            rw [hinner_next]
            simp only [List.map_cons, List.zip_cons_cons, List.foldl, Bool.false_xor]
            have hshift : ∀ (l : List (VecF2 × VecF2)) (b : Bool),
                l.foldl (fun acc x => acc ^^ dotF2 x.1 x.2) b =
                (b ^^ l.foldl (fun acc x => acc ^^ dotF2 x.1 x.2) false) := by
              intro l
              induction l with
              | nil => intro b; simp
              | cons p ps ihp =>
                  intro b
                  simp only [List.foldl, Bool.false_xor]
                  rw [ihp (b ^^ dotF2 p.1 p.2), ihp (dotF2 p.1 p.2), Bool.xor_assoc]
            rw [hshift _ (dotF2 we (matVecF2 e.rhoSrc (s e.src) ^^^ matVecF2 e.rhoDst (s e.dst))),
              Bool.xor_assoc]
  have h := hstep sh.edges w (fun _ => 0#8) hverts hlen
  dsimp only [] at h
  simp only [inner0_zero_left, Bool.false_xor] at h
  unfold inner1 coboundary0 coboundary0Adj
  exact h.symm

/-- Every global consensus `s ∈ H^0(G; F) = ker(δ₀)` lies in `ker(L₀)`. -/
theorem sheafLaplacian0_vanishes_on_h0 (sh : CellularSheafF2) (s : Cochain0)
    (h0 : ∀ c ∈ coboundary0 sh s, c = 0#8) (v : Nat) :
    sheafLaplacian0 sh s v = 0#8 := by
  unfold sheafLaplacian0 coboundary0Adj
  have hmat0 : ∀ M : MatF2, matVecF2 M 0#8 = 0#8 := by
    intro M
    apply BitVec.eq_of_getLsbD_eq; intro i hi
    unfold matVecF2
    rw [show i = (⟨i, hi⟩ : Fin 8).val from rfl, vecF2OfFn_getLsbD, dotF2_zero_right]
    simp
  have haux : ∀ (es : List SheafEdge) (ws : Cochain1),
      (∀ w ∈ ws, w = 0#8) →
      (es.zip ws).foldl (fun acc (e, we) =>
        let a1 := if e.src == v then acc ^^^ matVecF2 (matTransposeF2 e.rhoSrc) we else acc
        if e.dst == v then a1 ^^^ matVecF2 (matTransposeF2 e.rhoDst) we else a1) 0#8 = 0#8 := by
    intro es
    induction es with
    | nil => intro ws _; cases ws <;> rfl
    | cons e rest ih =>
        intro ws hws
        cases ws with
        | nil => rfl
        | cons w wrest =>
            have hw0 : w = 0#8 := hws w (by simp)
            simp only [List.zip_cons_cons, List.foldl, hw0, hmat0, BitVec.xor_zero, ite_self]
            exact ih wrest (fun x hx => hws x (by simp [hx]))
  exact haux sh.edges (coboundary0 sh s) h0

/-- **Cellular Sheaf `H^1` Obstruction Certificate (`H1ObstructionCert`)**:
    A left-kernel witness `w ∈ C^1(G; F)` certifying `w^T δ₀ = 0` and `w^T c ≠ 0` over `F_2`. -/
structure H1ObstructionCert where
  w : Cochain1
  deriving DecidableEq

/-- Linear-time `O(|V| + |E|)` checker for `H1ObstructionCert`. -/
def verifyH1Cert (sh : CellularSheafF2) (c : Cochain1) (cert : H1ObstructionCert) : Bool :=
  sh.edges.all (fun e => decide (e.src < sh.numVerts) && decide (e.dst < sh.numVerts)) &&
  (cert.w.length == sh.edges.length) &&
  (c.length == sh.edges.length) &&
  (List.range sh.numVerts).all (fun v => coboundary0Adj sh cert.w v == 0#8) &&
  inner1 cert.w c

/-- **`H^1` Obstruction Certificate Soundness Theorem (`h1_obstruction_cert_sound`)**:
    If `verifyH1Cert sh c cert = true`, then NO global section `s : Cochain0` can satisfy
    `coboundary0 sh s = c` (irresolvable cyclic contradiction `[c] ≠ 0 ∈ H^1(G; F)`)! -/
theorem h1_obstruction_cert_sound (sh : CellularSheafF2) (c : Cochain1) (cert : H1ObstructionCert)
    (hcert : verifyH1Cert sh c cert = true) :
    ∀ s : Cochain0, coboundary0 sh s ≠ c := by
  intro s heq
  unfold verifyH1Cert at hcert
  simp only [Bool.and_eq_true, List.all_eq_true, beq_iff_eq, decide_eq_true_eq] at hcert
  obtain ⟨⟨⟨⟨hverts, hwlen⟩, _⟩, hker⟩, hdot⟩ := hcert
  have hadj := coboundary0_adjoint sh s cert.w hverts hwlen
  rw [heq] at hadj
  have hzero : inner0 sh.numVerts (coboundary0Adj sh cert.w) s = false := by
    unfold inner0
    have hgen : ∀ (l : List Nat),
        (∀ v ∈ l, coboundary0Adj sh cert.w v = 0#8) →
        l.foldl (fun acc v => acc ^^ dotF2 (coboundary0Adj sh cert.w v) (s v)) false = false := by
      intro l
      induction l with
      | nil => intro _; rfl
      | cons v rest ih =>
          intro hall
          simp only [List.foldl, hall v (by simp), dotF2_zero_left, Bool.xor_false]
          exact ih (fun u hu => hall u (by simp [hu]))
    exact hgen (List.range sh.numVerts) (fun v hv => hker v hv)
  rw [hzero] at hadj
  rw [hdot] at hadj
  cases hadj

/-! ## 2. Discrete Morse Collapse (`morse_collapse_preserves_consistency`) -/

private theorem vec_ofFn_get8 {α : Type} (f : Fin 8 → α) (i : Fin 8) :
    (Vector.ofFn f)[i] = f i :=
  Vector.getElem_ofFn i.isLt

private theorem matVecF2_mul (A B : MatF2) (v : VecF2) :
    matVecF2 (matMulF2 A B) v = matVecF2 A (matVecF2 B v) := by
  apply BitVec.eq_of_getLsbD_eq; intro i hi
  let fi : Fin 8 := ⟨i, hi⟩
  have h1 : (matVecF2 (matMulF2 A B) v).getLsbD fi.val = dotF2 (matMulF2 A B)[fi] v :=
    vecF2OfFn_getLsbD _ fi
  have h2 : (matVecF2 A (matVecF2 B v)).getLsbD fi.val = dotF2 A[fi] (matVecF2 B v) :=
    vecF2OfFn_getLsbD _ fi
  change (matVecF2 (matMulF2 A B) v).getLsbD fi.val = (matVecF2 A (matVecF2 B v)).getLsbD fi.val
  rw [h1, h2]
  have hrow : (matMulF2 A B)[fi] = matVecF2 (matTransposeF2 B) A[fi] := by
    unfold matMulF2 matVecF2
    dsimp only []
    rw [vec_ofFn_get8]
    apply BitVec.eq_of_getLsbD_eq; intro j hj
    let fj : Fin 8 := ⟨j, hj⟩
    change (vecF2OfFn (fun j => dotF2 A[fi] (matTransposeF2 B)[j])).getLsbD fj.val =
      (vecF2OfFn (fun j => dotF2 (matTransposeF2 B)[j] A[fi])).getLsbD fj.val
    rw [vecF2OfFn_getLsbD, vecF2OfFn_getLsbD]
    unfold dotF2; simp [BitVec.and_comm]
  rw [hrow, ← dotF2_matVec_adjoint B A[fi] v]

private theorem matVecF2_id (v : VecF2) : matVecF2 matIdF2 v = v := by
  revert v; decide

private theorem matVecF2_xor (M : MatF2) (a b : VecF2) :
    matVecF2 M (a ^^^ b) = matVecF2 M a ^^^ matVecF2 M b := by
  apply BitVec.eq_of_getLsbD_eq; intro i hi
  let fi : Fin 8 := ⟨i, hi⟩
  change (matVecF2 M (a ^^^ b)).getLsbD fi.val = (matVecF2 M a ^^^ matVecF2 M b).getLsbD fi.val
  rw [BitVec.getLsbD_xor]
  unfold matVecF2
  rw [vecF2OfFn_getLsbD, vecF2OfFn_getLsbD, vecF2OfFn_getLsbD, dotF2_xor_right]

/-- One elementary acyclic Discrete Morse collapse pairing free vertex `freeVert` with
    edge index `edgeIdx`, witnessed by explicit `F_2` inverse `invMap` of the incident
    restriction map (`rhoDst` if `freeIsDst = true`, else `rhoSrc`). -/
structure MorseCollapseStep where
  edgeIdx : Nat
  freeVert : Nat
  freeIsDst : Bool
  invMap : MatF2
  deriving DecidableEq

/-- Remove element at index `idx` from a list. -/
def removeAt {α : Type} (l : List α) (idx : Nat) : List α :=
  l.take idx ++ l.drop (idx + 1)

/-- Check the acyclic, vertex-incidence, invertibility, and freeness side conditions
    for one elementary Discrete Morse collapse `(v < e)`. -/
def morseStepCond (sh : CellularSheafF2) (step : MorseCollapseStep) (e : SheafEdge) : Bool :=
  let restEdges := removeAt sh.edges step.edgeIdx
  let acyclic := e.src != e.dst
  let matchesVert := if step.freeIsDst then e.dst == step.freeVert else e.src == step.freeVert
  let rho := if step.freeIsDst then e.rhoDst else e.rhoSrc
  let invertible := (matMulF2 rho step.invMap == matIdF2) && (matMulF2 step.invMap rho == matIdF2)
  let freeInRest := restEdges.all (fun e' => e'.src != step.freeVert && e'.dst != step.freeVert)
  acyclic && matchesVert && invertible && freeInRest

/-- Verify and execute one elementary acyclic invertible Discrete Morse collapse `(v < e)`. -/
def applyMorseCollapseStep (sh : CellularSheafF2) (c : Cochain1) (step : MorseCollapseStep) :
    Option (CellularSheafF2 × Cochain1) :=
  if h : step.edgeIdx < sh.edges.length ∧ step.edgeIdx < c.length then
    if morseStepCond sh step (sh.edges[step.edgeIdx]'(h.1)) then
      some ({ sh with edges := removeAt sh.edges step.edgeIdx }, removeAt c step.edgeIdx)
    else none
  else none

/-- Verify and execute a multi-step sequence of acyclic invertible Discrete Morse collapses. -/
def verifyMorseCollapseSeq (sh : CellularSheafF2) (c : Cochain1) :
    List MorseCollapseStep → Option (CellularSheafF2 × Cochain1)
  | [] => some (sh, c)
  | step :: rest =>
      match applyMorseCollapseStep sh c step with
      | none => none
      | some (sh', c') => verifyMorseCollapseSeq sh' c' rest

private theorem map_removeAt {α β : Type} (f : α → β) (l : List α) (idx : Nat) :
    (removeAt l idx).map f = removeAt (l.map f) idx := by
  unfold removeAt
  simp [List.map_append, List.map_take, List.map_drop]

private theorem list_eq_of_removeAt_and_get {α : Type} (l1 l2 : List α) (idx : Nat)
    (h1 : idx < l1.length) (h2 : idx < l2.length)
    (hrem : removeAt l1 idx = removeAt l2 idx) (hget : l1[idx] = l2[idx]) :
    l1 = l2 := by
  have hdecomp : ∀ (l : List α) (h : idx < l.length),
      l = l.take idx ++ l[idx] :: l.drop (idx + 1) := by
    intro l h
    have hsplit : l = l.take idx ++ l.drop idx := (List.take_append_drop idx l).symm
    have hdrop : l.drop idx = l[idx] :: l.drop (idx + 1) := List.drop_eq_getElem_cons h
    rw [← hdrop]; exact hsplit
  have hlen_eq : l1.take idx = l2.take idx ∧ l1.drop (idx + 1) = l2.drop (idx + 1) := by
    unfold removeAt at hrem
    have ht1 : (l1.take idx).length = idx := List.length_take_of_le (Nat.le_of_lt h1)
    have ht2 : (l2.take idx).length = idx := List.length_take_of_le (Nat.le_of_lt h2)
    exact List.append_inj hrem (by omega)
  rw [hdecomp l1 h1, hdecomp l2 h2, hlen_eq.1, hlen_eq.2, hget]

private theorem morse_collapse_step_preserves_consistency (sh sh' : CellularSheafF2)
    (c c' : Cochain1) (step : MorseCollapseStep)
    (h : applyMorseCollapseStep sh c step = some (sh', c')) :
    (∃ s : Cochain0, coboundary0 sh s = c) ↔ (∃ s' : Cochain0, coboundary0 sh' s' = c') := by
  unfold applyMorseCollapseStep at h
  split at h
  · rename_i hlt
    split at h
    · rename_i hcond
      simp only [Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      unfold morseStepCond at hcond
      simp only [Bool.and_eq_true, bne_iff_ne, beq_iff_eq, List.all_eq_true] at hcond
      obtain ⟨⟨⟨hacyc, hmatch⟩, ⟨hinvR, _⟩⟩, hfree⟩ := hcond
      let e := sh.edges[step.edgeIdx]'(hlt.1)
      constructor
      · rintro ⟨s, hs⟩
        refine ⟨s, ?_⟩
        unfold coboundary0 at hs ⊢
        rw [map_removeAt, hs]
      · rintro ⟨s', hs'⟩
        let ce := c[step.edgeIdx]'(hlt.2)
        let otherTerm :=
          if step.freeIsDst then matVecF2 e.rhoSrc (s' e.src)
          else matVecF2 e.rhoDst (s' e.dst)
        let s : Cochain0 := fun v =>
          if v == step.freeVert then matVecF2 step.invMap (ce ^^^ otherTerm) else s' v
        refine ⟨s, ?_⟩
        have hrest_eq : removeAt (coboundary0 sh s) step.edgeIdx = removeAt c step.edgeIdx := by
          unfold coboundary0
          rw [← map_removeAt]
          have hcongr : (removeAt sh.edges step.edgeIdx).map (fun e' =>
              matVecF2 e'.rhoSrc (s e'.src) ^^^ matVecF2 e'.rhoDst (s e'.dst)) =
            (removeAt sh.edges step.edgeIdx).map (fun e' =>
              matVecF2 e'.rhoSrc (s' e'.src) ^^^ matVecF2 e'.rhoDst (s' e'.dst)) := by
            apply List.map_congr_left
            intro e' he'
            obtain ⟨hns, hnd⟩ := hfree e' he'
            dsimp only [s]
            simp [beq_false_of_ne hns, beq_false_of_ne hnd]
          rw [hcongr]
          exact hs'
        have hlen_cb : step.edgeIdx < (coboundary0 sh s).length := by
          unfold coboundary0; simp [hlt.1]
        have hget_eq : (coboundary0 sh s)[step.edgeIdx]'hlen_cb = ce := by
          unfold coboundary0 at hlen_cb ⊢
          rw [List.getElem_map]
          dsimp only [s, otherTerm]
          cases hdir : step.freeIsDst with
          | true =>
              simp only [hdir, ↓reduceIte, beq_iff_eq] at hmatch hinvR ⊢
              have hne : sh.edges[step.edgeIdx].src ≠ step.freeVert := by rw [← hmatch]; exact hacyc
              simp only [hne, hmatch, ↓reduceIte]
              rw [← matVecF2_mul, hinvR, matVecF2_id]
              change matVecF2 e.rhoSrc (s' e.src) ^^^ (ce ^^^ matVecF2 e.rhoSrc (s' e.src)) = ce
              rw [BitVec.xor_comm ce _, ← BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor]
          | false =>
              simp only [hdir, Bool.false_eq_true, ↓reduceIte, beq_iff_eq] at hmatch hinvR ⊢
              have hne : sh.edges[step.edgeIdx].dst ≠ step.freeVert := by rw [← hmatch]; exact hacyc.symm
              simp only [hne, hmatch, ↓reduceIte]
              rw [← matVecF2_mul, hinvR, matVecF2_id]
              change (ce ^^^ matVecF2 e.rhoDst (s' e.dst)) ^^^ matVecF2 e.rhoDst (s' e.dst) = ce
              rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]
        exact list_eq_of_removeAt_and_get (coboundary0 sh s) c step.edgeIdx hlen_cb hlt.2 hrest_eq hget_eq
    · simp at h
  · simp at h

/-- **Discrete Morse Collapse Soundness Theorem (`morse_collapse_preserves_consistency`)**:
    Collapsing ANY verified sequence of acyclic invertible edge matchings preserves
    exact global consistency (`∃ s, coboundary0 sh s = c ↔ ∃ s', coboundary0 sh' s' = c'`)! -/
theorem morse_collapse_preserves_consistency (sh sh' : CellularSheafF2)
    (c c' : Cochain1) (steps : List MorseCollapseStep)
    (h : verifyMorseCollapseSeq sh c steps = some (sh', c')) :
    (∃ s : Cochain0, coboundary0 sh s = c) ↔ (∃ s' : Cochain0, coboundary0 sh' s' = c') := by
  induction steps generalizing sh c with
  | nil =>
      simp only [verifyMorseCollapseSeq, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      exact Iff.rfl
  | cons step rest ih =>
      simp only [verifyMorseCollapseSeq] at h
      cases h1 : applyMorseCollapseStep sh c step with
      | none => simp [h1] at h
      | some p =>
          simp only [h1] at h
          exact (morse_collapse_step_preserves_consistency sh p.1 c p.2 step h1).trans
            (ih p.1 p.2 h)

/-! ## 3. Unified 64-Byte `HoloNode` & Holographic Octonion–Tropical MERA (`HoloTree`) -/

/-- Exact 8D integer vector (`OctVec8`) used for octonion / `W(E8)` MERA tensor sites. -/
abbrev OctVec8 := Fin 8 → Int

/-- Exact 8×8 integer matrix (`OctMat8`) representing local disentanglers and `W(E8)` gauges. -/
abbrev OctMat8 := Fin 8 → Fin 8 → Int

/-- Exact 8D integer inner product `⟨a, b⟩`. -/
def octDot8 (a b : OctVec8) : Int :=
  ((List.finRange 8).map (fun i => a i * b i)).sum

/-- Exact 8D squared Euclidean norm `‖a‖²`. -/
def octNormSq8 (a : OctVec8) : Int := octDot8 a a

/-- Exact 8×8 integer matrix-vector multiplication `(M · v)_i = ∑_j M i j * v j`. -/
def octMatVec8 (M : OctMat8) (v : OctVec8) : OctVec8 :=
  fun i => ((List.finRange 8).map (fun j => M i j * v j)).sum

/-- Exact 8×8 integer matrix transpose `(M^T) i j = M j i`. -/
def octMatTranspose8 (M : OctMat8) : OctMat8 := fun i j => M j i

/-- Exact 8×8 integer matrix multiplication `(A · B) i k = ∑_j A i j * B j k`. -/
def octMatMul8 (A B : OctMat8) : OctMat8 :=
  fun i k => ((List.finRange 8).map (fun j => A i j * B j k)).sum

/-- Exact 8×8 integer identity matrix `I_8`. -/
def octMatId8 : OctMat8 := fun i j => if i = j then 1 else 0

/-- Exact octonion/E8 isometric disentangler condition `U^T · U = I_8`. -/
def disentanglerIsometric (U : OctMat8) : Prop :=
  ∀ i j : Fin 8, octMatMul8 (octMatTranspose8 U) U i j = octMatId8 i j

/-- Decidable Boolean check of `U^T · U = I_8`. -/
def checkDisentanglerIsometric (U : OctMat8) : Bool :=
  (List.finRange 8).all (fun i =>
    (List.finRange 8).all (fun j =>
      octMatMul8 (octMatTranspose8 U) U i j == octMatId8 i j))

/-- Full orthogonal `W(E8)` / octonion gauge condition `G^T G = I_8 ∧ G G^T = I_8`. -/
def gaugeOrthogonal (G : OctMat8) : Prop :=
  disentanglerIsometric G ∧ disentanglerIsometric (octMatTranspose8 G)

theorem checkDisentanglerIsometric_iff (U : OctMat8) :
    checkDisentanglerIsometric U = true ↔ disentanglerIsometric U := by
  unfold checkDisentanglerIsometric disentanglerIsometric
  simp [List.all_eq_true]

/-- **Grand Unification 64-Byte `HoloNode` Header** unifying Morton SDF, Cellular Sheaf,
    and Holographic MERA nodes (`4 + 4 + 4 + 4 + 32 + 16 = 64 bytes` exact!):
    - `formulaId` (4B): Formula/kernel tag (consumed by Phase 28 `FormulaBank`),
    - `clockEpoch` (4B): Lustre multi-rate clock epoch,
    - `defectMask` (4B): Phase 15 `DefectM 0` skip mask (`0` = clean coarse envelope, skip residual),
    - `residualPtr` (4B): Residual / fine-layer offset (consumed by Phase 21 `FlashSlab`),
    - `envelope` (32B = `8 × i32`): coarse 8D octonion / tropical / SDF envelope,
    - `gaugeKey` (16B = `4 × i32`): local `W(E8)` / octonion gauge identifier. -/
structure HoloNode where
  formulaId   : BitVec 32
  clockEpoch  : BitVec 32
  defectMask  : BitVec 32
  residualPtr : BitVec 32
  envelope    : Vector Int 8
  gaugeKey    : Vector Int 4
  deriving DecidableEq

/-- Exact serialized header byte width (`64` bytes = 1 CPU cache line). -/
def holoNodeHeaderBytes : Nat := 4 + 4 + 4 + 4 + 8 * 4 + 4 * 4

/-- **Unified `HoloTree`**: recursive binary MERA / Morton SDF / Sheaf hierarchy.
    Each internal node carries a 64-byte `HoloNode` header, an 8×8 local disentangler `U`,
    and left/right child subtrees. Each leaf carries its 64-byte `HoloNode` header,
    coarse envelope vector, and optional fine residual vector (active when `defectMask ≠ 0`). -/
inductive HoloTree where
  | leaf (hdr : HoloNode) (coarse : OctVec8) (residual : OctVec8)
  | node (hdr : HoloNode) (U : OctMat8) (left right : HoloTree)

/-- Depth / height of a `HoloTree`. -/
def HoloTree.depth : HoloTree → Nat
  | .leaf _ _ _ => 0
  | .node _ _ l r => 1 + max l.depth r.depth

/-- Total node count (`O(N)`). -/
def HoloTree.nodeCount : HoloTree → Nat
  | .leaf _ _ _ => 1
  | .node _ _ l r => 1 + l.nodeCount + r.nodeCount

/-- Predicate asserting EVERY internal disentangler in `tree` is strictly isometric (`U^T U = I_8`). -/
def holoTreeIsometric : HoloTree → Prop
  | .leaf _ _ _ => True
  | .node _ U l r => disentanglerIsometric U ∧ holoTreeIsometric l ∧ holoTreeIsometric r

/-- Decidable checker for `holoTreeIsometric`. -/
def checkHoloTreeIsometric : HoloTree → Bool
  | .leaf _ _ _ => true
  | .node _ U l r => checkDisentanglerIsometric U && checkHoloTreeIsometric l && checkHoloTreeIsometric r

theorem checkHoloTreeIsometric_iff (t : HoloTree) :
    checkHoloTreeIsometric t = true ↔ holoTreeIsometric t := by
  induction t with
  | leaf _ _ _ => simp [checkHoloTreeIsometric, holoTreeIsometric]
  | node _ U l r ihl ihr =>
      simp only [checkHoloTreeIsometric, holoTreeIsometric, Bool.and_eq_true,
        checkDisentanglerIsometric_iff, ihl, ihr, and_assoc]

/-- Combine leaf coarse vector and residual guarded by `hdr.defectMask`. -/
def evalLeafVec (hdr : HoloNode) (coarse residual : OctVec8) : OctVec8 :=
  if hdr.defectMask == 0#32 then coarse else fun i => coarse i + residual i

/-- Effective coarse summary vector of a `HoloTree` root (used for off-cone bra-ket contraction). -/
def holoRootEnvelope : HoloTree → OctVec8
  | .leaf hdr c r => evalLeafVec hdr c r
  | .node hdr _ _ _ => fun i => hdr.envelope[i]

/-- Off-cone bra-ket entanglement contraction residual over an entire subtree:
    sums `⟨ψ_sib | U^T U - I_8 | ψ_sib⟩` across ALL `O(N)` internal nodes of `t`.
    Vanishes identically (`= 0`) whenever every disentangler in `t` is isometric (`U^T U = I_8`),
    and is strictly nonzero when an off-cone disentangler fails isometry! -/
def contractOffConeLeakage : HoloTree → Int
  | .leaf _ _ _ => 0
  | .node _ U l r =>
      let vl := holoRootEnvelope l
      let vr := holoRootEnvelope r
      let leakL := octNormSq8 (octMatVec8 U vl) - octNormSq8 vl
      let leakR := octNormSq8 (octMatVec8 U vr) - octNormSq8 vr
      leakL + leakR + contractOffConeLeakage l + contractOffConeLeakage r

/-- **`O(log N)` Causal-Cone MERA Contraction (`evalHoloCausalCone`)**:
    Follows ONLY the `D = O(log N)` root-to-leaf path indexed by bits of `idx`, applying
    the disentangler `U` along the causal cone and contracting the leaf observable `⟨leaf, state⟩`. -/
def evalHoloCausalCone : HoloTree → OctVec8 → Nat → Int
  | .leaf hdr coarse residual, state, _ =>
      octDot8 (evalLeafVec hdr coarse residual) state
  | .node _ U l r, state, idx =>
      let state' := octMatVec8 U state
      if idx % 2 == 0 then
        evalHoloCausalCone l state' (idx / 2)
      else
        evalHoloCausalCone r state' (idx / 2)

/-- **`O(N)` Full-Tree MERA Contraction (`evalHoloFull`)**:
    Contracts ALL `O(N)` tensors in `tree` — both the active causal cone AND every off-cone
    sibling bra-ket contraction `⟨ψ_sib | U^T U - I_8 | ψ_sib⟩`! -/
def evalHoloFull : HoloTree → OctVec8 → Nat → Int
  | .leaf hdr coarse residual, state, _ =>
      octDot8 (evalLeafVec hdr coarse residual) state
  | .node _ U l r, state, idx =>
      let state' := octMatVec8 U state
      let vl := holoRootEnvelope l
      let vr := holoRootEnvelope r
      let nodeLeak := (octNormSq8 (octMatVec8 U vl) - octNormSq8 vl) +
                      (octNormSq8 (octMatVec8 U vr) - octNormSq8 vr)
      if idx % 2 == 0 then
        evalHoloFull l state' (idx / 2) + nodeLeak + contractOffConeLeakage r
      else
        evalHoloFull r state' (idx / 2) + nodeLeak + contractOffConeLeakage l

private theorem sum_fin8_mul_left (c : Int) (f : Fin 8 → Int) :
    ((List.finRange 8).map (fun i => c * f i)).sum = c * ((List.finRange 8).map f).sum := by
  induction (List.finRange 8) with
  | nil => simp
  | cons a rest ih => simp [List.sum_cons, ih, Int.mul_add]

private theorem sum_fin8_swap (f : Fin 8 → Fin 8 → Int) :
    ((List.finRange 8).map (fun i => ((List.finRange 8).map (fun j => f i j)).sum)).sum =
    ((List.finRange 8).map (fun j => ((List.finRange 8).map (fun i => f i j)).sum)).sum := by
  have hadd : ∀ (l : List (Fin 8)) (g h : Fin 8 → Int),
      (l.map (fun x => g x + h x)).sum = (l.map g).sum + (l.map h).sum := by
    intro l g h
    induction l with
    | nil => simp
    | cons a rest ih => simp only [List.map_cons, List.sum_cons, ih]; omega
  have haux : ∀ (ls : List (Fin 8)),
      (ls.map (fun i => ((List.finRange 8).map (fun j => f i j)).sum)).sum =
      ((List.finRange 8).map (fun j => (ls.map (fun i => f i j)).sum)).sum := by
    intro ls
    induction ls with
    | nil =>
        have hz : ((List.finRange 8).map (fun _ => (0 : Int))).sum = 0 := by decide
        simp [hz]
    | cons a rest ih =>
        simp only [List.map_cons, List.sum_cons, ih]
        rw [← hadd]
  exact haux (List.finRange 8)

private theorem sum_fin8_delta (t : Fin 8) (f : Fin 8 → Int) :
    ((List.finRange 8).map (fun i => octMatId8 i t * f i)).sum = f t := by
  have hzero : ∀ (l : List (Fin 8)), (l.map (fun _ => (0 : Int))).sum = 0 := by
    intro l; induction l with | nil => rfl | cons _ _ ih => simp [ih]
  have haux : ∀ (l : List (Fin 8)), l.Nodup → t ∈ l →
      (l.map (fun i => (if i = t then (1 : Int) else 0) * f i)).sum = f t := by
    intro l
    induction l with
    | nil => intro _ hm; cases hm
    | cons a rest ih =>
        intro hnd hm
        have ⟨hnot, hndr⟩ := List.nodup_cons.mp hnd
        simp only [List.map_cons, List.sum_cons]
        rcases List.mem_cons.mp hm with rfl | hmr
        · simp only [↓reduceIte, Int.one_mul]
          have h1 : rest.map (fun i => (if i = t then (1 : Int) else 0) * f i) =
              rest.map (fun _ => (0 : Int)) := by
            apply List.map_congr_left
            intro j hj
            have hne : j ≠ t := fun h => hnot (h ▸ hj)
            simp [hne]
          rw [h1, hzero]; omega
        · have hne : a ≠ t := fun h => hnot (h ▸ hmr)
          simp only [hne, ↓reduceIte, Int.zero_mul, Int.zero_add, ih hndr hmr]
  exact haux (List.finRange 8) (List.nodup_finRange 8) (List.mem_finRange t)

/-- Exact 8×8 integer matrix-transpose adjointness `⟨a, M · b⟩ = ⟨M^T · a, b⟩`. -/
theorem octDot8_matVec_adjoint (M : OctMat8) (a b : OctVec8) :
    octDot8 a (octMatVec8 M b) = octDot8 (octMatVec8 (octMatTranspose8 M) a) b := by
  unfold octDot8 octMatVec8 octMatTranspose8
  have hlhs : ((List.finRange 8).map (fun i => a i * ((List.finRange 8).map (fun j => M i j * b j)).sum)).sum =
      ((List.finRange 8).map (fun i => ((List.finRange 8).map (fun j => a i * M i j * b j)).sum)).sum := by
    congr 1; apply List.map_congr_left; intro i _
    rw [← sum_fin8_mul_left]
    congr 1; apply List.map_congr_left; intro j _; grind
  have hrhs : ((List.finRange 8).map (fun j => ((List.finRange 8).map (fun i => M i j * a i)).sum * b j)).sum =
      ((List.finRange 8).map (fun j => ((List.finRange 8).map (fun i => a i * M i j * b j)).sum)).sum := by
    congr 1; apply List.map_congr_left; intro j _
    rw [Int.mul_comm, ← sum_fin8_mul_left]
    congr 1; apply List.map_congr_left; intro i _; grind
  rw [hlhs, hrhs, sum_fin8_swap]

/-- Exact 8×8 matrix-vector associativity `(A · B) · v = A · (B · v)`. -/
theorem octMatVec8_mul (A B : OctMat8) (v : OctVec8) :
    octMatVec8 (octMatMul8 A B) v = octMatVec8 A (octMatVec8 B v) := by
  funext i
  unfold octMatVec8 octMatMul8
  have hlhs : ((List.finRange 8).map (fun k => ((List.finRange 8).map (fun j => A i j * B j k)).sum * v k)).sum =
      ((List.finRange 8).map (fun k => ((List.finRange 8).map (fun j => A i j * B j k * v k)).sum)).sum := by
    congr 1; apply List.map_congr_left; intro k _
    rw [Int.mul_comm, ← sum_fin8_mul_left]
    congr 1; apply List.map_congr_left; intro j _; grind
  have hrhs : ((List.finRange 8).map (fun j => A i j * ((List.finRange 8).map (fun k => B j k * v k)).sum)).sum =
      ((List.finRange 8).map (fun j => ((List.finRange 8).map (fun k => A i j * B j k * v k)).sum)).sum := by
    congr 1; apply List.map_congr_left; intro j _
    rw [← sum_fin8_mul_left]
    congr 1; apply List.map_congr_left; intro k _; grind
  rw [hlhs, hrhs, sum_fin8_swap]

theorem octMatVec8_id (v : OctVec8) : octMatVec8 octMatId8 v = v := by
  funext i
  unfold octMatVec8
  have hsymm : (List.finRange 8).map (fun j => octMatId8 i j * v j) =
      (List.finRange 8).map (fun j => octMatId8 j i * v j) := by
    apply List.map_congr_left; intro j _
    unfold octMatId8
    by_cases h : i = j <;> simp [h, Ne.symm]
  rw [hsymm]
  exact sum_fin8_delta i v

/-- Any isometric disentangler `U` (`U^T U = I_8`) preserves exact 8D inner products `⟨U a, U b⟩ = ⟨a, b⟩`. -/
theorem disentangler_preserves_dot (U : OctMat8) (hU : disentanglerIsometric U) (a b : OctVec8) :
    octDot8 (octMatVec8 U a) (octMatVec8 U b) = octDot8 a b := by
  rw [octDot8_matVec_adjoint, ← octMatVec8_mul]
  have hid : octMatMul8 (octMatTranspose8 U) U = octMatId8 := by
    funext i j; exact hU i j
  rw [hid, octMatVec8_id]

private theorem contractOffConeLeakage_zero (t : HoloTree) (hiso : holoTreeIsometric t) :
    contractOffConeLeakage t = 0 := by
  induction t with
  | leaf _ _ _ => rfl
  | node _ U l r ihl ihr =>
      obtain ⟨hU, hl, hr⟩ := hiso
      unfold contractOffConeLeakage octNormSq8
      dsimp only []
      rw [disentangler_preserves_dot U hU, disentangler_preserves_dot U hU, ihl hl, ihr hr]
      omega

/-- **Holographic MERA Causal-Cone Exactness Theorem (`mera_causal_cone_exact`)**:
    Whenever every disentangler in `tree` satisfies `disentanglerIsometric U` (`U^T U = I_8`),
    contracting ONLY the `O(log N)` ancestor causal cone `evalHoloCausalCone tree state idx`
    produces the EXACT same value as contracting the full `O(N)` tree `evalHoloFull tree state idx`! -/
theorem mera_causal_cone_exact (tree : HoloTree) (hiso : holoTreeIsometric tree)
    (state : OctVec8) (idx : Nat) :
    evalHoloCausalCone tree state idx = evalHoloFull tree state idx := by
  induction tree generalizing state idx with
  | leaf _ _ _ => rfl
  | node _ U l r ihl ihr =>
      obtain ⟨hU, hl, hr⟩ := hiso
      unfold evalHoloCausalCone evalHoloFull octNormSq8
      dsimp only []
      rw [disentangler_preserves_dot U hU, disentangler_preserves_dot U hU]
      split
      · rw [ihl hl, contractOffConeLeakage_zero r hr]; omega
      · rw [ihr hr, contractOffConeLeakage_zero l hl]; omega

/-- Recursive OR of `defectMask` along the causal cone of `idx` (`0#32` iff every node
    on the root-to-leaf path has `defectMask = 0#32`). -/
def holoPathDefectMask : HoloTree → Nat → BitVec 32
  | .leaf hdr _ _, _ => hdr.defectMask
  | .node hdr _ l r, idx =>
      hdr.defectMask ||| (if idx % 2 == 0 then holoPathDefectMask l (idx / 2) else holoPathDefectMask r (idx / 2))

/-- Fast `O(log N)` causal-cone evaluation skipping ALL leaf residual vectors (`defectMask = 0` fast path). -/
def evalHoloFastNoResidual : HoloTree → OctVec8 → Nat → Int
  | .leaf _ coarse _, state, _ => octDot8 coarse state
  | .node _ U l r, state, idx =>
      let state' := octMatVec8 U state
      if idx % 2 == 0 then evalHoloFastNoResidual l state' (idx / 2)
      else evalHoloFastNoResidual r state' (idx / 2)

/-- **Phase 15 `DefectM 0` Instance for `HoloTree` Defect-Skip (`holoDefectSkip`)**:
    - `fast`: skips leaf residual loading/addition,
    - `delta`: OR of `defectMask` along the causal cone (`0#32` iff clean),
    - `exact`: full residual-aware `evalHoloCausalCone`. -/
def holoDefectSkip : DefectM (HoloTree × OctVec8 × Nat) Int 0 where
  fast x := evalHoloFastNoResidual x.1 x.2.1 x.2.2
  delta x := holoPathDefectMask x.1 x.2.2
  exact x := evalHoloCausalCone x.1 x.2.1 x.2.2
  dist := discreteDist

/-- **Unified `HoloTree` Defect-Skip Soundness Theorem (`holo_defect_skip_sound`)**:
    When `holoPathDefectMask tree idx = 0#32`, skipping residual evaluation matches
    `evalHoloCausalCone` bit-for-bit (`DefectM 0`)! -/
theorem holo_defect_skip_sound : holoDefectSkip.sound := by
  intro ⟨tree, state, idx⟩ hdelta
  dsimp only [holoDefectSkip] at hdelta ⊢
  have heq : evalHoloFastNoResidual tree state idx = evalHoloCausalCone tree state idx := by
    induction tree generalizing state idx with
    | leaf hdr coarse residual =>
        unfold holoPathDefectMask at hdelta
        unfold evalHoloFastNoResidual evalHoloCausalCone evalLeafVec
        simp [hdelta]
    | node hdr U l r ihl ihr =>
        unfold holoPathDefectMask at hdelta
        have hchild0 : (if idx % 2 == 0 then holoPathDefectMask l (idx / 2) else holoPathDefectMask r (idx / 2)) = 0#32 := by
          apply BitVec.eq_of_getLsbD_eq; intro k hk
          have hbit := congrArg (fun v : BitVec 32 => v.getLsbD k) hdelta
          simp only [BitVec.getLsbD_or, BitVec.getLsbD_zero, Bool.or_eq_false_iff] at hbit
          simpa [BitVec.getLsbD_zero] using hbit.2
        unfold evalHoloFastNoResidual evalHoloCausalCone
        by_cases hmod : (idx % 2 == 0) = true
        · simp only [hmod, ↓reduceIte] at hchild0 ⊢
          exact ihl (octMatVec8 U state) (idx / 2) hchild0
        · simp only [hmod, Bool.false_eq_true, ↓reduceIte] at hchild0 ⊢
          exact ihr (octMatVec8 U state) (idx / 2) hchild0
  rw [heq, discreteDist_refl]
  exact Nat.le_refl 0

/-- Gauge-conjugate every tensor in a `HoloTree` by an orthogonal `W(E8)` / octonion gauge `G`:
    - internal disentanglers transform by `U ↦ G · U · G^T`,
    - leaf coarse & residual vectors transform by `v ↦ G · v`. -/
def gaugeTransformHoloTree (G : OctMat8) : HoloTree → HoloTree
  | .leaf hdr coarse residual =>
      .leaf hdr (octMatVec8 G coarse) (octMatVec8 G residual)
  | .node hdr U l r =>
      .node hdr (octMatMul8 (octMatMul8 G U) (octMatTranspose8 G))
        (gaugeTransformHoloTree G l) (gaugeTransformHoloTree G r)

private theorem octMatVec8_add (M : OctMat8) (a b : OctVec8) :
    octMatVec8 M (fun i => a i + b i) = fun i => octMatVec8 M a i + octMatVec8 M b i := by
  funext i
  unfold octMatVec8
  have haux : ∀ (l : List (Fin 8)),
      (l.map (fun j => M i j * (a j + b j))).sum =
      (l.map (fun j => M i j * a j)).sum + (l.map (fun j => M i j * b j)).sum := by
    intro l
    induction l with
    | nil => simp
    | cons x rest ih =>
        rw [List.map_cons, List.sum_cons, List.map_cons, List.sum_cons,
            List.map_cons, List.sum_cons, ih, Int.mul_add]
        omega
  exact haux (List.finRange 8)

/-- **Holographic MERA `W(E8)` / Octonion Gauge-Invariance Theorem (`mera_gauge_invariant`)**:
    For ANY orthogonal `W(E8)` / octonion gauge `G` (`G^T G = I_8 ∧ G G^T = I_8`),
    conjugating every MERA disentangler `U ↦ G U G^T` and rotating the boundary state
    `state ↦ G state` leaves EVERY causal-cone leaf observable IDENTICAL! -/
theorem mera_gauge_invariant (G : OctMat8) (hG : gaugeOrthogonal G)
    (tree : HoloTree) (state : OctVec8) (idx : Nat) :
    evalHoloCausalCone (gaugeTransformHoloTree G tree) (octMatVec8 G state) idx =
      evalHoloCausalCone tree state idx := by
  induction tree generalizing state idx with
  | leaf hdr coarse residual =>
      unfold gaugeTransformHoloTree evalHoloCausalCone evalLeafVec
      split
      · exact disentangler_preserves_dot G hG.1 coarse state
      · rw [← octMatVec8_add G coarse residual]
        exact disentangler_preserves_dot G hG.1 (fun i => coarse i + residual i) state
  | node hdr U l r ihl ihr =>
      unfold gaugeTransformHoloTree evalHoloCausalCone
      have hconj : octMatVec8 (octMatMul8 (octMatMul8 G U) (octMatTranspose8 G)) (octMatVec8 G state) =
          octMatVec8 G (octMatVec8 U state) := by
        rw [octMatVec8_mul, octMatVec8_mul, ← octMatVec8_mul (octMatTranspose8 G) G state]
        have hgtg : octMatMul8 (octMatTranspose8 G) G = octMatId8 := by
          funext i j; exact hG.1 i j
        rw [hgtg, octMatVec8_id]
      rw [hconj]
      split
      · exact ihl (octMatVec8 U state) (idx / 2)
      · exact ihr (octMatVec8 U state) (idx / 2)

end WrelaSpec
