import WrelaSpec.DeclLower
import WrelaSpec.CompileWgsl
import WrelaSpec.DeclVerify

namespace WrelaSpec

/-!
# Certified $O(1)$-Memory Reversible Reverse-Mode AD (Phase 31, Part 2)

This module formalizes exact integer / fixed-point discrete forward-mode tangent
semantics (`evalDeclForwardAD`) and $O(1)$-memory reversible reverse-mode adjoint
semantics (`evalDeclReverseAD`) for `.Wrela 2.0` worlds, together with:
1. **`reversibleAD_reconstructs_initial_state`**: forward `T` ticks followed by
   in-place backward adjoint rewind restores `x0` (and its `fnv1a` `stateHash`)
   bit-for-bit for ALL horizons `T : Nat` with ZERO drift and ZERO $O(T)$ state tape.
2. **`reversibleAD_exact_jacobian`**: exact discrete Jacobian-transpose identity
   `⟨yBar, dxT⟩ = ⟨xBar0, dx0⟩ + ⟨θBar, dθ⟩` bit-for-bit mod `2^32` for ALL `T : Nat`,
   plus **`reversibleAD_matches_finite_diff`** proving bit-identical agreement with
   primal discrete finite differences `f(x0 + dx0, θ + dθ) - f(x0, θ)`.
3. **`landauerTape_reconstructs_initial_state`**: exact bit-for-bit reconstruction
   for `LandauerTape`-recorded non-bijective / `xorEq` steps.
4. **`lowerReversibleAdjoint`** & **`reversibleAD_memory_constant`**: compiles
   reversible `.Wrela 2.0` worlds into real executable `CoreProg`s targeting BOTH
   `AuditWasm` and `AuditWGSL` with strictly $O(1)$ scratch/adjoint memory independent
   of horizon `T`.
-/

/-! ## 1. Reversible Linear / Affine Dynamics IR (`RevAdOp`, `RevAdProg`) -/

/-- Exact 32-bit reversible elementary operations (mod `2^32` commutative ring).
    Every operation is a bijection on `state` with an exact in-place inverse and
    an exact discrete Jacobian transpose. -/
inductive RevAdOp where
  /-- Triangular state shear: `x[dst] += coeff * x[src]` with `dst ≠ src`. -/
  | addShear (dst src : Nat) (coeff : Int)
  /-- Parameter shear: `x[dst] += coeff * θ[pIdx]`. -/
  | addParam (dst pIdx : Nat) (coeff : Int)
  /-- Constant shift: `x[dst] += k` (bijective, zero tangent derivative). -/
  | addConst (dst : Nat) (k : Int)
  /-- Conserving parametric flux: `x[u] -= coeff * θ[pIdx]; x[v] += coeff * θ[pIdx]`. -/
  | fluxParam (u v pIdx : Nat) (coeff : Int)
  deriving Repr, DecidableEq

/-- A certified reversible differentiable dynamics program extracted from `.Wrela 2.0`. -/
structure RevAdProg where
  nState : Nat
  nParam : Nat
  ops : List RevAdOp
  initState : List Int := []
  initParams : List Int := []
  lossWeights : List Int := []
  deriving Repr, DecidableEq

/-- Maximum absolute coefficient (`< 2^30`) guaranteeing `i64` product with any `u32`
    value fits strictly within signed `i64` (`< 2^62 < 2^63 - 1`, zero saturation!). -/
def maxAdCoeff : Int := 1073741823

def coeffInRange (c : Int) : Bool :=
  decide (-maxAdCoeff ≤ c ∧ c ≤ maxAdCoeff)

/-- Total kernel check for a single `RevAdOp`. -/
def checkRevAdOp (nState nParam : Nat) : RevAdOp → Bool
  | .addShear dst src c =>
      decide (dst < nState ∧ src < nState ∧ dst ≠ src) && coeffInRange c
  | .addParam dst pIdx c =>
      decide (dst < nState ∧ pIdx < nParam) && coeffInRange c
  | .addConst dst k =>
      decide (dst < nState) && coeffInRange k
  | .fluxParam u v pIdx c =>
      decide (u < nState ∧ v < nState ∧ pIdx < nParam) && coeffInRange c

/-- Total kernel check for a `RevAdProg`. -/
def checkRevAdProg (prog : RevAdProg) : Bool :=
  decide (0 < prog.nState ∧ prog.nState ≤ 256 ∧ prog.nParam ≤ 64 ∧ 0 < prog.ops.length) &&
  prog.ops.all (checkRevAdOp prog.nState prog.nParam) &&
  decide (prog.lossWeights.length == prog.nState) &&
  prog.lossWeights.all coeffInRange

/-! ## 2. Exact `BitVec 32` Vector Algebra & Inner Product -/

/-- Exact mod-`2^32` inner product of two `List (BitVec 32)` vectors. -/
def dotBv32 : List (BitVec 32) → List (BitVec 32) → BitVec 32
  | [], _ => 0
  | _, [] => 0
  | a :: as, b :: bs => a * b + dotBv32 as bs

/-- Componentwise mod-`2^32` vector addition. -/
def vecAddBv32 : List (BitVec 32) → List (BitVec 32) → List (BitVec 32)
  | [], _ => []
  | _, [] => []
  | a :: as, b :: bs => (a + b) :: vecAddBv32 as bs

/-- Componentwise mod-`2^32` vector subtraction. -/
def vecSubBv32 : List (BitVec 32) → List (BitVec 32) → List (BitVec 32)
  | [], _ => []
  | _, [] => []
  | a :: as, b :: bs => (a - b) :: vecSubBv32 as bs

/-- Serialize a `List (BitVec 32)` to little-endian bytes for `fnv1a` `stateHash`. -/
def stateBytesOfBv32 : List (BitVec 32) → List UInt8
  | [] => []
  | x :: xs => (encodeLE 4 x.toNat).map UInt8.ofNat ++ stateBytesOfBv32 xs

/-- Exact `stateHashBytes` hash of a `List (BitVec 32)` state vector (matching `Memory.stateHash`). -/
def stateHashOfBv32 (xs : List (BitVec 32)) : BitVec 64 :=
  stateHashBytes (ofBytesList (stateBytesOfBv32 xs))

/-! ### Helper Lemmas on `List.set`, `List.getD`, `BitVec 32`, and `dotBv32` -/

private theorem bv32_add_zero (a : BitVec 32) : a + 0 = a := BitVec.add_zero a
private theorem bv32_zero_add (a : BitVec 32) : 0 + a = a := BitVec.zero_add a
private theorem bv32_add_sub_cancel (a b : BitVec 32) : (a + b) - b = a := by bv_omega
private theorem bv32_sub_add_cancel (a b : BitVec 32) : (a - b) + b = a := by bv_omega
private theorem bv32_add_cancel_left (a b : BitVec 32) : a + b - a = b := by
  rw [BitVec.add_comm a b, bv32_add_sub_cancel]

private theorem bv32_mul_add_dist (c a b : BitVec 32) : c * (a + b) = c * a + c * b :=
  BitVec.mul_add

private theorem bv32_add_mul_dist (a b c : BitVec 32) : (a + b) * c = a * c + b * c :=
  BitVec.add_mul

private theorem bv32_mul_sub_dist (c a b : BitVec 32) : c * (a - b) = c * a - c * b := by
  have h1 : c * (a - b) + c * b = c * ((a - b) + b) := (@BitVec.mul_add 32 c (a - b) b).symm
  rw [bv32_sub_add_cancel] at h1
  have h2 := congrArg (fun z => z - c * b) h1
  simpa [bv32_add_sub_cancel] using h2

private theorem bv32_ring_add_left (x y z : BitVec 32) : x + (y + z) = (x + y) + z :=
  (BitVec.add_assoc x y z).symm

private theorem bv32_add_mid (a b c : BitVec 32) : (a + b) + c = (a + c) + b := by
  rw [BitVec.add_assoc, BitVec.add_comm b c, ← BitVec.add_assoc]

private theorem bv32_add_comm_r (a b c : BitVec 32) : a + (b + c) = (a + c) + b := by
  rw [BitVec.add_comm b c, ← BitVec.add_assoc]

private theorem bv32_ring_rearr (a b c d : BitVec 32) :
    (a + b) + (c + d) = (a + c) + (b + d) := by
  rw [BitVec.add_assoc, ← BitVec.add_assoc b c d, BitVec.add_comm b c, BitVec.add_assoc c b d, ← BitVec.add_assoc]

private theorem bv32_sub_eq_add_neg (a b : BitVec 32) : a - b = a + (0 - b) := by bv_omega

private theorem bv32_add_sub_pair (a b _ : BitVec 32) : a + (0 - b) = a - b :=
  (bv32_sub_eq_add_neg a b).symm

private theorem bv32_sub_add_pair (a b c d : BitVec 32) : (a + b) - (c + d) = (a - c) + (b - d) := by
  have h : (a - c) + (b - d) + (c + d) = a + b := by
    rw [bv32_ring_rearr, bv32_sub_add_cancel, bv32_sub_add_cancel]
  have h2 := congrArg (fun z => z - (c + d)) h
  simpa [bv32_add_sub_cancel] using h2.symm

private theorem bv32_flux_adj (a b c d : BitVec 32) : (a - b + c) + d = a + (d + (c - b)) := by
  rw [BitVec.sub_eq_add_neg a b, BitVec.sub_eq_add_neg c b]
  rw [BitVec.add_assoc a (-b) c, BitVec.add_comm (-b) c, BitVec.add_assoc a (c + -b) d, BitVec.add_comm (c + -b) d]

private theorem list_getD_set_self {α : Type} (xs : List α) (i : Nat) (v d : α)
    (hi : i < xs.length) : (xs.set i v).getD i d = v := by
  induction xs generalizing i with
  | nil => simp at hi
  | cons x rest ih =>
      cases i with
      | zero => rfl
      | succ k =>
          simp only [List.set_cons_succ, List.getD_cons_succ]
          exact ih k (by simp at hi; omega)

private theorem list_getD_set_ne {α : Type} (xs : List α) (i j : Nat) (v d : α)
    (hne : i ≠ j) : (xs.set i v).getD j d = xs.getD j d := by
  induction xs generalizing i j with
  | nil => rfl
  | cons x rest ih =>
      cases i with
      | zero =>
          cases j with
          | zero => exact absurd rfl hne
          | succ k => rfl
      | succ k =>
          cases j with
          | zero => rfl
          | succ m =>
              simp only [List.set_cons_succ, List.getD_cons_succ]
              exact ih k m (by omega)

private theorem list_set_set_self {α : Type} (xs : List α) (i : Nat) (v1 v2 : α) :
    (xs.set i v1).set i v2 = xs.set i v2 := by
  induction xs generalizing i with
  | nil => rfl
  | cons x rest ih =>
      cases i with
      | zero => rfl
      | succ k => simp only [List.set_cons_succ, ih]

private theorem list_set_getD_self {α : Type} (xs : List α) (i : Nat) (d : α)
    (hi : i < xs.length) : xs.set i (xs.getD i d) = xs := by
  induction xs generalizing i with
  | nil => simp at hi
  | cons x rest ih =>
      cases i with
      | zero => rfl
      | succ k =>
          simp only [List.getD_cons_succ, List.set_cons_succ]
          rw [ih k (by simp at hi; omega)]

private theorem dotBv32_set_right (ys xs : List (BitVec 32)) (i : Nat) (delta : BitVec 32)
    (hlen : ys.length = xs.length) (hi : i < xs.length) :
    dotBv32 ys (xs.set i (xs.getD i 0 + delta)) = dotBv32 ys xs + ys.getD i 0 * delta := by
  induction ys generalizing xs i with
  | nil => cases xs <;> simp at hlen hi
  | cons y yr ih =>
      cases xs with
      | nil => simp at hlen
      | cons x xr =>
          simp only [List.length_cons, Nat.add_right_cancel_iff] at hlen
          cases i with
          | zero =>
              simp only [List.getD_cons_zero, List.set_cons_zero, dotBv32]
              rw [BitVec.mul_add]
              exact bv32_add_mid _ _ _
          | succ k =>
              simp only [List.getD_cons_succ, List.set_cons_succ, dotBv32]
              rw [ih xr k hlen (by simp at hi; omega)]
              exact bv32_ring_add_left _ _ _

private theorem dotBv32_set_right_sub (ys xs : List (BitVec 32)) (i : Nat) (delta : BitVec 32)
    (hlen : ys.length = xs.length) (hi : i < xs.length) :
    dotBv32 ys (xs.set i (xs.getD i 0 - delta)) = dotBv32 ys xs - ys.getD i 0 * delta := by
  rw [bv32_sub_eq_add_neg (xs.getD i 0) delta, dotBv32_set_right ys xs i (0 - delta) hlen hi]
  rw [bv32_mul_sub_dist]
  have hz : ys.getD i 0 * (0 : BitVec 32) = 0 := BitVec.mul_zero
  rw [hz]; exact bv32_add_sub_pair _ _ 0

private theorem dotBv32_set_left (ys xs : List (BitVec 32)) (i : Nat) (delta : BitVec 32)
    (hlen : ys.length = xs.length) (hi : i < ys.length) :
    dotBv32 (ys.set i (ys.getD i 0 + delta)) xs = dotBv32 ys xs + delta * xs.getD i 0 := by
  induction ys generalizing xs i with
  | nil => simp at hi
  | cons y yr ih =>
      cases xs with
      | nil => simp at hlen
      | cons x xr =>
          simp only [List.length_cons, Nat.add_right_cancel_iff] at hlen
          cases i with
          | zero =>
              simp only [List.getD_cons_zero, List.set_cons_zero, dotBv32]
              rw [BitVec.add_mul]
              exact bv32_add_mid _ _ _
          | succ k =>
              simp only [List.getD_cons_succ, List.set_cons_succ, dotBv32]
              rw [ih xr k hlen (by simp at hi; omega)]
              exact bv32_ring_add_left _ _ _

private theorem vecAddBv32_length (a b : List (BitVec 32)) (h : a.length = b.length) :
    (vecAddBv32 a b).length = a.length := by
  induction a generalizing b with
  | nil => cases b <;> rfl
  | cons x xs ih =>
      cases b with
      | nil => simp at h
      | cons y ys =>
          simp only [vecAddBv32, List.length_cons]
          exact congrArg Nat.succ (ih ys (by simp at h; omega))

private theorem vecSubBv32_length (a b : List (BitVec 32)) (h : a.length = b.length) :
    (vecSubBv32 a b).length = a.length := by
  induction a generalizing b with
  | nil => cases b <;> rfl
  | cons x xs ih =>
      cases b with
      | nil => simp at h
      | cons y ys =>
          simp only [vecSubBv32, List.length_cons]
          exact congrArg Nat.succ (ih ys (by simp at h; omega))

private theorem vecAddBv32_getD (a b : List (BitVec 32)) (h : a.length = b.length) (i : Nat)
    (hi : i < a.length) :
    (vecAddBv32 a b).getD i 0 = a.getD i 0 + b.getD i 0 := by
  induction a generalizing b i with
  | nil => simp at hi
  | cons x xs ih =>
      cases b with
      | nil => simp at h
      | cons y ys =>
          cases i with
          | zero => rfl
          | succ k =>
              simp only [vecAddBv32, List.getD_cons_succ]
              exact ih ys (by simp at h; omega) k (by simp at hi; omega)

private theorem vecAddBv32_set (a b : List (BitVec 32)) (h : a.length = b.length)
    (i : Nat) (va vb : BitVec 32) :
    vecAddBv32 (a.set i va) (b.set i vb) = (vecAddBv32 a b).set i (va + vb) := by
  induction a generalizing b i with
  | nil => cases b <;> rfl
  | cons x xs ih =>
      cases b with
      | nil => simp at h
      | cons y ys =>
          cases i with
          | zero => rfl
          | succ k =>
              simp only [List.set_cons_succ, vecAddBv32]
              rw [ih ys (by simp at h; omega) k]

private theorem vecSubBv32_vecAddBv32_cancel (a b : List (BitVec 32)) (h : a.length = b.length) :
    vecSubBv32 (vecAddBv32 a b) a = b := by
  induction a generalizing b with
  | nil => cases b with | nil => rfl | cons _ _ => simp at h
  | cons x xs ih =>
      cases b with
      | nil => simp at h
      | cons y ys =>
          simp only [vecAddBv32, vecSubBv32, List.cons.injEq]
          exact ⟨bv32_add_cancel_left x y, ih ys (by simp at h; omega)⟩

/-! ## 3. Primal Forward, Exact Inverse, Forward-Mode Tangent, & $O(1)$-Memory Reverse Adjoint -/

/-- Execute one `RevAdOp` forward on state `x` with parameters `θ`. -/
def evalRevOpFwd (θ x : List (BitVec 32)) : RevAdOp → List (BitVec 32)
  | .addShear dst src c =>
      x.set dst (x.getD dst 0 + BitVec.ofInt 32 c * x.getD src 0)
  | .addParam dst pIdx c =>
      x.set dst (x.getD dst 0 + BitVec.ofInt 32 c * θ.getD pIdx 0)
  | .addConst dst k =>
      x.set dst (x.getD dst 0 + BitVec.ofInt 32 k)
  | .fluxParam u v pIdx c =>
      let q := BitVec.ofInt 32 c * θ.getD pIdx 0
      let x1 := x.set u (x.getD u 0 - q)
      x1.set v (x1.getD v 0 + q)

/-- Exact in-place inverse of one `RevAdOp` on state `x` with parameters `θ`. -/
def evalRevOpBwd (θ x : List (BitVec 32)) : RevAdOp → List (BitVec 32)
  | .addShear dst src c =>
      x.set dst (x.getD dst 0 - BitVec.ofInt 32 c * x.getD src 0)
  | .addParam dst pIdx c =>
      x.set dst (x.getD dst 0 - BitVec.ofInt 32 c * θ.getD pIdx 0)
  | .addConst dst k =>
      x.set dst (x.getD dst 0 - BitVec.ofInt 32 k)
  | .fluxParam u v pIdx c =>
      let q := BitVec.ofInt 32 c * θ.getD pIdx 0
      let x1 := x.set v (x.getD v 0 - q)
      x1.set u (x1.getD u 0 + q)

/-- Exact discrete forward-mode tangent pushforward of one `RevAdOp` on `(dx, dθ)`. -/
def evalRevOpTangent (dθ dx : List (BitVec 32)) : RevAdOp → List (BitVec 32)
  | .addShear dst src c =>
      dx.set dst (dx.getD dst 0 + BitVec.ofInt 32 c * dx.getD src 0)
  | .addParam dst pIdx c =>
      dx.set dst (dx.getD dst 0 + BitVec.ofInt 32 c * dθ.getD pIdx 0)
  | .addConst _ _ => dx
  | .fluxParam u v pIdx c =>
      let dq := BitVec.ofInt 32 c * dθ.getD pIdx 0
      let dx1 := dx.set u (dx.getD u 0 - dq)
      dx1.set v (dx1.getD v 0 + dq)

/-- Exact discrete reverse-mode adjoint pullback of one `RevAdOp` on `(xBar, θBar)`. -/
def evalRevOpAdjoint (xBar θBar : List (BitVec 32)) : RevAdOp → List (BitVec 32) × List (BitVec 32)
  | .addShear dst src c =>
      (xBar.set src (xBar.getD src 0 + BitVec.ofInt 32 c * xBar.getD dst 0), θBar)
  | .addParam dst pIdx c =>
      (xBar, θBar.set pIdx (θBar.getD pIdx 0 + BitVec.ofInt 32 c * xBar.getD dst 0))
  | .addConst _ _ => (xBar, θBar)
  | .fluxParam u v pIdx c =>
      let g := BitVec.ofInt 32 c * (xBar.getD v 0 - xBar.getD u 0)
      (xBar, θBar.set pIdx (θBar.getD pIdx 0 + g))

/-- Execute a list of `RevAdOp`s forward (one tick). -/
def evalRevOpsFwd (θ : List (BitVec 32)) : List RevAdOp → List (BitVec 32) → List (BitVec 32)
  | [], x => x
  | op :: rest, x => evalRevOpsFwd θ rest (evalRevOpFwd θ x op)

/-- Execute a list of `RevAdOp`s in reverse order using `evalRevOpBwd` (one inverse tick). -/
def evalRevOpsBwd (θ : List (BitVec 32)) : List RevAdOp → List (BitVec 32) → List (BitVec 32)
  | [], x => x
  | op :: rest, x => evalRevOpBwd θ (evalRevOpsBwd θ rest x) op

/-- Forward-mode tangent of a list of `RevAdOp`s (one tick). -/
def evalRevOpsTangent (dθ : List (BitVec 32)) : List RevAdOp → List (BitVec 32) → List (BitVec 32)
  | [], dx => dx
  | op :: rest, dx => evalRevOpsTangent dθ rest (evalRevOpTangent dθ dx op)

/-- Reverse-mode joint rewind + adjoint pullback over a list of `RevAdOp`s (one backward tick). -/
def evalRevOpsBwdJoint (θ : List (BitVec 32)) :
    List RevAdOp → List (BitVec 32) → List (BitVec 32) → List (BitVec 32) →
    List (BitVec 32) × List (BitVec 32) × List (BitVec 32)
  | [], x, xBar, θBar => (x, xBar, θBar)
  | op :: rest, x, xBar, θBar =>
      let (x1, xBar1, θBar1) := evalRevOpsBwdJoint θ rest x xBar θBar
      let x0 := evalRevOpBwd θ x1 op
      let (xBar0, θBar0) := evalRevOpAdjoint xBar1 θBar1 op
      (x0, xBar0, θBar0)

/-- Multi-tick forward primal rollout (`T` ticks in-place, zero state tape!). -/
def evalRevRolloutFwd (ops : List RevAdOp) (θ : List (BitVec 32)) :
    Nat → List (BitVec 32) → List (BitVec 32)
  | 0, x => x
  | t + 1, x => evalRevRolloutFwd ops θ t (evalRevOpsFwd θ ops x)

/-- Separate tangent rollout matching `evalDeclForwardAD`. -/
def evalRevRolloutTangent (ops : List RevAdOp) (dθ : List (BitVec 32)) :
    Nat → List (BitVec 32) → List (BitVec 32)
  | 0, dx => dx
  | t + 1, dx => evalRevRolloutTangent ops dθ t (evalRevOpsTangent dθ ops dx)

/-- Multi-tick forward-mode AD (`evalDeclForwardAD`):
    propagates primal state `x` and discrete tangent `dx` for `T` ticks. -/
def evalDeclForwardAD (prog : RevAdProg) (T : Nat)
    (x0 dx0 θ dθ : List (BitVec 32)) : List (BitVec 32) × List (BitVec 32) :=
  (evalRevRolloutFwd prog.ops θ T x0, evalRevRolloutTangent prog.ops dθ T dx0)

/-- Multi-tick backward joint rewind + adjoint loop (`O(1)` memory: NO trajectory tape!). -/
def evalRevRolloutBwdJoint (ops : List RevAdOp) (θ : List (BitVec 32)) :
    Nat → List (BitVec 32) → List (BitVec 32) → List (BitVec 32) →
    List (BitVec 32) × List (BitVec 32) × List (BitVec 32)
  | 0, x, xBar, θBar => (x, xBar, θBar)
  | t + 1, x, xBar, θBar =>
      let (x1, xBar1, θBar1) := evalRevOpsBwdJoint θ ops x xBar θBar
      evalRevRolloutBwdJoint ops θ t x1 xBar1 θBar1

/-- **$O(1)$-Memory Reversible Reverse-Mode AD (`evalDeclReverseAD`)**:
    1. Runs `T` forward ticks in-place on `x` (ZERO $O(T)$ state tape!), obtaining `xT`.
    2. Runs `T` backward ticks in-place reconstructing `x0` while accumulating
       exact adjoints `(xBar0, θBar)` in ONE $O(1)$ buffer.
    Returns `(reconstructed_x0, xBar0, θBar)`. -/
def evalDeclReverseAD (prog : RevAdProg) (T : Nat)
    (x0 θ yBar : List (BitVec 32)) :
    List (BitVec 32) × List (BitVec 32) × List (BitVec 32) :=
  let xT := evalRevRolloutFwd prog.ops θ T x0
  let θBar0 := List.replicate prog.nParam (0 : BitVec 32)
  evalRevRolloutBwdJoint prog.ops θ T xT yBar θBar0

/-! ## 4. Formal Proofs of Bit-Exact Rewind & Exact Discrete Jacobian Transpose -/

private theorem evalRevOpFwd_length (θ x : List (BitVec 32)) (op : RevAdOp) :
    (evalRevOpFwd θ x op).length = x.length := by
  cases op <;> simp [evalRevOpFwd]

private theorem evalRevOpBwd_length (θ x : List (BitVec 32)) (op : RevAdOp) :
    (evalRevOpBwd θ x op).length = x.length := by
  cases op <;> simp [evalRevOpBwd]

private theorem evalRevOpTangent_length (dθ dx : List (BitVec 32)) (op : RevAdOp) :
    (evalRevOpTangent dθ dx op).length = dx.length := by
  cases op <;> simp [evalRevOpTangent]

private theorem evalRevOpAdjoint_length (xBar θBar : List (BitVec 32)) (op : RevAdOp) :
    (evalRevOpAdjoint xBar θBar op).1.length = xBar.length ∧
    (evalRevOpAdjoint xBar θBar op).2.length = θBar.length := by
  cases op <;> simp [evalRevOpAdjoint]

private theorem evalRevOpsFwd_length (θ : List (BitVec 32)) (ops : List RevAdOp) (x : List (BitVec 32)) :
    (evalRevOpsFwd θ ops x).length = x.length := by
  induction ops generalizing x with
  | nil => rfl
  | cons op rest ih => simp only [evalRevOpsFwd, ih, evalRevOpFwd_length]

private theorem evalRevOpsTangent_length (dθ : List (BitVec 32)) (ops : List RevAdOp) (dx : List (BitVec 32)) :
    (evalRevOpsTangent dθ ops dx).length = dx.length := by
  induction ops generalizing dx with
  | nil => rfl
  | cons op rest ih => simp only [evalRevOpsTangent, ih, evalRevOpTangent_length]

private theorem evalRevRolloutFwd_length (ops : List RevAdOp) (θ : List (BitVec 32))
    (T : Nat) (x : List (BitVec 32)) :
    (evalRevRolloutFwd ops θ T x).length = x.length := by
  induction T generalizing x with
  | zero => rfl
  | succ t ih => simp only [evalRevRolloutFwd, ih, evalRevOpsFwd_length]

/-- Single-op exact bijective invertibility: `evalRevOpBwd θ (evalRevOpFwd θ x op) op = x`. -/
private theorem evalRevOpBwd_evalRevOpFwd (nState nParam : Nat) (op : RevAdOp)
    (hok : checkRevAdOp nState nParam op = true)
    (θ x : List (BitVec 32)) (hx : x.length = nState) :
    evalRevOpBwd θ (evalRevOpFwd θ x op) op = x := by
  cases op with
  | addShear dst src c =>
      simp only [checkRevAdOp, Bool.and_eq_true, decide_eq_true_eq] at hok
      have hdst : dst < x.length := by omega
      have hne : dst ≠ src := hok.1.2.2
      simp only [evalRevOpFwd, evalRevOpBwd]
      rw [list_getD_set_self x dst _ 0 hdst, list_getD_set_ne x dst src _ 0 hne,
          list_set_set_self, bv32_add_sub_cancel, list_set_getD_self x dst 0 hdst]
  | addParam dst pIdx c =>
      simp only [checkRevAdOp, Bool.and_eq_true, decide_eq_true_eq] at hok
      have hdst : dst < x.length := by omega
      simp only [evalRevOpFwd, evalRevOpBwd]
      rw [list_getD_set_self x dst _ 0 hdst, list_set_set_self,
          bv32_add_sub_cancel, list_set_getD_self x dst 0 hdst]
  | addConst dst k =>
      simp only [checkRevAdOp, Bool.and_eq_true, decide_eq_true_eq] at hok
      have hdst : dst < x.length := by omega
      simp only [evalRevOpFwd, evalRevOpBwd]
      rw [list_getD_set_self x dst _ 0 hdst, list_set_set_self,
          bv32_add_sub_cancel, list_set_getD_self x dst 0 hdst]
  | fluxParam u v pIdx c =>
      simp only [checkRevAdOp, Bool.and_eq_true, decide_eq_true_eq] at hok
      have hu : u < x.length := by omega
      have hv : v < x.length := by omega
      simp only [evalRevOpFwd, evalRevOpBwd]
      generalize BitVec.ofInt 32 c * θ.getD pIdx 0 = q
      have hlen1 : (x.set u (x.getD u 0 - q)).length = x.length := List.length_set
      rw [list_getD_set_self _ v _ 0 (by omega), list_set_set_self,
          bv32_add_sub_cancel, list_set_getD_self _ v 0 (by omega),
          list_getD_set_self x u _ 0 hu, list_set_set_self,
          bv32_sub_add_cancel, list_set_getD_self x u 0 hu]

/-- Single-op exact Jacobian-transpose identity (bit-for-bit in `BitVec 32`):
    `⟨xBar, evalRevOpTangent dθ dx op⟩ + ⟨θBar, dθ⟩ = ⟨xBar', dx⟩ + ⟨θBar', dθ⟩`. -/
private theorem evalRevOpAdjoint_exact (nState nParam : Nat) (op : RevAdOp)
    (hok : checkRevAdOp nState nParam op = true)
    (dx xBar : List (BitVec 32)) (dθ θBar : List (BitVec 32))
    (hdx : dx.length = nState) (hxb : xBar.length = nState)
    (hdθ : dθ.length = nParam) (hθb : θBar.length = nParam) :
    dotBv32 xBar (evalRevOpTangent dθ dx op) + dotBv32 θBar dθ =
    dotBv32 (evalRevOpAdjoint xBar θBar op).1 dx +
    dotBv32 (evalRevOpAdjoint xBar θBar op).2 dθ := by
  cases op with
  | addShear dst src c =>
      simp only [checkRevAdOp, Bool.and_eq_true, decide_eq_true_eq] at hok
      simp only [evalRevOpTangent, evalRevOpAdjoint]
      rw [dotBv32_set_right xBar dx dst _ (by omega) (by omega),
          dotBv32_set_left xBar dx src _ (by omega) (by omega)]
      have hm : xBar.getD dst 0 * (BitVec.ofInt 32 c * dx.getD src 0) =
                BitVec.ofInt 32 c * xBar.getD dst 0 * dx.getD src 0 := by
        rw [← BitVec.mul_assoc, BitVec.mul_comm (xBar.getD dst 0) (BitVec.ofInt 32 c)]
      rw [hm]
  | addParam dst pIdx c =>
      simp only [checkRevAdOp, Bool.and_eq_true, decide_eq_true_eq] at hok
      simp only [evalRevOpTangent, evalRevOpAdjoint]
      rw [dotBv32_set_right xBar dx dst _ (by omega) (by omega),
          dotBv32_set_left θBar dθ pIdx _ (by omega) (by omega)]
      have hm : xBar.getD dst 0 * (BitVec.ofInt 32 c * dθ.getD pIdx 0) =
                BitVec.ofInt 32 c * xBar.getD dst 0 * dθ.getD pIdx 0 := by
        rw [← BitVec.mul_assoc, BitVec.mul_comm (xBar.getD dst 0) (BitVec.ofInt 32 c)]
      rw [hm]; exact (bv32_add_comm_r _ _ _).symm
  | addConst dst k =>
      rfl
  | fluxParam u v pIdx c =>
      simp only [checkRevAdOp, Bool.and_eq_true, decide_eq_true_eq] at hok
      simp only [evalRevOpTangent, evalRevOpAdjoint]
      generalize BitVec.ofInt 32 c = cb
      have hlen1 : (dx.set u (dx.getD u 0 - cb * dθ.getD pIdx 0)).length = nState := by
        simp [hdx]
      rw [dotBv32_set_right xBar (dx.set u (dx.getD u 0 - cb * dθ.getD pIdx 0)) v _ (by omega) (by omega),
          dotBv32_set_right_sub xBar dx u _ (by omega) (by omega),
          dotBv32_set_left θBar dθ pIdx _ (by omega) (by omega)]
      have hmul : cb * (xBar.getD v 0 - xBar.getD u 0) * dθ.getD pIdx 0 =
                  xBar.getD v 0 * (cb * dθ.getD pIdx 0) - xBar.getD u 0 * (cb * dθ.getD pIdx 0) := by
        rw [bv32_mul_sub_dist, BitVec.mul_comm cb (xBar.getD v 0), BitVec.mul_comm cb (xBar.getD u 0)]
        have hsub : (xBar.getD v 0 * cb - xBar.getD u 0 * cb) * dθ.getD pIdx 0 =
                    xBar.getD v 0 * cb * dθ.getD pIdx 0 - xBar.getD u 0 * cb * dθ.getD pIdx 0 := by
          have ha : (xBar.getD v 0 * cb - xBar.getD u 0 * cb) * dθ.getD pIdx 0 +
                    xBar.getD u 0 * cb * dθ.getD pIdx 0 =
                    xBar.getD v 0 * cb * dθ.getD pIdx 0 := by
            rw [← BitVec.add_mul, bv32_sub_add_cancel]
          have hb := congrArg (fun z => z - xBar.getD u 0 * cb * dθ.getD pIdx 0) ha
          simpa [bv32_add_sub_cancel] using hb
        rw [hsub, BitVec.mul_assoc, BitVec.mul_assoc]
      rw [hmul]
      exact bv32_flux_adj _ _ _ _

/-- Single-tick joint rewind + adjoint correctness over `ops : List RevAdOp`. -/
private theorem evalRevOpsBwdJoint_sound (nState nParam : Nat) (ops : List RevAdOp)
    (hops : ops.all (checkRevAdOp nState nParam) = true)
    (θ dθ : List (BitVec 32)) (hdθ : dθ.length = nParam) :
    ∀ (x dx xBar θBar : List (BitVec 32)),
      x.length = nState → dx.length = nState →
      xBar.length = nState → θBar.length = nParam →
      let res := evalRevOpsBwdJoint θ ops (evalRevOpsFwd θ ops x) xBar θBar
      res.1 = x ∧
      res.2.1.length = nState ∧
      res.2.2.length = nParam ∧
      dotBv32 xBar (evalRevOpsTangent dθ ops dx) + dotBv32 θBar dθ =
      dotBv32 res.2.1 dx + dotBv32 res.2.2 dθ := by
  induction ops with
  | nil =>
      intro x dx xBar θBar _ _ hxb hθb
      exact ⟨rfl, hxb, hθb, rfl⟩
  | cons op rest ih =>
      simp only [List.all_cons, Bool.and_eq_true] at hops
      intro x dx xBar θBar hx hdx hxb hθb
      have hih := ih hops.2 (evalRevOpFwd θ x op) (evalRevOpTangent dθ dx op) xBar θBar
        (by rw [evalRevOpFwd_length, hx]) (by rw [evalRevOpTangent_length, hdx]) hxb hθb
      simp only [evalRevOpsFwd, evalRevOpsTangent, evalRevOpsBwdJoint]
      rcases hres : evalRevOpsBwdJoint θ rest (evalRevOpsFwd θ rest (evalRevOpFwd θ x op)) xBar θBar with ⟨x1, xBar1, θBar1⟩
      rw [hres] at hih
      dsimp only at hih ⊢
      rcases hih with ⟨hx1, hxb1, hθb1, hdot1⟩
      have hrew : evalRevOpBwd θ x1 op = x := by
        rw [hx1]; exact evalRevOpBwd_evalRevOpFwd nState nParam op hops.1 θ x hx
      have hlenAdj := evalRevOpAdjoint_length xBar1 θBar1 op
      have hdot0 := evalRevOpAdjoint_exact nState nParam op hops.1 dx xBar1 dθ θBar1 hdx hxb1 hdθ hθb1
      refine ⟨hrew, by rw [hlenAdj.1, hxb1], by rw [hlenAdj.2, hθb1], ?_⟩
      rw [hdot1, hdot0]

private theorem evalRevOpsBwdJoint_rewind_only (nState nParam : Nat) (ops : List RevAdOp)
    (hops : ops.all (checkRevAdOp nState nParam) = true) (θ : List (BitVec 32)) :
    ∀ (x xBar θBar : List (BitVec 32)),
      x.length = nState → xBar.length = nState → θBar.length = nParam →
      let res := evalRevOpsBwdJoint θ ops (evalRevOpsFwd θ ops x) xBar θBar
      res.1 = x ∧ res.2.1.length = nState ∧ res.2.2.length = nParam := by
  intro x xBar θBar hx hxb hθb
  have h := evalRevOpsBwdJoint_sound nState nParam ops hops θ (List.replicate nParam 0)
    (by simp) x (List.replicate nState 0) xBar θBar hx (by simp) hxb hθb
  exact ⟨h.1, h.2.1, h.2.2.1⟩

private theorem evalRevRolloutFwd_succ_right (ops : List RevAdOp) (θ : List (BitVec 32))
    (t : Nat) (x : List (BitVec 32)) :
    evalRevRolloutFwd ops θ (t + 1) x = evalRevOpsFwd θ ops (evalRevRolloutFwd ops θ t x) := by
  induction t generalizing x with
  | zero => rfl
  | succ k ih =>
      simp only [evalRevRolloutFwd]
      exact ih (evalRevOpsFwd θ ops x)

private theorem evalRevRolloutTangent_succ_right (ops : List RevAdOp) (dθ : List (BitVec 32))
    (t : Nat) (dx : List (BitVec 32)) :
    evalRevRolloutTangent ops dθ (t + 1) dx = evalRevOpsTangent dθ ops (evalRevRolloutTangent ops dθ t dx) := by
  induction t generalizing dx with
  | zero => rfl
  | succ k ih =>
      simp only [evalRevRolloutTangent]
      exact ih (evalRevOpsTangent dθ ops dx)

private theorem evalRevRolloutTangent_length (ops : List RevAdOp) (dθ : List (BitVec 32))
    (t : Nat) (dx : List (BitVec 32)) :
    (evalRevRolloutTangent ops dθ t dx).length = dx.length := by
  induction t generalizing dx with
  | zero => rfl
  | succ k ih => simp only [evalRevRolloutTangent, ih, evalRevOpsTangent_length]

private theorem evalDeclForwardAD_eq_pair (prog : RevAdProg) (T : Nat)
    (x0 dx0 θ dθ : List (BitVec 32)) :
    evalDeclForwardAD prog T x0 dx0 θ dθ =
    (evalRevRolloutFwd prog.ops θ T x0, evalRevRolloutTangent prog.ops dθ T dx0) := rfl

private theorem dotBv32_zero_left (n : Nat) (v : List (BitVec 32)) :
    dotBv32 (List.replicate n (0 : BitVec 32)) v = 0 := by
  induction n generalizing v with
  | zero => rfl
  | succ k ih =>
      cases v with
      | nil => rfl
      | cons b bs =>
          simp only [List.replicate_succ, dotBv32, ih]
          simp

/-- Multi-tick joint rewind + adjoint induction theorem. -/
private theorem evalRevRolloutBwdJoint_sound (nState nParam : Nat) (ops : List RevAdOp)
    (hops : ops.all (checkRevAdOp nState nParam) = true)
    (θ dθ : List (BitVec 32)) (hdθ : dθ.length = nParam) :
    ∀ (T : Nat) (x0 dx0 yBar θBar : List (BitVec 32)),
      x0.length = nState → dx0.length = nState →
      yBar.length = nState → θBar.length = nParam →
      let res := evalRevRolloutBwdJoint ops θ T (evalRevRolloutFwd ops θ T x0) yBar θBar
      res.1 = x0 ∧
      res.2.1.length = nState ∧
      res.2.2.length = nParam ∧
      dotBv32 yBar (evalRevRolloutTangent ops dθ T dx0) + dotBv32 θBar dθ =
      dotBv32 res.2.1 dx0 + dotBv32 res.2.2 dθ := by
  intro T
  induction T with
  | zero =>
      intro x0 dx0 yBar θBar _ _ hyb hθb
      exact ⟨rfl, hyb, hθb, rfl⟩
  | succ t ih =>
      intro x0 dx0 yBar θBar hx0 hdx0 hyb hθb
      dsimp only
      rw [evalRevRolloutFwd_succ_right, evalRevRolloutTangent_succ_right]
      simp only [evalRevRolloutBwdJoint]
      have h1 := evalRevOpsBwdJoint_sound nState nParam ops hops θ dθ hdθ
        (evalRevRolloutFwd ops θ t x0) (evalRevRolloutTangent ops dθ t dx0) yBar θBar
        (by rw [evalRevRolloutFwd_length, hx0]) (by rw [evalRevRolloutTangent_length, hdx0]) hyb hθb
      rcases hstep : evalRevOpsBwdJoint θ ops (evalRevOpsFwd θ ops (evalRevRolloutFwd ops θ t x0)) yBar θBar with ⟨xMid, xBarMid, θBarMid⟩
      rw [hstep] at h1
      dsimp only at h1 ⊢
      rcases h1 with ⟨hxMid, hxbMid, hθbMid, hdotMid⟩
      rw [hxMid]
      have h2 := ih x0 dx0 xBarMid θBarMid hx0 hdx0 hxbMid hθbMid
      dsimp only at h2
      refine ⟨h2.1, h2.2.1, h2.2.2.1, ?_⟩
      rw [hdotMid, h2.2.2.2]

/-- **Theorem 1 (`reversibleAD_reconstructs_initial_state`)**:
    For EVERY valid `RevAdProg`, EVERY horizon `T : Nat`, EVERY initial state `x0`,
    parameters `θ`, and terminal cotangent `yBar`, running `T` forward ticks in-place
    followed by `T` backward adjoint rewind ticks restores `x0` AND its `fnv1a`
    `stateHash` bit-for-bit with ZERO drift! -/
theorem reversibleAD_reconstructs_initial_state (prog : RevAdProg)
    (hok : checkRevAdProg prog = true) (T : Nat)
    (x0 θ yBar : List (BitVec 32))
    (hx0 : x0.length = prog.nState) (hyb : yBar.length = prog.nState) :
    let res := evalDeclReverseAD prog T x0 θ yBar
    res.1 = x0 ∧ stateHashOfBv32 res.1 = stateHashOfBv32 x0 := by
  simp only [checkRevAdProg, Bool.and_eq_true] at hok
  have hops : prog.ops.all (checkRevAdOp prog.nState prog.nParam) = true := hok.1.1.2
  have h := evalRevRolloutBwdJoint_sound prog.nState prog.nParam prog.ops hops
    θ (List.replicate prog.nParam 0) (by simp)
    T x0 (List.replicate prog.nState 0) yBar (List.replicate prog.nParam 0)
    hx0 (by simp) hyb (by simp)
  dsimp only [evalDeclReverseAD]
  exact ⟨h.1, congrArg stateHashOfBv32 h.1⟩

/-- **Theorem 2 (`reversibleAD_exact_jacobian`)**:
    For EVERY valid `RevAdProg`, EVERY horizon `T : Nat`, EVERY initial state `x0`,
    state tangent `dx0`, parameters `θ`, parameter tangent `dθ`, and terminal cotangent `yBar`:
    the $O(1)$-memory reverse-mode adjoint `(xBar0, θBar)` satisfies the exact discrete
    Jacobian-transpose identity bit-for-bit mod `2^32`:
    `⟨yBar, dxT⟩ = ⟨xBar0, dx0⟩ + ⟨θBar, dθ⟩`. -/
theorem reversibleAD_exact_jacobian (prog : RevAdProg)
    (hok : checkRevAdProg prog = true) (T : Nat)
    (x0 dx0 θ dθ yBar : List (BitVec 32))
    (hx0 : x0.length = prog.nState) (hdx0 : dx0.length = prog.nState)
    (hdθ : dθ.length = prog.nParam) (hyb : yBar.length = prog.nState) :
    let (_, dxT) := evalDeclForwardAD prog T x0 dx0 θ dθ
    let (_, xBar0, θBar) := evalDeclReverseAD prog T x0 θ yBar
    dotBv32 yBar dxT = dotBv32 xBar0 dx0 + dotBv32 θBar dθ := by
  simp only [checkRevAdProg, Bool.and_eq_true] at hok
  have hops : prog.ops.all (checkRevAdOp prog.nState prog.nParam) = true := hok.1.1.2
  rw [evalDeclForwardAD_eq_pair]
  dsimp only [evalDeclReverseAD]
  have h := evalRevRolloutBwdJoint_sound prog.nState prog.nParam prog.ops hops
    θ dθ hdθ T x0 dx0 yBar (List.replicate prog.nParam 0) hx0 hdx0 hyb (by simp)
  dsimp only at h
  have hdot := h.2.2.2
  rw [dotBv32_zero_left] at hdot
  rw [bv32_add_zero] at hdot
  exact hdot

/-- Single-op affine finite-difference identity:
    `evalRevOpFwd (θ + dθ) (x + dx) op = evalRevOpFwd θ x op + evalRevOpTangent dθ dx op`. -/
private theorem evalRevOpFwd_affine (nState nParam : Nat) (op : RevAdOp)
    (hok : checkRevAdOp nState nParam op = true)
    (θ dθ x dx : List (BitVec 32))
    (hθ : θ.length = nParam) (hdθ : dθ.length = nParam)
    (hx : x.length = nState) (hdx : dx.length = nState) :
    evalRevOpFwd (vecAddBv32 θ dθ) (vecAddBv32 x dx) op =
    vecAddBv32 (evalRevOpFwd θ x op) (evalRevOpTangent dθ dx op) := by
  cases op with
  | addShear dst src c =>
      simp only [checkRevAdOp, Bool.and_eq_true, decide_eq_true_eq] at hok
      simp only [evalRevOpFwd, evalRevOpTangent]
      rw [vecAddBv32_getD x dx (by omega) dst (by omega),
          vecAddBv32_getD x dx (by omega) src (by omega),
          vecAddBv32_set x dx (by omega) dst,
          BitVec.mul_add]
      congr 1; exact bv32_ring_rearr _ _ _ _
  | addParam dst pIdx c =>
      simp only [checkRevAdOp, Bool.and_eq_true, decide_eq_true_eq] at hok
      simp only [evalRevOpFwd, evalRevOpTangent]
      rw [vecAddBv32_getD x dx (by omega) dst (by omega),
          vecAddBv32_getD θ dθ (by omega) pIdx (by omega),
          vecAddBv32_set x dx (by omega) dst,
          BitVec.mul_add]
      congr 1; exact bv32_ring_rearr _ _ _ _
  | addConst dst k =>
      simp only [checkRevAdOp, Bool.and_eq_true, decide_eq_true_eq] at hok
      simp only [evalRevOpFwd, evalRevOpTangent]
      rw [vecAddBv32_getD x dx (by omega) dst (by omega)]
      have hset : vecAddBv32 (x.set dst (x.getD dst 0 + BitVec.ofInt 32 k)) (dx.set dst (dx.getD dst 0)) =
          (vecAddBv32 x dx).set dst ((x.getD dst 0 + BitVec.ofInt 32 k) + dx.getD dst 0) :=
        vecAddBv32_set x dx (by omega) dst _ _
      rw [list_set_getD_self dx dst 0 (by omega)] at hset
      rw [hset]
      congr 1; exact (bv32_add_mid _ _ _).symm
  | fluxParam u v pIdx c =>
      simp only [checkRevAdOp, Bool.and_eq_true, decide_eq_true_eq] at hok
      simp only [evalRevOpFwd, evalRevOpTangent]
      rw [vecAddBv32_getD θ dθ (by omega) pIdx (by omega),
          vecAddBv32_getD x dx (by omega) u (by omega),
          BitVec.mul_add, bv32_sub_add_pair, ← vecAddBv32_set x dx (by omega) u]
      have hl1 : (x.set u (x.getD u 0 - BitVec.ofInt 32 c * θ.getD pIdx 0)).length = nState := by simp [hx]
      have hl2 : (dx.set u (dx.getD u 0 - BitVec.ofInt 32 c * dθ.getD pIdx 0)).length = nState := by simp [hdx]
      rw [vecAddBv32_getD _ _ (by omega) v (by omega), vecAddBv32_set _ _ (by omega) v]
      congr 1; exact bv32_ring_rearr _ _ _ _

private theorem evalRevOpsFwd_affine (nState nParam : Nat) (ops : List RevAdOp)
    (hops : ops.all (checkRevAdOp nState nParam) = true)
    (θ dθ : List (BitVec 32)) (hθ : θ.length = nParam) (hdθ : dθ.length = nParam) :
    ∀ x dx, x.length = nState → dx.length = nState →
      evalRevOpsFwd (vecAddBv32 θ dθ) ops (vecAddBv32 x dx) =
      vecAddBv32 (evalRevOpsFwd θ ops x) (evalRevOpsTangent dθ ops dx) := by
  induction ops with
  | nil => intro _ _ _ _; rfl
  | cons op rest ih =>
      simp only [List.all_cons, Bool.and_eq_true] at hops
      intro x dx hx hdx
      simp only [evalRevOpsFwd, evalRevOpsTangent]
      rw [evalRevOpFwd_affine nState nParam op hops.1 θ dθ x dx hθ hdθ hx hdx]
      exact ih hops.2 _ _ (by rw [evalRevOpFwd_length, hx]) (by rw [evalRevOpTangent_length, hdx])

private theorem evalRevRolloutFwd_affine (nState nParam : Nat) (ops : List RevAdOp)
    (hops : ops.all (checkRevAdOp nState nParam) = true)
    (θ dθ : List (BitVec 32)) (hθ : θ.length = nParam) (hdθ : dθ.length = nParam) :
    ∀ T x dx, x.length = nState → dx.length = nState →
      evalRevRolloutFwd ops (vecAddBv32 θ dθ) T (vecAddBv32 x dx) =
      vecAddBv32 (evalRevRolloutFwd ops θ T x) (evalRevRolloutTangent ops dθ T dx) := by
  intro T
  induction T with
  | zero => intro _ _ _ _; rfl
  | succ t ih =>
      intro x dx hx hdx
      simp only [evalRevRolloutFwd, evalRevRolloutTangent]
      rw [evalRevOpsFwd_affine nState nParam ops hops θ dθ hθ hdθ x dx hx hdx]
      exact ih _ _ (by rw [evalRevOpsFwd_length, hx]) (by rw [evalRevOpsTangent_length, hdx])

/-- **Corollary (`reversibleAD_matches_finite_diff`)**:
    Primal discrete finite differences `f_T(x0 + dx0, θ + dθ) - f_T(x0, θ)` equal
    `evalDeclForwardAD`'s tangent `dxT` bit-for-bit, and therefore contract with `yBar`
    identically to the $O(1)$-memory reverse-mode adjoint `(xBar0, θBar)`! -/
theorem reversibleAD_matches_finite_diff (prog : RevAdProg)
    (hok : checkRevAdProg prog = true) (T : Nat)
    (x0 dx0 θ dθ yBar : List (BitVec 32))
    (hx0 : x0.length = prog.nState) (hdx0 : dx0.length = prog.nState)
    (hθ : θ.length = prog.nParam) (hdθ : dθ.length = prog.nParam)
    (hyb : yBar.length = prog.nState) :
    let xT := evalRevRolloutFwd prog.ops θ T x0
    let xT_pert := evalRevRolloutFwd prog.ops (vecAddBv32 θ dθ) T (vecAddBv32 x0 dx0)
    let (_, xBar0, θBar) := evalDeclReverseAD prog T x0 θ yBar
    dotBv32 yBar (vecSubBv32 xT_pert xT) = dotBv32 xBar0 dx0 + dotBv32 θBar dθ := by
  have hok0 := hok
  simp only [checkRevAdProg, Bool.and_eq_true] at hok0
  have hops : prog.ops.all (checkRevAdOp prog.nState prog.nParam) = true := hok0.1.1.2
  dsimp only
  rw [evalRevRolloutFwd_affine prog.nState prog.nParam prog.ops hops θ dθ hθ hdθ T x0 dx0 hx0 hdx0]
  rw [vecSubBv32_vecAddBv32_cancel _ _ (by rw [evalRevRolloutFwd_length, evalRevRolloutTangent_length, hx0, hdx0])]
  have hjac := reversibleAD_exact_jacobian prog hok T x0 dx0 θ dθ yBar hx0 hdx0 hdθ hyb
  rw [evalDeclForwardAD_eq_pair] at hjac
  exact hjac

/-! ## 5. `LandauerTape` Non-Bijective / `xorEq` / `RevAdOp` Rewind Extension -/

/-- Extended step unifying zero-tape bijective `RevAdOp` shears, zero-tape `xorEq` shears,
    and `LandauerTape`-recorded non-bijective overwrites (pushing previous cell value onto
    `tape` for exact bit-for-bit rewind). -/
inductive LandauerStepOp where
  | revAd (op : RevAdOp)
  | xorShear (dst src : Nat)
  | overwrite (dst : Nat) (newVal : BitVec 32)
  deriving Repr, DecidableEq

def checkLandauerStepOp (nState nParam : Nat) : LandauerStepOp → Bool
  | .revAd op => checkRevAdOp nState nParam op
  | .xorShear dst src => decide (dst < nState ∧ src < nState ∧ dst ≠ src)
  | .overwrite dst _ => decide (dst < nState)

def evalLandauerFwd (θ x : List (BitVec 32)) (tape : List (BitVec 32)) :
    LandauerStepOp → List (BitVec 32) × List (BitVec 32)
  | .revAd op => (evalRevOpFwd θ x op, tape)
  | .xorShear dst src =>
      (x.set dst (x.getD dst 0 ^^^ x.getD src 0), tape)
  | .overwrite dst newVal =>
      (x.set dst newVal, x.getD dst 0 :: tape)

def evalLandauerBwd (θ x : List (BitVec 32)) (tape : List (BitVec 32)) :
    LandauerStepOp → List (BitVec 32) × List (BitVec 32)
  | .revAd op => (evalRevOpBwd θ x op, tape)
  | .xorShear dst src =>
      (x.set dst (x.getD dst 0 ^^^ x.getD src 0), tape)
  | .overwrite dst _ =>
      match tape with
      | old :: rest => (x.set dst old, rest)
      | [] => (x, [])

def evalLandauerOpsFwd (θ : List (BitVec 32)) :
    List LandauerStepOp → List (BitVec 32) → List (BitVec 32) →
    List (BitVec 32) × List (BitVec 32)
  | [], x, tape => (x, tape)
  | op :: rest, x, tape =>
      let (x1, tape1) := evalLandauerFwd θ x tape op
      evalLandauerOpsFwd θ rest x1 tape1

def evalLandauerOpsBwd (θ : List (BitVec 32)) :
    List LandauerStepOp → List (BitVec 32) → List (BitVec 32) →
    List (BitVec 32) × List (BitVec 32)
  | [], x, tape => (x, tape)
  | op :: rest, x, tape =>
      let (x1, tape1) := evalLandauerOpsBwd θ rest x tape
      evalLandauerBwd θ x1 tape1 op

private theorem evalLandauerFwd_length (θ x tape : List (BitVec 32)) (op : LandauerStepOp) :
    (evalLandauerFwd θ x tape op).1.length = x.length := by
  cases op with
  | revAd rop => exact evalRevOpFwd_length θ x rop
  | xorShear _ _ => simp [evalLandauerFwd]
  | overwrite _ _ => simp [evalLandauerFwd]

/-- **Theorem (`landauerTape_reconstructs_initial_state`)**:
    Bijective `RevAdOp` shears (zero tape cost!), `xorEq` shears (zero tape cost!), and
    `LandauerTape`-recorded non-bijective overwrites all restore `(x, tape)` bit-for-bit on
    backward rewind! -/
theorem landauerTape_reconstructs_initial_state (nState nParam : Nat) (op : LandauerStepOp)
    (hok : checkLandauerStepOp nState nParam op = true)
    (θ x tape : List (BitVec 32)) (hx : x.length = nState) :
    let (x1, tape1) := evalLandauerFwd θ x tape op
    evalLandauerBwd θ x1 tape1 op = (x, tape) := by
  cases op with
  | revAd rop =>
      simp only [checkLandauerStepOp] at hok
      simp only [evalLandauerFwd, evalLandauerBwd]
      rw [evalRevOpBwd_evalRevOpFwd nState nParam rop hok θ x hx]
  | xorShear dst src =>
      simp only [checkLandauerStepOp, decide_eq_true_eq] at hok
      simp only [evalLandauerFwd, evalLandauerBwd]
      rw [list_getD_set_self x dst _ 0 (by omega), list_getD_set_ne x dst src _ 0 hok.2.2,
          list_set_set_self]
      have hxor : (x.getD dst 0 ^^^ x.getD src 0) ^^^ x.getD src 0 = x.getD dst 0 := by
        rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]
      rw [hxor, list_set_getD_self x dst 0 (by omega)]
  | overwrite dst nv =>
      simp only [checkLandauerStepOp, decide_eq_true_eq] at hok
      simp only [evalLandauerFwd, evalLandauerBwd, list_set_set_self, list_set_getD_self x dst 0 (by omega)]

/-- Every sequence of valid `RevAdOp`s embedded into `LandauerStepOp` incurs ZERO tape growth
    (`tape1 = tape`), produces the exact same forward state as `evalRevOpsFwd`, and rewinds
    bit-for-bit to `(x, tape)`. -/
theorem landauerTape_revAd_zero_tape (nState nParam : Nat) (ops : List RevAdOp)
    (hops : ops.all (checkRevAdOp nState nParam) = true)
    (θ x tape : List (BitVec 32)) (hx : x.length = nState) :
    let lops := ops.map LandauerStepOp.revAd
    let (x1, tape1) := evalLandauerOpsFwd θ lops x tape
    x1 = evalRevOpsFwd θ ops x ∧
    tape1 = tape ∧
    evalLandauerOpsBwd θ lops x1 tape1 = (x, tape) := by
  induction ops generalizing x tape with
  | nil => exact ⟨rfl, rfl, rfl⟩
  | cons op rest ih =>
      simp only [List.all_cons, Bool.and_eq_true] at hops
      simp only [List.map_cons, evalLandauerOpsFwd, evalLandauerFwd, evalRevOpsFwd, evalLandauerOpsBwd]
      have hih := ih hops.2 (evalRevOpFwd θ x op) tape (by rw [evalRevOpFwd_length, hx])
      dsimp only at hih
      rcases hfwd : evalLandauerOpsFwd θ (rest.map LandauerStepOp.revAd) (evalRevOpFwd θ x op) tape with ⟨x1, t1⟩
      rw [hfwd] at hih
      dsimp only at hih ⊢
      refine ⟨hih.1, hih.2.1, ?_⟩
      rw [hih.2.2]
      simp only [evalLandauerBwd]
      rw [evalRevOpBwd_evalRevOpFwd nState nParam op hops.1 θ x hx]

/-! ## 6. Fail-Closed `.Wrela 2.0` Reversible AD Extractor (`extractRevAdFromDecl`) & Seam A -/

/-- Lookup table mapping `(fieldName, elemIdx)` to either `Sum.inl stateSlot` or `Sum.inr paramSlot`. -/
structure AdSlotInfo where
  stateFields : List (String × Nat × Nat × Int) -- (name, baseSlot, card, initVal)
  paramFields : List (String × Nat × Nat × Int) -- (name, baseSlot, card, initVal)
  nState : Nat
  nParam : Nat
  deriving Repr

def AdSlotInfo.lookupState (info : AdSlotInfo) (fn : String) : Option (Nat × Nat) :=
  (info.stateFields.find? (fun t => t.1 == fn)).map (fun t => (t.2.1, t.2.2.1))

def AdSlotInfo.lookupParam (info : AdSlotInfo) (fn : String) : Option (Nat × Nat) :=
  (info.paramFields.find? (fun t => t.1 == fn)).map (fun t => (t.2.1, t.2.2.1))

/-- Byte offsets `[baseOff, baseOff + 4, ..., baseOff + 4*(rem - 1)]`. -/
def adFieldByteOffs (baseOff : Nat) : Nat → Nat → List Nat
  | _, 0 => []
  | i, r + 1 => (baseOff + 4 * i) :: adFieldByteOffs baseOff (i + 1) r

/-- Linear contiguous byte offsets `[baseOff, baseOff + 4, ..., baseOff + 4*(n - 1)]`. -/
def adLinearOffs (baseOff n : Nat) : List Nat :=
  adFieldByteOffs baseOff 0 n

/-- Flatten all 32-bit cell byte offsets for a list of `(fieldName, baseSlot, card, initVal)` entries. -/
def adFieldsByteOffs (sm : DeclSlotMap) : List (String × Nat × Nat × Int) → List Nat
  | [] => []
  | (fn, _, card, _) :: rest =>
      match sm.lookupField fn with
      | some fs => adFieldByteOffs fs.off 0 card ++ adFieldsByteOffs sm rest
      | none => adFieldsByteOffs sm rest

/-- Read a list of 32-bit cells from `mem` segment `seg` at the given byte offsets. -/
def readCellsAtOffs (mem : Mem) (seg : Segment) : List Nat → Option (List (BitVec 32))
  | [] => some []
  | off :: rest =>
      match declReadI32 mem seg off, readCellsAtOffs mem seg rest with
      | some v, some vs => some (BitVec.ofNat 32 v.toNat :: vs)
      | _, _ => none

/-- Decidable check verifying that every state and parameter cell in `info` maps to a unique,
    in-bounds, pairwise 4-byte-disjoint cell in `state` (`≥ 4`, disjoint from tick slot `0`),
    with non-overflowing byte offsets `< 2^31` and exact index alignment with `adFieldsByteOffs`. -/
def adSlotOffsOk (sm : DeclSlotMap) (info : AdSlotInfo) (stateBytes : Nat) : Bool :=
  let sOffs := adFieldsByteOffs sm info.stateFields
  let pOffs := adFieldsByteOffs sm info.paramFields
  let allOffs := sOffs ++ pOffs
  decide (sOffs.length = info.nState ∧ pOffs.length = info.nParam) &&
  allOffs.all (fun o => decide (4 ≤ o ∧ o + 4 ≤ stateBytes)) &&
  (List.range allOffs.length).all (fun i =>
    (List.range allOffs.length).all (fun j =>
      if i == j then true
      else
        let oi := allOffs.getD i 0
        let oj := allOffs.getD j 0
        decide (oi + 4 ≤ oj ∨ oj + 4 ≤ oi))) &&
  info.stateFields.all (fun (fn, base, card, _) =>
    !info.paramFields.any (fun p => p.1 == fn) &&
    match sm.lookupField fn with
    | some fs =>
        decide (0 < card ∧ fs.card = card ∧ base + card ≤ info.nState ∧
          fs.off + 4 * fs.card < 2147483648) &&
        (List.range card).all (fun i => decide (sOffs.getD (base + i) 0 = fs.off + 4 * i))
    | none => false) &&
  info.paramFields.all (fun (fn, base, card, _) =>
    match sm.lookupField fn with
    | some fs =>
        decide (0 < card ∧ fs.card = card ∧ base + card ≤ info.nParam ∧
          fs.off + 4 * fs.card < 2147483648) &&
        (List.range card).all (fun i => decide (pOffs.getD (base + i) 0 = fs.off + 4 * i))
    | none => false)

/-- Collect all field names mutated in `List DynStmt` (fail-closed on fuel 0). -/
def collectWrittenFields : Nat → List DynStmt → Option (List String)
  | 0, _ => none
  | _, [] => some []
  | fuel + 1, st :: rest =>
      match collectWrittenFields fuel rest with
      | none => none
      | some wrRest =>
          match st with
          | .shear (.fieldT fn _) .addEq _ => some (fn :: wrRest)
          | .flux fn _ _ _ => some (fn :: wrRest)
          | .forEach _ _ body =>
              (collectWrittenFields fuel body).map (fun b => b ++ wrRest)
          | .forEdge _ _ _ body =>
              (collectWrittenFields fuel body).map (fun b => b ++ wrRest)
          | _ => none -- fail closed on letS, entity/var shear, xorEq, spawn, retire, channels

/-- Evaluate a static non-negative integer index expression under loop-index environment `idxEnv`,
    rejecting any variable shadowed by an `initial_<field>` constant. -/
def evalStaticIdx (sm : DeclSlotMap) (idxEnv : List (String × Nat)) : DeclExpr → Option Nat
  | .lit n => if n < 2147483648 then some n else none
  | .var x =>
      if (sm.lookupInitialFieldConst x).isSome then none
      else (idxEnv.find? (fun pr => pr.1 == x)).map Prod.snd
  | _ => none

/-- Linear atom extracted from a RHS `DeclExpr`:
    - `Sum.inl (Sum.inl stateSlot, coeff)` -> `coeff * x[stateSlot]`
    - `Sum.inl (Sum.inr paramSlot, coeff)` -> `coeff * θ[paramSlot]`
    - `Sum.inr k` -> constant `k`. -/
abbrev AdLinearAtom := Sum (Sum Nat Nat × Int) Int

/-- Extract a strictly bit-exact atomic RHS (`lit n` or `indexGet fn idxE`) from `DeclExpr`.
    Rejects saturating `.binop`/`.unop` RHS expressions so that extracted `RevAdOp`s match
    `evalDeclStep` bit-for-bit across ALL `2^32` 32-bit cell values! -/
def extractLinearAtoms (sm : DeclSlotMap) (info : AdSlotInfo) (idxEnv : List (String × Nat)) :
    Nat → DeclExpr → Option (List AdLinearAtom)
  | 0, _ => none
  | _ + 1, e =>
      match e with
      | .lit n =>
          if n ≤ maxAdCoeff.toNat then some [.inr (Int.ofNat n)] else none
      | .indexGet fn idxE =>
          match evalStaticIdx sm idxEnv idxE with
          | none => none
          | some idx =>
              match info.lookupState fn with
              | some (base, card) =>
                  if idx < card then some [.inl (.inl (base + idx), 1)] else none
              | none =>
                  match info.lookupParam fn with
                  | some (base, card) =>
                      if idx < card then some [.inl (.inr (base + idx), 1)] else none
                  | none => none
      | _ => none

/-- Convert extracted linear atoms targeting `dstSlot` (`shear dst += atoms`) into `List RevAdOp`. -/
def atomsToShearOps (dstSlot : Nat) : List AdLinearAtom → Option (List RevAdOp)
  | [] => some []
  | atom :: rest =>
      match atomsToShearOps dstSlot rest with
      | none => none
      | some opsRest =>
          match atom with
          | .inl (.inl srcSlot, c) =>
              if srcSlot == dstSlot then none -- reject non-bijective self-shear!
              else some (.addShear dstSlot srcSlot c :: opsRest)
          | .inl (.inr pSlot, c) =>
              some (.addParam dstSlot pSlot c :: opsRest)
          | .inr k =>
              some (.addConst dstSlot k :: opsRest)

/-- Convert extracted linear atoms for `flux f[u -> v] = atoms` into `List RevAdOp`. -/
def atomsToFluxOps (uSlot vSlot : Nat) : List AdLinearAtom → Option (List RevAdOp)
  | [] => some []
  | atom :: rest =>
      match atomsToFluxOps uSlot vSlot rest with
      | none => none
      | some opsRest =>
          match atom with
          | .inl (.inl srcSlot, c) =>
              if srcSlot == uSlot || srcSlot == vSlot then none -- reject non-bijective self-flux!
              else some (.addShear uSlot srcSlot (-c) :: .addShear vSlot srcSlot c :: opsRest)
          | .inl (.inr pSlot, c) =>
              some (.fluxParam uSlot vSlot pSlot c :: opsRest)
          | .inr k =>
              some (.addConst uSlot (-k) :: .addConst vSlot k :: opsRest)

/-- Unroll a `forEach` / `forEdge` loop over `0 .. card - 1` into `List RevAdOp`. -/
def unrollAdLoop (stepFn : Nat → Option (List RevAdOp)) : Nat → Nat → Option (List RevAdOp)
  | 0, _ => some []
  | rem + 1, cur =>
      match stepFn cur, unrollAdLoop stepFn rem (cur + 1) with
      | some a, some b => some (a ++ b)
      | _, _ => none

/-- Extract `List RevAdOp` from `List DynStmt` under static loop-index environment `idxEnv`. -/
def extractOpsFromDynStmts (sm : DeclSlotMap) (info : AdSlotInfo) :
    Nat → List (String × Nat) → List DynStmt → Option (List RevAdOp)
  | 0, _, _ => none
  | _, _, [] => some []
  | fuel + 1, idxEnv, st :: rest =>
      match extractOpsFromDynStmts sm info fuel idxEnv rest with
      | none => none
      | some restOps =>
          match st with
          | .shear (.fieldT fn idxVar) .addEq rhs =>
              match info.lookupState fn, evalStaticIdx sm idxEnv (.var idxVar),
                    extractLinearAtoms sm info idxEnv fuel rhs with
              | some (base, card), some idx, some atoms =>
                  if idx < card then
                    let dstSlot := base + idx
                    (atomsToShearOps dstSlot atoms).map (fun ops => ops ++ restOps)
                  else none
              | _, _, _ => none
          | .flux fn uVar vVar rhs =>
              match info.lookupState fn, evalStaticIdx sm idxEnv (.var uVar),
                    evalStaticIdx sm idxEnv (.var vVar),
                    extractLinearAtoms sm info idxEnv fuel rhs with
              | some (base, card), some iu, some iv, some atoms =>
                  if iu < card && iv < card then
                    let uSlot := base + iu
                    let vSlot := base + iv
                    (atomsToFluxOps uSlot vSlot atoms).map (fun ops => ops ++ restOps)
                  else none
              | _, _, _, _ => none
          | .forEach v dom body =>
              if (sm.lookupInitialFieldConst v).isSome || idxEnv.any (fun pr => pr.1 == v) then none
              else
                match sm.domainCard dom with
                | some card =>
                    if card == 0 || card > 64 then none
                    else
                      (unrollAdLoop (fun i => extractOpsFromDynStmts sm info fuel ((v, i) :: idxEnv) body) card 0).map
                        (fun ops => ops ++ restOps)
                | none => none
          | .forEdge u v dom body =>
              if u == v || (sm.lookupInitialFieldConst u).isSome || (sm.lookupInitialFieldConst v).isSome ||
                 idxEnv.any (fun pr => pr.1 == u || pr.1 == v) then none
              else
                match sm.neighborBaseOf dom with
                | some (base, rad) =>
                    match sm.domainCard base with
                    | some card =>
                        if card == 0 || card > 64 || card + rad ≥ 2147483648 then none
                        else
                          (unrollAdLoop (fun ui =>
                            let vi := (ui + rad) % card
                            extractOpsFromDynStmts sm info fuel ((v, vi) :: (u, ui) :: idxEnv) body) card 0).map
                            (fun ops => ops ++ restOps)
                    | none => none
                | none => none
          | _ => none

/-- Extract linear probe weights `yBar` from a `probeDecl`:
    - When `lossProbe? = some targetName`: requires a UNIQUE `probeDecl` with `pd.name == targetName`,
      matching `reduce(+, 0, for/map c: Dom => f[c])` over `f`'s declared index domain `fs.indexSet`
      with `(sm.lookupInitialFieldConst c).isNone` and `f` a state field. Fails closed (`none`) otherwise!
    - When `lossProbe? = none`: selects the first matching linear state `probeDecl` (if any),
      or defaults to all-1s over state slots. -/
def extractLossWeights (p : DeclProg) (sm : DeclSlotMap) (info : AdSlotInfo)
    (lossProbe? : Option String := none) : Option (List Int) :=
  let matchProbe (pd : ProbeDecl) : Option (List Int) :=
    match pd.expr with
    | .soacReduce .add (.lit 0) (.forExpr cVar dom (.indexGet fn (.var v)))
    | .soacReduce .add (.lit 0) (.soacMap cVar dom (.indexGet fn (.var v))) =>
        if cVar == v && (sm.lookupInitialFieldConst cVar).isNone then
          match sm.lookupField fn, info.lookupState fn with
          | some fs, some (base, card) =>
              if dom == fs.indexSet && card == fs.card && card > 0 then
                some ((List.range info.nState).map fun i =>
                  if base ≤ i && i < base + card then (1 : Int) else 0)
              else none
          | _, _ => none
        else none
    | _ => none
  match lossProbe? with
  | some targetName =>
      let matching := p.items.filterMap fun it =>
        match it with
        | .probeDecl pd => if pd.name == targetName then some pd else none
        | _ => none
      match matching with
      | [pd] => matchProbe pd
      | _ => none
  | none =>
      let found := p.items.findSome? fun it =>
        match it with
        | .probeDecl pd => matchProbe pd
        | _ => none
      some (found.getD (List.replicate info.nState (1 : Int)))

/-- Build `AdSlotInfo` partitioning `sm.fields` into state fields (written in `dynamics`)
    and read-only parameter fields (never written in `dynamics`). -/
def buildAdSlotInfo (sm : DeclSlotMap) (written : List String) : AdSlotInfo :=
  sm.fields.foldl (fun acc fs =>
    if written.contains fs.name then
      { acc with
        stateFields := acc.stateFields ++ [(fs.name, acc.nState, fs.card, Int.ofNat fs.initVal)]
        nState := acc.nState + fs.card }
    else
      { acc with
        paramFields := acc.paramFields ++ [(fs.name, acc.nParam, fs.card, Int.ofNat fs.initVal)]
        nParam := acc.nParam + fs.card })
    { stateFields := [], paramFields := [], nState := 0, nParam := 0 }

/-- Expand initial values of a field list into a flat `List Int`. -/
def expandInitVals : List (String × Nat × Nat × Int) → List Int
  | [] => []
  | (_, _, card, iv) :: rest => List.replicate card iv ++ expandInitVals rest

/-- Internal extraction helper returning `(L_decl, sm, info, prog)` so Seam A theorems can
    directly reference the extracted `DeclSlotMap` and `AdSlotInfo`. -/
def extractRevAdWithInfo (p : DeclProg) (lossProbe? : Option String := none) :
    Option (MemoryLayout × DeclSlotMap × AdSlotInfo × RevAdProg) :=
  if !checkDeclProg p then none
  else
    match layoutOfDecl p with
    | none => none
    | some (L_decl, sm) =>
        if !allFieldsIsolated sm then none
        else
          let dyns := p.items.filterMap fun it =>
            match it with | .dynamicsDecl d => some d | _ => none
          let clocksOk := dyns.all fun d =>
            match sm.lookupClock d.clk with
            | some ci => ci.rate == .rate1x && !dynStmtsNeedsSnapshot d.body
            | none => false
          if dyns.isEmpty || !clocksOk then none
          else
            let allStmts := dyns.foldl (fun acc d => acc ++ d.body) []
            match collectWrittenFields 64 allStmts with
            | none => none
            | some written =>
                let info := buildAdSlotInfo sm written
                if !adSlotOffsOk sm info L_decl.stateBytes then none
                else
                  match extractOpsFromDynStmts sm info 64 [] allStmts,
                        extractLossWeights p sm info lossProbe? with
                  | some ops, some lw =>
                      let prog : RevAdProg :=
                        { nState := info.nState
                          nParam := info.nParam
                          ops := ops
                          initState := expandInitVals info.stateFields
                          initParams := expandInitVals info.paramFields
                          lossWeights := lw }
                      if checkRevAdProg prog then some (L_decl, sm, info, prog) else none
                  | _, _ => none

/-- **Fail-closed `.Wrela 2.0` Reversible AD Extractor (`extractRevAdFromDecl`)**:
    Requires `checkDeclProg p = true`, valid `layoutOfDecl p`, `allFieldsIsolated sm`,
    `adSlotOffsOk`, `.rate1x` clocks on all `dynamics` blocks, zero `prev` snapshots,
    strictly bit-exact atomic reversible `shear +=` / `flux` updates, and (when `lossProbe? = some P`)
    a unique valid linear state `probe P`. Validates `checkRevAdProg prog = true`. -/
def extractRevAdFromDecl (p : DeclProg) (lossProbe? : Option String := none) : Option RevAdProg :=
  (extractRevAdWithInfo p lossProbe?).map (fun (_, _, _, prog) => prog)

/-! ### Seam A Formal Proof: `extractRevAdFromDecl_matches_evalDeclStep` -/

private theorem declReadI32_toNat_lt (mem : Mem) (seg : Segment) (off : Nat) (v : BitVec 128)
    (h : declReadI32 mem seg off = some v) : v.toNat < 4294967296 := by
  unfold declReadI32 at h
  dsimp only at h
  split at h
  · injection h with hv; subst hv
    unfold decodeScalar Val.maskToWidth
    simp only [Ty.sizeOf, BitVec.toNat_ofNat]
    have hlt : decodeLE (List.map UInt8.toNat (List.take 4 (byteList (ofBytesList (List.take 4 (List.drop off (byteList (getSeg mem seg)))))))) % 2 ^ 128 % 2 ^ 32 < 2 ^ 32 :=
      Nat.mod_lt _ (by decide)
    rw [Nat.mod_eq_of_lt (by omega : _ % 2 ^ 128 % 2 ^ 32 < 2 ^ 128)]
    omega
  · simp at h

private theorem declReadI32_exists (mem : Mem) (seg : Segment) (off : Nat)
    (h : off + 4 ≤ (byteList (getSeg mem seg)).length) :
    ∃ v, declReadI32 mem seg off = some v := by
  unfold declReadI32
  dsimp only
  simp only [h, ↓reduceIte]
  exact ⟨_, rfl⟩

private theorem declWriteI32_exists (mem : Mem) (seg : Segment) (off : Nat) (v : BitVec 128)
    (h : off + 4 ≤ (byteList (getSeg mem seg)).length) :
    ∃ m2, declWriteI32 mem seg off v = some m2 := by
  unfold declWriteI32
  dsimp only
  simp only [h, ↓reduceIte]
  exact ⟨_, rfl⟩

private theorem readCellsAtOffs_length (mem : Mem) (seg : Segment) (offs : List Nat)
    (xs : List (BitVec 32)) (h : readCellsAtOffs mem seg offs = some xs) :
    xs.length = offs.length := by
  induction offs generalizing xs with
  | nil => simp [readCellsAtOffs] at h; subst h; rfl
  | cons o rest ih =>
      simp only [readCellsAtOffs] at h
      cases hr : declReadI32 mem seg o with
      | none => simp [hr] at h
      | some v =>
          rw [hr] at h
          cases htail : readCellsAtOffs mem seg rest with
          | none => simp [htail] at h
          | some vs =>
              rw [htail] at h
              injection h with hx; subst hx
              simp only [List.length_cons, ih vs htail]

private theorem readCellsAtOffs_getD (mem : Mem) (seg : Segment) (offs : List Nat)
    (xs : List (BitVec 32)) (h : readCellsAtOffs mem seg offs = some xs) :
    ∀ k, k < offs.length →
      ∃ v, declReadI32 mem seg (offs.getD k 0) = some v ∧
        xs.getD k 0 = BitVec.ofNat 32 v.toNat := by
  induction offs generalizing xs with
  | nil => intro k hk; simp at hk
  | cons o rest ih =>
      simp only [readCellsAtOffs] at h
      cases hr : declReadI32 mem seg o with
      | none => simp [hr] at h
      | some v =>
          rw [hr] at h
          cases htail : readCellsAtOffs mem seg rest with
          | none => simp [htail] at h
          | some vs =>
              rw [htail] at h
              injection h with hx; subst hx
              intro k hk
              cases k with
              | zero => exact ⟨v, hr, rfl⟩
              | succ m =>
                  simp only [List.getD_cons_succ]
                  exact ih vs htail m (by simp at hk; omega)

private theorem readCellsAtOffs_write_disj (m m2 : Mem) (offW : Nat) (v : BitVec 128)
    (offs : List Nat) (hw : declWriteI32 m .state offW v = some m2)
    (hdisj : ∀ o ∈ offs, offW + 4 ≤ o ∨ o + 4 ≤ offW) :
    readCellsAtOffs m2 .state offs = readCellsAtOffs m .state offs := by
  induction offs with
  | nil => rfl
  | cons o rest ih =>
      simp only [readCellsAtOffs]
      rw [declReadI32_writeI32_disj m m2 offW o v hw (hdisj o (by simp))]
      rw [ih (fun o' ho' => hdisj o' (by simp [ho']))]

private theorem readCellsAtOffs_write_at (m m2 : Mem) (offW : Nat) (v : BitVec 128)
    (offs : List Nat) (xs : List (BitVec 32)) (k : Nat)
    (hw : declWriteI32 m .state offW v = some m2)
    (hxs : readCellsAtOffs m .state offs = some xs)
    (hk : k < offs.length)
    (hoff : offs.getD k 0 = offW)
    (hdisj : ∀ j, j < offs.length → j ≠ k →
      offW + 4 ≤ offs.getD j 0 ∨ offs.getD j 0 + 4 ≤ offW) :
    readCellsAtOffs m2 .state offs = some (xs.set k (BitVec.ofNat 32 v.toNat)) := by
  induction offs generalizing xs k with
  | nil => simp at hk
  | cons o rest ih =>
      simp only [readCellsAtOffs] at hxs ⊢
      cases hr : declReadI32 m .state o with
      | none => simp [hr] at hxs
      | some v0 =>
          rw [hr] at hxs
          cases htail : readCellsAtOffs m .state rest with
          | none => simp [htail] at hxs
          | some vs =>
              rw [htail] at hxs
              injection hxs with hxeq; subst hxeq
              cases k with
              | zero =>
                  simp only [List.getD_cons_zero] at hoff
                  subst hoff
                  rw [declReadI32_writeI32_same m m2 o v hw]
                  have hrestDisj : ∀ o' ∈ rest, o + 4 ≤ o' ∨ o' + 4 ≤ o := by
                    intro o' ho'
                    rcases List.getElem_of_mem ho' with ⟨j, hj, rfl⟩
                    have hd := hdisj (j + 1) (by simp; omega) (by omega)
                    simpa [List.getD_cons_succ, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hj] using hd
                  rw [readCellsAtOffs_write_disj m m2 o v rest hw hrestDisj, htail]
                  simp only [List.set_cons_zero, Option.some.injEq, List.cons.injEq, and_true]
                  apply BitVec.eq_of_toNat_eq
                  simp only [Val.maskToWidth, BitVec.toNat_ofNat]
                  rw [Nat.mod_eq_of_lt (by omega : v.toNat % 2 ^ 32 < 2 ^ 128), Nat.mod_mod]
              | succ m' =>
                  have hd0 : offW + 4 ≤ o ∨ o + 4 ≤ offW := by
                    simpa [List.getD_cons_zero] using hdisj 0 (by simp) (by omega)
                  rw [declReadI32_writeI32_disj m m2 offW o v hw hd0, hr]
                  have htail2 := ih vs m' htail (by simp at hk; omega)
                    (by simpa [List.getD_cons_succ] using hoff)
                    (fun j hj hne => by
                      simpa [List.getD_cons_succ] using hdisj (j + 1) (by simp; omega) (by omega))
                  rw [htail2]
                  rfl

private theorem evalRevOpsFwd_append (θ : List (BitVec 32)) (a b : List RevAdOp) (x : List (BitVec 32)) :
    evalRevOpsFwd θ (a ++ b) x = evalRevOpsFwd θ b (evalRevOpsFwd θ a x) := by
  induction a generalizing x with
  | nil => rfl
  | cons op rest ih => simp only [List.cons_append, evalRevOpsFwd, ih]

private theorem evalDeclDynStmts_append (p : DeclProg) (sm : DeclSlotMap) (fuel : Nat)
    (a b : List DynStmt) (env : Env) (mem : Mem) :
    evalDeclDynStmts p sm fuel env mem (a ++ b) =
      match evalDeclDynStmts p sm fuel env mem a with
      | none => none
      | some (env1, mem1) => evalDeclDynStmts p sm fuel env1 mem1 b := by
  induction a generalizing env mem with
  | nil => rfl
  | cons s rest ih =>
      simp only [List.cons_append, evalDeclDynStmts]
      cases evalDeclDynStmt p sm fuel env mem s with
      | none => rfl
      | some em => exact ih em.1 em.2

private def adEnvAgrees (idxEnv : List (String × Nat)) (env : Env) : Prop :=
  ∀ x n, (idxEnv.find? (fun pr => pr.1 == x)).map Prod.snd = some n →
    n < 2147483648 ∧ envLookup env x = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 n)))

private theorem adEnvAgrees_cons {idxEnv : List (String × Nat)} {env : Env}
    (hag : adEnvAgrees idxEnv env) (v : String) (val : Nat) (hval : val < 2147483648) :
    adEnvAgrees ((v, val) :: idxEnv) (envSet env v (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 val)))) := by
  intro x n hfind
  simp only [List.find?_cons] at hfind
  by_cases hvx : (v == x) = true
  · rw [hvx] at hfind
    simp only [Option.map_some, Option.some.injEq] at hfind
    subst hfind
    have hveq : v = x := by simpa [beq_iff_eq] using hvx
    subst hveq
    exact ⟨hval, by simp [envLookup, envSet]⟩
  · have hvxf : (v == x) = false := by cases hb : (v == x) <;> simp_all
    rw [hvxf] at hfind
    have hprev := hag x n hfind
    exact ⟨hprev.1, by simp only [envLookup, envSet, List.find?_cons, hvxf]; exact hprev.2⟩

private theorem adEnvAgrees_drop_fresh {idxEnv : List (String × Nat)} {env : Env}
    (v : String) (val : Val) (hfresh : idxEnv.any (fun pr => pr.1 == v) = false)
    (hag : adEnvAgrees idxEnv env) :
    adEnvAgrees idxEnv (envSet env v val) := by
  intro x n hfind
  have hprev := hag x n hfind
  have hne : (v == x) = false := by
    cases hf : idxEnv.find? (fun pr => pr.1 == x) with
    | none => simp [hf] at hfind
    | some pr =>
        have hmem := List.mem_of_find?_eq_some hf
        have hpx : (pr.1 == x) = true := List.find?_some (p := fun pr : String × Nat => pr.1 == x) hf
        have hpeq : pr.1 = x := by simpa [beq_iff_eq] using hpx
        cases hveq : (v == x) with
        | false => rfl
        | true =>
            have hvx : v = x := by simpa [beq_iff_eq] using hveq
            have hv' : pr.1 = v := hpeq.trans hvx.symm
            have hany : idxEnv.any (fun pr' => pr'.1 == v) = true := by
              rw [List.any_eq_true]; exact ⟨pr, hmem, by simp [hv']⟩
            rw [hany] at hfresh; simp at hfresh
  exact ⟨hprev.1, by simp only [envLookup, envSet, List.find?_cons, hne]; exact hprev.2⟩

private theorem adSlotOffsOk_state_lookup (sm : DeclSlotMap) (info : AdSlotInfo) (stateBytes : Nat)
    (hok : adSlotOffsOk sm info stateBytes = true)
    (fn : String) (base card : Nat) (hl : info.lookupState fn = some (base, card)) :
    ∃ fs, sm.lookupField fn = some fs ∧ 0 < card ∧ fs.card = card ∧ base + card ≤ info.nState ∧
      fs.off + 4 * fs.card < 2147483648 ∧
      (∀ i, i < card → (adFieldsByteOffs sm info.stateFields).getD (base + i) 0 = fs.off + 4 * i) := by
  unfold AdSlotInfo.lookupState at hl
  cases hf : info.stateFields.find? (fun t => t.1 == fn) with
  | none => simp [hf] at hl
  | some entry =>
      rw [hf] at hl; simp only [Option.map_some, Option.some.injEq] at hl
      have hmem := List.mem_of_find?_eq_some hf
      have hnm : entry.1 = fn := by simpa [beq_iff_eq] using List.find?_some hf
      rcases entry with ⟨fn', b', c', iv'⟩
      dsimp only at hnm hl
      injection hl with hb hc
      rw [hnm, hb, hc] at hmem
      unfold adSlotOffsOk at hok
      simp only [Bool.and_eq_true] at hok
      have hall := List.all_eq_true.mp hok.1.2 (fn, base, card, iv') hmem
      simp only [Bool.and_eq_true] at hall
      cases hfs : sm.lookupField fn with
      | none => simp [hfs] at hall
      | some fs =>
          rw [hfs] at hall
          simp only [Bool.and_eq_true, decide_eq_true_eq] at hall
          refine ⟨fs, rfl, hall.2.1.1, hall.2.1.2.1, hall.2.1.2.2.1, hall.2.1.2.2.2, ?_⟩
          intro i hi
          have hri := List.all_eq_true.mp hall.2.2 i (List.mem_range.mpr hi)
          simpa [decide_eq_true_eq] using hri

private theorem adSlotOffsOk_param_lookup (sm : DeclSlotMap) (info : AdSlotInfo) (stateBytes : Nat)
    (hok : adSlotOffsOk sm info stateBytes = true)
    (fn : String) (base card : Nat) (hl : info.lookupParam fn = some (base, card)) :
    ∃ fs, sm.lookupField fn = some fs ∧ 0 < card ∧ fs.card = card ∧ base + card ≤ info.nParam ∧
      fs.off + 4 * fs.card < 2147483648 ∧
      (∀ i, i < card → (adFieldsByteOffs sm info.paramFields).getD (base + i) 0 = fs.off + 4 * i) := by
  unfold AdSlotInfo.lookupParam at hl
  cases hf : info.paramFields.find? (fun t => t.1 == fn) with
  | none => simp [hf] at hl
  | some entry =>
      rw [hf] at hl; simp only [Option.map_some, Option.some.injEq] at hl
      have hmem := List.mem_of_find?_eq_some hf
      have hnm : entry.1 = fn := by simpa [beq_iff_eq] using List.find?_some hf
      rcases entry with ⟨fn', b', c', iv'⟩
      dsimp only at hnm hl
      injection hl with hb hc
      rw [hnm, hb, hc] at hmem
      unfold adSlotOffsOk at hok
      simp only [Bool.and_eq_true] at hok
      have hall := List.all_eq_true.mp hok.2 (fn, base, card, iv') hmem
      cases hfs : sm.lookupField fn with
      | none => simp [hfs] at hall
      | some fs =>
          rw [hfs] at hall
          simp only [Bool.and_eq_true, decide_eq_true_eq] at hall
          refine ⟨fs, rfl, hall.1.1, hall.1.2.1, hall.1.2.2.1, hall.1.2.2.2, ?_⟩
          intro i hi
          have hri := List.all_eq_true.mp hall.2 i (List.mem_range.mpr hi)
          simpa [decide_eq_true_eq] using hri

private theorem adSlotOffsOk_bounds (sm : DeclSlotMap) (info : AdSlotInfo) (stateBytes : Nat)
    (hok : adSlotOffsOk sm info stateBytes = true) :
    let sOffs := adFieldsByteOffs sm info.stateFields
    let pOffs := adFieldsByteOffs sm info.paramFields
    let allOffs := sOffs ++ pOffs
    sOffs.length = info.nState ∧ pOffs.length = info.nParam ∧
    (∀ o ∈ allOffs, 4 ≤ o ∧ o + 4 ≤ stateBytes) ∧
    (∀ i j, i < allOffs.length → j < allOffs.length → i ≠ j →
      allOffs.getD i 0 + 4 ≤ allOffs.getD j 0 ∨ allOffs.getD j 0 + 4 ≤ allOffs.getD i 0) := by
  unfold adSlotOffsOk at hok
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hok
  refine ⟨hok.1.1.1.1.1, hok.1.1.1.1.2, ?_, ?_⟩
  · intro o ho
    have h1 := List.all_eq_true.mp hok.1.1.1.2 o ho
    simpa [decide_eq_true_eq] using h1
  · intro i j hi hj hne
    have h1 := List.all_eq_true.mp hok.1.1.2 i (List.mem_range.mpr hi)
    have h2 := List.all_eq_true.mp h1 j (List.mem_range.mpr hj)
    have hbeq : (i == j) = false := by cases hb : (i == j) <;> simp_all
    simp only [hbeq, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at h2
    exact h2

private theorem list_getD_append_left {α : Type} (a b : List α) (i : Nat) (d : α) (hi : i < a.length) :
    (a ++ b).getD i d = a.getD i d := by
  rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, List.getElem?_append_left hi]

private theorem list_getD_append_right {α : Type} (a b : List α) (i : Nat) (d : α) (hi : a.length ≤ i) :
    (a ++ b).getD i d = b.getD (i - a.length) d := by
  rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, List.getElem?_append_right hi]

private theorem bv32_ofNat_mask32 (v : BitVec 128) :
    BitVec.ofNat 32 (Val.maskToWidth 32 v).toNat = BitVec.ofNat 32 v.toNat := by
  apply BitVec.eq_of_toNat_eq
  simp only [Val.maskToWidth, BitVec.toNat_ofNat]
  rw [Nat.mod_eq_of_lt (by omega : v.toNat % 2 ^ 32 < 2 ^ 128), Nat.mod_mod]

private theorem bv32_ofNat_declWrapAdd32 (a b : BitVec 128)
    (ha : a.toNat < 4294967296) (hb : b.toNat < 4294967296) :
    BitVec.ofNat 32 (declWrapAdd32 a b).toNat = BitVec.ofNat 32 a.toNat + BitVec.ofNat 32 b.toNat := by
  apply BitVec.eq_of_toNat_eq
  rw [declWrapAdd32_toNat a b ha hb]
  simp only [BitVec.toNat_add, BitVec.toNat_ofNat]
  rw [Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb, Nat.mod_eq_of_lt (Nat.mod_lt _ (by decide : 0 < 4294967296))]

private theorem bv32_ofNat_declWrapSub32 (a b : BitVec 128)
    (ha : a.toNat < 4294967296) (hb : b.toNat < 4294967296) :
    BitVec.ofNat 32 (declWrapSub32 a b).toNat = BitVec.ofNat 32 a.toNat - BitVec.ofNat 32 b.toNat := by
  apply BitVec.eq_of_toNat_eq
  rw [declWrapSub32_toNat a b ha hb]
  simp only [BitVec.toNat_sub, BitVec.toNat_ofNat]
  rw [Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb]
  omega

private theorem evalStaticIdx_sound (p : DeclProg) (sm : DeclSlotMap) (idxEnv : List (String × Nat))
    (env : Env) (mem : Mem) (e : DeclExpr) (idx : Nat)
    (hag : adEnvAgrees idxEnv env)
    (he : evalStaticIdx sm idxEnv e = some idx) :
    idx < 2147483648 ∧
    declExprIsPureCore sm e = true ∧
    evalDeclExpr sm env mem false e = some (Val.maskToWidth 32 (BitVec.ofNat 128 idx)) := by
  cases e with
  | lit n =>
      simp only [evalStaticIdx] at he
      split at he
      · rename_i hlt
        injection he with hidx; subst hidx
        exact ⟨hlt, rfl, rfl⟩
      · simp at he
  | var x =>
      simp only [evalStaticIdx] at he
      split at he
      · simp at he
      · rename_i hni
        have hnone : sm.lookupInitialFieldConst x = none := by
          cases h : sm.lookupInitialFieldConst x <;> simp_all
        have ⟨hlt, hlu⟩ := hag x idx he
        refine ⟨hlt, rfl, ?_⟩
        simp only [evalDeclExpr, hnone, hlu, Option.bind_some, scalarOf]
  | _ => simp [evalStaticIdx] at he

/-- Evaluate one extracted atomic RHS (`extractLinearAtoms`) directly via `evalDeclExprFull`,
    proving exact bit-for-bit agreement with the corresponding `BitVec 32` value from `(x, θ)`. -/
private theorem extractLinearAtoms_sound (p : DeclProg) (sm : DeclSlotMap) (info : AdSlotInfo)
    (stateBytes : Nat) (hok : adSlotOffsOk sm info stateBytes = true)
    (idxEnv : List (String × Nat)) (env : Env) (mem : Mem)
    (x θ : List (BitVec 32)) (fuel exprFuel : Nat) (e : DeclExpr) (atoms : List AdLinearAtom)
    (hexprFuel : 0 < exprFuel)
    (hag : adEnvAgrees idxEnv env)
    (hx : readCellsAtOffs mem .state (adFieldsByteOffs sm info.stateFields) = some x)
    (hθ : readCellsAtOffs mem .state (adFieldsByteOffs sm info.paramFields) = some θ)
    (hat : extractLinearAtoms sm info idxEnv fuel e = some atoms) :
    ∃ v : BitVec 128,
      evalDeclExprFull p sm exprFuel false env mem e = some v ∧
      v.toNat < 4294967296 ∧
      ((∃ k, atoms = [.inr k] ∧ BitVec.ofNat 32 v.toNat = BitVec.ofInt 32 k) ∨
       (∃ srcSlot, atoms = [.inl (.inl srcSlot, 1)] ∧ srcSlot < info.nState ∧
         BitVec.ofNat 32 v.toNat = x.getD srcSlot 0) ∨
       (∃ pSlot, atoms = [.inl (.inr pSlot, 1)] ∧ pSlot < info.nParam ∧
         BitVec.ofNat 32 v.toNat = θ.getD pSlot 0)) := by
  cases fuel with
  | zero => simp [extractLinearAtoms] at hat
  | succ f =>
      cases exprFuel with
      | zero => omega
      | succ ef =>
          have hbounds := adSlotOffsOk_bounds sm info stateBytes hok
          dsimp only at hbounds
          cases e with
          | lit n =>
              simp only [extractLinearAtoms] at hat
              split at hat
              · rename_i hle
                injection hat with ha; subst ha
                refine ⟨Val.maskToWidth 32 (BitVec.ofNat 128 n), ?_, ?_, Or.inl ⟨Int.ofNat n, rfl, ?_⟩⟩
                · simp [evalDeclExprFull, declExprIsPureCore, evalDeclExpr]
                · simp only [Val.maskToWidth, BitVec.toNat_ofNat]
                  rw [Nat.mod_eq_of_lt (by unfold maxAdCoeff at hle; omega : n < 2 ^ 128),
                      Nat.mod_eq_of_lt (by unfold maxAdCoeff at hle; omega : n < 2 ^ 32),
                      Nat.mod_eq_of_lt (by unfold maxAdCoeff at hle; omega : n < 2 ^ 128)]
                  unfold maxAdCoeff at hle; omega
                · apply BitVec.eq_of_toNat_eq
                  simp only [Val.maskToWidth, BitVec.toNat_ofNat, BitVec.toNat_ofInt]
                  unfold maxAdCoeff at hle
                  have h1 : n < 2 ^ 32 := by omega
                  have h2 : n < 2 ^ 128 := by omega
                  rw [Nat.mod_eq_of_lt h2, Nat.mod_eq_of_lt h1, Nat.mod_eq_of_lt h2, Nat.mod_eq_of_lt h1]
                  have hcoe : (Int.ofNat n) = (n : Int) := rfl
                  rw [hcoe]; omega
              · simp at hat
          | indexGet fn idxE =>
              simp only [extractLinearAtoms] at hat
              cases hidx : evalStaticIdx sm idxEnv idxE with
              | none => simp [hidx] at hat
              | some idx =>
                  rw [hidx] at hat
                  have ⟨hidxLt, hidxPure, hidxEval⟩ := evalStaticIdx_sound p sm idxEnv env mem idxE idx hag hidx
                  cases hst : info.lookupState fn with
                  | some bc =>
                      rw [hst] at hat
                      rcases bc with ⟨base, card⟩
                      dsimp only at hat
                      split at hat
                      · rename_i hltCard
                        injection hat with ha; subst ha
                        have ⟨fs, hfs, hcardPos, hfsCard, hbcLe, hfsBound, hfsOff⟩ :=
                          adSlotOffsOk_state_lookup sm info stateBytes hok fn base card hst
                        have hslotLt : base + idx < (adFieldsByteOffs sm info.stateFields).length := by
                          rw [hbounds.1]; omega
                        have ⟨v, hvRead, hvEq⟩ := readCellsAtOffs_getD mem .state _ x hx (base + idx) hslotLt
                        rw [hfsOff idx hltCard] at hvRead
                        have hboff : (declElemByteOff fs.off fs.card (Val.maskToWidth 32 (BitVec.ofNat 128 idx))).toNat =
                            fs.off + 4 * idx :=
                          declElemByteOff_of_lt fs.off fs.card idx (by omega) hfsBound (by omega)
                        refine ⟨v, ?_, declReadI32_toNat_lt mem .state _ v hvRead,
                          Or.inr (Or.inl ⟨base + idx, rfl, by omega, hvEq.symm⟩)⟩
                        simp only [evalDeclExprFull, declExprIsPureCore, hidxPure, hfs, Option.isSome_some,
                          Bool.and_self, ↓reduceIte, evalDeclExpr, hidxEval, hboff, hvRead, Bool.false_eq_true]
                      · simp at hat
                  | none =>
                      rw [hst] at hat
                      cases hpm : info.lookupParam fn with
                      | none => simp [hpm] at hat
                      | some bc =>
                          rw [hpm] at hat
                          rcases bc with ⟨base, card⟩
                          dsimp only at hat
                          split at hat
                          · rename_i hltCard
                            injection hat with ha; subst ha
                            have ⟨fs, hfs, hcardPos, hfsCard, hbcLe, hfsBound, hfsOff⟩ :=
                              adSlotOffsOk_param_lookup sm info stateBytes hok fn base card hpm
                            have hslotLt : base + idx < (adFieldsByteOffs sm info.paramFields).length := by
                              rw [hbounds.2.1]; omega
                            have ⟨v, hvRead, hvEq⟩ := readCellsAtOffs_getD mem .state _ θ hθ (base + idx) hslotLt
                            rw [hfsOff idx hltCard] at hvRead
                            have hboff : (declElemByteOff fs.off fs.card (Val.maskToWidth 32 (BitVec.ofNat 128 idx))).toNat =
                                fs.off + 4 * idx :=
                              declElemByteOff_of_lt fs.off fs.card idx (by omega) hfsBound (by omega)
                            refine ⟨v, ?_, declReadI32_toNat_lt mem .state _ v hvRead,
                              Or.inr (Or.inr ⟨base + idx, rfl, by omega, hvEq.symm⟩)⟩
                            simp only [evalDeclExprFull, declExprIsPureCore, hidxPure, hfs, Option.isSome_some,
                              Bool.and_self, ↓reduceIte, evalDeclExpr, hidxEval, hboff, hvRead, Bool.false_eq_true]
                          · simp at hat
          | _ => simp [extractLinearAtoms] at hat

private theorem state_write_preserves_ad_cells (sm : DeclSlotMap) (info : AdSlotInfo) (stateBytes : Nat)
    (hok : adSlotOffsOk sm info stateBytes = true)
    (m : Mem) (hlen : stateBytes ≤ (byteList m.state).length)
    (x θ : List (BitVec 32))
    (hx : readCellsAtOffs m .state (adFieldsByteOffs sm info.stateFields) = some x)
    (hθ : readCellsAtOffs m .state (adFieldsByteOffs sm info.paramFields) = some θ)
    (slot : Nat) (hslot : slot < info.nState) (val : BitVec 128) :
    let sOffs := adFieldsByteOffs sm info.stateFields
    let pOffs := adFieldsByteOffs sm info.paramFields
    let offW := sOffs.getD slot 0
    ∃ m2, declWriteI32 m .state offW val = some m2 ∧
      (byteList m2.state).length = (byteList m.state).length ∧
      readCellsAtOffs m2 .state sOffs = some (x.set slot (BitVec.ofNat 32 val.toNat)) ∧
      readCellsAtOffs m2 .state pOffs = some θ := by
  have hb := adSlotOffsOk_bounds sm info stateBytes hok
  dsimp only at hb ⊢
  have hsLen : (adFieldsByteOffs sm info.stateFields).length = info.nState := hb.1
  have hpLen : (adFieldsByteOffs sm info.paramFields).length = info.nParam := hb.2.1
  have hslotLt : slot < (adFieldsByteOffs sm info.stateFields).length := by omega
  have hmemOff : (adFieldsByteOffs sm info.stateFields).getD slot 0 ∈
      adFieldsByteOffs sm info.stateFields ++ adFieldsByteOffs sm info.paramFields := by
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hslotLt]
    exact List.mem_append_left _ (List.getElem_mem hslotLt)
  have hoffBnd := hb.2.2.1 _ hmemOff
  have ⟨m2, hm2⟩ := declWriteI32_exists m .state ((adFieldsByteOffs sm info.stateFields).getD slot 0) val (by dsimp [getSeg]; omega)
  have hm2Len := declWriteI32_state_length m m2 _ val hm2
  have hsDisj : ∀ j, j < (adFieldsByteOffs sm info.stateFields).length → j ≠ slot →
      (adFieldsByteOffs sm info.stateFields).getD slot 0 + 4 ≤ (adFieldsByteOffs sm info.stateFields).getD j 0 ∨
      (adFieldsByteOffs sm info.stateFields).getD j 0 + 4 ≤ (adFieldsByteOffs sm info.stateFields).getD slot 0 := by
    intro j hj hne
    have h1 := hb.2.2.2 slot j (by simp; omega) (by simp; omega) (Ne.symm hne)
    rw [list_getD_append_left _ _ slot 0 hslotLt,
        list_getD_append_left _ _ j 0 hj] at h1
    exact h1
  have hpDisj : ∀ o ∈ adFieldsByteOffs sm info.paramFields,
      (adFieldsByteOffs sm info.stateFields).getD slot 0 + 4 ≤ o ∨
      o + 4 ≤ (adFieldsByteOffs sm info.stateFields).getD slot 0 := by
    intro o ho
    rcases List.getElem_of_mem ho with ⟨j, hj, rfl⟩
    have h1 := hb.2.2.2 slot ((adFieldsByteOffs sm info.stateFields).length + j) (by simp; omega) (by simp; omega) (by omega)
    rw [list_getD_append_left _ _ slot 0 hslotLt,
        list_getD_append_right _ _ ((adFieldsByteOffs sm info.stateFields).length + j) 0 (by omega)] at h1
    simpa [Nat.add_sub_cancel_left, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hj] using h1
  refine ⟨m2, hm2, hm2Len,
    readCellsAtOffs_write_at m m2 ((adFieldsByteOffs sm info.stateFields).getD slot 0) val
      (adFieldsByteOffs sm info.stateFields) x slot hm2 hx hslotLt rfl hsDisj, ?_⟩
  rw [readCellsAtOffs_write_disj m m2 ((adFieldsByteOffs sm info.stateFields).getD slot 0) val
      (adFieldsByteOffs sm info.paramFields) hm2 hpDisj, hθ]

/-- Inductive Seam A step lemma: executing `evalDeclDynStmts` on statements accepted by
    `extractOpsFromDynStmts` matches `evalRevOpsFwd θ ops x` bit-for-bit on ALL state cells
    and leaves ALL parameter cells unchanged! -/
private theorem extractOpsFromDynStmts_sound (p : DeclProg) (sm : DeclSlotMap) (info : AdSlotInfo)
    (stateBytes : Nat) (hok : adSlotOffsOk sm info stateBytes = true)
    (exprFuel : Nat) (hexprFuel : 0 < exprFuel) :
    ∀ (fuel : Nat) (idxEnv : List (String × Nat)) (stmts : List DynStmt) (ops : List RevAdOp),
      extractOpsFromDynStmts sm info fuel idxEnv stmts = some ops →
      ∀ (env : Env) (mem : Mem) (x θ : List (BitVec 32)),
        adEnvAgrees idxEnv env →
        stateBytes ≤ (byteList mem.state).length →
        readCellsAtOffs mem .state (adFieldsByteOffs sm info.stateFields) = some x →
        readCellsAtOffs mem .state (adFieldsByteOffs sm info.paramFields) = some θ →
        ∃ env' mem',
          evalDeclDynStmts p sm exprFuel env mem stmts = some (env', mem') ∧
          adEnvAgrees idxEnv env' ∧
          (byteList mem'.state).length = (byteList mem.state).length ∧
          readCellsAtOffs mem' .state (adFieldsByteOffs sm info.stateFields) = some (evalRevOpsFwd θ ops x) ∧
          readCellsAtOffs mem' .state (adFieldsByteOffs sm info.paramFields) = some θ := by
  intro fuel
  induction fuel with
  | zero => intro _ _ _ h; simp [extractOpsFromDynStmts] at h
  | succ f ih =>
      intro idxEnv stmts ops hex
      cases stmts with
      | nil =>
          simp only [extractOpsFromDynStmts, Option.some.injEq] at hex; subst hex
          intro env mem x θ hag _ hx hθ
          exact ⟨env, mem, rfl, hag, rfl, hx, hθ⟩
      | cons st rest =>
          simp only [extractOpsFromDynStmts] at hex
          cases hrest : extractOpsFromDynStmts sm info f idxEnv rest with
          | none => simp [hrest] at hex
          | some restOps =>
              rw [hrest] at hex
              intro env mem x θ hag hlen hx hθ
              have hb := adSlotOffsOk_bounds sm info stateBytes hok
              dsimp only at hb
              -- Helper to chain head execution with rest execution
              have chainRest : ∀ (hdOps : List RevAdOp) (env1 : Env) (mem1 : Mem),
                  ops = hdOps ++ restOps →
                  evalDeclDynStmt p sm exprFuel env mem st = some (env1, mem1) →
                  adEnvAgrees idxEnv env1 →
                  (byteList mem1.state).length = (byteList mem.state).length →
                  readCellsAtOffs mem1 .state (adFieldsByteOffs sm info.stateFields) =
                    some (evalRevOpsFwd θ hdOps x) →
                  readCellsAtOffs mem1 .state (adFieldsByteOffs sm info.paramFields) = some θ →
                  ∃ env' mem',
                    evalDeclDynStmts p sm exprFuel env mem (st :: rest) = some (env', mem') ∧
                    adEnvAgrees idxEnv env' ∧
                    (byteList mem'.state).length = (byteList mem.state).length ∧
                    readCellsAtOffs mem' .state (adFieldsByteOffs sm info.stateFields) =
                      some (evalRevOpsFwd θ ops x) ∧
                    readCellsAtOffs mem' .state (adFieldsByteOffs sm info.paramFields) = some θ := by
                intro hdOps env1 mem1 hopsEq hst1 hag1 hlen1 hx1 hθ1
                have ⟨env2, mem2, hrestEval, hag2, hlen2, hx2, hθ2⟩ :=
                  ih idxEnv rest restOps hrest env1 mem1 (evalRevOpsFwd θ hdOps x) θ
                    hag1 (by omega) hx1 hθ1
                refine ⟨env2, mem2, ?_, hag2, by omega, ?_, hθ2⟩
                · simp only [evalDeclDynStmts, hst1, hrestEval]
                · rw [hopsEq, evalRevOpsFwd_append]; exact hx2
              cases st with
              | shear tgt sop rhs =>
                  cases tgt with
                  | fieldT fn idxVar =>
                      cases sop with
                      | addEq =>
                          dsimp only at hex
                          cases hlu : info.lookupState fn with
                          | none => simp [hlu] at hex
                          | some bc =>
                              rcases bc with ⟨base, card⟩
                              rw [hlu] at hex
                              cases hidx : evalStaticIdx sm idxEnv (.var idxVar) with
                              | none => simp [hidx] at hex
                              | some idx =>
                                  rw [hidx] at hex
                                  cases hat : extractLinearAtoms sm info idxEnv f rhs with
                                  | none => simp [hat] at hex
                                  | some atoms =>
                                      rw [hat] at hex
                                      dsimp only at hex
                                      split at hex
                                      · rename_i hltCard
                                        cases hopsA : atomsToShearOps (base + idx) atoms with
                                        | none => simp [hopsA] at hex
                                        | some hdOps =>
                                            rw [hopsA] at hex
                                            simp only [Option.map_some, Option.some.injEq] at hex
                                            have ⟨fs, hfs, hcardPos, hfsCard, hbcLe, hfsBound, hfsOff⟩ :=
                                              adSlotOffsOk_state_lookup sm info stateBytes hok fn base card hlu
                                            have ⟨hidxLt, _, hidxEval⟩ :=
                                              evalStaticIdx_sound p sm idxEnv env mem (.var idxVar) idx hag hidx
                                            have hidxEnvLu : (envLookup env idxVar).bind scalarOf =
                                                some (Val.maskToWidth 32 (BitVec.ofNat 128 idx)) := by
                                              simp only [evalStaticIdx] at hidx
                                              split at hidx
                                              · simp at hidx
                                              · rw [(hag idxVar idx hidx).2]; rfl
                                            have ⟨vRhs, hvRhsEval, hvRhsLt, hvCases⟩ :=
                                              extractLinearAtoms_sound p sm info stateBytes hok idxEnv env mem
                                                x θ f exprFuel rhs atoms hexprFuel hag hx hθ hat
                                            have hslotLt : base + idx < info.nState := by omega
                                            have ⟨vOld, hvOldRead, hvOldEq⟩ :=
                                              readCellsAtOffs_getD mem .state _ x hx (base + idx) (by rw [hb.1]; omega)
                                            have hvOldLt := declReadI32_toNat_lt mem .state _ vOld hvOldRead
                                            have hboff : (declElemByteOff fs.off fs.card
                                                (Val.maskToWidth 32 (BitVec.ofNat 128 idx))).toNat =
                                                fs.off + 4 * idx :=
                                              declElemByteOff_of_lt fs.off fs.card idx (by omega) hfsBound (by omega)
                                            have hOffEq : (adFieldsByteOffs sm info.stateFields).getD (base + idx) 0 =
                                                fs.off + 4 * idx := hfsOff idx hltCard
                                            rw [hOffEq] at hvOldRead
                                            have hnewVal := declWrapAdd32 vOld vRhs
                                            have ⟨m2, hm2, hm2Len, hx2, hθ2⟩ :=
                                              state_write_preserves_ad_cells sm info stateBytes hok mem hlen x θ hx hθ
                                                (base + idx) hslotLt (declWrapAdd32 vOld vRhs)
                                            rw [hOffEq] at hm2
                                            have hst1 : evalDeclDynStmt p sm exprFuel env mem
                                                (.shear (.fieldT fn idxVar) .addEq rhs) = some (env, m2) := by
                                              simp only [evalDeclDynStmt, hfs, hidxEnvLu, hvRhsEval, hboff,
                                                hvOldRead, hm2, Option.map_some]
                                            have hupdEq : x.set (base + idx) (BitVec.ofNat 32 (declWrapAdd32 vOld vRhs).toNat) =
                                                evalRevOpsFwd θ hdOps x := by
                                              rw [bv32_ofNat_declWrapAdd32 vOld vRhs hvOldLt hvRhsLt, ← hvOldEq]
                                              rcases hvCases with ⟨k, rfl, hkEq⟩ | ⟨srcSlot, rfl, hsrcLt, hsrcEq⟩ | ⟨pSlot, rfl, hpLt, hpEq⟩
                                              · simp [atomsToShearOps] at hopsA; subst hopsA
                                                simp [evalRevOpsFwd, evalRevOpFwd, hkEq]
                                              · simp [atomsToShearOps] at hopsA
                                                rcases hopsA with ⟨_, ho⟩; subst ho
                                                simp [evalRevOpsFwd, evalRevOpFwd, hsrcEq]
                                              · simp [atomsToShearOps] at hopsA; subst hopsA
                                                simp [evalRevOpsFwd, evalRevOpFwd, hpEq]
                                            rw [hupdEq] at hx2
                                            exact chainRest hdOps env m2 hex.symm hst1 hag hm2Len hx2 hθ2
                                      · simp at hex
                      | xorEq => simp at hex
                  | varT _ => simp at hex
                  | entityT _ _ _ => simp at hex
              | flux fn uVar vVar rhs =>
                  dsimp only at hex
                  cases hlu : info.lookupState fn with
                  | none => simp [hlu] at hex
                  | some bc =>
                      rcases bc with ⟨base, card⟩
                      rw [hlu] at hex
                      cases hiu : evalStaticIdx sm idxEnv (.var uVar) with
                      | none => simp [hiu] at hex
                      | some iu =>
                          rw [hiu] at hex
                          cases hiv : evalStaticIdx sm idxEnv (.var vVar) with
                          | none => simp [hiv] at hex
                          | some iv =>
                              rw [hiv] at hex
                              cases hat : extractLinearAtoms sm info idxEnv f rhs with
                              | none => simp [hat] at hex
                              | some atoms =>
                                  rw [hat] at hex
                                  dsimp only at hex
                                  split at hex
                                  · rename_i hltUV
                                    simp only [Bool.and_eq_true, decide_eq_true_eq] at hltUV
                                    cases hopsA : atomsToFluxOps (base + iu) (base + iv) atoms with
                                    | none => simp [hopsA] at hex
                                    | some hdOps =>
                                        rw [hopsA] at hex
                                        simp only [Option.map_some, Option.some.injEq] at hex
                                        have ⟨fs, hfs, hcardPos, hfsCard, hbcLe, hfsBound, hfsOff⟩ :=
                                          adSlotOffsOk_state_lookup sm info stateBytes hok fn base card hlu
                                        have huEnv : (envLookup env uVar).bind scalarOf =
                                            some (Val.maskToWidth 32 (BitVec.ofNat 128 iu)) := by
                                          simp only [evalStaticIdx] at hiu
                                          split at hiu
                                          · simp at hiu
                                          · rw [(hag uVar iu hiu).2]; rfl
                                        have hvEnv : (envLookup env vVar).bind scalarOf =
                                            some (Val.maskToWidth 32 (BitVec.ofNat 128 iv)) := by
                                          simp only [evalStaticIdx] at hiv
                                          split at hiv
                                          · simp at hiv
                                          · rw [(hag vVar iv hiv).2]; rfl
                                        have ⟨vRhs, hvRhsEval, hvRhsLt, hvCases⟩ :=
                                          extractLinearAtoms_sound p sm info stateBytes hok idxEnv env mem
                                            x θ f exprFuel rhs atoms hexprFuel hag hx hθ hat
                                        have huSlotLt : base + iu < info.nState := by omega
                                        have hvSlotLt : base + iv < info.nState := by omega
                                        have ⟨vOldU, hvOldURead, hvOldUEq⟩ :=
                                          readCellsAtOffs_getD mem .state _ x hx (base + iu) (by rw [hb.1]; omega)
                                        have hvOldULt := declReadI32_toNat_lt mem .state _ vOldU hvOldURead
                                        have hboffU : (declElemByteOff fs.off fs.card
                                            (Val.maskToWidth 32 (BitVec.ofNat 128 iu))).toNat =
                                            fs.off + 4 * iu :=
                                          declElemByteOff_of_lt fs.off fs.card iu (by omega) hfsBound (by omega)
                                        have hboffV : (declElemByteOff fs.off fs.card
                                            (Val.maskToWidth 32 (BitVec.ofNat 128 iv))).toNat =
                                            fs.off + 4 * iv :=
                                          declElemByteOff_of_lt fs.off fs.card iv (by omega) hfsBound (by omega)
                                        have hOffUEq : (adFieldsByteOffs sm info.stateFields).getD (base + iu) 0 =
                                            fs.off + 4 * iu := hfsOff iu hltUV.1
                                        have hOffVEq : (adFieldsByteOffs sm info.stateFields).getD (base + iv) 0 =
                                            fs.off + 4 * iv := hfsOff iv hltUV.2
                                        rw [hOffUEq] at hvOldURead
                                        have ⟨m1, hm1, hm1Len, hx1, hθ1⟩ :=
                                          state_write_preserves_ad_cells sm info stateBytes hok mem hlen x θ hx hθ
                                            (base + iu) huSlotLt (declWrapSub32 vOldU vRhs)
                                        rw [hOffUEq] at hm1
                                        let x1 := x.set (base + iu) (BitVec.ofNat 32 (declWrapSub32 vOldU vRhs).toNat)
                                        have ⟨vOldV, hvOldVRead, hvOldVEq⟩ :=
                                          readCellsAtOffs_getD m1 .state _ x1 hx1 (base + iv) (by rw [hb.1]; omega)
                                        have hvOldVLt := declReadI32_toNat_lt m1 .state _ vOldV hvOldVRead
                                        rw [hOffVEq] at hvOldVRead
                                        have ⟨m2, hm2, hm2Len, hx2, hθ2⟩ :=
                                          state_write_preserves_ad_cells sm info stateBytes hok m1 (by omega) x1 θ hx1 hθ1
                                            (base + iv) hvSlotLt (declWrapAdd32 vOldV vRhs)
                                        rw [hOffVEq] at hm2
                                        have hst1 : evalDeclDynStmt p sm exprFuel env mem (.flux fn uVar vVar rhs) =
                                            some (env, m2) := by
                                          simp only [evalDeclDynStmt, hfs, huEnv, hvEnv, hvRhsEval, hboffU,
                                            hvOldURead, hm1, hboffV, hvOldVRead, hm2, Option.map_some]
                                        have hupdEq : x1.set (base + iv) (BitVec.ofNat 32 (declWrapAdd32 vOldV vRhs).toNat) =
                                            evalRevOpsFwd θ hdOps x := by
                                          have hx1Eq : x1 = x.set (base + iu) (x.getD (base + iu) 0 - BitVec.ofNat 32 vRhs.toNat) := by
                                            simp only [x1, bv32_ofNat_declWrapSub32 vOldU vRhs hvOldULt hvRhsLt, hvOldUEq]
                                          rw [bv32_ofNat_declWrapAdd32 vOldV vRhs hvOldVLt hvRhsLt, ← hvOldVEq]
                                          rcases hvCases with ⟨k, rfl, hkEq⟩ | ⟨srcSlot, rfl, hsrcLt, hsrcEq⟩ | ⟨pSlot, rfl, hpLt, hpEq⟩
                                          · simp [atomsToFluxOps] at hopsA; subst hopsA
                                            simp only [evalRevOpsFwd, evalRevOpFwd]
                                            have hneg : BitVec.ofInt 32 (-k) = 0 - BitVec.ofInt 32 k := by bv_omega
                                            have hsub : x.getD (base + iu) 0 + (0 - BitVec.ofInt 32 k) =
                                                x.getD (base + iu) 0 - BitVec.ofInt 32 k := by bv_omega
                                            rw [hx1Eq, hkEq, hneg, hsub]
                                          · simp [atomsToFluxOps] at hopsA
                                            rcases hopsA with ⟨hneSrc, ho⟩; subst ho
                                            simp only [evalRevOpsFwd, evalRevOpFwd]
                                            have hneg1 : BitVec.ofInt 32 (-1) * x.getD srcSlot 0 = 0 - x.getD srcSlot 0 := by
                                              rw [show BitVec.ofInt 32 (-1) = -(1 : BitVec 32) by decide,
                                                  BitVec.neg_mul, show (1 : BitVec 32) * x.getD srcSlot 0 = x.getD srcSlot 0 from BitVec.one_mul _]
                                              bv_omega
                                            have hpos1 : BitVec.ofInt 32 1 * (x.set (base + iu) (x.getD (base + iu) 0 - x.getD srcSlot 0)).getD srcSlot 0 =
                                                x.getD srcSlot 0 := by
                                              rw [list_getD_set_ne x (base + iu) srcSlot _ 0 (Ne.symm hneSrc.1),
                                                  show BitVec.ofInt 32 1 = 1 by decide]
                                              exact BitVec.one_mul _
                                            have hsub : x.getD (base + iu) 0 + (0 - x.getD srcSlot 0) =
                                                x.getD (base + iu) 0 - x.getD srcSlot 0 := by bv_omega
                                            rw [hx1Eq, hsrcEq, hneg1, hsub, hpos1]
                                          · simp [atomsToFluxOps] at hopsA; subst hopsA
                                            simp only [evalRevOpsFwd, evalRevOpFwd]
                                            have hm1' : BitVec.ofInt 32 1 * θ.getD pSlot 0 = θ.getD pSlot 0 := by
                                              rw [show BitVec.ofInt 32 1 = 1 by decide]
                                              exact BitVec.one_mul _
                                            rw [hx1Eq, hpEq, hm1']
                                        rw [hupdEq] at hx2
                                        exact chainRest hdOps env m2 hex.symm hst1 hag (by omega) hx2 hθ2
                                  · simp at hex
              | forEach v dom body =>
                  dsimp only at hex
                  split at hex
                  · simp at hex
                  · rename_i hvOk
                    simp only [Bool.or_eq_true, not_or, Bool.not_eq_true] at hvOk
                    cases hdom : sm.domainCard dom with
                    | none => simp [hdom] at hex
                    | some card =>
                        rw [hdom] at hex; dsimp only at hex
                        split at hex
                        · simp at hex
                        · rename_i hcardOk
                          simp only [Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq, not_or] at hcardOk
                          cases hunr : unrollAdLoop (fun i => extractOpsFromDynStmts sm info f ((v, i) :: idxEnv) body) card 0 with
                          | none => simp [hunr] at hex
                          | some hdOps =>
                              rw [hunr] at hex
                              simp only [Option.map_some, Option.some.injEq] at hex
                              -- Induction on the count loop
                              have hloop : ∀ (rem cur : Nat) (lOps : List RevAdOp),
                                  cur + rem ≤ card →
                                  unrollAdLoop (fun i => extractOpsFromDynStmts sm info f ((v, i) :: idxEnv) body) rem cur = some lOps →
                                  ∀ (e0 : Env) (m0 : Mem) (x0 : List (BitVec 32)),
                                    adEnvAgrees idxEnv e0 →
                                    envLookup e0 v = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 cur))) →
                                    stateBytes ≤ (byteList m0.state).length →
                                    readCellsAtOffs m0 .state (adFieldsByteOffs sm info.stateFields) = some x0 →
                                    readCellsAtOffs m0 .state (adFieldsByteOffs sm info.paramFields) = some θ →
                                    ∃ e1 m1,
                                      evalDeclCountLoop (fun _ e m => evalDeclDynStmts p sm exprFuel e m body) v rem cur e0 m0 =
                                        some (e1, m1) ∧
                                      adEnvAgrees idxEnv e1 ∧
                                      (byteList m1.state).length = (byteList m0.state).length ∧
                                      readCellsAtOffs m1 .state (adFieldsByteOffs sm info.stateFields) =
                                        some (evalRevOpsFwd θ lOps x0) ∧
                                      readCellsAtOffs m1 .state (adFieldsByteOffs sm info.paramFields) = some θ := by
                                intro rem
                                induction rem with
                                | zero =>
                                    intro cur lOps _ hu e0 m0 x0 hag0 _ _ hx0 hθ0
                                    simp only [unrollAdLoop, Option.some.injEq] at hu; subst hu
                                    exact ⟨e0, m0, rfl, hag0, rfl, hx0, hθ0⟩
                                | succ r ihr =>
                                    intro cur lOps hcr hu e0 m0 x0 hag0 hvcur hm0Len hx0 hθ0
                                    simp only [unrollAdLoop] at hu
                                    cases hstep : extractOpsFromDynStmts sm info f ((v, cur) :: idxEnv) body with
                                    | none => simp [hstep] at hu
                                    | some stepOps =>
                                        rw [hstep] at hu
                                        cases htail : unrollAdLoop (fun i => extractOpsFromDynStmts sm info f ((v, i) :: idxEnv) body) r (cur + 1) with
                                        | none => simp [htail] at hu
                                        | some tailOps =>
                                            rw [htail] at hu
                                            injection hu with hlEq; subst hlEq
                                            have hagCur : adEnvAgrees ((v, cur) :: idxEnv) e0 := by
                                              intro x' n' hf'
                                              simp only [List.find?_cons] at hf'
                                              by_cases hvx : (v == x') = true
                                              · rw [hvx] at hf'
                                                simp only [Option.map_some, Option.some.injEq] at hf'
                                                subst hf'
                                                have hveq : v = x' := by simpa [beq_iff_eq] using hvx
                                                subst hveq
                                                exact ⟨by omega, hvcur⟩
                                              · have hvxf : (v == x') = false := by cases hb' : (v == x') <;> simp_all
                                                rw [hvxf] at hf'
                                                exact hag0 x' n' hf'
                                            have ⟨eMid, mMid, hbodyEval, hagMid, hmMidLen, hxMid, hθMid⟩ :=
                                              ih ((v, cur) :: idxEnv) body stepOps hstep e0 m0 x0 θ hagCur hm0Len hx0 hθ0
                                            have hagMidOuter : adEnvAgrees idxEnv eMid := by
                                              intro x' n' hf'
                                              have hne : (v == x') = false := by
                                                cases hf2 : idxEnv.find? (fun pr => pr.1 == x') with
                                                | none => simp [hf2] at hf'
                                                | some pr =>
                                                    have hmem := List.mem_of_find?_eq_some hf2
                                                    have hpx : pr.1 = x' := by simpa [beq_iff_eq] using List.find?_some hf2
                                                    cases hveq : (v == x') with
                                                    | false => rfl
                                                    | true =>
                                                        have hvx : v = x' := by simpa [beq_iff_eq] using hveq
                                                        have hv' : pr.1 = v := hpx.trans hvx.symm
                                                        have hany : idxEnv.any (fun pr' => pr'.1 == v) = true := by
                                                          rw [List.any_eq_true]; exact ⟨pr, hmem, by simp [hv']⟩
                                                        rw [hany] at hvOk; simp at hvOk
                                              exact hagMid x' n' (by simp [List.find?_cons, hne, hf'])
                                            let eNext := envSet eMid v (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 (cur + 1))))
                                            have hagNext : adEnvAgrees idxEnv eNext :=
                                              adEnvAgrees_drop_fresh v _ hvOk.2 hagMidOuter
                                            have ⟨eEnd, mEnd, hremEval, hagEnd, hmEndLen, hxEnd, hθEnd⟩ :=
                                              ihr (cur + 1) tailOps (by omega) htail eNext mMid
                                                (evalRevOpsFwd θ stepOps x0) hagNext
                                                (by simp [eNext, envLookup, envSet]) (by omega) hxMid hθMid
                                            refine ⟨eEnd, mEnd, ?_, hagEnd, by omega, ?_, hθEnd⟩
                                            · simp only [evalDeclCountLoop, hbodyEval, eNext] at hremEval ⊢
                                              have hinc := evalBinop_add_nonneg_exact cur 1 (by omega)
                                              change (evalBinop .i32 .add (Val.maskToWidth 32 (BitVec.ofNat 128 cur))
                                                (Val.maskToWidth 32 1#128)).1 = _ at hinc
                                              rw [hinc]
                                              exact hremEval
                                            · rw [evalRevOpsFwd_append]; exact hxEnd
                              have h0eq : (0 : BitVec 128) = Val.maskToWidth 32 (BitVec.ofNat 128 0) := by decide
                              have ⟨e1, m1, hloopEval, hag1, hm1Len, hx1, hθ1⟩ :=
                                hloop card 0 hdOps (by omega) hunr
                                  (envSet env v (.scalar 0)) mem x
                                  (adEnvAgrees_drop_fresh v _ hvOk.2 hag)
                                  (by rw [h0eq]; simp [envLookup, envSet]) hlen hx hθ
                              have hst1 : evalDeclDynStmt p sm exprFuel env mem (.forEach v dom body) = some (e1, m1) := by
                                simp only [evalDeclDynStmt, hdom, hloopEval]
                              exact chainRest hdOps e1 m1 hex.symm hst1 hag1 hm1Len hx1 hθ1
              | forEdge u v dom body =>
                  dsimp only at hex
                  split at hex
                  · simp at hex
                  · rename_i huvOk
                    simp only [Bool.or_eq_true, beq_iff_eq, not_or, Bool.not_eq_true] at huvOk
                    have huFresh : idxEnv.any (fun pr => pr.1 == u) = false := by
                      cases ha : idxEnv.any (fun pr => pr.1 == u) with
                      | false => rfl
                      | true =>
                          rw [List.any_eq_true] at ha
                          rcases ha with ⟨pr, hmem, hpr⟩
                          have : idxEnv.any (fun pr => pr.1 == u || pr.1 == v) = true := by
                            rw [List.any_eq_true]; exact ⟨pr, hmem, by simp [hpr]⟩
                          rw [this] at huvOk; simp at huvOk
                    have hvFresh : idxEnv.any (fun pr => pr.1 == v) = false := by
                      cases ha : idxEnv.any (fun pr => pr.1 == v) with
                      | false => rfl
                      | true =>
                          rw [List.any_eq_true] at ha
                          rcases ha with ⟨pr, hmem, hpr⟩
                          have : idxEnv.any (fun pr => pr.1 == u || pr.1 == v) = true := by
                            rw [List.any_eq_true]; exact ⟨pr, hmem, by simp [hpr]⟩
                          rw [this] at huvOk; simp at huvOk
                    cases hnb : sm.neighborBaseOf dom with
                    | none => simp [hnb] at hex
                    | some br =>
                        rcases br with ⟨base, rad⟩
                        rw [hnb] at hex; dsimp only at hex
                        cases hdom : sm.domainCard base with
                        | none => simp [hdom] at hex
                        | some card =>
                            rw [hdom] at hex; dsimp only at hex
                            split at hex
                            · simp at hex
                            · rename_i hcardOk
                              simp only [Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq, not_or] at hcardOk
                              cases hunr : unrollAdLoop (fun ui =>
                                  let vi := (ui + rad) % card
                                  extractOpsFromDynStmts sm info f ((v, vi) :: (u, ui) :: idxEnv) body) card 0 with
                              | none => simp [hunr] at hex
                              | some hdOps =>
                                  rw [hunr] at hex
                                  simp only [Option.map_some, Option.some.injEq] at hex
                                  have hloop : ∀ (rem cur : Nat) (lOps : List RevAdOp),
                                      cur + rem ≤ card →
                                      unrollAdLoop (fun ui =>
                                        let vi := (ui + rad) % card
                                        extractOpsFromDynStmts sm info f ((v, vi) :: (u, ui) :: idxEnv) body) rem cur = some lOps →
                                      ∀ (e0 : Env) (m0 : Mem) (x0 : List (BitVec 32)),
                                        adEnvAgrees idxEnv e0 →
                                        envLookup e0 u = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 cur))) →
                                        stateBytes ≤ (byteList m0.state).length →
                                        readCellsAtOffs m0 .state (adFieldsByteOffs sm info.stateFields) = some x0 →
                                        readCellsAtOffs m0 .state (adFieldsByteOffs sm info.paramFields) = some θ →
                                        ∃ e1 m1,
                                          evalDeclCountLoop (fun ui e m =>
                                            let rawV := (evalBinop .i32 .add (Val.maskToWidth 32 (BitVec.ofNat 128 ui))
                                              (Val.maskToWidth 32 (BitVec.ofNat 128 rad))).1
                                            let vi := declClampIdx card rawV
                                            evalDeclDynStmts p sm exprFuel (envSet e v (.scalar vi)) m body) u rem cur e0 m0 =
                                            some (e1, m1) ∧
                                          adEnvAgrees idxEnv e1 ∧
                                          (byteList m1.state).length = (byteList m0.state).length ∧
                                          readCellsAtOffs m1 .state (adFieldsByteOffs sm info.stateFields) =
                                            some (evalRevOpsFwd θ lOps x0) ∧
                                          readCellsAtOffs m1 .state (adFieldsByteOffs sm info.paramFields) = some θ := by
                                    intro rem
                                    induction rem with
                                    | zero =>
                                        intro cur lOps _ hu e0 m0 x0 hag0 _ _ hx0 hθ0
                                        simp only [unrollAdLoop, Option.some.injEq] at hu; subst hu
                                        exact ⟨e0, m0, rfl, hag0, rfl, hx0, hθ0⟩
                                    | succ r ihr =>
                                        intro cur lOps hcr hu e0 m0 x0 hag0 hucur hm0Len hx0 hθ0
                                        simp only [unrollAdLoop] at hu
                                        let vi := (cur + rad) % card
                                        cases hstep : extractOpsFromDynStmts sm info f ((v, vi) :: (u, cur) :: idxEnv) body with
                                        | none =>
                                            change (match extractOpsFromDynStmts sm info f ((v, vi) :: (u, cur) :: idxEnv) body, _ with
                                              | some a, some b => some (a ++ b) | _, _ => none) = some lOps at hu
                                            rw [hstep] at hu; simp at hu
                                        | some stepOps =>
                                            change (match extractOpsFromDynStmts sm info f ((v, vi) :: (u, cur) :: idxEnv) body, _ with
                                              | some a, some b => some (a ++ b) | _, _ => none) = some lOps at hu
                                            rw [hstep] at hu
                                            cases htail : unrollAdLoop (fun ui =>
                                                let vi' := (ui + rad) % card
                                                extractOpsFromDynStmts sm info f ((v, vi') :: (u, ui) :: idxEnv) body) r (cur + 1) with
                                            | none => simp [htail] at hu
                                            | some tailOps =>
                                                rw [htail] at hu
                                                injection hu with hlEq; subst hlEq
                                                have hrawV : (evalBinop .i32 .add (Val.maskToWidth 32 (BitVec.ofNat 128 cur))
                                                    (Val.maskToWidth 32 (BitVec.ofNat 128 rad))).1 =
                                                    Val.maskToWidth 32 (BitVec.ofNat 128 (cur + rad)) :=
                                                  evalBinop_add_nonneg_exact cur rad (by omega)
                                                have hviEq : declClampIdx card (Val.maskToWidth 32 (BitVec.ofNat 128 (cur + rad))) =
                                                    Val.maskToWidth 32 (BitVec.ofNat 128 vi) := by
                                                  have htonat := declClampIdx_nonneg_eq_mod card (cur + rad) (by omega) (by omega) (by omega)
                                                  apply BitVec.eq_of_toNat_eq
                                                  rw [htonat]
                                                  have hviLt : vi < card := Nat.mod_lt _ (by omega)
                                                  simp only [Val.maskToWidth, BitVec.toNat_ofNat]
                                                  rw [Nat.mod_eq_of_lt (by omega : vi < 2 ^ 128),
                                                      Nat.mod_eq_of_lt (by omega : vi < 2 ^ 32),
                                                      Nat.mod_eq_of_lt (by omega : vi < 2 ^ 128)]
                                                have hagU : adEnvAgrees ((u, cur) :: idxEnv) e0 := by
                                                  intro x' n' hf'
                                                  simp only [List.find?_cons] at hf'
                                                  by_cases hux : (u == x') = true
                                                  · rw [hux] at hf'
                                                    simp only [Option.map_some, Option.some.injEq] at hf'
                                                    subst hf'
                                                    have hueq : u = x' := by simpa [beq_iff_eq] using hux
                                                    subst hueq
                                                    exact ⟨by omega, hucur⟩
                                                  · have huxf : (u == x') = false := by cases hb' : (u == x') <;> simp_all
                                                    rw [huxf] at hf'
                                                    exact hag0 x' n' hf'
                                                have hviLt : vi < 2147483648 := by
                                                  have := Nat.mod_lt (cur + rad) (by omega : 0 < card); omega
                                                have hagUV : adEnvAgrees ((v, vi) :: (u, cur) :: idxEnv)
                                                    (envSet e0 v (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 vi)))) :=
                                                  adEnvAgrees_cons hagU v vi hviLt
                                                have ⟨eMid, mMid, hbodyEval, hagMid, hmMidLen, hxMid, hθMid⟩ :=
                                                  ih ((v, vi) :: (u, cur) :: idxEnv) body stepOps hstep
                                                    (envSet e0 v (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 vi)))) m0 x0 θ
                                                    hagUV hm0Len hx0 hθ0
                                                have hagMidOuter : adEnvAgrees idxEnv eMid := by
                                                  intro x' n' hf'
                                                  have hneBoth : (v == x') = false ∧ (u == x') = false := by
                                                    cases hf2 : idxEnv.find? (fun pr => pr.1 == x') with
                                                    | none => simp [hf2] at hf'
                                                    | some pr =>
                                                        have hmem := List.mem_of_find?_eq_some hf2
                                                        have hpx : pr.1 = x' := by simpa [beq_iff_eq] using List.find?_some hf2
                                                        constructor
                                                        · cases hv' : (v == x') with
                                                          | false => rfl
                                                          | true =>
                                                              have hvx : v = x' := by simpa [beq_iff_eq] using hv'
                                                              have hvEq : pr.1 = v := hpx.trans hvx.symm
                                                              have hany : idxEnv.any (fun pr' => pr'.1 == v) = true := by
                                                                rw [List.any_eq_true]; exact ⟨pr, hmem, by simp [hvEq]⟩
                                                              rw [hany] at hvFresh; simp at hvFresh
                                                        · cases hu' : (u == x') with
                                                          | false => rfl
                                                          | true =>
                                                              have hux : u = x' := by simpa [beq_iff_eq] using hu'
                                                              have huEq : pr.1 = u := hpx.trans hux.symm
                                                              have hany : idxEnv.any (fun pr' => pr'.1 == u) = true := by
                                                                rw [List.any_eq_true]; exact ⟨pr, hmem, by simp [huEq]⟩
                                                              rw [hany] at huFresh; simp at huFresh
                                                  exact hagMid x' n' (by simp [List.find?_cons, hneBoth.1, hneBoth.2, hf'])
                                                let eNext := envSet eMid u (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 (cur + 1))))
                                                have hagNext : adEnvAgrees idxEnv eNext :=
                                                  adEnvAgrees_drop_fresh u _ huFresh hagMidOuter
                                                have ⟨eEnd, mEnd, hremEval, hagEnd, hmEndLen, hxEnd, hθEnd⟩ :=
                                                  ihr (cur + 1) tailOps (by omega) htail eNext mMid
                                                    (evalRevOpsFwd θ stepOps x0) hagNext
                                                    (by simp [eNext, envLookup, envSet]) (by omega) hxMid hθMid
                                                refine ⟨eEnd, mEnd, ?_, hagEnd, by omega, ?_, hθEnd⟩
                                                · simp only [evalDeclCountLoop, hrawV, hviEq, hbodyEval, eNext] at hremEval ⊢
                                                  have hinc := evalBinop_add_nonneg_exact cur 1 (by omega)
                                                  change (evalBinop .i32 .add (Val.maskToWidth 32 (BitVec.ofNat 128 cur))
                                                    (Val.maskToWidth 32 1#128)).1 = _ at hinc
                                                  rw [hinc]
                                                  exact hremEval
                                                · rw [evalRevOpsFwd_append]; exact hxEnd
                                  have h0eq : (0 : BitVec 128) = Val.maskToWidth 32 (BitVec.ofNat 128 0) := by decide
                                  have ⟨e1, m1, hloopEval, hag1, hm1Len, hx1, hθ1⟩ :=
                                    hloop card 0 hdOps (by omega) hunr
                                      (envSet env u (.scalar 0)) mem x
                                      (adEnvAgrees_drop_fresh u _ huFresh hag)
                                      (by rw [h0eq]; simp [envLookup, envSet]) hlen hx hθ
                                  have hst1 : evalDeclDynStmt p sm exprFuel env mem (.forEdge u v dom body) = some (e1, m1) := by
                                    simp only [evalDeclDynStmt, hnb, hdom, hloopEval]
                                  exact chainRest hdOps e1 m1 hex.symm hst1 hag1 hm1Len hx1 hθ1
              | letS _ _ => simp at hex
              | spawn _ _ => simp at hex
              | retire _ _ => simp at hex
              | pushChan _ _ => simp at hex
              | popChan _ _ => simp at hex

private theorem foldl_append_dynBodies (dyns : List DynamicsDecl) (acc : List DynStmt) :
    dyns.foldl (fun a d => a ++ d.body) acc = acc ++ dyns.foldl (fun a d => a ++ d.body) [] := by
  induction dyns generalizing acc with
  | nil => simp
  | cons d rest ih =>
      simp only [List.foldl_cons, List.nil_append]
      rw [ih (acc ++ d.body), ih d.body, List.append_assoc]

private theorem evalDeclWorldItems_eq_dynStmts (p : DeclProg) (sm : DeclSlotMap) (exprFuel : Nat)
    (tick : BitVec 128) (items : List WorldItem)
    (hclks : (items.filterMap fun it => match it with | .dynamicsDecl d => some d | _ => none).all
      (fun d => match sm.lookupClock d.clk with
        | some ci => ci.rate == .rate1x && !dynStmtsNeedsSnapshot d.body
        | none => false) = true) :
    ∀ (env : Env) (mem : Mem),
      evalDeclWorldItems p sm exprFuel tick env mem items =
      evalDeclDynStmts p sm exprFuel env mem
        ((items.filterMap fun it => match it with | .dynamicsDecl d => some d | _ => none).foldl
          (fun acc d => acc ++ d.body) []) := by
  induction items with
  | nil => intro env mem; rfl
  | cons it rest ih =>
      intro env mem
      cases it with
      | dynamicsDecl d =>
          simp only [List.filterMap_cons, List.all_cons, Bool.and_eq_true] at hclks
          simp only [List.filterMap_cons, List.foldl_cons, List.nil_append]
          rw [foldl_append_dynBodies]
          rw [evalDeclDynStmts_append]
          cases hclk : sm.lookupClock d.clk with
          | none => simp [hclk] at hclks
          | some ci =>
              rw [hclk] at hclks
              simp only [Bool.and_eq_true, Bool.not_eq_true'] at hclks
              have hrate : ci.rate = .rate1x := by
                have hr := hclks.1.1
                cases hcr : ci.rate with
                | rate1x => rfl
                | rate4x => rw [hcr] at hr; exact absurd hr (by decide)
                | rate16x => rw [hcr] at hr; exact absurd hr (by decide)
                | rate64x => rw [hcr] at hr; exact absurd hr (by decide)
                | delayClock k => rw [hcr] at hr; cases hr
                | whenClock s => rw [hcr] at hr; cases hr
              have hnosnap : dynStmtsNeedsSnapshot d.body = false := hclks.1.2
              simp only [evalDeclWorldItems, evalDeclClockCond, hclk, hrate, hnosnap,
                show (1 : BitVec 128) ≠ 0 by decide, ↓reduceIte, Bool.false_eq_true]
              cases hbody : evalDeclDynStmts p sm exprFuel env mem d.body with
              | none => rfl
              | some em => exact ih hclks.2 em.1 em.2
      | _ =>
          simp only [List.filterMap_cons, evalDeclWorldItems] at hclks ⊢
          exact ih hclks env mem

/-- **Seam A Theorem (`extractRevAdFromDecl_matches_evalDeclStep`)**:
    For EVERY `.Wrela 2.0` program `p` accepted by `extractRevAdWithInfo p lossProbe? = some (L_decl, sm, info, prog)`,
    and EVERY state memory `mem` of size `≥ L_decl.stateBytes` (and `≥ 4`) whose state/parameter cells read `(x, θ)`:
    one reference tick `evalDeclStep p mem` succeeds with `some (mem', nextTick)` whose state cells
    equal `evalRevOpsFwd θ prog.ops x` **bit-for-bit across all `2^32` values** and whose parameter
    cells remain identically `θ`! -/
theorem extractRevAdFromDecl_matches_evalDeclStep (p : DeclProg)
    (lossProbe? : Option String) (L_decl : MemoryLayout) (sm : DeclSlotMap)
    (info : AdSlotInfo) (prog : RevAdProg)
    (hex : extractRevAdWithInfo p lossProbe? = some (L_decl, sm, info, prog))
    (mem : Mem) (hmemSz : L_decl.stateBytes ≤ (byteList mem.state).length) (h4 : 4 ≤ L_decl.stateBytes)
    (x θ : List (BitVec 32))
    (hx : readCellsAtOffs mem .state (adFieldsByteOffs sm info.stateFields) = some x)
    (hθ : readCellsAtOffs mem .state (adFieldsByteOffs sm info.paramFields) = some θ) :
    ∃ mem' nextTick,
      evalDeclStep p mem = some (mem', nextTick) ∧
      (byteList mem'.state).length = (byteList mem.state).length ∧
      readCellsAtOffs mem' .state (adFieldsByteOffs sm info.stateFields) = some (evalRevOpsFwd θ prog.ops x) ∧
      readCellsAtOffs mem' .state (adFieldsByteOffs sm info.paramFields) = some θ := by
  unfold extractRevAdWithInfo at hex
  split at hex
  · simp at hex
  · cases hlay : layoutOfDecl p with
    | none => simp [hlay] at hex
    | some lsm =>
        rcases lsm with ⟨Ld, smd⟩
        rw [hlay] at hex; dsimp only at hex
        split at hex
        · simp at hex
        · split at hex
          · simp at hex
          · rename_i hclksNot
            simp only [Bool.or_eq_true, Bool.not_eq_true', not_or] at hclksNot
            have hclks : (p.items.filterMap fun it => match it with | .dynamicsDecl d => some d | _ => none).all
                (fun d => match smd.lookupClock d.clk with
                  | some ci => ci.rate == .rate1x && !dynStmtsNeedsSnapshot d.body
                  | none => false) = true := by
              cases hb : ((p.items.filterMap fun it => match it with | .dynamicsDecl d => some d | _ => none).all _) <;> simp_all
            cases hwr : collectWrittenFields 64 _ with
            | none => rw [hwr] at hex; simp at hex
            | some written =>
                rw [hwr] at hex; dsimp only at hex
                split at hex
                · simp at hex
                · rename_i hoffNot
                  have hoffOk : adSlotOffsOk smd (buildAdSlotInfo smd written) Ld.stateBytes = true := by
                    cases hb : adSlotOffsOk smd (buildAdSlotInfo smd written) Ld.stateBytes <;> simp_all
                  cases hops : extractOpsFromDynStmts smd (buildAdSlotInfo smd written) 64 [] _ with
                  | none => rw [hops] at hex; simp at hex
                  | some ops =>
                      rw [hops] at hex
                      cases hlw : extractLossWeights p smd (buildAdSlotInfo smd written) lossProbe? with
                      | none => rw [hlw] at hex; simp at hex
                      | some lw =>
                          rw [hlw] at hex; dsimp only at hex
                          split at hex
                          · simp only [Option.some.injEq, Prod.mk.injEq] at hex
                            rcases hex with ⟨hLd, hsm', hinfo', hprog'⟩
                            subst hLd; subst hsm'; subst hinfo'; subst hprog'
                            have ⟨tick, htick⟩ := declReadI32_exists mem .state 0 (by dsimp [getSeg]; omega)
                            have ⟨env1, mem1, hstmts, _, hm1Len, hx1, hθ1⟩ :=
                              extractOpsFromDynStmts_sound p smd (buildAdSlotInfo smd written)
                                Ld.stateBytes hoffOk defaultDeclExprFuel (by decide) 64 [] _ ops hops
                                [] mem x θ (by intro _ _ h; simp at h) hmemSz hx hθ
                            have hitems : evalDeclWorldItems p smd defaultDeclExprFuel tick [] mem p.items =
                                some (env1, mem1) := by
                              rw [evalDeclWorldItems_eq_dynStmts p smd defaultDeclExprFuel tick p.items hclks [] mem]
                              exact hstmts
                            let nextTick := (evalBinop .i32 .add tick (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1
                            have ⟨mem2, hmem2⟩ := declWriteI32_exists mem1 .state 0 nextTick (by dsimp [getSeg]; omega)
                            have hm2Len := declWriteI32_state_length mem1 mem2 0 nextTick hmem2
                            have hb := adSlotOffsOk_bounds smd (buildAdSlotInfo smd written) Ld.stateBytes hoffOk
                            dsimp only at hb
                            have hsDisj0 : ∀ o ∈ adFieldsByteOffs smd (buildAdSlotInfo smd written).stateFields,
                                0 + 4 ≤ o ∨ o + 4 ≤ 0 := fun o ho => Or.inl (hb.2.2.1 o (List.mem_append_left _ ho)).1
                            have hpDisj0 : ∀ o ∈ adFieldsByteOffs smd (buildAdSlotInfo smd written).paramFields,
                                0 + 4 ≤ o ∨ o + 4 ≤ 0 := fun o ho => Or.inl (hb.2.2.1 o (List.mem_append_right _ ho)).1
                            refine ⟨mem2, nextTick, ?_, by omega, ?_, ?_⟩
                            · simp only [evalDeclStep, hlay, htick, hitems]
                              change Option.map (fun m2 => (m2, nextTick)) (declWriteI32 mem1 .state 0 nextTick) = some (mem2, nextTick)
                              rw [hmem2]; rfl
                            · rw [readCellsAtOffs_write_disj mem1 mem2 0 nextTick _ hmem2 hsDisj0, hx1]
                            · rw [readCellsAtOffs_write_disj mem1 mem2 0 nextTick _ hmem2 hpDisj0, hθ1]
                          · simp at hex

/-- Multi-tick Seam A corollary: `T` ticks of `evalDeclSteps` match `evalRevRolloutFwd prog.ops θ T x`
    bit-for-bit on ALL state cells while preserving parameter cells `θ`. -/
theorem extractRevAdFromDecl_matches_evalDeclSteps (p : DeclProg)
    (lossProbe? : Option String) (L_decl : MemoryLayout) (sm : DeclSlotMap)
    (info : AdSlotInfo) (prog : RevAdProg)
    (hex : extractRevAdWithInfo p lossProbe? = some (L_decl, sm, info, prog))
    (h4 : 4 ≤ L_decl.stateBytes) :
    ∀ (T : Nat) (mem : Mem) (x θ : List (BitVec 32)),
      L_decl.stateBytes ≤ (byteList mem.state).length →
      readCellsAtOffs mem .state (adFieldsByteOffs sm info.stateFields) = some x →
      readCellsAtOffs mem .state (adFieldsByteOffs sm info.paramFields) = some θ →
      ∃ memT retT,
        evalDeclSteps p mem T = some (memT, retT) ∧
        (byteList memT.state).length = (byteList mem.state).length ∧
        readCellsAtOffs memT .state (adFieldsByteOffs sm info.stateFields) =
          some (evalRevRolloutFwd prog.ops θ T x) ∧
        readCellsAtOffs memT .state (adFieldsByteOffs sm info.paramFields) = some θ := by
  intro T
  induction T with
  | zero =>
      intro mem x θ hmemSz hx hθ
      have ⟨t0, ht0⟩ := declReadI32_exists mem .state 0 (by dsimp [getSeg]; omega)
      exact ⟨mem, t0, by simp [evalDeclSteps, ht0], rfl, hx, hθ⟩
  | succ t ih =>
      intro mem x θ hmemSz hx hθ
      have ⟨m1, r1, hstep1, hm1Len, hx1, hθ1⟩ :=
        extractRevAdFromDecl_matches_evalDeclStep p lossProbe? L_decl sm info prog hex mem hmemSz h4 x θ hx hθ
      cases t with
      | zero =>
          exact ⟨m1, r1, by simp [evalDeclSteps, hstep1], hm1Len, hx1, hθ1⟩
      | succ t' =>
          have ⟨mT, rT, hsteps, hmTLen, hxT, hθT⟩ := ih m1 (evalRevOpsFwd θ prog.ops x) θ (by omega) hx1 hθ1
          refine ⟨mT, rT, ?_, by omega, hxT, hθT⟩
          simp only [evalDeclSteps, hstep1, Nat.succ_ne_zero, ↓reduceIte]
          exact hsteps

/-! ## 7. Certified $O(1)$-Memory Adjoint Lowerer (`lowerReversibleAdjoint`) -/

/-- Exact 32-bit wrapping multiplication by constant `c` (`|c| ≤ maxAdCoeff`) via `i64`.
    Zero saturation, 100% pure integer, compiles to BOTH `AuditWasm` and `AuditWGSL`! -/
def wrapMulConst32Expr (c : Int) (e : CoreExpr) : CoreExpr :=
  if c == 0 then .lit .i32 0
  else if c == 1 then e
  else if c == -1 then wrapSub32Expr (.lit .i32 0) e
  else if c > 0 then
    .castE .i32 (.binop .i64 .mul (.castE .i64 e) (.lit .i64 (BitVec.ofNat 128 c.toNat)))
  else
    let pos := (-c).toNat
    wrapSub32Expr (.lit .i32 0)
      (.castE .i32 (.binop .i64 .mul (.castE .i64 e) (.lit .i64 (BitVec.ofNat 128 pos))))

/-- Constant-memory `MemoryLayout` for executing `prog : RevAdProg` over ANY horizon `T`.
    Layout:
    - `state`:   `[0..4)` tick/flag, `[4 .. 4 + 4*nState)` primal state `x` (in-place!)
    - `input`:   `[0..4)` horizon `T`, `[4..8)` custom `yBar` flag,
                 `[8 .. 8 + 4*nParam)` params `θ`,
                 `[8 + 4*nParam .. 8 + 4*(nParam + nState))` custom `yBar`
    - `scratch`: `[0 .. 4*nState)` adjoint `xBar`,
                 `[4*nState .. 4*(nState + nParam))` param gradient `θBar` (STRICTLY $O(1)$ IN `T`!)
    - `output`:  `[0..4)` scalar loss `L(x_T)`,
                 `[4 .. 4 + 4*nParam)` `θBar`,
                 `[4 + 4*nParam .. 4 + 4*(nParam + nState))` `xBar0` -/
def adjointLayoutFor (prog : RevAdProg) : MemoryLayout :=
  { stateBytes := align64Pos (4 + 4 * prog.nState)
    inputBytes := align64Pos (8 + 4 * prog.nParam + 4 * prog.nState)
    tableBytes := 64
    outputBytes := align64Pos (4 + 4 * prog.nParam + 4 * prog.nState)
    evalBytes := 64
    scratchBytes := align64Pos (4 * (prog.nState + prog.nParam))
    maxAstNodes := 16384 }

/-- Check whether an existing `MemoryLayout` has enough capacity for `prog`'s $O(1)$ adjoint buffers. -/
def adjointLayoutFits (L : MemoryLayout) (prog : RevAdProg) : Bool :=
  L.valid &&
  decide (4 + 4 * prog.nState ≤ L.stateBytes) &&
  decide (8 + 4 * prog.nParam + 4 * prog.nState ≤ L.inputBytes) &&
  decide (4 + 4 * prog.nParam + 4 * prog.nState ≤ L.outputBytes) &&
  decide (4 * (prog.nState + prog.nParam) ≤ L.scratchBytes)

/-- Emit one forward `RevAdOp` as a `CoreStmt` mutating `state` in-place. -/
def lowerRevOpFwdStmt (L : MemoryLayout) : RevAdOp → CoreStmt
  | .addShear dst src c =>
      let st := stateSliceOf L
      let dOff := CoreExpr.lit .i32 (BitVec.ofNat 128 (4 + 4 * dst))
      let sOff := CoreExpr.lit .i32 (BitVec.ofNat 128 (4 + 4 * src))
      let term := wrapMulConst32Expr c (.loadE .state sOff .i32)
      .store st dOff .i32 (wrapAdd32Expr (.loadE .state dOff .i32) term)
  | .addParam dst pIdx c =>
      let st := stateSliceOf L
      let dOff := CoreExpr.lit .i32 (BitVec.ofNat 128 (4 + 4 * dst))
      let pOff := CoreExpr.lit .i32 (BitVec.ofNat 128 (8 + 4 * pIdx))
      let term := wrapMulConst32Expr c (.loadE .input pOff .i32)
      .store st dOff .i32 (wrapAdd32Expr (.loadE .state dOff .i32) term)
  | .addConst dst k =>
      let st := stateSliceOf L
      let dOff := CoreExpr.lit .i32 (BitVec.ofNat 128 (4 + 4 * dst))
      let kBv := Val.maskToWidth 32 (BitVec.ofInt 128 k)
      .store st dOff .i32 (wrapAdd32Expr (.loadE .state dOff .i32) (.lit .i32 kBv))
  | .fluxParam u v pIdx c =>
      let st := stateSliceOf L
      let uOff := CoreExpr.lit .i32 (BitVec.ofNat 128 (4 + 4 * u))
      let vOff := CoreExpr.lit .i32 (BitVec.ofNat 128 (4 + 4 * v))
      let pOff := CoreExpr.lit .i32 (BitVec.ofNat 128 (8 + 4 * pIdx))
      .seq (.assign "__ad_q" (wrapMulConst32Expr c (.loadE .input pOff .i32)))
        (.seq (.store st uOff .i32 (wrapSub32Expr (.loadE .state uOff .i32) (.var "__ad_q")))
              (.store st vOff .i32 (wrapAdd32Expr (.loadE .state vOff .i32) (.var "__ad_q"))))

/-- Emit one joint backward rewind + adjoint `RevAdOp` as a `CoreStmt`:
    rewinds `state` in-place AND accumulates `(xBar, θBar)` in `scratch` ($O(1)$!). -/
def lowerRevOpBwdJointStmt (L : MemoryLayout) (nState : Nat) : RevAdOp → CoreStmt
  | .addShear dst src c =>
      let st := stateSliceOf L
      let sc := scratchSliceOf L
      let dOff := CoreExpr.lit .i32 (BitVec.ofNat 128 (4 + 4 * dst))
      let sOff := CoreExpr.lit .i32 (BitVec.ofNat 128 (4 + 4 * src))
      let xbDst := CoreExpr.lit .i32 (BitVec.ofNat 128 (4 * dst))
      let xbSrc := CoreExpr.lit .i32 (BitVec.ofNat 128 (4 * src))
      let rewindS := .store st dOff .i32
        (wrapSub32Expr (.loadE .state dOff .i32) (wrapMulConst32Expr c (.loadE .state sOff .i32)))
      let adjS := .store sc xbSrc .i32
        (wrapAdd32Expr (.loadE .scratch xbSrc .i32) (wrapMulConst32Expr c (.loadE .scratch xbDst .i32)))
      .seq rewindS adjS
  | .addParam dst pIdx c =>
      let st := stateSliceOf L
      let sc := scratchSliceOf L
      let dOff := CoreExpr.lit .i32 (BitVec.ofNat 128 (4 + 4 * dst))
      let pOff := CoreExpr.lit .i32 (BitVec.ofNat 128 (8 + 4 * pIdx))
      let xbDst := CoreExpr.lit .i32 (BitVec.ofNat 128 (4 * dst))
      let tbOff := CoreExpr.lit .i32 (BitVec.ofNat 128 (4 * (nState + pIdx)))
      let rewindS := .store st dOff .i32
        (wrapSub32Expr (.loadE .state dOff .i32) (wrapMulConst32Expr c (.loadE .input pOff .i32)))
      let adjS := .store sc tbOff .i32
        (wrapAdd32Expr (.loadE .scratch tbOff .i32) (wrapMulConst32Expr c (.loadE .scratch xbDst .i32)))
      .seq rewindS adjS
  | .addConst dst k =>
      let st := stateSliceOf L
      let dOff := CoreExpr.lit .i32 (BitVec.ofNat 128 (4 + 4 * dst))
      let kBv := Val.maskToWidth 32 (BitVec.ofInt 128 k)
      .store st dOff .i32 (wrapSub32Expr (.loadE .state dOff .i32) (.lit .i32 kBv))
  | .fluxParam u v pIdx c =>
      let st := stateSliceOf L
      let sc := scratchSliceOf L
      let uOff := CoreExpr.lit .i32 (BitVec.ofNat 128 (4 + 4 * u))
      let vOff := CoreExpr.lit .i32 (BitVec.ofNat 128 (4 + 4 * v))
      let pOff := CoreExpr.lit .i32 (BitVec.ofNat 128 (8 + 4 * pIdx))
      let xbU := CoreExpr.lit .i32 (BitVec.ofNat 128 (4 * u))
      let xbV := CoreExpr.lit .i32 (BitVec.ofNat 128 (4 * v))
      let tbOff := CoreExpr.lit .i32 (BitVec.ofNat 128 (4 * (nState + pIdx)))
      let rewindS :=
        .seq (.assign "__ad_q" (wrapMulConst32Expr c (.loadE .input pOff .i32)))
          (.seq (.store st vOff .i32 (wrapSub32Expr (.loadE .state vOff .i32) (.var "__ad_q")))
                (.store st uOff .i32 (wrapAdd32Expr (.loadE .state uOff .i32) (.var "__ad_q"))))
      let diffE := wrapSub32Expr (.loadE .scratch xbV .i32) (.loadE .scratch xbU .i32)
      let adjS := .store sc tbOff .i32
        (wrapAdd32Expr (.loadE .scratch tbOff .i32) (wrapMulConst32Expr c diffE))
      .seq rewindS adjS

private def seqStmts : List CoreStmt → CoreStmt
  | [] => .skip
  | [s] => s
  | s :: rest => .seq s (seqStmts rest)

/-- Exact 32-bit wrapping multiplication `(a * b) mod 2^32` for ANY two 32-bit `CoreExpr`s
    via 16-bit half-word splitting in `i64` (each product `< 2^32 < 2^63`, ZERO saturation ever!). -/
def wrapMul32Stmt (dst : String) (aE bE : CoreExpr) : CoreStmt :=
  seqStmts
    [ .assign "__wm_a" aE
    , .assign "__wm_b" bE
    , .assign "__wm_alo" (.binop .i32 .band (.var "__wm_a") (.lit .i32 0xFFFF))
    , .assign "__wm_ahi" (.binop .i32 .band (.binop .i32 .shr (.var "__wm_a") (.lit .i32 16)) (.lit .i32 0xFFFF))
    , .assign "__wm_blo" (.binop .i32 .band (.var "__wm_b") (.lit .i32 0xFFFF))
    , .assign "__wm_bhi" (.binop .i32 .band (.binop .i32 .shr (.var "__wm_b") (.lit .i32 16)) (.lit .i32 0xFFFF))
    , .assign "__wm_p0" (.castE .i32 (.binop .i64 .mul (.castE .i64 (.var "__wm_alo")) (.castE .i64 (.var "__wm_blo"))))
    , .assign "__wm_c1" (.castE .i32 (.binop .i64 .mul (.castE .i64 (.var "__wm_alo")) (.castE .i64 (.var "__wm_bhi"))))
    , .assign "__wm_c2" (.castE .i32 (.binop .i64 .mul (.castE .i64 (.var "__wm_ahi")) (.castE .i64 (.var "__wm_blo"))))
    , .assign "__wm_cm" (.binop .i32 .band (wrapAdd32Expr (.var "__wm_c1") (.var "__wm_c2")) (.lit .i32 0xFFFF))
    , .assign "__wm_hi" (.castE .i32 (.binop .i64 .mul (.castE .i64 (.var "__wm_cm")) (.lit .i64 65536)))
    , .assign dst (wrapAdd32Expr (.var "__wm_p0") (.var "__wm_hi")) ]

/-- Build the `step_adjoint` `CoreFn` (`FnKind.step`) that runs:
    1. `T` forward ticks in-place on `state` (`O(1)` memory, ZERO state tape!),
    2. Initializes `scratch` adjoints `xBar := yBar` & `θBar := 0` and computes forward loss `L(x_T)`,
    3. `T` backward joint rewind + adjoint ticks restoring `state` bit-for-bit to `x0` while
       accumulating `(xBar0, θBar)`,
    4. Writes `(L(x_T), θBar, xBar0)` to `output` and returns `L(x_T)`. -/
def lowerRevAdStepFn (L : MemoryLayout) (prog : RevAdProg) : CoreFn :=
  let sc := scratchSliceOf L
  let out := outputSliceOf L
  let fwdTick := seqStmts (prog.ops.map (lowerRevOpFwdStmt L))
  let bwdTick := seqStmts (prog.ops.reverse.map (lowerRevOpBwdJointStmt L prog.nState))
  -- Load yBar into scratch[0..4*nState) (either custom from input if input[4]!=0, or prog.lossWeights)
  let initXBarStmts := (List.range prog.nState).map fun i =>
    let w := prog.lossWeights.getD i 1
    let wBv := Val.maskToWidth 32 (BitVec.ofInt 128 w)
    let scOff := CoreExpr.lit .i32 (BitVec.ofNat 128 (4 * i))
    let inOff := CoreExpr.lit .i32 (BitVec.ofNat 128 (8 + 4 * prog.nParam + 4 * i))
    .ifStmt (.binop .i32 .ne (.var "__ad_custom_y") (.lit .i32 0))
      (.store sc scOff .i32 (.loadE .input inOff .i32))
      (.store sc scOff .i32 (.lit .i32 wBv))
  -- Zero θBar in scratch[4*nState .. 4*(nState + nParam))
  let zeroThetaBarStmts := (List.range prog.nParam).map fun j =>
    let scOff := CoreExpr.lit .i32 (BitVec.ofNat 128 (4 * (prog.nState + j)))
    .store sc scOff .i32 (.lit .i32 0)
  -- Compute exact wrapping scalar loss L(x_T) = ∑ yBar[i] * x_T[i] (mod 2^32) at tick T
  let lossLoop : CoreStmt :=
    let stOff := CoreExpr.binop .i32 .add (.lit .i32 4) (.binop .i32 .mul (.var "__ad_i") (.lit .i32 4))
    let scOff := CoreExpr.binop .i32 .mul (.var "__ad_i") (.lit .i32 4)
    .seq (.assign "__ad_loss" (.lit .i32 0))
      (.seq (.assign "__ad_i" (.lit .i32 0))
        (.whileStmt (.binop .i32 .lt (.var "__ad_i") (.lit .i32 (BitVec.ofNat 128 prog.nState)))
          (.seq (wrapMul32Stmt "__ad_prod" (.loadE .scratch scOff .i32) (.loadE .state stOff .i32))
            (.seq (.assign "__ad_loss" (wrapAdd32Expr (.var "__ad_loss") (.var "__ad_prod")))
                  (.assign "__ad_i" (.binop .i32 .add (.var "__ad_i") (.lit .i32 1)))))))
  -- Copy θBar & xBar0 to output
  let copyThetaOut := (List.range prog.nParam).map fun j =>
    let scOff := CoreExpr.lit .i32 (BitVec.ofNat 128 (4 * (prog.nState + j)))
    let outOff := CoreExpr.lit .i32 (BitVec.ofNat 128 (4 + 4 * j))
    .store out outOff .i32 (.loadE .scratch scOff .i32)
  let copyXBarOut := (List.range prog.nState).map fun i =>
    let scOff := CoreExpr.lit .i32 (BitVec.ofNat 128 (4 * i))
    let outOff := CoreExpr.lit .i32 (BitVec.ofNat 128 (4 + 4 * prog.nParam + 4 * i))
    .store out outOff .i32 (.loadE .scratch scOff .i32)
  let body : CoreStmt :=
    seqStmts
      [ .assign "__ad_T" (.loadE .input (.lit .i32 0) .i32)
      , .assign "__ad_custom_y" (.loadE .input (.lit .i32 4) .i32)
      -- Forward rollout (T ticks in-place, ZERO trajectory tape!)
      , .assign "__ad_t" (.lit .i32 0)
      , .whileStmt (.binop .i32 .lt (.var "__ad_t") (.var "__ad_T"))
          (.seq fwdTick (.assign "__ad_t" (.binop .i32 .add (.var "__ad_t") (.lit .i32 1))))
      -- Initialize O(1) adjoint buffer in scratch & evaluate scalar loss at tick T
      , seqStmts initXBarStmts
      , seqStmts zeroThetaBarStmts
      , lossLoop
      , .store out (.lit .i32 0) .i32 (.var "__ad_loss")
      -- Backward joint rewind + adjoint accumulation (T ticks in-place, restores state to tick 0!)
      , .whileStmt (.binop .i32 .gt (.var "__ad_t") (.lit .i32 0))
          (.seq bwdTick (.assign "__ad_t" (.binop .i32 .sub (.var "__ad_t") (.lit .i32 1))))
      -- Emit gradients to output
      , seqStmts copyThetaOut
      , seqStmts copyXBarOut
      , .returnStmt (.var "__ad_loss") ]
  { name := "step_adjoint"
    kind := .step
    isComptime := false
    params := []
    locals := localsForStmt [] body
    slices := stepSlicesOf L
    body := body
    retTy := .i32 }

/-- Build a companion `init_adjoint` `CoreFn` initializing `state[4 .. 4 + 4*nState)` to `prog.initState`. -/
def lowerRevAdInitFn (L : MemoryLayout) (prog : RevAdProg) : CoreFn :=
  let st := stateSliceOf L
  let writes := (List.range prog.nState).map fun i =>
    let iv := prog.initState.getD i 0
    let bv := Val.maskToWidth 32 (BitVec.ofInt 128 iv)
    .store st (.lit .i32 (BitVec.ofNat 128 (4 + 4 * i))) .i32 (.lit .i32 bv)
  let body := seqStmts ([.store st (.lit .i32 0) .i32 (.lit .i32 0)] ++ writes ++ [.returnStmt (.lit .i32 1)])
  { name := "init_adjoint"
    kind := .step
    isComptime := false
    params := []
    locals := localsForStmt [] body
    slices := stepSlicesOf L
    body := body
    retTy := .i32 }

/-- Build a complete `CoreProg` for `prog : RevAdProg` under layout `L`. -/
def lowerRevAdCoreProg (L : MemoryLayout) (prog : RevAdProg) : CoreProg :=
  { fns := [lowerRevAdStepFn L prog, lowerRevAdInitFn L prog], tableBytes := ByteArray.empty }

/-- **Certified $O(1)$-Memory Reversible Adjoint Lowerer (`lowerReversibleAdjoint`)**:
    Extracts the reversible differentiable dynamics from `p : DeclProg`, verifies
    `L` accommodates its constant-size buffers, and emits a verified `CoreProg`
    compilable to BOTH `AuditWasm` and `AuditWGSL` (strictly $O(1)$ memory in horizon `T`). -/
def lowerReversibleAdjoint (L : MemoryLayout) (_sm : DeclSlotMap) (p : DeclProg)
    (lossProbe? : Option String := none) : Option CoreProg :=
  match extractRevAdFromDecl p lossProbe? with
  | none => none
  | some prog =>
      if !adjointLayoutFits L prog then none
      else
        let cp := lowerRevAdCoreProg L prog
        if runtimeProgOkBoolLayout L cp then some cp else none

/-- Auto-layout variant returning `(L, prog, cp)` ready for `compileDevLayout` and `compileWgslLayout`. -/
def lowerReversibleAdjointAuto (p : DeclProg) (lossProbe? : Option String := none) :
    Option (MemoryLayout × RevAdProg × CoreProg) :=
  match extractRevAdFromDecl p lossProbe? with
  | none => none
  | some prog =>
      let L := adjointLayoutFor prog
      if !adjointLayoutFits L prog then none
      else
        let cp := lowerRevAdCoreProg L prog
        if runtimeProgOkBoolLayout L cp then some (L, prog, cp) else none

/-! ### Seam B Formal Proof: `lowerReversibleAdjoint_matches_evalDeclReverseAD` -/

private theorem ad_val_ofTy_i32 (v : BitVec 128) : Val.ofTy .i32 v = some (.scalar (Val.maskToWidth 32 v)) := rfl
private theorem ad_val_ofTy_i64 (v : BitVec 128) : Val.ofTy .i64 v = some (.scalar (Val.maskToWidth 64 v)) := rfl

private theorem ad_evalStmt_if_false (cp : CoreProg) (f : Nat) (slices : List SliceRef)
    (env env' : Env) (m m' : Mem) (cond : CoreExpr) (t e : CoreStmt) (cc ce : CovMask) (fl : Flow)
    (hc : evalExpr .step slices env m cond = some (.scalar 0, cc))
    (he : evalStmt cp f .step slices env m e = some (env', m', ce, fl)) :
    evalStmt cp (f + 1) .step slices env m (.ifStmt cond t e) = some (env', m', cc ||| ce, fl) := by
  simp only [evalStmt, hc, scalarOf, ↓reduceIte, he]

private theorem ad_evalStmt_if_true (cp : CoreProg) (f : Nat) (slices : List SliceRef)
    (env env' : Env) (m m' : Mem) (cond : CoreExpr) (t e : CoreStmt) (bc : BitVec 128)
    (cc ct : CovMask) (fl : Flow) (hne : bc ≠ 0)
    (hc : evalExpr .step slices env m cond = some (.scalar bc, cc))
    (ht : evalStmt cp f .step slices env m t = some (env', m', ct, fl)) :
    evalStmt cp (f + 1) .step slices env m (.ifStmt cond t e) = some (env', m', cc ||| ct, fl) := by
  simp only [evalStmt, hc, scalarOf, hne, ↓reduceIte, ht]

private theorem ad_evalStmt_seq_combine (prog : CoreProg) (kind : FnKind) (slices : List SliceRef)
    (e0 e1 e2 : Env) (m0 m1 m2 : Mem) (f1 f2 : Nat) (c1 c2 : CovMask)
    (s1 s2 : CoreStmt) (fl2 : Flow)
    (h1 : evalStmt prog f1 kind slices e0 m0 s1 = some (e1, m1, c1, .normal))
    (h2 : evalStmt prog f2 kind slices e1 m1 s2 = some (e2, m2, c2, fl2)) :
    ∃ f c, evalStmt prog f kind slices e0 m0 (.seq s1 s2) = some (e2, m2, c, fl2) := by
  let f := Nat.max f1 f2
  have h1' := (rvsdg_evalStmt_fuel_mono prog f1 f (Nat.le_max_left _ _)).1 _ _ _ _ _ _ h1
  have h2' := (rvsdg_evalStmt_fuel_mono prog f2 f (Nat.le_max_right _ _)).1 _ _ _ _ _ _ h2
  exact ⟨f + 1, c1 ||| c2, by simp only [evalStmt, h1', h2']⟩

private theorem ad_evalStmt_seqStmts_cons (prog : CoreProg) (kind : FnKind) (slices : List SliceRef)
    (e0 e1 e2 : Env) (m0 m1 m2 : Mem) (f1 f2 : Nat) (c1 c2 : CovMask)
    (s : CoreStmt) (rest : List CoreStmt) (fl2 : Flow)
    (h1 : evalStmt prog f1 kind slices e0 m0 s = some (e1, m1, c1, .normal))
    (h2 : evalStmt prog f2 kind slices e1 m1 (seqStmts rest) = some (e2, m2, c2, fl2)) :
    ∃ f c, evalStmt prog f kind slices e0 m0 (seqStmts (s :: rest)) = some (e2, m2, c, fl2) := by
  cases rest with
  | nil =>
      simp only [seqStmts] at h2 ⊢
      cases f2 with
      | zero => simp [evalStmt] at h2
      | succ k =>
          simp only [evalStmt, Option.some.injEq, Prod.mk.injEq] at h2
          rcases h2 with ⟨he, hm, _, hfl⟩
          subst he; subst hm; subst hfl
          exact ⟨f1, c1, h1⟩
  | cons s2 tl =>
      simp only [seqStmts] at h2 ⊢
      exact ad_evalStmt_seq_combine prog kind slices e0 e1 e2 m0 m1 m2 f1 f2 c1 c2 s (seqStmts (s2 :: tl)) fl2 h1 h2

private theorem ad_evalStmt_seqStmts_append (prog : CoreProg) (kind : FnKind) (slices : List SliceRef)
    (a b : List CoreStmt) :
    ∀ (e0 e1 e2 : Env) (m0 m1 m2 : Mem) (f1 f2 : Nat) (c1 c2 : CovMask) (fl2 : Flow),
      evalStmt prog f1 kind slices e0 m0 (seqStmts a) = some (e1, m1, c1, .normal) →
      evalStmt prog f2 kind slices e1 m1 (seqStmts b) = some (e2, m2, c2, fl2) →
      ∃ f c, evalStmt prog f kind slices e0 m0 (seqStmts (a ++ b)) = some (e2, m2, c, fl2) := by
  induction a with
  | nil =>
      intro e0 e1 e2 m0 m1 m2 f1 f2 c1 c2 fl2 h1 h2
      cases f1 with
      | zero => simp [seqStmts, evalStmt] at h1
      | succ k =>
          simp only [seqStmts, evalStmt, Option.some.injEq, Prod.mk.injEq] at h1
          rcases h1 with ⟨he, hm, _, _⟩; subst he; subst hm
          exact ⟨f2, c2, h2⟩
  | cons s rest ih =>
      intro e0 e1 e2 m0 m1 m2 f1 f2 c1 c2 fl2 h1 h2
      cases rest with
      | nil =>
          simp only [List.cons_append, List.nil_append, seqStmts] at h1 ⊢
          exact ad_evalStmt_seqStmts_cons prog kind slices e0 e1 e2 m0 m1 m2 f1 f2 c1 c2 s b fl2 h1 h2
      | cons s2 tl =>
          simp only [List.cons_append]
          cases f1 with
          | zero => simp [seqStmts, evalStmt] at h1
          | succ k =>
              simp only [seqStmts, evalStmt] at h1
              cases hs : evalStmt prog k kind slices e0 m0 s with
              | none => simp [hs] at h1
              | some r1 =>
                  rcases r1 with ⟨em, mm, cm, fm⟩
                  rw [hs] at h1
                  cases fm with
                  | returnF _ => simp at h1
                  | breakF => simp at h1
                  | normal =>
                      dsimp only at h1
                      cases hrest : evalStmt prog k kind slices em mm (seqStmts (s2 :: tl)) with
                      | none => simp [hrest] at h1
                      | some r2 =>
                          rcases r2 with ⟨e1', m1', c1', fl1'⟩
                          rw [hrest] at h1
                          simp only [Option.some.injEq, Prod.mk.injEq] at h1
                          rcases h1 with ⟨he1, hm1, _, hfl1⟩
                          subst he1; subst hm1; subst hfl1
                          obtain ⟨fb, cb, hrb⟩ := ih em e1' e2 mm m1' m2 k f2 c1' c2 fl2 hrest h2
                          exact ad_evalStmt_seqStmts_cons prog kind slices e0 em e2 m0 mm m2 k fb cm cb s (s2 :: tl ++ b) fl2 hs hrb

private theorem ad_stepSlices_contains (L : MemoryLayout) (seg : Segment) (off : Nat)
    (hoff : off + 4 ≤ segSizeOf L seg) :
    (stepSlicesOf L).any (fun s =>
      s.containsSlice { seg := seg, off := off, len := 4, isMut := false }) = true := by
  apply List.any_eq_true.mpr
  cases seg with
  | state =>
      refine ⟨{ seg := .state, off := 0, len := L.stateBytes, isMut := true }, by simp [stepSlicesOf], ?_⟩
      simp [SliceRef.containsSlice, segSizeOf] at hoff ⊢; omega
  | input =>
      refine ⟨{ seg := .input, off := 0, len := L.inputBytes, isMut := false }, by simp [stepSlicesOf], ?_⟩
      simp [SliceRef.containsSlice, segSizeOf] at hoff ⊢; omega
  | table =>
      refine ⟨{ seg := .table, off := 0, len := L.tableBytes, isMut := false }, by simp [stepSlicesOf], ?_⟩
      simp [SliceRef.containsSlice, segSizeOf] at hoff ⊢; omega
  | output =>
      refine ⟨{ seg := .output, off := 0, len := L.outputBytes, isMut := true }, by simp [stepSlicesOf], ?_⟩
      simp [SliceRef.containsSlice, segSizeOf] at hoff ⊢; omega
  | evalSeg =>
      refine ⟨{ seg := .evalSeg, off := 0, len := L.evalBytes, isMut := true }, by simp [stepSlicesOf], ?_⟩
      simp [SliceRef.containsSlice, segSizeOf] at hoff ⊢; omega
  | scratch =>
      refine ⟨{ seg := .scratch, off := 0, len := L.scratchBytes, isMut := true }, by simp [stepSlicesOf], ?_⟩
      simp [SliceRef.containsSlice, segSizeOf] at hoff ⊢; omega

private theorem ad_stepSlices_disjointFromLiveMut (L : MemoryLayout) (seg : Segment) (off : Nat)
    (hoff : off + 4 ≤ segSizeOf L seg) :
    SliceRef.disjointFromLiveMut { seg := seg, off := off, len := 4, isMut := false } (stepSlicesOf L) = true := by
  unfold SliceRef.disjointFromLiveMut stepSlicesOf
  cases seg <;>
    simp [SliceRef.slicesDisjoint, SliceRef.containsSlice, segSizeOf] at hoff ⊢ <;>
    omega

private theorem ad_stepSlices_filter_disjoint (L : MemoryLayout) (seg : Segment) (off : Nat)
    (hseg : seg = .state ∨ seg = .scratch ∨ seg = .output ∨ seg = .evalSeg) :
    let sl : SliceRef := { seg := seg, off := 0, len := segSizeOf L seg, isMut := true }
    let eff : SliceRef := { seg := seg, off := off, len := 4, isMut := true }
    ((stepSlicesOf L).filter (fun o => !(o == sl))).all (fun o => eff.slicesDisjoint o) = true := by
  rcases hseg with rfl | rfl | rfl | rfl <;>
    simp [stepSlicesOf, segSizeOf, SliceRef.slicesDisjoint]

private theorem ad_loadBytes_eq_declReadI32 (L : MemoryLayout) (mem : Mem) (hwf : mem.WFLayout L)
    (seg : Segment) (off : Nat) :
    let sl : SliceRef := { seg := seg, off := off, len := 4, isMut := false }
    (if (stepSlicesOf L).any (fun s => s.containsSlice sl) then
      match loadBytes .step mem sl (stepSlicesOf L) with
      | none => none
      | some bs => some (decodeScalar .i32 bs)
     else none) = declReadI32 mem seg off := by
  have hlen : (byteList (getSeg mem seg)).length = segSizeOf L seg := hwf seg
  unfold declReadI32
  by_cases hoff : off + 4 ≤ (byteList (getSeg mem seg)).length
  · have hoff' : off + 4 ≤ segSizeOf L seg := hlen ▸ hoff
    have hcont := ad_stepSlices_contains L seg off hoff'
    have hcanR : canRead .step seg = true := by cases seg <;> rfl
    have hinb : ({ seg := seg, off := off, len := 4, isMut := false } : SliceRef).inBounds mem = true := by
      unfold SliceRef.inBounds; simp [hoff]
    have hdisj := ad_stepSlices_disjointFromLiveMut L seg off hoff'
    simp only [hcont, ↓reduceIte, loadBytes, hcanR, hinb, hdisj, Bool.and_self, hoff]
  · have hno : ¬(off + 4 ≤ segSizeOf L seg) := fun h => hoff (hlen.symm ▸ h)
    have hnot : (stepSlicesOf L).any (fun s =>
        s.containsSlice { seg := seg, off := off, len := 4, isMut := false }) = false := by
      cases seg <;> simp [stepSlicesOf, SliceRef.containsSlice, segSizeOf] at hno ⊢ <;> omega
    simp [hnot, hoff]

private theorem ad_storeBytes_eq_declWriteI32 (L : MemoryLayout) (mem : Mem) (hwf : mem.WFLayout L)
    (seg : Segment) (hseg : seg = .state ∨ seg = .scratch ∨ seg = .output ∨ seg = .evalSeg)
    (off : Nat) (v : BitVec 128) :
    let sl : SliceRef := { seg := seg, off := 0, len := segSizeOf L seg, isMut := true }
    let eff : SliceRef := { sl with off := sl.off + off, len := 4 }
    let others := (stepSlicesOf L).filter (fun o => !(o == sl))
    (if off + 4 ≤ sl.len then storeBytes .step mem eff (encodeScalar .i32 v) others else none) =
      declWriteI32 mem seg off v := by
  have hlen : (byteList (getSeg mem seg)).length = segSizeOf L seg := hwf seg
  have hcw : canWrite .step seg = true := by rcases hseg with rfl | rfl | rfl | rfl <;> rfl
  have hencLen := encodeScalar_i32_len v
  have hdisj := ad_stepSlices_filter_disjoint L seg off hseg
  unfold declWriteI32
  by_cases hoff : off + 4 ≤ segSizeOf L seg
  · have hoff' : off + 4 ≤ (byteList (getSeg mem seg)).length := hlen.symm ▸ hoff
    have hinb : ({ seg := seg, off := off, len := 4, isMut := true } : SliceRef).inBounds mem = true := by
      unfold SliceRef.inBounds; simp [hoff']
    simp only [hoff, hoff', ↓reduceIte, storeBytes, storeBytesDisjoint, Nat.zero_add,
      hcw, hinb, hencLen, beq_self_eq_true, Bool.and_self, hdisj, writeSegBytes]
  · have hoff' : ¬(off + 4 ≤ (byteList (getSeg mem seg)).length) := fun h => hoff (hlen ▸ h)
    simp [hoff, hoff']

private theorem ad_declWriteI32_preserves_WF (L : MemoryLayout) (mem m2 : Mem) (seg : Segment)
    (off : Nat) (v : BitVec 128) (hwf : mem.WFLayout L)
    (hwr : declWriteI32 mem seg off v = some m2) : m2.WFLayout L := by
  unfold declWriteI32 at hwr
  by_cases hoff : off + 4 ≤ (byteList (getSeg mem seg)).length
  · simp only [hoff, ↓reduceIte, Option.some.injEq] at hwr; subst hwr
    intro s
    by_cases hs : s = seg
    · subst hs
      have hlen : (byteList (getSeg mem s)).length = segSizeOf L s := hwf s
      have henc := encodeScalar_i32_len v
      cases s <;> simp [getSeg, setSeg, byteList_ofBytesList, List.length_append, List.length_take,
        List.length_drop, henc] at hoff hlen ⊢ <;> omega
    · have hsWF := hwf s
      cases s <;> cases seg <;> first | exact absurd rfl hs | simpa [getSeg, setSeg] using hsWF
  · simp [hoff] at hwr

private theorem ad_declWriteI32_other_seg (m m2 : Mem) (seg1 seg2 : Segment) (off : Nat) (v : BitVec 128)
    (hne : seg1 ≠ seg2) (hw : declWriteI32 m seg1 off v = some m2) :
    getSeg m2 seg2 = getSeg m seg2 := by
  unfold declWriteI32 at hw
  dsimp only at hw
  split at hw
  · injection hw with hm; subst hm
    cases seg1 <;> cases seg2 <;> first | exact absurd rfl hne | rfl
  · simp at hw

private theorem ad_declReadI32_writeI32_seg_same (m m2 : Mem) (seg : Segment) (off : Nat) (v : BitVec 128)
    (hw : declWriteI32 m seg off v = some m2) :
    declReadI32 m2 seg off = some (Val.maskToWidth 32 v) := by
  have hgetSet : ∀ (bs : ByteArray), getSeg (setSeg m seg bs) seg = bs := by
    intro bs; cases seg <;> rfl
  unfold declWriteI32 at hw
  dsimp only at hw
  split at hw
  · rename_i hle
    injection hw with hm; subst hm
    unfold declReadI32
    dsimp only
    rw [hgetSet, byteList_ofBytesList]
    have henc := encodeScalar_i32_len v
    have hr2 : off + 4 ≤ ((byteList (getSeg m seg)).take off ++ byteList (encodeScalar .i32 v) ++
        (byteList (getSeg m seg)).drop (off + 4)).length := by
      simp only [List.length_append, List.length_take, List.length_drop, henc]; omega
    simp only [hr2, ↓reduceIte, Option.some.injEq]
    rw [list_drop_take_write_same (byteList (getSeg m seg)) (byteList (encodeScalar .i32 v)) off henc hle,
        ofBytesList_byteList]
    have hdec : decodeScalar .i32 (encodeScalar .i32 v) = Val.maskToWidth 32 v := by
      let m0 : Mem := ⟨ofBytesList [0, 0, 0, 0], ByteArray.empty, ByteArray.empty, ByteArray.empty, ByteArray.empty, ByteArray.empty⟩
      have hm0Len : 0 + 4 ≤ (byteList (getSeg m0 .state)).length := by decide
      obtain ⟨m0', hm0'⟩ := declWriteI32_exists m0 .state 0 v hm0Len
      have hsame := declReadI32_writeI32_same m0 m0' 0 v hm0'
      unfold declWriteI32 at hm0'; dsimp only at hm0'; simp only [hm0Len, ↓reduceIte, Option.some.injEq] at hm0'
      subst hm0'
      unfold declReadI32 at hsame
      dsimp only [setSeg, getSeg, m0] at hsame
      rw [byteList_ofBytesList] at hsame
      have hl4 : 0 + 4 ≤ ((byteList (ofBytesList [0, 0, 0, 0])).take 0 ++ byteList (encodeScalar .i32 v) ++
          (byteList (ofBytesList [0, 0, 0, 0])).drop (0 + 4)).length := by
        simp only [List.length_append, List.length_take, List.length_drop, henc]; omega
      simp only [hl4, ↓reduceIte, Option.some.injEq] at hsame
      rw [list_drop_take_write_same (byteList (ofBytesList [0, 0, 0, 0])) (byteList (encodeScalar .i32 v)) 0 henc (by decide),
          ofBytesList_byteList] at hsame
      exact hsame
    exact hdec
  · simp at hw

private theorem ad_declReadI32_writeI32_seg_disj (m m2 : Mem) (seg : Segment) (offW offR : Nat) (v : BitVec 128)
    (hw : declWriteI32 m seg offW v = some m2)
    (hdisj : offW + 4 ≤ offR ∨ offR + 4 ≤ offW) :
    declReadI32 m2 seg offR = declReadI32 m seg offR := by
  have hgetSet : ∀ (bs : ByteArray), getSeg (setSeg m seg bs) seg = bs := by
    intro bs; cases seg <;> rfl
  unfold declWriteI32 at hw
  dsimp only at hw
  split at hw
  · rename_i hle
    injection hw with hm; subst hm
    unfold declReadI32
    dsimp only
    rw [hgetSet, byteList_ofBytesList]
    have henc := encodeScalar_i32_len v
    have hlenEq : ((byteList (getSeg m seg)).take offW ++ byteList (encodeScalar .i32 v) ++
        (byteList (getSeg m seg)).drop (offW + 4)).length = (byteList (getSeg m seg)).length := by
      simp only [List.length_append, List.length_take, List.length_drop, henc]; omega
    rw [list_drop_take_write_disj (byteList (getSeg m seg)) (byteList (encodeScalar .i32 v)) offW offR henc hle hdisj,
        hlenEq]
  · simp at hw

private theorem readCellsAtOffs_other_seg (m1 m2 : Mem) (seg : Segment) (offs : List Nat)
    (heq : getSeg m2 seg = getSeg m1 seg) :
    readCellsAtOffs m2 seg offs = readCellsAtOffs m1 seg offs := by
  induction offs with
  | nil => rfl
  | cons o rest ih => simp only [readCellsAtOffs, declReadI32, heq, ih]

private theorem readCellsAtOffs_write_seg_disj (m m2 : Mem) (seg : Segment) (offW : Nat) (v : BitVec 128)
    (offs : List Nat) (hw : declWriteI32 m seg offW v = some m2)
    (hdisj : ∀ o ∈ offs, offW + 4 ≤ o ∨ o + 4 ≤ offW) :
    readCellsAtOffs m2 seg offs = readCellsAtOffs m seg offs := by
  induction offs with
  | nil => rfl
  | cons o rest ih =>
      simp only [readCellsAtOffs]
      rw [ad_declReadI32_writeI32_seg_disj m m2 seg offW o v hw (hdisj o (by simp))]
      rw [ih (fun o' ho' => hdisj o' (by simp [ho']))]

private theorem readCellsAtOffs_write_seg_at (m m2 : Mem) (seg : Segment) (offW : Nat) (v : BitVec 128)
    (offs : List Nat) (xs : List (BitVec 32)) (k : Nat)
    (hw : declWriteI32 m seg offW v = some m2)
    (hxs : readCellsAtOffs m seg offs = some xs)
    (hk : k < offs.length)
    (hoff : offs.getD k 0 = offW)
    (hdisj : ∀ j, j < offs.length → j ≠ k →
      offW + 4 ≤ offs.getD j 0 ∨ offs.getD j 0 + 4 ≤ offW) :
    readCellsAtOffs m2 seg offs = some (xs.set k (BitVec.ofNat 32 v.toNat)) := by
  induction offs generalizing xs k with
  | nil => simp at hk
  | cons o rest ih =>
      simp only [readCellsAtOffs] at hxs ⊢
      cases hr : declReadI32 m seg o with
      | none => simp [hr] at hxs
      | some v0 =>
          rw [hr] at hxs
          cases htail : readCellsAtOffs m seg rest with
          | none => simp [htail] at hxs
          | some vs =>
              rw [htail] at hxs
              injection hxs with hxeq; subst hxeq
              cases k with
              | zero =>
                  simp only [List.getD_cons_zero] at hoff; subst hoff
                  rw [ad_declReadI32_writeI32_seg_same m m2 seg o v hw]
                  have hrestDisj : ∀ o' ∈ rest, o + 4 ≤ o' ∨ o' + 4 ≤ o := by
                    intro o' ho'
                    rcases List.getElem_of_mem ho' with ⟨j, hj, rfl⟩
                    have hd := hdisj (j + 1) (by simp; omega) (by omega)
                    simpa [List.getD_cons_succ, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hj] using hd
                  rw [readCellsAtOffs_write_seg_disj m m2 seg o v rest hw hrestDisj, htail]
                  simp only [List.set_cons_zero, Option.some.injEq, List.cons.injEq, and_true]
                  apply BitVec.eq_of_toNat_eq
                  simp only [Val.maskToWidth, BitVec.toNat_ofNat]
                  rw [Nat.mod_eq_of_lt (by omega : v.toNat % 2 ^ 32 < 2 ^ 128), Nat.mod_mod]
              | succ m' =>
                  have hd0 : offW + 4 ≤ o ∨ o + 4 ≤ offW := by
                    simpa [List.getD_cons_zero] using hdisj 0 (by simp) (by omega)
                  rw [ad_declReadI32_writeI32_seg_disj m m2 seg offW o v hw hd0, hr]
                  have htail2 := ih vs m' htail (by simp at hk; omega)
                    (by simpa [List.getD_cons_succ] using hoff)
                    (fun j hj hne => by
                      simpa [List.getD_cons_succ] using hdisj (j + 1) (by simp; omega) (by omega))
                  rw [htail2]; rfl

private theorem readCellsAtOffs_exists (mem : Mem) (seg : Segment) (offs : List Nat)
    (h : ∀ o ∈ offs, o + 4 ≤ (byteList (getSeg mem seg)).length) :
    ∃ xs, readCellsAtOffs mem seg offs = some xs := by
  induction offs with
  | nil => exact ⟨[], rfl⟩
  | cons o rest ih =>
      obtain ⟨v, hv⟩ := declReadI32_exists mem seg o (h o (by simp))
      obtain ⟨vs, hvs⟩ := ih (fun o' ho' => h o' (by simp [ho']))
      exact ⟨BitVec.ofNat 32 v.toNat :: vs, by simp [readCellsAtOffs, hv, hvs]⟩

private theorem adFieldByteOffs_length (base i n : Nat) :
    (adFieldByteOffs base i n).length = n := by
  induction n generalizing i with
  | zero => rfl
  | succ k ih => simp [adFieldByteOffs, ih]

private theorem adFieldByteOffs_getD (base i n k : Nat) (hk : k < n) :
    (adFieldByteOffs base i n).getD k 0 = base + 4 * (i + k) := by
  induction n generalizing i k with
  | zero => omega
  | succ m ih =>
      cases k with
      | zero => simp [adFieldByteOffs]
      | succ j =>
          simp only [adFieldByteOffs, List.getD_cons_succ]
          rw [ih (i + 1) j (by omega)]
          omega

private theorem adLinearOffs_length (base n : Nat) : (adLinearOffs base n).length = n :=
  adFieldByteOffs_length base 0 n

private theorem adLinearOffs_getD (base n k : Nat) (hk : k < n) :
    (adLinearOffs base n).getD k 0 = base + 4 * k := by
  simpa [adLinearOffs] using adFieldByteOffs_getD base 0 n k hk

private theorem adLinearOffs_mem_bounds (base n o : Nat) (ho : o ∈ adLinearOffs base n) :
    base ≤ o ∧ o + 4 ≤ base + 4 * n := by
  rcases List.getElem_of_mem ho with ⟨k, hk, rfl⟩
  rw [adLinearOffs_length] at hk
  have hg := adLinearOffs_getD base n k hk
  rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by rw [adLinearOffs_length]; exact hk)] at hg
  dsimp only [Option.getD] at hg
  omega

private theorem adLinearOffs_disj (base n i j : Nat) (hi : i < n) (hj : j < n) (hne : i ≠ j) :
    (adLinearOffs base n).getD i 0 + 4 ≤ (adLinearOffs base n).getD j 0 ∨
    (adLinearOffs base n).getD j 0 + 4 ≤ (adLinearOffs base n).getD i 0 := by
  rw [adLinearOffs_getD base n i hi, adLinearOffs_getD base n j hj]
  omega

private theorem ad_evalExpr_loadI32_const (L : MemoryLayout) (env : Env) (mem : Mem)
    (hwf : mem.WFLayout L) (seg : Segment) (off : Nat) (v : BitVec 128)
    (hoffLt : off < 4294967296) (hr : declReadI32 mem seg off = some v) :
    evalExpr .step (stepSlicesOf L) env mem (.loadE seg (.lit .i32 (BitVec.ofNat 128 off)) .i32) =
      some (.scalar v, 0) := by
  have hmask : (Val.maskToWidth 32 (BitVec.ofNat 128 off)).toNat = off := by
    simp only [Val.maskToWidth, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt (by omega : off < 2 ^ 128), Nat.mod_eq_of_lt (by omega : off < 2 ^ 32),
        Nat.mod_eq_of_lt (by omega : off < 2 ^ 128)]
  have hlb := ad_loadBytes_eq_declReadI32 L mem hwf seg off
  dsimp only at hlb
  simp only [evalExpr, ad_val_ofTy_i32, Ty.sizeOf, Option.bind_some, scalarOf, hmask]
  rw [hr] at hlb
  split at hlb
  · rename_i hc
    simp only [hc, ↓reduceIte]
    cases hlb2 : loadBytes .step mem { seg := seg, off := off, len := 4, isMut := false } (stepSlicesOf L) with
    | none => rw [hlb2] at hlb; simp at hlb
    | some bs =>
        rw [hlb2] at hlb
        injection hlb with hv; subst hv; rfl
  · simp at hlb

private theorem ad_evalExpr_loadI32_expr (L : MemoryLayout) (env : Env) (mem : Mem)
    (hwf : mem.WFLayout L) (seg : Segment) (idxE : CoreExpr) (vi v : BitVec 128) (ci : CovMask)
    (hidx : evalExpr .step (stepSlicesOf L) env mem idxE = some (.scalar vi, ci))
    (hr : declReadI32 mem seg vi.toNat = some v) :
    evalExpr .step (stepSlicesOf L) env mem (.loadE seg idxE .i32) =
      some (.scalar v, ci) := by
  have hlb := ad_loadBytes_eq_declReadI32 L mem hwf seg vi.toNat
  dsimp only at hlb
  simp only [evalExpr, hidx, Ty.sizeOf, Option.bind_some, scalarOf]
  rw [hr] at hlb
  split at hlb
  · rename_i hc
    simp only [hc, ↓reduceIte]
    cases hlb2 : loadBytes .step mem { seg := seg, off := vi.toNat, len := 4, isMut := false } (stepSlicesOf L) with
    | none => rw [hlb2] at hlb; simp at hlb
    | some bs =>
        rw [hlb2] at hlb
        injection hlb with hv; subst hv; rfl
  · simp at hlb

private theorem ad_evalStmt_storeI32_const (cp : CoreProg) (L : MemoryLayout) (env : Env)
    (mem m2 : Mem) (hwf : mem.WFLayout L) (seg : Segment)
    (hseg : seg = .state ∨ seg = .scratch ∨ seg = .output ∨ seg = .evalSeg)
    (off : Nat) (e : CoreExpr) (v : BitVec 128) (ce : CovMask)
    (hoffLt : off < 4294967296)
    (he : evalExpr .step (stepSlicesOf L) env mem e = some (.scalar v, ce))
    (hw : declWriteI32 mem seg off v = some m2) :
    let sl : SliceRef := { seg := seg, off := 0, len := segSizeOf L seg, isMut := true }
    ∃ cov, evalStmt cp 1 .step (stepSlicesOf L) env mem
      (.store sl (.lit .i32 (BitVec.ofNat 128 off)) .i32 e) = some (env, m2, cov, .normal) := by
  have hmask : (Val.maskToWidth 32 (BitVec.ofNat 128 off)).toNat = off := by
    simp only [Val.maskToWidth, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt (by omega : off < 2 ^ 128), Nat.mod_eq_of_lt (by omega : off < 2 ^ 32),
        Nat.mod_eq_of_lt (by omega : off < 2 ^ 128)]
  have hsb := ad_storeBytes_eq_declWriteI32 L mem hwf seg hseg off v
  dsimp only at hsb
  rw [hw] at hsb
  simp only [evalStmt, evalExpr, ad_val_ofTy_i32, Ty.sizeOf, he, scalarOf, hmask]
  split at hsb
  · rename_i hle
    simp only [hle, ↓reduceIte, hsb]
    exact ⟨_, rfl⟩
  · simp at hsb

private theorem ad_evalExpr_wrapAdd32 (L : MemoryLayout) (env : Env) (mem : Mem)
    (aE bE : CoreExpr) (va vb : BitVec 128) (ca cb : CovMask)
    (ha : evalExpr .step (stepSlicesOf L) env mem aE = some (.scalar va, ca))
    (hb : evalExpr .step (stepSlicesOf L) env mem bE = some (.scalar vb, cb)) :
    ∃ c, evalExpr .step (stepSlicesOf L) env mem (wrapAdd32Expr aE bE) =
      some (.scalar (declWrapAdd32 va vb), c) := by
  unfold wrapAdd32Expr declWrapAdd32
  simp only [evalExpr, ha, hb, ad_val_ofTy_i64, ad_val_ofTy_i32, Option.bind_some, Option.map_some, scalarOf]
  exact ⟨_, rfl⟩

private theorem ad_evalExpr_wrapSub32 (L : MemoryLayout) (env : Env) (mem : Mem)
    (aE bE : CoreExpr) (va vb : BitVec 128) (ca cb : CovMask)
    (ha : evalExpr .step (stepSlicesOf L) env mem aE = some (.scalar va, ca))
    (hb : evalExpr .step (stepSlicesOf L) env mem bE = some (.scalar vb, cb)) :
    ∃ c, evalExpr .step (stepSlicesOf L) env mem (wrapSub32Expr aE bE) =
      some (.scalar (declWrapSub32 va vb), c) := by
  unfold wrapSub32Expr declWrapSub32
  simp only [evalExpr, ha, hb, ad_val_ofTy_i64, ad_val_ofTy_i32, Option.bind_some, Option.map_some, scalarOf]
  exact ⟨_, rfl⟩

private theorem i64_mul_exact_toNat (a b : Nat) (ha : a < 4294967296) (hb : b < 1073741824) :
    (Val.maskToWidth 32 (evalBinop .i64 .mul
      (Val.maskToWidth 64 (BitVec.ofNat 128 a))
      (Val.maskToWidth 64 (BitVec.ofNat 128 b))).1).toNat = (a * b) % 4294967296 := by
  have toInt64 : ∀ n : Nat, n < 4294967296 →
      Val.toIntOf .i64 (Val.maskToWidth 64 (BitVec.ofNat 128 n)) = (n : Int) := by
    intro n hn
    unfold Val.toIntOf Val.toSigned Val.maskToWidth Ty.scalarWidth Ty.isSigned
    simp only [show (64 : Nat) ≠ 0 by decide, ↓reduceIte, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt (by omega : n < 2 ^ 128), Nat.mod_eq_of_lt (by omega : n < 2 ^ 64),
        Nat.mod_eq_of_lt (by omega : n < 2 ^ 128), Nat.mod_eq_of_lt (by omega : n < 2 ^ 64),
        Nat.mod_eq_of_lt (by omega : n < 2 ^ 128)]
    have hlt : n < 2 ^ (64 - 1) := by omega
    simp only [hlt, ↓reduceIte]
  unfold evalBinop fixMul
  simp only [Ty.scalarWidth, Ty.isSigned, Ty.isScalar, Ty.fracBits,
    show (64 : Nat) ≠ 0 by decide, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
  rw [toInt64 a ha, toInt64 b (by omega), show (2 : Int) ^ (0 : Nat) = 1 by decide, Int.ediv_one]
  unfold clampPack Val.maskToWidth
  simp only [show (64 : Nat) ≠ 0 by decide, ↓reduceIte, BitVec.toNat_ofNat, BitVec.toNat_ofInt]
  have hprod : (a : Int) * (b : Int) = ((a * b : Nat) : Int) := by
    exact (Int.natCast_mul a b).symm
  have hprodLt : a * b < 2 ^ (64 - 1) := by
    calc a * b ≤ 4294967295 * 1073741823 := Nat.mul_le_mul (by omega) (by omega)
      _ < 2 ^ (64 - 1) := by decide
  rw [hprod]
  have hmin : min (2 ^ (64 - 1) - 1 : Int) ((a * b : Nat) : Int) = ((a * b : Nat) : Int) := by omega
  have hmax : max (-(2 ^ (64 - 1) : Int)) ((a * b : Nat) : Int) = ((a * b : Nat) : Int) := by omega
  rw [hmin, hmax]
  have hmod64 : (((a * b : Nat) : Int) % ((2 ^ 64 : Nat) : Int)).toNat = a * b := by omega
  rw [hmod64, Nat.mod_eq_of_lt (by omega : a * b < 2 ^ 128),
      Nat.mod_eq_of_lt (by omega : (a * b) % 2 ^ 32 < 2 ^ 128)]

private theorem i64_mul_bv128_eq (v : BitVec 128) (hv : v.toNat < 4294967296) (b : Nat) (hb : b < 1073741824) :
    (Val.maskToWidth 32 (evalBinop .i64 .mul
      (Val.maskToWidth 64 v)
      (Val.maskToWidth 64 (BitVec.ofNat 128 b))).1).toNat = (v.toNat * b) % 4294967296 := by
  have hvEq : Val.maskToWidth 64 v = Val.maskToWidth 64 (BitVec.ofNat 128 v.toNat) := by
    apply BitVec.eq_of_toNat_eq
    simp only [Val.maskToWidth, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt (by omega : v.toNat < 2 ^ 128)]
  rw [hvEq]
  exact i64_mul_exact_toNat v.toNat b hv hb

private theorem ad_evalExpr_wrapMulConst32 (L : MemoryLayout) (env : Env) (mem : Mem)
    (c : Int) (hc : coeffInRange c = true) (e : CoreExpr) (v : BitVec 128) (ce : CovMask)
    (hv : v.toNat < 4294967296)
    (he : evalExpr .step (stepSlicesOf L) env mem e = some (.scalar v, ce)) :
    ∃ r cr, evalExpr .step (stepSlicesOf L) env mem (wrapMulConst32Expr c e) = some (.scalar r, cr) ∧
      r.toNat < 4294967296 ∧
      BitVec.ofNat 32 r.toNat = BitVec.ofInt 32 c * BitVec.ofNat 32 v.toNat := by
  have hc' : -1073741823 ≤ c ∧ c ≤ 1073741823 := by
    unfold coeffInRange maxAdCoeff at hc; exact of_decide_eq_true hc
  unfold wrapMulConst32Expr
  by_cases hc0 : (c == 0) = true
  · have hce : c = 0 := by simpa [beq_iff_eq] using hc0
    subst hce
    refine ⟨Val.maskToWidth 32 0, 0, by simp [evalExpr, ad_val_ofTy_i32], by decide, ?_⟩
    rw [show BitVec.ofNat 32 (Val.maskToWidth 32 0).toNat = 0 by decide, show BitVec.ofInt 32 0 = 0 by decide]
    exact (@BitVec.zero_mul 32 (BitVec.ofNat 32 v.toNat)).symm
  · simp only [hc0, Bool.false_eq_true, ↓reduceIte]
    by_cases hc1 : (c == 1) = true
    · have hce : c = 1 := by simpa [beq_iff_eq] using hc1
      subst hce
      refine ⟨v, ce, he, hv, ?_⟩
      rw [show BitVec.ofInt 32 1 = 1 by decide]
      exact (BitVec.one_mul (BitVec.ofNat 32 v.toNat)).symm
    · simp only [hc1, Bool.false_eq_true, ↓reduceIte]
      by_cases hcm1 : (c == -1) = true
      · have hce : c = -1 := by simpa [beq_iff_eq] using hcm1
        subst hce
        obtain ⟨cr, hcr⟩ := ad_evalExpr_wrapSub32 L env mem (.lit .i32 0) e (Val.maskToWidth 32 0) v 0 ce
          (by simp [evalExpr, ad_val_ofTy_i32]) he
        refine ⟨declWrapSub32 (Val.maskToWidth 32 0) v, cr, hcr, ?_, ?_⟩
        · rw [declWrapSub32_toNat _ v (by decide) hv]; omega
        · rw [bv32_ofNat_declWrapSub32 _ v (by decide) hv,
              show BitVec.ofNat 32 (Val.maskToWidth 32 0).toNat = 0 by decide,
              show BitVec.ofInt 32 (-1) = -(1 : BitVec 32) by decide,
              BitVec.neg_mul, show (1 : BitVec 32) * BitVec.ofNat 32 v.toNat = BitVec.ofNat 32 v.toNat from BitVec.one_mul _]
          bv_omega
      · simp only [hcm1, Bool.false_eq_true, ↓reduceIte]
        by_cases hpos : c > 0
        · simp only [hpos, ↓reduceIte]
          let res := Val.maskToWidth 32 (evalBinop .i64 .mul (Val.maskToWidth 64 v)
            (Val.maskToWidth 64 (BitVec.ofNat 128 c.toNat))).1
          have heval : evalExpr .step (stepSlicesOf L) env mem
              (.castE .i32 (.binop .i64 .mul (.castE .i64 e) (.lit .i64 (BitVec.ofNat 128 c.toNat)))) =
              some (.scalar res, ce ||| 0 ||| (evalBinop .i64 .mul (Val.maskToWidth 64 v)
                (Val.maskToWidth 64 (BitVec.ofNat 128 c.toNat))).2) := by
            simp only [evalExpr, he, ad_val_ofTy_i64, ad_val_ofTy_i32, Option.bind_some, Option.map_some, scalarOf, res]
          have htoNat := i64_mul_bv128_eq v hv c.toNat (by omega)
          refine ⟨res, _, heval, by rw [htoNat]; omega, ?_⟩
          apply BitVec.eq_of_toNat_eq
          rw [BitVec.toNat_ofNat, BitVec.toNat_mul, BitVec.toNat_ofInt, BitVec.toNat_ofNat, htoNat]
          rw [Nat.mod_eq_of_lt hv, Nat.mod_eq_of_lt (Nat.mod_lt _ (by decide : 0 < 4294967296))]
          have hcMod : (c % ((2 ^ 32 : Nat) : Int)).toNat = c.toNat := by omega
          rw [hcMod, Nat.mul_comm]
        · simp only [hpos, ↓reduceIte]
          let pos := (-c).toNat
          have hcNegVal : c < 0 := by
            have hne0 : c ≠ 0 := fun h0 => hc0 (by simp [h0])
            omega
          let prod := Val.maskToWidth 32 (evalBinop .i64 .mul (Val.maskToWidth 64 v)
            (Val.maskToWidth 64 (BitVec.ofNat 128 pos))).1
          have hprodEval : evalExpr .step (stepSlicesOf L) env mem
              (.castE .i32 (.binop .i64 .mul (.castE .i64 e) (.lit .i64 (BitVec.ofNat 128 pos)))) =
              some (.scalar prod, ce ||| 0 ||| (evalBinop .i64 .mul (Val.maskToWidth 64 v)
                (Val.maskToWidth 64 (BitVec.ofNat 128 pos))).2) := by
            simp only [evalExpr, he, ad_val_ofTy_i64, ad_val_ofTy_i32, Option.bind_some, Option.map_some, scalarOf, prod]
          have hprodToNat := i64_mul_bv128_eq v hv pos (by omega)
          have hprodLt : prod.toNat < 4294967296 := by rw [hprodToNat]; omega
          obtain ⟨cr, hcr⟩ := ad_evalExpr_wrapSub32 L env mem (.lit .i32 0)
            (.castE .i32 (.binop .i64 .mul (.castE .i64 e) (.lit .i64 (BitVec.ofNat 128 pos))))
            (Val.maskToWidth 32 0) prod 0 _ (by simp [evalExpr, ad_val_ofTy_i32]) hprodEval
          refine ⟨declWrapSub32 (Val.maskToWidth 32 0) prod, cr, hcr, ?_, ?_⟩
          · rw [declWrapSub32_toNat _ prod (by decide) hprodLt]; omega
          · rw [bv32_ofNat_declWrapSub32 _ prod (by decide) hprodLt,
                show BitVec.ofNat 32 (Val.maskToWidth 32 0).toNat = 0 by decide]
            have hprodEq : BitVec.ofNat 32 prod.toNat = BitVec.ofNat 32 pos * BitVec.ofNat 32 v.toNat := by
              apply BitVec.eq_of_toNat_eq
              rw [BitVec.toNat_ofNat, BitVec.toNat_mul, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
                  hprodToNat, Nat.mod_eq_of_lt (by omega : pos < 4294967296), Nat.mod_eq_of_lt hv,
                  Nat.mod_eq_of_lt (Nat.mod_lt _ (by decide : 0 < 4294967296)), Nat.mul_comm]
            have hcNeg : BitVec.ofInt 32 c = -(BitVec.ofNat 32 pos) := by
              apply BitVec.eq_of_toNat_eq
              simp only [BitVec.toNat_ofInt, BitVec.toNat_neg, BitVec.toNat_ofNat]
              have hposLt : pos < 2 ^ 32 := by omega
              rw [Nat.mod_eq_of_lt hposLt]
              have hposGt : 0 < pos := by omega
              omega
            rw [hprodEq, hcNeg, BitVec.neg_mul]; bv_omega

private theorem ad_evalStmt_lowerRevOpFwd (cp : CoreProg) (L : MemoryLayout) (prog : RevAdProg)
    (hfit : adjointLayoutFits L prog = true) (op : RevAdOp)
    (hop : checkRevAdOp prog.nState prog.nParam op = true)
    (env : Env) (mem : Mem) (hwf : mem.WFLayout L)
    (x θ : List (BitVec 32))
    (hx : readCellsAtOffs mem .state (adLinearOffs 4 prog.nState) = some x)
    (hθ : readCellsAtOffs mem .input (adLinearOffs 8 prog.nParam) = some θ) :
    ∃ f c env' m',
      evalStmt cp f .step (stepSlicesOf L) env mem (lowerRevOpFwdStmt L op) = some (env', m', c, .normal) ∧
      m'.WFLayout L ∧
      (∀ k, k ≠ "__ad_q" → envLookup env' k = envLookup env k) ∧
      m'.input = mem.input ∧ m'.scratch = mem.scratch ∧ m'.output = mem.output ∧
      readCellsAtOffs m' .state (adLinearOffs 4 prog.nState) = some (evalRevOpFwd θ x op) := by
  simp only [adjointLayoutFits, Bool.and_eq_true, decide_eq_true_eq] at hfit
  have hstSz : 4 + 4 * prog.nState ≤ L.stateBytes := hfit.1.1.1.2
  have hinSz : 8 + 4 * prog.nParam + 4 * prog.nState ≤ L.inputBytes := hfit.1.1.2
  have hLval : L.valid = true := hfit.1.1.1.1
  have hStU32 : L.stateBytes < 4294967296 := by
    unfold MemoryLayout.valid MemoryLayout.totalBytes at hLval
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hLval; omega
  have hInU32 : L.inputBytes < 4294967296 := by
    unfold MemoryLayout.valid MemoryLayout.totalBytes at hLval
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hLval; omega
  have hstWF : (byteList (getSeg mem .state)).length = L.stateBytes := hwf .state
  cases op with
  | addShear dst src c =>
      simp only [checkRevAdOp, Bool.and_eq_true, decide_eq_true_eq] at hop
      obtain ⟨⟨hdst, hsrc, _⟩, hc⟩ := hop
      obtain ⟨vd, hvdR, hvdEq⟩ := readCellsAtOffs_getD mem .state _ x hx dst (by rw [adLinearOffs_length]; exact hdst)
      rw [adLinearOffs_getD 4 prog.nState dst hdst] at hvdR
      obtain ⟨vs, hvsR, hvsEq⟩ := readCellsAtOffs_getD mem .state _ x hx src (by rw [adLinearOffs_length]; exact hsrc)
      rw [adLinearOffs_getD 4 prog.nState src hsrc] at hvsR
      have hvdLt := declReadI32_toNat_lt mem .state _ vd hvdR
      have hvsLt := declReadI32_toNat_lt mem .state _ vs hvsR
      have hloadD := ad_evalExpr_loadI32_const L env mem hwf .state (4 + 4 * dst) vd (by omega) hvdR
      have hloadS := ad_evalExpr_loadI32_const L env mem hwf .state (4 + 4 * src) vs (by omega) hvsR
      obtain ⟨term, cterm, htermE, htermLt, htermEq⟩ :=
        ad_evalExpr_wrapMulConst32 L env mem c hc _ vs 0 hvsLt hloadS
      obtain ⟨cadd, haddE⟩ := ad_evalExpr_wrapAdd32 L env mem _ _ vd term 0 cterm hloadD htermE
      obtain ⟨m', hm'⟩ := declWriteI32_exists mem .state (4 + 4 * dst) (declWrapAdd32 vd term) (by omega)
      obtain ⟨cov, hst⟩ := ad_evalStmt_storeI32_const cp L env mem m' hwf .state (Or.inl rfl)
        (4 + 4 * dst) _ (declWrapAdd32 vd term) cadd (by omega) haddE hm'
      have hxs' := readCellsAtOffs_write_seg_at mem m' .state (4 + 4 * dst) (declWrapAdd32 vd term)
        (adLinearOffs 4 prog.nState) x dst hm' hx (by rw [adLinearOffs_length]; exact hdst)
        (adLinearOffs_getD 4 prog.nState dst hdst)
        (fun j hj hne => by
          rw [adLinearOffs_length] at hj
          have hd := adLinearOffs_disj 4 prog.nState dst j hdst hj (Ne.symm hne)
          rwa [adLinearOffs_getD 4 prog.nState dst hdst] at hd)
      have hvalEq : BitVec.ofNat 32 (declWrapAdd32 vd term).toNat =
          x.getD dst 0 + BitVec.ofInt 32 c * x.getD src 0 := by
        rw [bv32_ofNat_declWrapAdd32 vd term hvdLt htermLt, ← hvdEq, htermEq, ← hvsEq]
      rw [hvalEq] at hxs'
      exact ⟨1, cov, env, m', hst, ad_declWriteI32_preserves_WF L mem m' .state _ _ hwf hm',
        fun _ _ => rfl,
        ad_declWriteI32_other_seg mem m' .state .input _ _ (by decide) hm',
        ad_declWriteI32_other_seg mem m' .state .scratch _ _ (by decide) hm',
        ad_declWriteI32_other_seg mem m' .state .output _ _ (by decide) hm', hxs'⟩
  | addParam dst pIdx c =>
      simp only [checkRevAdOp, Bool.and_eq_true, decide_eq_true_eq] at hop
      obtain ⟨⟨hdst, hp⟩, hc⟩ := hop
      obtain ⟨vd, hvdR, hvdEq⟩ := readCellsAtOffs_getD mem .state _ x hx dst (by rw [adLinearOffs_length]; exact hdst)
      rw [adLinearOffs_getD 4 prog.nState dst hdst] at hvdR
      obtain ⟨vp, hvpR, hvpEq⟩ := readCellsAtOffs_getD mem .input _ θ hθ pIdx (by rw [adLinearOffs_length]; exact hp)
      rw [adLinearOffs_getD 8 prog.nParam pIdx hp] at hvpR
      have hvdLt := declReadI32_toNat_lt mem .state _ vd hvdR
      have hvpLt := declReadI32_toNat_lt mem .input _ vp hvpR
      have hloadD := ad_evalExpr_loadI32_const L env mem hwf .state (4 + 4 * dst) vd (by omega) hvdR
      have hloadP := ad_evalExpr_loadI32_const L env mem hwf .input (8 + 4 * pIdx) vp (by omega) hvpR
      obtain ⟨term, cterm, htermE, htermLt, htermEq⟩ :=
        ad_evalExpr_wrapMulConst32 L env mem c hc _ vp 0 hvpLt hloadP
      obtain ⟨cadd, haddE⟩ := ad_evalExpr_wrapAdd32 L env mem _ _ vd term 0 cterm hloadD htermE
      obtain ⟨m', hm'⟩ := declWriteI32_exists mem .state (4 + 4 * dst) (declWrapAdd32 vd term) (by omega)
      obtain ⟨cov, hst⟩ := ad_evalStmt_storeI32_const cp L env mem m' hwf .state (Or.inl rfl)
        (4 + 4 * dst) _ (declWrapAdd32 vd term) cadd (by omega) haddE hm'
      have hxs' := readCellsAtOffs_write_seg_at mem m' .state (4 + 4 * dst) (declWrapAdd32 vd term)
        (adLinearOffs 4 prog.nState) x dst hm' hx (by rw [adLinearOffs_length]; exact hdst)
        (adLinearOffs_getD 4 prog.nState dst hdst)
        (fun j hj hne => by
          rw [adLinearOffs_length] at hj
          have hd := adLinearOffs_disj 4 prog.nState dst j hdst hj (Ne.symm hne)
          rwa [adLinearOffs_getD 4 prog.nState dst hdst] at hd)
      have hvalEq : BitVec.ofNat 32 (declWrapAdd32 vd term).toNat =
          x.getD dst 0 + BitVec.ofInt 32 c * θ.getD pIdx 0 := by
        rw [bv32_ofNat_declWrapAdd32 vd term hvdLt htermLt, ← hvdEq, htermEq, ← hvpEq]
      rw [hvalEq] at hxs'
      exact ⟨1, cov, env, m', hst, ad_declWriteI32_preserves_WF L mem m' .state _ _ hwf hm',
        fun _ _ => rfl,
        ad_declWriteI32_other_seg mem m' .state .input _ _ (by decide) hm',
        ad_declWriteI32_other_seg mem m' .state .scratch _ _ (by decide) hm',
        ad_declWriteI32_other_seg mem m' .state .output _ _ (by decide) hm', hxs'⟩
  | addConst dst k =>
      simp only [checkRevAdOp, Bool.and_eq_true, decide_eq_true_eq] at hop
      obtain ⟨hdst, hk⟩ := hop
      obtain ⟨vd, hvdR, hvdEq⟩ := readCellsAtOffs_getD mem .state _ x hx dst (by rw [adLinearOffs_length]; exact hdst)
      rw [adLinearOffs_getD 4 prog.nState dst hdst] at hvdR
      have hvdLt := declReadI32_toNat_lt mem .state _ vd hvdR
      have hloadD := ad_evalExpr_loadI32_const L env mem hwf .state (4 + 4 * dst) vd (by omega) hvdR
      let kBv := Val.maskToWidth 32 (BitVec.ofInt 128 k)
      have hkLit : evalExpr .step (stepSlicesOf L) env mem (.lit .i32 kBv) = some (.scalar (Val.maskToWidth 32 kBv), 0) := by
        simp [evalExpr, Val.ofTy, Ty.scalarWidth]
      have hkLt : (Val.maskToWidth 32 kBv).toNat < 4294967296 := by
        simp only [Val.maskToWidth, BitVec.toNat_ofNat]
        have h1 : kBv.toNat % 2 ^ 32 < 2 ^ 32 := Nat.mod_lt _ (by decide)
        rw [Nat.mod_eq_of_lt (by omega : kBv.toNat % 2 ^ 32 < 2 ^ 128)]; omega
      obtain ⟨cadd, haddE⟩ := ad_evalExpr_wrapAdd32 L env mem _ _ vd (Val.maskToWidth 32 kBv) 0 0 hloadD hkLit
      obtain ⟨m', hm'⟩ := declWriteI32_exists mem .state (4 + 4 * dst) (declWrapAdd32 vd (Val.maskToWidth 32 kBv)) (by omega)
      obtain ⟨cov, hst⟩ := ad_evalStmt_storeI32_const cp L env mem m' hwf .state (Or.inl rfl)
        (4 + 4 * dst) _ (declWrapAdd32 vd (Val.maskToWidth 32 kBv)) cadd (by omega) haddE hm'
      have hxs' := readCellsAtOffs_write_seg_at mem m' .state (4 + 4 * dst) (declWrapAdd32 vd (Val.maskToWidth 32 kBv))
        (adLinearOffs 4 prog.nState) x dst hm' hx (by rw [adLinearOffs_length]; exact hdst)
        (adLinearOffs_getD 4 prog.nState dst hdst)
        (fun j hj hne => by
          rw [adLinearOffs_length] at hj
          have hd := adLinearOffs_disj 4 prog.nState dst j hdst hj (Ne.symm hne)
          rwa [adLinearOffs_getD 4 prog.nState dst hdst] at hd)
      have hkEq : BitVec.ofNat 32 (Val.maskToWidth 32 kBv).toNat = BitVec.ofInt 32 k := by
        apply BitVec.eq_of_toNat_eq
        simp only [kBv, Val.maskToWidth, BitVec.toNat_ofNat, BitVec.toNat_ofInt]
        have hlt1 : (k % ((2 ^ 128 : Nat) : Int)).toNat % 2 ^ 32 < 2 ^ 32 := Nat.mod_lt _ (by decide)
        rw [Nat.mod_eq_of_lt (by omega : (k % ((2 ^ 128 : Nat) : Int)).toNat % 2 ^ 32 < 2 ^ 128),
            Nat.mod_mod, Nat.mod_eq_of_lt (by omega : (k % ((2 ^ 128 : Nat) : Int)).toNat % 2 ^ 32 < 2 ^ 128),
            Nat.mod_mod]
        omega
      have hvalEq : BitVec.ofNat 32 (declWrapAdd32 vd (Val.maskToWidth 32 kBv)).toNat =
          x.getD dst 0 + BitVec.ofInt 32 k := by
        rw [bv32_ofNat_declWrapAdd32 vd _ hvdLt hkLt, ← hvdEq, hkEq]
      rw [hvalEq] at hxs'
      exact ⟨1, cov, env, m', hst, ad_declWriteI32_preserves_WF L mem m' .state _ _ hwf hm',
        fun _ _ => rfl,
        ad_declWriteI32_other_seg mem m' .state .input _ _ (by decide) hm',
        ad_declWriteI32_other_seg mem m' .state .scratch _ _ (by decide) hm',
        ad_declWriteI32_other_seg mem m' .state .output _ _ (by decide) hm', hxs'⟩
  | fluxParam u v pIdx c =>
      simp only [checkRevAdOp, Bool.and_eq_true, decide_eq_true_eq] at hop
      obtain ⟨⟨hu, hv, hp⟩, hc⟩ := hop
      obtain ⟨vp, hvpR, hvpEq⟩ := readCellsAtOffs_getD mem .input _ θ hθ pIdx (by rw [adLinearOffs_length]; exact hp)
      rw [adLinearOffs_getD 8 prog.nParam pIdx hp] at hvpR
      have hvpLt := declReadI32_toNat_lt mem .input _ vp hvpR
      have hloadP := ad_evalExpr_loadI32_const L env mem hwf .input (8 + 4 * pIdx) vp (by omega) hvpR
      obtain ⟨qv, cqv, hqE, hqLt, hqEq⟩ := ad_evalExpr_wrapMulConst32 L env mem c hc _ vp 0 hvpLt hloadP
      let env1 := envSet env "__ad_q" (.scalar qv)
      have hAssign : evalStmt cp 1 .step (stepSlicesOf L) env mem
          (.assign "__ad_q" (wrapMulConst32Expr c (.loadE .input (.lit .i32 (BitVec.ofNat 128 (8 + 4 * pIdx))) .i32))) =
          some (env1, mem, cqv, .normal) := by
        simp only [evalStmt, hqE, env1]
      have hvarQ : evalExpr .step (stepSlicesOf L) env1 mem (.var "__ad_q") = some (.scalar qv, 0) := by
        simp [evalExpr, env1, envLookup, envSet]
      obtain ⟨vu, hvuR, hvuEq⟩ := readCellsAtOffs_getD mem .state _ x hx u (by rw [adLinearOffs_length]; exact hu)
      rw [adLinearOffs_getD 4 prog.nState u hu] at hvuR
      have hvuLt := declReadI32_toNat_lt mem .state _ vu hvuR
      have hloadU := ad_evalExpr_loadI32_const L env1 mem hwf .state (4 + 4 * u) vu (by omega) hvuR
      obtain ⟨csub, hsubE⟩ := ad_evalExpr_wrapSub32 L env1 mem _ _ vu qv 0 0 hloadU hvarQ
      obtain ⟨m1, hm1⟩ := declWriteI32_exists mem .state (4 + 4 * u) (declWrapSub32 vu qv) (by omega)
      obtain ⟨cov1, hst1⟩ := ad_evalStmt_storeI32_const cp L env1 mem m1 hwf .state (Or.inl rfl)
        (4 + 4 * u) _ (declWrapSub32 vu qv) csub (by omega) hsubE hm1
      have hwf1 := ad_declWriteI32_preserves_WF L mem m1 .state _ _ hwf hm1
      have hxs1 := readCellsAtOffs_write_seg_at mem m1 .state (4 + 4 * u) (declWrapSub32 vu qv)
        (adLinearOffs 4 prog.nState) x u hm1 hx (by rw [adLinearOffs_length]; exact hu)
        (adLinearOffs_getD 4 prog.nState u hu)
        (fun j hj hne => by
          rw [adLinearOffs_length] at hj
          have hd := adLinearOffs_disj 4 prog.nState u j hu hj (Ne.symm hne)
          rwa [adLinearOffs_getD 4 prog.nState u hu] at hd)
      let x1 := x.set u (x.getD u 0 - BitVec.ofInt 32 c * θ.getD pIdx 0)
      have hx1Eq : x.set u (BitVec.ofNat 32 (declWrapSub32 vu qv).toNat) = x1 := by
        simp only [x1, bv32_ofNat_declWrapSub32 vu qv hvuLt hqLt, ← hvuEq, hqEq, ← hvpEq]
      rw [hx1Eq] at hxs1
      obtain ⟨vv, hvvR, hvvEq⟩ := readCellsAtOffs_getD m1 .state _ x1 hxs1 v (by rw [adLinearOffs_length]; exact hv)
      rw [adLinearOffs_getD 4 prog.nState v hv] at hvvR
      have hvvLt := declReadI32_toNat_lt m1 .state _ vv hvvR
      have hloadV := ad_evalExpr_loadI32_const L env1 m1 hwf1 .state (4 + 4 * v) vv (by omega) hvvR
      have hvarQ1 : evalExpr .step (stepSlicesOf L) env1 m1 (.var "__ad_q") = some (.scalar qv, 0) := by
        simp [evalExpr, env1, envLookup, envSet]
      obtain ⟨cadd, haddE⟩ := ad_evalExpr_wrapAdd32 L env1 m1 _ _ vv qv 0 0 hloadV hvarQ1
      have hstWF1 : (byteList (getSeg m1 .state)).length = L.stateBytes := hwf1 .state
      obtain ⟨m2, hm2⟩ := declWriteI32_exists m1 .state (4 + 4 * v) (declWrapAdd32 vv qv) (by omega)
      obtain ⟨cov2, hst2⟩ := ad_evalStmt_storeI32_const cp L env1 m1 m2 hwf1 .state (Or.inl rfl)
        (4 + 4 * v) _ (declWrapAdd32 vv qv) cadd (by omega) haddE hm2
      have hxs2 := readCellsAtOffs_write_seg_at m1 m2 .state (4 + 4 * v) (declWrapAdd32 vv qv)
        (adLinearOffs 4 prog.nState) x1 v hm2 hxs1 (by rw [adLinearOffs_length]; exact hv)
        (adLinearOffs_getD 4 prog.nState v hv)
        (fun j hj hne => by
          rw [adLinearOffs_length] at hj
          have hd := adLinearOffs_disj 4 prog.nState v j hv hj (Ne.symm hne)
          rwa [adLinearOffs_getD 4 prog.nState v hv] at hd)
      have hx2Eq : x1.set v (BitVec.ofNat 32 (declWrapAdd32 vv qv).toNat) = evalRevOpFwd θ x (.fluxParam u v pIdx c) := by
        simp only [evalRevOpFwd, x1, bv32_ofNat_declWrapAdd32 vv qv hvvLt hqLt, ← hvvEq, hqEq, ← hvpEq]
      rw [hx2Eq] at hxs2
      obtain ⟨f23, c23, h23⟩ := ad_evalStmt_seq_combine cp .step (stepSlicesOf L) env1 env1 env1 mem m1 m2 1 1 cov1 cov2 _ _ .normal hst1 hst2
      obtain ⟨fall, call, hall⟩ := ad_evalStmt_seq_combine cp .step (stepSlicesOf L) env env1 env1 mem mem m2 1 f23 cqv c23 _ _ .normal hAssign h23
      have hIn1 := ad_declWriteI32_other_seg mem m1 .state .input _ _ (by decide) hm1
      have hSc1 := ad_declWriteI32_other_seg mem m1 .state .scratch _ _ (by decide) hm1
      have hOut1 := ad_declWriteI32_other_seg mem m1 .state .output _ _ (by decide) hm1
      have hIn2 := ad_declWriteI32_other_seg m1 m2 .state .input _ _ (by decide) hm2
      have hSc2 := ad_declWriteI32_other_seg m1 m2 .state .scratch _ _ (by decide) hm2
      have hOut2 := ad_declWriteI32_other_seg m1 m2 .state .output _ _ (by decide) hm2
      refine ⟨fall, call, env1, m2, hall, ad_declWriteI32_preserves_WF L m1 m2 .state _ _ hwf1 hm2, ?_,
        hIn2.trans hIn1, hSc2.trans hSc1, hOut2.trans hOut1, hxs2⟩
      intro k hk
      have hne : ("__ad_q" == k) = false := by
        cases hb : ("__ad_q" == k) with
        | false => rfl
        | true => exact absurd (by simpa [beq_iff_eq] using hb : "__ad_q" = k).symm hk
      simp [env1, envLookup, envSet, hne]

private theorem ad_evalStmt_fwdTick (cp : CoreProg) (L : MemoryLayout) (prog : RevAdProg)
    (hfit : adjointLayoutFits L prog = true) (ops : List RevAdOp)
    (hops : ops.all (checkRevAdOp prog.nState prog.nParam) = true) :
    ∀ (env : Env) (mem : Mem) (x θ : List (BitVec 32)),
      mem.WFLayout L →
      readCellsAtOffs mem .state (adLinearOffs 4 prog.nState) = some x →
      readCellsAtOffs mem .input (adLinearOffs 8 prog.nParam) = some θ →
      ∃ f c env' m',
        evalStmt cp f .step (stepSlicesOf L) env mem (seqStmts (ops.map (lowerRevOpFwdStmt L))) =
          some (env', m', c, .normal) ∧
        m'.WFLayout L ∧
        (∀ k, k ≠ "__ad_q" → envLookup env' k = envLookup env k) ∧
        m'.input = mem.input ∧ m'.scratch = mem.scratch ∧ m'.output = mem.output ∧
        readCellsAtOffs m' .state (adLinearOffs 4 prog.nState) = some (evalRevOpsFwd θ ops x) := by
  induction ops with
  | nil =>
      intro env mem x θ hwf hx _
      exact ⟨1, 0, env, mem, rfl, hwf, fun _ _ => rfl, rfl, rfl, rfl, hx⟩
  | cons op rest ih =>
      simp only [List.all_cons, Bool.and_eq_true] at hops
      intro env mem x θ hwf hx hθ
      obtain ⟨f1, c1, e1, m1, h1, hwf1, henv1, hin1, hsc1, hout1, hx1⟩ :=
        ad_evalStmt_lowerRevOpFwd cp L prog hfit op hops.1 env mem hwf x θ hx hθ
      have hθ1 : readCellsAtOffs m1 .input (adLinearOffs 8 prog.nParam) = some θ := by
        rw [readCellsAtOffs_other_seg mem m1 .input _ hin1, hθ]
      obtain ⟨f2, c2, e2, m2, h2, hwf2, henv2, hin2, hsc2, hout2, hx2⟩ :=
        ih hops.2 e1 m1 (evalRevOpFwd θ x op) θ hwf1 hx1 hθ1
      obtain ⟨fall, call, hall⟩ :=
        ad_evalStmt_seqStmts_cons cp .step (stepSlicesOf L) env e1 e2 mem m1 m2 f1 f2 c1 c2
          (lowerRevOpFwdStmt L op) (rest.map (lowerRevOpFwdStmt L)) .normal h1 h2
      exact ⟨fall, call, e2, m2, hall, hwf2, fun k hk => (henv2 k hk).trans (henv1 k hk),
        hin2.trans hin1, hsc2.trans hsc1, hout2.trans hout1, hx2⟩

private theorem ad_evalStmt_lowerRevOpBwdJoint (cp : CoreProg) (L : MemoryLayout) (prog : RevAdProg)
    (hfit : adjointLayoutFits L prog = true) (op : RevAdOp)
    (hop : checkRevAdOp prog.nState prog.nParam op = true)
    (env : Env) (mem : Mem) (hwf : mem.WFLayout L)
    (x θ xBar θBar : List (BitVec 32))
    (hx : readCellsAtOffs mem .state (adLinearOffs 4 prog.nState) = some x)
    (hθ : readCellsAtOffs mem .input (adLinearOffs 8 prog.nParam) = some θ)
    (hxb : readCellsAtOffs mem .scratch (adLinearOffs 0 prog.nState) = some xBar)
    (hθb : readCellsAtOffs mem .scratch (adLinearOffs (4 * prog.nState) prog.nParam) = some θBar) :
    let adj := evalRevOpAdjoint xBar θBar op
    ∃ f c env' m',
      evalStmt cp f .step (stepSlicesOf L) env mem (lowerRevOpBwdJointStmt L prog.nState op) =
        some (env', m', c, .normal) ∧
      m'.WFLayout L ∧
      (∀ k, k ≠ "__ad_q" → envLookup env' k = envLookup env k) ∧
      m'.input = mem.input ∧ m'.output = mem.output ∧
      readCellsAtOffs m' .state (adLinearOffs 4 prog.nState) = some (evalRevOpBwd θ x op) ∧
      readCellsAtOffs m' .scratch (adLinearOffs 0 prog.nState) = some adj.1 ∧
      readCellsAtOffs m' .scratch (adLinearOffs (4 * prog.nState) prog.nParam) = some adj.2 := by
  simp only [adjointLayoutFits, Bool.and_eq_true, decide_eq_true_eq] at hfit
  have hstSz : 4 + 4 * prog.nState ≤ L.stateBytes := hfit.1.1.1.2
  have hinSz : 8 + 4 * prog.nParam + 4 * prog.nState ≤ L.inputBytes := hfit.1.1.2
  have hscSz : 4 * (prog.nState + prog.nParam) ≤ L.scratchBytes := hfit.2
  have hLval : L.valid = true := hfit.1.1.1.1
  have hU32 : L.stateBytes < 4294967296 ∧ L.inputBytes < 4294967296 ∧ L.scratchBytes < 4294967296 := by
    unfold MemoryLayout.valid MemoryLayout.totalBytes at hLval
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hLval; omega
  have hstWF : (byteList (getSeg mem .state)).length = L.stateBytes := hwf .state
  have hscWF : (byteList (getSeg mem .scratch)).length = L.scratchBytes := hwf .scratch
  cases op with
  | addShear dst src c =>
      simp only [checkRevAdOp, Bool.and_eq_true, decide_eq_true_eq] at hop
      obtain ⟨⟨hdst, hsrc, _⟩, hc⟩ := hop
      -- Part 1: rewind state[4 + 4*dst] -= c * state[4 + 4*src]
      obtain ⟨vd, hvdR, hvdEq⟩ := readCellsAtOffs_getD mem .state _ x hx dst (by rw [adLinearOffs_length]; exact hdst)
      rw [adLinearOffs_getD 4 prog.nState dst hdst] at hvdR
      obtain ⟨vs, hvsR, hvsEq⟩ := readCellsAtOffs_getD mem .state _ x hx src (by rw [adLinearOffs_length]; exact hsrc)
      rw [adLinearOffs_getD 4 prog.nState src hsrc] at hvsR
      have hvdLt := declReadI32_toNat_lt mem .state _ vd hvdR
      have hvsLt := declReadI32_toNat_lt mem .state _ vs hvsR
      have hloadD := ad_evalExpr_loadI32_const L env mem hwf .state (4 + 4 * dst) vd (by omega) hvdR
      have hloadS := ad_evalExpr_loadI32_const L env mem hwf .state (4 + 4 * src) vs (by omega) hvsR
      obtain ⟨term, cterm, htermE, htermLt, htermEq⟩ :=
        ad_evalExpr_wrapMulConst32 L env mem c hc _ vs 0 hvsLt hloadS
      obtain ⟨csub, hsubE⟩ := ad_evalExpr_wrapSub32 L env mem _ _ vd term 0 cterm hloadD htermE
      obtain ⟨m1, hm1⟩ := declWriteI32_exists mem .state (4 + 4 * dst) (declWrapSub32 vd term) (by omega)
      obtain ⟨cov1, hst1⟩ := ad_evalStmt_storeI32_const cp L env mem m1 hwf .state (Or.inl rfl)
        (4 + 4 * dst) _ (declWrapSub32 vd term) csub (by omega) hsubE hm1
      have hwf1 := ad_declWriteI32_preserves_WF L mem m1 .state _ _ hwf hm1
      have hxs1 := readCellsAtOffs_write_seg_at mem m1 .state (4 + 4 * dst) (declWrapSub32 vd term)
        (adLinearOffs 4 prog.nState) x dst hm1 hx (by rw [adLinearOffs_length]; exact hdst)
        (adLinearOffs_getD 4 prog.nState dst hdst)
        (fun j hj hne => by
          rw [adLinearOffs_length] at hj
          have hd := adLinearOffs_disj 4 prog.nState dst j hdst hj (Ne.symm hne)
          rwa [adLinearOffs_getD 4 prog.nState dst hdst] at hd)
      have hval1 : BitVec.ofNat 32 (declWrapSub32 vd term).toNat =
          x.getD dst 0 - BitVec.ofInt 32 c * x.getD src 0 := by
        rw [bv32_ofNat_declWrapSub32 vd term hvdLt htermLt, ← hvdEq, htermEq, ← hvsEq]
      rw [hval1] at hxs1
      have hscEq1 := ad_declWriteI32_other_seg mem m1 .state .scratch _ _ (by decide) hm1
      have hxb1 : readCellsAtOffs m1 .scratch (adLinearOffs 0 prog.nState) = some xBar := by
        rw [readCellsAtOffs_other_seg mem m1 .scratch _ hscEq1, hxb]
      have hθb1 : readCellsAtOffs m1 .scratch (adLinearOffs (4 * prog.nState) prog.nParam) = some θBar := by
        rw [readCellsAtOffs_other_seg mem m1 .scratch _ hscEq1, hθb]
      -- Part 2: adjoint scratch[4*src] += c * scratch[4*dst]
      obtain ⟨vxs, hvxsR, hvxsEq⟩ := readCellsAtOffs_getD m1 .scratch _ xBar hxb1 src (by rw [adLinearOffs_length]; exact hsrc)
      rw [adLinearOffs_getD 0 prog.nState src hsrc, Nat.zero_add] at hvxsR
      obtain ⟨vxd, hvxdR, hvxdEq⟩ := readCellsAtOffs_getD m1 .scratch _ xBar hxb1 dst (by rw [adLinearOffs_length]; exact hdst)
      rw [adLinearOffs_getD 0 prog.nState dst hdst, Nat.zero_add] at hvxdR
      have hvxsLt := declReadI32_toNat_lt m1 .scratch _ vxs hvxsR
      have hvxdLt := declReadI32_toNat_lt m1 .scratch _ vxd hvxdR
      have hloadXS := ad_evalExpr_loadI32_const L env m1 hwf1 .scratch (4 * src) vxs (by omega) hvxsR
      have hloadXD := ad_evalExpr_loadI32_const L env m1 hwf1 .scratch (4 * dst) vxd (by omega) hvxdR
      obtain ⟨aterm, caterm, hatermE, hatermLt, hatermEq⟩ :=
        ad_evalExpr_wrapMulConst32 L env m1 c hc _ vxd 0 hvxdLt hloadXD
      obtain ⟨cadd, haddE⟩ := ad_evalExpr_wrapAdd32 L env m1 _ _ vxs aterm 0 caterm hloadXS hatermE
      have hscWF1 : (byteList (getSeg m1 .scratch)).length = L.scratchBytes := hwf1 .scratch
      obtain ⟨m2, hm2⟩ := declWriteI32_exists m1 .scratch (4 * src) (declWrapAdd32 vxs aterm) (by omega)
      obtain ⟨cov2, hst2⟩ := ad_evalStmt_storeI32_const cp L env m1 m2 hwf1 .scratch (Or.inr (Or.inl rfl))
        (4 * src) _ (declWrapAdd32 vxs aterm) cadd (by omega) haddE hm2
      have hxb2 := readCellsAtOffs_write_seg_at m1 m2 .scratch (4 * src) (declWrapAdd32 vxs aterm)
        (adLinearOffs 0 prog.nState) xBar src hm2 hxb1 (by rw [adLinearOffs_length]; exact hsrc)
        (by rw [adLinearOffs_getD 0 prog.nState src hsrc]; omega)
        (fun j hj hne => by
          rw [adLinearOffs_length] at hj
          have hd := adLinearOffs_disj 0 prog.nState src j hsrc hj (Ne.symm hne)
          rw [adLinearOffs_getD 0 prog.nState src hsrc, Nat.zero_add] at hd; exact hd)
      have hval2 : BitVec.ofNat 32 (declWrapAdd32 vxs aterm).toNat =
          xBar.getD src 0 + BitVec.ofInt 32 c * xBar.getD dst 0 := by
        rw [bv32_ofNat_declWrapAdd32 vxs aterm hvxsLt hatermLt, ← hvxsEq, hatermEq, ← hvxdEq]
      rw [hval2] at hxb2
      have hθb2 : readCellsAtOffs m2 .scratch (adLinearOffs (4 * prog.nState) prog.nParam) = some θBar := by
        rw [readCellsAtOffs_write_seg_disj m1 m2 .scratch (4 * src) _ _ hm2 (fun o ho => by
          have hbnd := adLinearOffs_mem_bounds (4 * prog.nState) prog.nParam o ho; omega), hθb1]
      have hstEq2 := ad_declWriteI32_other_seg m1 m2 .scratch .state _ _ (by decide) hm2
      have hxs2 : readCellsAtOffs m2 .state (adLinearOffs 4 prog.nState) = some (evalRevOpBwd θ x (.addShear dst src c)) := by
        rw [readCellsAtOffs_other_seg m1 m2 .state _ hstEq2, hxs1]; rfl
      obtain ⟨fall, call, hall⟩ :=
        ad_evalStmt_seq_combine cp .step (stepSlicesOf L) env env env mem m1 m2 1 1 cov1 cov2 _ _ .normal hst1 hst2
      exact ⟨fall, call, env, m2, hall, ad_declWriteI32_preserves_WF L m1 m2 .scratch _ _ hwf1 hm2,
        fun _ _ => rfl,
        (ad_declWriteI32_other_seg m1 m2 .scratch .input _ _ (by decide) hm2).trans
          (ad_declWriteI32_other_seg mem m1 .state .input _ _ (by decide) hm1),
        (ad_declWriteI32_other_seg m1 m2 .scratch .output _ _ (by decide) hm2).trans
          (ad_declWriteI32_other_seg mem m1 .state .output _ _ (by decide) hm1),
        hxs2, hxb2, hθb2⟩
  | addParam dst pIdx c =>
      simp only [checkRevAdOp, Bool.and_eq_true, decide_eq_true_eq] at hop
      obtain ⟨⟨hdst, hp⟩, hc⟩ := hop
      obtain ⟨vd, hvdR, hvdEq⟩ := readCellsAtOffs_getD mem .state _ x hx dst (by rw [adLinearOffs_length]; exact hdst)
      rw [adLinearOffs_getD 4 prog.nState dst hdst] at hvdR
      obtain ⟨vp, hvpR, hvpEq⟩ := readCellsAtOffs_getD mem .input _ θ hθ pIdx (by rw [adLinearOffs_length]; exact hp)
      rw [adLinearOffs_getD 8 prog.nParam pIdx hp] at hvpR
      have hvdLt := declReadI32_toNat_lt mem .state _ vd hvdR
      have hvpLt := declReadI32_toNat_lt mem .input _ vp hvpR
      have hloadD := ad_evalExpr_loadI32_const L env mem hwf .state (4 + 4 * dst) vd (by omega) hvdR
      have hloadP := ad_evalExpr_loadI32_const L env mem hwf .input (8 + 4 * pIdx) vp (by omega) hvpR
      obtain ⟨term, cterm, htermE, htermLt, htermEq⟩ :=
        ad_evalExpr_wrapMulConst32 L env mem c hc _ vp 0 hvpLt hloadP
      obtain ⟨csub, hsubE⟩ := ad_evalExpr_wrapSub32 L env mem _ _ vd term 0 cterm hloadD htermE
      obtain ⟨m1, hm1⟩ := declWriteI32_exists mem .state (4 + 4 * dst) (declWrapSub32 vd term) (by omega)
      obtain ⟨cov1, hst1⟩ := ad_evalStmt_storeI32_const cp L env mem m1 hwf .state (Or.inl rfl)
        (4 + 4 * dst) _ (declWrapSub32 vd term) csub (by omega) hsubE hm1
      have hwf1 := ad_declWriteI32_preserves_WF L mem m1 .state _ _ hwf hm1
      have hxs1 := readCellsAtOffs_write_seg_at mem m1 .state (4 + 4 * dst) (declWrapSub32 vd term)
        (adLinearOffs 4 prog.nState) x dst hm1 hx (by rw [adLinearOffs_length]; exact hdst)
        (adLinearOffs_getD 4 prog.nState dst hdst)
        (fun j hj hne => by
          rw [adLinearOffs_length] at hj
          have hd := adLinearOffs_disj 4 prog.nState dst j hdst hj (Ne.symm hne)
          rwa [adLinearOffs_getD 4 prog.nState dst hdst] at hd)
      have hval1 : BitVec.ofNat 32 (declWrapSub32 vd term).toNat =
          x.getD dst 0 - BitVec.ofInt 32 c * θ.getD pIdx 0 := by
        rw [bv32_ofNat_declWrapSub32 vd term hvdLt htermLt, ← hvdEq, htermEq, ← hvpEq]
      rw [hval1] at hxs1
      have hscEq1 := ad_declWriteI32_other_seg mem m1 .state .scratch _ _ (by decide) hm1
      have hxb1 : readCellsAtOffs m1 .scratch (adLinearOffs 0 prog.nState) = some xBar := by
        rw [readCellsAtOffs_other_seg mem m1 .scratch _ hscEq1, hxb]
      have hθb1 : readCellsAtOffs m1 .scratch (adLinearOffs (4 * prog.nState) prog.nParam) = some θBar := by
        rw [readCellsAtOffs_other_seg mem m1 .scratch _ hscEq1, hθb]
      -- Part 2: scratch[4*(nState + pIdx)] += c * scratch[4*dst]
      obtain ⟨vtb, hvtbR, hvtbEq⟩ := readCellsAtOffs_getD m1 .scratch _ θBar hθb1 pIdx (by rw [adLinearOffs_length]; exact hp)
      rw [adLinearOffs_getD (4 * prog.nState) prog.nParam pIdx hp, show 4 * prog.nState + 4 * pIdx = 4 * (prog.nState + pIdx) by omega] at hvtbR
      obtain ⟨vxd, hvxdR, hvxdEq⟩ := readCellsAtOffs_getD m1 .scratch _ xBar hxb1 dst (by rw [adLinearOffs_length]; exact hdst)
      rw [adLinearOffs_getD 0 prog.nState dst hdst, Nat.zero_add] at hvxdR
      have hvtbLt := declReadI32_toNat_lt m1 .scratch _ vtb hvtbR
      have hvxdLt := declReadI32_toNat_lt m1 .scratch _ vxd hvxdR
      have hloadTB := ad_evalExpr_loadI32_const L env m1 hwf1 .scratch (4 * (prog.nState + pIdx)) vtb (by omega) hvtbR
      have hloadXD := ad_evalExpr_loadI32_const L env m1 hwf1 .scratch (4 * dst) vxd (by omega) hvxdR
      obtain ⟨aterm, caterm, hatermE, hatermLt, hatermEq⟩ :=
        ad_evalExpr_wrapMulConst32 L env m1 c hc _ vxd 0 hvxdLt hloadXD
      obtain ⟨cadd, haddE⟩ := ad_evalExpr_wrapAdd32 L env m1 _ _ vtb aterm 0 caterm hloadTB hatermE
      have hscWF1 : (byteList (getSeg m1 .scratch)).length = L.scratchBytes := hwf1 .scratch
      obtain ⟨m2, hm2⟩ := declWriteI32_exists m1 .scratch (4 * (prog.nState + pIdx)) (declWrapAdd32 vtb aterm) (by omega)
      obtain ⟨cov2, hst2⟩ := ad_evalStmt_storeI32_const cp L env m1 m2 hwf1 .scratch (Or.inr (Or.inl rfl))
        (4 * (prog.nState + pIdx)) _ (declWrapAdd32 vtb aterm) cadd (by omega) haddE hm2
      have hθb2 := readCellsAtOffs_write_seg_at m1 m2 .scratch (4 * (prog.nState + pIdx)) (declWrapAdd32 vtb aterm)
        (adLinearOffs (4 * prog.nState) prog.nParam) θBar pIdx hm2 hθb1 (by rw [adLinearOffs_length]; exact hp)
        (by rw [adLinearOffs_getD (4 * prog.nState) prog.nParam pIdx hp]; omega)
        (fun j hj hne => by
          rw [adLinearOffs_length] at hj
          have hd := adLinearOffs_disj (4 * prog.nState) prog.nParam pIdx j hp hj (Ne.symm hne)
          rw [adLinearOffs_getD (4 * prog.nState) prog.nParam pIdx hp] at hd
          rw [show 4 * (prog.nState + pIdx) = 4 * prog.nState + 4 * pIdx by omega]; exact hd)
      have hval2 : BitVec.ofNat 32 (declWrapAdd32 vtb aterm).toNat =
          θBar.getD pIdx 0 + BitVec.ofInt 32 c * xBar.getD dst 0 := by
        rw [bv32_ofNat_declWrapAdd32 vtb aterm hvtbLt hatermLt, ← hvtbEq, hatermEq, ← hvxdEq]
      rw [hval2] at hθb2
      have hxb2 : readCellsAtOffs m2 .scratch (adLinearOffs 0 prog.nState) = some xBar := by
        rw [readCellsAtOffs_write_seg_disj m1 m2 .scratch (4 * (prog.nState + pIdx)) _ _ hm2 (fun o ho => by
          have hbnd := adLinearOffs_mem_bounds 0 prog.nState o ho; omega), hxb1]
      have hstEq2 := ad_declWriteI32_other_seg m1 m2 .scratch .state _ _ (by decide) hm2
      have hxs2 : readCellsAtOffs m2 .state (adLinearOffs 4 prog.nState) = some (evalRevOpBwd θ x (.addParam dst pIdx c)) := by
        rw [readCellsAtOffs_other_seg m1 m2 .state _ hstEq2, hxs1]; rfl
      obtain ⟨fall, call, hall⟩ :=
        ad_evalStmt_seq_combine cp .step (stepSlicesOf L) env env env mem m1 m2 1 1 cov1 cov2 _ _ .normal hst1 hst2
      exact ⟨fall, call, env, m2, hall, ad_declWriteI32_preserves_WF L m1 m2 .scratch _ _ hwf1 hm2,
        fun _ _ => rfl,
        (ad_declWriteI32_other_seg m1 m2 .scratch .input _ _ (by decide) hm2).trans
          (ad_declWriteI32_other_seg mem m1 .state .input _ _ (by decide) hm1),
        (ad_declWriteI32_other_seg m1 m2 .scratch .output _ _ (by decide) hm2).trans
          (ad_declWriteI32_other_seg mem m1 .state .output _ _ (by decide) hm1),
        hxs2, hxb2, hθb2⟩
  | addConst dst k =>
      simp only [checkRevAdOp, Bool.and_eq_true, decide_eq_true_eq] at hop
      obtain ⟨hdst, _⟩ := hop
      obtain ⟨vd, hvdR, hvdEq⟩ := readCellsAtOffs_getD mem .state _ x hx dst (by rw [adLinearOffs_length]; exact hdst)
      rw [adLinearOffs_getD 4 prog.nState dst hdst] at hvdR
      have hvdLt := declReadI32_toNat_lt mem .state _ vd hvdR
      have hloadD := ad_evalExpr_loadI32_const L env mem hwf .state (4 + 4 * dst) vd (by omega) hvdR
      let kBv := Val.maskToWidth 32 (BitVec.ofInt 128 k)
      have hkLit : evalExpr .step (stepSlicesOf L) env mem (.lit .i32 kBv) = some (.scalar (Val.maskToWidth 32 kBv), 0) := by
        simp [evalExpr, Val.ofTy, Ty.scalarWidth]
      have hkLt : (Val.maskToWidth 32 kBv).toNat < 4294967296 := by
        simp only [Val.maskToWidth, BitVec.toNat_ofNat]
        have h1 : kBv.toNat % 2 ^ 32 < 2 ^ 32 := Nat.mod_lt _ (by decide)
        rw [Nat.mod_eq_of_lt (by omega : kBv.toNat % 2 ^ 32 < 2 ^ 128)]; omega
      obtain ⟨csub, hsubE⟩ := ad_evalExpr_wrapSub32 L env mem _ _ vd (Val.maskToWidth 32 kBv) 0 0 hloadD hkLit
      obtain ⟨m', hm'⟩ := declWriteI32_exists mem .state (4 + 4 * dst) (declWrapSub32 vd (Val.maskToWidth 32 kBv)) (by omega)
      obtain ⟨cov, hst⟩ := ad_evalStmt_storeI32_const cp L env mem m' hwf .state (Or.inl rfl)
        (4 + 4 * dst) _ (declWrapSub32 vd (Val.maskToWidth 32 kBv)) csub (by omega) hsubE hm'
      have hxs' := readCellsAtOffs_write_seg_at mem m' .state (4 + 4 * dst) (declWrapSub32 vd (Val.maskToWidth 32 kBv))
        (adLinearOffs 4 prog.nState) x dst hm' hx (by rw [adLinearOffs_length]; exact hdst)
        (adLinearOffs_getD 4 prog.nState dst hdst)
        (fun j hj hne => by
          rw [adLinearOffs_length] at hj
          have hd := adLinearOffs_disj 4 prog.nState dst j hdst hj (Ne.symm hne)
          rwa [adLinearOffs_getD 4 prog.nState dst hdst] at hd)
      have hkEq : BitVec.ofNat 32 (Val.maskToWidth 32 kBv).toNat = BitVec.ofInt 32 k := by
        apply BitVec.eq_of_toNat_eq
        simp only [kBv, Val.maskToWidth, BitVec.toNat_ofNat, BitVec.toNat_ofInt]
        have hlt1 : (k % ((2 ^ 128 : Nat) : Int)).toNat % 2 ^ 32 < 2 ^ 32 := Nat.mod_lt _ (by decide)
        rw [Nat.mod_eq_of_lt (by omega : (k % ((2 ^ 128 : Nat) : Int)).toNat % 2 ^ 32 < 2 ^ 128),
            Nat.mod_mod, Nat.mod_eq_of_lt (by omega : (k % ((2 ^ 128 : Nat) : Int)).toNat % 2 ^ 32 < 2 ^ 128),
            Nat.mod_mod]
        omega
      have hvalEq : BitVec.ofNat 32 (declWrapSub32 vd (Val.maskToWidth 32 kBv)).toNat =
          x.getD dst 0 - BitVec.ofInt 32 k := by
        rw [bv32_ofNat_declWrapSub32 vd _ hvdLt hkLt, ← hvdEq, hkEq]
      rw [hvalEq] at hxs'
      have hscEq := ad_declWriteI32_other_seg mem m' .state .scratch _ _ (by decide) hm'
      exact ⟨1, cov, env, m', hst, ad_declWriteI32_preserves_WF L mem m' .state _ _ hwf hm',
        fun _ _ => rfl,
        ad_declWriteI32_other_seg mem m' .state .input _ _ (by decide) hm',
        ad_declWriteI32_other_seg mem m' .state .output _ _ (by decide) hm', hxs',
        by rw [readCellsAtOffs_other_seg mem m' .scratch _ hscEq, hxb]; rfl,
        by rw [readCellsAtOffs_other_seg mem m' .scratch _ hscEq, hθb]; rfl⟩
  | fluxParam u v pIdx c =>
      simp only [checkRevAdOp, Bool.and_eq_true, decide_eq_true_eq] at hop
      obtain ⟨⟨hu, hv, hp⟩, hc⟩ := hop
      -- Part 1: rewind state[v] -= q, state[u] += q
      obtain ⟨vp, hvpR, hvpEq⟩ := readCellsAtOffs_getD mem .input _ θ hθ pIdx (by rw [adLinearOffs_length]; exact hp)
      rw [adLinearOffs_getD 8 prog.nParam pIdx hp] at hvpR
      have hvpLt := declReadI32_toNat_lt mem .input _ vp hvpR
      have hloadP := ad_evalExpr_loadI32_const L env mem hwf .input (8 + 4 * pIdx) vp (by omega) hvpR
      obtain ⟨qv, cqv, hqE, hqLt, hqEq⟩ := ad_evalExpr_wrapMulConst32 L env mem c hc _ vp 0 hvpLt hloadP
      let env1 := envSet env "__ad_q" (.scalar qv)
      have hAssign : evalStmt cp 1 .step (stepSlicesOf L) env mem
          (.assign "__ad_q" (wrapMulConst32Expr c (.loadE .input (.lit .i32 (BitVec.ofNat 128 (8 + 4 * pIdx))) .i32))) =
          some (env1, mem, cqv, .normal) := by simp only [evalStmt, hqE, env1]
      have hvarQ : evalExpr .step (stepSlicesOf L) env1 mem (.var "__ad_q") = some (.scalar qv, 0) := by
        simp [evalExpr, env1, envLookup, envSet]
      obtain ⟨vv, hvvR, hvvEq⟩ := readCellsAtOffs_getD mem .state _ x hx v (by rw [adLinearOffs_length]; exact hv)
      rw [adLinearOffs_getD 4 prog.nState v hv] at hvvR
      have hvvLt := declReadI32_toNat_lt mem .state _ vv hvvR
      have hloadV := ad_evalExpr_loadI32_const L env1 mem hwf .state (4 + 4 * v) vv (by omega) hvvR
      obtain ⟨csubV, hsubVE⟩ := ad_evalExpr_wrapSub32 L env1 mem _ _ vv qv 0 0 hloadV hvarQ
      obtain ⟨m1, hm1⟩ := declWriteI32_exists mem .state (4 + 4 * v) (declWrapSub32 vv qv) (by omega)
      obtain ⟨cov1, hst1⟩ := ad_evalStmt_storeI32_const cp L env1 mem m1 hwf .state (Or.inl rfl)
        (4 + 4 * v) _ (declWrapSub32 vv qv) csubV (by omega) hsubVE hm1
      have hwf1 := ad_declWriteI32_preserves_WF L mem m1 .state _ _ hwf hm1
      have hxs1 := readCellsAtOffs_write_seg_at mem m1 .state (4 + 4 * v) (declWrapSub32 vv qv)
        (adLinearOffs 4 prog.nState) x v hm1 hx (by rw [adLinearOffs_length]; exact hv)
        (adLinearOffs_getD 4 prog.nState v hv)
        (fun j hj hne => by
          rw [adLinearOffs_length] at hj
          have hd := adLinearOffs_disj 4 prog.nState v j hv hj (Ne.symm hne)
          rwa [adLinearOffs_getD 4 prog.nState v hv] at hd)
      let x1 := x.set v (x.getD v 0 - BitVec.ofInt 32 c * θ.getD pIdx 0)
      have hx1Eq : x.set v (BitVec.ofNat 32 (declWrapSub32 vv qv).toNat) = x1 := by
        simp only [x1, bv32_ofNat_declWrapSub32 vv qv hvvLt hqLt, ← hvvEq, hqEq, ← hvpEq]
      rw [hx1Eq] at hxs1
      obtain ⟨vu, hvuR, hvuEq⟩ := readCellsAtOffs_getD m1 .state _ x1 hxs1 u (by rw [adLinearOffs_length]; exact hu)
      rw [adLinearOffs_getD 4 prog.nState u hu] at hvuR
      have hvuLt := declReadI32_toNat_lt m1 .state _ vu hvuR
      have hloadU := ad_evalExpr_loadI32_const L env1 m1 hwf1 .state (4 + 4 * u) vu (by omega) hvuR
      have hvarQ1 : evalExpr .step (stepSlicesOf L) env1 m1 (.var "__ad_q") = some (.scalar qv, 0) := by
        simp [evalExpr, env1, envLookup, envSet]
      obtain ⟨caddU, haddUE⟩ := ad_evalExpr_wrapAdd32 L env1 m1 _ _ vu qv 0 0 hloadU hvarQ1
      have hstWF1 : (byteList (getSeg m1 .state)).length = L.stateBytes := hwf1 .state
      obtain ⟨m2, hm2⟩ := declWriteI32_exists m1 .state (4 + 4 * u) (declWrapAdd32 vu qv) (by omega)
      obtain ⟨cov2, hst2⟩ := ad_evalStmt_storeI32_const cp L env1 m1 m2 hwf1 .state (Or.inl rfl)
        (4 + 4 * u) _ (declWrapAdd32 vu qv) caddU (by omega) haddUE hm2
      have hwf2 := ad_declWriteI32_preserves_WF L m1 m2 .state _ _ hwf1 hm2
      have hxs2 := readCellsAtOffs_write_seg_at m1 m2 .state (4 + 4 * u) (declWrapAdd32 vu qv)
        (adLinearOffs 4 prog.nState) x1 u hm2 hxs1 (by rw [adLinearOffs_length]; exact hu)
        (adLinearOffs_getD 4 prog.nState u hu)
        (fun j hj hne => by
          rw [adLinearOffs_length] at hj
          have hd := adLinearOffs_disj 4 prog.nState u j hu hj (Ne.symm hne)
          rwa [adLinearOffs_getD 4 prog.nState u hu] at hd)
      have hx2Eq : x1.set u (BitVec.ofNat 32 (declWrapAdd32 vu qv).toNat) = evalRevOpBwd θ x (.fluxParam u v pIdx c) := by
        simp only [evalRevOpBwd, x1, bv32_ofNat_declWrapAdd32 vu qv hvuLt hqLt, ← hvuEq, hqEq, ← hvpEq]
      rw [hx2Eq] at hxs2
      have hscEq2 : getSeg m2 .scratch = getSeg mem .scratch :=
        (ad_declWriteI32_other_seg m1 m2 .state .scratch _ _ (by decide) hm2).trans
          (ad_declWriteI32_other_seg mem m1 .state .scratch _ _ (by decide) hm1)
      have hxb2 : readCellsAtOffs m2 .scratch (adLinearOffs 0 prog.nState) = some xBar := by
        rw [readCellsAtOffs_other_seg mem m2 .scratch _ hscEq2, hxb]
      have hθb2 : readCellsAtOffs m2 .scratch (adLinearOffs (4 * prog.nState) prog.nParam) = some θBar := by
        rw [readCellsAtOffs_other_seg mem m2 .scratch _ hscEq2, hθb]
      -- Part 2: adjoint scratch[4*(nState + pIdx)] += c * (xBar[v] - xBar[u])
      obtain ⟨vtb, hvtbR, hvtbEq⟩ := readCellsAtOffs_getD m2 .scratch _ θBar hθb2 pIdx (by rw [adLinearOffs_length]; exact hp)
      rw [adLinearOffs_getD (4 * prog.nState) prog.nParam pIdx hp, show 4 * prog.nState + 4 * pIdx = 4 * (prog.nState + pIdx) by omega] at hvtbR
      obtain ⟨vxv, hvxvR, hvxvEq⟩ := readCellsAtOffs_getD m2 .scratch _ xBar hxb2 v (by rw [adLinearOffs_length]; exact hv)
      rw [adLinearOffs_getD 0 prog.nState v hv, Nat.zero_add] at hvxvR
      obtain ⟨vxu, hvxuR, hvxuEq⟩ := readCellsAtOffs_getD m2 .scratch _ xBar hxb2 u (by rw [adLinearOffs_length]; exact hu)
      rw [adLinearOffs_getD 0 prog.nState u hu, Nat.zero_add] at hvxuR
      have hvtbLt := declReadI32_toNat_lt m2 .scratch _ vtb hvtbR
      have hvxvLt := declReadI32_toNat_lt m2 .scratch _ vxv hvxvR
      have hvxuLt := declReadI32_toNat_lt m2 .scratch _ vxu hvxuR
      have hloadTB := ad_evalExpr_loadI32_const L env1 m2 hwf2 .scratch (4 * (prog.nState + pIdx)) vtb (by omega) hvtbR
      have hloadXV := ad_evalExpr_loadI32_const L env1 m2 hwf2 .scratch (4 * v) vxv (by omega) hvxvR
      have hloadXU := ad_evalExpr_loadI32_const L env1 m2 hwf2 .scratch (4 * u) vxu (by omega) hvxuR
      obtain ⟨cdiff, hdiffE⟩ := ad_evalExpr_wrapSub32 L env1 m2 _ _ vxv vxu 0 0 hloadXV hloadXU
      have hdiffLt : (declWrapSub32 vxv vxu).toNat < 4294967296 := by rw [declWrapSub32_toNat vxv vxu hvxvLt hvxuLt]; omega
      obtain ⟨aterm, caterm, hatermE, hatermLt, hatermEq⟩ :=
        ad_evalExpr_wrapMulConst32 L env1 m2 c hc _ (declWrapSub32 vxv vxu) cdiff hdiffLt hdiffE
      obtain ⟨cadd, haddE⟩ := ad_evalExpr_wrapAdd32 L env1 m2 _ _ vtb aterm 0 caterm hloadTB hatermE
      have hscWF2 : (byteList (getSeg m2 .scratch)).length = L.scratchBytes := hwf2 .scratch
      obtain ⟨m3, hm3⟩ := declWriteI32_exists m2 .scratch (4 * (prog.nState + pIdx)) (declWrapAdd32 vtb aterm) (by omega)
      obtain ⟨cov3, hst3⟩ := ad_evalStmt_storeI32_const cp L env1 m2 m3 hwf2 .scratch (Or.inr (Or.inl rfl))
        (4 * (prog.nState + pIdx)) _ (declWrapAdd32 vtb aterm) cadd (by omega) haddE hm3
      have hθb3 := readCellsAtOffs_write_seg_at m2 m3 .scratch (4 * (prog.nState + pIdx)) (declWrapAdd32 vtb aterm)
        (adLinearOffs (4 * prog.nState) prog.nParam) θBar pIdx hm3 hθb2 (by rw [adLinearOffs_length]; exact hp)
        (by rw [adLinearOffs_getD (4 * prog.nState) prog.nParam pIdx hp]; omega)
        (fun j hj hne => by
          rw [adLinearOffs_length] at hj
          have hd := adLinearOffs_disj (4 * prog.nState) prog.nParam pIdx j hp hj (Ne.symm hne)
          rw [adLinearOffs_getD (4 * prog.nState) prog.nParam pIdx hp] at hd
          rw [show 4 * (prog.nState + pIdx) = 4 * prog.nState + 4 * pIdx by omega]; exact hd)
      have hval3 : BitVec.ofNat 32 (declWrapAdd32 vtb aterm).toNat =
          θBar.getD pIdx 0 + BitVec.ofInt 32 c * (xBar.getD v 0 - xBar.getD u 0) := by
        rw [bv32_ofNat_declWrapAdd32 vtb aterm hvtbLt hatermLt, ← hvtbEq, hatermEq,
            bv32_ofNat_declWrapSub32 vxv vxu hvxvLt hvxuLt, ← hvxvEq, ← hvxuEq]
      rw [hval3] at hθb3
      have hxb3 : readCellsAtOffs m3 .scratch (adLinearOffs 0 prog.nState) = some xBar := by
        rw [readCellsAtOffs_write_seg_disj m2 m3 .scratch (4 * (prog.nState + pIdx)) _ _ hm3 (fun o ho => by
          have hbnd := adLinearOffs_mem_bounds 0 prog.nState o ho; omega), hxb2]
      have hstEq3 := ad_declWriteI32_other_seg m2 m3 .scratch .state _ _ (by decide) hm3
      have hxs3 : readCellsAtOffs m3 .state (adLinearOffs 4 prog.nState) = some (evalRevOpBwd θ x (.fluxParam u v pIdx c)) := by
        rw [readCellsAtOffs_other_seg m2 m3 .state _ hstEq3, hxs2]
      obtain ⟨f12, c12, h12⟩ := ad_evalStmt_seq_combine cp .step (stepSlicesOf L) env1 env1 env1 mem m1 m2 1 1 cov1 cov2 _ _ .normal hst1 hst2
      obtain ⟨frew, crew, hrew⟩ := ad_evalStmt_seq_combine cp .step (stepSlicesOf L) env env1 env1 mem mem m2 1 f12 cqv c12 _ _ .normal hAssign h12
      obtain ⟨fall, call, hall⟩ := ad_evalStmt_seq_combine cp .step (stepSlicesOf L) env env1 env1 mem m2 m3 frew 1 crew cov3 _ _ .normal hrew hst3
      have hInAll : m3.input = mem.input :=
        (ad_declWriteI32_other_seg m2 m3 .scratch .input _ _ (by decide) hm3).trans
          ((ad_declWriteI32_other_seg m1 m2 .state .input _ _ (by decide) hm2).trans
            (ad_declWriteI32_other_seg mem m1 .state .input _ _ (by decide) hm1))
      have hOutAll : m3.output = mem.output :=
        (ad_declWriteI32_other_seg m2 m3 .scratch .output _ _ (by decide) hm3).trans
          ((ad_declWriteI32_other_seg m1 m2 .state .output _ _ (by decide) hm2).trans
            (ad_declWriteI32_other_seg mem m1 .state .output _ _ (by decide) hm1))
      refine ⟨fall, call, env1, m3, hall, ad_declWriteI32_preserves_WF L m2 m3 .scratch _ _ hwf2 hm3, ?_,
        hInAll, hOutAll, hxs3, hxb3, hθb3⟩
      intro k hk
      have hne : ("__ad_q" == k) = false := by
        cases hb : ("__ad_q" == k) with
        | false => rfl
        | true => exact absurd (by simpa [beq_iff_eq] using hb : "__ad_q" = k).symm hk
      simp [env1, envLookup, envSet, hne]

private theorem ad_evalStmt_bwdTick (cp : CoreProg) (L : MemoryLayout) (prog : RevAdProg)
    (hfit : adjointLayoutFits L prog = true) (ops : List RevAdOp)
    (hops : ops.all (checkRevAdOp prog.nState prog.nParam) = true) :
    ∀ (env : Env) (mem : Mem) (x θ xBar θBar : List (BitVec 32)),
      mem.WFLayout L →
      readCellsAtOffs mem .state (adLinearOffs 4 prog.nState) = some x →
      readCellsAtOffs mem .input (adLinearOffs 8 prog.nParam) = some θ →
      readCellsAtOffs mem .scratch (adLinearOffs 0 prog.nState) = some xBar →
      readCellsAtOffs mem .scratch (adLinearOffs (4 * prog.nState) prog.nParam) = some θBar →
      let res := evalRevOpsBwdJoint θ ops x xBar θBar
      ∃ f c env' m',
        evalStmt cp f .step (stepSlicesOf L) env mem
          (seqStmts (ops.reverse.map (lowerRevOpBwdJointStmt L prog.nState))) =
          some (env', m', c, .normal) ∧
        m'.WFLayout L ∧
        (∀ k, k ≠ "__ad_q" → envLookup env' k = envLookup env k) ∧
        m'.input = mem.input ∧ m'.output = mem.output ∧
        readCellsAtOffs m' .state (adLinearOffs 4 prog.nState) = some res.1 ∧
        readCellsAtOffs m' .scratch (adLinearOffs 0 prog.nState) = some res.2.1 ∧
        readCellsAtOffs m' .scratch (adLinearOffs (4 * prog.nState) prog.nParam) = some res.2.2 := by
  induction ops with
  | nil =>
      intro env mem x θ xBar θBar hwf hx _ hxb hθb
      exact ⟨1, 0, env, mem, rfl, hwf, fun _ _ => rfl, rfl, rfl, hx, hxb, hθb⟩
  | cons op rest ih =>
      simp only [List.all_cons, Bool.and_eq_true] at hops
      intro env mem x θ xBar θBar hwf hx hθ hxb hθb
      dsimp only [evalRevOpsBwdJoint]
      have hih := ih hops.2 env mem x θ xBar θBar hwf hx hθ hxb hθb
      rcases hres : evalRevOpsBwdJoint θ rest x xBar θBar with ⟨x1, xBar1, θBar1⟩
      rw [hres] at hih; dsimp only at hih ⊢
      obtain ⟨f1, c1, e1, m1, h1, hwf1, henv1, hin1, hout1, hx1, hxb1, hθb1⟩ := hih
      have hθ1 : readCellsAtOffs m1 .input (adLinearOffs 8 prog.nParam) = some θ := by
        rw [readCellsAtOffs_other_seg mem m1 .input _ hin1, hθ]
      obtain ⟨f2, c2, e2, m2, h2, hwf2, henv2, hin2, hout2, hx2, hxb2, hθb2⟩ :=
        ad_evalStmt_lowerRevOpBwdJoint cp L prog hfit op hops.1 e1 m1 hwf1 x1 θ xBar1 θBar1 hx1 hθ1 hxb1 hθb1
      simp only [List.reverse_cons, List.map_append, List.map_cons, List.map_nil]
      obtain ⟨fall, call, hall⟩ :=
        ad_evalStmt_seqStmts_append cp .step (stepSlicesOf L)
          (rest.reverse.map (lowerRevOpBwdJointStmt L prog.nState))
          [lowerRevOpBwdJointStmt L prog.nState op]
          env e1 e2 mem m1 m2 f1 f2 c1 c2 .normal h1 (by simpa [seqStmts] using h2)
      exact ⟨fall, call, e2, m2, hall, hwf2, fun k hk => (henv2 k hk).trans (henv1 k hk),
        hin2.trans hin1, hout2.trans hout1, hx2, hxb2, hθb2⟩

private theorem ad_evalBinop_i32_lt (a b : Nat) (ha : a < 2147483648) (hb : b < 2147483648) :
    (evalBinop .i32 .lt (Val.maskToWidth 32 (BitVec.ofNat 128 a))
      (Val.maskToWidth 32 (BitVec.ofNat 128 b))).1 = if a < b then 1 else 0 := by
  have toInt : ∀ n : Nat, n < 2147483648 →
      Val.toIntOf .i32 (Val.maskToWidth 32 (BitVec.ofNat 128 n)) = (n : Int) := by
    intro n hn
    unfold Val.toIntOf Val.toSigned Val.maskToWidth Ty.scalarWidth Ty.isSigned
    simp only [show (32 : Nat) ≠ 0 by decide, ↓reduceIte, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt (by omega : n < 2 ^ 128), Nat.mod_eq_of_lt (by omega : n < 2 ^ 32),
        Nat.mod_eq_of_lt (by omega : n < 2 ^ 128), Nat.mod_eq_of_lt (by omega : n < 2 ^ 32),
        Nat.mod_eq_of_lt (by omega : n < 2 ^ 128)]
    have hlt : n < 2 ^ (32 - 1) := by omega
    simp only [hlt, ↓reduceIte]
  unfold evalBinop
  simp only [toInt a ha, toInt b hb]
  by_cases hlt : a < b
  · have hltI : (a : Int) < (b : Int) := by omega
    simp [hlt, hltI]
  · have hltI : ¬((a : Int) < (b : Int)) := by omega
    simp [hlt, hltI]

private theorem ad_evalBinop_i32_gt0 (a : Nat) (ha : a < 2147483648) :
    (evalBinop .i32 .gt (Val.maskToWidth 32 (BitVec.ofNat 128 a))
      (Val.maskToWidth 32 0)).1 = if 0 < a then 1 else 0 := by
  have toInt : ∀ n : Nat, n < 2147483648 →
      Val.toIntOf .i32 (Val.maskToWidth 32 (BitVec.ofNat 128 n)) = (n : Int) := by
    intro n hn
    unfold Val.toIntOf Val.toSigned Val.maskToWidth Ty.scalarWidth Ty.isSigned
    simp only [show (32 : Nat) ≠ 0 by decide, ↓reduceIte, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt (by omega : n < 2 ^ 128), Nat.mod_eq_of_lt (by omega : n < 2 ^ 32),
        Nat.mod_eq_of_lt (by omega : n < 2 ^ 128), Nat.mod_eq_of_lt (by omega : n < 2 ^ 32),
        Nat.mod_eq_of_lt (by omega : n < 2 ^ 128)]
    have hlt : n < 2 ^ (32 - 1) := by omega
    simp only [hlt, ↓reduceIte]
  unfold evalBinop
  rw [toInt a ha, show Val.toIntOf .i32 (Val.maskToWidth 32 0) = 0 by decide]
  by_cases hpos : 0 < a
  · have hpI : (a : Int) > 0 := by omega
    simp [hpos, hpI]
  · have hpI : ¬((a : Int) > 0) := by omega
    simp [hpos, hpI]

private theorem ad_evalBinop_i32_sub1 (a : Nat) (hpos : 0 < a) (ha : a < 2147483648) :
    (evalBinop .i32 .sub (Val.maskToWidth 32 (BitVec.ofNat 128 a))
      (Val.maskToWidth 32 1)).1 = Val.maskToWidth 32 (BitVec.ofNat 128 (a - 1)) := by
  have toInt : ∀ n : Nat, n < 2147483648 →
      Val.toIntOf .i32 (Val.maskToWidth 32 (BitVec.ofNat 128 n)) = (n : Int) := by
    intro n hn
    unfold Val.toIntOf Val.toSigned Val.maskToWidth Ty.scalarWidth Ty.isSigned
    simp only [show (32 : Nat) ≠ 0 by decide, ↓reduceIte, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt (by omega : n < 2 ^ 128), Nat.mod_eq_of_lt (by omega : n < 2 ^ 32),
        Nat.mod_eq_of_lt (by omega : n < 2 ^ 128), Nat.mod_eq_of_lt (by omega : n < 2 ^ 32),
        Nat.mod_eq_of_lt (by omega : n < 2 ^ 128)]
    have hlt : n < 2 ^ (32 - 1) := by omega
    simp only [hlt, ↓reduceIte]
  unfold evalBinop satSub clampPack Val.maskToWidth
  simp only [Ty.scalarWidth, Ty.isSigned, Ty.isScalar, show (32 : Nat) ≠ 0 by decide,
    Bool.not_true, Bool.false_eq_true, ↓reduceIte]
  have haI := toInt a ha
  unfold Val.maskToWidth at haI
  rw [haI, show Val.toIntOf .i32 (BitVec.ofNat 128 ((1 : BitVec 128).toNat % 2 ^ 32)) = 1 by decide]
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.toNat_ofNat, BitVec.toNat_ofInt]
  have hsub : (a : Int) - 1 = ((a - 1 : Nat) : Int) := by omega
  rw [hsub]
  have hmin : min (2 ^ (32 - 1) - 1 : Int) ((a - 1 : Nat) : Int) = ((a - 1 : Nat) : Int) := by omega
  have hmax : max (-(2 ^ (32 - 1) : Int)) ((a - 1 : Nat) : Int) = ((a - 1 : Nat) : Int) := by omega
  rw [hmin, hmax]
  have hmod : (((a - 1 : Nat) : Int) % ((2 ^ 32 : Nat) : Int)).toNat = a - 1 := by omega
  rw [hmod, Nat.mod_eq_of_lt (by omega : a - 1 < 2 ^ 128), Nat.mod_eq_of_lt (by omega : a - 1 < 2 ^ 32),
      Nat.mod_eq_of_lt (by omega : a - 1 < 2 ^ 128)]

private theorem ad_evalBinop_i32_mul4 (i : Nat) (hi : i < 256) :
    (evalBinop .i32 .mul (Val.maskToWidth 32 (BitVec.ofNat 128 i))
      (Val.maskToWidth 32 4)).1 = Val.maskToWidth 32 (BitVec.ofNat 128 (4 * i)) := by
  have toInt : ∀ n : Nat, n < 2147483648 →
      Val.toIntOf .i32 (Val.maskToWidth 32 (BitVec.ofNat 128 n)) = (n : Int) := by
    intro n hn
    unfold Val.toIntOf Val.toSigned Val.maskToWidth Ty.scalarWidth Ty.isSigned
    simp only [show (32 : Nat) ≠ 0 by decide, ↓reduceIte, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt (by omega : n < 2 ^ 128), Nat.mod_eq_of_lt (by omega : n < 2 ^ 32),
        Nat.mod_eq_of_lt (by omega : n < 2 ^ 128), Nat.mod_eq_of_lt (by omega : n < 2 ^ 32),
        Nat.mod_eq_of_lt (by omega : n < 2 ^ 128)]
    have hlt : n < 2 ^ (32 - 1) := by omega
    simp only [hlt, ↓reduceIte]
  unfold evalBinop fixMul clampPack Val.maskToWidth
  simp only [Ty.scalarWidth, Ty.isSigned, Ty.isScalar, Ty.fracBits, show (32 : Nat) ≠ 0 by decide,
    Bool.not_true, Bool.false_eq_true, ↓reduceIte]
  have hiI := toInt i (by omega)
  unfold Val.maskToWidth at hiI
  rw [hiI, show Val.toIntOf .i32 (BitVec.ofNat 128 ((4 : BitVec 128).toNat % 2 ^ 32)) = 4 by decide,
      show (2 : Int) ^ (0 : Nat) = 1 by decide, Int.ediv_one]
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.toNat_ofNat, BitVec.toNat_ofInt]
  have hmul : (i : Int) * 4 = ((4 * i : Nat) : Int) := by omega
  rw [hmul]
  have hmin : min (2 ^ (32 - 1) - 1 : Int) ((4 * i : Nat) : Int) = ((4 * i : Nat) : Int) := by omega
  have hmax : max (-(2 ^ (32 - 1) : Int)) ((4 * i : Nat) : Int) = ((4 * i : Nat) : Int) := by omega
  rw [hmin, hmax]
  have hmod : (((4 * i : Nat) : Int) % ((2 ^ 32 : Nat) : Int)).toNat = 4 * i := by omega
  rw [hmod, Nat.mod_eq_of_lt (by omega : 4 * i < 2 ^ 128), Nat.mod_eq_of_lt (by omega : 4 * i < 2 ^ 32),
      Nat.mod_eq_of_lt (by omega : 4 * i < 2 ^ 128)]

private theorem ad_evalStmt_wrapMul32 (cp : CoreProg) (L : MemoryLayout) (env : Env) (mem : Mem)
    (dst : String) (aE bE : CoreExpr) (va vb : BitVec 128) (ca cb : CovMask)
    (hva : va.toNat < 4294967296) (hvb : vb.toNat < 4294967296)
    (ha : evalExpr .step (stepSlicesOf L) env mem aE = some (.scalar va, ca))
    (hb : evalExpr .step (stepSlicesOf L) (envSet env "__wm_a" (.scalar va)) mem bE = some (.scalar vb, cb))
    (hdst : dst ≠ "__wm_a" ∧ dst ≠ "__wm_b" ∧ dst ≠ "__wm_alo" ∧ dst ≠ "__wm_ahi" ∧
      dst ≠ "__wm_blo" ∧ dst ≠ "__wm_bhi" ∧ dst ≠ "__wm_p0" ∧ dst ≠ "__wm_c1" ∧
      dst ≠ "__wm_c2" ∧ dst ≠ "__wm_cm" ∧ dst ≠ "__wm_hi") :
    ∃ f c env' vr,
      evalStmt cp f .step (stepSlicesOf L) env mem (wrapMul32Stmt dst aE bE) =
        some (env', mem, c, .normal) ∧
      envLookup env' dst = some (.scalar vr) ∧
      vr.toNat < 4294967296 ∧
      BitVec.ofNat 32 vr.toNat = BitVec.ofNat 32 va.toNat * BitVec.ofNat 32 vb.toNat ∧
      (∀ k, k ≠ dst → k ≠ "__wm_a" → k ≠ "__wm_b" → k ≠ "__wm_alo" → k ≠ "__wm_ahi" →
        k ≠ "__wm_blo" → k ≠ "__wm_bhi" → k ≠ "__wm_p0" → k ≠ "__wm_c1" → k ≠ "__wm_c2" →
        k ≠ "__wm_cm" → k ≠ "__wm_hi" → envLookup env' k = envLookup env k) := by
  have hbNot : ∀ (x y : String), x ≠ y → (x == y) = false := by
    intro x y hne
    cases h : (x == y) with
    | false => rfl
    | true => exact absurd (by simpa [beq_iff_eq] using h) hne
  have hmask16 : ∀ (v : BitVec 128), v.toNat < 4294967296 →
      ((evalBinop .i32 .band v (Val.maskToWidth 32 0xFFFF)).1).toNat = v.toNat % 65536 := by
    intro v hv
    unfold evalBinop Val.maskToWidth
    simp only [Ty.scalarWidth, BitVec.toNat_ofNat, BitVec.toNat_and]
    rw [show (65535 : BitVec 128).toNat % 2 ^ 32 % 2 ^ 128 = 2 ^ 16 - 1 by decide,
        Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt (by omega : v.toNat % 2 ^ 16 < 2 ^ 32),
        Nat.mod_eq_of_lt (by omega : v.toNat % 2 ^ 16 < 2 ^ 128)]
  have hshr16 : ∀ (v : BitVec 128), v.toNat < 4294967296 →
      ((evalBinop .i32 .band (evalBinop .i32 .shr v (Val.maskToWidth 32 16)).1
        (Val.maskToWidth 32 0xFFFF)).1).toNat = v.toNat / 65536 := by
    intro v hv
    have hs : ((evalBinop .i32 .shr v (Val.maskToWidth 32 16)).1).toNat % 65536 = v.toNat / 65536 ∧
        ((evalBinop .i32 .shr v (Val.maskToWidth 32 16)).1).toNat < 4294967296 := by
      unfold evalBinop Val.toIntOf Val.toSigned clampPack Val.maskToWidth
      simp only [Ty.scalarWidth, Ty.isSigned, show (32 : Nat) ≠ 0 by decide, ↓reduceIte,
        BitVec.toNat_ofNat, BitVec.toNat_ofInt]
      rw [show (16 : BitVec 128).toNat % 2 ^ 32 % 2 ^ 128 % max 32 1 = 16 by decide,
          Nat.mod_eq_of_lt hv, Nat.mod_eq_of_lt (by omega : v.toNat < 2 ^ 128)]
      by_cases hsign : v.toNat < 2 ^ (32 - 1)
      · simp only [hsign, ↓reduceIte]
        have hsr : ((v.toNat : Int) >>> (16 : Nat)) = ((v.toNat / 65536 : Nat) : Int) := by
          rw [Int.shiftRight_eq_div_pow]; omega
        rw [hsr]
        have hmin : min (2 ^ (32 - 1) - 1 : Int) ((v.toNat / 65536 : Nat) : Int) = ((v.toNat / 65536 : Nat) : Int) := by omega
        have hmax : max (-(2 ^ (32 - 1) : Int)) ((v.toNat / 65536 : Nat) : Int) = ((v.toNat / 65536 : Nat) : Int) := by omega
        rw [hmin, hmax]
        have hm : (((v.toNat / 65536 : Nat) : Int) % ((2 ^ 32 : Nat) : Int)).toNat = v.toNat / 65536 := by omega
        rw [hm, Nat.mod_eq_of_lt (by omega : v.toNat / 65536 < 2 ^ 128)]
        omega
      · simp only [hsign, ↓reduceIte]
        have hsr : (((v.toNat : Int) - 2 ^ 32) >>> (16 : Nat)) = ((v.toNat / 65536 : Nat) : Int) - 65536 := by
          rw [Int.shiftRight_eq_div_pow]; omega
        rw [hsr]
        have hmin : min (2 ^ (32 - 1) - 1 : Int) (((v.toNat / 65536 : Nat) : Int) - 65536) =
            ((v.toNat / 65536 : Nat) : Int) - 65536 := by omega
        have hmax : max (-(2 ^ (32 - 1) : Int)) (((v.toNat / 65536 : Nat) : Int) - 65536) =
            ((v.toNat / 65536 : Nat) : Int) - 65536 := by omega
        rw [hmin, hmax]
        have hm : ((((v.toNat / 65536 : Nat) : Int) - 65536) % ((2 ^ 32 : Nat) : Int)).toNat =
            4294901760 + v.toNat / 65536 := by omega
        rw [hm, Nat.mod_eq_of_lt (by omega : 4294901760 + v.toNat / 65536 < 2 ^ 128)]
        omega
    rw [hmask16 _ hs.2, hs.1]
  let e1 := envSet env "__wm_a" (.scalar va)
  let e2 := envSet e1 "__wm_b" (.scalar vb)
  let alo := (evalBinop .i32 .band va (Val.maskToWidth 32 0xFFFF)).1
  let ahi := (evalBinop .i32 .band (evalBinop .i32 .shr va (Val.maskToWidth 32 16)).1 (Val.maskToWidth 32 0xFFFF)).1
  let blo := (evalBinop .i32 .band vb (Val.maskToWidth 32 0xFFFF)).1
  let bhi := (evalBinop .i32 .band (evalBinop .i32 .shr vb (Val.maskToWidth 32 16)).1 (Val.maskToWidth 32 0xFFFF)).1
  let p0 := Val.maskToWidth 32 (evalBinop .i64 .mul (Val.maskToWidth 64 alo) (Val.maskToWidth 64 blo)).1
  let c1 := Val.maskToWidth 32 (evalBinop .i64 .mul (Val.maskToWidth 64 alo) (Val.maskToWidth 64 bhi)).1
  let c2 := Val.maskToWidth 32 (evalBinop .i64 .mul (Val.maskToWidth 64 ahi) (Val.maskToWidth 64 blo)).1
  let cm := (evalBinop .i32 .band (declWrapAdd32 c1 c2) (Val.maskToWidth 32 0xFFFF)).1
  let hi := Val.maskToWidth 32 (evalBinop .i64 .mul (Val.maskToWidth 64 cm) (Val.maskToWidth 64 (BitVec.ofNat 128 65536))).1
  let vr := declWrapAdd32 p0 hi
  let e3 := envSet e2 "__wm_alo" (.scalar alo)
  let e4 := envSet e3 "__wm_ahi" (.scalar ahi)
  let e5 := envSet e4 "__wm_blo" (.scalar blo)
  let e6 := envSet e5 "__wm_bhi" (.scalar bhi)
  let e7 := envSet e6 "__wm_p0" (.scalar p0)
  let e8 := envSet e7 "__wm_c1" (.scalar c1)
  let e9 := envSet e8 "__wm_c2" (.scalar c2)
  let e10 := envSet e9 "__wm_cm" (.scalar cm)
  let e11 := envSet e10 "__wm_hi" (.scalar hi)
  let e12 := envSet e11 dst (.scalar vr)
  have halo : alo.toNat = va.toNat % 65536 := hmask16 va hva
  have hahi : ahi.toNat = va.toNat / 65536 := hshr16 va hva
  have hblo : blo.toNat = vb.toNat % 65536 := hmask16 vb hvb
  have hbhi : bhi.toNat = vb.toNat / 65536 := hshr16 vb hvb
  have hp0 : p0.toNat = (alo.toNat * blo.toNat) % 4294967296 := by
    have h := i64_mul_bv128_eq alo (by omega) blo.toNat (by omega)
    have hbloEq : Val.maskToWidth 64 blo = Val.maskToWidth 64 (BitVec.ofNat 128 blo.toNat) := by
      apply BitVec.eq_of_toNat_eq; simp only [Val.maskToWidth, BitVec.toNat_ofNat]
      rw [Nat.mod_eq_of_lt (by omega : blo.toNat < 2 ^ 128)]
    simpa [p0, hbloEq] using h
  have hc1 : c1.toNat = (alo.toNat * bhi.toNat) % 4294967296 := by
    have h := i64_mul_bv128_eq alo (by omega) bhi.toNat (by omega)
    have hbhiEq : Val.maskToWidth 64 bhi = Val.maskToWidth 64 (BitVec.ofNat 128 bhi.toNat) := by
      apply BitVec.eq_of_toNat_eq; simp only [Val.maskToWidth, BitVec.toNat_ofNat]
      rw [Nat.mod_eq_of_lt (by omega : bhi.toNat < 2 ^ 128)]
    simpa [c1, hbhiEq] using h
  have hc2 : c2.toNat = (ahi.toNat * blo.toNat) % 4294967296 := by
    have h := i64_mul_bv128_eq ahi (by omega) blo.toNat (by omega)
    have hbloEq : Val.maskToWidth 64 blo = Val.maskToWidth 64 (BitVec.ofNat 128 blo.toNat) := by
      apply BitVec.eq_of_toNat_eq; simp only [Val.maskToWidth, BitVec.toNat_ofNat]
      rw [Nat.mod_eq_of_lt (by omega : blo.toNat < 2 ^ 128)]
    simpa [c2, hbloEq] using h
  have hcm : cm.toNat = (alo.toNat * bhi.toNat + ahi.toNat * blo.toNat) % 65536 := by
    have hadd := declWrapAdd32_toNat c1 c2 (by rw [hc1]; omega) (by rw [hc2]; omega)
    rw [hmask16 _ (by rw [hadd]; omega), hadd, hc1, hc2]
    have h1 : alo.toNat * bhi.toNat < 4294967296 := by
      calc alo.toNat * bhi.toNat ≤ 65535 * 65535 := Nat.mul_le_mul (by omega) (by omega)
        _ < 4294967296 := by decide
    have h2 : ahi.toNat * blo.toNat < 4294967296 := by
      calc ahi.toNat * blo.toNat ≤ 65535 * 65535 := Nat.mul_le_mul (by omega) (by omega)
        _ < 4294967296 := by decide
    rw [Nat.mod_eq_of_lt h1, Nat.mod_eq_of_lt h2]
    have hdvd : 65536 ∣ 4294967296 := by decide
    exact Nat.mod_mod_of_dvd _ hdvd
  have hhi : hi.toNat = (cm.toNat * 65536) % 4294967296 :=
    i64_mul_bv128_eq cm (by rw [hcm]; omega) 65536 (by decide)
  have hvrToNat : vr.toNat = (va.toNat * vb.toNat) % 4294967296 := by
    rw [declWrapAdd32_toNat p0 hi (by rw [hp0]; omega) (by rw [hhi]; omega), hp0, hhi, hcm]
    have haDecomp : va.toNat = alo.toNat + 65536 * ahi.toNat := by omega
    have hbDecomp : vb.toNat = blo.toNat + 65536 * bhi.toNat := by omega
    have hprod : va.toNat * vb.toNat =
        alo.toNat * blo.toNat + 65536 * (alo.toNat * bhi.toNat + ahi.toNat * blo.toNat) +
        4294967296 * (ahi.toNat * bhi.toNat) := by
      conv => lhs; rw [haDecomp, hbDecomp]
      rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]
      have h1 : 65536 * ahi.toNat * blo.toNat = 65536 * (ahi.toNat * blo.toNat) := by rw [Nat.mul_assoc]
      have h2 : alo.toNat * (65536 * bhi.toNat) = 65536 * (alo.toNat * bhi.toNat) := by
        rw [← Nat.mul_assoc, Nat.mul_comm alo.toNat 65536, Nat.mul_assoc]
      have h3 : 65536 * ahi.toNat * (65536 * bhi.toNat) = 4294967296 * (ahi.toNat * bhi.toNat) := by
        rw [Nat.mul_assoc 65536, ← Nat.mul_assoc ahi.toNat 65536, Nat.mul_comm ahi.toNat 65536,
            Nat.mul_assoc 65536, ← Nat.mul_assoc 65536 65536, show 65536 * 65536 = 4294967296 by decide]
      rw [h1, h2, h3, Nat.mul_add]
      omega
    have hcmMul : (alo.toNat * bhi.toNat + ahi.toNat * blo.toNat) % 65536 * 65536 % 4294967296 =
        (65536 * (alo.toNat * bhi.toNat + ahi.toNat * blo.toNat)) % 4294967296 := by
      have hs : alo.toNat * bhi.toNat + ahi.toNat * blo.toNat =
          (alo.toNat * bhi.toNat + ahi.toNat * blo.toNat) % 65536 +
          65536 * ((alo.toNat * bhi.toNat + ahi.toNat * blo.toNat) / 65536) :=
        (Nat.mod_add_div _ 65536).symm
      conv => rhs; rw [hs, Nat.mul_add, ← Nat.mul_assoc, show 65536 * 65536 = 4294967296 by decide]
      rw [Nat.add_mul_mod_self_left, Nat.mul_comm]
    rw [hprod, Nat.add_mul_mod_self_left, hcmMul, ← Nat.add_mod]
  have hs1 : evalStmt cp 1 .step (stepSlicesOf L) env mem (.assign "__wm_a" aE) = some (e1, mem, ca, .normal) := by
    simp only [evalStmt, ha, e1]
  have hs2 : evalStmt cp 1 .step (stepSlicesOf L) e1 mem (.assign "__wm_b" bE) = some (e2, mem, cb, .normal) := by
    simp only [evalStmt, e2]; dsimp only [e1]; rw [hb]
  have hs3 : ∃ c, evalStmt cp 1 .step (stepSlicesOf L) e2 mem
      (.assign "__wm_alo" (.binop .i32 .band (.var "__wm_a") (.lit .i32 0xFFFF))) = some (e3, mem, c, .normal) :=
    ⟨_, by simp only [evalStmt, evalExpr, e3, e2, e1, envLookup, envSet, List.find?_cons,
      show ("__wm_b" == "__wm_a") = false by decide, beq_self_eq_true, Option.map_some, ad_val_ofTy_i32, scalarOf, alo]; rfl⟩
  have hs4 : ∃ c, evalStmt cp 1 .step (stepSlicesOf L) e3 mem
      (.assign "__wm_ahi" (.binop .i32 .band (.binop .i32 .shr (.var "__wm_a") (.lit .i32 16)) (.lit .i32 0xFFFF))) =
      some (e4, mem, c, .normal) :=
    ⟨_, by simp only [evalStmt, evalExpr, e4, e3, e2, e1, envLookup, envSet, List.find?_cons,
      show ("__wm_alo" == "__wm_a") = false by decide, show ("__wm_b" == "__wm_a") = false by decide,
      beq_self_eq_true, Option.map_some, ad_val_ofTy_i32, scalarOf, ahi]; rfl⟩
  have hs5 : ∃ c, evalStmt cp 1 .step (stepSlicesOf L) e4 mem
      (.assign "__wm_blo" (.binop .i32 .band (.var "__wm_b") (.lit .i32 0xFFFF))) = some (e5, mem, c, .normal) :=
    ⟨_, by simp only [evalStmt, evalExpr, e5, e4, e3, e2, e1, envLookup, envSet, List.find?_cons,
      show ("__wm_ahi" == "__wm_b") = false by decide, show ("__wm_alo" == "__wm_b") = false by decide,
      beq_self_eq_true, Option.map_some, ad_val_ofTy_i32, scalarOf, blo]; rfl⟩
  have hs6 : ∃ c, evalStmt cp 1 .step (stepSlicesOf L) e5 mem
      (.assign "__wm_bhi" (.binop .i32 .band (.binop .i32 .shr (.var "__wm_b") (.lit .i32 16)) (.lit .i32 0xFFFF))) =
      some (e6, mem, c, .normal) :=
    ⟨_, by simp only [evalStmt, evalExpr, e6, e5, e4, e3, e2, e1, envLookup, envSet, List.find?_cons,
      show ("__wm_blo" == "__wm_b") = false by decide, show ("__wm_ahi" == "__wm_b") = false by decide,
      show ("__wm_alo" == "__wm_b") = false by decide, beq_self_eq_true, Option.map_some, ad_val_ofTy_i32, scalarOf, bhi]; rfl⟩
  have hs7 : ∃ c, evalStmt cp 1 .step (stepSlicesOf L) e6 mem
      (.assign "__wm_p0" (.castE .i32 (.binop .i64 .mul (.castE .i64 (.var "__wm_alo")) (.castE .i64 (.var "__wm_blo"))))) =
      some (e7, mem, c, .normal) :=
    ⟨_, by simp only [evalStmt, evalExpr, e7, e6, e5, e4, e3, e2, e1, envLookup, envSet, List.find?_cons,
      show ("__wm_bhi" == "__wm_alo") = false by decide, show ("__wm_blo" == "__wm_alo") = false by decide,
      show ("__wm_ahi" == "__wm_alo") = false by decide, show ("__wm_bhi" == "__wm_blo") = false by decide,
      beq_self_eq_true, Option.map_some, Option.bind_some, ad_val_ofTy_i64, ad_val_ofTy_i32, scalarOf, p0]; rfl⟩
  have hs8 : ∃ c, evalStmt cp 1 .step (stepSlicesOf L) e7 mem
      (.assign "__wm_c1" (.castE .i32 (.binop .i64 .mul (.castE .i64 (.var "__wm_alo")) (.castE .i64 (.var "__wm_bhi"))))) =
      some (e8, mem, c, .normal) :=
    ⟨_, by simp only [evalStmt, evalExpr, e8, e7, e6, e5, e4, e3, e2, e1, envLookup, envSet, List.find?_cons,
      show ("__wm_p0" == "__wm_alo") = false by decide, show ("__wm_bhi" == "__wm_alo") = false by decide,
      show ("__wm_blo" == "__wm_alo") = false by decide, show ("__wm_ahi" == "__wm_alo") = false by decide,
      show ("__wm_p0" == "__wm_bhi") = false by decide, beq_self_eq_true, Option.map_some, Option.bind_some,
      ad_val_ofTy_i64, ad_val_ofTy_i32, scalarOf, c1]; rfl⟩
  have hs9 : ∃ c, evalStmt cp 1 .step (stepSlicesOf L) e8 mem
      (.assign "__wm_c2" (.castE .i32 (.binop .i64 .mul (.castE .i64 (.var "__wm_ahi")) (.castE .i64 (.var "__wm_blo"))))) =
      some (e9, mem, c, .normal) :=
    ⟨_, by simp only [evalStmt, evalExpr, e9, e8, e7, e6, e5, e4, e3, e2, e1, envLookup, envSet, List.find?_cons,
      show ("__wm_c1" == "__wm_ahi") = false by decide, show ("__wm_p0" == "__wm_ahi") = false by decide,
      show ("__wm_bhi" == "__wm_ahi") = false by decide, show ("__wm_blo" == "__wm_ahi") = false by decide,
      show ("__wm_c1" == "__wm_blo") = false by decide, show ("__wm_p0" == "__wm_blo") = false by decide,
      show ("__wm_bhi" == "__wm_blo") = false by decide, beq_self_eq_true, Option.map_some, Option.bind_some,
      ad_val_ofTy_i64, ad_val_ofTy_i32, scalarOf, c2]; rfl⟩
  have hs10 : ∃ c, evalStmt cp 1 .step (stepSlicesOf L) e9 mem
      (.assign "__wm_cm" (.binop .i32 .band (wrapAdd32Expr (.var "__wm_c1") (.var "__wm_c2")) (.lit .i32 0xFFFF))) =
      some (e10, mem, c, .normal) :=
    ⟨_, by simp only [evalStmt, evalExpr, wrapAdd32Expr, declWrapAdd32, e10, e9, e8, e7, e6, e5, e4, e3, e2, e1,
      envLookup, envSet, List.find?_cons, show ("__wm_c2" == "__wm_c1") = false by decide,
      beq_self_eq_true, Option.map_some, Option.bind_some, ad_val_ofTy_i64, ad_val_ofTy_i32, scalarOf, cm]; rfl⟩
  have hs11 : ∃ c, evalStmt cp 1 .step (stepSlicesOf L) e10 mem
      (.assign "__wm_hi" (.castE .i32 (.binop .i64 .mul (.castE .i64 (.var "__wm_cm")) (.lit .i64 65536)))) =
      some (e11, mem, c, .normal) :=
    ⟨_, by simp only [evalStmt, evalExpr, e11, e10, e9, e8, e7, e6, e5, e4, e3, e2, e1,
      envLookup, envSet, List.find?_cons, beq_self_eq_true, Option.map_some, Option.bind_some,
      ad_val_ofTy_i64, ad_val_ofTy_i32, scalarOf, hi]; rfl⟩
  have hs12 : ∃ c, evalStmt cp 1 .step (stepSlicesOf L) e11 mem
      (.assign dst (wrapAdd32Expr (.var "__wm_p0") (.var "__wm_hi"))) = some (e12, mem, c, .normal) :=
    ⟨_, by simp only [evalStmt, evalExpr, wrapAdd32Expr, declWrapAdd32, e12, e11, e10, e9, e8, e7, e6, e5, e4, e3, e2, e1,
      envLookup, envSet, List.find?_cons, show ("__wm_hi" == "__wm_p0") = false by decide,
      show ("__wm_cm" == "__wm_p0") = false by decide, show ("__wm_c2" == "__wm_p0") = false by decide,
      show ("__wm_c1" == "__wm_p0") = false by decide, beq_self_eq_true, Option.map_some, Option.bind_some,
      ad_val_ofTy_i64, ad_val_ofTy_i32, scalarOf, vr]; rfl⟩
  obtain ⟨c3, h3⟩ := hs3; obtain ⟨c4, h4⟩ := hs4; obtain ⟨c5, h5⟩ := hs5; obtain ⟨c6, h6⟩ := hs6
  obtain ⟨c7, h7⟩ := hs7; obtain ⟨c8, h8⟩ := hs8; obtain ⟨c9, h9⟩ := hs9; obtain ⟨c10, h10⟩ := hs10
  obtain ⟨c11, h11⟩ := hs11; obtain ⟨c12, h12⟩ := hs12
  obtain ⟨fa1, ca1, ha1⟩ := ad_evalStmt_seq_combine cp .step (stepSlicesOf L) e10 e11 e12 mem mem mem 1 1 c11 c12 _ _ .normal h11 h12
  obtain ⟨fa2, ca2, ha2⟩ := ad_evalStmt_seq_combine cp .step (stepSlicesOf L) e9 e10 e12 mem mem mem 1 fa1 c10 ca1 _ _ .normal h10 ha1
  obtain ⟨fa3, ca3, ha3⟩ := ad_evalStmt_seq_combine cp .step (stepSlicesOf L) e8 e9 e12 mem mem mem 1 fa2 c9 ca2 _ _ .normal h9 ha2
  obtain ⟨fa4, ca4, ha4⟩ := ad_evalStmt_seq_combine cp .step (stepSlicesOf L) e7 e8 e12 mem mem mem 1 fa3 c8 ca3 _ _ .normal h8 ha3
  obtain ⟨fa5, ca5, ha5⟩ := ad_evalStmt_seq_combine cp .step (stepSlicesOf L) e6 e7 e12 mem mem mem 1 fa4 c7 ca4 _ _ .normal h7 ha4
  obtain ⟨fa6, ca6, ha6⟩ := ad_evalStmt_seq_combine cp .step (stepSlicesOf L) e5 e6 e12 mem mem mem 1 fa5 c6 ca5 _ _ .normal h6 ha5
  obtain ⟨fa7, ca7, ha7⟩ := ad_evalStmt_seq_combine cp .step (stepSlicesOf L) e4 e5 e12 mem mem mem 1 fa6 c5 ca6 _ _ .normal h5 ha6
  obtain ⟨fa8, ca8, ha8⟩ := ad_evalStmt_seq_combine cp .step (stepSlicesOf L) e3 e4 e12 mem mem mem 1 fa7 c4 ca7 _ _ .normal h4 ha7
  obtain ⟨fa9, ca9, ha9⟩ := ad_evalStmt_seq_combine cp .step (stepSlicesOf L) e2 e3 e12 mem mem mem 1 fa8 c3 ca8 _ _ .normal h3 ha8
  obtain ⟨fa10, ca10, ha10⟩ := ad_evalStmt_seq_combine cp .step (stepSlicesOf L) e1 e2 e12 mem mem mem 1 fa9 cb ca9 _ _ .normal hs2 ha9
  obtain ⟨fall, call, hall⟩ := ad_evalStmt_seq_combine cp .step (stepSlicesOf L) env e1 e12 mem mem mem 1 fa10 ca ca10 _ _ .normal hs1 ha10
  refine ⟨fall, call, e12, vr, hall, by simp [e12, envLookup, envSet], by rw [hvrToNat]; omega, ?_, ?_⟩
  · apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_ofNat, BitVec.toNat_mul, BitVec.toNat_ofNat, BitVec.toNat_ofNat, hvrToNat,
        Nat.mod_eq_of_lt hva, Nat.mod_eq_of_lt hvb, Nat.mod_eq_of_lt (Nat.mod_lt _ (by decide : 0 < 4294967296))]
  · intro k hk0 hk1 hk2 hk3 hk4 hk5 hk6 hk7 hk8 hk9 hk10 hk11
    simp only [e12, e11, e10, e9, e8, e7, e6, e5, e4, e3, e2, e1, envLookup, envSet, List.find?_cons,
      hbNot _ k (Ne.symm hk0), hbNot _ k (Ne.symm hk1), hbNot _ k (Ne.symm hk2), hbNot _ k (Ne.symm hk3),
      hbNot _ k (Ne.symm hk4), hbNot _ k (Ne.symm hk5), hbNot _ k (Ne.symm hk6), hbNot _ k (Ne.symm hk7),
      hbNot _ k (Ne.symm hk8), hbNot _ k (Ne.symm hk9), hbNot _ k (Ne.symm hk10), hbNot _ k (Ne.symm hk11)]

private theorem ad_evalWhile_fwdLoop (cp : CoreProg) (L : MemoryLayout) (prog : RevAdProg)
    (hprog : checkRevAdProg prog = true) (hfit : adjointLayoutFits L prog = true)
    (T : Nat) (hT : T < 2147483648) (θ : List (BitVec 32)) :
    ∀ (rem cur cnt : Nat) (env : Env) (mem : Mem) (x : List (BitVec 32)),
      cur + rem = T →
      mem.WFLayout L →
      envLookup env "__ad_T" = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 T))) →
      envLookup env "__ad_t" = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 cur))) →
      readCellsAtOffs mem .state (adLinearOffs 4 prog.nState) = some x →
      readCellsAtOffs mem .input (adLinearOffs 8 prog.nParam) = some θ →
      ∃ f c env' m',
        evalWhile cp f .step (stepSlicesOf L) cnt env mem
          (.binop .i32 .lt (.var "__ad_t") (.var "__ad_T"))
          (.seq (seqStmts (prog.ops.map (lowerRevOpFwdStmt L)))
                (.assign "__ad_t" (.binop .i32 .add (.var "__ad_t") (.lit .i32 1)))) =
          some (env', m', c, .normal) ∧
        m'.WFLayout L ∧
        envLookup env' "__ad_t" = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 T))) ∧
        (∀ k, k ≠ "__ad_t" → k ≠ "__ad_q" → envLookup env' k = envLookup env k) ∧
        m'.input = mem.input ∧ m'.scratch = mem.scratch ∧ m'.output = mem.output ∧
        readCellsAtOffs m' .state (adLinearOffs 4 prog.nState) = some (evalRevRolloutFwd prog.ops θ rem x) := by
  have hops : prog.ops.all (checkRevAdOp prog.nState prog.nParam) = true := by
    simp only [checkRevAdProg, Bool.and_eq_true] at hprog; exact hprog.1.1.2
  intro rem
  induction rem with
  | zero =>
      intro cur cnt env mem x hsum hwf hTlu htlu hx _
      have hcurT : cur = T := by omega
      subst hcurT
      have hcond : ∃ cc, evalExpr .step (stepSlicesOf L) env mem (.binop .i32 .lt (.var "__ad_t") (.var "__ad_T")) =
          some (.scalar 0, cc) :=
        ⟨_, by simp only [evalExpr, htlu, hTlu, Option.map_some, scalarOf,
          ad_evalBinop_i32_lt cur cur hT hT, Nat.lt_irrefl, ↓reduceIte]; rfl⟩
      obtain ⟨cc, hcond⟩ := hcond
      exact ⟨1, _, env, mem, by simp only [evalWhile, hcond, scalarOf, ↓reduceIte]; rfl,
        hwf, htlu, fun _ _ _ => rfl, rfl, rfl, rfl, hx⟩
  | succ r ih =>
      intro cur cnt env mem x hsum hwf hTlu htlu hx hθ
      have hcond : ∃ cc, evalExpr .step (stepSlicesOf L) env mem (.binop .i32 .lt (.var "__ad_t") (.var "__ad_T")) =
          some (.scalar 1, cc) :=
        ⟨_, by simp only [evalExpr, htlu, hTlu, Option.map_some, scalarOf,
          ad_evalBinop_i32_lt cur T (by omega) hT, show cur < T by omega, ↓reduceIte]; rfl⟩
      obtain ⟨cc, hcond⟩ := hcond
      obtain ⟨f1, c1, e1, m1, h1, hwf1, henv1, hin1, hsc1, hout1, hx1⟩ :=
        ad_evalStmt_fwdTick cp L prog hfit prog.ops hops env mem x θ hwf hx hθ
      have ht1 : envLookup e1 "__ad_t" = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 cur))) :=
        (henv1 "__ad_t" (by decide)).trans htlu
      have hinc : (evalBinop .i32 .add (Val.maskToWidth 32 (BitVec.ofNat 128 cur)) (Val.maskToWidth 32 1)).1 =
          Val.maskToWidth 32 (BitVec.ofNat 128 (cur + 1)) := by
        simpa using evalBinop_add_nonneg_exact cur 1 (by omega)
      let e2 := envSet e1 "__ad_t" (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 (cur + 1))))
      have hAssign : ∃ c2, evalStmt cp 1 .step (stepSlicesOf L) e1 m1
          (.assign "__ad_t" (.binop .i32 .add (.var "__ad_t") (.lit .i32 1))) = some (e2, m1, c2, .normal) :=
        ⟨0 ||| 0 ||| (evalBinop .i32 .add (Val.maskToWidth 32 (BitVec.ofNat 128 cur)) (Val.maskToWidth 32 1)).2, by
          simp only [evalStmt, evalExpr, ht1, Option.map_some, ad_val_ofTy_i32, scalarOf, hinc, e2]⟩
      obtain ⟨c2, h2⟩ := hAssign
      obtain ⟨fbody, cbody, hbody⟩ :=
        ad_evalStmt_seq_combine cp .step (stepSlicesOf L) env e1 e2 mem m1 m1 f1 1 c1 c2 _ _ .normal h1 h2
      have hT2 : envLookup e2 "__ad_T" = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 T))) := by
        simp only [e2, envLookup, envSet, List.find?_cons, show ("__ad_t" == "__ad_T") = false by decide]
        exact (henv1 "__ad_T" (by decide)).trans hTlu
      have hθ1 : readCellsAtOffs m1 .input (adLinearOffs 8 prog.nParam) = some θ := by
        rw [readCellsAtOffs_other_seg mem m1 .input _ hin1, hθ]
      obtain ⟨fw, cw, eEnd, mEnd, hw, hwfEnd, htEnd, henvEnd, hinEnd, hscEnd, houtEnd, hxEnd⟩ :=
        ih (cur + 1) (cnt + 1) e2 m1 (evalRevOpsFwd θ prog.ops x) (by omega) hwf1 hT2
          (by simp [e2, envLookup, envSet]) hx1 hθ1
      let fm := Nat.max fbody fw
      have hbody' := (rvsdg_evalStmt_fuel_mono cp fbody fm (Nat.le_max_left _ _)).1 _ _ _ _ _ _ hbody
      have hw' := (rvsdg_evalStmt_fuel_mono cp fw fm (Nat.le_max_right _ _)).2 _ _ _ _ _ _ _ _ hw
      refine ⟨fm + 1, cc ||| cbody ||| cw ||| loopCov cnt, eEnd, mEnd, ?_, hwfEnd, htEnd, ?_,
        hinEnd.trans hin1, hscEnd.trans hsc1, houtEnd.trans hout1, hxEnd⟩
      · simp only [evalWhile, hcond, scalarOf, show (1 : BitVec 128) ≠ 0 by decide, ↓reduceIte, hbody', hw']
      · intro k hkt hkq
        have hne : ("__ad_t" == k) = false := by
          cases hb : ("__ad_t" == k) with
          | false => rfl
          | true => exact absurd (by simpa [beq_iff_eq] using hb : "__ad_t" = k).symm hkt
        exact (henvEnd k hkt hkq).trans (by simp only [e2, envLookup, envSet, List.find?_cons, hne]; exact henv1 k hkq)

private theorem ad_evalWhile_bwdLoop (cp : CoreProg) (L : MemoryLayout) (prog : RevAdProg)
    (hprog : checkRevAdProg prog = true) (hfit : adjointLayoutFits L prog = true)
    (θ : List (BitVec 32)) :
    ∀ (t cnt : Nat) (htLt : t < 2147483648) (env : Env) (mem : Mem) (x xBar θBar : List (BitVec 32)),
      mem.WFLayout L →
      envLookup env "__ad_t" = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 t))) →
      readCellsAtOffs mem .state (adLinearOffs 4 prog.nState) = some x →
      readCellsAtOffs mem .input (adLinearOffs 8 prog.nParam) = some θ →
      readCellsAtOffs mem .scratch (adLinearOffs 0 prog.nState) = some xBar →
      readCellsAtOffs mem .scratch (adLinearOffs (4 * prog.nState) prog.nParam) = some θBar →
      let res := evalRevRolloutBwdJoint prog.ops θ t x xBar θBar
      ∃ f c env' m',
        evalWhile cp f .step (stepSlicesOf L) cnt env mem
          (.binop .i32 .gt (.var "__ad_t") (.lit .i32 0))
          (.seq (seqStmts (prog.ops.reverse.map (lowerRevOpBwdJointStmt L prog.nState)))
                (.assign "__ad_t" (.binop .i32 .sub (.var "__ad_t") (.lit .i32 1)))) =
          some (env', m', c, .normal) ∧
        m'.WFLayout L ∧
        (∀ k, k ≠ "__ad_t" → k ≠ "__ad_q" → envLookup env' k = envLookup env k) ∧
        m'.input = mem.input ∧ m'.output = mem.output ∧
        readCellsAtOffs m' .state (adLinearOffs 4 prog.nState) = some res.1 ∧
        readCellsAtOffs m' .scratch (adLinearOffs 0 prog.nState) = some res.2.1 ∧
        readCellsAtOffs m' .scratch (adLinearOffs (4 * prog.nState) prog.nParam) = some res.2.2 := by
  have hops : prog.ops.all (checkRevAdOp prog.nState prog.nParam) = true := by
    simp only [checkRevAdProg, Bool.and_eq_true] at hprog; exact hprog.1.1.2
  intro t
  induction t with
  | zero =>
      intro cnt _ env mem x xBar θBar hwf htlu hx _ hxb hθb
      have hcond : ∃ cc, evalExpr .step (stepSlicesOf L) env mem (.binop .i32 .gt (.var "__ad_t") (.lit .i32 0)) =
          some (.scalar 0, cc) :=
        ⟨_, by simp only [evalExpr, htlu, Option.map_some, ad_val_ofTy_i32, scalarOf,
          ad_evalBinop_i32_gt0 0 (by decide), Nat.lt_irrefl, ↓reduceIte]; rfl⟩
      obtain ⟨cc, hcond⟩ := hcond
      exact ⟨1, _, env, mem, by simp only [evalWhile, hcond, scalarOf, ↓reduceIte]; rfl,
        hwf, fun _ _ _ => rfl, rfl, rfl, hx, hxb, hθb⟩
  | succ k ih =>
      intro cnt htLt env mem x xBar θBar hwf htlu hx hθ hxb hθb
      dsimp only [evalRevRolloutBwdJoint]
      have hcond : ∃ cc, evalExpr .step (stepSlicesOf L) env mem (.binop .i32 .gt (.var "__ad_t") (.lit .i32 0)) =
          some (.scalar 1, cc) :=
        ⟨_, by simp only [evalExpr, htlu, Option.map_some, ad_val_ofTy_i32, scalarOf,
          ad_evalBinop_i32_gt0 (k + 1) htLt, Nat.zero_lt_succ, ↓reduceIte]; rfl⟩
      obtain ⟨cc, hcond⟩ := hcond
      have hbwd := ad_evalStmt_bwdTick cp L prog hfit prog.ops hops env mem x θ xBar θBar hwf hx hθ hxb hθb
      rcases hstep : evalRevOpsBwdJoint θ prog.ops x xBar θBar with ⟨x1, xb1, θb1⟩
      rw [hstep] at hbwd; dsimp only at hbwd ⊢
      obtain ⟨f1, c1, e1, m1, h1, hwf1, henv1, hin1, hout1, hx1, hxb1, hθb1⟩ := hbwd
      have ht1 : envLookup e1 "__ad_t" = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 (k + 1)))) :=
        (henv1 "__ad_t" (by decide)).trans htlu
      have hdec := ad_evalBinop_i32_sub1 (k + 1) (Nat.zero_lt_succ k) htLt
      simp only [Nat.add_sub_cancel] at hdec
      let e2 := envSet e1 "__ad_t" (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 k)))
      have hAssign : ∃ c2, evalStmt cp 1 .step (stepSlicesOf L) e1 m1
          (.assign "__ad_t" (.binop .i32 .sub (.var "__ad_t") (.lit .i32 1))) = some (e2, m1, c2, .normal) :=
        ⟨_, by simp only [evalStmt, evalExpr, ht1, Option.map_some, ad_val_ofTy_i32, scalarOf, hdec, e2]; rfl⟩
      obtain ⟨c2, h2⟩ := hAssign
      obtain ⟨fbody, cbody, hbody⟩ :=
        ad_evalStmt_seq_combine cp .step (stepSlicesOf L) env e1 e2 mem m1 m1 f1 1 c1 c2 _ _ .normal h1 h2
      have hθ1 : readCellsAtOffs m1 .input (adLinearOffs 8 prog.nParam) = some θ := by
        rw [readCellsAtOffs_other_seg mem m1 .input _ hin1, hθ]
      obtain ⟨fw, cw, eEnd, mEnd, hw, hwfEnd, henvEnd, hinEnd, houtEnd, hxEnd, hxbEnd, hθbEnd⟩ :=
        ih (cnt + 1) (by omega) e2 m1 x1 xb1 θb1 hwf1 (by simp [e2, envLookup, envSet]) hx1 hθ1 hxb1 hθb1
      let fm := Nat.max fbody fw
      have hbody' := (rvsdg_evalStmt_fuel_mono cp fbody fm (Nat.le_max_left _ _)).1 _ _ _ _ _ _ hbody
      have hw' := (rvsdg_evalStmt_fuel_mono cp fw fm (Nat.le_max_right _ _)).2 _ _ _ _ _ _ _ _ hw
      refine ⟨fm + 1, cc ||| cbody ||| cw ||| loopCov cnt, eEnd, mEnd, ?_, hwfEnd, ?_,
        hinEnd.trans hin1, houtEnd.trans hout1, hxEnd, hxbEnd, hθbEnd⟩
      · simp only [evalWhile, hcond, scalarOf, show (1 : BitVec 128) ≠ 0 by decide, ↓reduceIte, hbody', hw']
      · intro v hvt hvq
        have hne : ("__ad_t" == v) = false := by
          cases hb : ("__ad_t" == v) with
          | false => rfl
          | true => exact absurd (by simpa [beq_iff_eq] using hb : "__ad_t" = v).symm hvt
        exact (henvEnd v hvt hvq).trans (by simp only [e2, envLookup, envSet, List.find?_cons, hne]; exact henv1 v hvq)

private theorem ad_evalStmt_writeRange (cp : CoreProg) (L : MemoryLayout) (seg : Segment)
    (hseg : seg = .scratch ∨ seg = .output) (baseOff : Nat) (n : Nat)
    (hbounds : baseOff + 4 * n ≤ segSizeOf L seg ∧ segSizeOf L seg < 4294967296)
    (stmtOf : Nat → CoreStmt) (vals : List (BitVec 32)) (hvals : vals.length = n)
    (hStep : ∀ (i : Nat) (hi : i < n) (env : Env) (m : Mem),
      m.WFLayout L →
      (∀ s, s ≠ seg → getSeg m s = getSeg m s) →
      (∀ j, j < i → declReadI32 m seg (baseOff + 4 * j) = some (BitVec.ofNat 128 (vals.getD j 0).toNat)) →
      ∃ f c m',
        evalStmt cp f .step (stepSlicesOf L) env m (stmtOf i) = some (env, m', c, .normal) ∧
        m'.WFLayout L ∧
        (∀ s, s ≠ seg → getSeg m' s = getSeg m s) ∧
        (∀ offR, (baseOff + 4 * i) + 4 ≤ offR ∨ offR + 4 ≤ baseOff + 4 * i →
          declReadI32 m' seg offR = declReadI32 m seg offR) ∧
        declReadI32 m' seg (baseOff + 4 * i) = some (BitVec.ofNat 128 (vals.getD i 0).toNat)) :
    ∀ (k : Nat) (hk : k ≤ n) (env : Env) (mem : Mem),
      mem.WFLayout L →
      ∃ f c m',
        evalStmt cp f .step (stepSlicesOf L) env mem (seqStmts ((List.range k).map stmtOf)) =
          some (env, m', c, .normal) ∧
        m'.WFLayout L ∧
        (∀ s, s ≠ seg → getSeg m' s = getSeg mem s) ∧
        (∀ offR, baseOff + 4 * k ≤ offR ∨ offR + 4 ≤ baseOff →
          declReadI32 m' seg offR = declReadI32 mem seg offR) ∧
        (∀ j, j < k → declReadI32 m' seg (baseOff + 4 * j) = some (BitVec.ofNat 128 (vals.getD j 0).toNat)) := by
  intro k
  induction k with
  | zero =>
      intro _ env mem hwf
      exact ⟨1, 0, mem, rfl, hwf, fun _ _ => rfl, fun _ _ => rfl, fun j hj => by omega⟩
  | succ m ih =>
      intro hle env mem hwf
      obtain ⟨f1, c1, m1, h1, hwf1, hoth1, hout1, hin1⟩ := ih (by omega) env mem hwf
      obtain ⟨f2, c2, m2, h2, hwf2, hoth2, hdisj2, hset2⟩ := hStep m (by omega) env m1 hwf1 (fun _ _ => rfl) hin1
      rw [List.range_succ, List.map_append, List.map_cons, List.map_nil]
      obtain ⟨fall, call, hall⟩ :=
        ad_evalStmt_seqStmts_append cp .step (stepSlicesOf L) ((List.range m).map stmtOf) [stmtOf m]
          env env env mem m1 m2 f1 f2 c1 c2 .normal h1 (by simpa [seqStmts] using h2)
      refine ⟨fall, call, m2, hall, hwf2, fun s hs => (hoth2 s hs).trans (hoth1 s hs), ?_, ?_⟩
      · intro offR hdisj
        rw [hdisj2 offR (by omega), hout1 offR (by omega)]
      · intro j hj
        by_cases hjm : j = m
        · subst hjm; exact hset2
        · rw [hdisj2 (baseOff + 4 * j) (by omega)]; exact hin1 j (by omega)

private theorem readCellsAtOffs_of_pointwise (mem : Mem) (seg : Segment) (base : Nat)
    (vals : List (BitVec 32)) :
    ∀ (i n : Nat), i + n = vals.length →
      (∀ j, i ≤ j → j < vals.length →
        declReadI32 mem seg (base + 4 * j) = some (BitVec.ofNat 128 (vals.getD j 0).toNat)) →
      readCellsAtOffs mem seg (adFieldByteOffs base i n) = some (vals.drop i) := by
  intro i n
  induction n generalizing i with
  | zero =>
      intro hlen _
      have hi : i = vals.length := by omega
      subst hi; simp [adFieldByteOffs, readCellsAtOffs]
  | succ r ih =>
      intro hlen hpt
      have hiLt : i < vals.length := by omega
      have hri := hpt i (Nat.le_refl i) hiLt
      have htail := ih (i + 1) (by omega) (fun j hj1 hj2 => hpt j (by omega) hj2)
      simp only [adFieldByteOffs, readCellsAtOffs, hri, htail]
      have hbv : BitVec.ofNat 32 (BitVec.ofNat 128 (vals.getD i 0).toNat).toNat = vals.getD i 0 := by
        apply BitVec.eq_of_toNat_eq
        simp only [BitVec.toNat_ofNat]
        have hlt : (vals.getD i 0).toNat < 2 ^ 32 := (vals.getD i 0).isLt
        rw [Nat.mod_eq_of_lt (by omega : (vals.getD i 0).toNat < 2 ^ 128), Nat.mod_eq_of_lt hlt]
      rw [hbv]
      have hdrop : vals.drop i = vals.getD i 0 :: vals.drop (i + 1) := by
        rw [List.drop_eq_getElem_cons hiLt, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hiLt]
        rfl
      rw [hdrop]

private theorem ad_evalWhile_lossLoop (cp : CoreProg) (L : MemoryLayout) (prog : RevAdProg)
    (hprog : checkRevAdProg prog = true) (hfit : adjointLayoutFits L prog = true)
    (mem : Mem) (hwf : mem.WFLayout L) (xT yBar : List (BitVec 32))
    (hxT : readCellsAtOffs mem .state (adLinearOffs 4 prog.nState) = some xT)
    (hyB : readCellsAtOffs mem .scratch (adLinearOffs 0 prog.nState) = some yBar) :
    ∀ (rem i cnt : Nat) (env : Env) (acc : BitVec 128),
      i + rem = prog.nState →
      acc.toNat < 4294967296 →
      envLookup env "__ad_i" = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 i))) →
      envLookup env "__ad_loss" = some (.scalar acc) →
      ∃ f c env' lossV,
        evalWhile cp f .step (stepSlicesOf L) cnt env mem
          (.binop .i32 .lt (.var "__ad_i") (.lit .i32 (BitVec.ofNat 128 prog.nState)))
          (.seq (wrapMul32Stmt "__ad_prod"
                  (.loadE .scratch (.binop .i32 .mul (.var "__ad_i") (.lit .i32 4)) .i32)
                  (.loadE .state (.binop .i32 .add (.lit .i32 4) (.binop .i32 .mul (.var "__ad_i") (.lit .i32 4))) .i32))
            (.seq (.assign "__ad_loss" (wrapAdd32Expr (.var "__ad_loss") (.var "__ad_prod")))
                  (.assign "__ad_i" (.binop .i32 .add (.var "__ad_i") (.lit .i32 1))))) =
          some (env', mem, c, .normal) ∧
        envLookup env' "__ad_loss" = some (.scalar lossV) ∧
        lossV.toNat < 4294967296 ∧
        BitVec.ofNat 32 lossV.toNat = BitVec.ofNat 32 acc.toNat + dotBv32 (yBar.drop i) (xT.drop i) ∧
        (∀ k, k ≠ "__ad_i" → k ≠ "__ad_loss" → k ≠ "__ad_prod" →
          k ≠ "__wm_a" → k ≠ "__wm_b" → k ≠ "__wm_alo" → k ≠ "__wm_ahi" →
          k ≠ "__wm_blo" → k ≠ "__wm_bhi" → k ≠ "__wm_p0" → k ≠ "__wm_c1" → k ≠ "__wm_c2" →
          k ≠ "__wm_cm" → k ≠ "__wm_hi" → envLookup env' k = envLookup env k) := by
  have hnLe : prog.nState ≤ 256 := by
    simp only [checkRevAdProg, Bool.and_eq_true, decide_eq_true_eq] at hprog; exact hprog.1.1.1.2.1
  have hxLen : xT.length = prog.nState := by
    rw [readCellsAtOffs_length mem .state _ xT hxT, adLinearOffs_length]
  have hyLen : yBar.length = prog.nState := by
    rw [readCellsAtOffs_length mem .scratch _ yBar hyB, adLinearOffs_length]
  intro rem
  induction rem with
  | zero =>
      intro i cnt env acc hsum haccLt hilu hllu
      have hiN : i = prog.nState := by omega
      subst hiN
      have hcond : ∃ cc, evalExpr .step (stepSlicesOf L) env mem
          (.binop .i32 .lt (.var "__ad_i") (.lit .i32 (BitVec.ofNat 128 prog.nState))) =
          some (.scalar 0, cc) :=
        ⟨_, by simp only [evalExpr, hilu, Option.map_some, ad_val_ofTy_i32, scalarOf,
          ad_evalBinop_i32_lt prog.nState prog.nState (by omega) (by omega), Nat.lt_irrefl, ↓reduceIte]; rfl⟩
      obtain ⟨cc, hcond⟩ := hcond
      refine ⟨1, _, env, acc, by simp only [evalWhile, hcond, scalarOf, ↓reduceIte]; rfl,
        hllu, haccLt, ?_, fun _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ => rfl⟩
      rw [List.drop_of_length_le (by omega), dotBv32, bv32_add_zero]
  | succ r ih =>
      intro i cnt env acc hsum haccLt hilu hllu
      have hiLt : i < prog.nState := by omega
      have hcond : ∃ cc, evalExpr .step (stepSlicesOf L) env mem
          (.binop .i32 .lt (.var "__ad_i") (.lit .i32 (BitVec.ofNat 128 prog.nState))) =
          some (.scalar 1, cc) :=
        ⟨_, by simp only [evalExpr, hilu, Option.map_some, ad_val_ofTy_i32, scalarOf,
          ad_evalBinop_i32_lt i prog.nState (by omega) (by omega), hiLt, ↓reduceIte]; rfl⟩
      obtain ⟨cc, hcond⟩ := hcond
      have hmul4 := ad_evalBinop_i32_mul4 i (by omega)
      have hscOffToNat : (Val.maskToWidth 32 (BitVec.ofNat 128 (4 * i))).toNat = 4 * i := by
        simp only [Val.maskToWidth, BitVec.toNat_ofNat]
        rw [Nat.mod_eq_of_lt (by omega : 4 * i < 2 ^ 128), Nat.mod_eq_of_lt (by omega : 4 * i < 2 ^ 32),
            Nat.mod_eq_of_lt (by omega : 4 * i < 2 ^ 128)]
      have hadd4 : (evalBinop .i32 .add (Val.maskToWidth 32 4)
          (Val.maskToWidth 32 (BitVec.ofNat 128 (4 * i)))).1 =
          Val.maskToWidth 32 (BitVec.ofNat 128 (4 + 4 * i)) := by
        simpa using evalBinop_add_nonneg_exact 4 (4 * i) (by omega)
      have hstOffToNat : (Val.maskToWidth 32 (BitVec.ofNat 128 (4 + 4 * i))).toNat = 4 + 4 * i := by
        simp only [Val.maskToWidth, BitVec.toNat_ofNat]
        rw [Nat.mod_eq_of_lt (by omega : 4 + 4 * i < 2 ^ 128), Nat.mod_eq_of_lt (by omega : 4 + 4 * i < 2 ^ 32),
            Nat.mod_eq_of_lt (by omega : 4 + 4 * i < 2 ^ 128)]
      obtain ⟨vy, hvyR, hvyEq⟩ := readCellsAtOffs_getD mem .scratch _ yBar hyB i (by rw [adLinearOffs_length]; exact hiLt)
      rw [adLinearOffs_getD 0 prog.nState i hiLt, Nat.zero_add] at hvyR
      obtain ⟨vx, hvxR, hvxEq⟩ := readCellsAtOffs_getD mem .state _ xT hxT i (by rw [adLinearOffs_length]; exact hiLt)
      rw [adLinearOffs_getD 4 prog.nState i hiLt] at hvxR
      have hvyLt := declReadI32_toNat_lt mem .scratch _ vy hvyR
      have hvxLt := declReadI32_toNat_lt mem .state _ vx hvxR
      have haIdx : ∃ c, evalExpr .step (stepSlicesOf L) env mem
          (.binop .i32 .mul (.var "__ad_i") (.lit .i32 4)) =
          some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 (4 * i))), c) :=
        ⟨_, by simp only [evalExpr, hilu, Option.map_some, ad_val_ofTy_i32, scalarOf, hmul4]; rfl⟩
      obtain ⟨cai, hai⟩ := haIdx
      have haE := ad_evalExpr_loadI32_expr L env mem hwf .scratch _ _ vy cai hai (by rwa [hscOffToNat])
      have hiE1 : envLookup (envSet env "__wm_a" (.scalar vy)) "__ad_i" =
          some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 i))) := by
        simp only [envLookup, envSet, List.find?_cons, show ("__wm_a" == "__ad_i") = false by decide]; exact hilu
      have hbIdx : ∃ c, evalExpr .step (stepSlicesOf L) (envSet env "__wm_a" (.scalar vy)) mem
          (.binop .i32 .add (.lit .i32 4) (.binop .i32 .mul (.var "__ad_i") (.lit .i32 4))) =
          some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 (4 + 4 * i))), c) :=
        ⟨_, by simp only [evalExpr, hiE1, Option.map_some, ad_val_ofTy_i32, scalarOf, hmul4, hadd4]; rfl⟩
      obtain ⟨cbi, hbi⟩ := hbIdx
      have hbE := ad_evalExpr_loadI32_expr L (envSet env "__wm_a" (.scalar vy)) mem hwf .state _ _ vx cbi hbi (by rwa [hstOffToNat])
      obtain ⟨fmul, cmul, e1, vprod, hmulS, hprodLu, hvprodLt, hvprodEq, henv1⟩ :=
        ad_evalStmt_wrapMul32 cp L env mem "__ad_prod" _ _ vy vx cai cbi hvyLt hvxLt haE hbE
          (by repeat (first | constructor | decide))
      have hl1 : envLookup e1 "__ad_loss" = some (.scalar acc) :=
        (henv1 "__ad_loss" (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
          (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)).trans hllu
      have hi1 : envLookup e1 "__ad_i" = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 i))) :=
        (henv1 "__ad_i" (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
          (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)).trans hilu
      let acc' := declWrapAdd32 acc vprod
      obtain ⟨cadd, haddE⟩ := ad_evalExpr_wrapAdd32 L e1 mem (.var "__ad_loss") (.var "__ad_prod") acc vprod 0 0
        (by simp [evalExpr, hl1]) (by simp [evalExpr, hprodLu])
      let e2 := envSet e1 "__ad_loss" (.scalar acc')
      have hS2 : evalStmt cp 1 .step (stepSlicesOf L) e1 mem
          (.assign "__ad_loss" (wrapAdd32Expr (.var "__ad_loss") (.var "__ad_prod"))) = some (e2, mem, cadd, .normal) := by
        simp only [evalStmt, haddE, e2, acc']
      have hi2 : envLookup e2 "__ad_i" = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 i))) := by
        simp only [e2, envLookup, envSet, List.find?_cons, show ("__ad_loss" == "__ad_i") = false by decide]; exact hi1
      have hincI : (evalBinop .i32 .add (Val.maskToWidth 32 (BitVec.ofNat 128 i)) (Val.maskToWidth 32 1)).1 =
          Val.maskToWidth 32 (BitVec.ofNat 128 (i + 1)) := by
        simpa using evalBinop_add_nonneg_exact i 1 (by omega)
      let e3 := envSet e2 "__ad_i" (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 (i + 1))))
      have hS3 : ∃ c3, evalStmt cp 1 .step (stepSlicesOf L) e2 mem
          (.assign "__ad_i" (.binop .i32 .add (.var "__ad_i") (.lit .i32 1))) = some (e3, mem, c3, .normal) :=
        ⟨_, by simp only [evalStmt, evalExpr, hi2, Option.map_some, ad_val_ofTy_i32, scalarOf, hincI, e3]; rfl⟩
      obtain ⟨c3, h3⟩ := hS3
      obtain ⟨f23, c23, h23⟩ := ad_evalStmt_seq_combine cp .step (stepSlicesOf L) e1 e2 e3 mem mem mem 1 1 cadd c3 _ _ .normal hS2 h3
      obtain ⟨fbody, cbody, hbody⟩ := ad_evalStmt_seq_combine cp .step (stepSlicesOf L) env e1 e3 mem mem mem fmul f23 cmul c23 _ _ .normal hmulS h23
      have hacc'Lt : acc'.toNat < 4294967296 := by rw [declWrapAdd32_toNat acc vprod haccLt hvprodLt]; omega
      have hl3 : envLookup e3 "__ad_loss" = some (.scalar acc') := by
        simp [e3, e2, envLookup, envSet]
      obtain ⟨fw, cw, eEnd, lossV, hw, hlossEnd, hlossLt, hlossEq, henvEnd⟩ :=
        ih (i + 1) (cnt + 1) e3 acc' (by omega) hacc'Lt (by simp [e3, envLookup, envSet]) hl3
      let fm := Nat.max fbody fw
      have hbody' := (rvsdg_evalStmt_fuel_mono cp fbody fm (Nat.le_max_left _ _)).1 _ _ _ _ _ _ hbody
      have hw' := (rvsdg_evalStmt_fuel_mono cp fw fm (Nat.le_max_right _ _)).2 _ _ _ _ _ _ _ _ hw
      refine ⟨fm + 1, cc ||| cbody ||| cw ||| loopCov cnt, eEnd, lossV, ?_, hlossEnd, hlossLt, ?_, ?_⟩
      · simp only [evalWhile, hcond, scalarOf, show (1 : BitVec 128) ≠ 0 by decide, ↓reduceIte, hbody', hw']
      · rw [hlossEq, bv32_ofNat_declWrapAdd32 acc vprod haccLt hvprodLt, hvprodEq, ← hvyEq, ← hvxEq]
        have hdY : yBar.drop i = yBar.getD i 0 :: yBar.drop (i + 1) := by
          rw [List.drop_eq_getElem_cons (by omega), List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by omega)]; rfl
        have hdX : xT.drop i = xT.getD i 0 :: xT.drop (i + 1) := by
          rw [List.drop_eq_getElem_cons (by omega), List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by omega)]; rfl
        rw [hdY, hdX, dotBv32, BitVec.add_assoc]
      · intro k hki hkl hkp h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11
        have hnei : ("__ad_i" == k) = false := by
          cases hb : ("__ad_i" == k) with
          | false => rfl
          | true => exact absurd (by simpa [beq_iff_eq] using hb : "__ad_i" = k).symm hki
        have hnel : ("__ad_loss" == k) = false := by
          cases hb : ("__ad_loss" == k) with
          | false => rfl
          | true => exact absurd (by simpa [beq_iff_eq] using hb : "__ad_loss" = k).symm hkl
        exact (henvEnd k hki hkl hkp h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11).trans
          (by simp only [e3, e2, envLookup, envSet, List.find?_cons, hnei, hnel]; exact henv1 k hkp h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11)

/-- **Seam B Theorem (`lowerReversibleAdjoint_matches_evalDeclReverseAD`)**:
    For EVERY valid `prog : RevAdProg`, EVERY fitting `MemoryLayout` `L`, EVERY horizon `T < 2^31`,
    EVERY well-formed memory `mem` holding initial state `x0` in `state[4 .. 4 + 4*nState)`,
    parameters `θ` in `input[8 .. 8 + 4*nParam)`, horizon `T` in `input[0..4)`, and either default
    `prog.lossWeights` (`input[4..8) == 0`) or custom cotangent `yBar` (`input[4..8) != 0`):
    executing the actual lowered `CoreProg` (`step_adjoint` via `CoreAST.evalStep`)
    1. returns the EXACT discrete scalar loss `dotBv32 yBar xT`,
    2. reconstructs `state[4 .. 4 + 4*nState)` BIT-FOR-BIT to `x0` (`x0_rec = x0`),
    3. writes `loss` to `output[0..4)`, exact parameter gradient `θBar` to `output[4 .. 4 + 4*nParam)`,
       and exact state adjoint `xBar0` to `output[4 + 4*nParam .. 4 + 4*(nParam + nState))`,
       matching `evalDeclReverseAD prog T x0 θ yBar` BIT-FOR-BIT! -/
theorem lowerReversibleAdjoint_matches_evalDeclReverseAD
    (L : MemoryLayout) (prog : RevAdProg)
    (hprog : checkRevAdProg prog = true)
    (hfit : adjointLayoutFits L prog = true)
    (T : Nat) (hT : T < 2147483648)
    (mem : Mem) (hwf : mem.WFLayout L)
    (x0 θ yBar : List (BitVec 32))
    (hx0 : readCellsAtOffs mem .state (adLinearOffs 4 prog.nState) = some x0)
    (hθ  : readCellsAtOffs mem .input (adLinearOffs 8 prog.nParam) = some θ)
    (hTin : declReadI32 mem .input 0 = some (Val.maskToWidth 32 (BitVec.ofNat 128 T)))
    (hyBar :
      (declReadI32 mem .input 4 = some 0 ∧
        yBar = (List.range prog.nState).map (fun i => BitVec.ofInt 32 (prog.lossWeights.getD i 1))) ∨
      (∃ flg, declReadI32 mem .input 4 = some flg ∧ flg ≠ 0 ∧
        readCellsAtOffs mem .input (adLinearOffs (8 + 4 * prog.nParam) prog.nState) = some yBar)) :
    let cp := lowerRevAdCoreProg L prog
    let xT := evalRevRolloutFwd prog.ops θ T x0
    let loss := dotBv32 yBar xT
    let (x0_rec, xBar0, θBar) := evalDeclReverseAD prog T x0 θ yBar
    ∃ fuel m' cov,
      evalStep cp "step_adjoint" mem fuel = some (m', cov, .scalar (BitVec.ofNat 128 loss.toNat)) ∧
      m'.WFLayout L ∧
      readCellsAtOffs m' .state (adLinearOffs 4 prog.nState) = some x0_rec ∧
      x0_rec = x0 ∧
      declReadI32 m' .output 0 = some (BitVec.ofNat 128 loss.toNat) ∧
      readCellsAtOffs m' .output (adLinearOffs 4 prog.nParam) = some θBar ∧
      readCellsAtOffs m' .output (adLinearOffs (4 + 4 * prog.nParam) prog.nState) = some xBar0 := by
  have hfit0 := hfit
  simp only [adjointLayoutFits, Bool.and_eq_true, decide_eq_true_eq] at hfit0
  have hLval : L.valid = true := hfit0.1.1.1.1
  have hstSz : 4 + 4 * prog.nState ≤ L.stateBytes := hfit0.1.1.1.2
  have hinSz : 8 + 4 * prog.nParam + 4 * prog.nState ≤ L.inputBytes := hfit0.1.1.2
  have houtSz : 4 + 4 * prog.nParam + 4 * prog.nState ≤ L.outputBytes := hfit0.1.2
  have hscSz : 4 * (prog.nState + prog.nParam) ≤ L.scratchBytes := hfit0.2
  have hU32 : L.stateBytes < 4294967296 ∧ L.inputBytes < 4294967296 ∧
      L.outputBytes < 4294967296 ∧ L.scratchBytes < 4294967296 := by
    unfold MemoryLayout.valid MemoryLayout.totalBytes at hLval
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hLval; omega
  have hx0Len : x0.length = prog.nState := by
    rw [readCellsAtOffs_length mem .state _ x0 hx0, adLinearOffs_length]
  have hyBarLen : yBar.length = prog.nState := by
    rcases hyBar with ⟨_, rfl⟩ | ⟨_, _, _, hyR⟩
    · simp
    · rw [readCellsAtOffs_length mem .input _ yBar hyR, adLinearOffs_length]
  let cp := lowerRevAdCoreProg L prog
  let fn := lowerRevAdStepFn L prog
  let env0 := envInit fn []
  -- Step 1: assign __ad_T, __ad_custom_y, __ad_t
  have hTload := ad_evalExpr_loadI32_const L env0 mem hwf .input 0 _ (by decide) hTin
  let e1 := envSet env0 "__ad_T" (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 T)))
  have hS1 : evalStmt cp 1 .step (stepSlicesOf L) env0 mem
      (.assign "__ad_T" (.loadE .input (.lit .i32 0) .i32)) = some (e1, mem, 0, .normal) := by
    simp only [evalStmt, e1]; rw [show (0 : BitVec 128) = BitVec.ofNat 128 0 from rfl, hTload]
  have hflgEx : ∃ flg, declReadI32 mem .input 4 = some flg := by
    rcases hyBar with ⟨h0, _⟩ | ⟨flg, hfl, _, _⟩
    · exact ⟨0, h0⟩
    · exact ⟨flg, hfl⟩
  obtain ⟨flg, hflgR⟩ := hflgEx
  have hflgLoad := ad_evalExpr_loadI32_const L e1 mem hwf .input 4 flg (by decide) hflgR
  let e2 := envSet e1 "__ad_custom_y" (.scalar flg)
  have hS2 : evalStmt cp 1 .step (stepSlicesOf L) e1 mem
      (.assign "__ad_custom_y" (.loadE .input (.lit .i32 4) .i32)) = some (e2, mem, 0, .normal) := by
    simp only [evalStmt, e2]; rw [show (4 : BitVec 128) = BitVec.ofNat 128 4 from rfl, hflgLoad]
  let e3 := envSet e2 "__ad_t" (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 0)))
  have hS3 : evalStmt cp 1 .step (stepSlicesOf L) e2 mem
      (.assign "__ad_t" (.lit .i32 0)) = some (e3, mem, 0, .normal) := by
    simp [evalStmt, evalExpr, Val.ofTy, Ty.scalarWidth, e3]
  -- Step 2: forward while loop (T ticks)
  have hT3 : envLookup e3 "__ad_T" = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 T))) := by
    simp [e3, e2, e1, envLookup, envSet]
  have hcy3 : envLookup e3 "__ad_custom_y" = some (.scalar flg) := by
    simp [e3, e2, envLookup, envSet]
  obtain ⟨ffwd, cfwd, e4, m4, hS4, hwf4, ht4, henv4, hin4, _, _, hx4⟩ :=
    ad_evalWhile_fwdLoop cp L prog hprog hfit T hT θ T 0 0 e3 mem x0 (by omega) hwf hT3
      (by simp [e3, envLookup, envSet]) hx0 hθ
  have hS4' : evalStmt cp (ffwd + 1) .step (stepSlicesOf L) e3 mem
      (.whileStmt (.binop .i32 .lt (.var "__ad_t") (.var "__ad_T"))
        (.seq (seqStmts (prog.ops.map (lowerRevOpFwdStmt L)))
              (.assign "__ad_t" (.binop .i32 .add (.var "__ad_t") (.lit .i32 1))))) =
      some (e4, m4, cfwd, .normal) := by
    simp only [evalStmt, hS4]
  have hcy4 : envLookup e4 "__ad_custom_y" = some (.scalar flg) :=
    (henv4 "__ad_custom_y" (by decide) (by decide)).trans hcy3
  -- Step 3: initXBarStmts (writes yBar into scratch[0 .. 4*nState))
  let initXBarStmts := (List.range prog.nState).map fun i =>
    let w := prog.lossWeights.getD i 1
    let wBv := Val.maskToWidth 32 (BitVec.ofInt 128 w)
    let scOff := CoreExpr.lit .i32 (BitVec.ofNat 128 (4 * i))
    let inOff := CoreExpr.lit .i32 (BitVec.ofNat 128 (8 + 4 * prog.nParam + 4 * i))
    CoreStmt.ifStmt (.binop .i32 .ne (.var "__ad_custom_y") (.lit .i32 0))
      (.store (scratchSliceOf L) scOff .i32 (.loadE .input inOff .i32))
      (.store (scratchSliceOf L) scOff .i32 (.lit .i32 wBv))
  have hInitXStep : ∀ (i : Nat) (hi : i < prog.nState) (env : Env) (m : Mem),
      m.WFLayout L → (∀ s, s ≠ .scratch → getSeg m s = getSeg m s) →
      (∀ j, j < i → declReadI32 m .scratch (0 + 4 * j) = some (BitVec.ofNat 128 (yBar.getD j 0).toNat)) →
      m.input = mem.input → envLookup env "__ad_custom_y" = some (.scalar flg) →
      ∃ f c m',
        evalStmt cp f .step (stepSlicesOf L) env m
          (let w := prog.lossWeights.getD i 1
           let wBv := Val.maskToWidth 32 (BitVec.ofInt 128 w)
           CoreStmt.ifStmt (.binop .i32 .ne (.var "__ad_custom_y") (.lit .i32 0))
             (.store (scratchSliceOf L) (.lit .i32 (BitVec.ofNat 128 (4 * i))) .i32
               (.loadE .input (.lit .i32 (BitVec.ofNat 128 (8 + 4 * prog.nParam + 4 * i))) .i32))
             (.store (scratchSliceOf L) (.lit .i32 (BitVec.ofNat 128 (4 * i))) .i32 (.lit .i32 wBv))) =
          some (env, m', c, .normal) ∧
        m'.WFLayout L ∧
        (∀ s, s ≠ .scratch → getSeg m' s = getSeg m s) ∧
        (∀ offR, (0 + 4 * i) + 4 ≤ offR ∨ offR + 4 ≤ 0 + 4 * i →
          declReadI32 m' .scratch offR = declReadI32 m .scratch offR) ∧
        declReadI32 m' .scratch (0 + 4 * i) = some (BitVec.ofNat 128 (yBar.getD i 0).toNat) := by
    intro i hi env m hwfM _ _ hmIn hcyE
    have hscWFM : (byteList (getSeg m .scratch)).length = L.scratchBytes := hwfM .scratch
    rcases hyBar with ⟨hflg0, hyDef⟩ | ⟨flg', hflg', hflgNe, hyIn⟩
    · have hfeq : flg = 0 := by rw [hflgR] at hflg0; injection hflg0
      subst hfeq
      have hcond : evalExpr .step (stepSlicesOf L) env m (.binop .i32 .ne (.var "__ad_custom_y") (.lit .i32 0)) =
          some (.scalar 0, 0) := by
        simp only [evalExpr, hcyE, Option.map_some, ad_val_ofTy_i32, scalarOf, evalBinop,
          show Val.toIntOf .i32 0 = Val.toIntOf .i32 (Val.maskToWidth 32 0) by decide, ne_eq, not_true_eq_false, ↓reduceIte]
        rfl
      let w := prog.lossWeights.getD i 1
      let wBv := Val.maskToWidth 32 (BitVec.ofInt 128 w)
      have hwLit : evalExpr .step (stepSlicesOf L) env m (.lit .i32 wBv) = some (.scalar (Val.maskToWidth 32 wBv), 0) := by
        simp [evalExpr, ad_val_ofTy_i32]
      obtain ⟨m', hm'⟩ := declWriteI32_exists m .scratch (4 * i) (Val.maskToWidth 32 wBv) (by omega)
      obtain ⟨cov, hst⟩ := ad_evalStmt_storeI32_const cp L env m m' hwfM .scratch (Or.inr (Or.inl rfl))
        (4 * i) _ _ 0 (by omega) hwLit hm'
      have hreadSame := ad_declReadI32_writeI32_seg_same m m' .scratch (4 * i) (Val.maskToWidth 32 wBv) hm'
      have hyi : Val.maskToWidth 32 (Val.maskToWidth 32 wBv) = BitVec.ofNat 128 (yBar.getD i 0).toNat := by
        subst hyDef
        have hg : ((List.range prog.nState).map (fun j => BitVec.ofInt 32 (prog.lossWeights.getD j 1))).getD i 0 =
            BitVec.ofInt 32 w := by
          rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hi]; rfl
        rw [hg]
        apply BitVec.eq_of_toNat_eq
        simp only [wBv, Val.maskToWidth, BitVec.toNat_ofNat, BitVec.toNat_ofInt]
        have hlt1 : (w % ((2 ^ 128 : Nat) : Int)).toNat % 2 ^ 32 < 2 ^ 32 := Nat.mod_lt _ (by decide)
        rw [Nat.mod_eq_of_lt (by omega : (w % ((2 ^ 128 : Nat) : Int)).toNat % 2 ^ 32 < 2 ^ 128),
            Nat.mod_mod, Nat.mod_eq_of_lt (by omega : (w % ((2 ^ 128 : Nat) : Int)).toNat % 2 ^ 32 < 2 ^ 128),
            Nat.mod_mod, Nat.mod_eq_of_lt (by omega : (w % ((2 ^ 32 : Nat) : Int)).toNat < 2 ^ 128)]
        have hnn : 0 ≤ w % ((2 ^ 128 : Nat) : Int) := Int.emod_nonneg w (by decide)
        have hdvd : (w % ((2 ^ 128 : Nat) : Int)) % ((2 ^ 32 : Nat) : Int) = w % ((2 ^ 32 : Nat) : Int) :=
          Int.emod_emod_of_dvd w (by decide)
        omega
      rw [hyi] at hreadSame
      refine ⟨2, 0 ||| cov, m', ad_evalStmt_if_false cp 1 (stepSlicesOf L) env env m m' _ _ _ 0 cov .normal hcond
          (by simpa [scratchSliceOf, segSizeOf, wBv, w] using hst),
        ad_declWriteI32_preserves_WF L m m' .scratch _ _ hwfM hm',
        fun s hs => ad_declWriteI32_other_seg m m' .scratch s _ _ (Ne.symm hs) hm',
        fun offR hd => ad_declReadI32_writeI32_seg_disj m m' .scratch (4 * i) offR _ hm' (by omega),
        by simpa using hreadSame⟩
    · have hfeq : flg = flg' := by rw [hflgR] at hflg'; injection hflg'
      subst hfeq
      have hflgLt := declReadI32_toNat_lt mem .input 4 flg hflgR
      have hne0 : (evalBinop .i32 .ne flg (Val.maskToWidth 32 0)).1 = 1 := by
        unfold evalBinop
        have hneI : Val.toIntOf .i32 flg ≠ Val.toIntOf .i32 (Val.maskToWidth 32 0) := by
          rw [show Val.toIntOf .i32 (Val.maskToWidth 32 0) = 0 by decide]
          intro h0
          unfold Val.toIntOf Val.toSigned Val.maskToWidth Ty.scalarWidth Ty.isSigned at h0
          simp only [show (32 : Nat) ≠ 0 by decide, ↓reduceIte, BitVec.toNat_ofNat] at h0
          rw [Nat.mod_eq_of_lt hflgLt, Nat.mod_eq_of_lt (by omega : flg.toNat < 2 ^ 128)] at h0
          split at h0
          · have : flg.toNat = 0 := by omega
            exact hflgNe (BitVec.eq_of_toNat_eq (by simpa using this))
          · omega
        simp only [hneI, ne_eq, not_false_eq_true, ↓reduceIte]
      have hcond : ∃ cc, evalExpr .step (stepSlicesOf L) env m (.binop .i32 .ne (.var "__ad_custom_y") (.lit .i32 0)) =
          some (.scalar 1, cc) :=
        ⟨_, by simp only [evalExpr, hcyE, Option.map_some, ad_val_ofTy_i32, scalarOf, hne0]; rfl⟩
      obtain ⟨cc, hcond⟩ := hcond
      have hyInM : readCellsAtOffs m .input (adLinearOffs (8 + 4 * prog.nParam) prog.nState) = some yBar := by
        rw [readCellsAtOffs_other_seg mem m .input _ hmIn, hyIn]
      obtain ⟨vy, hvyR, hvyEq⟩ := readCellsAtOffs_getD m .input _ yBar hyInM i (by rw [adLinearOffs_length]; exact hi)
      rw [adLinearOffs_getD (8 + 4 * prog.nParam) prog.nState i hi] at hvyR
      have hvyLt := declReadI32_toNat_lt m .input _ vy hvyR
      have hloadY := ad_evalExpr_loadI32_const L env m hwfM .input (8 + 4 * prog.nParam + 4 * i) vy (by omega) hvyR
      obtain ⟨m', hm'⟩ := declWriteI32_exists m .scratch (4 * i) vy (by omega)
      obtain ⟨cov, hst⟩ := ad_evalStmt_storeI32_const cp L env m m' hwfM .scratch (Or.inr (Or.inl rfl))
        (4 * i) _ vy 0 (by omega) hloadY hm'
      have hreadSame := ad_declReadI32_writeI32_seg_same m m' .scratch (4 * i) vy hm'
      have hyi : Val.maskToWidth 32 vy = BitVec.ofNat 128 (yBar.getD i 0).toNat := by
        rw [hvyEq]; apply BitVec.eq_of_toNat_eq
        simp only [Val.maskToWidth, BitVec.toNat_ofNat]
      rw [hyi] at hreadSame
      exact ⟨2, cc ||| cov, m', ad_evalStmt_if_true cp 1 (stepSlicesOf L) env env m m' _ _ _ 1 cc cov .normal
          (by decide) hcond (by simpa [scratchSliceOf, segSizeOf] using hst),
        ad_declWriteI32_preserves_WF L m m' .scratch _ _ hwfM hm',
        fun s hs => ad_declWriteI32_other_seg m m' .scratch s _ _ (Ne.symm hs) hm',
        fun offR hd => ad_declReadI32_writeI32_seg_disj m m' .scratch (4 * i) offR _ hm' (by omega),
        by simpa using hreadSame⟩
  -- Run initXBarStmts via induction using hInitXStep
  have hS5Ex : ∃ f5 c5 m5,
      evalStmt cp f5 .step (stepSlicesOf L) e4 m4 (seqStmts initXBarStmts) = some (e4, m5, c5, .normal) ∧
      m5.WFLayout L ∧
      (∀ s, s ≠ .scratch → getSeg m5 s = getSeg m4 s) ∧
      readCellsAtOffs m5 .scratch (adLinearOffs 0 prog.nState) = some yBar := by
    have hloop : ∀ (k : Nat) (hk : k ≤ prog.nState),
        ∃ f c m',
          evalStmt cp f .step (stepSlicesOf L) e4 m4 (seqStmts ((List.range k).map fun i =>
            let w := prog.lossWeights.getD i 1
            let wBv := Val.maskToWidth 32 (BitVec.ofInt 128 w)
            CoreStmt.ifStmt (.binop .i32 .ne (.var "__ad_custom_y") (.lit .i32 0))
              (.store (scratchSliceOf L) (.lit .i32 (BitVec.ofNat 128 (4 * i))) .i32
                (.loadE .input (.lit .i32 (BitVec.ofNat 128 (8 + 4 * prog.nParam + 4 * i))) .i32))
              (.store (scratchSliceOf L) (.lit .i32 (BitVec.ofNat 128 (4 * i))) .i32 (.lit .i32 wBv)))) =
            some (e4, m', c, .normal) ∧
          m'.WFLayout L ∧
          (∀ s, s ≠ .scratch → getSeg m' s = getSeg m4 s) ∧
          (∀ j, j < k → declReadI32 m' .scratch (0 + 4 * j) = some (BitVec.ofNat 128 (yBar.getD j 0).toNat)) := by
      intro k
      induction k with
      | zero => intro _; exact ⟨1, 0, m4, rfl, hwf4, fun _ _ => rfl, fun j hj => by omega⟩
      | succ m ih =>
          intro hle
          obtain ⟨f1, c1, m1, h1, hwf1, hoth1, hin1⟩ := ih (by omega)
          have hm1In : m1.input = mem.input := (hoth1 .input (by decide)).trans hin4
          obtain ⟨f2, c2, m2, h2, hwf2, hoth2, hdisj2, hset2⟩ :=
            hInitXStep m (by omega) e4 m1 hwf1 (fun _ _ => rfl) hin1 hm1In hcy4
          rw [List.range_succ, List.map_append, List.map_cons, List.map_nil]
          obtain ⟨fall, call, hall⟩ :=
            ad_evalStmt_seqStmts_append cp .step (stepSlicesOf L)
              ((List.range m).map fun i =>
                let w := prog.lossWeights.getD i 1
                let wBv := Val.maskToWidth 32 (BitVec.ofInt 128 w)
                CoreStmt.ifStmt (.binop .i32 .ne (.var "__ad_custom_y") (.lit .i32 0))
                  (.store (scratchSliceOf L) (.lit .i32 (BitVec.ofNat 128 (4 * i))) .i32
                    (.loadE .input (.lit .i32 (BitVec.ofNat 128 (8 + 4 * prog.nParam + 4 * i))) .i32))
                  (.store (scratchSliceOf L) (.lit .i32 (BitVec.ofNat 128 (4 * i))) .i32 (.lit .i32 wBv)))
              [let w := prog.lossWeights.getD m 1
               let wBv := Val.maskToWidth 32 (BitVec.ofInt 128 w)
               CoreStmt.ifStmt (.binop .i32 .ne (.var "__ad_custom_y") (.lit .i32 0))
                 (.store (scratchSliceOf L) (.lit .i32 (BitVec.ofNat 128 (4 * m))) .i32
                   (.loadE .input (.lit .i32 (BitVec.ofNat 128 (8 + 4 * prog.nParam + 4 * m))) .i32))
                 (.store (scratchSliceOf L) (.lit .i32 (BitVec.ofNat 128 (4 * m))) .i32 (.lit .i32 wBv))]
              e4 e4 e4 m4 m1 m2 f1 f2 c1 c2 .normal h1 (by simpa [seqStmts] using h2)
          refine ⟨fall, call, m2, hall, hwf2, fun s hs => (hoth2 s hs).trans (hoth1 s hs), ?_⟩
          intro j hj
          by_cases hjm : j = m
          · subst hjm; exact hset2
          · rw [hdisj2 (0 + 4 * j) (by omega)]; exact hin1 j (by omega)
    obtain ⟨f5, c5, m5, h5, hwf5, hoth5, hpt5⟩ := hloop prog.nState (Nat.le_refl _)
    have hrb := readCellsAtOffs_of_pointwise m5 .scratch 0 yBar 0 prog.nState (by omega)
      (fun j _ hj => hpt5 j (by omega))
    simpa [adLinearOffs] using ⟨f5, c5, m5, h5, hwf5, hoth5, hrb⟩
  obtain ⟨f5, c5, m5, hS5, hwf5, hoth5, hyB5⟩ := hS5Ex
  -- Step 4: zeroThetaBarStmts (writes 0s into scratch[4*nState .. 4*(nState + nParam)))
  let zeroThetaBarStmts := (List.range prog.nParam).map fun j =>
    CoreStmt.store (scratchSliceOf L) (.lit .i32 (BitVec.ofNat 128 (4 * (prog.nState + j)))) .i32 (.lit .i32 0)
  obtain ⟨f6, c6, m6, hS6, hwf6, hoth6, hout6, hpt6⟩ :=
    ad_evalStmt_writeRange cp L .scratch (Or.inl rfl) (4 * prog.nState) prog.nParam
      (by simp [segSizeOf]; omega)
      (fun j => .store (scratchSliceOf L) (.lit .i32 (BitVec.ofNat 128 (4 * (prog.nState + j)))) .i32 (.lit .i32 0))
      (List.replicate prog.nParam 0) (by simp)
      (fun j hj env m hwfM _ _ => by
        have hscWFM : (byteList (getSeg m .scratch)).length = L.scratchBytes := hwfM .scratch
        have h0Lit : evalExpr .step (stepSlicesOf L) env m (.lit .i32 0) = some (.scalar (Val.maskToWidth 32 0), 0) := by
          simp [evalExpr, Val.ofTy, Ty.scalarWidth]
        obtain ⟨m', hm'⟩ := declWriteI32_exists m .scratch (4 * (prog.nState + j)) (Val.maskToWidth 32 0) (by omega)
        obtain ⟨cov, hst⟩ := ad_evalStmt_storeI32_const cp L env m m' hwfM .scratch (Or.inr (Or.inl rfl))
          (4 * (prog.nState + j)) _ _ 0 (by omega) h0Lit hm'
        have hsame := ad_declReadI32_writeI32_seg_same m m' .scratch (4 * (prog.nState + j)) (Val.maskToWidth 32 0) hm'
        have hrep0 : (List.replicate prog.nParam (0 : BitVec 32)).getD j 0 = 0 := by
          rw [List.getD_eq_getElem?_getD, List.getElem?_replicate]; simp [hj]
        rw [hrep0]
        refine ⟨1, cov, m', by simpa [scratchSliceOf, segSizeOf] using hst,
          ad_declWriteI32_preserves_WF L m m' .scratch _ _ hwfM hm',
          fun s hs => ad_declWriteI32_other_seg m m' .scratch s _ _ (Ne.symm hs) hm',
          fun offR hd => ad_declReadI32_writeI32_seg_disj m m' .scratch (4 * (prog.nState + j)) offR _ hm' (by omega),
          by rw [show 4 * prog.nState + 4 * j = 4 * (prog.nState + j) by omega]; simpa [Val.maskToWidth] using hsame⟩)
      prog.nParam (Nat.le_refl _) e4 m5 hwf5
  have hθB6 : readCellsAtOffs m6 .scratch (adLinearOffs (4 * prog.nState) prog.nParam) =
      some (List.replicate prog.nParam 0) := by
    have hrb := readCellsAtOffs_of_pointwise m6 .scratch (4 * prog.nState) (List.replicate prog.nParam 0) 0 prog.nParam
      (by simp) (fun j _ hj => by simp at hj; exact hpt6 j hj)
    simpa [adLinearOffs] using hrb
  have hyB6 : readCellsAtOffs m6 .scratch (adLinearOffs 0 prog.nState) = some yBar := by
    have hagree : ∀ o ∈ adLinearOffs 0 prog.nState, declReadI32 m6 .scratch o = declReadI32 m5 .scratch o := by
      intro o ho
      have hb := adLinearOffs_mem_bounds 0 prog.nState o ho
      exact hout6 o (Or.inr (by omega))
    have hEq : ∀ offs, (∀ o ∈ offs, declReadI32 m6 .scratch o = declReadI32 m5 .scratch o) →
        readCellsAtOffs m6 .scratch offs = readCellsAtOffs m5 .scratch offs := by
      intro offs ha
      induction offs with
      | nil => rfl
      | cons o r ih => simp only [readCellsAtOffs, ha o (by simp), ih (fun o' ho' => ha o' (by simp [ho']))]
    rw [hEq _ hagree, hyB5]
  have hx6 : readCellsAtOffs m6 .state (adLinearOffs 4 prog.nState) = some (evalRevRolloutFwd prog.ops θ T x0) := by
    rw [readCellsAtOffs_other_seg m4 m6 .state _ ((hoth6 .state (by decide)).trans (hoth5 .state (by decide))), hx4]
  -- Step 5: lossLoop & store output[0] := __ad_loss
  let e5 := envSet e4 "__ad_loss" (.scalar (Val.maskToWidth 32 0))
  let e6 := envSet e5 "__ad_i" (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 0)))
  have hLInit1 : evalStmt cp 1 .step (stepSlicesOf L) e4 m6 (.assign "__ad_loss" (.lit .i32 0)) = some (e5, m6, 0, .normal) := by
    simp [evalStmt, evalExpr, Val.ofTy, Ty.scalarWidth, e5]
  have hLInit2 : evalStmt cp 1 .step (stepSlicesOf L) e5 m6 (.assign "__ad_i" (.lit .i32 0)) = some (e6, m6, 0, .normal) := by
    simp [evalStmt, evalExpr, Val.ofTy, Ty.scalarWidth, e6]
  obtain ⟨flossW, clossW, e7, lossV, hLossW, hLossLu, hLossLt, hLossEq, henvLoss⟩ :=
    ad_evalWhile_lossLoop cp L prog hprog hfit m6 hwf6 (evalRevRolloutFwd prog.ops θ T x0) yBar hx6 hyB6
      prog.nState 0 0 e6 (Val.maskToWidth 32 0) (by omega) (by decide)
      (by simp [e6, envLookup, envSet]) (by simp [e6, e5, envLookup, envSet])
  have hLossEq' : BitVec.ofNat 32 lossV.toNat = dotBv32 yBar (evalRevRolloutFwd prog.ops θ T x0) := by
    rw [show BitVec.ofNat 32 (Val.maskToWidth 32 0).toNat = 0 by decide, bv32_zero_add,
        List.drop_zero, List.drop_zero] at hLossEq
    exact hLossEq
  have hLossV_eq : lossV = BitVec.ofNat 128 (dotBv32 yBar (evalRevRolloutFwd prog.ops θ T x0)).toNat := by
    apply BitVec.eq_of_toNat_eq
    rw [← hLossEq', BitVec.toNat_ofNat, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hLossLt,
        Nat.mod_eq_of_lt (by omega : lossV.toNat < 2 ^ 128)]
  have hLossW' : evalStmt cp (flossW + 1) .step (stepSlicesOf L) e6 m6
      (.whileStmt (.binop .i32 .lt (.var "__ad_i") (.lit .i32 (BitVec.ofNat 128 prog.nState)))
        (.seq (wrapMul32Stmt "__ad_prod"
                (.loadE .scratch (.binop .i32 .mul (.var "__ad_i") (.lit .i32 4)) .i32)
                (.loadE .state (.binop .i32 .add (.lit .i32 4) (.binop .i32 .mul (.var "__ad_i") (.lit .i32 4))) .i32))
          (.seq (.assign "__ad_loss" (wrapAdd32Expr (.var "__ad_loss") (.var "__ad_prod")))
                (.assign "__ad_i" (.binop .i32 .add (.var "__ad_i") (.lit .i32 1)))))) =
      some (e7, m6, clossW, .normal) := by
    simp only [evalStmt, hLossW]
  obtain ⟨fl23, cl23, hl23⟩ := ad_evalStmt_seq_combine cp .step (stepSlicesOf L) e5 e6 e7 m6 m6 m6 1 (flossW + 1) 0 clossW _ _ .normal hLInit2 hLossW'
  obtain ⟨f7, c7, hS7⟩ := ad_evalStmt_seq_combine cp .step (stepSlicesOf L) e4 e5 e7 m6 m6 m6 1 fl23 0 cl23 _ _ .normal hLInit1 hl23
  -- Store lossV to output[0]
  have houtWF6 : (byteList (getSeg m6 .output)).length = L.outputBytes := hwf6 .output
  obtain ⟨m7, hm7⟩ := declWriteI32_exists m6 .output 0 lossV (by omega)
  obtain ⟨c8, hS8⟩ := ad_evalStmt_storeI32_const cp L e7 m6 m7 hwf6 .output (Or.inr (Or.inr (Or.inl rfl)))
    0 (.var "__ad_loss") lossV 0 (by decide) (by simp [evalExpr, hLossLu]) hm7
  have hwf7 := ad_declWriteI32_preserves_WF L m6 m7 .output 0 lossV hwf6 hm7
  have hout0_7 : declReadI32 m7 .output 0 = some (BitVec.ofNat 128 (dotBv32 yBar (evalRevRolloutFwd prog.ops θ T x0)).toNat) := by
    have hs := ad_declReadI32_writeI32_seg_same m6 m7 .output 0 lossV hm7
    rw [hLossV_eq] at hs
    have hlt := (dotBv32 yBar (evalRevRolloutFwd prog.ops θ T x0)).isLt
    have hmEq : Val.maskToWidth 32 (BitVec.ofNat 128 (dotBv32 yBar (evalRevRolloutFwd prog.ops θ T x0)).toNat) =
        BitVec.ofNat 128 (dotBv32 yBar (evalRevRolloutFwd prog.ops θ T x0)).toNat := by
      apply BitVec.eq_of_toNat_eq; simp only [Val.maskToWidth, BitVec.toNat_ofNat]
      rw [Nat.mod_eq_of_lt (by omega : (dotBv32 yBar (evalRevRolloutFwd prog.ops θ T x0)).toNat < 2 ^ 128),
          Nat.mod_eq_of_lt hlt,
          Nat.mod_eq_of_lt (by omega : (dotBv32 yBar (evalRevRolloutFwd prog.ops θ T x0)).toNat < 2 ^ 128)]
    rwa [hmEq] at hs
  -- Step 6: backward joint rewind + adjoint while loop (T ticks)
  have ht7 : envLookup e7 "__ad_t" = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 T))) := by
    have h1 := henvLoss "__ad_t" (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    rw [h1]; simp only [e6, e5, envLookup, envSet, List.find?_cons,
      show ("__ad_i" == "__ad_t") = false by decide, show ("__ad_loss" == "__ad_t") = false by decide]
    exact ht4
  have hx7 : readCellsAtOffs m7 .state (adLinearOffs 4 prog.nState) = some (evalRevRolloutFwd prog.ops θ T x0) := by
    rw [readCellsAtOffs_other_seg m6 m7 .state _ (ad_declWriteI32_other_seg m6 m7 .output .state _ _ (by decide) hm7), hx6]
  have hθ7 : readCellsAtOffs m7 .input (adLinearOffs 8 prog.nParam) = some θ := by
    have hin7 : m7.input = mem.input :=
      (ad_declWriteI32_other_seg m6 m7 .output .input _ _ (by decide) hm7).trans
        ((hoth6 .input (by decide)).trans ((hoth5 .input (by decide)).trans hin4))
    rw [readCellsAtOffs_other_seg mem m7 .input _ hin7, hθ]
  have hyB7 : readCellsAtOffs m7 .scratch (adLinearOffs 0 prog.nState) = some yBar := by
    rw [readCellsAtOffs_other_seg m6 m7 .scratch _ (ad_declWriteI32_other_seg m6 m7 .output .scratch _ _ (by decide) hm7), hyB6]
  have hθB7 : readCellsAtOffs m7 .scratch (adLinearOffs (4 * prog.nState) prog.nParam) = some (List.replicate prog.nParam 0) := by
    rw [readCellsAtOffs_other_seg m6 m7 .scratch _ (ad_declWriteI32_other_seg m6 m7 .output .scratch _ _ (by decide) hm7), hθB6]
  have hBwd := ad_evalWhile_bwdLoop cp L prog hprog hfit θ T 0 hT e7 m7
    (evalRevRolloutFwd prog.ops θ T x0) yBar (List.replicate prog.nParam 0) hwf7 ht7 hx7 hθ7 hyB7 hθB7
  dsimp only [evalDeclReverseAD]
  rcases hRev : evalRevRolloutBwdJoint prog.ops θ T (evalRevRolloutFwd prog.ops θ T x0) yBar (List.replicate prog.nParam 0) with ⟨x0_rec, xBar0, θBar⟩
  rw [hRev] at hBwd; dsimp only at hBwd ⊢
  obtain ⟨fbwd, cbwd, e8, m8, hS9W, hwf8, henv8, _, hout8, hx8, hxb8, hθb8⟩ := hBwd
  have hS9 : evalStmt cp (fbwd + 1) .step (stepSlicesOf L) e7 m7
      (.whileStmt (.binop .i32 .gt (.var "__ad_t") (.lit .i32 0))
        (.seq (seqStmts (prog.ops.reverse.map (lowerRevOpBwdJointStmt L prog.nState)))
              (.assign "__ad_t" (.binop .i32 .sub (.var "__ad_t") (.lit .i32 1))))) =
      some (e8, m8, cbwd, .normal) := by
    simp only [evalStmt, hS9W]
  have hθBarLen : θBar.length = prog.nParam := by
    rw [readCellsAtOffs_length m8 .scratch _ θBar hθb8, adLinearOffs_length]
  have hxBar0Len : xBar0.length = prog.nState := by
    rw [readCellsAtOffs_length m8 .scratch _ xBar0 hxb8, adLinearOffs_length]
  -- Step 7: copyThetaOut (scratch[4*(nState+j)] -> output[4+4*j])
  let copyThetaOut := (List.range prog.nParam).map fun j =>
    CoreStmt.store (outputSliceOf L) (.lit .i32 (BitVec.ofNat 128 (4 + 4 * j))) .i32
      (.loadE .scratch (.lit .i32 (BitVec.ofNat 128 (4 * (prog.nState + j)))) .i32)
  have hCopyThetaEx : ∃ f10 c10 m9,
      evalStmt cp f10 .step (stepSlicesOf L) e8 m8 (seqStmts copyThetaOut) = some (e8, m9, c10, .normal) ∧
      m9.WFLayout L ∧
      (∀ s, s ≠ .output → getSeg m9 s = getSeg m8 s) ∧
      declReadI32 m9 .output 0 = declReadI32 m8 .output 0 ∧
      readCellsAtOffs m9 .output (adLinearOffs 4 prog.nParam) = some θBar := by
    have hloop : ∀ (k : Nat) (hk : k ≤ prog.nParam),
        ∃ f c m',
          evalStmt cp f .step (stepSlicesOf L) e8 m8 (seqStmts ((List.range k).map fun j =>
            CoreStmt.store (outputSliceOf L) (.lit .i32 (BitVec.ofNat 128 (4 + 4 * j))) .i32
              (.loadE .scratch (.lit .i32 (BitVec.ofNat 128 (4 * (prog.nState + j)))) .i32))) =
            some (e8, m', c, .normal) ∧
          m'.WFLayout L ∧
          (∀ s, s ≠ .output → getSeg m' s = getSeg m8 s) ∧
          (∀ offR, 4 + 4 * k ≤ offR ∨ offR + 4 ≤ 4 → declReadI32 m' .output offR = declReadI32 m8 .output offR) ∧
          (∀ j, j < k → declReadI32 m' .output (4 + 4 * j) = some (BitVec.ofNat 128 (θBar.getD j 0).toNat)) := by
      intro k
      induction k with
      | zero => intro _; exact ⟨1, 0, m8, rfl, hwf8, fun _ _ => rfl, fun _ _ => rfl, fun j hj => by omega⟩
      | succ m ih =>
          intro hle
          obtain ⟨f1, c1, m1, h1, hwf1, hoth1, hout1, hin1⟩ := ih (by omega)
          have hθb1 : readCellsAtOffs m1 .scratch (adLinearOffs (4 * prog.nState) prog.nParam) = some θBar := by
            rw [readCellsAtOffs_other_seg m8 m1 .scratch _ (hoth1 .scratch (by decide)), hθb8]
          obtain ⟨vt, hvtR, hvtEq⟩ := readCellsAtOffs_getD m1 .scratch _ θBar hθb1 m (by rw [adLinearOffs_length]; omega)
          rw [adLinearOffs_getD (4 * prog.nState) prog.nParam m (by omega),
              show 4 * prog.nState + 4 * m = 4 * (prog.nState + m) by omega] at hvtR
          have hvtLt := declReadI32_toNat_lt m1 .scratch _ vt hvtR
          have hloadT := ad_evalExpr_loadI32_const L e8 m1 hwf1 .scratch (4 * (prog.nState + m)) vt (by omega) hvtR
          have houtWF1 : (byteList (getSeg m1 .output)).length = L.outputBytes := hwf1 .output
          obtain ⟨m2, hm2⟩ := declWriteI32_exists m1 .output (4 + 4 * m) vt (by omega)
          obtain ⟨cov2, hst2⟩ := ad_evalStmt_storeI32_const cp L e8 m1 m2 hwf1 .output (Or.inr (Or.inr (Or.inl rfl)))
            (4 + 4 * m) _ vt 0 (by omega) hloadT hm2
          have hsame := ad_declReadI32_writeI32_seg_same m1 m2 .output (4 + 4 * m) vt hm2
          have hveq : Val.maskToWidth 32 vt = BitVec.ofNat 128 (θBar.getD m 0).toNat := by
            rw [hvtEq]; apply BitVec.eq_of_toNat_eq
            simp only [Val.maskToWidth, BitVec.toNat_ofNat]
          rw [hveq] at hsame
          rw [List.range_succ, List.map_append, List.map_cons, List.map_nil]
          obtain ⟨fall, call, hall⟩ :=
            ad_evalStmt_seqStmts_append cp .step (stepSlicesOf L)
              ((List.range m).map fun j =>
                CoreStmt.store (outputSliceOf L) (.lit .i32 (BitVec.ofNat 128 (4 + 4 * j))) .i32
                  (.loadE .scratch (.lit .i32 (BitVec.ofNat 128 (4 * (prog.nState + j)))) .i32))
              [CoreStmt.store (outputSliceOf L) (.lit .i32 (BitVec.ofNat 128 (4 + 4 * m))) .i32
                (.loadE .scratch (.lit .i32 (BitVec.ofNat 128 (4 * (prog.nState + m)))) .i32)]
              e8 e8 e8 m8 m1 m2 f1 1 c1 cov2 .normal h1
              (by simpa [seqStmts, outputSliceOf, segSizeOf] using hst2)
          refine ⟨fall, call, m2, hall, ad_declWriteI32_preserves_WF L m1 m2 .output _ _ hwf1 hm2,
            fun s hs => (ad_declWriteI32_other_seg m1 m2 .output s _ _ (Ne.symm hs) hm2).trans (hoth1 s hs),
            fun offR hd => by rw [ad_declReadI32_writeI32_seg_disj m1 m2 .output (4 + 4 * m) offR _ hm2 (by omega), hout1 offR (by omega)],
            fun j hj => by
              by_cases hjm : j = m
              · subst hjm; exact hsame
              · rw [ad_declReadI32_writeI32_seg_disj m1 m2 .output (4 + 4 * m) (4 + 4 * j) _ hm2 (by omega)]; exact hin1 j (by omega)⟩
    obtain ⟨f10, c10, m9, h10, hwf9, hoth9, hout9, hpt9⟩ := hloop prog.nParam (Nat.le_refl _)
    have hrb := readCellsAtOffs_of_pointwise m9 .output 4 θBar 0 prog.nParam (by omega)
      (fun j _ hj => hpt9 j (by omega))
    exact ⟨f10, c10, m9, h10, hwf9, hoth9, hout9 0 (Or.inr (by decide)), by simpa [adLinearOffs] using hrb⟩
  obtain ⟨f10, c10, m9, hS10, hwf9, hoth9, hout0_9, hθOut9⟩ := hCopyThetaEx
  -- Step 8: copyXBarOut (scratch[4*i] -> output[4 + 4*nParam + 4*i])
  let copyXBarOut := (List.range prog.nState).map fun i =>
    CoreStmt.store (outputSliceOf L) (.lit .i32 (BitVec.ofNat 128 (4 + 4 * prog.nParam + 4 * i))) .i32
      (.loadE .scratch (.lit .i32 (BitVec.ofNat 128 (4 * i))) .i32)
  have hxb9 : readCellsAtOffs m9 .scratch (adLinearOffs 0 prog.nState) = some xBar0 := by
    rw [readCellsAtOffs_other_seg m8 m9 .scratch _ (hoth9 .scratch (by decide)), hxb8]
  have hCopyXBarEx : ∃ f11 c11 m10,
      evalStmt cp f11 .step (stepSlicesOf L) e8 m9 (seqStmts copyXBarOut) = some (e8, m10, c11, .normal) ∧
      m10.WFLayout L ∧
      (∀ s, s ≠ .output → getSeg m10 s = getSeg m9 s) ∧
      (∀ offR, offR + 4 ≤ 4 + 4 * prog.nParam → declReadI32 m10 .output offR = declReadI32 m9 .output offR) ∧
      readCellsAtOffs m10 .output (adLinearOffs (4 + 4 * prog.nParam) prog.nState) = some xBar0 := by
    have hloop : ∀ (k : Nat) (hk : k ≤ prog.nState),
        ∃ f c m',
          evalStmt cp f .step (stepSlicesOf L) e8 m9 (seqStmts ((List.range k).map fun i =>
            CoreStmt.store (outputSliceOf L) (.lit .i32 (BitVec.ofNat 128 (4 + 4 * prog.nParam + 4 * i))) .i32
              (.loadE .scratch (.lit .i32 (BitVec.ofNat 128 (4 * i))) .i32))) =
            some (e8, m', c, .normal) ∧
          m'.WFLayout L ∧
          (∀ s, s ≠ .output → getSeg m' s = getSeg m9 s) ∧
          (∀ offR, offR + 4 ≤ 4 + 4 * prog.nParam → declReadI32 m' .output offR = declReadI32 m9 .output offR) ∧
          (∀ i, i < k → declReadI32 m' .output (4 + 4 * prog.nParam + 4 * i) = some (BitVec.ofNat 128 (xBar0.getD i 0).toNat)) := by
      intro k
      induction k with
      | zero => intro _; exact ⟨1, 0, m9, rfl, hwf9, fun _ _ => rfl, fun _ _ => rfl, fun i hi => by omega⟩
      | succ m ih =>
          intro hle
          obtain ⟨f1, c1, m1, h1, hwf1, hoth1, hout1, hin1⟩ := ih (by omega)
          have hxb1 : readCellsAtOffs m1 .scratch (adLinearOffs 0 prog.nState) = some xBar0 := by
            rw [readCellsAtOffs_other_seg m9 m1 .scratch _ (hoth1 .scratch (by decide)), hxb9]
          obtain ⟨vx, hvxR, hvxEq⟩ := readCellsAtOffs_getD m1 .scratch _ xBar0 hxb1 m (by rw [adLinearOffs_length]; omega)
          rw [adLinearOffs_getD 0 prog.nState m (by omega), Nat.zero_add] at hvxR
          have hvxLt := declReadI32_toNat_lt m1 .scratch _ vx hvxR
          have hloadX := ad_evalExpr_loadI32_const L e8 m1 hwf1 .scratch (4 * m) vx (by omega) hvxR
          have houtWF1 : (byteList (getSeg m1 .output)).length = L.outputBytes := hwf1 .output
          obtain ⟨m2, hm2⟩ := declWriteI32_exists m1 .output (4 + 4 * prog.nParam + 4 * m) vx (by omega)
          obtain ⟨cov2, hst2⟩ := ad_evalStmt_storeI32_const cp L e8 m1 m2 hwf1 .output (Or.inr (Or.inr (Or.inl rfl)))
            (4 + 4 * prog.nParam + 4 * m) _ vx 0 (by omega) hloadX hm2
          have hsame := ad_declReadI32_writeI32_seg_same m1 m2 .output (4 + 4 * prog.nParam + 4 * m) vx hm2
          have hveq : Val.maskToWidth 32 vx = BitVec.ofNat 128 (xBar0.getD m 0).toNat := by
            rw [hvxEq]; apply BitVec.eq_of_toNat_eq
            simp only [Val.maskToWidth, BitVec.toNat_ofNat]
          rw [hveq] at hsame
          rw [List.range_succ, List.map_append, List.map_cons, List.map_nil]
          obtain ⟨fall, call, hall⟩ :=
            ad_evalStmt_seqStmts_append cp .step (stepSlicesOf L)
              ((List.range m).map fun i =>
                CoreStmt.store (outputSliceOf L) (.lit .i32 (BitVec.ofNat 128 (4 + 4 * prog.nParam + 4 * i))) .i32
                  (.loadE .scratch (.lit .i32 (BitVec.ofNat 128 (4 * i))) .i32))
              [CoreStmt.store (outputSliceOf L) (.lit .i32 (BitVec.ofNat 128 (4 + 4 * prog.nParam + 4 * m))) .i32
                (.loadE .scratch (.lit .i32 (BitVec.ofNat 128 (4 * m))) .i32)]
              e8 e8 e8 m9 m1 m2 f1 1 c1 cov2 .normal h1
              (by simpa [seqStmts, outputSliceOf, segSizeOf] using hst2)
          refine ⟨fall, call, m2, hall, ad_declWriteI32_preserves_WF L m1 m2 .output _ _ hwf1 hm2,
            fun s hs => (ad_declWriteI32_other_seg m1 m2 .output s _ _ (Ne.symm hs) hm2).trans (hoth1 s hs),
            fun offR hd => by rw [ad_declReadI32_writeI32_seg_disj m1 m2 .output (4 + 4 * prog.nParam + 4 * m) offR _ hm2 (by omega), hout1 offR hd],
            fun i hi => by
              by_cases him : i = m
              · subst him; exact hsame
              · rw [ad_declReadI32_writeI32_seg_disj m1 m2 .output (4 + 4 * prog.nParam + 4 * m) (4 + 4 * prog.nParam + 4 * i) _ hm2 (by omega)]; exact hin1 i (by omega)⟩
    obtain ⟨f11, c11, m10, h11, hwf10, hoth10, hout10, hpt10⟩ := hloop prog.nState (Nat.le_refl _)
    have hrb := readCellsAtOffs_of_pointwise m10 .output (4 + 4 * prog.nParam) xBar0 0 prog.nState (by omega)
      (fun i _ hi => hpt10 i (by omega))
    exact ⟨f11, c11, m10, h11, hwf10, hoth10, hout10, by simpa [adLinearOffs] using hrb⟩
  obtain ⟨f11, c11, m10, hS11, hwf10, hoth10, hout10, hxBarOut10⟩ := hCopyXBarEx
  -- Step 9: returnStmt (.var "__ad_loss")
  have hLoss8 : envLookup e8 "__ad_loss" = some (.scalar (BitVec.ofNat 128 (dotBv32 yBar (evalRevRolloutFwd prog.ops θ T x0)).toNat)) := by
    rw [henv8 "__ad_loss" (by decide) (by decide), hLossLu, hLossV_eq]
  have hS12 : evalStmt cp 1 .step (stepSlicesOf L) e8 m10 (.returnStmt (.var "__ad_loss")) =
      some (e8, m10, 0, .returnF (.scalar (BitVec.ofNat 128 (dotBv32 yBar (evalRevRolloutFwd prog.ops θ T x0)).toNat))) := by
    simp [evalStmt, evalExpr, hLoss8]
  -- Chain all 12 top-level statements of `lowerRevAdStepFn.body`!
  obtain ⟨g11, d11, hG11⟩ := ad_evalStmt_seq_combine cp .step (stepSlicesOf L) e8 e8 e8 m9 m10 m10 f11 1 c11 0 _ _ _ hS11 hS12
  obtain ⟨g10, d10, hG10⟩ := ad_evalStmt_seq_combine cp .step (stepSlicesOf L) e8 e8 e8 m8 m9 m10 f10 g11 c10 d11 _ _ _ hS10 hG11
  obtain ⟨g9, d9, hG9⟩ := ad_evalStmt_seq_combine cp .step (stepSlicesOf L) e7 e8 e8 m7 m8 m10 (fbwd + 1) g10 cbwd d10 _ _ _ hS9 hG10
  obtain ⟨g8, d8, hG8⟩ := ad_evalStmt_seq_combine cp .step (stepSlicesOf L) e7 e7 e8 m6 m7 m10 1 g9 c8 d9 _ _ _ (by simpa [outputSliceOf, segSizeOf] using hS8) hG9
  obtain ⟨g7, d7, hG7⟩ := ad_evalStmt_seq_combine cp .step (stepSlicesOf L) e4 e7 e8 m6 m6 m10 f7 g8 c7 d8 _ _ _ hS7 hG8
  obtain ⟨g6, d6, hG6⟩ := ad_evalStmt_seq_combine cp .step (stepSlicesOf L) e4 e4 e8 m5 m6 m10 f6 g7 c6 d7 _ _ _ hS6 hG7
  obtain ⟨g5, d5, hG5⟩ := ad_evalStmt_seq_combine cp .step (stepSlicesOf L) e4 e4 e8 m4 m5 m10 f5 g6 c5 d6 _ _ _ hS5 hG6
  obtain ⟨g4, d4, hG4⟩ := ad_evalStmt_seq_combine cp .step (stepSlicesOf L) e3 e4 e8 mem m4 m10 (ffwd + 1) g5 cfwd d5 _ _ _ hS4' hG5
  obtain ⟨g3, d3, hG3⟩ := ad_evalStmt_seq_combine cp .step (stepSlicesOf L) e2 e3 e8 mem mem m10 1 g4 0 d4 _ _ _ hS3 hG4
  obtain ⟨g2, d2, hG2⟩ := ad_evalStmt_seq_combine cp .step (stepSlicesOf L) e1 e2 e8 mem mem m10 1 g3 0 d3 _ _ _ hS2 hG3
  obtain ⟨g1, d1, hG1⟩ := ad_evalStmt_seq_combine cp .step (stepSlicesOf L) env0 e1 e8 mem mem m10 1 g2 0 d2 _ _ _ hS1 hG2
  -- Final output assertions
  have hx0Eq : x0_rec = x0 := by
    have hrec := (reversibleAD_reconstructs_initial_state prog hprog T x0 θ yBar hx0Len hyBarLen).1
    dsimp only [evalDeclReverseAD] at hrec; rw [hRev] at hrec; exact hrec
  have hx10 : readCellsAtOffs m10 .state (adLinearOffs 4 prog.nState) = some x0_rec := by
    rw [readCellsAtOffs_other_seg m8 m10 .state _ ((hoth10 .state (by decide)).trans (hoth9 .state (by decide))), hx8]
  have hout0_10 : declReadI32 m10 .output 0 = some (BitVec.ofNat 128 (dotBv32 yBar (evalRevRolloutFwd prog.ops θ T x0)).toNat) := by
    rw [hout10 0 (by omega), hout0_9, show declReadI32 m8 .output 0 = declReadI32 m7 .output 0 from by
      simp only [declReadI32, getSeg, hout8]; rfl, hout0_7]
  have hθOut10 : readCellsAtOffs m10 .output (adLinearOffs 4 prog.nParam) = some θBar := by
    have hEq : ∀ offs, (∀ o ∈ offs, declReadI32 m10 .output o = declReadI32 m9 .output o) →
        readCellsAtOffs m10 .output offs = readCellsAtOffs m9 .output offs := by
      intro offs ha
      induction offs with
      | nil => rfl
      | cons o r ih => simp only [readCellsAtOffs, ha o (by simp), ih (fun o' ho' => ha o' (by simp [ho']))]
    rw [hEq _ (fun o ho => hout10 o (by have := adLinearOffs_mem_bounds 4 prog.nParam o ho; omega)), hθOut9]
  refine ⟨g1, m10, d1, ?_, hwf10, hx10, hx0Eq, hout0_10, hθOut10, hxBarOut10⟩
  unfold evalStep
  have hlu : lookupFn cp "step_adjoint" = some fn := rfl
  rw [hlu]; dsimp only
  have hG1' : evalStmt cp g1 fn.kind fn.slices (envInit fn []) mem fn.body =
      some (e8, m10, d1, .returnF (.scalar (BitVec.ofNat 128 (dotBv32 yBar (evalRevRolloutFwd prog.ops θ T x0)).toNat))) :=
    hG1
  rw [hG1']

/-- **Theorem 3 (`reversibleAD_memory_constant`)**:
    For EVERY `.Wrela 2.0` program `p` accepted by `lowerReversibleAdjointAuto p lossProbe? = some (L, prog, cp)`:
    1. `L = adjointLayoutFor prog`, `L.valid = true`, and `runtimeProgOkBoolLayout L cp = true`
       (so BOTH `AuditWasm` and `AuditWGSL` compile cleanly),
    2. `L.scratchBytes = align64Pos (4 * (prog.nState + prog.nParam)) ≤ 4 * (prog.nState + prog.nParam) + 64`
       (strictly $O(1)$ in rollout horizon `T`, ZERO $O(T)$ state tape!),
    3. **Non-tautological operational horizon-independence**: for ANY two horizons `T1, T2 < 2^31`
       and matching well-formed memories `m1, m2` of the SAME fixed layout `L`, the SAME single
       compiled `CoreProg` `cp` executes `evalStep cp "step_adjoint"` on BOTH `T1` and `T2`
       within the SAME fixed `L.scratchBytes`, reconstructing `x0` bit-for-bit and computing exact
       `evalDeclReverseAD` gradients for BOTH `T1` and `T2`! -/
theorem reversibleAD_memory_constant (p : DeclProg) (lossProbe? : Option String) (L : MemoryLayout)
    (prog : RevAdProg) (cp : CoreProg)
    (h : lowerReversibleAdjointAuto p lossProbe? = some (L, prog, cp)) :
    L = adjointLayoutFor prog ∧
    L.valid = true ∧
    runtimeProgOkBoolLayout L cp = true ∧
    L.scratchBytes = align64Pos (4 * (prog.nState + prog.nParam)) ∧
    L.scratchBytes ≤ 4 * (prog.nState + prog.nParam) + 64 ∧
    (∀ (T1 T2 : Nat) (_ : T1 < 2147483648) (_ : T2 < 2147483648)
       (m1 m2 : Mem) (_ : m1.WFLayout L) (_ : m2.WFLayout L) (x0 θ : List (BitVec 32)),
       readCellsAtOffs m1 .state (adLinearOffs 4 prog.nState) = some x0 →
       readCellsAtOffs m1 .input (adLinearOffs 8 prog.nParam) = some θ →
       declReadI32 m1 .input 0 = some (Val.maskToWidth 32 (BitVec.ofNat 128 T1)) →
       declReadI32 m1 .input 4 = some 0 →
       readCellsAtOffs m2 .state (adLinearOffs 4 prog.nState) = some x0 →
       readCellsAtOffs m2 .input (adLinearOffs 8 prog.nParam) = some θ →
       declReadI32 m2 .input 0 = some (Val.maskToWidth 32 (BitVec.ofNat 128 T2)) →
       declReadI32 m2 .input 4 = some 0 →
       let yBar := (List.range prog.nState).map (fun i => BitVec.ofInt 32 (prog.lossWeights.getD i 1))
       (∃ f1 m1' c1,
         evalStep cp "step_adjoint" m1 f1 =
           some (m1', c1, .scalar (BitVec.ofNat 128 (dotBv32 yBar (evalRevRolloutFwd prog.ops θ T1 x0)).toNat)) ∧
         readCellsAtOffs m1' .state (adLinearOffs 4 prog.nState) = some x0 ∧
         readCellsAtOffs m1' .output (adLinearOffs 4 prog.nParam) = some (evalDeclReverseAD prog T1 x0 θ yBar).2.2) ∧
       (∃ f2 m2' c2,
         evalStep cp "step_adjoint" m2 f2 =
           some (m2', c2, .scalar (BitVec.ofNat 128 (dotBv32 yBar (evalRevRolloutFwd prog.ops θ T2 x0)).toNat)) ∧
         readCellsAtOffs m2' .state (adLinearOffs 4 prog.nState) = some x0 ∧
         readCellsAtOffs m2' .output (adLinearOffs 4 prog.nParam) = some (evalDeclReverseAD prog T2 x0 θ yBar).2.2)) := by
  unfold lowerReversibleAdjointAuto at h
  cases hex : extractRevAdFromDecl p lossProbe? with
  | none => simp [hex] at h
  | some pr =>
      rw [hex] at h; dsimp only at h
      split at h
      · simp at h
      · rename_i hfit
        split at h
        · rename_i hok
          simp only [Option.some.injEq, Prod.mk.injEq] at h
          rcases h with ⟨hL, hpr, hcp⟩
          subst hpr; subst hL; subst hcp
          simp only [Bool.not_eq_true'] at hfit
          have hfitTrue : adjointLayoutFits (adjointLayoutFor pr) pr = true := by
            cases hb : adjointLayoutFits (adjointLayoutFor pr) pr <;> simp_all
          have hprOk : checkRevAdProg pr = true := by
            unfold extractRevAdFromDecl extractRevAdWithInfo at hex
            split at hex
            · simp at hex
            · cases hlay : layoutOfDecl p with
              | none => simp [hlay] at hex
              | some lsm =>
                  rcases lsm with ⟨Ld, smd⟩
                  rw [hlay] at hex; dsimp only at hex
                  split at hex
                  · simp at hex
                  · split at hex
                    · simp at hex
                    · cases hwr : collectWrittenFields 64 _ with
                      | none => rw [hwr] at hex; simp at hex
                      | some written =>
                          rw [hwr] at hex; dsimp only at hex
                          split at hex
                          · simp at hex
                          · cases hops : extractOpsFromDynStmts smd (buildAdSlotInfo smd written) 64 [] _ with
                            | none => rw [hops] at hex; simp at hex
                            | some ops =>
                                rw [hops] at hex
                                cases hlw : extractLossWeights p smd (buildAdSlotInfo smd written) lossProbe? with
                                | none => rw [hlw] at hex; simp at hex
                                | some lw =>
                                    rw [hlw] at hex; dsimp only at hex
                                    split at hex
                                    · rename_i hchk
                                      simp only [Option.map_some, Option.some.injEq] at hex
                                      subst hex; exact hchk
                                    · simp at hex
          have hLval : (adjointLayoutFor pr).valid = true := by
            simp only [adjointLayoutFits, Bool.and_eq_true] at hfitTrue; exact hfitTrue.1.1.1.1
          have halignBound : ∀ n, align64Pos n ≤ n + 64 := by
            intro n; unfold align64Pos; dsimp only; split <;> omega
          refine ⟨rfl, hLval, hok, rfl, halignBound _, ?_⟩
          intro T1 T2 hT1 hT2 m1 m2 hwf1 hwf2 x0 θ hx1 hθ1 hT1in h01 hx2 hθ2 hT2in h02
          let yBar := (List.range pr.nState).map (fun i => BitVec.ofInt 32 (pr.lossWeights.getD i 1))
          have h1 := lowerReversibleAdjoint_matches_evalDeclReverseAD (adjointLayoutFor pr) pr hprOk hfitTrue
            T1 hT1 m1 hwf1 x0 θ yBar hx1 hθ1 hT1in (Or.inl ⟨h01, rfl⟩)
          have h2 := lowerReversibleAdjoint_matches_evalDeclReverseAD (adjointLayoutFor pr) pr hprOk hfitTrue
            T2 hT2 m2 hwf2 x0 θ yBar hx2 hθ2 hT2in (Or.inl ⟨h02, rfl⟩)
          dsimp only at h1 h2 ⊢
          rcases hR1 : evalDeclReverseAD pr T1 x0 θ yBar with ⟨xr1, xb1, tb1⟩
          rcases hR2 : evalDeclReverseAD pr T2 x0 θ yBar with ⟨xr2, xb2, tb2⟩
          rw [hR1] at h1; rw [hR2] at h2
          dsimp only at h1 h2
          obtain ⟨f1, m1', c1, hs1, _, hst1, hxr1, _, htb1, _⟩ := h1
          obtain ⟨f2, m2', c2, hs2, _, hst2, hxr2, _, htb2, _⟩ := h2
          rw [hxr1] at hst1; rw [hxr2] at hst2
          exact ⟨⟨f1, m1', c1, hs1, hst1, htb1⟩, ⟨f2, m2', c2, hs2, hst2, htb2⟩⟩
        · simp at h

end WrelaSpec
