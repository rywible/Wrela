/- Phase 42 / 39.5 Dynamic-Occluder DeltaFlux refinement.
   Extends `WrelaVerify.DeltaFlux` from fixed face graphs `g` to time-varying
   face graphs `gs : Nat → Faces Cell` (e.g., sliding doors, dynamic occluders,
   multi-clock shutters). Proves that incremental dirty-face + packet-delta
   updates agree bit-for-bit with full recomputation at every tick, bounds
   signed 32-bit intermediates, recovers the fixed-face result as a corollary,
   and exhibits a concrete sliding-door counterexample showing fixed-face
   incremental updates fail when an occluder opens or closes. -/
import WrelaVerify.DeltaFlux

namespace WrelaVerify.DynamicDeltaFlux
open WrelaVerify.DeltaFlux WrelaVerify.History

variable {Cell : Type}

/-- Face-topology delta contribution for a single neighbor slot `n`:
    zero whenever connectivity is unchanged (`gNew c n = gOld c n`), so only
    cells adjacent to a changed occluder need a topology correction. -/
def faceCorrection (gOld gNew : Faces Cell) (out : Field Cell) (c : Cell) (n : Fin 6) : Int :=
  pull gNew out c n - pull gOld out c n

def topoDelta (gOld gNew : Faces Cell) (out : Field Cell) : Field Cell := fun c =>
  let d := faceCorrection gOld gNew out c
  d 0 + d 1 + d 2 + d 3 + d 4 + d 5

/-- When a cell's six neighbor links are unchanged, its topology delta is
    identically zero (justifying dirty-face-only invalidation). -/
theorem topoDelta_zero_of_unchanged (gOld gNew : Faces Cell) (out : Field Cell) (c : Cell)
    (same : ∀ n : Fin 6, gNew c n = gOld c n) :
    topoDelta gOld gNew out c = 0 := by
  have h (n : Fin 6) : faceCorrection gOld gNew out c n = 0 := by
    unfold faceCorrection pull
    rw [same n]
    omega
  simp only [topoDelta, h]
  omega

/-- Exact decomposition of `gather gNew after` in terms of `gather gOld before`:
    1. packet delta gathered over the NEW face graph `gNew`, PLUS
    2. topology delta `topoDelta gOld gNew before` (nonzero ONLY at cells whose
       occluder/face connectivity actually changed). -/
theorem dynamic_gather_exact (gOld gNew : Faces Cell) (before after : Field Cell) :
    (fun c => gather gOld before c +
              gather gNew (fun i => after i - before i) c +
              topoDelta gOld gNew before c) =
    gather gNew after := by
  have hsub (c : Cell) (n : Fin 6) :
      pull gNew (fun i => after i - before i) c n =
        pull gNew after c n - pull gNew before c n := by
    unfold pull
    cases gNew c n <;> simp
  funext c
  simp only [gather, topoDelta, faceCorrection, hsub]
  omega

/-- Symmetric alternative decomposition: packet delta over `gOld` plus topology
    delta applied to `after`. -/
theorem dynamic_gather_exact_alt (gOld gNew : Faces Cell) (before after : Field Cell) :
    (fun c => gather gOld before c +
              gather gOld (fun i => after i - before i) c +
              topoDelta gOld gNew after c) =
    gather gNew after := by
  have hsub (c : Cell) (n : Fin 6) :
      pull gOld (fun i => after i - before i) c n =
        pull gOld after c n - pull gOld before c n := by
    unfold pull
    cases gOld c n <;> simp
  funext c
  simp only [gather, topoDelta, faceCorrection, hsub]
  omega

private theorem gather_bounds (g : Faces Cell) (out : Field Cell)
    (h : ∀ i, 0 ≤ out i ∧ out i ≤ peak) (c : Cell) :
    0 ≤ gather g out c ∧ gather g out c ≤ 6 * peak := by
  have hp (n : Fin 6) : 0 ≤ pull g out c n ∧ pull g out c n ≤ peak := by
    unfold pull
    cases g c n with
    | none => dsimp only; unfold peak pack; omega
    | some i => dsimp only; exact h i
  unfold gather
  dsimp only
  have h0 := hp 0; have h1 := hp 1; have h2 := hp 2
  have h3 := hp 3; have h4 := hp 4; have h5 := hp 5
  omega

/-- Signed 32-bit intermediate room bound for dynamic updates derived directly
    from real per-cell packet bounds (`0 ≤ before i, after i ≤ peak`):
    BOTH accumulation orders (`(old + pktDelta) + topDelta` and
    `(old + topDelta) + pktDelta`) stay strictly within signed 32-bit integers
    without wrapping or leaking carries between 10-bit colour bands. -/
theorem dynamic_signed_room (gOld gNew : Faces Cell) (before after : Field Cell)
    (hBefore : ∀ i, 0 ≤ before i ∧ before i ≤ peak)
    (hAfter : ∀ i, 0 ≤ after i ∧ after i ≤ peak) (c : Cell) :
    let old := gather gOld before c;
    let pkt := gather gNew (fun i => after i - before i) c;
    let top := topoDelta gOld gNew before c;
    -(2^31) ≤ old + pkt ∧ old + pkt < 2^31 ∧
    -(2^31) ≤ old + top ∧ old + top < 2^31 ∧
    0 ≤ old + pkt + top ∧ old + pkt + top ≤ 6 * peak ∧ old + pkt + top < 2^31 := by
  have hOld := gather_bounds gOld before hBefore c
  have hNewBefore := gather_bounds gNew before hBefore c
  have hNewAfter := gather_bounds gNew after hAfter c
  have hTopEq : gather gOld before c + topoDelta gOld gNew before c = gather gNew before c := by
    unfold gather topoDelta faceCorrection; dsimp only; omega
  have hPktEq : gather gNew (fun i => after i - before i) c =
      gather gNew after c - gather gNew before c := by
    have hsub (n : Fin 6) :
        pull gNew (fun i => after i - before i) c n =
          pull gNew after c n - pull gNew before c n := by
      unfold pull; cases gNew c n <;> simp
    unfold gather
    dsimp only
    rw [hsub 0, hsub 1, hsub 2, hsub 3, hsub 4, hsub 5]
    omega
  dsimp only
  rw [hPktEq]
  unfold peak pack at *
  omega

/-- Dynamic incremental chart state carrying the active face graph alongside
    the emitted packet and gathered light fields. -/
structure DynamicChart (Cell : Type) where
  faces : Faces Cell
  packet : Field Cell
  light : Field Cell

/-- One incremental tick with time-varying face graph `gNext` and arbitrary
    (possibly nonlinear, saturating, multi-clock) emitter `emit`. -/
def dynamicAdvance (emit : Nat → Field Cell → Field Cell) (t : Nat)
    (gNext : Faces Cell) (prev : DynamicChart Cell) : DynamicChart Cell :=
  let next := emit t prev.light
  ⟨gNext, next, fun c =>
    prev.light c +
    gather gNext (fun i => next i - prev.packet i) c +
    topoDelta prev.faces gNext prev.packet c⟩

def dynamicComplete (g : Faces Cell) (out : Field Cell) : DynamicChart Cell :=
  ⟨g, out, gather g out⟩

/-- Main Phase 42 / 39.5 Dynamic-Occluder DeltaFlux Prefix Theorem:
    For ANY time-varying face/occluder schedule `gs : Nat → Faces Cell` and ANY
    emitter `emit : Nat → Field Cell → Field Cell`, the incremental dynamic chart
    agrees bit-for-bit with complete full recomputation at EVERY tick `t ≤ n`,
    proved via `History.prefixes`. -/
theorem dynamic_prefix_exact (gs : Nat → Faces Cell)
    (emit : Nat → Field Cell → Field Cell)
    (a : Nat → DynamicChart Cell) (b : Nat → Field Cell)
    (initial : a 0 = dynamicComplete (gs 0) (b 0))
    (inc : ∀ t, a (t + 1) = dynamicAdvance emit t (gs (t + 1)) (a t))
    (full : ∀ t, b (t + 1) = emit t (gather (gs t) (b t)))
    (n : Nat) :
    ∀ t ≤ n, a t = dynamicComplete (gs t) (b t) := by
  have h := History.prefixes
    (fun t => (t, a t)) (fun t => (t, b t))
    (fun x y => x.1 = y.1 ∧ x.2 = dynamicComplete (gs x.1) y.2)
    (fun _ => True)
    ⟨rfl, initial⟩
    (fun t ih _ => by
      obtain ⟨_, heq⟩ := ih
      dsimp only at heq ⊢
      refine ⟨rfl, ?_⟩
      rw [inc t, full t, heq]
      simp only [dynamicAdvance, dynamicComplete, dynamic_gather_exact])
    n (fun _ _ => trivial)
  intro t ht
  exact (h t ht).2

/-- Fixed-face specialization corollary: when `gs` is constant (`fun _ => g`),
    `topoDelta` vanishes identically and `dynamicAdvance` reduces to fixed-face
    incremental transport. -/
theorem fixed_faces_corollary (g : Faces Cell)
    (emit : Nat → Field Cell → Field Cell) (t : Nat) (prev : DynamicChart Cell)
    (same : prev.faces = g) :
    dynamicAdvance emit t g prev =
      ⟨g, emit t prev.light, fun c =>
        prev.light c + gather g (fun i => emit t prev.light i - prev.packet i) c⟩ := by
  unfold dynamicAdvance
  dsimp only
  rw [same]
  apply congrArg (DynamicChart.mk g (emit t prev.light))
  funext c
  rw [topoDelta_zero_of_unchanged g g prev.packet c (fun _ => rfl), Int.add_zero]

/-! ### Concrete sliding-door occluder witness and counterexample -/

/-- Two-cell hall (`false` = lamp cell, `true` = study cell) separated by a
    sliding door on face 0. -/
def doorFaces (openDoor : Bool) : Faces Bool
  | true, ⟨0, _⟩ => if openDoor then some false else none
  | false, ⟨1, _⟩ => if openDoor then some true else none
  | _, _ => none

/-- Constant lamp emitting 100 in cell `false`, 0 in cell `true`. -/
def lampEmit : Nat → Field Bool → Field Bool
  | _, _ => fun c => if c then 0 else 100

/-- Positive witness & negative counterexample:
    Start at tick 0 with door CLOSED (`light true = 0`). At tick 1 the sliding
    door OPENS (`doorFaces true`) while the lamp packet itself is unchanged (`100`).
    1. `dynamicAdvance` produces exact `light true = 100 = gather (doorFaces true) (lampEmit ...) true`.
    2. Naive fixed-face incremental (`DeltaFlux.advance (doorFaces true)`) WITHOUT
       `topoDelta` misses the door opening and leaves `light true = 0 ≠ 100`! -/
theorem sliding_door_witness_and_counterexample :
    let init : DynamicChart Bool := dynamicComplete (doorFaces false) (lampEmit 0 (fun _ => 0))
    let dyn1 := dynamicAdvance lampEmit 0 (doorFaces true) init
    let naiveInit : Chart Bool := ⟨init.packet, init.light⟩
    let naive1 := DeltaFlux.advance (doorFaces true) lampEmit 0 naiveInit
    let exact1 := gather (doorFaces true) (lampEmit 0 init.light)
    init.light true = 0 ∧
    dyn1.light true = 100 ∧
    dyn1.light true = exact1 true ∧
    naive1.light true = 0 ∧
    naive1.light true ≠ exact1 true := by
  decide

end WrelaVerify.DynamicDeltaFlux
