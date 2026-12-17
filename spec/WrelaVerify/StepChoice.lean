/- Local emitter specialization for one closed, typed choice.
   The ordinary step graph and both arms already passed admission. -/
import WrelaLang.DeclEval
import WrelaIR.WordRegion
import WrelaIR.WordEval

import WrelaBackends.WordRegion
import WrelaBackends.WasmCodec

namespace WrelaVerify.StepChoice
open WrelaLang WrelaCore WrelaIR WrelaBackends

/-- Use the interpreter's exact integer conversion, not unbounded Nat equality. -/
def takeFirst (x y : Nat) : Bool :=
  (evalBinOp .eq .bool (.intV (maskDeclInt .i32 x)) (.intV (maskDeclInt .i32 y))).asBool

/-- The actual source interpretation makes this choice with the original
    fuel, hold path, environment and memory, even for unequal spans. -/
theorem source_choice (ctx : EvalCtx) (m : Mem) (f x y : Nat)
    (sp sc sx sy : Span) (clk cc cx cy : ClockId) (bl bc bx by' : BlanketScope)
    (yes no : TypedExpr) :
    evalTypedExpr (f+3) ctx m (.ifE sp .i32 clk bl
      (.binop sc .bool cc bc .eq (.lit sx .i32 cx bx x) (.lit sy .i32 cy by' y)) yes no) =
      if takeFirst x y then evalTypedExpr (f+2) (ctx.childHold "t") m yes
      else evalTypedExpr (f+2) (ctx.childHold "e") m no := by rfl

/-- For accepted nonnegative signed literals the source conversion agrees
    exactly with the graph's canonical word equality, on either signedness. -/
theorem word_choice (x y : Nat) (hx : x < 2147483648) (hy : y < 2147483648)
    (signed : Bool) :
    takeFirst x y =
      (WordRegion.evalBinary .eq signed (BitVec.ofNat 32 x) (BitVec.ofNat 32 y) != 0#32) := by
  have small (z : Nat) (h : z < 2147483648) : maskDeclInt .i32 z = (z : Int) := by
    simp only [maskDeclInt]
    have he : Int.emod (z : Int) (2 ^ 32) = z := Int.emod_eq_of_lt (by omega) (by omega)
    rw [he]
    simp [show ¬(z ≥ 2 ^ 31) by omega]
  have same : BitVec.ofNat 32 x = BitVec.ofNat 32 y ↔ x = y := by
    constructor
    · intro he
      have h := congrArg BitVec.toNat he
      simp only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (show x < 2 ^ 32 by omega),
        Nat.mod_eq_of_lt (show y < 2 ^ 32 by omega)] at h
      exact h
    · exact congrArg (BitVec.ofNat 32)
  unfold takeFirst
  rw [small x hx,small y hy]
  change ((x : Int) == (y : Int)) = _
  by_cases h : x = y
  · subst y; simp [WordRegion.evalBinary]
  · have diff := mt same.mp h
    simp [WordRegion.evalBinary, beq_eq_false_iff_ne.mpr diff]
    omega

/-- Only pure scalar steps and a top-level literal equality. Leave
    snapshot calls, stateful expressions and non-literal tests alone. -/
def body? (step : TypedStepDecl) : Option TypedExpr := do
  guard (!step.snapshot && step.retTy == .i32 && step.params.all (·.2 == .i32))
  let .ifE _ .i32 _ _ (.binop _ .bool _ _ .eq
      (.lit _ .i32 _ _ x) (.lit _ .i32 _ _ y)) yes no := step.body | none
  guard (x < 2147483648 && y < 2147483648)
  return if takeFirst x y then yes else no

private def dense (r : WordRegion) : Bool :=
  r.edges == 0 && r.axes == 0 && !r.copyBack && r.topology.isNone &&
  r.holds.isEmpty && r.blocks.isEmpty && !r.writes.isEmpty &&
  r.effect.ports.isEmpty && r.effect.stream.isNone && r.effect.stores.isEmpty &&
  r.effect.guardReg.isNone && !r.effect.serial && !r.effect.pairs &&
  !r.ops.any (fun | .port .. => true | _ => false)

private def reads (r : WordRegion) : List (Bool × Nat) :=
  (r.ops.filterMap fun
    | .load off => some (false,off)
    | .gather off _ => some (true,off)
    | _ => none).eraseDups

/-- There is no proposal to change any dispatch or ownership metadata.
    Value numbering may duplicate an immutable read after a fold. The
    ordered first uses, addressing kind and all destinations must agree. -/
def splice (r q : WordRegion) : Option WordRegion := do
  if r.ops == q.ops && r.writes == q.writes then return r
  if dense r && dense q && r.name == q.name && r.card == q.card &&
    r.period == q.period && r.startTick == q.startTick &&
    r.writes.map Prod.fst == q.writes.map Prod.fst && reads r == reads q &&
    q.ops.length < r.ops.length && q.wellScoped then
    return {r with ops := q.ops, writes := q.writes}
  else none

theorem splice_dispatch {r q out : WordRegion} (h : splice r q = some out) :
    out.card = r.card ∧ out.period = r.period ∧ out.startTick = r.startTick ∧
    out.effect = r.effect ∧ out.holds = r.holds ∧ out.blocks = r.blocks ∧
    out.writes.map Prod.fst = r.writes.map Prod.fst := by
  unfold splice at h
  split at h
  · simp only [pure, Option.some.injEq] at h
    subst out; simp
  · split at h
    · rename_i cond
      simp only [pure, Option.some.injEq] at h
      subst out; simp [Bool.and_eq_true] at cond; simp_all
    · contradiction

private def proposal? (p : ParProg) (rs : List WordRegion) : Option (List WordRegion) := do
  guard (rs.all (·.blocks.isEmpty))

  let steps := p.prog.steps
  guard (steps.any fun step => (body? step).isSome)
  let selected := steps.map fun step =>
    match body? step with
    | some body => {step with body}
    | none => step
  let q := {p with prog := {p.prog with steps := selected}}
  let proposed ← (WordRegion.lowerProgram q).toOption
  guard (rs.length == proposed.length)
  -- Each hold (including law slots) has one final refresh region. Use the
  -- original suffix verbatim, never a proposal for any refresh instruction.
  let n := rs.length - p.layout.holdSlots.length
  ((rs.take n).zip proposed).mapM (fun (r,c) => splice r c)

def specialize? (p : ParProg) (rs : List WordRegion) : Option (List WordRegion) :=
  match proposal? p rs with
  | none => none
  | some chosen =>
    let n := rs.length - p.layout.holdSlots.length
    let out := chosen ++ rs.drop n
    if chosen.length == n && (out.map (·.ops.length)).sum < (rs.map (·.ops.length)).sum
    then some out else none

/-- The original refresh instructions remain at exactly their former
    indices. Fewer word operations is not a runtime or energy claim. -/
theorem preserves_refresh {p : ParProg} {rs out : List WordRegion}
    (h : specialize? p rs = some out) :
    out.length = rs.length ∧
    out.drop (rs.length - p.layout.holdSlots.length) =
      rs.drop (rs.length - p.layout.holdSlots.length) ∧
    (out.map (·.ops.length)).sum < (rs.map (·.ops.length)).sum := by
  unfold specialize? at h
  cases e : proposal? p rs with
  | none => simp [e] at h
  | some chosen =>
    simp only [e] at h
    split at h
    · rename_i cond
      simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at cond
      injection h with he
      subst out
      refine ⟨?_,?_,cond.2⟩
      · rw [List.length_append, List.length_drop]; omega
      · rw [← cond.1, List.drop_left]
    · contradiction

/-- Backend-only proposal. The accepted source program, lane certificates,
    comparison baseline, reference schedule and AD still see the original
    full graph. Require both ordinary artifacts before calling this function.
    The size comparison concerns encoded bytes, not latency or energy. -/
def artifacts? (p : ParProg) (rs : List WordRegion) (ordinary : WasmModV2) :
    Option (WasmModV2 × WgslModule) := do
  let selected ← specialize? p rs
  let wasm ← (WordCode.wasm p selected).toOption
  guard ((encodeWasmV2 wasm).size < (encodeWasmV2 ordinary).size)
  let shader ← (WordCode.wgsl p selected).toOption
  return (wasm, shader)

end WrelaVerify.StepChoice
