/- The protected state includes the committed intent. The input view
   contains exactly the declared sensor fields just before the policy.
   No other lane or world column is an equality premise. -/
import WrelaVerify.LaneFrame

namespace WrelaVerify.Projection
open WrelaCore WrelaLang FieldEffects

def packetField (f : FieldInfo) : Bool := f.blanket == .sensorium

def privateField (f : FieldInfo) : Bool :=
  f.blanket == .mind || f.blanket == .actuator

def fieldView (p : TypedDeclProg) (lay : SoaLayout) (select : FieldInfo → Bool)
    (i : Nat) : View :=
  p.env.fields.filterMap fun f =>
    if select f then (lay.findCol ("field." ++ f.name)).map (·.elemSpan i) else none

def packets (p : TypedDeclProg) (lay : SoaLayout) := fieldView p lay packetField
def owned (p : TypedDeclProg) (lay : SoaLayout) := fieldView p lay privateField

def personal (p : TypedDeclProg) (lay : SoaLayout) (i : Nat) :=
  owned p lay i ++ packets p lay i

def coveredLayout (p : TypedDeclProg) (lay : SoaLayout) (dom : String) : Bool :=
  p.env.fields.all fun f =>
    if privateField f || packetField f then
      f.dom == dom && leaf f.ty &&
      (lay.findCol ("field." ++ f.name)).any fun c =>
        c.seg == .state && c.elemTy == f.ty && c.elemMult == 1 &&
        c.card == extent p lay dom && c.elemBytes > 0 && 4 ≤ c.off &&
        c.off + c.elemBytes * c.card ≤ lay.memLayout.stateBytes
    else true

def coveredFields (p : TypedDeclProg) (lay : SoaLayout) (dom : String) : Bool :=
  p.env.fields.any packetField && p.env.fields.any (·.blanket == .actuator) &&
  coveredLayout p lay dom

theorem Agrees.left {v w : View} {a b : Mem} (h : Agrees (v ++ w) a b) :
    Agrees v a b := ⟨h.size,fun s mem => h.get s (List.mem_append_left _ mem)⟩

theorem Agrees.join {v w : View} {a b : Mem} (h : Agrees v a b) (g : Agrees w a b) :
    Agrees (v ++ w) a b := by
  refine ⟨h.size,?_⟩
  intro s mem
  rcases List.mem_append.mp mem with m | m
  · exact h.get _ m
  · exact g.get _ m

def checkPrivateLoopWith (p : TypedDeclProg) (lay : SoaLayout) (owner : Nat)
    (cover : String → Bool) :
    TypedDynStmt → Bool
  | .forEach _ _ (.agent name) x dom body =>
    let row := personal p lay owner
    x == name && !body.isEmpty && cover dom &&
    (lay.pools.find? (·.poolName == dom)).isNone && owner < extent p lay dom &&
    (List.range (extent p lay dom)).all fun j =>
      let lane := personal p lay j
      (j == owner || apartViews lane row) &&
      body.all (laneOp lane p lay (some (x,j)))
  | _ => false

def checkPrivateLoop (p : TypedDeclProg) (lay : SoaLayout) (owner : Nat) :=
  checkPrivateLoopWith p lay owner (coveredFields p lay)

theorem privateLoopWith_sound (owner : Nat) (ctx : EvalCtx) (prior a b : Mem)
    (cover : String → Bool)
    (s : TypedDynStmt) (live : ctx.inPrev = false)
    (ok : checkPrivateLoopWith ctx.prog ctx.lay owner cover s = true)
    (h : Agrees (personal ctx.prog ctx.lay owner) a b) :
    Agrees (personal ctx.prog ctx.lay owner) (evalTypedStmt 1024 ctx a s).2
      (evalTypedStmt 1024 {ctx with mPrev := prior} b s).2 := by
  cases s with
  | forEach _ _ scope x dom body =>
    cases scope with
    | world => cases ok
    | agent name =>
      simp only [checkPrivateLoopWith,Bool.and_eq_true] at ok
      obtain ⟨prev,lanes⟩ := ok
      have noPool := Option.isNone_iff_eq_none.mp prev.1.2
      let step := fun (c : EvalCtx) (mm : Mem) (i : Nat) =>
        runBody 1023 {c.pushLocal x (.intV i) with loopFlatIdx :=
          c.loopFlatIdx * (Nat.max 1 ((domainCardOf c.prog.env dom).getD 1)) + i} mm 0 body
      change Agrees _ ((iterationList ctx.prog ctx.lay a dom).foldl (step ctx) a)
        ((iterationList ctx.prog ctx.lay b dom).foldl (step {ctx with mPrev := prior}) b)
      have eq : iterationList ctx.prog ctx.lay a dom = iterationList ctx.prog ctx.lay b dom := by
        simp only [iterationList,noPool]
      rw [eq]
      apply fold_agrees _ _ _ _ _ _ h
      intro j hj c d same
      obtain ⟨sep,localOps⟩ := Bool.and_eq_true_iff.mp (List.all_eq_true.mp lanes j
        (List.mem_range.mpr (iteration_lt _ _ _ _ _ hj)))
      let here := {ctx.pushLocal x (.intV j) with loopFlatIdx :=
        ctx.loopFlatIdx * (Nat.max 1 ((domainCardOf ctx.prog.env dom).getD 1)) + j}
      have bound : BoundAt here (some (x,j)) := by
        simp [here,BoundAt,EvalCtx.pushLocal,EvalCtx.findLocal]
      by_cases equal : j = owner
      · subst owner
        apply body_agrees _ _ here prior c d (some (x,j)) body 0 (by decide) same live bound
        exact List.all_eq_true.mpr fun op mem =>
          (Bool.and_eq_true_iff.mp (List.all_eq_true.mp localOps op mem)).1
      · have disj := (Bool.or_eq_true_iff.mp sep).resolve_left (fun e => equal (beq_iff_eq.mp e))
        have left := body_apart _ _ disj 1023 here c _ body 0 (by decide) live bound localOps
        have right := body_apart _ _ disj 1023 {here with mPrev := prior} d (some (x,j))
          body 0 (by decide) live bound localOps
        exact left.trans (same.trans right.symm)
  | _ => cases ok

theorem privateLoop_sound (owner : Nat) (ctx : EvalCtx) (prior a b : Mem)
    (s : TypedDynStmt) (live : ctx.inPrev = false)
    (ok : checkPrivateLoop ctx.prog ctx.lay owner s = true)
    (h : Agrees (personal ctx.prog ctx.lay owner) a b) :
    Agrees (personal ctx.prog ctx.lay owner) (evalTypedStmt 1024 ctx a s).2
      (evalTypedStmt 1024 {ctx with mPrev := prior} b s).2 :=
  privateLoopWith_sound owner ctx prior a b _ s live ok h

end WrelaVerify.Projection
