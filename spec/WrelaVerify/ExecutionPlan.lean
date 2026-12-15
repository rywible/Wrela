import WrelaVerify.EndToEndV2
import WrelaBackends.WordRegion
import WrelaBackends.WasmRegs
import WrelaIR.WordEval

namespace WrelaVerify
open WrelaLang WrelaCore WrelaIR WrelaBackends

/-- A complete direct build. Only the original constant fragment has the
    universal Wasm proof. Ordered column loops are checked by execution. -/
inductive PlanRoute where
  | constantShears
  | orderedColumns
  | wordRegions
  deriving BEq

structure ExecutionPlan where
  route : PlanRoute
  program : ParProg
  wasm : WasmModV2
  shader : WgslModule
  groups : List Nat
  beforeFusion : Nat
  regions : List WordRegion := []

namespace ExecutionPlan

def executable? (plan : ExecutionPlan) : Option ScheduledPar :=
  match plan.route, plan.regions with
  | .wordRegions, first :: rest => some (.words first rest)
  | .wordRegions, [] => none
  | _, [] =>
    if h : plan.program.stmts.flatMap (referenceKernels 8) = [] then
      some (.gates plan.program h)
    else none
  | _, _ => none

private def blocked {α} (span : Span) (message : String) : CheckM α :=
  CheckM.fail "E9100" span message

private def wordColumn (p : ParProg) (span : Span) (name dom : String) (ty : DeclTy)
    (card : Nat) : CheckM SoaColumn := do
  let some field := p.prog.env.findField name | blocked span s!"Unknown field {name}"
  let some col := p.layout.findCol ("field." ++ name) | blocked span s!"Missing column {name}"
  unless (ty == .i32 || ty == .u32) && field.dom == dom && field.ty == ty &&
      col.seg == .state && col.card == card && col.elemTy == ty && col.elemBytes == 4 &&
      col.off % 4 == 0 && col.off >= 4 && col.off + card * 4 ≤ p.layout.memLayout.stateBytes do
    blocked span s!"{name} needs an aligned i32/u32 column on {dom}"
  return col

/-- A loop may be split into ordered dispatches only when all reads and
    writes are at the current index. Re-snapshot before each operation so
    column reads see earlier writes. Explicit prev/hold are excluded. -/
private def lowerLoop (p : ParProg) (d : TypedDynamicsDecl) : CheckM (List ParStmt) := do
  unless p.prog.env.findClock d.clk == some .rate1x do
    blocked d.span s!"{d.name} requires a conditional clock"
  let [.forEach sp _ _ v dom body] := d.body |
    blocked d.span s!"{d.name} needs a single dense loop for direct execution"
  let some space := spaceKindOfDom p.prog.env dom | blocked sp s!"Unsupported domain {dom}"
  let card := spaceCard space
  unless (p.prog.env.findPool dom).isNone && card > 0 && card ≤ 4096 && !body.isEmpty do
    blocked sp s!"{dom} requires 1–4096 unmasked elements and a nonempty body"
  body.mapM fun st => do
    let .shear span _ scope (.fieldT name idx) ty op expr := st |
      blocked sp s!"{d.name} contains a statement other than a field shear"
    unless idx == v do blocked span "Cross-lane write"
    let dst ← wordColumn p span name dom ty card
    let target : ColRef := ⟨dst.colName, ty, dom, card, scope⟩
    let rhs ← match expr with
      | .indexGet s srcTy _ _ src srcDom (.var _ _ _ _ var) => do
        unless srcDom == dom && var == v && srcTy == ty do blocked s "Cross-lane or mixed-type read"
        let col ← wordColumn p s src dom ty card
        unless col.toByteSpan.disjoint dst.toByteSpan do blocked s "Overlapping shear operands"
        pure (match op with
          | .addEq => PureKernel.addCol col.colName ty
          | .xorEq => PureKernel.xorCol col.colName ty)
      | _ => do
        let some n := constRhsKernel? (.varExpr v expr) |
          blocked expr.span "Expected a literal or a same-index field read"
        pure (match op with
          | .addEq => PureKernel.addConst n ty
          | .xorEq => PureKernel.xorConst n ty)
    return .clockGate .always [.snapshot [] [], .parShear space none target op rhs]

private def columnLoop (dst src card : Nat) (op : ShearOp) : List WasmInstrV2 :=
  let stop := card / 4 * 16
  let vectors : List WasmInstrV2 :=
    if stop == 0 then [] else
    [.loop [.localGet 1, .localGet 1, .v128Load 2 dst, .localGet 1, .v128Load 2 src,
      wasmShearSimdOp op, .v128Store 2 dst,
      .localGet 1, .i32Const 16, .i32Add, .localTee 1, .i32Const stop, .i32LtU, .brIf 0]]
  let tail : List WasmInstrV2 :=
    if stop == card * 4 then [] else
    [.loop [.localGet 1, .localGet 1, .i32Load 2 dst, .localGet 1, .i32Load 2 src,
      wasmShearScalOp op, .i32Store 2 dst,
      .localGet 1, .i32Const 4, .i32Add, .localTee 1, .i32Const (card * 4), .i32LtU, .brIf 0]]
  [.i32Const 0, .localSet 1] ++ vectors ++ tail

private def loopCode (base : Nat) (lp : ParSimdLoop) : CheckM (List WasmInstrV2) :=
  let dst := base + lp.dstOff
  match lp.op with
  | .wrapAddConst n => .ok (emitWasmShearI32SimdAndTail dst lp.card .addEq n)
  | .xorConst n => .ok (emitWasmShearI32SimdAndTail dst lp.card .xorEq n)
  | .wrapAddSrc => .ok (columnLoop dst (base + lp.srcOff) lp.card .addEq)
  | .xorSrc => .ok (columnLoop dst (base + lp.srcOff) lp.card .xorEq)
  | .copySrc => blocked Span.empty "Unexpected copy in shear plan"

/-- A resource check on its own cannot authorize the general-purpose
    WGSL printer. Admit only complete, unmasked same-index operations. -/
private def dispatchable (st : ParStmt) : Bool :=
  match st with
  | .clockGate .always body =>
    body.any (fun | .parShear .. => true | _ => false) && body.all (fun
      | .snapshot [] [] => true
      | .parShear dom none _ _ k =>
          0 < spaceCard dom && match k with
          | .addCol .. | .xorCol .. => true
          | _ => (constRhsKernel? k).isSome
      | _ => false)
  | _ => false

private def direct (route : PlanRoute) (program : ParProg) (wasm : WasmModV2)
    (gpu : ParWgslModule) (before : Nat) : CheckM ExecutionPlan := do
  let shader := parWgslModuleToWgslIR gpu
  unless !program.stmts.isEmpty && program.stmts.all dispatchable &&
      gpu.passes.length == program.stmts.length && wellFormedWgsl shader do
    CheckM.fail "E9112" program.prog.span "Unsupported or empty direct WGSL body"
  return ⟨route,program,wasm,shader,gpu.passes.map (·.numWorkgroups),before,[]⟩

private def ordered (raw : ParProg) : CheckM ExecutionPlan := do
  let tp := raw.prog
  let lay := raw.layout
  let regions ← tp.dynamics.mapM (lowerLoop raw)
  let stmts := regions.flatten
  let planned := if (compileTuneConfig raw).fusePasses then
      (applyTuneSchedule { raw with stmts } []).1
    else
      let scheduled := List.zipWith (fun d body =>
        if requestsFusion tp d.name then fuseDispatches body else body) tp.dynamics regions
      { raw with stmts := scheduled.flatten }
  let loops := extractParSimdLoops planned
  unless !stmts.isEmpty && loops.length == stmts.length do
    blocked tp.span "Missing direct loop coverage"
  let code ← loops.mapM (loopCode (segBaseOf lay.memLayout .state))
  let wasm := { lowerParToWasmV2 { raw with stmts := [] } with
    body := code.flatten ++ emitWasmAdvanceTick ++ [.i32Const 0] }
  unless wfWasmV2 wasm do blocked tp.span "Invalid direct Wasm module"
  let some gpu := lowerParToWgslChecked planned | blocked tp.span "Invalid dispatch resources"
  direct .orderedColumns planned wasm gpu stmts.length

private def selectPlan (tp : TypedDeclProg) (lay : SoaLayout) : CheckM ExecutionPlan := do
  let c : CompiledCartridge := ⟨tp, lay, []⟩
  if c.supported && lay.holdSlots.isEmpty then return ← direct .constantShears c.parProg c.wasm c.gpu tp.dynamics.length
  let raw := lowerToParIR tp lay
  if lay.memLayout.stateBytes >= 2 ^ 30 then blocked tp.span "State exceeds direct address range"
  unless raw.refreshHolds do
    if let .ok result := ordered raw then return result
  let regions ← WordRegion.lowerProgram raw
  let wasm ← WordCode.wasm raw regions
  let shader ← WordCode.wgsl raw regions
  return ⟨.wordRegions, raw, wasm, shader, regions.map (fun r => if r.effect.serial then 1 else wgCount256 (if r.effect.pairs then (r.card+1)/2 else r.card)), regions.length, regions⟩

/-- Check the two concrete artifacts after all schedule decisions. -/
def build (tp : TypedDeclProg) (lay : SoaLayout) : CheckM ExecutionPlan :=
  match selectPlan tp lay with
  | .error d => .error d
  | .ok plan =>
    if wfWasmV2 plan.wasm && wellFormedWgsl plan.shader && plan.executable?.isSome then .ok plan
    else blocked tp.span "Artifact failed final structural audit"

def checkSource (src : ByteArray) : CheckM TypedDeclProg := do
  let (prog, _) ← declSpanParse src
  elabDeclProg prog

def compileSource (src : ByteArray) : CheckM ExecutionPlan :=
  match checkSource src with
  | .error d => .error d
  | .ok tp =>
    match buildSoaLayout tp with
    | none => blocked tp.span "Missing layout"
    | some lay => build tp lay

/-- Exact nesting cost of the emitted structured control, including the
    outer sequence. The old four-level interpreter silently skipped the
    innermost body of a three-dimensional traversal. -/
def nesting : List WasmInstrV2 → Nat
  | [] => 1
  | .loop body :: rest | .block body :: rest => max (1 + nesting body) (nesting rest)
  | .ifElse a b :: rest => max (1 + max (nesting a) (nesting b)) (nesting rest)
  | _ :: rest => nesting rest
termination_by code => sizeOf code

def evalDecoded (m : WasmModV2) (l : MemoryLayout) (before : Mem) (tick budget : Nat) : Mem :=
  let locals := [.i32 (BitVec.ofNat 32 tick)] ++ m.locals.map defaultWasmValV2
  (evalWasmFuel l budget (max 4 (nesting m.body)) m.body {stack := [], locals, mem := before}).mem

theorem evalDecoded_shallow (m : WasmModV2) (l : MemoryLayout) (before : Mem)
    (tick budget : Nat) (depth : nesting m.body ≤ 4) :
    evalDecoded m l before tick budget = evalWasmV2Step m l before tick budget := by
  unfold evalDecoded
  rw [Nat.max_eq_left depth]
  rfl

/-- The bytes and text of every accepted plan recover the selected
    modules, including the optimized loops. Decoding preserves the result
    of running the selected AuditWasm module at every memory and budget.
    This is a codec theorem, independent of source-to-plan correctness. -/
theorem emitted_artifacts (src : ByteArray) (plan : ExecutionPlan)
    (accepted : compileSource src = .ok plan) :
    decodeWgslText (emitWgslText plan.shader) = some plan.shader ∧
    passesBinaryAuditV2 (encodeWasmV2 plan.wasm) = true ∧
    decodeAuditWasmV2 (encodeWasmV2 plan.wasm) = some plan.wasm ∧
    ∀ l m tick budget, (decodeAuditWasmV2 (encodeWasmV2 plan.wasm)).map
      (fun code => evalDecoded code l m tick budget) = some (evalDecoded plan.wasm l m tick budget) := by
  unfold compileSource at accepted
  split at accepted <;> try contradiction
  split at accepted <;> try contradiction
  unfold build at accepted
  split at accepted <;> try contradiction
  split at accepted
  · rename_i wf
    injection accepted with heq
    subst plan
    simp only [Bool.and_eq_true] at wf
    obtain ⟨⟨hw,hg⟩,_⟩ := wf
    obtain ⟨hd,ha⟩ := decode_encode_wasmV2 _ hw
    exact ⟨decode_emit_wgsl _ hg,ha,hd,fun _ _ _ _ => by rw [hd]; rfl⟩
  · contradiction

theorem emitted_schedule (src : ByteArray) (plan : ExecutionPlan)
    (accepted : compileSource src = .ok plan) :
    ∃ s, plan.executable? = some s ∧ s.references = [] := by
  unfold compileSource at accepted
  split at accepted <;> try contradiction
  split at accepted <;> try contradiction
  unfold build at accepted
  split at accepted <;> try contradiction
  split at accepted
  · rename_i wf
    injection accepted with heq
    subst plan
    simp only [Bool.and_eq_true] at wf
    obtain ⟨s, hs⟩ := Option.isSome_iff_exists.mp wf.2
    exact ⟨s,hs,s.no_shared_kernel⟩
  · contradiction

def loopBudget (plan : ExecutionPlan) : Nat :=
  plan.regions.foldl (fun n r => max n r.card) wasmV2DefaultBudget


private def vectorEvidence : List WasmInstrV2 → Nat × Bool
  | [] => (0,false)
  | i :: rest =>
    let (n,store) := vectorEvidence rest
    match i with
    | .loop body =>
      let (m,hit) := vectorEvidence body
      (n+m+(if hit then 1 else 0),store)
    | .ifElse yes no =>
      let (a,left) := vectorEvidence yes
      let (b,right) := vectorEvidence no
      (n+a+b, store || left || right)
    | .block body =>
      let (m,hit) := vectorEvidence body
      (n+m,store || hit)
    | .v128Store .. => (n,true)
    | _ => (n,store)
termination_by code => sizeOf code

/-- Count only loops which own a vector store, including guarded stores.
    Nested loops count once at the innermost owning level. -/
def vectorLoops (m : WasmModV2) : Nat := (vectorEvidence m.body).1

/-- Invert the selected direct shear operations in reverse order. Each
    read sees the just-restored source column, including inside a fused pass.
    Returns none on any unaccounted operation. -/
private def reverseOp : ParStmt → Option (List ParStmt)
  | .snapshot [] [] => some []
  | .parShear dom none col op rhs =>
    let inv := match op with | .addEq => PureKernel.negKernel rhs | .xorEq => rhs
    some [.snapshot [] [], .parShear dom none col op inv]
  | _ => none

def rewind (plan : ExecutionPlan) (after : Mem) : Option Mem := do
  let mut undo := []
  for gate in plan.program.stmts.reverse do
    let .clockGate .always body := gate | none
    let ops ← body.reverse.mapM reverseOp
    undo := ops.flatten :: undo
  let tick ← tickLens.read after
  let restored ← tickLens.write after (tick - 1)
  let inverse := { plan.program with stmts := undo.reverse.flatten, advanceTick := false }
  return (← evalParIR inverse restored).1

end ExecutionPlan
end WrelaVerify

namespace WrelaVerify
open WrelaCore WrelaLang WrelaIR

/-- Lift the certificate to the actual declaration evaluated on every
    source prefix. No assumption that compilation to a hardware target succeeds. -/
theorem declaredSumLaw_sound (tp : TypedDeclProg) (lay : SoaLayout) (name : String)
    (cert : ParLawCert) (h : checkParLawCert (lowerToParIR tp lay) name cert = true) :
    ∃ law, tp.laws.filter (·.name == name) = [law] ∧
      ∀ (t : Nat) (types : List TypeDecl) (path : String),
        let m := evalDeclSteps tp lay (initDeclMem tp lay) t
        (evalTypedExpr 1024 { prog := tp, lay := lay, types := types, mPrev := m,
                              holdPath := path } m law.expr).1.asBool = true := by
  have steps (t : Nat) (m : Mem) :
      WrelaVerify.evalParIRSteps (lowerToParIR tp lay) m t = evalDeclSteps tp lay m t := by
    induction t generalizing m with
    | zero => rfl
    | succ t ih =>
      rw [WrelaVerify.evalParIRSteps, lowerToParIR_sound]
      exact ih _
  obtain ⟨law, hl, ok⟩ := parLawCert_sound _ _ _ h
  refine ⟨law, hl, ?_⟩
  intro t types path
  have ht := ok t types path
  dsimp only at ht
  rw [steps] at ht
  exact ht

/-- The named positive result is present in the concrete endpoint query.
    A missing declaration or an empty result list cannot satisfy this claim. -/
theorem certifiedLaw_observed (tp : TypedDeclProg) (lay : SoaLayout) (name : String)
    (cert : ParLawCert) (h : checkParLawCert (lowerToParIR tp lay) name cert = true) (t : Nat) :
    (name, true) ∈ evalLaws tp lay (evalDeclSteps tp lay (initDeclMem tp lay) t) := by
  obtain ⟨law, hl, ok⟩ := declaredSumLaw_sound tp lay name cert h
  have member : law ∈ tp.laws.filter (·.name == name) := by simp [hl]
  obtain ⟨mem, eq⟩ := List.mem_filter.mp member
  rw [← List.zipIdx_map_fst 0 tp.laws] at mem
  obtain ⟨⟨l,i⟩, hin, he⟩ := List.mem_map.mp mem
  change l = law at he
  subst l
  refine List.mem_map.mpr ⟨(law,i),hin, Prod.ext (beq_iff_eq.mp eq) ?_⟩
  exact ok t (tp.raw.items.filterMap fun | .typeDecl d => some d | _ => none)
    ("law:" ++ law.name ++ "#" ++ toString i)

end WrelaVerify

namespace WrelaVerify.ExecutionPlan
open WrelaCore WrelaLang WrelaIR WrelaBackends

/-- External continuation includes both rings. Backend scratch is private. -/
def sameFrame (a b : Mem) : Bool :=
  a.state == b.state && a.input == b.input && a.output == b.output

inductive Failure where
  | schedule (reason : String)
  | divergence (stage : String) (actual expected : Mem)

/-- The direct worker's transition validator. All execution starts at the
    same external checkpoint. The typed successor owns the continuation. -/
def checkCommit (tp : TypedDeclProg) (lay : SoaLayout) (s : ScheduledPar)
    (code : WasmModV2) (budget : Nat) (before : Mem) : Except Failure Mem :=
  let expected := (evalDeclStep tp lay before).1
  match s.step before with
  | .error reason => .error (.schedule reason)
  | .ok next =>
    if sameFrame next expected then
      let tick := (tickLens.read before).map BitVec.toNat |>.getD 0
      let wasm := evalDecoded code lay.memLayout before tick budget
      if sameFrame wasm expected then .ok expected
      else .error (.divergence "AuditWasm" wasm expected)
    else .error (.divergence "Scheduled ParIR" next expected)

def observation (m : Mem) := (m.state,m.input,m.output)

private theorem sameFrame_eq (a b : Mem) (h : sameFrame a b = true) :
    observation a = observation b := by
  simp only [sameFrame,Bool.and_eq_true,beq_iff_eq] at h
  exact Prod.ext h.1.1 (Prod.ext h.1.2 h.2)

/-- Translation validation, scoped to a successful commit and its actual
    input. This binds the checked source, schedule and emitted binary to
    equal byte observations. It makes no claim that any other run succeeds. -/
theorem checkCommit_sound (src : ByteArray) (tp : TypedDeclProg) (lay : SoaLayout)
    (plan : ExecutionPlan) (s : ScheduledPar) (code : WasmModV2) (before after : Mem)
    (checked : checkSource src = .ok tp) (layout : buildSoaLayout tp = some lay)
    (built : build tp lay = .ok plan) (scheduled : plan.executable? = some s)
    (decoded : decodeAuditWasmV2 (encodeWasmV2 plan.wasm) = some code)
    (passed : checkCommit tp lay s code plan.loopBudget before = .ok after) :
    compileSource src = .ok plan ∧ s.references = [] ∧ code = plan.wasm ∧
    after = (evalDeclStep tp lay before).1 ∧
    (∃ next, s.step before = .ok next ∧ observation next = observation after) ∧
    observation (evalDecoded plan.wasm lay.memLayout before
      ((tickLens.read before).map BitVec.toNat |>.getD 0) plan.loopBudget) = observation after := by
  have accepted : compileSource src = .ok plan := by simp [compileSource,checked,layout,built]
  have actual := Option.some.inj (decoded.symm.trans (emitted_artifacts src plan accepted).2.2.1)
  have noDelegation := (emitted_schedule src plan accepted)
  obtain ⟨t, ht, href⟩ := noDelegation
  have eq := Option.some.inj (scheduled.symm.trans ht)
  subst t
  refine ⟨accepted,href,actual,?_⟩
  subst code
  unfold checkCommit at passed
  dsimp only at passed
  split at passed <;> try contradiction
  rename_i next hstep
  split at passed <;> try contradiction
  rename_i hpar
  split at passed <;> try contradiction
  rename_i hwasm
  injection passed with he
  subst after
  exact ⟨rfl,⟨next,hstep,sameFrame_eq _ _ hpar⟩,sameFrame_eq _ _ hwasm⟩

end WrelaVerify.ExecutionPlan
