import WrelaVerify.PlanLowering

namespace WrelaVerify
open WrelaLang WrelaCore WrelaIR WrelaBackends

namespace ExecutionPlan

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
    obtain ⟨⟨⟨hw,hg⟩,_⟩,_⟩ := wf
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
    obtain ⟨s, hs⟩ := Option.isSome_iff_exists.mp wf.1.2
    exact ⟨s,hs,s.no_shared_kernel⟩
  · contradiction

theorem lane_checked {tp : TypedDeclProg} {lay : SoaLayout} {plan : ExecutionPlan}
    (accepted : build tp lay = .ok plan) {r : WordRegion} (region : r ∈ plan.regions)
    {b : LaneBlock} (block : b ∈ r.blocks) :
    LaneCheck.check r.ops.toArray b = true := by
  unfold build at accepted
  split at accepted <;> try contradiction
  split at accepted <;> try contradiction
  rename_i ok
  cases accepted
  have valid := (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp ok).2).1
  have certified := List.all_eq_true.mp valid r region
  unfold LaneCheck.region at certified
  split at certified
  · rename_i empty
    rw [List.isEmpty_iff.mp empty] at block
    cases block
  · exact List.all_eq_true.mp certified _ block

theorem rank_intervals {tp : TypedDeclProg} {lay : SoaLayout} {plan : ExecutionPlan}
    (accepted : build tp lay = .ok plan) :
    WordCode.Interval.verified plan.wasm plan.shader plan.regions = true := by
  unfold build at accepted
  split at accepted <;> try contradiction
  split at accepted <;> try contradiction
  rename_i ok
  cases accepted
  exact (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp ok).2).2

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

/-- Only the entering frame is shared. For a large layout, issue the
    independent model evaluations before waiting for either result. No
    evaluation starts from another model's proposed successor. -/
def independent {α : Type} (lay : SoaLayout) (compute : Unit → α) : Task α :=
  if lay.memLayout.stateBytes ≥ 65536 then Task.spawn compute else Task.pure (compute ())

theorem independent_get {α : Type} (lay : SoaLayout) (compute : Unit → α) :
    (independent lay compute).get = compute () := by
  unfold independent
  split <;> rfl

/-- Re-elaborate the immutable source in the child task for large raw
    comparisons. Otherwise the two interpreters contend on the atomic
    reference counts of the same expression nodes at every edge. -/
def replayTyped (src : ByteArray) (before : Mem) : Option Mem := do
  let tp ← (checkSource src).toOption
  let lay ← buildSoaLayout tp
  return (evalDeclStep tp lay before).1

/-- The large-world raw comparison uses an independently elaborated
    program tree. Keep this immutable input once per worker source, so
    each interpreter has its own nodes and no proposed memory is shared. -/
def rawProgram (src : ByteArray) : Option (TypedDeclProg × SoaLayout) := do
  let tp ← (checkSource src).toOption
  let lay ← buildSoaLayout tp
  return (tp,lay)

def replayPrepared (checked : Option (TypedDeclProg × SoaLayout)) (before : Mem) : Option Mem :=
  checked.map fun (tp,lay) => (evalDeclStep tp lay before).1

theorem replayPrepared_eq (src : ByteArray) (before : Mem) :
    replayPrepared (rawProgram src) before = replayTyped src before := by
  simp only [rawProgram, replayPrepared, replayTyped]
  cases (checkSource src).toOption with
  | none => rfl
  | some tp =>
    dsimp only [Bind.bind, Option.bind]
    cases buildSoaLayout tp <;> rfl

theorem replayTyped_eq (src : ByteArray) (tp : TypedDeclProg) (lay : SoaLayout)
    (before : Mem) (checked : checkSource src = .ok tp) (built : buildSoaLayout tp = some lay) :
    replayTyped src before = some (evalDeclStep tp lay before).1 := by
  simp [replayTyped, checked, built]

-- The compiler otherwise sinks the Wasm task into the success arm of
-- the schedule match. Make both tasks arguments of the join boundary.
@[noinline] private def joinChecks (par : Task (Except String Mem)) (audit : Task Mem)
    (expected : Mem) : Except Failure Mem :=
  match par.get with
  | .error reason => .error (.schedule reason)
  | .ok next =>
    if sameFrame next expected then
      let wasm := audit.get
      if sameFrame wasm expected then .ok expected
      else .error (.divergence "AuditWasm" wasm expected)
    else .error (.divergence "Scheduled ParIR" next expected)

def parallelCheck (tp : TypedDeclProg) (lay : SoaLayout) (s : ScheduledPar)
    (code : WasmModV2) (budget : Nat) (before : Mem) : Except Failure Mem :=
  let l := lay.memLayout
  let tick := (tickLens.read before).map BitVec.toNat |>.getD 0
  joinChecks (independent lay fun _ => s.step before)
    (independent lay fun _ => evalDecoded code l before tick budget)
    (evalDeclStep tp lay before).1

/-- Preserve the exact failure stage, diagnostic data and every byte
    of the committed successor, including on a divergent execution. -/
@[csimp] theorem parallelCheck_eq : checkCommit = parallelCheck := by
  funext tp lay s code budget before
  simp only [parallelCheck, joinChecks, independent_get, checkCommit]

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
