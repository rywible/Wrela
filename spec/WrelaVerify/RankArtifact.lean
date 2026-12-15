/- A fragment belongs to one nested instruction list of the decoded
   module. Its execution precondition is the cut at that fragment. -/
import WrelaVerify.RegisterShader
import WrelaVerify.RegisterWasm

namespace WrelaVerify.RankArtifact
open WrelaIR WrelaLang WrelaBackends WrelaBackends.WordCode
open WrelaBackends.WordCode.Interval

variable {α : Type} {eq : α → α → Bool} {children : α → List (List α)}
  {xs ys : List α} {n : Nat}

inductive Inside (children : α → List (List α)) (needle : List α) : List α → Prop
  | here (pre post : List α) : Inside children needle (pre ++ needle ++ post)
  | body {program : List α} {op : α} {sub : List α} :
    op ∈ program → sub ∈ children op → Inside children needle sub → Inside children needle program

theorem head (exactEq : ∀ a b, eq a b → a = b) (found : starts eq xs ys) :
    ∃ post, ys = xs ++ post := by
  induction xs generalizing ys with
  | nil => exact ⟨ys,rfl⟩
  | cons x xs ih =>
    cases ys with
    | nil => contradiction
    | cons y ys =>
      have h := Bool.and_eq_true_iff.mp found
      obtain ⟨post,rfl⟩ := ih h.2
      rw [exactEq _ _ h.1]
      exact ⟨post,rfl⟩

theorem adjacent (exactEq : ∀ a b, eq a b → a = b) (found : localMatch eq xs ys) :
    ∃ pre post, ys = pre ++ xs ++ post := by
  induction ys with
  | nil => contradiction
  | cons y ys ih =>
    rcases Bool.or_eq_true_iff.mp found with first | later
    · obtain ⟨post,hit⟩ := head exactEq first
      exact ⟨[],post,hit⟩
    · obtain ⟨pre,post,rfl⟩ := ih later
      exact ⟨y :: pre,post,rfl⟩

theorem member (exactEq : ∀ a b, eq a b → a = b) (found : occurs eq children xs n ys) :
    Inside children xs ys := by
  induction n generalizing ys with
  | zero => contradiction
  | succ n ih =>
    rcases Bool.or_eq_true_iff.mp found with here | further
    · obtain ⟨pre,post,rfl⟩ := adjacent exactEq here
      exact .here pre post
    · obtain ⟨op,belongs,descend⟩ := List.any_eq_true.mp further
      obtain ⟨sub,inside,hit⟩ := List.any_eq_true.mp descend
      exact .body belongs inside (ih hit)

theorem wasm_eq (a b : WasmInstrV2) (h : sameWasm a b) : a = b := by
  unfold sameWasm at h
  split at h <;> simp_all

theorem shader_eq (a b : WgslStmt) (h : sameShader a b) : a = b := by
  unfold sameShader at h
  split at h <;> simp_all


variable {plan : ExecutionPlan} {g : WordRegion} {b : LaneBlock}
  {pass k : Nat} {src dst : ColRef} {tp : TypedDeclProg} {lay : SoaLayout}

structure Located (wasm : WasmModV2) (shader : WgslModule) (g : WordRegion)
    (pass : Nat) (b : LaneBlock) (k : Nat) : Prop where
  checked : Regs.Block g.ops b k
  room : 2 + b.start + b.count ≤ wasm.locals.length + 1
  wasmBody : Inside wasmBodies (wasmCode 0 0 0 b.start (Regs.code g.ops b)) wasm.body
  shaderBody : ∃ e, shader.entries[pass]? = some e ∧ e.name = s!"pass_{pass}" ∧
    Inside wgslBodies (shaderCode stateWord b.start (Regs.code g.ops b)) e.body

theorem locate (ok : ExecutionPlan.build tp lay = .ok plan)
    (slot : plan.regions[pass]? = some g) (block : b ∈ g.blocks)
    (node : b.op = .parTopK (.fin 8) k src dst) : Located plan.wasm plan.shader g pass b k := by
  have occ := ExecutionPlan.rank_intervals ok
  have pos : (g,pass) ∈ plan.regions.zipIdx := List.mk_mem_zipIdx_iff_getElem?.mpr slot
  have reg := List.all_eq_true.mp occ _ pos
  have nonempty : g.blocks.isEmpty = false := by simp [List.isEmpty_eq_false_iff, List.ne_nil_of_mem block]
  simp only [region,nonempty,Bool.false_eq_true,ite_false] at reg
  have found := List.all_eq_true.mp reg _ block
  simp only [check,node,Array.toList_extract,List.toList_toArray,List.extract_eq_take_drop,
    Nat.add_sub_cancel_left,Bool.and_eq_true,decide_eq_true_eq] at found
  obtain ⟨⟨⟨_,room⟩,wasm⟩,shader⟩ := found
  refine ⟨Regs.accepted ok (List.mem_of_getElem? slot) block node,by omega,member wasm_eq wasm,?_⟩
  cases h : plan.shader.entries[pass]? with
  | none => simp [h] at shader
  | some e =>
    rw [h] at shader
    have good := Bool.and_eq_true_iff.mp shader
    exact ⟨e,rfl,beq_iff_eq.mp good.1,member shader_eq good.2⟩

theorem lowered {source : ByteArray} (ok : ExecutionPlan.compileSource source = .ok plan) :
    ∃ p l, ExecutionPlan.build p l = .ok plan := by
  unfold ExecutionPlan.compileSource at ok
  split at ok <;> try contradiction
  split at ok <;> try contradiction
  exact ⟨_,_,ok⟩

theorem decoded {source : ByteArray} (ok : ExecutionPlan.compileSource source = .ok plan)
    (slot : plan.regions[pass]? = some g) (block : b ∈ g.blocks)
    (node : b.op = .parTopK (.fin 8) k src dst) :
    ∃ w s, decodeAuditWasmV2 (encodeWasmV2 plan.wasm) = some w ∧
      decodeWgslText (emitWgslText plan.shader) = some s ∧ Located w s g pass b k := by
  obtain ⟨shader,_,wasm,_⟩ := ExecutionPlan.emitted_artifacts _ _ ok
  obtain ⟨p,l,accepted⟩ := lowered ok
  exact ⟨plan.wasm,plan.shader,wasm,shader,locate accepted slot block node⟩

/-- The resident two-tick variant shares one straight-line body.
    Check the exact pass position and the following uniform barrier. -/
def atPass (pass : Nat) (needle : List WgslStmt) : WgslStmt → Bool
  | .forRange "pair_step" (.litU32 0) (.litU32 2) body =>
    match body[pass*2]?,body[pass*2+1]? with
    | some (.block statements),some .workgroupBarrier =>
      occurs sameShader wgslBodies needle 32 statements
    | _, _ => false
  | _ => false

def paired (shader : WgslModule) (pass : Nat) (ops : List WordOp) (b : LaneBlock) :=
  match shader.entries with
  | run :: _ => run.name == "pass_0" && run.wx == 256 && run.wy == 1 && run.wz == 1 &&
    run.body.any (atPass pass (shaderCode stateWord b.start (Regs.code ops b)))
  | [] => false

def pairedRanks (shader : WgslModule) (rs : List WordRegion) : Option Bool :=
  let pairs := rs.zipIdx.flatMap fun (r,i) => r.blocks.filterMap fun b =>
    match b.op with
    | .parTopK .. => some (paired shader i r.ops b)
    | _ => none
  if pairs.isEmpty then none else some (pairs.all id)

theorem pair_slot {shader : WgslModule}
    (slot : plan.regions[pass]? = some g) (block : b ∈ g.blocks)
    (node : b.op = .parTopK (.fin 8) k src dst)
    (ok : pairedRanks shader plan.regions = some true) :
    paired shader pass g.ops b = true := by
  simp only [pairedRanks] at ok
  split at ok <;> try contradiction
  have h := List.all_eq_true.mp (Option.some.inj ok)
  apply h (paired shader pass g.ops b)
  apply List.mem_flatMap.mpr
  refine ⟨(g,pass), List.mk_mem_zipIdx_iff_getElem?.mpr slot,?_⟩
  exact List.mem_filterMap.mpr ⟨b,block,by simp [node]⟩

theorem pair_decoded {shader : WgslModule} (wf : wellFormedWgsl shader)
    (slot : plan.regions[pass]? = some g) (block : b ∈ g.blocks)
    (node : b.op = .parTopK (.fin 8) k src dst)
    (ok : pairedRanks shader plan.regions = some true) :
    ∃ m run body program, decodeWgslText (emitWgslText shader) = some m ∧
      m.entries.head? = some run ∧ run.name = "pass_0" ∧ run.wx = 256 ∧ run.wy = 1 ∧ run.wz = 1 ∧
      WgslStmt.forRange "pair_step" (.litU32 0) (.litU32 2) body ∈ run.body ∧
      body[pass*2]? = some (.block program) ∧ body[pass*2+1]? = some .workgroupBarrier ∧
      Inside wgslBodies (shaderCode stateWord b.start (Regs.code g.ops b)) program := by
  have h := pair_slot slot block node ok
  unfold paired at h
  split at h <;> try contradiction
  rename_i run rest entries
  simp only [Bool.and_eq_true,beq_iff_eq] at h
  obtain ⟨⟨⟨⟨name,x⟩,y⟩,z⟩,body⟩ := h
  obtain ⟨op,mem,hit⟩ := List.any_eq_true.mp body
  unfold atPass at hit
  split at hit <;> try contradiction
  rename_i code
  split at hit <;> try contradiction
  rename_i loop before after
  exact ⟨shader,run,code,loop,decode_emit_wgsl shader wf,by rw [entries]; rfl,
    name,x,y,z,mem,before,after,member shader_eq hit⟩

/-- Whenever both instruction streams reach the checked cut with the
    same input words, their output registers agree on exactly the signed
    winners and padding. No assumption about the incoming stack suffix. -/
theorem Located.execute {wasm : WasmModV2} {shader : WgslModule}
    (hit : Located wasm shader g pass b k)
    (layout : WrelaCore.MemoryLayout) (sub loopF : ClockGate.Sequence)
    (stack locals : List WasmValV2) (mem : WrelaCore.Mem)
    (arity : locals.length = wasm.locals.length + 1) (id : BitVec 32)
    (heap : Shader.Heap) (env : Shader.Locals) (s : LineRegs.Registers)
    (inputs : ∀ i ∈ b.inputs, Regs.atReg locals i (s i) ∧ env s!"r{i}" = some (s i)) :
    ∃ w : List WasmValV2, ∃ e : Shader.Locals,
      evalWasmSeqWith layout sub loopF (wasmCode 0 0 0 b.start (Regs.code g.ops b))
        ⟨stack,locals,mem,.normal⟩ = ⟨stack,w,mem,.normal⟩ ∧
      (∀ rest, Shader.exec id (shaderCode stateWord b.start (Regs.code g.ops b) ++ rest) env heap =
        Shader.exec id rest e heap) ∧
      b.outputs.map (fun j => (w.getD (2+j) (.i32 0)).asI32.toInt) =
        ranked8 k (b.inputs.map (Rank.signed (Regs.lane s))) ∧
      b.outputs.map (fun j => (e s!"r{j}").map BitVec.toInt) =
        b.outputs.map (fun j => some (w.getD (2+j) (.i32 0)).asI32.toInt) := by
  obtain ⟨w,wins,_,_,runW⟩ := hit.checked.wasm layout sub loopF stack locals mem 0 0 0 s
    (fun i hi => (inputs i hi).1) (by rw [arity]; exact hit.room)
  obtain ⟨e,slots,_,runG⟩ := hit.checked.shader id heap env stateWord s
    (fun i hi => (inputs i hi).2)
  refine ⟨w,e,runW,runG,wins,?_⟩
  rw [slots,← wins,List.map_map]
  rfl
end WrelaVerify.RankArtifact