import WrelaLang.DeclSpanParse
import WrelaIR.ParSchedules
import WrelaBackends.WasmSound
import WrelaVerify.ParLawVerify
import WrelaVerify.DirectSource

namespace WrelaVerify
open WrelaCore WrelaLang WrelaIR WrelaBackends

abbrev ScheduleBundle := List TuneDecl

structure CompiledCartridge where
  typedProg : TypedDeclProg
  layout : SoaLayout
  schedule : ScheduleBundle

namespace CompiledCartridge

def manifest (c : CompiledCartridge) := buildCartridgeManifest c.typedProg c.layout
def parProg (c : CompiledCartridge) :=
  (applyTuneSchedule (lowerToParIR c.typedProg c.layout) c.schedule).1
def wasm (c : CompiledCartridge) := lowerParToWasmV2 c.parProg
def wasmBytes (c : CompiledCartridge) := encodeWasmV2 c.wasm
def gpu (c : CompiledCartridge) := lowerParToWgsl c.parProg
def direct (c : CompiledCartridge) := Direct.check c.parProg

def supported (c : CompiledCartridge) : Bool :=
  wasmV2ExactFrag c.parProg && wfWasmV2 c.wasm &&
    c.parProg.layout.columns.all (fun col => decide (0 < col.elemBytes)) &&
    (lowerParToWgslChecked c.parProg).isSome && c.direct.toOption.isSome

theorem step (c : CompiledCartridge) (m : Mem) :
    evalParIR c.parProg m = some (evalDeclStep c.typedProg c.layout m) :=
  (applyTuneSchedule_preserves_evalParIR_fuel _ c.schedule m 1023).trans
    (lowerToParIR_sound c.typedProg c.layout m)

end CompiledCartridge

def compileWrelaV2 (src : ByteArray) (sched : ScheduleBundle) : CheckM CompiledCartridge :=
  match declSpanParse src with
  | .error d => .error d
  | .ok (raw, _) =>
    match elabDeclProg raw with
    | .error d => .error d
    | .ok tp =>
      match buildSoaLayout tp with
      | none => .error { code := "layout", span := tp.span, message := "Cannot allocate world layout" }
      | some lay =>
        let c : CompiledCartridge := ⟨tp, lay, sched⟩
        if c.supported then .ok c
        else .error { code := "lower", span := tp.span, message := "No exact direct lowering for this program" }

def evalDeclSteps (p : TypedDeclProg) (lay : SoaLayout) (m : Mem) : Nat → Mem
  | 0 => m
  | n+1 => evalDeclSteps p lay (evalDeclStep p lay m).1 n

/-- Pick an independent, valid workgroup order at each dispatch round. -/
def evalWgslParTicks (g : ParWgslModule) (order : Nat → List (List Nat)) (m : Mem) : Nat → Mem
  | 0 => m
  | n+1 =>
    match evalParWgslPerm g (order n) m 1024 with
    | none => m
    | some (next, _) => evalWgslParTicks g order next n

private theorem tickParity (c : CompiledCartridge)
    (cols : ∀ col ∈ c.parProg.layout.columns, 0 < col.elemBytes)
    (order : Nat → List (List Nat)) (valid : ∀ i, WgPermsValid c.gpu (order i))
    (m : Mem) (n : Nat) :
    let result := evalDeclSteps c.typedProg c.layout m n
    WrelaBackends.evalParIRSteps c.parProg m n = result ∧
    evalWgslParTicks c.gpu order m n = result := by
  induction n generalizing m with
  | zero => exact ⟨rfl, rfl⟩
  | succ n ih =>
    have gpuStep : evalParWgslPerm c.gpu (order n) m 1024 = some (evalDeclStep c.typedProg c.layout m) :=
      (parToWgsl_matches_evalParIR c.parProg _ m 1024 cols (valid n)).trans (c.step m)
    simp only [WrelaBackends.evalParIRSteps, evalWgslParTicks, gpuStep, c.step, evalDeclSteps]
    exact ih _

/-- Every accepted source has a decoded direct shader whose state-word
    stores implement a full source step in any legal invocation order.
    The last conjunct retains the separate pass-permutation model. -/
theorem wrela_v2_end_to_end_sound (src : ByteArray) (sched : ScheduleBundle)
    (c : CompiledCartridge) (accepted : compileWrelaV2 src sched = .ok c) :
    decodeAuditWasmV2 c.wasmBytes = some c.wasm ∧ passesBinaryAuditV2 c.wasmBytes = true ∧
    (∃ d, c.direct = .ok d ∧ decodeWgslText (emitWgslText d.shader) = some d.shader ∧
      wgslTextZeroFloatAudit (emitWgslText d.shader) = true ∧
      ∀ m, Mem.WFLayout c.manifest.layout m → ∀ orders, Shader.Orders d.passes orders →
        Shader.executeText (emitWgslText d.shader) (Shader.gridOrders d orders) (Shader.view m) =
          some (Shader.view (evalDeclStep c.typedProg c.layout m).1)) ∧
    (lowerParToScalarIR c.parProg).body.wf = true ∧
    (∀ name cert, checkParLawCert c.parProg name cert = true → ParLawCertValid c.parProg name) ∧
    (∀ alt m, evalParIR { c with schedule := alt }.parProg m = evalParIR c.parProg m) ∧
    ∀ m, Mem.WFLayout c.manifest.layout m → ∀ n order, (∀ i, WgPermsValid c.gpu (order i)) →
      let result := evalDeclSteps c.typedProg c.layout m n
      WrelaBackends.evalParIRSteps c.parProg m n = result ∧
      evalWasmV2Ticks c.wasm c.manifest.layout m n = result ∧
      evalWgslParTicks c.gpu order m n = result := by
  have ok : c.supported = true := by
    unfold compileWrelaV2 at accepted
    split at accepted <;> try contradiction
    split at accepted <;> try contradiction
    split at accepted <;> try contradiction
    dsimp only at accepted
    split at accepted <;> try contradiction
    cases accepted
    assumption
  simp only [CompiledCartridge.supported, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at ok
  obtain ⟨⟨⟨⟨exactFrag, wf⟩, cols⟩, _⟩, hd⟩ := ok
  have binary := decode_encode_wasmV2 c.wasm wf
  obtain ⟨d, hd⟩ := Option.isSome_iff_exists.mp hd
  have code : c.direct = .ok d := by
    cases h : c.direct <;> rw [h] at hd <;> cases hd
    rfl
  refine ⟨binary.1, binary.2,
    ⟨d, code, decode_emit_wgsl d.shader d.wf, wgsl_text_zero_float d.shader d.wf, ?_⟩,
    lowerParToScalarIR_wf _, parLawCert_sound _, fun alt m => applyTuneSchedule_sem_invariant _ alt _ m, ?_⟩
  · intro m hm orders ord
    rw [Shader.emitted_tick (p := c.parProg) code exactFrag ord m hm,c.step]
    rfl
  intro m hm n order valid
  have parity := tickParity c cols order valid m n
  exact ⟨parity.1, (lowerParToWasmV2_matches_evalParIRSteps c.parProg exactFrag n m hm).trans parity.1, parity.2⟩

end WrelaVerify

namespace WrelaVerify
open WrelaCore WrelaLang WrelaIR WrelaBackends

/-- Load a complete replacement input segment at each external step.
    Observe every commit, including output and the remaining input queue. -/
def commitTrace (step : Mem → Mem) (m : Mem) : List ByteArray → List Mem
  | [] => []
  | frame :: rest =>
    let next := step {m with input := frame}
    next :: commitTrace step next rest

theorem loadInput_wf (l : MemoryLayout) (m : Mem) (h : Mem.WFLayout l m)
    (frame : ByteArray) (size : (byteList frame).length = l.inputBytes) :
    Mem.WFLayout l {m with input := frame} := by
  intro seg
  have hs := h seg
  cases seg <;> first | exact size | exact hs

/-- Decode the actual artifact and compare every committed memory under a
    changing tape. This theorem is scoped to the proved Wasm fragment. -/
theorem decodedWasm_commitTrace (c : CompiledCartridge) (h : c.supported = true)
    (frames : List ByteArray)
    (sizes : ∀ frame ∈ frames, (byteList frame).length = c.parProg.layout.memLayout.inputBytes)
    (m : Mem) (hm : Mem.WFLayout c.parProg.layout.memLayout m) :
    (decodeAuditWasmV2 c.wasmBytes).map (fun wasm =>
      commitTrace (fun x => evalWasmV2Step wasm c.parProg.layout.memLayout x
        ((tickLens.read x).map BitVec.toNat |>.getD 0)) m frames) =
    some (commitTrace (fun x => (evalDeclStep c.typedProg c.layout x).1) m frames) := by
  simp only [CompiledCartridge.supported, Bool.and_eq_true] at h
  obtain ⟨⟨⟨⟨frag, wf⟩, _⟩, _⟩, _⟩ := h
  rw [CompiledCartridge.wasmBytes, (decode_encode_wasmV2 c.wasm wf).1, Option.map_some]
  congr 1
  induction frames generalizing m with
  | nil => rfl
  | cons f fs ih =>
    let x := { m with input := f }
    have hx := loadInput_wf _ m hm f (sizes f (List.mem_cons_self ..))
    obtain ⟨hw, he⟩ := lowerParToWasmV2_matches_evalParIR c.parProg frag x hx
    have eq := congrArg Prod.fst (Option.some.inj (he.symm.trans (c.step x)))
    simp only [commitTrace, CompiledCartridge.wasm]
    dsimp only at eq
    erw [ih (fun g hg => sizes g (List.mem_cons_of_mem _ hg)) _ hw, eq]

/-- The addressable state words produced at every commit. Direct shaders
    in this fragment have no input loads. A changing frame can therefore
    be installed without changing the initial state binding for that tick. -/
def shaderTrace (text : String) (orders : Nat → List (List Shader.Word)) (m : Shader.Heap) :
    Nat → Option (List Shader.Heap)
  | 0 => some []
  | n+1 => do
    let next ← Shader.executeText text (orders n) m
    let rest ← shaderTrace text orders next n
    return next :: rest

theorem decodedWgsl_commitTrace (c : CompiledCartridge) (h : c.supported = true)
    (code : Direct.Program) (compiled : c.direct = .ok code)
    (frames : List ByteArray)
    (sizes : ∀ frame ∈ frames, (byteList frame).length = c.parProg.layout.memLayout.inputBytes)
    (m : Mem) (hm : Mem.WFLayout c.parProg.layout.memLayout m)
    (orders : Nat → List (List Shader.Word)) (valid : ∀ i, Shader.Orders code.passes (orders i)) :
    shaderTrace (emitWgslText code.shader) (fun i => Shader.gridOrders code (orders i))
      (Shader.view m) frames.length =
    some ((commitTrace (fun x => (evalDeclStep c.typedProg c.layout x).1) m frames).map Shader.view) := by
  simp only [CompiledCartridge.supported,Bool.and_eq_true] at h
  have frag := h.1.1.1.1
  induction frames generalizing m with
  | nil => rfl
  | cons f fs ih =>
    let x := {m with input := f}
    have hx := loadInput_wf _ m hm f (sizes f (List.mem_cons_self ..))
    obtain ⟨hw,he⟩ := lowerParToWasmV2_matches_evalParIR c.parProg frag x hx
    have eq := congrArg Prod.fst (Option.some.inj (he.symm.trans (c.step x)))
    have next : Mem.WFLayout c.parProg.layout.memLayout (evalDeclStep c.typedProg c.layout x).1 :=
      eq ▸ hw
    have step := Shader.emitted_tick (p := c.parProg) compiled frag (valid fs.length) x hx
    rw [c.step,Option.map_some,show Shader.view x = Shader.view m from rfl] at step
    rw [List.length_cons, shaderTrace, step, commitTrace, List.map_cons]
    simp only [Option.bind_eq_bind,Option.bind_some]
    rw [ih (fun g hg => sizes g (List.mem_cons_of_mem _ hg)) _ next]
    rfl

end WrelaVerify
