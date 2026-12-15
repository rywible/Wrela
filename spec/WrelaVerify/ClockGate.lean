/- Relate the actual clock branches to the typed dynamics on the entering
   u32 tick. No theorem in this module authorizes extending time past wrap. -/
import WrelaVerify.WordRegion
import WrelaVerify.DirectMachine
import WrelaBackends.WasmLoops

namespace WrelaVerify.ClockGate
open WrelaCore WrelaLang WrelaIR WrelaIR.WordRegion WrelaBackends WrelaBackends.WordCode

theorem source (p : ParProg) (d : TypedDynamicsDecl) (r : WordRegion)
    (checked : dynamicsClock p d = .ok (r.period,r.startTick)) (m : Mem) (tick : Nat) :
    r.validClock = true ∧ clockFiresAt p.prog.env p.types p.layout m tick (.clk d.clk) = r.fires tick := by
  cases h : p.prog.env.findClock d.clk with
  | none => simp [dynamicsClock,clockPeriod,h,CheckM.fail,Bind.bind,Except.bind] at checked
  | some ck =>
    cases ck <;> simp [dynamicsClock,clockPeriod,h,CheckM.fail,Bind.bind,Except.bind,pure,Except.pure] at checked
    case delayClock n =>
      split at checked <;> try contradiction
      rename_i bounds
      simp only [Except.ok.injEq,Prod.mk.injEq] at checked
      obtain ⟨a,b⟩ := checked
      simp [WordRegion.validClock,clockFiresAt,clockFiresAtFuel,h,WordRegion.fires,
        ← a,← b,Nat.ne_of_gt bounds.1,bounds.2,Nat.mod_one]
    all_goals try
      obtain ⟨period,delay⟩ := checked
      simp [WordRegion.validClock,clockFiresAt,clockFiresAtFuel,h,WordRegion.fires,← period,← delay,Nat.mod_one]

private theorem mask (r : WordRegion) (checked : r.validClock = true)
    (h : r.startTick = 0) (x : BitVec 32) :
    r.period-1 < 2^32 ∧
    (x &&& BitVec.ofNat 32 (r.period - 1) = 0#32 ↔ r.fires x.toNat = true) := by
  simp [WordRegion.validClock,h] at checked
  simp [WordRegion.fires,h,← BitVec.toNat_inj,BitVec.toNat_and]
  have bound : r.period-1 < 4294967296 := by omega
  refine ⟨bound, ?_⟩
  rw [Nat.mod_eq_of_lt bound]
  have pow : ∃ k, r.period = 2^k := by
    rcases checked with e|e|e|e
    · exact ⟨0,e⟩
    · exact ⟨2,e⟩
    · exact ⟨4,e⟩
    · exact ⟨6,e⟩
  obtain ⟨k,e⟩ := pow
  rw [e,Nat.and_two_pow_sub_one_eq_mod]

private theorem delay (r : WordRegion) (checked : r.validClock = true)
    (pos : 0 < r.startTick) :
    r.period = 1 ∧ r.startTick < 2^32 := by
  simpa [WordRegion.validClock,Nat.ne_of_gt pos] using checked

theorem shader (r : WordRegion) (checked : r.validClock = true)
    (id : Shader.Word) (m : Shader.Heap) (env : Shader.Locals) (e : WgslExpr)
    (x : Shader.Word) (tick : Shader.eval id m env e = some x) :
    Shader.test id m env (clockGuard r e) = some (r.fires x.toNat) := by
  unfold clockGuard
  split
  · rename_i h
    obtain ⟨p,limit⟩ := delay r checked h
    simp [Shader.test,Shader.eval,Shader.compareWords,tick,limit,
      WordRegion.fires,p,Nat.mod_one,BitVec.le_def,Nat.mod_eq_of_lt limit]
  · rename_i h
    obtain ⟨limit,equiv⟩ := mask r checked (by omega) x
    simp [Shader.test,Shader.eval,Shader.compareWords,tick,limit]
    exact Bool.eq_iff_iff.mpr (by simpa only [beq_iff_eq] using equiv)

abbrev Sequence := List WasmInstrV2 → WasmStateV2 → WasmStateV2

theorem wasm (r : WordRegion) (checked : r.validClock = true)
    (L : MemoryLayout) (sub loopEval : Sequence) (body : List WasmInstrV2)
    (stack locals : List WasmValV2) (m : Mem) (x : BitVec 32)
    (s : WasmStateV2) (entry : s = ⟨stack, .i32 x :: locals, m, .normal⟩)
    (empty : sub [] s = s) (done : (sub body s).ctrl = .normal) :
    evalWasmSeqWith L sub loopEval (wasmGate r body) s =
      if r.fires x.toNat then
        if r.always then evalWasmSeqWith L sub loopEval body s else sub body s
      else s := by
  subst s
  unfold wasmGate
  split
  · rename_i h
    obtain ⟨p,limit⟩ := delay r checked h
    by_cases go : r.startTick ≤ x.toNat
    all_goals
      simp [evalWasmSeqWith,evalWasmInstrWith,WasmValV2.asI32,BitVec.ofInt_toInt,
        WordRegion.always,WordRegion.fires,p,Nat.ne_of_gt h,Nat.mod_one,
        Nat.mod_eq_of_lt limit,go,empty,done]
  · rename_i h
    have zero : r.startTick = 0 := by omega
    obtain ⟨_,eq⟩ := mask r checked zero x
    split
    · rename_i p
      rw [beq_iff_eq] at p
      simp [WordRegion.always,WordRegion.fires,p,zero,Nat.mod_one]
    · rename_i p
      cases go : r.fires x.toNat
      · have ne := mt eq.mp (by simp [go])
        simp [evalWasmSeqWith,evalWasmInstrWith,WasmValV2.asI32,ne,empty]
      · have e := eq.mpr go
        simp [evalWasmSeqWith,evalWasmInstrWith,WasmValV2.asI32,WordRegion.always,p,e,done]

/-- Actual WGSL tick expression in both resident substeps. The memory
    binding addresses word zero, and addition is modulo 2^32. -/
theorem shader_tick (r : WordRegion) (checked : r.validClock = true)
    (id : Shader.Word) (heap : Shader.Heap) (env : Shader.Locals)
    (x : Shader.Word) (tick : heap 0#32 = some x) (second : Bool) :
    Shader.test id heap env (clockGuard r
      (.binop .add (.index "seg_state" (.litU32 0)) (.litU32 (if second then 1 else 0)))) =
    some (r.fires (x + (if second then 1 else 0)).toNat) := by
  apply shader _ checked
  cases second <;> simp [Shader.eval,tick]

theorem agreement (p : ParProg) (d : TypedDynamicsDecl) (r : WordRegion)
    (checked : dynamicsClock p d = .ok (r.period,r.startTick))
    (sub loopEval : Sequence) (body : List WasmInstrV2)
    (stack locals : List WasmValV2) (m : Mem) (x : BitVec 32)
    (s : WasmStateV2) (entry : s = ⟨stack, .i32 x :: locals, m, .normal⟩)
    (empty : sub [] s = s) (done : (sub body s).ctrl = .normal)
    (id : Shader.Word) (heap : Shader.Heap) (env : Shader.Locals)
    (e : WgslExpr) (tick : Shader.eval id heap env e = some x) :
    let active := clockFiresAt p.prog.env p.types p.layout m x.toNat (.clk d.clk)
    active = r.fires x.toNat ∧
    Shader.test id heap env (clockGuard r e) = some active ∧
    evalWasmSeqWith p.layout.memLayout sub loopEval (wasmGate r body) s =
      if active then
        if r.always then evalWasmSeqWith p.layout.memLayout sub loopEval body s else sub body s
      else s := by
  obtain ⟨valid,enabled⟩ := source p d r checked m x.toNat
  dsimp only
  rw [enabled]
  exact ⟨rfl,shader r valid id heap env e x tick,wasm r valid _ _ _ body stack locals m x s entry empty done⟩

end WrelaVerify.ClockGate