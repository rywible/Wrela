/- The scalar register sequence used in Wasm loops and tails. The
   instruction and stack semantics include the final local.set. -/
import WrelaVerify.Registers
import WrelaVerify.WordRegion

namespace WrelaVerify.Regs
open WrelaIR WrelaIR.WordRegion WrelaIR.LaneCheck WrelaVerify.LineRegs
open WrelaBackends WrelaBackends.WordCode
open WrelaCore (MemoryLayout Mem)
open Rank

variable (layout : MemoryLayout) (sub loopF : ClockGate.Sequence)
  (stack locals : List WasmValV2) (m : Mem) (base state axis : Nat)

theorem run_append (xs ys : List WasmInstrV2) (st : WasmStateV2) :
    evalWasmSeqWith layout sub loopF (xs ++ ys) st =
      evalWasmSeqWith layout sub loopF ys (evalWasmSeqWith layout sub loopF xs st) := by
  induction xs generalizing st with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.cons_append,evalWasmSeqWith]
    split
    · rename_i done
      cases ys with
      | nil => rfl
      | cons => rw [evalWasmSeqWith,ite_eq_left done]
    · exact ih _

def atReg (loc : List WasmValV2) (j : Nat) (x : Word) :=
  loc.getD (2+j) (.i32 0) = .i32 x

def WasmReady (s : Registers) (loc : List WasmValV2) (inputs : List Nat) (start i : Nat) :=
  ∀ j, Seen inputs start i j → atReg loc j (s j)

theorem wasm_value {op : WordOp} (s : Registers) (arith : arithmetic op)
    (ready : ∀ j ∈ operands op, atReg locals j (s j))
    {value : Word} (val : some value = compute s op) :
    evalWasmSeqWith layout sub loopF (wasmOp base axis op) ⟨stack,locals,m,.normal⟩ =
      ⟨.i32 value :: stack,locals,m,.normal⟩ := by
  cases op <;> simp only [arithmetic] at arith <;> try contradiction
  all_goals rw [Option.some.inj val]
  case literal =>
    simp [wasmOp,evalWasmSeqWith,evalWasmInstrWith]
  case binary =>
    exact WordCode.scalar_binary layout sub loopF stack locals m _ _ _ _ _ _ _ _
      (ready _ (by simp [operands])) (ready _ (by simp [operands]))
  case choose =>
    exact WordCode.scalar_choose layout sub loopF stack locals m _ _ _ _ _ _ _ _
      (ready _ (by simp [operands])) (ready _ (by simp [operands])) (ready _ (by simp [operands]))


theorem wasm_exec (s : Registers) (inputs : List Nat) (start i : Nat) (ops : List WordOp)
    (ok : straight inputs start i ops) (steps : Follows (lane s) i ops)
    (ready : WasmReady s locals inputs start i)
    (room : 2+i+ops.length ≤ locals.length) :
    ∃ out : List WasmValV2, WasmReady s out inputs start (i+ops.length) ∧
      out.length = locals.length ∧
      (∀ j d, (j < 2+i ∨ 2+i+ops.length ≤ j) → out.getD j d = locals.getD j d) ∧
      evalWasmSeqWith layout sub loopF (wasmCode base state axis i ops)
        ⟨stack,locals,m,.normal⟩ = ⟨stack,out,m,.normal⟩ := by
  induction ops generalizing i locals with
  | nil => exact ⟨locals,ready,rfl,fun _ _ _ => rfl,rfl⟩
  | cons op ops ih =>
    obtain ⟨arith,addr,valid⟩ := reads ok
    obtain ⟨eq,tail⟩ := steps
    rw [List.length_cons] at room
    let next := listSetAt locals (2+i) (.i32 (s i))
    have length : next.length = locals.length := listSetAt_length _ _ _
    have value := wasm_value layout sub loopF stack locals m base axis s arith
      (fun j hj => ready _ (addr j hj)) (value := s i) eq
    have bind : evalWasmSeqWith layout sub loopF (bindWasm base state axis false op i)
        ⟨stack,locals,m,.normal⟩ = ⟨stack,next,m,.normal⟩ := by
      simp only [bindWasm,Bool.false_eq_true,ite_false,List.append_nil,run_append,value]
      rfl
    have new : WasmReady s next inputs start (i+1) := by
      intro j seen
      by_cases same : j = i
      · subst j; exact listSetAt_getD _ _ _ _ (by omega)
      · unfold atReg next
        rw [listSetAt_getD_ne _ _ _ _ _ (by omega)]
        exact ready j ⟨by have := seen.1; omega,seen.2⟩
    obtain ⟨out,bound,size,stable,run⟩ := ih next _ valid tail new (by omega)
    rw [List.length_cons,show i+(ops.length+1) = i+1+ops.length by omega]
    refine ⟨out,bound,size.trans length,?_,?_⟩
    · intro j d outside
      rw [stable j d (by omega)]
      exact listSetAt_getD_ne _ _ _ _ _ (by omega)
    · rw [wasmCode,run_append,bind,run]

theorem Block.wasm {ops : List WordOp} {b : LaneBlock} {k : Nat}
    (checked : Block ops b k) (initial : Registers)
    (given : ∀ j ∈ b.inputs, atReg locals j (initial j))
    (room : 2+b.start+b.count ≤ locals.length) :
    ∃ out : List WasmValV2,
      b.outputs.map (fun j => (out.getD (2+j) (.i32 0)).asI32.toInt) =
        ranked8 k (b.inputs.map (signed (lane initial))) ∧
      out.length = locals.length ∧
      (∀ j d, (j < 2+b.start ∨ 2+b.start+b.count ≤ j) → out.getD j d = locals.getD j d) ∧
      evalWasmSeqWith layout sub loopF (wasmCode base state axis b.start (code ops b))
        ⟨stack,locals,m,.normal⟩ = ⟨stack,out,m,.normal⟩ := by
  obtain ⟨s,pre,steps,correct⟩ := checked.run initial
  have beginReady : WasmReady s locals b.inputs b.start b.start := by
    intro j seen
    have mem := seen.2.resolve_left (Nat.not_le.mpr seen.1)
    rw [pre j seen.1]
    exact given j mem
  obtain ⟨out,final,size,stable,run⟩ := wasm_exec layout sub loopF stack locals m base state axis
    _ _ _ _ _ checked.order steps beginReady (by rwa [checked.size])
  rw [checked.size] at final stable
  refine ⟨out,?_,size,stable,run⟩
  rw [← correct]
  refine List.map_congr_left (fun j hj => ?_)
  have range := checked.outputs j hj
  have got := final j ⟨range.2,.inl range.1⟩
  unfold atReg at got
  rw [got]
  rfl
end WrelaVerify.Regs