/- Array-backed locals for the decoded Wasm evaluator. All non-control
   arithmetic, SIMD and memory instructions still use the model itself. -/
import WrelaBackends.WasmCodec

namespace WrelaBackends.WasmRegs
open WrelaCore

private structure State where
  stack : List WasmValV2
  locals : Array WasmValV2
  mem : Mem
  ctrl : WasmCtrl

private def view (s : State) : WasmStateV2 := ⟨s.stack,s.locals.toList,s.mem,s.ctrl⟩

private def exitBlock (s : State) : State :=
  match s.ctrl with
  | .branch 0 => {s with ctrl := .normal}
  | .branch (d+1) => {s with ctrl := .branch d}
  | _ => s

private abbrev Run := List WasmInstrV2 → State → State
private abbrev Model := List WasmInstrV2 → WasmStateV2 → WasmStateV2

-- Keep operand order and the model's underflow behavior. These
-- operations refine the corresponding BitVec instructions by reduction.
@[inline] private def binary (s : State) (op : UInt32 → UInt32 → UInt32) : State :=
  match s.stack with
  | y :: x :: rest =>
    let v := op (UInt32.ofBitVec x.asI32) (UInt32.ofBitVec y.asI32)
    {s with stack := .i32 v.toBitVec :: rest}
  | _ => s

private def instr (l : MemoryLayout) (sub iter : Run) (s : State) : WasmInstrV2 → State
  | .block body => exitBlock (sub body s)
  | .loop body => iter body s
  | .ifElse t f =>
    match s.stack with
    | [] => s
    | c :: rest => exitBlock (sub (if c.asI32 != 0 then t else f) {s with stack := rest})
  | .i32Const v => {s with stack := .i32 v.toInt32.toBitVec :: s.stack}
  | .i32Add => binary s (· + ·)
  | .i32Sub => binary s (· - ·)
  | .i32Mul => binary s (· * ·)
  | .i32And => binary s (· &&& ·)
  | .i32Or => binary s (· ||| ·)
  | .i32Xor => binary s (· ^^^ ·)
  | .i32Shl => binary s (· <<< ·)
  | .i32ShrU => binary s (· >>> ·)
  | .localGet i => {s with stack := s.locals[i]?.getD (.i32 0) :: s.stack}
  | .localSet i =>
    match s.stack with
    | [] => s
    | x :: rest => {s with stack := rest, locals := s.locals.setIfInBounds i x}
  | .localTee i =>
    match s.stack with
    | [] => s
    | x :: _ => {s with locals := s.locals.setIfInBounds i x}
  | i =>
    let unchanged : Model := fun _ x => x
    let r := evalWasmInstrWith l unchanged unchanged ⟨s.stack,[],s.mem,s.ctrl⟩ i
    ⟨r.stack,s.locals,r.mem,r.ctrl⟩

private def sequence (l : MemoryLayout) (sub iter : Run) : Run
  | [], s => s
  | i :: rest, s =>
    if s.ctrl != .normal then s else sequence l sub iter rest (instr l sub iter s i)

private def repeatBody (sub : Run) : Nat → Run
  | 0, _, s => s
  | k+1, body, s =>
    let r := sub body s
    match r.ctrl with
    | .branch 0 => repeatBody sub k body {r with ctrl := .normal}
    | .branch (d+1) => {r with ctrl := .branch d}
    | _ => r

private def eval (l : MemoryLayout) (budget : Nat) : Nat → Run
  | 0, _, s => s
  | n+1, body, s => sequence l (eval l budget n) (repeatBody (eval l budget n) budget) body s

private def Refines (fast : Run) (slow : Model) : Prop :=
  ∀ body s, view (fast body s) = slow body (view s)

private theorem set_eq (xs : List WasmValV2) (i : Nat) (v : WasmValV2) :
    xs.set i v = listSetAt xs i v := by
  induction xs generalizing i with
  | nil => cases i <;> rfl
  | cons x xs ih => cases i with
    | zero => rfl
    | succ j => exact congrArg (x :: ·) (ih j)

private theorem exit_eq (s : State) :
    view (exitBlock s) = match (view s).ctrl with
      | .branch 0 => {view s with ctrl := .normal}
      | .branch (d+1) => {view s with ctrl := .branch d}
      | _ => view s := by
  cases s with
  | mk a b c d => cases d with
    | branch n => cases n <;> rfl
    | _ => rfl

variable {sub iter : Run} {ref loopRef : Model}

set_option maxHeartbeats 1500000 in
private theorem instr_eq (l : MemoryLayout) (hs : Refines sub ref) (hi : Refines iter loopRef)
    (s : State) (i : WasmInstrV2) :
    view (instr l sub iter s i) = evalWasmInstrWith l ref loopRef (view s) i := by
  unfold Refines at hs hi
  cases s with
  | mk stk regs m ctrl =>
    cases i with
    | block body => simp only [instr,exit_eq,hs,evalWasmInstrWith]; split <;> split <;> simp_all
    | loop body => exact hi body _
    | ifElse t f =>
      cases stk with
      | nil => rfl
      | cons c rest =>
        simp only [instr,exit_eq,hs,evalWasmInstrWith]
        dsimp only [view]
        by_cases hc : c.asI32 != 0#32 <;> simp [hc] <;> split <;> split <;> simp_all
    | i32Add | i32Sub | i32Mul | i32And | i32Or | i32Xor | i32Shl | i32ShrU =>
      cases stk with
      | nil => rfl
      | cons _ rest => cases rest <;> rfl
    | localGet i => simp [instr,view,evalWasmInstrWith]
    | localSet i | localTee i =>
      cases stk <;> simp only [instr,view,evalWasmInstrWith,Array.toList_setIfInBounds,set_eq]
    | _ =>
      first | rfl | (simp only [instr,view,evalWasmInstrWith]; split <;> first | rfl | (split <;> rfl))

private theorem seq_eq (l : MemoryLayout) (hs : Refines sub ref) (hi : Refines iter loopRef) :
    Refines (sequence l sub iter) (evalWasmSeqWith l ref loopRef) := by
  intro code
  induction code with
  | nil => intro s; rfl
  | cons i rest ih =>
    intro s
    have he : (view s).ctrl = s.ctrl := rfl
    simp only [sequence,evalWasmSeqWith,he]
    split
    · rfl
    · rw [ih, instr_eq l hs hi]

private theorem repeat_eq (l : MemoryLayout) (hs : Refines sub ref) (n : Nat) :
    Refines (repeatBody sub n) (evalWasmLoopFuel l ref n) := by
  induction n with
  | zero => intro body s; rfl
  | succ n ih =>
    intro body s
    rw [repeatBody,evalWasmLoopFuel,← hs body s]
    generalize sub body s = t
    cases t with
    | mk stack regs m ctrl =>
      cases ctrl with
      | branch d =>
        cases d with
        | zero => exact ih body ⟨stack,regs,m,.normal⟩
        | succ => rfl
      | _ => rfl

private theorem eval_eq (l : MemoryLayout) (budget n : Nat) :
    Refines (eval l budget n) (evalWasmFuel l budget n) := by
  induction n with
  | zero => intro body s; rfl
  | succ n ih => exact seq_eq l ih (repeat_eq l ih budget)

/-- Convert locals once per invocation. Out-of-bounds access, stack
    underflow and exhaustion have exactly the original model semantics. -/
def run (l : MemoryLayout) (budget depth : Nat) (code : List WasmInstrV2)
    (s : WasmStateV2) : WasmStateV2 :=
  view (eval l budget depth code ⟨s.stack,s.locals.toArray,s.mem,s.ctrl⟩)

@[csimp] theorem run_eq : evalWasmFuel = run := by
  symm
  funext l budget depth code s
  unfold run
  rw [eval_eq l budget depth code]
  simp [view]

end WrelaBackends.WasmRegs
