/- Array-backed locals for the decoded Wasm evaluator. All non-control
   arithmetic, SIMD and memory instructions still use the model itself. -/
import WrelaBackends.WasmCodec
import WrelaIR.WordEval

namespace WrelaBackends.WasmRegs
open WrelaCore

private theorem wasmAddrToSpan_len (L : MemoryLayout) (addr len : Nat) :
    (wasmAddrToSpan L addr len).len = len := by
  unfold wasmAddrToSpan
  repeat (first | rfl | (split <;> first | rfl | skip))

@[inline] private def wasmReadU32Fast (L : MemoryLayout) (m : Mem) (addr : Nat) : BitVec 32 :=
  let sp := wasmAddrToSpan L addr 4
  match WrelaIR.WordRegion.readU32Seg sp.seg sp.off m with
  | some u => u.toBitVec
  | none => 0#32

@[inline] private def wasmWriteU32Fast (L : MemoryLayout) (m : Mem) (addr : Nat) (v : BitVec 32) : Mem :=
  let sp := wasmAddrToSpan L addr 4
  (WrelaIR.WordRegion.writeU32Seg sp.seg sp.off m (UInt32.ofBitVec v)).getD m

private theorem wasmReadU32Fast_eq (L : MemoryLayout) (m : Mem) (addr : Nat) :
    wasmReadU32Fast L m addr = wasmMemReadU32 L m addr := by
  unfold wasmReadU32Fast wasmMemReadU32
  have hsp : wasmAddrToSpan L addr 4 =
      { seg := (wasmAddrToSpan L addr 4).seg, off := (wasmAddrToSpan L addr 4).off, len := 4 } := by
    cases h : wasmAddrToSpan L addr 4 with
    | mk seg off len =>
      have hl : len = 4 := by
        have := wasmAddrToSpan_len L addr 4
        rw [h] at this; exact this
      subst hl; rfl
  have hread := WrelaIR.WordRegion.readU32Seg_eq (wasmAddrToSpan L addr 4).seg (wasmAddrToSpan L addr 4).off m
  simp only [MemLens.read, MemLens.u32Lens] at hread
  rw [hsp]
  dsimp only
  cases h : WrelaIR.WordRegion.readU32Seg (wasmAddrToSpan L addr 4).seg (wasmAddrToSpan L addr 4).off m with
  | some u =>
    rw [h] at hread
    cases hr : m.readSpan { seg := (wasmAddrToSpan L addr 4).seg, off := (wasmAddrToSpan L addr 4).off, len := 4 } with
    | none => rw [hr] at hread; cases hread
    | some bs =>
      rw [hr] at hread
      dsimp only [Option.map, Option.bind] at hread
      split at hread
      · injection hread
      · cases hread
  | none =>
    rw [h] at hread
    cases hr : m.readSpan { seg := (wasmAddrToSpan L addr 4).seg, off := (wasmAddrToSpan L addr 4).off, len := 4 } with
    | none => rfl
    | some bs =>
      rw [hr] at hread
      dsimp only [Option.map, Option.bind] at hread
      split at hread
      · cases hread
      · rename_i hne
        unfold Mem.readSpan at hr
        dsimp only at hr
        split at hr
        · injection hr with hbs; subst hbs
          simp only [List.length_take, List.length_drop, beq_iff_eq] at hne
          omega
        · cases hr

private theorem wasmWriteU32Fast_eq (L : MemoryLayout) (m : Mem) (addr : Nat) (v : BitVec 32) :
    wasmWriteU32Fast L m addr v = wasmMemWriteU32 L m addr v := by
  unfold wasmWriteU32Fast wasmMemWriteU32
  have hsp : wasmAddrToSpan L addr 4 =
      { seg := (wasmAddrToSpan L addr 4).seg, off := (wasmAddrToSpan L addr 4).off, len := 4 } := by
    cases h : wasmAddrToSpan L addr 4 with
    | mk seg off len =>
      have hl : len = 4 := by
        have := wasmAddrToSpan_len L addr 4
        rw [h] at this; exact this
      subst hl; rfl
  have hwr := WrelaIR.WordRegion.writeU32Seg_eq (wasmAddrToSpan L addr 4).seg (wasmAddrToSpan L addr 4).off m (UInt32.ofBitVec v)
  simp only [MemLens.write, MemLens.u32Lens] at hwr
  rw [hsp]
  dsimp only
  rw [hwr]
  cases m.writeSpan { seg := (wasmAddrToSpan L addr 4).seg, off := (wasmAddrToSpan L addr 4).off, len := 4 } (encodeLEBytes 4 v.toNat) <;> rfl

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

@[inline] private def binaryWord (s : State) (op : WrelaIR.WordBin) (signed : Bool) : State :=
  binary s (WrelaIR.WordRegion.fastBinaryU32 op signed)

private def instr (l : MemoryLayout) (sub iter : Run) (s : State) : WasmInstrV2 → State
  | .block body => exitBlock (sub body s)
  | .loop body => iter body s
  | .ifElse t f =>
    match s.stack with
    | [] => s
    | c :: rest => exitBlock (sub (if c.asI32 != 0 then t else f) {s with stack := rest})
  | .br lbl => {s with ctrl := .branch lbl}
  | .brIf lbl =>
    match s.stack with
    | [] => s
    | c :: rest =>
      if c.asI32 != 0 then {s with stack := rest, ctrl := .branch lbl}
      else {s with stack := rest}
  | .select =>
    match s.stack with
    | c :: f :: t :: rest =>
      {s with stack := (if c.asI32 != 0 then t else f) :: rest}
    | _ => s
  | .i32Load _ o =>
    match s.stack with
    | [] => s
    | base :: rest =>
      {s with stack := .i32 (wasmReadU32Fast l s.mem (base.asI32.toNat + o)) :: rest}
  | .i32Store _ o =>
    match s.stack with
    | v :: base :: rest =>
      {s with stack := rest, mem := wasmWriteU32Fast l s.mem (base.asI32.toNat + o) v.asI32}
    | _ => s
  | .i32Const v => {s with stack := .i32 v.toInt32.toBitVec :: s.stack}
  | .i32Eqz =>
    match s.stack with
    | [] => s
    | a :: rest => {s with stack := .i32 (if a.asI32 == 0#32 then 1#32 else 0#32) :: rest}
  | .i32Eq => binaryWord s .eq false
  | .i32Ne => binaryWord s .ne false
  | .i32LtS => binaryWord s .lt true
  | .i32LtU => binaryWord s .lt false
  | .i32GtS => binaryWord s .gt true
  | .i32GtU => binaryWord s .gt false
  | .i32LeS => binaryWord s .le true
  | .i32LeU => binaryWord s .le false
  | .i32GeS => binaryWord s .ge true
  | .i32GeU => binaryWord s .ge false
  | .i32Add => binary s (· + ·)
  | .i32Sub => binary s (· - ·)
  | .i32Mul => binary s (· * ·)
  | .i32And => binary s (· &&& ·)
  | .i32Or => binary s (· ||| ·)
  | .i32Xor => binary s (· ^^^ ·)
  | .i32Shl => binary s (· <<< ·)
  | .i32ShrS => binaryWord s .shr true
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

-- Decoded local-to-local operations do not have to allocate a four-step
-- stack trace. Keep the unrecognized instruction path (including branches)
-- exactly as in sequence. This is independent of the Wasm emitter.
@[inline] private def localBinary (s : State) (a b d : Nat)
    (op : BitVec 32 → BitVec 32 → BitVec 32) : State :=
  let x := (s.locals[a]?.getD (.i32 0)).asI32
  let y := (s.locals[b]?.getD (.i32 0)).asI32
  {s with locals := s.locals.setIfInBounds d (.i32 (op x y))}

@[inline] private def localWord (s : State) (a b d : Nat)
    (op : WrelaIR.WordBin) (signed : Bool) : State :=
  localBinary s a b d (fun x y => (WrelaIR.WordRegion.fastBinaryU32 op signed (UInt32.ofBitVec x) (UInt32.ofBitVec y)).toBitVec)

private def localOp (l : MemoryLayout) (sub iter : Run) (s : State)
    (a b d : Nat) (op : WasmInstrV2) : State :=
  match op with
  | .i32Add => localBinary s a b d (fun x y => (UInt32.ofBitVec x + UInt32.ofBitVec y).toBitVec)
  | .i32Sub => localBinary s a b d (fun x y => (UInt32.ofBitVec x - UInt32.ofBitVec y).toBitVec)
  | .i32Mul => localBinary s a b d (fun x y => (UInt32.ofBitVec x * UInt32.ofBitVec y).toBitVec)
  | .i32And => localBinary s a b d (fun x y => (UInt32.ofBitVec x &&& UInt32.ofBitVec y).toBitVec)
  | .i32Or => localBinary s a b d (fun x y => (UInt32.ofBitVec x ||| UInt32.ofBitVec y).toBitVec)
  | .i32Xor => localBinary s a b d (fun x y => (UInt32.ofBitVec x ^^^ UInt32.ofBitVec y).toBitVec)
  | .i32Shl => localBinary s a b d (fun x y => (UInt32.ofBitVec x <<< UInt32.ofBitVec y).toBitVec)
  | .i32ShrU => localBinary s a b d (fun x y => (UInt32.ofBitVec x >>> UInt32.ofBitVec y).toBitVec)
  | .i32ShrS => localWord s a b d .shr true
  | .i32Eq => localWord s a b d .eq false
  | .i32Ne => localWord s a b d .ne false
  | .i32LtU => localWord s a b d .lt false
  | .i32LtS => localWord s a b d .lt true
  | .i32LeU => localWord s a b d .le false
  | .i32LeS => localWord s a b d .le true
  | .i32GtU => localWord s a b d .gt false
  | .i32GtS => localWord s a b d .gt true
  | .i32GeU => localWord s a b d .ge false
  | .i32GeS => localWord s a b d .ge true
  | _ => sequence l sub iter [.localGet a,.localGet b,op,.localSet d] s

private theorem localOp_eq (l : MemoryLayout) (sub iter : Run) (s : State)
    (a b d : Nat) (op : WasmInstrV2) (h : s.ctrl = .normal) :
    localOp l sub iter s a b d op = sequence l sub iter [.localGet a,.localGet b,op,.localSet d] s := by
  cases s
  cases h
  unfold localOp
  split <;> rfl

private theorem stopped (l : MemoryLayout) (sub iter : Run) (code : List WasmInstrV2)
    (s : State) (h : (s.ctrl != .normal) = true) : sequence l sub iter code s = s := by
  cases code <;> simp [sequence,h]

private theorem append_eq (l : MemoryLayout) (sub iter : Run) (xs ys : List WasmInstrV2)
    (s : State) : sequence l sub iter (xs ++ ys) s =
      sequence l sub iter ys (sequence l sub iter xs s) := by
  induction xs generalizing s with
  | nil => rfl
  | cons i rest ih =>
    simp only [List.cons_append,sequence]
    split
    · rename_i h
      exact (stopped l sub iter ys s h).symm
    · exact ih _

private def fused (l : MemoryLayout) (sub iter : Run) : Run
  | [], s => s
  | .localGet a :: .localGet b :: op :: .localSet d :: rest, s =>
    if s.ctrl != .normal then s else fused l sub iter rest (localOp l sub iter s a b d op)
  | .i32Const v :: .localSet d :: rest, s =>
    if s.ctrl != .normal then s else
      fused l sub iter rest {s with locals := s.locals.setIfInBounds d (.i32 v.toInt32.toBitVec)}
  | .localGet a :: .i32Load _ o :: .localSet d :: rest, s =>
    if s.ctrl != .normal then s else
      let base := (s.locals[a]?.getD (.i32 0)).asI32
      let v := wasmReadU32Fast l s.mem (base.toNat + o)
      fused l sub iter rest {s with locals := s.locals.setIfInBounds d (.i32 v)}
  | i :: rest, s =>
    if s.ctrl != .normal then s else fused l sub iter rest (instr l sub iter s i)

@[csimp] theorem fused_eq : sequence = fused := by
  funext l sub iter code s
  fun_induction fused l sub iter code s with
  | case1 => rfl
  | case2 a b op d rest s h => exact stopped l sub iter _ _ h
  | case3 a b op d rest s h ih =>
    have hc : s.ctrl = .normal := by simpa using h
    rw [← ih,localOp_eq _ _ _ _ _ _ _ _ hc,← append_eq]
    rfl
  | case4 v d rest s h => exact stopped l sub iter _ _ h
  | case5 v d rest s h ih =>
    have hc : s.ctrl = .normal := by simpa using h
    rw [← ih]
    have hstep : sequence l sub iter [.i32Const v, .localSet d] s =
        {s with locals := s.locals.setIfInBounds d (.i32 v.toInt32.toBitVec)} := by
      cases s; cases hc; rfl
    rw [← hstep, ← append_eq]; rfl
  | case6 a _ o d rest s h => exact stopped l sub iter _ _ h
  | case7 a align o d rest s h _ _ ih =>
    have hc : s.ctrl = .normal := by simpa using h
    rw [← ih]
    have hstep : sequence l sub iter [.localGet a, .i32Load align o, .localSet d] s =
        {s with locals := s.locals.setIfInBounds d (.i32 (wasmReadU32Fast l s.mem ((s.locals[a]?.getD (.i32 0)).asI32.toNat + o)))} := by
      cases s; cases hc; rfl
    rw [← hstep, ← append_eq]; rfl
  | case8 => simp_all only [sequence,ite_true]
  | case9 _ _ _ _ _ _ h ih => rw [sequence, ite_eq_right h, ih]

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
    | br _ => rfl
    | brIf _ =>
      cases stk with
      | nil => rfl
      | cons c rest =>
        simp only [instr, view, evalWasmInstrWith]
        by_cases hc : c.asI32 != 0#32 <;> simp [hc]
    | select =>
      cases stk with
      | nil => rfl
      | cons c r1 => cases r1 with
        | nil => rfl
        | cons f r2 => cases r2 <;> rfl
    | i32Load _ o =>
      cases stk with
      | nil => rfl
      | cons base rest => simp only [instr, view, evalWasmInstrWith, wasmReadU32Fast_eq]
    | i32Store _ o =>
      cases stk with
      | nil => rfl
      | cons v r1 => cases r1 with
        | nil => rfl
        | cons base rest => simp only [instr, view, evalWasmInstrWith, wasmWriteU32Fast_eq]
    | i32Eqz => cases stk <;> rfl
    | i32Eq | i32Ne | i32LtS | i32LtU | i32GtS | i32GtU | i32LeS | i32LeU | i32GeS | i32GeU | i32ShrS =>
      cases stk with
      | nil => rfl
      | cons y rest => cases rest with
        | nil => rfl
        | cons x rest' =>
          simp only [instr, binaryWord, binary, view, evalWasmInstrWith,
                     WrelaIR.WordRegion.fastBinaryU32_toBitVec, WrelaIR.WordRegion.evalBinary,
                     Bool.false_eq_true, ↓reduceIte, Int.ofNat_lt, Int.ofNat_le, gt_iff_lt, ge_iff_le]
          try rfl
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
