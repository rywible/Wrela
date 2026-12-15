/- Guarded indirect reads, including noncanonical imported index words.
   Each opcode theorem uses the emitter's actual AST in a register state. -/
import WrelaVerify.ColumnMemory
import WrelaVerify.ClockGate

namespace WrelaVerify.IndexedWord
open WrelaLang WrelaCore WrelaIR WrelaIR.WordRegion WrelaBackends WrelaBackends.WordCode

abbrev Word := BitVec 32

def choose (condition yes no : Word) := if condition != 0 then yes else no

def valid (x : Word) (n : Nat) := evalBinary .lt false x (BitVec.ofNat 32 n)

def safe (x : Word) (n : Nat) := choose (valid x n) x 0

theorem valid_eq (x : Word) {n : Nat} (fit : n < 2^32) :
    valid x n = if x.toNat < n then 1 else 0 := by
  simp [valid,evalBinary,BitVec.toNat_ofNat,Nat.mod_eq_of_lt fit]

theorem safe_lt (x : Word) {n : Nat} (pos : 0 < n) (fit : n < 2^32) :
    (safe x n).toNat < n := by
  unfold safe choose
  rw [valid_eq x fit]
  split <;> simp_all

variable (id : Word) (m : Shader.Heap) (e : Shader.Locals)

theorem shader_lt (a b : Nat) (x y : Word)
    (left : e s!"r{a}" = some x) (right : e s!"r{b}" = some y) :
    Shader.eval id m e (wgslOp stateWord (.binary .lt false a b)) =
      some (evalBinary .lt false x y) := by
  simp at left right
  change Shader.eval id m e (.select (.litU32 0) (.litU32 1)
    (.binop .lt (reg a) (reg b))) = _
  simp [Shader.eval,Shader.compareWords,reg,left,right,evalBinary,BitVec.lt_def]

theorem shader_choose (a b c : Nat) (cond x y : Word)
    (guarded : e s!"r{a}" = some cond) (yes : e s!"r{b}" = some x) (no : e s!"r{c}" = some y) :
    Shader.eval id m e (wgslOp stateWord (.choose a b c)) = some (choose cond x y) := by
  simp at guarded yes no
  simp [wgslOp,Shader.eval,Shader.compareWords,reg,guarded,yes,no,choose]

theorem shader_load (off i : Nat) (x : Word)
    (fit : off/4 < 2^32) (idx : e s!"r{i}" = some x) :
    Shader.eval id m e (wgslOp stateWord (.gather off i)) = m (BitVec.ofNat 32 (off/4) + x) := by
  simp at idx
  simp [wgslOp,Shader.eval,stateWord,position,reg,fit,idx]

variable (L : MemoryLayout) (sub loops : ClockGate.Sequence)
  (stack locals : List WasmValV2) (mem : Mem) (axis : Nat)

def contains (locs : List WasmValV2) (i : Nat) (x : Word) : Prop :=
  locs[2+i]? = some (.i32 x)

theorem wasm_lt (a b : Nat) (x y : Word)
    (left : contains locals a x) (right : contains locals b y) :
    evalWasmSeqWith L sub loops (wasmOp 0 axis (.binary .lt false a b))
      ⟨stack,locals,mem,.normal⟩ =
      ⟨.i32 (evalBinary .lt false x y) :: stack,locals,mem,.normal⟩ := by
  unfold contains at left right
  simp [wasmOp,wasmBin,getReg,evalWasmSeqWith,evalWasmInstrWith,
    left,right,WasmValV2.asI32,evalBinary]
  rfl

theorem wasm_choose (a b c : Nat) (cond x y : Word)
    (guarded : contains locals a cond) (yes : contains locals b x) (no : contains locals c y) :
    evalWasmSeqWith L sub loops (wasmOp 0 axis (.choose a b c))
      ⟨stack,locals,mem,.normal⟩ =
      ⟨.i32 (choose cond x y) :: stack,locals,mem,.normal⟩ := by
  unfold contains at guarded yes no
  simp [wasmOp,getReg,evalWasmSeqWith,evalWasmInstrWith,guarded,yes,no,WasmValV2.asI32,choose]
  split <;> rfl

theorem wasm_load (off i : Nat) (x : Word)
    (fit : off + x.toNat*4 < 2^32) (idx : contains locals i x) :
    evalWasmSeqWith L sub loops (wasmOp 0 axis (.gather off i))
      ⟨stack,locals,mem,.normal⟩ =
      ⟨.i32 (wasmMemReadU32 L mem (off + x.toNat*4)) :: stack,locals,mem,.normal⟩ := by
  unfold contains at idx
  simp [wasmOp,getReg,evalWasmSeqWith,evalWasmInstrWith,idx,WasmValV2.asI32,
    BitVec.toNat_shiftLeft,Nat.shiftLeft_eq]
  congr 1
  omega

structure Aligned (lay : SoaLayout) (name : String) (ty : DeclTy) (n off : Nat) : Prop where
  link : ∃ c, lay.findCol name = some c ∧ c.off = off ∧ c.seg = .state ∧
    c.elemBytes = 4 ∧ c.card = n
  kind : ty = .i32 ∨ ty = .u32
  aligned : off % 4 = 0
  limit : off + 4*n ≤ lay.memLayout.stateBytes

theorem checked_address (env : Env) (sp : Span) (name : String) (ty : DeclTy)
    {g h : Graph} {off : Nat}
    (ok : (address env sp name ty).run g = .ok (off,h)) :
    Aligned env.p.layout ("field." ++ name) ty env.card off := by
  unfold address at ok
  cases info : env.p.prog.env.findField name with
  | none => simp [info,unsupported,StateT.run] at ok; cases ok
  | some f =>
    cases col : env.p.layout.findCol ("field." ++ name) with
    | none => simp [info,col,unsupported,StateT.run] at ok; cases ok
    | some c =>
      simp [info,col,unsupported,StateT.run] at ok
      split at ok <;> try cases ok
      rename_i valid
      obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨kind,_⟩,_⟩,seg⟩,_⟩,card⟩,bytes⟩,_⟩,align⟩,limit⟩ := valid
      refine ⟨⟨c,col,rfl,seg,bytes,card⟩,?_,align,limit⟩
      cases ty <;> first | exact Or.inl rfl | exact Or.inr rfl | cases kind

/-- The selected word fits by construction, even if the incoming address
    has bit 31 set. Both eager loads use an in-column physical address.
    Invalid indices are then replaced by the type's default. -/
theorem lookup {lay : SoaLayout} {ty : DeclTy} {name : String} {n off : Nat}
    (checked : Aligned lay name ty n off) (pos : n > 0)
    (fits : lay.memLayout.stateBytes < 2^32)
    (types : List TypeDecl) (env : ElabEnv) (dom : String) (x : Word)
    (wf : WFLayout lay.memLayout mem) :
    let i := (safe x n).toNat
    let fetched := wasmMemReadU32 lay.memLayout mem (off+i*4)
    i < n ∧ off + i*4 + 4 ≤ lay.memLayout.stateBytes ∧
    Shader.view mem (BitVec.ofNat 32 (off/4) + safe x n) = some fetched ∧
    ∃ v, readIndexed types env lay mem name dom ty x.toNat = .intV v ∧
      choose (valid x n) fetched 0 = BitVec.ofInt 32 v := by
  obtain ⟨⟨c,link,base,seg,bytes,card⟩,kind,aligned,limit⟩ := checked
  have size : n < 2^32 := by omega
  have lt := safe_lt x pos size
  have bound : off + (safe x n).toNat*4 + 4 ≤ lay.memLayout.stateBytes := by omega
  dsimp only
  refine ⟨lt,bound,Shader.view_read wf ?_ bound,?_⟩
  · rw [BitVec.toNat_add,BitVec.toNat_ofNat,Nat.mod_eq_of_lt (by omega),Nat.mod_eq_of_lt (by omega)]
    omega
  · by_cases h : x.toNat < n
    · have load : c.off + x.toNat*4 + 4 ≤ lay.memLayout.stateBytes := by omega
      obtain ⟨z,value,raw⟩ := Columns.read_word_at types link kind seg bytes load wf
      exact ⟨z,by simp [readIndexed,link,card,h,value],
        by simpa [safe,choose,valid_eq x size,h,base] using raw⟩
    · refine ⟨0,?_,?_⟩
      · rcases kind with rfl|rfl <;> simp [readIndexed,link,card,h,defaultDeclVal]
      · simp [choose,valid_eq x size,h]

/-- Bind the unrestricted word-read lemma to the field address resolver
    used at lowering, with the live local register supplied to each VM. -/
theorem backend_read (ctx : Env) (sp : Span) (key : String) (ty : DeclTy)
    {g h : Graph} {off : Nat}
    (ok : (address ctx sp key ty).run g = .ok (off,h))
    (pos : ctx.card > 0) (fit : ctx.p.layout.memLayout.stateBytes < 2^32)
    (wf : WFLayout ctx.p.layout.memLayout mem)
    (x : Word) (i : Nat) (wreg : contains locals i (safe x ctx.card))
    (sreg : e s!"r{i}" = some (safe x ctx.card)) :
    ∃ fetched : Word, ∃ value : Int,
      Shader.eval id (Shader.view mem) e (wgslOp stateWord (.gather off i)) = some fetched ∧
      evalWasmSeqWith ctx.p.layout.memLayout sub loops (wasmOp 0 axis (.gather off i))
        ⟨stack,locals,mem,.normal⟩ =
        ⟨.i32 fetched :: stack,locals,mem,.normal⟩ ∧
      readIndexed ctx.p.types ctx.p.prog.env ctx.p.layout mem
        ("field." ++ key) ctx.dom ty x.toNat = .intV value ∧
      choose (valid x ctx.card) fetched 0 = BitVec.ofInt 32 value := by
  have good := checked_address _ _ _ _ ok
  obtain ⟨_,bound,load,v,ref,eq⟩ := lookup mem good pos fit ctx.p.types ctx.p.prog.env ctx.dom x wf
  refine ⟨_,v,?_,?_,ref,eq⟩
  · rw [shader_load _ _ _ _ _ _ (by omega) sreg]
    exact load
  · exact wasm_load _ _ _ _ _ _ _ _ _ _ (by omega) wreg

end WrelaVerify.IndexedWord