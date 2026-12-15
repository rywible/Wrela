/- The same wire value can be interpreted as i32 or u32. Connect both
   interpretations to the physical four bytes read by a shader lane. -/
import WrelaVerify.ColumnPlan

namespace WrelaVerify.Columns
open WrelaLang WrelaCore WrelaIR WrelaBackends WrelaBackends.Direct Shader

theorem column_storage {tp : TypedDeclProg} {lay : SoaLayout} {s : Span} {name dom : String}
    {ty : DeclTy} {n : Nat} {c : SoaColumn} (ok : Columns.column tp lay s name dom ty n = .ok c) :
    storage lay s ("field." ++ name) ty n = .ok c := by
  unfold Columns.column at ok
  split at ok <;> try contradiction
  split at ok
  · exact ok
  · contradiction

theorem decode_word (ty : DeclTy) (h : ty = .i32 ∨ ty = .u32) (bs : List UInt8)
    (len : bs.length = 4) :
    BitVec.ofInt 32 (fromTwosComp ty (decodeLEBytes bs)) = BitVec.ofNat 32 (decodeLEBytes bs) := by
  have lt : decodeLEBytes bs < 2^32 := by
    have l := WrelaBackends.decodeLEBytes_lt bs
    rw [len] at l
    exact l
  rcases h with rfl | rfl
  · apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_ofInt,BitVec.toNat_ofNat,
      show ((2^32 : Nat) : Int) = 2^32 by decide,fromTwosComp_i32_emod _ lt,Nat.mod_eq_of_lt lt]
    rfl
  · rw [fromTwosComp,Nat.mod_eq_of_lt lt]
    simp

/-- Physical word reads need no global restriction on the number of
    elements in the column. The selected element must fit the state. -/
theorem read_word_at (types : List TypeDecl) {lay : SoaLayout} {name : String}
    {ty : DeclTy} {i : Nat} {c : SoaColumn} (find : lay.findCol name = some c)
    (typesOk : ty = .i32 ∨ ty = .u32) (seg : c.seg = .state) (bytes : c.elemBytes = 4)
    (limit : c.off + i * 4 + 4 ≤ lay.memLayout.stateBytes)
    {m : Mem} (wf : WFLayout lay.memLayout m) :
    ∃ v, readSoaVal 16 types lay m name ty i = .intV v ∧
      wasmMemReadU32 lay.memLayout m (c.off+i*4) = BitVec.ofInt 32 v := by
  have span : wasmAddrToSpan lay.memLayout (c.off+i*4) 4 = c.elemSpan i := by
    rw [wasmAddrToSpan_state _ _ _ (by omega)]
    unfold SoaColumn.elemSpan
    rw [seg,bytes]
  have available : (c.elemSpan i).off + (c.elemSpan i).len ≤
      (byteList (getSeg m (c.elemSpan i).seg)).length := by
    simp only [SoaColumn.elemSpan,seg,bytes,getSeg,byteList_length,wfLayout_state_size wf]
    omega
  obtain ⟨bs,readEq,len⟩ : ∃ bs, m.readSpan (c.elemSpan i) = some bs ∧ bs.length = 4 := by
    unfold Mem.readSpan
    rw [ite_eq_left available]
    refine ⟨_,rfl,?_⟩
    have size : (c.elemSpan i).len = 4 := bytes
    rw [List.length_take,List.length_drop]
    omega
  refine ⟨fromTwosComp ty (decodeLEBytes bs),?_,?_⟩
  · rcases typesOk with rfl | rfl <;> unfold readSoaVal <;> dsimp only <;> rw [find] <;> dsimp only <;> rw [readEq] <;> rfl
  · rw [wasmMemReadU32,span,readEq,decode_word _ typesOk bs len]

theorem read_word (types : List TypeDecl) {lay : SoaLayout} {s : Span} {name : String}
    {ty : DeclTy} {n i : Nat} {c : SoaColumn} (ok : storage lay s name ty n = .ok c)
    {m : Mem} (wf : WFLayout lay.memLayout m) (lt : i < n) :
    ∃ v, readSoaVal 16 types lay m name ty i = .intV v ∧
      wasmMemReadU32 lay.memLayout m (c.off+i*4) = BitVec.ofInt 32 v := by
  obtain ⟨find,typesOk,seg,_,_,bytes,_,_,_,_,_,limit,_⟩ := storage_ok ok
  exact read_word_at types find typesOk seg bytes (by omega) wf

def storeValue (types : List TypeDecl) (l : SoaLayout) (m : Mem) (dst : String)
    (ty : DeclTy) (op : ShearOp) (i : Nat) (v : Int) :=
  writeSoaVal 16 types l m dst ty i
    (evalShearOp op ty (readSoaVal 16 types l m dst ty i) (.intV v))

structure Lane (l : MemoryLayout) (i : Nat) (m next : Mem) (ws : List Write) : Prop where
  wf : WFLayout l next
  clock : tickLens.read next = tickLens.read m
  rest : outside l next = outside l m
  shader : lane ws (some (view m)) (BitVec.ofNat 32 i) = some (view next)

theorem store_value (types : List TypeDecl) {lay : SoaLayout} {s : Span} {name : String}
    {ty : DeclTy} {n i : Nat} {dst : SoaColumn} (ok : storage lay s name ty n = .ok dst)
    {m : Mem} (wf : WFLayout lay.memLayout m) (lt : i < n) (op : ShearOp)
    (scope : BlanketScope) (arg : Argument) (v : Int)
    (src : read (BitVec.ofNat 32 i) (view m) arg.operand = some (BitVec.ofInt 32 v)) :
    Lane lay.memLayout i m (storeValue types lay m name ty op i v)
      [Cell.write n ⟨dst,ty,scope,op,arg⟩] := by
  obtain ⟨find,typesOk,seg,after,align,bytes,_,_,_,_,_,limit,space⟩ := storage_ok ok
  let w := Cell.write n ⟨dst,ty,scope,op,arg⟩
  have active : BitVec.ofNat 32 i < w.card := by
    change BitVec.ofNat 32 i < BitVec.ofNat 32 n
    rw [BitVec.lt_def,index32 (by omega),index32 (by omega)]
    exact lt
  have inside : w.dst.toNat + w.card.toNat ≤ 2^32 := by
    change (BitVec.ofNat 32 (dst.off / 4)).toNat + (BitVec.ofNat 32 n).toNat ≤ _
    rw [index32 (by omega), index32 (by omega)]
    omega
  have after' : w.dst ≠ 0 := by
    intro eq
    have e : (BitVec.ofNat 32 (dst.off / 4)).toNat = 0 := congrArg BitVec.toNat eq
    rw [index32 (by omega)] at e
    omega
  have eq : applyAt lay.memLayout w.op (dst.off+i*4) m (BitVec.ofInt 32 v) =
      storeValue types lay m name ty op i v := by
    obtain ⟨z,hz⟩ := readSoaVal_i32_u32_is_intV types lay m name ty typesOk i
    have soa := wasmShearSingle_eq_soa types lay dst name ty op v
      find seg typesOk bytes m wf i (by omega)
    dsimp only at soa
    rw [hz] at soa
    rw [storeValue,hz,← evalShearOp_mask_rhs op ty typesOk z v]
    cases op <;> exact soa
  have a := apply_at wf w active (off := dst.off+i*4) (lane_address align space lt) (by omega) src
  rw [← eq]
  exact ⟨wasmMemWriteU32_preserves_WF _ _ wf _ _,tick_effect w after' inside active a,
    outside_store wf (off := dst.off+i*4) (by omega) (by omega) (by omega) _,a⟩

end WrelaVerify.Columns