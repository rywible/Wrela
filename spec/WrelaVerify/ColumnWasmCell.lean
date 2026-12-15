/- Each emitted shear agrees with its validated logical write, including
   its frame condition. The two operands use separate physical addresses. -/
import WrelaVerify.ColumnMemory
import WrelaBackends.WasmColumnSound
import WrelaBackends.WasmSound

namespace WrelaVerify.Columns
open WrelaLang WrelaCore WrelaIR WrelaBackends WrelaBackends.Direct Shader

def Argument.Checked (l : SoaLayout) (ty : DeclTy) (dst : SoaColumn) (n : Nat) :
    Argument → Prop
  | .literal _ => True
  | .field col => (∃ name, Aligned l name ty n col) ∧
      col.toByteSpan.disjoint dst.toByteSpan = true

structure Cell.Checked (l : SoaLayout) (n : Nat) (a : Cell) : Prop where
  dst : ∃ name, Aligned l name a.ty n a.dst
  src : a.argument.Checked l a.ty a.dst n

theorem checked_arg {tp : TypedDeclProg} {lay : SoaLayout} {dom idx : String}
    {n : Nat} {ty : DeclTy} {dst : SoaColumn} {e : TypedExpr} {a : Argument}
    (ok : argument tp lay dom idx n ty dst e = .ok a) :
    a.Checked lay ty dst n := by
  unfold argument at ok
  split at ok
  · split at ok <;> try contradiction
    obtain ⟨col,field,right⟩ := bound_ok ok
    split at right <;> try contradiction
    cases right
    exact ⟨⟨_,storage_ok (column_storage field)⟩,by assumption⟩
  · split at ok <;> try contradiction
    cases ok
    trivial

theorem checked_cell {tp : TypedDeclProg} {lay : SoaLayout} {dom idx : String} {sp : Span}
    {n : Nat} {st : TypedDynStmt} {a : Cell}
    (ok : Columns.cell sp tp lay dom idx n st = .ok a) : a.Checked lay n := by
  unfold Columns.cell at ok
  split at ok <;> try contradiction
  split at ok <;> try contradiction
  obtain ⟨_,found,next⟩ := bound_ok ok
  obtain ⟨_,rhs,final⟩ := bound_ok next
  cases final
  exact ⟨⟨_,storage_ok (column_storage found)⟩,checked_arg rhs⟩

theorem within {l : SoaLayout} {n : Nat} {a b : String} {ty : DeclTy} {src dst : SoaColumn}
    (rd : Aligned l a ty n src) (wr : Aligned l b ty n dst)
    (apart : src.toByteSpan.disjoint dst.toByteSpan = true) (op : ShearOp) :
    WasmColumn.Within l.memLayout ⟨dst.off,src.off,op⟩ n := by
  refine ⟨wr.cap,wr.bound,rd.bound,?_⟩
  have pos := wr.pos
  have ne : (n*4 == 0) = false := by simp; omega
  simpa only [SoaColumn.toByteSpan,ByteSpan.disjoint,rd.bytes,wr.bytes,ne,rd.seg,wr.seg,
    Bool.false_or,Bool.false_eq_true,↓reduceIte,beq_self_eq_true,Bool.or_eq_true,
    decide_eq_true_eq] using apart


theorem column_run {l : SoaLayout} {n : Nat} {a b : String} {ty : DeclTy} {src dst : SoaColumn}
    (rd : Aligned l a ty n src) (wr : Aligned l b ty n dst) (m : Mem)
    (wf : WFLayout l.memLayout m) (scope : BlanketScope) (op : ShearOp) :
    Sim l.memLayout m (WasmColumn.Kernel.run ⟨dst.off,src.off,op⟩ l.memLayout m 0 n)
      [Cell.write n ⟨dst,ty,scope,op,.field src⟩] := by
  let w := Cell.write n ⟨dst,ty,scope,op,.field src⟩
  have bound := wr.bound
  have after := wr.after
  have align := wr.align
  have fits := wr.fits
  have low := rd.bound
  have count : w.card.toNat = n := index32 (by omega)
  have addr : w.dst.toNat = dst.off / 4 := index32 (i := dst.off / 4) (by omega)
  have start : w.dst ≠ 0 := by
    intro h
    rw [h] at addr
    change 0 = _ at addr
    omega
  have end' : w.dst.toNat + w.card.toNat ≤ 2^32 := by omega
  apply loop_sim wf count start end'
  intro h good i lt
  have active : BitVec.ofNat 32 i < w.card := by
    rw [BitVec.lt_def,index32 (by omega),count]
    exact lt
  have input : read (BitVec.ofNat 32 i) (view h) w.rhs =
      some (wasmMemReadU32 l.memLayout h (src.off+i*4)) :=
    view_read good (lane_address rd.align rd.fits lt) (by omega)
  have out := apply_at good w active (off := dst.off+i*4) (lane_address align fits lt)
    (by omega) input
  simp only [Nat.zero_add,WasmColumn.Kernel.atIndex]
  refine ⟨wasmMemWriteU32_preserves_WF _ _ good _ _,
    outside_store good (off := dst.off+i*4) (by omega) (by omega) (by omega) _,?_⟩
  cases op <;> exact out

def literalFold (l : SoaLayout) (name : String) (ty : DeclTy) (op : ShearOp)
    (n : Nat) (v : Int) (m : Mem) :=
  (List.range n).foldl (fun h i =>
    storeValue [] l h name ty op i (maskDeclInt ty v)) m

theorem literal_run {l : SoaLayout} {n : Nat} {name : String} {ty : DeclTy} {dst : SoaColumn}
    (wr : Aligned l name ty n dst) (m : Mem) (wf : WFLayout l.memLayout m)
    (scope : BlanketScope) (op : ShearOp) (v : Int) :
    Sim l.memLayout m (literalFold l name ty op n v m)
      [Cell.write n ⟨dst,ty,scope,op,.literal v⟩] := by
  apply literal_loop wf wr.after wr.align wr.fits wr.bound (some op) v
  intro h good i hi
  have bound := wr.bound
  have eq := wasmShearSingle_eq_soa [] l dst name ty op v wr.find wr.seg wr.word wr.width
    h good i (by omega)
  cases op <;> exact eq

theorem local_zero (a : Cell) (n : Nat) : noLocal0Fuel 2 (a.wasm n) = true := by
  cases a with
  | mk dst ty scope op arg =>
    cases arg with
    | literal v =>
      simp only [Cell.wasm,emitWasmShearI32SimdAndTail]
      split <;> split <;> cases op <;> rfl
    | field col =>
      simp only [Cell.wasm,WasmColumn.Kernel.emit,WasmColumn.Kernel.segment]
      split <;> split <;> cases op <;> rfl

structure Ready (tick : Nat) (st : WasmStateV2) : Prop where
  ctrl : st.ctrl = .normal
  stack : st.stack = []
  locals : 3 ≤ st.locals.length
  time : st.locals.getD 0 (.i32 0#32) = .i32 (BitVec.ofNat 32 tick)

def Correct (l : MemoryLayout) (code : List WasmInstrV2) (writes : List Write) : Prop :=
  ∀ (budget d tick : Nat) (st : WasmStateV2), 4097 ≤ budget → WFLayout l st.mem →
    Ready tick st →
    let out := evalWasmFuel l budget (d+2) code st
    Ready tick out ∧ Sim l st.mem out.mem writes

theorem cell_correct {l : SoaLayout} {n : Nat} {a : Cell} (checked : a.Checked l n) :
    Correct l.memLayout (a.wasm n) [a.write n] := by
  intro budget d tick st enough wf init
  have localEq := evalWasmFuel_preserves_local0 l.memLayout budget (d+2) _ st
    (noLocal0Fuel_mono 2 _ (by omega) _ (local_zero a n))
  have time := localEq.trans init.time
  obtain ⟨⟨name,wr⟩,argOk⟩ := checked
  cases a with
  | mk dst ty scope op arg =>
    cases arg with
    | literal v =>
      have cap := wr.cap
      obtain ⟨ctrl,stack,len,_,eq⟩ :=
        evalWasmShearSimdAndTail_eq [] l dst name ty op v wr.find wr.seg wr.word wr.width n
          wr.cap wr.bound wr.fits st wf init.ctrl init.locals init.stack budget (d+2)
          (by omega) (by omega)
      refine ⟨⟨ctrl,stack,len.symm ▸ init.locals,time⟩,?_⟩
      dsimp only [Cell.wasm]
      rw [eq]
      exact literal_run wr _ wf scope op v
    | field col =>
      obtain ⟨⟨_,rd⟩,apart⟩ := argOk
      have inside := within rd wr apart op
      cases st with
      | mk stack locals m ctrl =>
        obtain ⟨normal,empty,len,t⟩ := init
        dsimp only at normal empty len t
        subst ctrl
        subst stack
        match locals with
        | [] | [_] => contradiction
        | top :: ptr :: rest =>
          have cap := inside.cap
          have run := WasmColumn.emit_exact inside wf top ptr rest budget d (by omega)
          dsimp only [Cell.wasm]
          rw [run]
          exact ⟨⟨rfl,rfl,len,t⟩,column_run rd wr m wf scope op⟩

theorem Correct.skip (l : MemoryLayout) : Correct l [] [] := by
  intro budget d tick st _ wf ready
  exact ⟨ready,Sim.skip wf⟩

theorem Correct.join {l : MemoryLayout} {x y : List WasmInstrV2} {a b : List Write}
    (first : Correct l x a) (second : Correct l y b) : Correct l (x ++ y) (a ++ b) := by
  intro budget d tick st enough wf ready
  obtain ⟨ok,h⟩ := first budget d tick st enough wf ready
  obtain ⟨done,next⟩ := second budget d tick _ enough h.wf ok
  dsimp only
  rw [WasmColumn.append]
  exact ⟨done,h.join next⟩

theorem cells_correct {tp : TypedDeclProg} {lay : SoaLayout} {dom idx : String}
    {sp : Span} {n : Nat} {ss : List TypedDynStmt} {as : List Cell}
    (ok : ss.mapM (Columns.cell sp tp lay dom idx n) = .ok as) :
    Correct lay.memLayout (as.flatMap (Cell.wasm n)) (as.map (Cell.write n)) := by
  induction ss generalizing as with
  | nil =>
    rw [List.mapM_nil] at ok
    cases ok
    exact Correct.skip _
  | cons s ss ih =>
    rw [List.mapM_cons] at ok
    obtain ⟨_,one,next⟩ := bound_ok ok
    obtain ⟨_,rest,final⟩ := bound_ok next
    cases final
    exact (cell_correct (checked_cell one)).join (ih rest)

theorem loop_correct {tp : TypedDeclProg} {lay : SoaLayout}
    {d : TypedDynamicsDecl} {l : Loop} (ok : lower tp lay d = .ok l) :
    Correct lay.memLayout l.wasm l.writes := by
  unfold lower at ok
  split at ok <;> try contradiction
  split at ok <;> try contradiction
  split at ok <;> try contradiction
  dsimp only at ok
  split at ok <;> try contradiction
  obtain ⟨cells,body,valid⟩ := bound_ok ok
  cases cells with
  | nil => contradiction
  | cons a as =>
    dsimp only at valid
    split at valid <;> try contradiction
    cases valid
    exact cells_correct body

theorem sequence_correct {tp : TypedDeclProg} {lay : SoaLayout}
    {ds : List TypedDynamicsDecl} {ls : List Loop}
    (ok : ds.mapM (lower tp lay) = .ok ls) :
    Correct lay.memLayout (ls.flatMap Loop.wasm) (ls.flatMap Loop.writes) := by
  induction ds generalizing ls with
  | nil =>
    rw [List.mapM_nil] at ok
    cases ok
    exact Correct.skip _
  | cons d ds ih =>
    rw [List.mapM_cons] at ok
    obtain ⟨_,one,next⟩ := bound_ok ok
    obtain ⟨_,rest,final⟩ := bound_ok next
    cases final
    exact (loop_correct one).join (ih rest)
end WrelaVerify.Columns