/- Relate one source iteration to the heap effects in source order. No
   rearrangement of the statements in an individual lane is permitted. -/
import WrelaVerify.ColumnMemory

namespace WrelaVerify.Columns
open WrelaLang WrelaCore WrelaIR WrelaBackends WrelaBackends.Direct Shader

theorem literal_expr {e : TypedExpr} {x : String} {v : Int}
    (lit : constRhsKernel? (.varExpr x e) = some v) (f : Nat) (ctx : EvalCtx) (m : Mem) :
    evalTypedExpr (f+1) ctx m e = (.intV v,m) := by
  cases e with
  | lit _ _ _ _ _ =>
    injection lit with h
    subst v
    rw [evalTypedExpr]
    rfl
  | unop _ _ _ _ op a =>
    cases op <;> try contradiction
    cases a with
    | lit _ _ _ _ _ =>
      injection lit with h
      subst v
      rw [evalTypedExpr]
    | _ => contradiction
  | _ => contradiction

structure Cursor (lay : SoaLayout) (idx : String) (i : Nat) (ctx : EvalCtx) : Prop where
  layout : ctx.lay = lay
  live : ctx.inPrev = false
  pos : ctx.findLocal idx = some (.intV (Int.ofNat i))

theorem Cursor.child {lay : SoaLayout} {idx : String} {i : Nat} {ctx : EvalCtx}
    (c : Cursor lay idx i ctx) (tag : String) : Cursor lay idx i (ctx.childHold tag) :=
  ⟨c.layout,c.live,c.pos⟩

theorem same_word {a b : DeclTy} (h : b = .i32 ∨ b = .u32) (same : (a == b) = true) :
    a = b := by
  rcases h with rfl | rfl <;> cases a <;> first | rfl | contradiction

theorem argument_matches {tp : TypedDeclProg} {lay : SoaLayout} {dom idx : String}
    {n i f : Nat} {ty : DeclTy} {dst : SoaColumn} {e : TypedExpr} {a : Argument}
    (ok : argument tp lay dom idx n ty dst e = .ok a)
    (ctx : EvalCtx) (cur : Cursor lay idx i ctx) {m : Mem}
    (wf : WFLayout lay.memLayout m) (lt : i < n) (depth : 1 ≤ f) :
    ∃ v, evalTypedExpr (f+1) ctx m e = (.intV v,m) ∧
      read (BitVec.ofNat 32 i) (view m) a.operand = some (BitVec.ofInt 32 v) := by
  unfold argument at ok
  split at ok
  · split at ok <;> try contradiction
    rename_i h
    obtain ⟨col,field,right⟩ := bound_ok ok
    split at right <;> try contradiction
    cases right
    have evidence := column_storage field
    obtain ⟨found,ht,_,_,align,_,count,_,_,_,_,limit,space⟩ := storage_ok evidence
    simp only [Bool.and_eq_true] at h
    obtain ⟨⟨_,var⟩,same⟩ := h
    rw [beq_iff_eq] at var
    subst_vars
    obtain ⟨v,ref,bits⟩ := read_word ctx.types evidence wf lt
    refine ⟨v,?_,?_⟩
    · cases f with
      | zero => contradiction
      | succ f =>
        rw [evalTypedExpr]
        dsimp only
        rw [evalTypedExpr]
        simp only [(cur.child "i").pos,cur.live,cur.layout,Bool.false_eq_true,↓reduceIte,
          DeclVal.asInt,same_word ht same]
        simp [readIndexed,found,lt,ref]
    · change view m (BitVec.ofNat 32 (col.off / 4) + BitVec.ofNat 32 i) = _
      rw [view_read wf (lane_address align space lt) (by omega),bits]
  · split at ok <;> try contradiction
    cases ok
    exact ⟨_,literal_expr (by assumption) _ _ _,rfl⟩
theorem cell_matches {tp : TypedDeclProg} {lay : SoaLayout} {dom idx : String} {sp : Span}
    {n i f : Nat} {st : TypedDynStmt} {a : Cell}
    (ok : Columns.cell sp tp lay dom idx n st = .ok a)
    (ctx : EvalCtx) (cur : Cursor lay idx i ctx) {m : Mem}
    (wf : WFLayout lay.memLayout m) (lt : i < n) (depth : 2 ≤ f) :
    (evalTypedStmt (f+1) ctx m st).1 = ctx ∧
    Lane lay.memLayout i m (evalTypedStmt (f+1) ctx m st).2 [a.write n] := by
  unfold Columns.cell at ok
  split at ok <;> try contradiction
  split at ok <;> try contradiction
  rename_i h
  rw [beq_iff_eq] at h
  subst_vars
  obtain ⟨dst,storageEq,next⟩ := bound_ok ok
  obtain ⟨arg,rhs,final⟩ := bound_ok next
  cases final
  cases f with
  | zero => contradiction
  | succ f =>
    obtain ⟨v,rhsEq,wire⟩ := argument_matches (f := f) rhs _ (cur.child "rhs") wf lt (by omega)
    rw [evalTypedStmt]
    simp only [rhsEq,cur.pos,cur.layout,Option.getD_some,DeclVal.asInt]
    exact ⟨trivial,store_value ctx.types (column_storage storageEq) wf lt _ _ _ _ wire⟩

theorem Lane.join {l : MemoryLayout} {i : Nat} {m n r : Mem} {as bs : List Write}
    (a : Lane l i m n as) (b : Lane l i n r bs) : Lane l i m r (as ++ bs) := by
  refine ⟨b.wf,b.clock.trans a.clock,b.rest.trans a.rest,?_⟩
  unfold lane
  rw [List.foldl_append]
  exact (congrArg (bs.foldl (effect (BitVec.ofNat 32 i))) a.shader).trans b.shader

theorem body_matches {tp : TypedDeclProg} {lay : SoaLayout} {dom idx : String} {sp : Span}
    {n i f : Nat} {ss : List TypedDynStmt} {as : List Cell}
    (ok : ss.mapM (Columns.cell sp tp lay dom idx n) = .ok as)
    (ctx : EvalCtx) (cur : Cursor lay idx i ctx) {m : Mem} (si : Nat)
    (wf : WFLayout lay.memLayout m) (lt : i < n) (depth : 2 ≤ f) :
    Lane lay.memLayout i m (ss.foldl (fun (c,mm,k) s =>
      let (c1,mm1) := evalTypedStmt (f+1) (c.childHold ("s" ++ toString k)) mm s
      ({c1 with holdPath := c.holdPath},mm1,k+1)) (ctx,m,si)).2.1
      (as.map (Cell.write n)) := by
  induction ss generalizing ctx m si as with
  | nil =>
    rw [List.mapM_nil] at ok
    cases ok
    exact ⟨wf,rfl,rfl,rfl⟩
  | cons s ss ih =>
    rw [List.mapM_cons] at ok
    obtain ⟨a,first,h⟩ := bound_ok ok
    obtain ⟨bs,rest,final⟩ := bound_ok h
    cases final
    obtain ⟨ctxEq,one⟩ := cell_matches first _ (cur.child ("s" ++ toString si)) wf lt depth
    rw [List.foldl_cons]
    dsimp only
    rw [ctxEq]
    exact one.join (ih rest ctx cur (si+1) one.wf)

end WrelaVerify.Columns