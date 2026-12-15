/- A sheaf observation depends on the actual indexed hypervectors AND
   their active mask. Bind the calculation to evalTypedExpr, precisely at
   the held subexpression used by refreshHoldSlots. -/
import WrelaVerify.Orbit

namespace WrelaVerify.Projection
open WrelaCore WrelaLang FieldEffects

def checkSlice (v : View) (p : TypedDeclProg) (lay : SoaLayout) (pd : PoolLayoutDesc)
    (e : TypedExpr) : Bool :=
  match e with
  | .call _ .i32 clk _ "sheaf_h1"
      [.sliceAll _ .hv4k _ _ en dom fld,.var _ _ _ _ edge] =>
    decide (lay.pools.find? (·.poolName == dom) = some pd) &&
    alwaysFires p clk && tracksPool v lay pd &&
    covers v lay ("entity." ++ en ++ "." ++ fld) pd.maxCap &&
    match topologyOfDom p.env edge with
    | none => false
    | some t =>
      let es := edgeList t.space t.radius t.boundary
      es.length ≤ 524287 && es.any fun (i,j) => i != j && i < pd.maxCap && j < pd.maxCap
  | _ => false

def lawKey (lw : TypedLawDecl) (i : Nat) : String :=
  "law:" ++ lw.name ++ "#" ++ toString i

def reading (p : TypedDeclProg) (lay : SoaLayout) (key : String)
    (m : Mem) (e : TypedExpr) (fuel : Nat) : DeclVal :=
  (evalTypedExpr fuel (((root p lay m key).childHold "l").childHold "a") m e).1

theorem reading_agrees (v : View) (p : TypedDeclProg) (lay : SoaLayout) (pd : PoolLayoutDesc)
    (key : String) (a b : Mem) (e : TypedExpr) (fuel : Nat)
    (ok : checkSlice v p lay pd e = true) (h : Agrees v a b) :
    reading p lay key a e (fuel+1) = reading p lay key b e (fuel+1) := by
  unfold checkSlice at ok
  split at ok <;> try contradiction
  rename_i en dom fld _ _ _ _ edge
  simp only [Bool.and_eq_true,decide_eq_true_eq] at ok
  obtain ⟨⟨⟨⟨find,_⟩,pool⟩,cols⟩,_⟩ := ok
  have active : (List.range pd.maxCap).map (readBitset lay a pd.activeMaskCol) =
      (List.range pd.maxCap).map (readBitset lay b pd.activeMaskCol) :=
    List.map_congr_left fun i hi => h.bit pool i (List.mem_range.mp hi)
  have vals : (List.range pd.maxCap).map (readSoaVal 16 (typesOf p) lay a
          ("entity." ++ en ++ "." ++ fld) .hv4k) =
      (List.range pd.maxCap).map (readSoaVal 16 (typesOf p) lay b
          ("entity." ++ en ++ "." ++ fld) .hv4k) :=
    List.map_congr_left fun i hi =>
      h.read (cell_of_covers cols i (List.mem_range.mp hi)) _ _ rfl 15
  simp only [reading,root,EvalCtx.childHold,evalTypedExpr,evalCall,beq_self_eq_true,ite_true,
    Bool.false_eq_true,ite_false,find,vals,active]

theorem refresh_slice (v : View) (p : TypedDeclProg) (lay : SoaLayout) (pd : PoolLayoutDesc)
    (e : TypedExpr) (ok : checkSlice v p lay pd e = true)
    (ctx : EvalCtx) (tick fuel : Nat) (m : Mem) :
    refreshHoldExpr fuel ctx tick false 62 m e = m ∧
      clockFiresAt p.env (typesOf p) lay m tick e.clk = true := by
  unfold checkSlice at ok
  split at ok <;> try contradiction
  simp only [Bool.and_eq_true] at ok
  exact ⟨rfl,fires ok.1.1.1.2 _ _ _ _⟩

def heldZero? : TypedExpr → Option TypedExpr
  | .binop _ .bool _ _ .eq (.unop _ .i32 _ _ .hold arg) (.lit _ .i32 _ _ 0) => some arg
  | _ => none

def heldAt (lay : SoaLayout) (key : String) : Option HoldSlotDesc :=
  lay.findHoldSlotByKey (lay.holdChild key "l")

def checkCell (lay : SoaLayout) (key : String) (m : Mem) (value : DeclVal) : Bool :=
  match heldAt lay key with
  | none => false
  | some slot =>
    match lay.findCol slot.colPrefix with
    | none => false
    | some c =>
      let sp := c.elemSpan 0
      let bs := encodeLeafVal .i32 value
      slot.card == 1 && c.card == 1 && c.elemTy == .i32 && c.elemBytes == 4 &&
      decide (sp.seg ≠ .state ∨ 4 ≤ sp.off) && sp.inBounds m &&
      bs.length == sp.len && (evalBinOp .eq .bool (decodeLeafVal .i32 bs)
        (.intV (maskDeclInt .i32 0))).asBool

theorem checkCell_size (lay : SoaLayout) (key : String) (a b : Mem)
    (value : DeclVal) (size : SameSize a b) :
    checkCell lay key a value = checkCell lay key b value := by
  unfold SameSize at size
  simp only [checkCell,ByteSpan.inBounds,size]

theorem cell_value (lay : SoaLayout) (key : String) (m : Mem) (types : List TypeDecl)
    (value : DeclVal) (tick : Nat) (ok : checkCell lay key m value = true) :
    ∃ slot, heldAt lay key = some slot ∧ slot.card = 1 ∧
      (evalBinOp .eq .bool
        (readSoaVal 16 types lay
          (commit (writeSoaVal 16 types lay m slot.colPrefix .i32 0 value) tick)
          slot.colPrefix .i32 0)
        (.intV (maskDeclInt .i32 0))).asBool = true := by
  unfold checkCell at ok
  split at ok <;> try contradiction
  rename_i slot found
  split at ok <;> try contradiction
  rename_i c col
  simp only [Bool.and_eq_true,beq_iff_eq,decide_eq_true_eq] at ok
  obtain ⟨⟨⟨⟨⟨⟨⟨card,_⟩,_⟩,_⟩,outside⟩,fits⟩,width⟩,valid⟩ := ok
  refine ⟨slot,found,card,?_⟩
  let sp := c.elemSpan 0
  let bs := encodeLeafVal .i32 value
  let next := (m.writeSpan sp bs).getD m
  have prior : (m.readSpan sp).isSome = true := by
    simp only [ByteSpan.inBounds,decide_eq_true_eq] at fits
    simp only [Mem.readSpan,sp,fits,ite_true,Option.isSome_some]
  have after : (commit next tick).readSpan sp = some bs := by
    have keep : Keeps (.bytes sp) next (commit next tick) :=
      tick_keeps (.bytes sp) next _ True.intro outside
    rw [keep.2]
    unfold next
    rw [read_replace]
    simp only [bs,sp,width,prior,beq_self_eq_true,Bool.and_self,ite_true]
  have read (x : Mem) :
      readSoaVal 16 types lay x slot.colPrefix .i32 0 =
        match x.readSpan sp with
        | some data => decodeLeafVal .i32 data
        | none => defaultDeclVal 15 types .i32 := by
    rw [readSoaVal.eq_def]
    simp only [col,sp]
    cases x.readSpan (c.elemSpan 0) <;> rfl
  have write : writeSoaVal 16 types lay m slot.colPrefix .i32 0 value = next := by
    rw [writeSoaVal.eq_def]
    simp only [col,next,bs,sp]
  rw [write,read,after]
  exact valid

def checkSample (p : TypedDeclProg) (lay : SoaLayout) (pd : PoolLayoutDesc)
    (key : String) (arg : TypedExpr) (m : Mem) : Bool :=
  (List.range pd.maxCap).all (readBitset lay m pd.activeMaskCol) &&
  checkCell lay key m (reading p lay key m arg 1024)

/-- Refresh actually writes the value we checked. The subsequent tick
    commit cannot change the queried cell. -/
theorem held_observed (p : TypedDeclProg) (lay : SoaLayout) (v : View) (pd : PoolLayoutDesc)
    (key : String) (e arg : TypedExpr) (a b : Mem) (tick fuel : Nat)
    (goal : heldZero? e = some arg) (slice : checkSlice v p lay pd arg = true)
    (h : Agrees v a b) (sample : checkSample p lay pd key arg b = true) :
    let ctx := root p lay a key
    let next := commit (refreshHoldExpr 1024 ctx tick false 64 a e) tick
    (evalTypedExpr (fuel+3) (root p lay next key) next e).1.asBool = true := by
  have cellOK := (Bool.and_eq_true_iff.mp sample).2
  rw [← reading_agrees v p lay pd key a b arg 1023 slice h,
      ← checkCell_size lay key a b _ h.size] at cellOK
  obtain ⟨slot,found,one,hit⟩ := cell_value lay key a (typesOf p) _ tick cellOK
  obtain ⟨nested,fast⟩ := refresh_slice v p lay pd arg slice
    (((root p lay a key).childHold "l").childHold "a") tick 1024 a
  dsimp only
  unfold heldAt at found
  have written : ∀ exp, heldZero? exp = some arg →
      refreshHoldExpr 1024 (root p lay a key) tick false 64 a exp =
        writeSoaVal 16 (typesOf p) lay a slot.colPrefix .i32 0
          (reading p lay key a arg 1024) := by
    intro exp he
    unfold heldZero? at he
    split at he <;> try contradiction
    injection he with same
    rw [refreshHoldExpr]
    rw [refreshHoldExpr,refreshHoldExpr]
    dsimp only
    rw [same,nested]
    simp only [root,EvalCtx.childHold,fast,Bool.or_true,ite_true,found,one,Nat.zero_mod,reading]
  rw [written _ goal]
  unfold heldZero? at goal
  split at goal <;> try contradiction
  simp only [evalTypedExpr,root,EvalCtx.childHold,found,one,Nat.zero_mod]
  exact hit

end WrelaVerify.Projection
