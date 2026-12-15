/- Specialize first-order row expressions at a fixed layout. This
   optimization is confined to the reference evaluator. It cannot
   consult a compiled artifact or choose to skip an input lane. -/
import WrelaVerify.LocalExpr

namespace WrelaVerify.ReductionRows
open WrelaCore WrelaLang

/-- A step may only replace ordinary call dispatch after ruling out
    every intrinsic. Any new intrinsic must re-establish this proof. -/
private def intrinsics : List String :=
  ["min","max","abs","isqrt","$index_at","clamp",
   "xor_bind","permute","bundle_maj","popcnt","hamming","to_fix16",
   "to_i32","to_u32","q15_raw","phasor_re","phasor_im","lo16",
   "pack24","sdf_luma8","ht8_get","ht8_status","ht8_put","pack8_i32",
   "topk8","fwht8","walsh8","lane8","lane8_i32","lane24"]

theorem userCall (p : TypedDeclProg) (ty : DeclTy) (fn : String) (x : TypedExpr)
    (arg : DeclVal) (h : fn ∉ intrinsics) : evalIntrinsic p ty fn [x] [arg] = none := by
  simp only [intrinsics,List.mem_cons,not_or,List.not_mem_nil,not_false_eq_true] at h
  unfold evalIntrinsic
  simp_all

/-- Compare bytes, not column digests. Include the segment size for
    exact out-of-bounds behavior even on a truncated input memory. -/
def unchanged (col : SoaColumn) (a b : Mem) : Bool :=
  let left := getSeg a col.seg
  let right := getSeg b col.seg
  let limit := col.off + col.card * col.elemBytes
  left.size == right.size && left.extract col.off limit == right.extract col.off limit

private theorem slice_equal {x y : List UInt8} {base n start k : Nat}
    (h : (x.drop base).take n = (y.drop base).take n) (le : start + k ≤ n) :
    (x.drop (base+start)).take k = (y.drop (base+start)).take k := by
  have eq := congrArg (fun w => (w.drop start).take k) h
  simp only [List.drop_take, List.take_take, Nat.min_eq_left (by omega : k ≤ n-start),
    List.drop_drop] at eq
  exact eq

theorem unchanged_read (col : SoaColumn) (a b : Mem) (h : unchanged col a b = true)
    (i : Nat) (hi : i < col.card) :
    a.readSpan (col.elemSpan i) = b.readSpan (col.elemSpan i) := by
  simp only [unchanged,Bool.and_eq_true,beq_iff_eq] at h
  have equal := congrArg byteList h.2
  simp only [byteList,ByteArray.data_extract,Array.toList_extract,List.extract_eq_take_drop,
    Nat.add_sub_cancel_left] at equal
  have bound : i * col.elemBytes + col.elemBytes ≤ col.card * col.elemBytes := by
    rw [← Nat.succ_mul]
    exact Nat.mul_le_mul_right _ hi
  simp only [Mem.readSpan,SoaColumn.elemSpan,byteList_length, h.1]
  split
  · exact congrArg some (slice_equal equal bound)
  · rfl

structure Row (prog : TypedDeclProg) (lay : SoaLayout) (v : String) (fuel : Nat) (e : TypedExpr) where
  apply : Mem → DeclVal → DeclVal
  same : Mem → Mem → Bool
  stable : ∀ a b, same a b = true → ∀ i, apply a i = apply b i
  sound : ∀ (ctx : EvalCtx) (m : Mem) (i : DeclVal), ctx.prog = prog → ctx.lay = lay →
    ctx.inPrev = false → ctx.findLocal v = some i →
    evalTypedExpr fuel ctx m e = (apply m i,m)

private def read (col : SoaColumn) (m : Mem) (i : Int) : DeclVal :=
  if 0 ≤ i ∧ i.natAbs < col.card then
    match m.readSpan (col.elemSpan i.natAbs) with
    | some bs => decodeLeafVal .i32 bs
    | none => .intV 0
  else .intV 0

private theorem read_eq (ctx : EvalCtx) (m : Mem) (name dom : String) (i : Int)
    (col : SoaColumn) (h : ctx.lay.findCol name = some col) :
    readIndexed ctx.types ctx.prog.env ctx.lay m name dom .i32 i = read col m i := by
  simp only [readIndexed,read,readSoaVal,defaultDeclVal,h]
  split <;> first | rfl | split <;> rfl

/-- Specialization is partial. Unsupported expressions retain their
    ordinary interpretation, including every possible memory effect. -/
def compile (prog : TypedDeclProg) (lay : SoaLayout) (v : String) : (n : Nat) → (e : TypedExpr) → Option (Row prog lay v n e)
  | 0, _ => none
  | _+1, .lit _ ty _ _ x => some ⟨fun _ _ => .intV (maskDeclInt ty x), fun _ _ => true, by intros; rfl, by intros; rfl⟩
  | _+1, .boolLit _ _ _ b => some ⟨fun _ _ => .boolV b, fun _ _ => true, by intros; rfl, by intros; rfl⟩
  | _+1, .var _ _ _ _ x =>
    if h : x = v then some ⟨fun _ i => i, fun _ _ => true, by intros; rfl, by
      intro ctx m i _ _ _ eq
      rw [evalTypedExpr]
      simp only [h,eq]⟩ else none
  | n+1, .indexGet _ .i32 _ _ base dom ix => do
    let arg ← compile prog lay v n ix
    match h : lay.findCol ("field." ++ base) with
    | none => none
    | some col =>
      return ⟨fun m i => read col m (arg.apply m i).asInt,
        fun a b => unchanged col a b && arg.same a b, by
        intro a b ok i
        obtain ⟨stable,ix⟩ := Bool.and_eq_true_iff.mp ok
        rw [arg.stable a b ix]
        unfold read
        split
        · rename_i inRange
          rw [unchanged_read col a b stable _ inRange.2]
        · rfl, by
        intro ctx m i p l prev value
        rw [evalTypedExpr]
        simp only [arg.sound (ctx.childHold "i") m i p l prev value, prev, Bool.false_eq_true, ↓reduceIte,
                   read_eq ctx m ("field." ++ base) dom _ col (l ▸ h)]⟩
  | n+1, .binop _ ty _ _ op x y => do
    let a ← compile prog lay v n x
    let b ← compile prog lay v n y
    return ⟨fun m i => evalBinOp op ty (a.apply m i) (b.apply m i), fun x y => a.same x y && b.same x y, by
      intro u w ok i
      obtain ⟨ha,hb⟩ := Bool.and_eq_true_iff.mp ok
      rw [a.stable u w ha,b.stable u w hb], by
      intro ctx m i p l prev value
      rw [evalTypedExpr]
      simp only [a.sound (ctx.childHold "l") m i p l prev value,
                 b.sound (ctx.childHold "r") m i p l prev value]⟩
  | n+1, .unop _ _ _ _ .not x => do
    let a ← compile prog lay v n x
    return ⟨fun m i => .boolV (!(a.apply m i).asBool), a.same, by
      intro u w ok i
      rw [a.stable u w ok], by
      intro ctx m i p l prev value
      rw [evalTypedExpr]
      simp only [a.sound (ctx.childHold "a") m i p l prev value]⟩
  | n+1, .call _ ty _ _ fn [x] => do
    if h : Projection.ordinary fn = true ∧ fn ∉ intrinsics then
      let a ← compile prog lay v n x
      match found : prog.steps.find? (·.name == fn) with
      | none => none
      | some st =>
        match params : st.params with
        | [(name,_)] =>
          let b ← compile prog lay name n st.body
          return ⟨fun m i => b.apply m (a.apply m i), fun x y => a.same x y && b.same x y, by
            intro u w ok i
            obtain ⟨ha,hb⟩ := Bool.and_eq_true_iff.mp ok
            rw [a.stable u w ha,b.stable u w hb], by
            intro ctx m i p l prev value
            have eq : evalArgs (evalTypedExpr n) ctx m [x] = ([a.apply m i],m,1) := by
              have zero : "arg" ++ toString (0:Nat) = "arg0" := rfl
              simp only [evalArgs,List.foldl_cons,List.foldl_nil,zero,
                a.sound (ctx.childHold "arg0") m i p l prev value]
            have source : ctx.prog.steps.find? (·.name == fn) = some st := p ▸ found
            rw [evalTypedExpr,Projection.ordinary_call _ _ _ _ _ _ h.1]
            unfold evalOrdinaryCall
            rw [eq]
            dsimp only
            rw [show [a.apply m i].reverse = [a.apply m i] from rfl,
              userCall _ _ _ _ _ h.2,source]
            dsimp only
            exact b.sound _ m _ p l prev (by simp [EvalCtx.findLocal,params])⟩
        | _ => none
    else none
  | n+1, .ifE _ _ _ _ x y z => do
    let c ← compile prog lay v n x
    let a ← compile prog lay v n y
    let b ← compile prog lay v n z
    return ⟨fun m i => if (c.apply m i).asBool then a.apply m i else b.apply m i,
      fun x y => c.same x y && a.same x y && b.same x y, by
      intro u w ok i
      simp only [Bool.and_eq_true] at ok
      rw [c.stable u w ok.1.1, a.stable u w ok.1.2, b.stable u w ok.2], by
      intro ctx m i p l prev value
      rw [evalTypedExpr]
      simp only [c.sound (ctx.childHold "c") m i p l prev value,
                 a.sound (ctx.childHold "t") m i p l prev value,
                 b.sound (ctx.childHold "e") m i p l prev value]
      split <;> rfl⟩
  | _+1, _ => none

/-- Keep the compiled row outside the loop in generated native code.
    Passing the closure only as a fold body let specialization rebuild
    the same tree once per element. -/
private def chooseEvaluator {prog : TypedDeclProg} {lay : SoaLayout} {v : String}
    {n : Nat} {body : TypedExpr} (row : Option (Row prog lay v n body)) (prior : Bool)
    (lane : Mem → Nat → DeclVal × Mem) :=
  if prior then lane else
    match row with
  | none => lane
  | some row => fun mem i => (row.apply mem (.intV i),mem)

@[noinline] private def consume {prog : TypedDeclProg} {lay : SoaLayout} {v : String}
    {n : Nat} {body : TypedExpr} (row : Option (Row prog lay v n body)) (prior : Bool)
    (lane : Mem → Nat → DeclVal × Mem) (idxs : List Nat) (m : Mem) :=
  let fast := chooseEvaluator row prior lane
  let (revVals, mFinal) := idxs.foldl (fun (acc, cm) (idx : Nat) =>
    let (bv, cm') := fast cm idx
    (bv :: acc, cm')) ([], m)
  (DeclVal.arrayV revVals.reverse, mFinal)

private def gather (n : Nat) (ctx : EvalCtx) (m : Mem) (v dom : String) (body : TypedExpr) :=
  let bCtx := ctx.childHold "b"
  let c := max 1 ((domainCardOf ctx.prog.env dom).getD 1)
  let idxs := match ctx.lay.pools.find? (fun pd => pd.poolName == dom) with
    | some pd => poolActiveIndices ctx.lay m pd
    | none => List.range ((domainCardOf ctx.prog.env dom).getD 0)
  let lane := fun (mem : Mem) (i : Nat) =>
    evalTypedExpr n {bCtx.pushLocal v (.intV i) with
      loopFlatIdx := ctx.loopFlatIdx * c + i} mem body
  consume (compile ctx.prog ctx.lay v n body) ctx.inPrev lane idxs m

private theorem gather_eq (n : Nat) (ctx : EvalCtx) (m : Mem) (v dom : String) (body : TypedExpr)
    (sp : Span) (ty : DeclTy) (clk : ClockId) (sc : BlanketScope) :
    gather n ctx m v dom body =
      evalTypedExpr (n+1) ctx m (.forExpr sp ty clk sc v dom body) := by
  unfold gather consume
  let c := max 1 ((domainCardOf ctx.prog.env dom).getD 1)
  let lane := fun (mem : Mem) (i : Nat) =>
    evalTypedExpr n {(ctx.childHold "b").pushLocal v (.intV i) with
      loopFlatIdx := ctx.loopFlatIdx * c + i} mem body
  have eq : chooseEvaluator (compile ctx.prog ctx.lay v n body) ctx.inPrev lane = lane := by
    unfold chooseEvaluator
    cases prev : ctx.inPrev
    · cases h : compile ctx.prog ctx.lay v n body with
      | none => rfl
      | some row =>
        funext mem i
        exact (row.sound {(ctx.childHold "b").pushLocal v (.intV i) with
          loopFlatIdx := ctx.loopFlatIdx * c + i} mem (.intV i) rfl rfl prev
          (by simp [EvalCtx.findLocal,EvalCtx.pushLocal])).symm
    · rfl
  dsimp only [lane,c] at eq
  dsimp only
  rw [eq]
  rfl

/-- Use the prepared closure for supported row expressions nested
    below reductions and comparisons. The initial value and source
    still execute in order, even for an impure initializer. -/
private def evaluate : (n : Nat) → (ctx : EvalCtx) → (m : Mem) → (e : TypedExpr) →
    {r : DeclVal × Mem // r = evalTypedExpr n ctx m e}
  | n+1, ctx, m, .forExpr sp ty clk sc v dom body =>
    ⟨gather n ctx m v dom body, gather_eq n ctx m v dom body sp ty clk sc⟩
  | n+1, ctx, m, .soacMap sp ty clk sc v dom body =>
    ⟨gather n ctx m v dom body, by
      rw [gather_eq n ctx m v dom body sp ty clk sc]
      rfl⟩
  | n+1, ctx, m, .soacReduce _ ty _ _ op init src =>
    let x := evalTypedExpr n (ctx.childHold "i") m init
    let ys := evaluate n (ctx.childHold "s") x.2 src
    let elems := match ys.val.1 with | .arrayV xs => xs | y => [y]
    ⟨(elems.foldl (evalSoacOp op ty) x.1,ys.val.2),by
      dsimp only [elems]
      rw [ys.property, evalTypedExpr]
      rfl⟩
  | n+1, ctx, m, .binop _ ty _ _ op l r =>
    let a := evaluate n (ctx.childHold "l") m l
    let b := evaluate n (ctx.childHold "r") a.val.2 r
    ⟨(evalBinOp op ty a.val.1 b.val.1,b.val.2),by
      rw [b.property, a.property, evalTypedExpr]⟩
  | n, ctx, m, e => ⟨evalTypedExpr n ctx m e,rfl⟩

/-- Explicitly substitute the certified expression evaluator only in
    named probes and laws. It has no effect on either transition model. -/
def value (n : Nat) (ctx : EvalCtx) (m : Mem) (e : TypedExpr) : DeclVal :=
  (evaluate n ctx m e).val.1

private theorem value_eq (n : Nat) (ctx : EvalCtx) (m : Mem) (e : TypedExpr) :
    value n ctx m e = (evalTypedExpr n ctx m e).1 :=
  congrArg Prod.fst (evaluate n ctx m e).property

def probes (p : TypedDeclProg) (lay : SoaLayout) (m : Mem) (fuel : Nat := 1024) :
    List (String × DeclVal) :=
  let types : List TypeDecl := p.raw.items.filterMap fun | .typeDecl d => some d | _ => none
  let (revOut, _) := p.probes.foldl (fun (acc, pi) pr =>
    let ctx : EvalCtx :=
      { prog := p, types := types, lay := lay, mPrev := m,
        holdPath := "probe:" ++ pr.name ++ "#" ++ toString pi }
    ((pr.name, value fuel ctx m pr.expr) :: acc, pi + 1)) ([], 0)
  revOut.reverse

/-- A law uses its declaration index even if earlier clocks did not fire.
    Endpoints and scheduled samples share exactly this denotation. -/
def lawAt (p : TypedDeclProg) (lay : SoaLayout) (types : List TypeDecl)
    (m : Mem) (lw : TypedLawDecl) (li : Nat) (fuel : Nat := 1024) : Bool :=
  let ctx : EvalCtx :=
    { prog := p, types := types, lay := lay, mPrev := m,
      holdPath := "law:" ++ lw.name ++ "#" ++ toString li }
  (value fuel ctx m lw.expr).asBool

/-- Evaluate all named laws at a snapshot, irrespective of their clocks. -/
def laws (p : TypedDeclProg) (lay : SoaLayout) (m : Mem) (fuel : Nat := 1024) :
    List (String × Bool) :=
  let types : List TypeDecl := p.raw.items.filterMap fun | .typeDecl d => some d | _ => none
  p.laws.zipIdx.map fun (lw, li) => (lw.name, lawAt p lay types m lw li fuel)

@[csimp] theorem probes_eq : @evalProbes = @probes := by
  funext p lay m fuel
  simp only [evalProbes,probes,value_eq] <;> rfl

@[csimp] theorem lawAt_eq : @evalLawAt = @lawAt := by
  funext p lay types m lw li fuel
  simp only [evalLawAt,lawAt,value_eq] <;> rfl

@[csimp] theorem laws_eq : @evalLaws = @laws := by
  funext p lay m fuel
  simp only [evalLaws,laws,lawAt_eq] <;> rfl

/-- A positive result is evidence about a particular pair of memories.
    Reject pools, effects, previous reads and any unsupported expression. -/
def sameInputs (p : TypedDeclProg) (lay : SoaLayout) (a b : Mem) :
    Nat → TypedExpr → Bool
  | 0, _ => false
  | _+1, .lit .. | _+1, .boolLit .. => true
  | n+1, .binop _ _ _ _ _ l r | n+1, .soacReduce _ _ _ _ _ l r =>
    sameInputs p lay a b n l && sameInputs p lay a b n r
  | n+1, .forExpr _ _ _ _ v dom body =>
    (lay.pools.find? (·.poolName == dom)).isNone &&
      (compile p lay v n body).any (fun row => row.same a b)
  | _+1, _ => false

private theorem pureLanes (f : List DeclVal × Mem → Nat → List DeclVal × Mem)
    (g : Nat → DeclVal) (xs : List Nat) (m : Mem)
    (ok : ∀ acc i, f (acc,m) i = (g i :: acc,m)) (acc : List DeclVal) :
    xs.foldl f (acc,m) = ((xs.map g).reverse ++ acc,m) := by
  induction xs generalizing acc with
  | nil => rfl
  | cons i xs ih =>
    rw [List.foldl_cons,ok,ih]
    simp

private theorem pureComprehension (ctx : EvalCtx) (m : Mem) (n : Nat)
    (sp : Span) (ty : DeclTy) (clk : ClockId) (sc : BlanketScope)
    (v dom : String) (body : TypedExpr) (row : Row ctx.prog ctx.lay v n body)
    (dense : ctx.lay.pools.find? (·.poolName == dom) = none) (hp : ctx.inPrev = false) :
    evalTypedExpr (n+1) ctx m (.forExpr sp ty clk sc v dom body) =
      (.arrayV ((List.range ((domainCardOf ctx.prog.env dom).getD 0)).map
        (fun (i : Nat) => row.apply m (.intV (Int.ofNat i)))),m) := by
  rw [evalTypedExpr]
  simp only [dense]
  let c := max 1 ((domainCardOf ctx.prog.env dom).getD 1)
  rw [pureLanes _ (fun (i : Nat) => row.apply m (.intV (Int.ofNat i)))]
  · simp
  · intro acc i
    have eq := row.sound {(ctx.childHold "b").pushLocal v (.intV i) with
        loopFlatIdx := ctx.loopFlatIdx*c+i} m (.intV i) rfl rfl hp
        (by simp [EvalCtx.pushLocal,EvalCtx.findLocal])
    simp only [c] at eq
    dsimp only
    erw [eq]
    rfl

/-- Every recognized expression reads only its compared columns.
    This states value equality and preservation of both memories. -/
theorem sameInputs_sound (a b : Mem) (n : Nat) (ctx : EvalCtx) (e : TypedExpr)
    (prev : ctx.inPrev = false)
    (h : sameInputs ctx.prog ctx.lay a b n e = true) :
    ∃ out, evalTypedExpr n ctx a e = (out,a) ∧
        evalTypedExpr n {ctx with mPrev := b} b e = (out,b) := by
  induction n generalizing ctx e with
  | zero => contradiction
  | succ n ih =>
    cases e with
    | lit | boolLit => exact ⟨_,rfl,rfl⟩
    | binop _ ty _ _ op l r =>
      simp only [sameInputs,Bool.and_eq_true] at h
      obtain ⟨x,xa,xb⟩ := ih (ctx.childHold "l") l prev h.1
      obtain ⟨y,ya,yb⟩ := ih (ctx.childHold "r") r prev h.2
      refine ⟨evalBinOp op ty x y, ?_, ?_⟩
      · rw [evalTypedExpr]
        simp only [xa,ya]
        try rfl
      · rw [evalTypedExpr]
        erw [xb]
        dsimp only
        erw [yb]
        try rfl
    | soacReduce _ ty _ _ op l r =>
      simp only [sameInputs,Bool.and_eq_true] at h
      obtain ⟨x,xa,xb⟩ := ih (ctx.childHold "i") l prev h.1
      obtain ⟨y,ya,yb⟩ := ih (ctx.childHold "s") r prev h.2
      let xs := match y with | .arrayV zs => zs | z => [z]
      refine ⟨xs.foldl (evalSoacOp op ty) x, ?_, ?_⟩
      · rw [evalTypedExpr]
        simp only [xa,ya]
        try rfl
      · rw [evalTypedExpr]
        erw [xb]
        dsimp only
        erw [yb]
        try rfl
    | forExpr sp ty clk sc v dom body =>
      simp only [sameInputs,Bool.and_eq_true,Option.isNone_iff_eq_none] at h
      cases compiled : compile ctx.prog ctx.lay v n body with
      | none => simp [compiled] at h
      | some row =>
        have same : row.same a b = true := by simpa [compiled] using h.2
        rw [pureComprehension ctx a n sp ty clk sc v dom body row h.1 prev,
            pureComprehension {ctx with mPrev := b} b n sp ty clk sc v dom body row h.1 prev]
        simp only [row.stable a b same]
        exact ⟨_,rfl,rfl⟩
    | _ => contradiction

def sameLaws (p : TypedDeclProg) (lay : SoaLayout) (a b : Mem) : Bool :=
  p.laws.all (fun law => sameInputs p lay a b 1024 law.expr)

theorem sameLaws_sound (p : TypedDeclProg) (lay : SoaLayout) (a b : Mem)
    (ok : sameLaws p lay a b) : evalLaws p lay a = evalLaws p lay b := by
  unfold evalLaws
  apply List.map_congr_left
  rintro ⟨law,i⟩ hi
  have member : law ∈ p.laws := by
    have h := List.mem_map_of_mem (f := Prod.fst) hi
    simpa using h
  let ctx : EvalCtx := { prog := p, types := p.raw.items.filterMap fun | .typeDecl d => some d | _ => none
                         lay := lay, mPrev := a, holdPath := "law:" ++ law.name ++ "#" ++ toString i }
  have guard := List.all_eq_true.mp ok law member
  obtain ⟨x,hx,hy⟩ := sameInputs_sound a b 1024 ctx law.expr rfl guard
  dsimp only [evalLawAt]
  erw [hx,hy]

/-- Refresh independently in declaration order. A miss in one expression
    has no bearing on another. Missing rows always use the reference. -/
def refresh {α β : Type} (same : α → Bool) (run : α → β) :
    List α → List β → List β
  | [], _ => []
  | xs, [] => xs.map run
  | x::xs, y::ys => (if same x then y else run x) :: refresh same run xs ys

theorem refresh_exact {α β : Type} (same : α → Bool) (before after : α → β)
    (stable : ∀ x, same x = true → before x = after x)
    (xs : List α) (old : List β) (valid : old = xs.map before) :
    refresh same after xs old = xs.map after := by
  subst old
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map_cons, refresh, ih]
    split
    · rename_i h
      rw [stable x h]
    · rfl

def lawResult (p : TypedDeclProg) (lay : SoaLayout) (m : Mem) (item : TypedLawDecl × Nat) :=
  let types := p.raw.items.filterMap fun | .typeDecl d => some d | _ => none
  (item.1.name,evalLawAt p lay types m item.1 item.2)

def probeResult (p : TypedDeclProg) (lay : SoaLayout) (m : Mem) (item : TypedProbeDecl × Nat) :=
  let types := p.raw.items.filterMap fun | .typeDecl d => some d | _ => none
  let ctx : EvalCtx := {prog := p, types, lay, mPrev := m,
                        holdPath := "probe:" ++ item.1.name ++ "#" ++ toString item.2}
  (item.1.name,value 1024 ctx m item.1.expr)

theorem probes_indexed (p : TypedDeclProg) (lay : SoaLayout) (m : Mem) :
    evalProbes p lay m = p.probes.zipIdx.map (probeResult p lay m) := by
  rw [probes_eq]
  let f := probeResult p lay m
  have fold (xs : List TypedProbeDecl) (rev : List (String × DeclVal)) (idx : Nat) :
      (xs.foldl (fun (acc,pi) pr => (f (pr,pi) :: acc,pi+1)) (rev,idx)).1.reverse =
        rev.reverse ++ (xs.zipIdx idx).map f := by
    induction xs generalizing rev idx with
    | nil => simp
    | cons x xs ih =>
      simp only [List.foldl_cons, ih, List.reverse_cons, List.zipIdx_cons,
        List.map_cons, List.append_assoc, List.singleton_append]
  exact (fold p.probes [] 0).trans (by rfl)

def reuseLaws (p : TypedDeclProg) (lay : SoaLayout) (a b : Mem) (prev : List (String × Bool)) :=
  refresh (fun (i : TypedLawDecl × Nat) => sameInputs p lay a b 1024 i.1.expr)
    (lawResult p lay b) p.laws.zipIdx prev

theorem reuseLaws_exact (p : TypedDeclProg) (lay : SoaLayout) (a b : Mem)
    (prev : List (String × Bool)) (ok : prev = evalLaws p lay a) :
    reuseLaws p lay a b prev = evalLaws p lay b := by
  refine refresh_exact _ (lawResult p lay a) _ ?_ _ _ ok
  rintro ⟨lw,li⟩ h
  let ctx : EvalCtx := { prog := p, types := p.raw.items.filterMap fun | .typeDecl d => some d | _ => none
                         lay, mPrev := a, holdPath := "law:" ++ lw.name ++ "#" ++ toString li }
  obtain ⟨x,hx,hy⟩ := sameInputs_sound a b 1024 ctx lw.expr rfl h
  dsimp only [lawResult,evalLawAt]
  erw [hx,hy]

def reuseProbes (p : TypedDeclProg) (lay : SoaLayout) (a b : Mem)
    (prev : List (String × DeclVal)) :=
  refresh (fun (i : TypedProbeDecl × Nat) => sameInputs p lay a b 1024 i.1.expr)
    (probeResult p lay b) p.probes.zipIdx prev

theorem reuseProbes_exact (p : TypedDeclProg) (lay : SoaLayout) (a b : Mem)
    (prev : List (String × DeclVal)) (ok : prev = evalProbes p lay a) :
    reuseProbes p lay a b prev = evalProbes p lay b := by
  rw [probes_indexed] at ok ⊢
  refine refresh_exact _ (probeResult p lay a) _ ?_ _ _ ok
  rintro ⟨pr,pi⟩ h
  let ctx : EvalCtx := { prog := p, types := p.raw.items.filterMap fun | .typeDecl d => some d | _ => none
                         lay, mPrev := a, holdPath := "probe:" ++ pr.name ++ "#" ++ toString pi }
  obtain ⟨x,hx,hy⟩ := sameInputs_sound a b 1024 ctx pr.expr rfl h
  dsimp only [probeResult]
  simp only [value_eq]
  erw [hx,hy]

/-- Each answer is bound to its elaboration, position and previous frame.
    The interval sample monitor is intentionally separate. -/
structure Memo (p : TypedDeclProg) (layout : Option SoaLayout) where
  prior : Mem
  answers : List (String × Bool)
  readouts : List (String × DeclVal)
  exactAt : ∀ l, layout = some l → answers = evalLaws p l prior
  probesAt : ∀ l, layout = some l → readouts = evalProbes p l prior

def endpoint (p : TypedDeclProg) {layout : Option SoaLayout} (lay : SoaLayout)
    (h : layout = some lay) (cache : Option (Memo p layout)) (m : Mem) : Memo p layout :=
  match cache with
  | some old =>
    ⟨m, reuseLaws p lay old.prior m old.answers, reuseProbes p lay old.prior m old.readouts,
      fun l eq => by
        rw [Option.some.inj (eq.symm.trans h)]
        exact reuseLaws_exact _ _ _ _ _ (old.exactAt lay h),
      fun l eq => by
        rw [Option.some.inj (eq.symm.trans h)]
        exact reuseProbes_exact _ _ _ _ _ (old.probesAt lay h)⟩
  | none => ⟨m, evalLaws p lay m, evalProbes p lay m,
      fun l eq => by rw [Option.some.inj (eq.symm.trans h)],
      fun l eq => by rw [Option.some.inj (eq.symm.trans h)]⟩

theorem endpoint_exact (p : TypedDeclProg) {layout : Option SoaLayout} (lay : SoaLayout)
    (h : layout = some lay) (cache : Option (Memo p layout)) (m : Mem) :
    (endpoint p lay h cache m).answers = evalLaws p lay m := by
  have eq := (endpoint p lay h cache m).exactAt lay h
  cases cache <;> exact eq

theorem readouts_exact (p : TypedDeclProg) {layout : Option SoaLayout} (lay : SoaLayout)
    (h : layout = some lay) (cache : Option (Memo p layout)) (m : Mem) :
    (endpoint p lay h cache m).readouts = evalProbes p lay m := by
  have eq := (endpoint p lay h cache m).probesAt lay h
  cases cache <;> exact eq

end WrelaVerify.ReductionRows
