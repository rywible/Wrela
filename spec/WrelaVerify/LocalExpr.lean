/- A value-level noninterference check for straight-line lane expressions.
   Checking all step arguments is necessary even if the callee ignores one.
   A step starts with new locals and cannot inherit the caller's index. -/
import WrelaVerify.PoolProjection

namespace WrelaVerify.Projection
open WrelaCore WrelaLang FieldEffects

abbrev Lane := Option (String × Nat)

def BoundAt (ctx : EvalCtx) : Lane → Prop
  | none => True
  | some (x,i) => ctx.findLocal x = some (.intV i)

def FreshAt (x : String) : Lane → Bool
  | none => true
  | some (y,_) => x != y

theorem BoundAt.child {ctx : EvalCtx} {l : Lane} (h : BoundAt ctx l) (s : String) :
    BoundAt (ctx.childHold s) l := by cases l <;> exact h

theorem BoundAt.push {ctx : EvalCtx} {l : Lane} (h : BoundAt ctx l)
    (x : String) (val : DeclVal) (ok : FreshAt x l = true) :
    BoundAt (ctx.pushLocal x val) l := by
  cases l with
  | none => trivial
  | some pair =>
    obtain ⟨y,i⟩ := pair
    have ne : x ≠ y := bne_iff_ne.mp ok
    simp [BoundAt,EvalCtx.findLocal,EvalCtx.pushLocal,ne] at h ⊢
    exact h

def localAccess (v : View) (lay : SoaLayout) (l : Lane) (name : String)
    (ty : DeclTy) (x : String) : Bool :=
  match l with
  | none => false
  | some (y,i) => x == y && leaf ty && cell v lay name i

theorem access_sound {v : View} {ctx : EvalCtx} {l : Lane} (h : BoundAt ctx l)
    {name : String} {ty : DeclTy} {x : String}
    (ok : localAccess v ctx.lay l name ty x = true) :
    ∃ i : Nat, ctx.findLocal x = some (.intV i) ∧ leaf ty = true ∧
      cell v ctx.lay name i = true := by
  cases l with
  | none => cases ok
  | some pair =>
    obtain ⟨y,i⟩ := pair
    simp only [localAccess,Bool.and_eq_true,beq_iff_eq] at ok
    rw [ok.1.1]
    exact ⟨i,h,ok.1.2,ok.2⟩

def ordinary (fn : String) : Bool :=
  fn != "$held_at" && fn != "sdf_luma8" && fn != "sheaf_h1" && fn != "ht_put" && fn != "ht_get" && fn != "sdf_raymarch"

def checkExpr (v : View) (p : TypedDeclProg) (lay : SoaLayout) :
    Nat → Lane → TypedExpr → Bool
  | 0, _, _ => false
  | k+1, l, e =>
    match e with
    | .lit .. | .var .. | .boolLit .. | .strLit .. => true
    | .indexGet _ ty _ _ name _ (.var _ _ _ _ x) =>
      k > 0 && localAccess v lay l ("field." ++ name) ty x
    | .entityField _ ty _ _ en _ (.var _ _ _ _ x) fld =>
      k > 0 && localAccess v lay l ("entity." ++ en ++ "." ++ fld) ty x
    | .unop _ _ _ _ op a =>
      match op with
      | .neg | .not | .bitNot => checkExpr v p lay k l a
      | .prev | .hold => false
    | .binop _ _ _ _ _ a b => checkExpr v p lay k l a && checkExpr v p lay k l b
    | .letE _ _ _ _ x a b => FreshAt x l && checkExpr v p lay k l a && checkExpr v p lay k l b
    | .ifE _ _ _ _ a b c | .vec3Lit _ _ _ _ a b c =>
      checkExpr v p lay k l a && checkExpr v p lay k l b && checkExpr v p lay k l c
    | .foldE _ _ _ _ x dom acc init body =>
      (lay.pools.find? (fun pd => pd.poolName == dom)).isNone &&
        FreshAt x l && FreshAt acc l &&
        checkExpr v p lay k l init && checkExpr v p lay k l body
    | .call _ _ _ _ fn args =>
      ordinary fn && args.all (checkExpr v p lay k l) &&
        match p.steps.find? (fun st => st.name == fn) with
        | none => true
        | some st => checkExpr v p lay k none st.body
    | _ => false

/-- The two snapshots for previous-value reads are arbitrary. The accepted
    forms read the current memory only. The theorem also excludes writes. -/
def SameValue (ev : ExprEvaluator) (ctx : EvalCtx) (prior a b : Mem) (e : TypedExpr) : Prop :=
  ∃ val, ev ctx a e = (val,a) ∧ ev {ctx with mPrev := prior} b e = (val,b)

private theorem same_args (ev : ExprEvaluator) (ctx : EvalCtx) (prior a b : Mem)
    (es : List TypedExpr)
    (h : ∀ e ∈ es, ∀ i : Nat,
       SameValue ev (ctx.childHold ("arg" ++ toString i)) prior a b e) :
    ∃ vs i, evalArgs ev ctx a es = (vs,a,i) ∧
      evalArgs ev {ctx with mPrev := prior} b es = (vs,b,i) := by
  let step := fun (c : EvalCtx) (acc : List DeclVal × Mem × Nat) (e : TypedExpr) =>
    let next := ev (c.childHold ("arg" ++ toString acc.2.2)) acc.2.1 e
    (next.1 :: acc.1, next.2, acc.2.2+1)
  have aux (vals : List DeclVal) (i : Nat) :
      ∃ vs j, es.foldl (step ctx) (vals,a,i) = (vs,a,j) ∧
        es.foldl (step {ctx with mPrev := prior}) (vals,b,i) = (vs,b,j) := by
    induction es generalizing vals i with
    | nil => exact ⟨_,_,rfl,rfl⟩
    | cons e es ih =>
      obtain ⟨val,ea,eb⟩ := h e (by simp) i
      have first : step ctx (vals,a,i) e = (val::vals,a,i+1) := by
        simp only [step,ea]
      have second : step {ctx with mPrev := prior} (vals,b,i) e = (val::vals,b,i+1) := by
        change ev ({ctx with mPrev := prior}.childHold ("arg" ++ toString i)) b e = _ at eb
        simp only [step,eb]
      rw [List.foldl_cons,List.foldl_cons,first,second]
      exact ih (fun x hx => h x (List.mem_cons_of_mem e hx)) _ _
  exact aux [] 0

theorem ordinary_call (ev : ExprEvaluator) (ctx : EvalCtx) (m : Mem) (ty : DeclTy)
    (fn : String) (args : List TypedExpr) (h : ordinary fn = true) :
    evalCall ev ctx m ty fn args = evalOrdinaryCall ev ctx m ty fn args := by
  simp only [ordinary,Bool.and_eq_true,bne_iff_ne] at h
  simp [evalCall,h.1.1.1.1.1,h.1.1.1.2,h.1.1.2,h.1.2,h.2]

/-- Dense iteration has a public length. A pool would leak its active set.
    Both binders must leave the protected lane binding intact. -/
def foldCtx (ctx : EvalCtx) (x acc : String) (c i : Nat) (val : DeclVal) :=
  { ((ctx.childHold "b").pushLocal x (.intV i)).pushLocal acc val with
    loopFlatIdx := ctx.loopFlatIdx * c + i }

theorem same_fold (ev : ExprEvaluator) (ctx : EvalCtx) (prior a b : Mem) (x acc : String)
    (c : Nat) (body : TypedExpr) (xs : List Nat) (initial : DeclVal)
    (step : ∀ i val, SameValue ev (foldCtx ctx x acc c i val) prior a b body) :
    ∃ val,
      xs.foldl (fun (v,m) i => ev (foldCtx ctx x acc c i v) m body) (initial,a) = (val,a) ∧
      xs.foldl (fun (v,m) i => ev (foldCtx {ctx with mPrev := prior} x acc c i v) m body)
        (initial,b) = (val,b) := by
  induction xs generalizing initial with
  | nil => exact ⟨initial,rfl,rfl⟩
  | cons i xs ih =>
    obtain ⟨y,ea,eb⟩ := step i initial
    change ev (foldCtx {ctx with mPrev := prior} x acc c i initial) b body = _ at eb
    simp only [List.foldl_cons, ea, eb]
    exact ih y

theorem checkExpr_sound (v : View) (k fuel : Nat) (ctx : EvalCtx) (prior a b : Mem)
    (l : Lane) (e : TypedExpr) (depth : k ≤ fuel) (h : Agrees v a b)
    (live : ctx.inPrev = false) (bound : BoundAt ctx l)
    (ok : checkExpr v ctx.prog ctx.lay k l e = true) :
    SameValue (evalTypedExpr fuel) ctx prior a b e := by
  induction k generalizing fuel ctx l e with
  | zero => cases ok
  | succ k ih =>
    cases fuel with
    | zero => omega
    | succ fuel =>
      have next := Nat.le_of_succ_le_succ depth
      have child (s : String) (x : TypedExpr) (hx : checkExpr v ctx.prog ctx.lay k l x = true) :=
        ih fuel (ctx.childHold s) l x next live (bound.child s) hx
      unfold SameValue
      cases e <;> simp only [checkExpr,Bool.and_eq_true] at ok
      case lit | boolLit | strLit => exact ⟨_,rfl,rfl⟩
      case var =>
        simp only [evalTypedExpr,EvalCtx.findLocal]
        repeat' first | exact ⟨_,rfl,rfl⟩ | split
      case indexGet idx | entityField idx _ =>
        cases idx <;> try contradiction
        obtain ⟨hk,ha⟩ := Bool.and_eq_true_iff.mp ok
        have pos := of_decide_eq_true hk
        obtain ⟨i,hi,ht,hc⟩ := access_sound bound ha
        cases fuel with
        | zero => omega
        | succ f =>
          have val := h.read hc ctx.types _ ht 15
          simp only [evalTypedExpr,EvalCtx.childHold,EvalCtx.findLocal,live,Bool.false_eq_true,
            ite_false] at hi ⊢
          simp only [hi,DeclVal.asInt,Int.natAbs_natCast,readIndexed,val]
          exact ⟨_,rfl,rfl⟩
      case unop op x =>
        cases op <;> try contradiction
        all_goals
          obtain ⟨_,hx,hx'⟩ := child "a" x ok
          simp only [EvalCtx.childHold] at hx hx'
          simp only [evalTypedExpr,EvalCtx.childHold,hx,hx']
          first
          | exact ⟨_,rfl,rfl⟩
          | split <;> exact ⟨_,rfl,rfl⟩
      case binop x y =>
        obtain ⟨vx,hx,hx'⟩ := child "l" x ok.1
        obtain ⟨vy,hy,hy'⟩ := child "r" y ok.2
        simp only [EvalCtx.childHold] at hx hx' hy hy'
        simp only [evalTypedExpr,EvalCtx.childHold,hx,hx',hy,hy']
        exact ⟨_,rfl,rfl⟩
      case letE x e f =>
        obtain ⟨val,ha,hb⟩ := child "v" e ok.1.2
        obtain ⟨ans,fa,fb⟩ := ih fuel ((ctx.pushLocal x val).childHold "b") l f next live
          ((bound.push _ _ ok.1.1).child "b") ok.2
        simp only [EvalCtx.childHold,EvalCtx.pushLocal] at ha hb fa fb
        simp only [evalTypedExpr,EvalCtx.childHold,EvalCtx.pushLocal,ha,hb,fa,fb]
        exact ⟨ans,rfl,rfl⟩
      case vec3Lit x y z =>
        obtain ⟨_,hx,hx'⟩ := child "x" x ok.1.1
        obtain ⟨_,hy,hy'⟩ := child "y" y ok.1.2
        obtain ⟨_,hz,hz'⟩ := child "z" z ok.2
        simp only [EvalCtx.childHold] at hx hx' hy hy' hz hz'
        simp only [evalTypedExpr,EvalCtx.childHold,hx,hx',hy,hy',hz,hz']
        exact ⟨_,rfl,rfl⟩
      case ifE x y z =>
        obtain ⟨val,hx,hx'⟩ := child "c" x ok.1.1
        obtain ⟨_,hy,hy'⟩ := child "t" y ok.1.2
        obtain ⟨_,hz,hz'⟩ := child "e" z ok.2
        simp only [EvalCtx.childHold] at hx hx' hy hy' hz hz'
        simp only [evalTypedExpr,EvalCtx.childHold,hx,hx',hy,hy',hz,hz']
        cases val.asBool <;> simp only [Bool.false_eq_true,ite_false,ite_true] <;>
          exact ⟨_,rfl,rfl⟩
      case foldE x dom acc init body =>
        obtain ⟨⟨⟨⟨pool,hx⟩,ha⟩,hi⟩,hb⟩ := ok
        have vacant := Option.isNone_iff_eq_none.mp pool
        obtain ⟨initial,ea,eb⟩ := child "i" init hi
        let c := max 1 ((domainCardOf ctx.prog.env dom).getD 1)
        let xs := List.range ((domainCardOf ctx.prog.env dom).getD 0)
        have step (i : Nat) (val : DeclVal) :
            SameValue (evalTypedExpr fuel) (foldCtx ctx x acc c i val) prior a b body := by
          apply ih fuel (foldCtx ctx x acc c i val) l body next live _ hb
          have pushed := (((bound.child "b").push x (.intV i) hx).push acc val ha)
          cases l <;> exact pushed
        change evalTypedExpr fuel ({ctx with mPrev := prior}.childHold "i") b init = _ at eb
        simp only [evalTypedExpr,ea,eb,vacant]
        exact same_fold _ ctx prior a b x acc c body xs initial step
      case call fn args =>
        obtain ⟨⟨hf,ha⟩,step⟩ := ok
        obtain ⟨vs,j,ea,eb⟩ := same_args (evalTypedExpr fuel) ctx prior a b args
          (fun x hx i => child _ _ (List.all_eq_true.mp ha x hx))
        simp only [evalTypedExpr,ordinary_call _ _ _ _ _ _ hf,evalOrdinaryCall,ea,eb]
        split
        · exact ⟨_,rfl,rfl⟩
        split at step
        · rename_i miss
          rw [miss]
          exact ⟨_,rfl,rfl⟩
        · rename_i st found
          rw [found]
          exact ih fuel {ctx with locals := List.zip (st.params.map Prod.fst) vs.reverse}
            none st.body next live True.intro step
      all_goals contradiction

end WrelaVerify.Projection
