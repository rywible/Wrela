/- Specialize a pure first-order expression once for the actual
   elaboration, layout, declarations and fuel. Local values and memory
   remain arguments. Every accepted closure carries its own equation to
   the typed source, including the absence of writes. No backend value
   or execution result is part of construction. -/
import WrelaLang.DeclEval

namespace WrelaLang.ScalarPlan
open WrelaCore

structure Scope where
  prog : TypedDeclProg
  types : List TypeDecl
  lay : SoaLayout

abbrev Env := List (String × DeclVal)
abbrev frame (s : Scope) (env : Env) (old : Mem) (i : Nat) (path : String) : EvalCtx :=
  ⟨s.prog, s.types, s.lay, old, env, false, i, path⟩

structure Code (s : Scope) (n : Nat) (e : TypedExpr) where
  run : Env → Mem → DeclVal
  sound : ∀ env m old i path,
    evalTypedExpr n (frame s env old i path) m e = (run env m,m)

theorem Code.child {s : Scope} {n : Nat} {e : TypedExpr}
    (c : Code s n e) (env : Env) (m old : Mem) (i : Nat) (path tag : String) :
    evalTypedExpr n ((frame s env old i path).childHold tag) m e = (c.run env m,m) :=
  c.sound env m old i (s.lay.holdChild path tag)

theorem Code.nested {s : Scope} {n : Nat} {e : TypedExpr}
    (c : Code s n e) (env : Env) (m old : Mem) (i : Nat) (path tag x : String) (v : DeclVal) :
    evalTypedExpr n (((frame s env old i path).childHold tag).pushLocal x v) m e =
      (c.run ((x,v)::env) m,m) :=
  c.sound ((x,v)::env) m old i (s.lay.holdChild path tag)

abbrev Builder (s : Scope) (n : Nat) := (e : TypedExpr) → Option (Code s n e)

private def nameValue (s : Scope) (x : String) (env : Env) : DeclVal :=
  match (env.find? (fun p => p.1 == x)).map Prod.snd with
  | some v => v
  | none =>
    match s.prog.env.findVariant x with
    | some (enm,none) =>
      match lookupTypeDeclSoa s.types enm with
      | some (.enumT vs) => .enumV (vs.findIdx (fun p => p.1 == x)) none
      | _ => .intV 0
    | _ => .intV 0

private def lookup (col : SoaColumn) (m : Mem) (i : Int) : DeclVal :=
  if 0 ≤ i ∧ i.natAbs < col.card then
    match m.readSpan (col.elemSpan i.natAbs) with
    | some bs => decodeLeafVal .i32 bs
    | none => .intV 0
  else .intV 0

private theorem lookup_eq (s : Scope) (m : Mem) (name dom : String) (i : Int)
    (col : SoaColumn) (h : s.lay.findCol name = some col) :
    readIndexed s.types s.prog.env s.lay m name dom .i32 i = lookup col m i := by
  simp only [readIndexed,lookup,readSoaVal,defaultDeclVal,h]
  split <;> first | rfl | split <;> rfl

private def negative (ty : DeclTy) (v : DeclVal) : DeclVal :=
  match v with
  | .vec3V x y z =>
    let inner := match ty with | .vec3 t => t | _ => .i32
    .vec3V (maskDeclInt inner (-x)) (maskDeclInt inner (-y)) (maskDeclInt inner (-z))
  | .fiber8V ls =>
    let inner := match ty with | .fiber8 t => t | _ => .i16
    .fiber8V (ls.map fun z => maskDeclInt inner (-z))
  | .leech24V ls => .leech24V (ls.map fun z => maskDeclInt .i16 (-z))
  | _ => .intV (maskDeclInt ty (-v.asInt))

private def negate (ty : DeclTy) (x : TypedExpr) (v : DeclVal) : DeclVal :=
  match x with
  | .lit _ _ _ _ k => .intV (maskDeclInt ty (-k))
  | _ => negative ty v

private def sameInt : DeclVal → DeclVal → Bool
  | .intV x,.intV y => x == y
  | _,_ => false

private theorem sameInt_sound (x y : DeclVal) (h : sameInt x y = true) : x = y := by
  unfold sameInt at h
  split at h <;> simp_all

private def loop (k : Nat) (f : DeclVal → DeclVal) (x : DeclVal) : DeclVal :=
  iterateStable k sameInt sameInt_sound f x

private theorem loop_eq (m : Mem) (x : DeclVal) (f : DeclVal → DeclVal)
    (g : DeclVal × Mem → DeclVal × Mem)
    (h : ∀ v, g (v,m) = (f v,m)) (xs : List Nat) :
    xs.foldl (fun v _ => g v) (x,m) = (xs.foldl (fun v _ => f v) x,m) := by
  induction xs generalizing x with
  | nil => rfl
  | cons _ _ ih => rw [List.foldl_cons,List.foldl_cons,h,ih]

private def ordinary (fn : String) : Bool :=
  fn != "$held_at" && fn != "sdf_luma8" && fn != "sheaf_h1" &&
    fn != "ht_put" && fn != "ht_get" && fn != "sdf_raymarch"

private theorem ordinary_eq (ev : ExprEvaluator) (ctx : EvalCtx) (m : Mem) (ty : DeclTy)
    (fn : String) (args : List TypedExpr) (h : ordinary fn = true) :
    evalCall ev ctx m ty fn args = evalOrdinaryCall ev ctx m ty fn args := by
  simp only [ordinary,Bool.and_eq_true,bne_iff_ne] at h
  simp [evalCall,h.1.1.1.1.1,h.1.1.1.2,h.1.1.2,h.1.2,h.2]

private def argStep (s : Scope) (n : Nat) (env : Env) (old : Mem) (i : Nat) (path : String)
    (acc : List DeclVal × Mem × Nat) (ae : TypedExpr) :=
  let (av, cm) := evalTypedExpr n ((frame s env old i path).childHold ("arg" ++ toString acc.2.2)) acc.2.1 ae
  (av :: acc.1, cm, acc.2.2+1)

private structure Inputs (s : Scope) (n : Nat) (args : List TypedExpr) where
  run : Env → Mem → List DeclVal
  sound : ∀ env m old i path prev j, args.foldl (argStep s n env old i path) (prev,m,j) =
    ((run env m).reverse ++ prev, m, j+args.length)

private def inputs {s : Scope} {n : Nat} (build : Builder s n) :
    (args : List TypedExpr) → Option (Inputs s n args)
  | [] => some ⟨fun _ _ => [], by intros; rfl⟩
  | e::es => do
    let a ← build e
    let b ← inputs build es
    return ⟨fun env m => a.run env m :: b.run env m, by
      intro env m old i path prev j
      rw [List.foldl_cons]
      dsimp only [argStep]
      simp only [a.child, b.sound]
      simp [Nat.add_comm,Nat.add_left_comm]⟩

private theorem Inputs.arguments {s : Scope} {n : Nat} {args : List TypedExpr}
    (a : Inputs s n args) (env : Env) (m old : Mem) (i : Nat) (path : String) :
    evalArgs (evalTypedExpr n) (frame s env old i path) m args =
      ((a.run env m).reverse, m, args.length) := by
  have h := a.sound env m old i path [] 0
  simp only [List.append_nil,Nat.zero_add] at h
  exact h

private def applyOrdinary {s : Scope} {n : Nat} (build : Builder s n)
    (sp : Span) (ty : DeclTy) (clk : ClockId) (sc : BlanketScope) (fn : String)
    (args : List TypedExpr) (guard : ordinary fn = true) :
    Option (Code s (n+1) (.call sp ty clk sc fn args)) := do
  let a ← inputs build args
  match found : s.prog.steps.find? (·.name == fn) with
  | some st =>
    let b ← build st.body
    let names := st.params.map Prod.fst
    return ⟨fun env m =>
      let vals := a.run env m
      match evalIntrinsic s.prog ty fn args vals with
      | some v => v
      | none => b.run (names.zip vals) m, by
        intro env m old i path
        rw [evalTypedExpr,ordinary_eq _ _ _ _ _ _ guard]
        unfold evalOrdinaryCall
        rw [a.arguments]
        simp only [List.reverse_reverse,found,names]
        cases q : evalIntrinsic s.prog ty fn args (a.run env m) with
        | some v => rfl
        | none => exact b.sound (names.zip (a.run env m)) m old i path⟩
  | none =>
    return ⟨fun env m =>
      let vals := a.run env m
      match evalIntrinsic s.prog ty fn args vals with
      | some v => v
      | none => evalShapeOrVariant (frame s env m 0 "") ty fn vals, by
        intro env m old i path
        rw [evalTypedExpr,ordinary_eq _ _ _ _ _ _ guard]
        unfold evalOrdinaryCall
        rw [a.arguments]
        simp only [List.reverse_reverse,frame,found]
        cases q : evalIntrinsic s.prog ty fn args (a.run env m) <;> rfl⟩

private def ray (ty : DeclTy) (shape : Option ShapeDecl) (o d k : DeclVal) : DeclVal :=
  let (ox,oy,oz) := o.asVec3
  let (dx,dy,dz) := d.asVec3
  let dist := match shape with
    | some sd => sdfRaymarch3D (evalShapeDecl3D sd) ox oy oz dx dy dz k.asInt.natAbs
    | none => -1
  .intV (maskDeclInt ty dist)

private def applyCall {s : Scope} {n : Nat} (build : Builder s n)
    (sp : Span) (ty : DeclTy) (clk : ClockId) (sc : BlanketScope) (fn : String)
    (args : List TypedExpr) : Option (Code s (n+1) (.call sp ty clk sc fn args)) := do
  if h : ordinary fn then applyOrdinary build sp ty clk sc fn args h else
    match hfn : fn, hargs : args with
    | "sdf_raymarch",[.var _ _ _ _ key,point,direction,count] =>
      let p ← build point
      let d ← build direction
      let k ← build count
      let shape := shapeNamed s.prog key
      return ⟨fun env m => ray ty shape (p.run env m) (d.run env m) (k.run env m), by
        intro env m old i path
        rw [evalTypedExpr]
        rw [hfn,hargs]
        simp only [evalCall, show ("sdf_raymarch" == "sheaf_h1") = false from rfl,
          show ("sdf_raymarch" == "ht_get") = false from rfl,
          show ("sdf_raymarch" == "ht_put") = false from rfl,
          beq_self_eq_true,Bool.false_eq_true,↓reduceIte, p.child,d.child,k.child]
        rfl⟩
    | _,_ => none

/-- Structural preparation. Unknown reads, stateful intrinsics, recursion
    past the available fuel and unsupported types decline the whole plan. -/
def compile (s : Scope) : (n : Nat) → Builder s n
  | 0, _ => none
  | _+1, .lit _ ty _ _ k => some ⟨fun _ _ => .intV (maskDeclInt ty k), by intros; rfl⟩
  | _+1, .boolLit _ _ _ b => some ⟨fun _ _ => .boolV b, by intros; rfl⟩
  | _+1, .var _ _ _ _ x => some ⟨fun env _ => nameValue s x env, by
      intros
      rw [evalTypedExpr]
      simp only [nameValue,EvalCtx.findLocal]
      split <;> simp_all only <;> repeat
        split <;> first | rfl | simp_all only⟩
  | n+1, .binop _ ty _ _ op x y => do
    let a ← compile s n x
    let b ← compile s n y
    return ⟨fun env m => evalBinOp op ty (a.run env m) (b.run env m), by
      intros
      rw [evalTypedExpr]
      simp only [a.child,b.child]⟩
  | n+1, .unop _ _ _ _ .not x => do
    let a ← compile s n x
    return ⟨fun env m => .boolV (!(a.run env m).asBool), by
      intros
      rw [evalTypedExpr]
      simp only [a.child]⟩
  | n+1, .unop _ ty _ _ .neg x => do
    let a ← compile s n x
    return ⟨fun env m => negate ty x (a.run env m), by
      intros
      cases x <;> rw [evalTypedExpr.eq_def] <;> first | rfl | simp only [a.child,negate,negative] <;> rfl⟩
  | n+1, .indexGet _ .i32 _ _ name dom x => do
    let a ← compile s n x
    match found : s.lay.findCol ("field." ++ name) with
    | none => none
    | some col =>
      return ⟨fun env m => lookup col m (a.run env m).asInt, by
        intro env m old i path
        rw [evalTypedExpr]
        simp only [a.child,frame,Bool.false_eq_true,↓reduceIte,lookup_eq s m _ dom _ col found]⟩
  | n+1, .letE _ _ _ _ x val body => do
    let a ← compile s n val
    let b ← compile s n body
    return ⟨fun env m => b.run ((x,a.run env m)::env) m, by
      intros
      rw [evalTypedExpr]
      simp only [a.child,b.nested]⟩
  | n+1, .ifE _ _ _ _ test yes no => do
    let a ← compile s n test
    let b ← compile s n yes
    let c ← compile s n no
    return ⟨fun env m => if (a.run env m).asBool then b.run env m else c.run env m, by
      intros
      rw [evalTypedExpr]
      simp only [a.child,b.child,c.child]
      split <;> rfl⟩
  | n+1, .vec3Lit _ ty _ _ x y z => do
    let a ← compile s n x
    let b ← compile s n y
    let c ← compile s n z
    return ⟨fun env m => .vec3V (maskDeclInt ty (a.run env m).asInt)
      (maskDeclInt ty (b.run env m).asInt) (maskDeclInt ty (c.run env m).asInt), by
      intros
      rw [evalTypedExpr]
      simp only [a.child,b.child,c.child]⟩
  | n+1, .repeatE _ _ _ _ limit x init body => do
    let a ← compile s n init
    let b ← compile s n body
    return ⟨fun env m => loop limit (fun v => b.run ((x,v)::env) m) (a.run env m), by
      intro env m old i path
      rw [evalTypedExpr]
      simp only [a.child,loop,iterateStable]
      apply loop_eq
      intro v
      exact b.nested env m old i path "b" x v⟩
  | n+1, .call sp ty clk sc fn args => applyCall (compile s n) sp ty clk sc fn args
  | _+1, _ => none

/-- Hold the result as data. Building a function with unsaturated
    arguments can instead allocate a new plan at each use. -/
structure Prepared where
  run : Env → Mem → DeclVal
  specialized : Bool

@[noinline] def prepare (s : Scope) (n : Nat) (e : TypedExpr) : Prepared :=
  match compile s n e with
  | some c => ⟨c.run,true⟩
  | none => ⟨fun env m => (evalTypedExpr n (frame s env m 0 "") m e).1,false⟩

theorem specialized_readOnly (s : Scope) (n : Nat) (e : TypedExpr)
    (accepted : (prepare s n e).specialized = true)
    (env : Env) (m old : Mem) (i : Nat) (path : String) :
    evalTypedExpr n (frame s env old i path) m e = ((prepare s n e).run env m,m) := by
  unfold prepare at *
  cases result : compile s n e with
  | none => simp [result] at accepted
  | some c => exact c.sound env m old i path

theorem prepare_exact (s : Scope) (n : Nat) (e : TypedExpr) (env : Env) (m : Mem) :
    (prepare s n e).run env m = (evalTypedExpr n (frame s env m 0 "") m e).1 := by
  unfold prepare
  split
  · rename_i c _
    rw [c.sound]
  · rfl

end WrelaLang.ScalarPlan
