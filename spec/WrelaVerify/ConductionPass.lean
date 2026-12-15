/- Each edge can carry several media. Require one checked transfer of
   the observed field and frame every other transfer at its real address. -/
import WrelaVerify.Reservation
import WrelaVerify.ConductionCall

namespace WrelaVerify.Conduction
open WrelaCore WrelaLang Ledger Projection FieldEffects ReadEffects

def active (p : TypedDeclProg) (name u v : String) : TypedDynStmt → Bool
  | .flux _ _ _ f x y _ .i32 rhs =>
    f == name && x == u && y == v && proposal p name u v rhs
  | _ => false

def disjointFlux (p : TypedDeclProg) (lay : SoaLayout) (ks : List Key)
    (u v : String) (n : Nat) (s : TypedDynStmt) : Bool :=
  match s with
  | .flux .. => (view lay ks).all fun sp => accepts ⟨p,lay,.bytes sp⟩ (.edge u v n) s
  | _ => false

def series (p : TypedDeclProg) (lay : SoaLayout) (ks : List Key) (name u v : String) (n : Nat) :
    Bool → List TypedDynStmt → Bool
  | owed, [] => !owed
  | owed, s::rest =>
    if active p name u v s then owed && series p lay ks name u v n false rest
    else disjointFlux p lay ks u v n s && series p lay ks name u v n owed rest

variable {ks : List Key} {name u v : String} {i j n : Nat} {ctx : EvalCtx}
  {es : Edges} {m : Mem} {s : TypedDynStmt}

theorem active_sound (h : Pair ctx ks name u v i j)
    (owed : Reserved ctx.lay ks ctx.mPrev m ((i,j)::es))
    (ok : active ctx.prog name u v s = true) (f : Nat) :
    let r := evalTypedStmt (f+9) ctx m s
    r.1 = ctx ∧ Reserved ctx.lay ks ctx.mPrev r.2 es ∧ Conserved ctx.lay ks m r.2 := by
  unfold active at ok
  split at ok <;> try contradiction
  rename_i sp ck sc _ _ _ dom rhs
  simp only [Bool.and_eq_true,beq_iff_eq] at ok
  obtain ⟨⟨⟨rfl,rfl⟩,rfl⟩,flow⟩ := ok
  obtain ⟨q,ev,lo,cap,_⟩ := proposal_sound (h.child "rhs") flow m f
  obtain ⟨d0,d1,c0,c1,res,closed⟩ := owed.pay h.prior h.valid h.left h.right h.diff lo cap
  have debit (a : Int) : evalBinOp .sub .i32 (.intV a) (.intV q) =
      .intV (maskDeclInt .i32 (a-q)) := rfl
  have credit (a : Int) : evalBinOp .add .i32 (.intV a) (.intV q) =
      .intV (maskDeclInt .i32 (a+q)) := rfl
  rw [evalTypedStmt]
  simp only [ev,h.source,h.target,Option.getD_some,DeclVal.asInt,Int.natAbs_natCast]
  have left := read_field h.valid h.left m ctx.types
  have right := read_field h.valid h.right m ctx.types
  have setL := write_field h.valid h.left
  have setR := write_field h.valid h.right
  dsimp only at left right setL setR
  rw [left,right,debit,credit,mask_id d0 d1,mask_id c0 c1,setL,setR]
  exact ⟨True.intro,res,closed⟩

structure AtEdge (ctx : EvalCtx) (ks : List Key) (name u v : String) (i j n : Nat) : Prop
    extends Pair ctx ks name u v i j where
  quiet : stepsReadOnly ctx.prog = true
  types : ctx.types = typesOf ctx.prog
  bound : i < n ∧ j < n

theorem AtEdge.child (h : AtEdge ctx ks name u v i j n) (tag : String) :
    AtEdge (ctx.childHold tag) ks name u v i j n :=
  ⟨h.toPair.child _,h.quiet,h.types,h.bound⟩

theorem disjoint_sound (h : AtEdge ctx ks name u v i j n)
    (ok : disjointFlux ctx.prog ctx.lay ks u v n s = true) (fuel : Nat) (m : Mem) :
    let r := evalTypedStmt (fuel+1) ctx m s
    r.1 = ctx ∧ Agrees (view ctx.lay ks) m r.2 := by
  unfold disjointFlux at ok
  split at ok <;> try contradiction
  refine ⟨rfl,Agrees.symm (frames_to_agrees ?_ ?_)⟩
  · have mem : location ctx.lay (name,i) ∈ view ctx.lay ks := List.mem_map_of_mem h.left
    exact List.ne_nil_of_mem mem
  intro sp mem
  let g : Guard := ⟨ctx.prog,ctx.lay,.bytes sp⟩
  have hg : g.Valid := ⟨h.quiet,True.intro,True.intro⟩
  have atIdx : Bound g (.edge u v n) ctx := by
    refine ⟨rfl,rfl,h.types,?_⟩
    simp only [Iter.valid,ix,h.source,h.target,Option.getD_some,DeclVal.asInt,Int.natAbs_natCast]
    exact ⟨h.bound.1,h.bound.2,h.diff⟩
  exact (accepts_sound g hg (.edge u v n) _ (fuel+1)
    (List.all_eq_true.mp ok sp mem) ctx m atIdx).2

theorem series_sound (h : AtEdge ctx ks name u v i j n)
    (ops : List TypedDynStmt) (owed : Bool) (pc f : Nat)
    (reserve : Reserved ctx.lay ks ctx.mPrev m (if owed then (i,j)::es else es))
    (ok : series ctx.prog ctx.lay ks name u v n owed ops = true) :
    let done := runBody (f+9) ctx m pc ops
    Reserved ctx.lay ks ctx.mPrev done es ∧ Conserved ctx.lay ks m done := by
  induction ops generalizing m owed pc with
  | nil =>
    simp only [series,Bool.not_eq_true'] at ok
    subst owed
    exact ⟨reserve,reserve.safe,rfl⟩
  | cons op rest ih =>
    let sub := atPC ctx pc
    have next : AtEdge sub ks name u v i j n := h.child _
    rw [series] at ok
    rw [run_cons]
    split at ok
    · rename_i use
      obtain ⟨rfl,tail⟩ := Bool.and_eq_true_iff.mp ok
      obtain ⟨same,paid,closed⟩ := active_sound next.toPair (es := es) reserve use f
      obtain ⟨last,inv⟩ := ih false (pc+1) paid tail
      dsimp only [sub] at same ⊢
      rw [same]
      exact ⟨last,closed.trans inv⟩
    · obtain ⟨skip,tail⟩ := Bool.and_eq_true_iff.mp ok
      obtain ⟨same,eq⟩ := disjoint_sound next skip (f+8) m
      obtain ⟨last,inv⟩ := ih owed (pc+1) (reserve.frame eq) tail
      dsimp only [sub] at same ⊢
      rw [same]
      exact ⟨last,(frame reserve.safe eq).trans inv⟩

end WrelaVerify.Conduction
