/- An execution proof for mixed kernels, including lets, multi-column
   shears, and multiple transfers on each directed neighborhood edge. -/
import WrelaVerify.ResourceEffects

namespace WrelaVerify.FieldEffects
open WrelaLang WrelaCore WrelaIR ReadEffects

structure Guard where
  prog : TypedDeclProg
  lay : SoaLayout
  col : Watch

structure Guard.Valid (g : Guard) : Prop where
  steps : stepsReadOnly g.prog = true
  width : g.col.widthOK
  find : g.col.found g.lay

inductive Iter where
  | outer
  | lane (x : String) (n : Nat)
  | edge (u v : String) (n : Nat)

/-- This is the exact index projection used by the source interpreter.
    In particular a shadowing let could otherwise change an endpoint. -/
def ix (ctx : EvalCtx) (x : String) : Nat :=
  ((ctx.findLocal x).getD (.intV 0)).asInt.natAbs

def Iter.valid (ctx : EvalCtx) : Iter → Prop
  | .outer => True
  | .lane x n => ix ctx x < n
  | .edge u v n => ix ctx u < n ∧ ix ctx v < n ∧ ix ctx u ≠ ix ctx v

def Iter.fresh (x : String) : Iter → Bool
  | .outer => true
  | .lane i _ => x != i
  | .edge u v _ => x != u && x != v

structure Bound (g : Guard) (it : Iter) (ctx : EvalCtx) : Prop where
  prog : ctx.prog = g.prog
  layout : ctx.lay = g.lay
  types : ctx.types = g.prog.raw.items.filterMap fun | .typeDecl d => some d | _ => none
  indices : it.valid ctx

theorem ix_push (ctx : EvalCtx) (x : String) (v : DeclVal) :
    ix (ctx.pushLocal x v) x = v.asInt.natAbs := by
  simp [ix,EvalCtx.findLocal,EvalCtx.pushLocal]

theorem ix_other (ctx : EvalCtx) (x y : String) (v : DeclVal) (ne : x ≠ y) :
    ix (ctx.pushLocal x v) y = ix ctx y := by
  simp [ix,EvalCtx.findLocal,EvalCtx.pushLocal,ne]

theorem Bound.push {g : Guard} {it : Iter} {ctx : EvalCtx} (h : Bound g it ctx)
    (x : String) (v : DeclVal) (fresh : it.fresh x = true) :
    Bound g it (ctx.pushLocal x v) := by
  refine ⟨h.prog,h.layout,h.types,?_⟩
  have hi := h.indices
  cases it with
  | outer => trivial
  | lane y n =>
    simp only [Iter.fresh,bne_iff_ne] at fresh
    simp only [Iter.valid, ix_other _ _ _ _ fresh]
    exact hi
  | edge u v n =>
    simp only [Iter.fresh,Bool.and_eq_true,bne_iff_ne] at fresh
    simp only [Iter.valid, ix_other _ _ _ _ fresh.1, ix_other _ _ _ _ fresh.2]
    exact hi

theorem Bound.path {g : Guard} {it : Iter} {ctx : EvalCtx} (h : Bound g it ctx)
    (path : String) : Bound g it {ctx with holdPath := path} := by
  refine ⟨h.prog,h.layout,h.types,?_⟩
  have hi := h.indices
  cases it <;> exact hi

def Guard.checkPool (g : Guard) (pl : String) : Bool :=
  match g.lay.pools.find? (fun pd => pd.poolName == pl) with
  | some pd => poolOK g.lay g.col pd
  | none => false

def Guard.checkRing (g : Guard) (ch : String) : Bool :=
  match g.lay.channels.find? (fun cd => cd.chanName == ch) with
  | some cd => ringOK (g.prog.raw.items.filterMap fun | .typeDecl d => some d | _ => none) g.lay g.col cd
  | none => false

def accepts (g : Guard) (it : Iter) : TypedDynStmt → Bool
  | .letS _ _ _ x rhs => it.fresh x && readOnly 256 rhs
  | .store _ _ _ f i ty rhs =>
    match it with
    | .lane x n => x == i && separateVal g.lay g.col ("field." ++ f) ty n && readOnly 256 rhs
    | _ => false
  | .shear _ _ _ tgt ty _ rhs =>
    match it, tgt with
    | .lane x n, .fieldT f i =>
      x == i && separateVal g.lay g.col ("field." ++ f) ty n && readOnly 256 rhs
    | .lane x n, .entityT e i field =>
      x == i && separateVal g.lay g.col ("entity." ++ e ++ "." ++ field) ty n && readOnly 256 rhs
    | _, _ => false
  | .flux _ _ _ f u v _ ty amt =>
    match it with
    | .edge x y n => x == u && y == v && transferOK g.lay g.col ("field." ++ f) ty n &&
      readOnly 256 amt
    | _ => false
  | .spawn _ _ _ pl init => g.checkPool pl && readOnly 256 init
  | .retire _ _ _ pl _ => g.checkPool pl
  | .pushChan _ _ _ ch val => g.checkRing ch && readOnly 256 val
  | .popChan _ _ _ bind ch _ => g.checkRing ch && it.fresh bind
  | _ => false

def SoundStmt (g : Guard) (it : Iter) (s : TypedDynStmt) (fuel : Nat) : Prop :=
  ∀ (ctx : EvalCtx) (m : Mem), Bound g it ctx →
    let r := evalTypedStmt fuel ctx m s
    Bound g it r.1 ∧ Keeps g.col m r.2

theorem accepts_sound (g : Guard) (hg : g.Valid) (it : Iter) (s : TypedDynStmt) (fuel : Nat)
    (ok : accepts g it s = true) : SoundStmt g it s fuel := by
  intro ctx m h
  cases fuel with
  | zero => exact ⟨h,.refl _ _⟩
  | succ f =>
    have steps : stepsReadOnly (ctx.childHold "rhs").prog = true := h.prog.symm ▸ hg.steps
    have ro := fun e => readOnly_sound f 256 (ctx.childHold "rhs") m e steps
    cases s with
    | letS _ _ _ x rhs =>
      simp only [accepts,Bool.and_eq_true] at ok
      refine ⟨h.push x _ ok.1,?_⟩
      change Keeps g.col m (evalTypedExpr f (ctx.childHold "rhs") m rhs).2
      rw [ro rhs ok.2]
      exact .refl _ _
    | store _ _ _ name i ty rhs =>
      cases it with
      | outer | edge => cases ok
      | lane x n =>
        have hi : ix ctx x < n := h.indices
        simp only [accepts,Bool.and_eq_true,beq_iff_eq] at ok
        obtain ⟨⟨rfl,sep⟩,hr⟩ := ok
        dsimp only
        rw [evalTypedStmt]
        dsimp only
        rw [ro rhs hr,h.layout]
        exact ⟨h,keepsVal ctx.types _ _ _ _ 14 n _ hg.width sep hi m _⟩
    | shear _ _ _ tgt ty op rhs =>
      cases it with
      | outer | edge => cases ok
      | lane x n =>
        have hi : ix ctx x < n := h.indices
        cases tgt with
        | fieldT name i =>
          simp only [accepts,Bool.and_eq_true,beq_iff_eq] at ok
          obtain ⟨⟨rfl,sep⟩,hr⟩ := ok
          dsimp only
          rw [evalTypedStmt]
          dsimp only
          rw [ro rhs hr,h.layout]
          exact ⟨h,keepsVal ctx.types _ _ _ _ 14 n _ hg.width sep hi m _⟩
        | entityT name i field =>
          simp only [accepts,Bool.and_eq_true,beq_iff_eq] at ok
          obtain ⟨⟨rfl,sep⟩,hr⟩ := ok
          dsimp only
          rw [evalTypedStmt]
          dsimp only
          rw [ro rhs hr,h.layout]
          exact ⟨h,keepsVal ctx.types _ _ _ _ 14 n _ hg.width sep hi m _⟩
        | _ => cases ok
    | flux _ _ _ name u v dom ty amt =>
      cases it with
      | outer | lane => cases ok
      | edge x y n =>
        simp only [accepts,Bool.and_eq_true,beq_iff_eq] at ok
        obtain ⟨⟨⟨rfl,rfl⟩,ht⟩,hr⟩ := ok
        have hi : ix ctx x < n ∧ ix ctx y < n ∧ ix ctx x ≠ ix ctx y := h.indices
        dsimp only
        rw [evalTypedStmt]
        dsimp only
        rw [ro amt hr,h.layout]
        let fld : ColRef := ⟨"field." ++ name,ty,dom,n,.world⟩
        exact ⟨h,transferOK_sound ctx.types _ _ fld n _ _ hg.width hg.find ht
          hi.1 hi.2.1 hi.2.2 m _⟩
    | spawn _ _ _ pl init =>
      simp only [accepts,Bool.and_eq_true,Guard.checkPool] at ok
      obtain ⟨pool,hr⟩ := ok
      split at pool <;> try contradiction
      rename_i pd hp
      dsimp only
      rw [evalTypedStmt]
      dsimp only
      rw [ro init hr,h.layout,hp]
      exact ⟨h,spawn_keeps _ _ pd hg.width pool m⟩
    | retire _ _ _ pl idx =>
      simp only [accepts,Guard.checkPool] at ok
      split at ok <;> try contradiction
      rename_i pd hp
      dsimp only
      rw [evalTypedStmt]
      dsimp only
      rw [h.layout,hp]
      exact ⟨h,retire_keeps _ _ pd hg.width ok m _⟩
    | pushChan _ _ _ ch val =>
      simp only [accepts,Bool.and_eq_true,Guard.checkRing] at ok
      obtain ⟨ring,hr⟩ := ok
      split at ring <;> try contradiction
      rename_i cd hc
      dsimp only
      rw [evalTypedStmt]
      dsimp only
      rw [ro val hr,h.layout,h.types,hc]
      exact ⟨h,push_keeps _ _ _ cd hg.width ring m _⟩
    | popChan _ _ _ bind ch _ =>
      simp only [accepts,Bool.and_eq_true,Guard.checkRing] at ok
      obtain ⟨ring,fresh⟩ := ok
      split at ring <;> try contradiction
      rename_i cd hc
      dsimp only
      rw [evalTypedStmt]
      rw [h.layout,h.types,hc]
      dsimp only
      split
      · exact ⟨h.push bind _ fresh,pop_keeps _ _ _ cd hg.width ring m _ _ (by assumption)⟩
      · exact ⟨h.push bind _ fresh,.refl _ _⟩
    | _ => cases ok

theorem fold_keeps {α β : Type} (c : Watch) (view : β → Mem)
    (xs : List α) (step : β → α → β) (start : β)
    (each : ∀ x ∈ xs, ∀ y, Keeps c (view y) (view (step y x))) :
    Keeps c (view start) (view (xs.foldl step start)) := by
  induction xs generalizing start with
  | nil => exact .refl _ _
  | cons x xs ih =>
    exact (each x (by simp) start).trans
      (ih (step start x) fun a ha => each a (List.mem_cons_of_mem _ ha))

/-- Execute all statements in source order, keeping local bindings and
    restoring only the structural path after each statement. -/
theorem body_keeps (g : Guard) (it : Iter) (fuel : Nat) (body : List TypedDynStmt)
    (ctx : EvalCtx) (m : Mem) (i : Nat) (h : Bound g it ctx)
    (ok : ∀ s ∈ body, SoundStmt g it s fuel) :
    Keeps g.col m (body.foldl (fun (c,mm,si) s =>
      let (c1,mm1) := evalTypedStmt fuel (c.childHold ("s" ++ toString si)) mm s
      ({c1 with holdPath := c.holdPath},mm1,si+1)) (ctx,m,i)).2.1 := by
  induction body generalizing ctx m i with
  | nil => exact .refl _ _
  | cons s rest ih =>
    let c := ctx.childHold ("s" ++ toString i)
    have hc : Bound g it c := h.path _
    obtain ⟨hb,hk⟩ := ok s (List.mem_cons_self ..) c m hc
    exact hk.trans (ih _ _ (i+1) (hb.path ctx.holdPath)
      fun t ht => ok t (List.mem_cons_of_mem s ht))


def extent (p : TypedDeclProg) (lay : SoaLayout) (dom : String) : Nat :=
  match lay.pools.find? (fun pd => pd.poolName == dom) with
  | some pd => pd.maxCap
  | none => (domainCardOf p.env dom).getD 0

def iterationList (p : TypedDeclProg) (lay : SoaLayout) (m : Mem) (dom : String) : List Nat :=
  match lay.pools.find? (fun pd => pd.poolName == dom) with
  | some pd => poolActiveIndices lay m pd
  | none => List.range ((domainCardOf p.env dom).getD 0)

theorem iteration_lt (p : TypedDeclProg) (lay : SoaLayout) (m : Mem) (dom : String) (i : Nat)
    (hi : i ∈ iterationList p lay m dom) : i < extent p lay dom := by
  unfold iterationList at hi
  unfold extent
  split <;> rename_i eq <;> rw [eq] at hi
  · exact List.mem_range.mp (List.mem_filter.mp hi).1
  · exact List.mem_range.mp hi

theorem edge_ne (topo : Topology) (u v : Nat)
    (h : (u,v) ∈ edgeList topo.space topo.radius topo.boundary) : u ≠ v := by
  simp only [edgeList,List.mem_flatMap,List.mem_map,Prod.mk.injEq] at h
  obtain ⟨_,_,_,hv,rfl,rfl⟩ := h
  intro eq
  subst eq
  exact neighborList_no_self_loop _ _ _ _ hv

def checkStmt (g : Guard) : TypedDynStmt → Bool
  | .forEach _ _ _ x dom body => body.all (accepts g (.lane x (extent g.prog g.lay dom)))
  | .forEdge _ _ _ u v edge _ _ body =>
    match topologyOfDom g.prog.env edge with
    | some topo => u != v && topo.space.wf &&
        body.all (accepts g (.edge u v topo.space.card))
    | none => false
  | s => accepts g .outer s

private theorem lane_bound (g : Guard) (ctx : EvalCtx) (h : Bound g .outer ctx)
    (x : String) (n i flat : Nat) (hi : i < n) :
    Bound g (.lane x n) {ctx.pushLocal x (.intV i) with loopFlatIdx := flat} := by
  refine ⟨h.prog,h.layout,h.types,?_⟩
  change ix (ctx.pushLocal x (.intV i)) x < n
  rw [ix_push]
  exact hi

private theorem edge_bound (g : Guard) (ctx : EvalCtx) (h : Bound g .outer ctx)
    (x y : String) (topo : Topology) (hx : x ≠ y) (hw : topo.space.wf = true)
    (u v flat : Nat) (he : (u,v) ∈ edgeList topo.space topo.radius topo.boundary) :
    Bound g (.edge x y topo.space.card)
      { (ctx.pushLocal x (.intV u)).pushLocal y (.intV v) with loopFlatIdx := flat } := by
  refine ⟨h.prog,h.layout,h.types,?_⟩
  have hb := edgeList_in_bounds _ _ _ hw u v he
  let c := (ctx.pushLocal x (.intV u)).pushLocal y (.intV v)
  change ix c x < _ ∧ ix c y < _ ∧ ix c x ≠ ix c y
  simp only [c, ix_other _ _ _ _ hx.symm, ix_push]
  exact ⟨hb.1,hb.2,edge_ne topo u v he⟩

theorem checkStmt_sound (g : Guard) (hg : g.Valid) (s : TypedDynStmt) (fuel : Nat)
    (ok : checkStmt g s = true) : SoundStmt g .outer s fuel := by
  cases fuel with
  | zero => exact fun _ _ h => ⟨h,.refl _ _⟩
  | succ f =>
    cases s with
    | forEach sp clk bk var dom body =>
      intro ctx m h
      dsimp only
      rw [evalTypedStmt]
      dsimp only
      refine ⟨h,?_⟩
      rw [h.layout,h.prog]
      apply fold_keeps g.col id (iterationList g.prog g.lay m dom)
      intro i hi mm
      exact body_keeps g (.lane var (extent g.prog g.lay dom)) f body _ mm 0
        (lane_bound g ctx h var _ i _ (iteration_lt g.prog g.lay m dom i hi))
        fun st hst => accepts_sound g hg _ _ f (List.all_eq_true.mp ok st hst)
    | forEdge sp clk bk x y edge dom r body =>
      intro ctx m h
      rw [checkStmt] at ok
      split at ok <;> try contradiction
      rename_i topo htop
      simp only [Bool.and_eq_true,bne_iff_ne,List.all_eq_true] at ok
      obtain ⟨⟨hne,hw⟩,ok⟩ := ok
      dsimp only
      rw [evalTypedStmt]
      dsimp only
      refine ⟨h,?_⟩
      rw [h.prog,htop]
      dsimp only
      apply fold_keeps g.col (β := Mem × Nat) (start := (m,0)) Prod.fst
        (edgeList topo.space topo.radius topo.boundary)
      rintro ⟨u,v⟩ he ⟨mm,j⟩
      dsimp only
      have active {q : Prop} [Decidable q] {next : Mem} :
          Keeps g.col mm next → Keeps g.col mm (if q then (next,j+1) else (mm,j+1)).1 := by
        intro h
        split
        · exact h
        · exact .refl _ _
      apply active
      exact body_keeps g (.edge x y topo.space.card) f body _ mm 0
          (edge_bound g ctx h x y topo hne hw u v _ he)
          fun st hst => accepts_sound g hg _ _ f (ok st hst)
    | _ => exact accepts_sound g hg .outer _ (f+1) ok

end WrelaVerify.FieldEffects
