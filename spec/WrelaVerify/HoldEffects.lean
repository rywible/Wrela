/- Refresh traverses the whole program, including expressions that were not
   executed on this tick. Its writes must be included in a source proof. -/
import WrelaVerify.OrderedEffects

namespace WrelaVerify.FieldEffects
open WrelaLang WrelaCore WrelaIR

def separateSlots (lay : SoaLayout) (c : Watch) : Bool :=
  lay.holdSlots.all fun slot =>
    decide (0 < slot.card) && separate lay c slot.colPrefix slot.card

private theorem slot_keeps (ctx : EvalCtx) (c : Watch) (h4 : c.widthOK)
    (slots : separateSlots ctx.lay c = true) (slot : HoldSlotDesc)
    (found : ctx.lay.findHoldSlotByKey ctx.holdPath = some slot) (ty : DeclTy)
    (ht : leaf ty = true) (m : Mem) (v : DeclVal) :
    Keeps c m (writeSoaVal 16 ctx.types ctx.lay m slot.colPrefix ty
      (ctx.loopFlatIdx % max 1 slot.card) v) := by
  have h := List.all_eq_true.mp slots slot (List.mem_of_find?_eq_some found)
  obtain ⟨pos,sep⟩ := Bool.and_eq_true_iff.mp h
  have hp : 0 < slot.card := of_decide_eq_true pos
  rw [Nat.max_eq_right hp]
  exact keepsLeaf _ _ _ _ _ 15 _ _ h4 ht sep (Nat.mod_lt _ hp) m v

/-- Reject compound writes and unproved traversal forms. Use the same
    depth as refresh so every actual write is covered. -/
def checkHoldExpr : Nat → TypedExpr → Bool
  | 0, _ => false
  | d+1, e =>
    match e with
    | .lit .. | .boolLit .. | .strLit .. | .var .. | .sliceAll .. => true
    | .unop _ ty _ _ op a => (op != .hold || leaf ty) && checkHoldExpr d a
    | .vec3Lit _ _ _ _ a b z | .ifE _ _ _ _ a b z =>
      checkHoldExpr d a && checkHoldExpr d b && checkHoldExpr d z
    | .call _ _ _ _ _ args => args.all (checkHoldExpr d)
    | .indexGet _ _ _ _ _ _ a | .entityField _ _ _ _ _ _ a _ | .fieldGet _ _ _ _ a _
    | .forExpr _ _ _ _ _ _ a | .soacMap _ _ _ _ _ _ a => checkHoldExpr d a
    | .indexGet2 _ _ _ _ _ _ _ a b | .entityField2 _ _ _ _ _ _ _ a b _
    | .foldE _ _ _ _ _ _ _ a b | .letE _ _ _ _ _ a b | .binop _ _ _ _ _ a b | .soacReduce _ _ _ _ _ a b
    | .soacScan _ _ _ _ _ a b | .soacScatter _ _ _ _ _ _ a b =>
      checkHoldExpr d a && checkHoldExpr d b
    | _ => false

theorem holdExpr_keeps (c : Watch) (h4 : c.widthOK) (fuel tick : Nat) (force : Bool)
    (d : Nat) (ctx : EvalCtx) (m : Mem) (e : TypedExpr)
    (slots : separateSlots ctx.lay c = true) (ok : checkHoldExpr d e = true) :
    Keeps c m (refreshHoldExpr fuel ctx tick force d m e) := by
  induction d generalizing ctx m e with
  | zero => exact .refl _ _
  | succ d ih =>
    cases e <;> simp only [checkHoldExpr,Bool.and_eq_true] at ok
    case lit | boolLit | strLit | var | sliceAll => exact .refl _ _
    case unop ty _ _ op a =>
      have ha := ih (ctx.childHold "a") m a slots ok.2
      cases op with
      | hold =>
        have ht : leaf ty = true := ok.1
        rw [refreshHoldExpr]
        dsimp only
        split
        · split
          · exact ha.trans (slot_keeps ctx c h4 slots _ (by assumption) ty ht _ _)
          · exact ha
        · exact ha
      | _ => exact ha
    case vec3Lit a b z =>
      exact ((ih (ctx.childHold "x") m a slots ok.1.1).trans
        (ih (ctx.childHold "y") _ b slots ok.1.2)).trans
        (ih (ctx.childHold "z") _ z slots ok.2)
    case ifE a b z =>
      exact ((ih (ctx.childHold "c") m a slots ok.1.1).trans
        (ih (ctx.childHold "t") _ b slots ok.1.2)).trans
        (ih (ctx.childHold "e") _ z slots ok.2)
    case binop a b =>
      exact (ih (ctx.childHold "l") m a slots ok.1).trans (ih (ctx.childHold "r") _ b slots ok.2)
    case call args =>
      rw [refreshHoldExpr]
      dsimp only
      apply fold_keeps c (β := Mem × Nat) (start := (m,0)) Prod.fst args
      rintro a ha ⟨mm,i⟩
      exact ih (ctx.childHold ("arg" ++ toString i)) mm a slots (List.all_eq_true.mp ok a ha)
    case indexGet a | entityField a _ | fieldGet a _ =>
      exact ih (ctx.childHold "i") m a slots ok
    case indexGet2 a b | entityField2 a b _ =>
      exact (ih (ctx.childHold "i1") m a slots ok.1).trans (ih (ctx.childHold "i2") _ b slots ok.2)
    case letE x a b =>
      exact (ih (ctx.childHold "v") m a slots ok.1).trans
        (ih ((ctx.childHold "b").pushLocal x _) _ b slots ok.2)
    case soacReduce a b | soacScan a b | soacScatter a b =>
      exact (ih (ctx.childHold "i") m a slots ok.1).trans (ih (ctx.childHold "s") _ b slots ok.2)
    case foldE x dom acc a b =>
      rw [refreshHoldExpr]
      dsimp only
      refine (ih (ctx.childHold "i") m a slots ok.1).trans ?_
      let m1 := refreshHoldExpr fuel (ctx.childHold "i") tick force d m a
      let vi := (evalTypedExpr fuel (ctx.childHold "i") m1 a).1
      apply fold_keeps c Prod.snd _ _ (vi,m1)
      intro i _ pair
      exact ih { ((ctx.childHold "b").pushLocal x (.intV i)).pushLocal acc pair.1 with
          loopFlatIdx := _ } pair.2 b slots ok.2
    case forExpr x dom b | soacMap x dom b =>
      rw [refreshHoldExpr]
      dsimp only
      apply fold_keeps c id
      intro i _ mm
      exact ih { (ctx.childHold "b").pushLocal x (.intV i) with loopFlatIdx := _ } mm b slots ok
    all_goals contradiction

def checkHoldStmt : Nat → TypedDynStmt → Bool
  | 0, _ => false
  | d+1, s =>
    match s with
    | .letS _ _ _ _ rhs | .store _ _ _ _ _ _ rhs | .shear _ _ _ _ _ _ rhs | .flux _ _ _ _ _ _ _ _ rhs
    | .pushChan _ _ _ _ rhs | .spawn _ _ _ _ rhs => checkHoldExpr 64 rhs
    | .forEach _ _ _ _ _ body | .forEdge _ _ _ _ _ _ _ _ body => body.all (checkHoldStmt d)
    | .popChan .. | .retire .. => true

def HoldStmtOK (c : Watch) (fuel tick : Nat) (force : Bool) (d : Nat) (s : TypedDynStmt) :=
  ∀ ctx m, separateSlots ctx.lay c = true →
    let r := refreshHoldStmt fuel ctx tick force d m s
    separateSlots r.1.lay c = true ∧ Keeps c m r.2

theorem refreshBody_keeps (c : Watch) (fuel tick : Nat) (force : Bool) (d : Nat)
    (body : List TypedDynStmt) (ctx : EvalCtx) (m : Mem) (i : Nat)
    (slots : separateSlots ctx.lay c = true)
    (ok : ∀ s ∈ body, HoldStmtOK c fuel tick force d s) :
    Keeps c m (body.foldl (fun (c0,mm,si) s =>
      let (c1,mm1) := refreshHoldStmt fuel (c0.childHold ("s" ++ toString si)) tick force d mm s
      ({c1 with holdPath := c0.holdPath},mm1,si+1)) (ctx,m,i)).2.1 := by
  induction body generalizing ctx m i with
  | nil => exact .refl _ _
  | cons s rest ih =>
    let curr := ctx.childHold ("s" ++ toString i)
    have h := ok s (List.mem_cons_self ..) curr m slots
    let next := refreshHoldStmt fuel curr tick force d m s
    exact h.2.trans (ih {next.1 with holdPath := ctx.holdPath} next.2 (i+1) h.1
      fun st hs => ok st (List.mem_cons_of_mem s hs))

theorem holdStmt_keeps (c : Watch) (h4 : c.widthOK) (fuel tick : Nat) (force : Bool)
    (d : Nat) (s : TypedDynStmt) (ok : checkHoldStmt d s = true) :
    HoldStmtOK c fuel tick force d s := by
  induction d generalizing s with
  | zero => cases ok
  | succ d ih =>
    intro ctx m slots
    have hr := holdExpr_keeps c h4 fuel tick force 64 (ctx.childHold "rhs") m
    cases s <;> rw [checkHoldStmt] at ok
    case letS rhs | store rhs | pushChan rhs | spawn rhs | flux rhs => exact ⟨slots,hr rhs slots ok⟩
    case shear tgt _ _ rhs => cases tgt <;> exact ⟨slots,hr rhs slots ok⟩
    case popChan | retire => exact ⟨slots,.refl _ _⟩
    case forEach x dom body =>
      dsimp only
      rw [refreshHoldStmt]
      dsimp only
      refine ⟨slots,?_⟩
      apply fold_keeps c id
      intro i _ mm
      exact refreshBody_keeps c fuel tick force d body
        {ctx.pushLocal x (.intV i) with loopFlatIdx := _} mm 0 slots
        fun st hs => ih st (List.all_eq_true.mp ok st hs)
    case forEdge x y edge _ _ body =>
      dsimp only
      rw [refreshHoldStmt]
      dsimp only
      refine ⟨slots,?_⟩
      apply fold_keeps c (β := Mem × Nat) (start := (m,0)) Prod.fst
      rintro ⟨u,v⟩ _ ⟨mm,i⟩
      exact refreshBody_keeps c fuel tick force d body
        {(ctx.pushLocal x (.intV u)).pushLocal y (.intV v) with loopFlatIdx := _} mm 0 slots
        fun st hs => ih st (List.all_eq_true.mp ok st hs)

def checkRefresh (g : Guard) : Bool :=
  g.lay.holdSlots.isEmpty ||
    (separateSlots g.lay g.col &&
     g.prog.dynamics.all (fun d => d.body.all (checkHoldStmt 32)) &&
     g.prog.laws.all (fun law => checkHoldExpr 64 law.expr) &&
     g.prog.probes.all (fun probe => checkHoldExpr 64 probe.expr))

theorem refresh_keeps (g : Guard) (h4 : g.col.widthOK) (fuel tick : Nat) (force : Bool)
    (types : List TypeDecl) (m : Mem) (ok : checkRefresh g = true) :
    Keeps g.col m (refreshHoldSlots fuel g.prog types g.lay m tick force) := by
  unfold refreshHoldSlots
  split
  · exact .refl _ _
  rename_i filled
  have all := (Bool.or_eq_true_iff.mp ok).resolve_left filled
  simp only [Bool.and_eq_true,List.all_eq_true] at all
  obtain ⟨⟨⟨slots,dyn⟩,laws⟩,probes⟩ := all
  dsimp only
  apply Keeps.trans _ (fold_keeps g.col (β := Mem × Nat) Prod.fst g.prog.probes _ _ _)
  · apply Keeps.trans _ (fold_keeps g.col (β := Mem × Nat) Prod.fst g.prog.laws _ _ _)
    · apply fold_keeps g.col (β := Mem × Nat) (start := (m,0)) Prod.fst g.prog.dynamics
      rintro d hd ⟨mm,i⟩
      exact refreshBody_keeps g.col fuel tick force 32 d.body
        {prog := g.prog,types,lay := g.lay,mPrev := mm,holdPath := _} mm 0 slots
        fun st hs => holdStmt_keeps _ h4 _ _ _ _ st (dyn d hd st hs)
    · rintro law hl ⟨mm,i⟩
      exact holdExpr_keeps _ h4 fuel tick force 64
        {prog := g.prog,types,lay := g.lay,mPrev := mm,holdPath := _} mm law.expr slots (laws law hl)
  · rintro pr hp ⟨mm,i⟩
    exact holdExpr_keeps _ h4 fuel tick force 64
      {prog := g.prog,types,lay := g.lay,mPrev := mm,holdPath := _} mm pr.expr slots (probes pr hp)

end WrelaVerify.FieldEffects
