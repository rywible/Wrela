/-
  WrelaIR.ParLower — Phase 36 Part 2: Verified Lowering `TypedDeclProg → ParProg` (`lowerToParIR_sound`).

  Lowers every elaborated `WrelaLang.TypedDeclProg` + `SoaLayout` into the frozen 14-constructor
  `WrelaIR.ParProg`:
  - `for i: Dom { shear f[i] (+=|^=) rhs }` (pure `rhs`) → `ParStmt.parShear`
  - `for i: Dom { shear ent[i].fld (+=|^=) rhs }` (pure `rhs`) → `ParStmt.parShear`
  - `for (u, v): Edge { flux f[u -> v] = amt }` (pure `amt`) → `ParStmt.parEdgeFlux`
  - Stateful/compound bodies (`pool spawn/retire`, `channel`, `htable`, multi-stmt blocks) → `ParStmt.seqKernel`
  - Every `dynamics` block is wrapped in `ParStmt.clockGate (.clk d.clk) [.snapshot [] [], ...]`!

  Proves **`lowerToParIR_sound`**:
  for EVERY `p : TypedDeclProg`, `lay : SoaLayout`, and `m : Mem`,
    `evalParIR (lowerToParIR p lay) m = some (evalDeclStep p lay m)`
  and by induction **`lowerToParIR_steps_sound`** across ANY tick horizon `T : Nat`!

  ZERO forbidden TCB tokens; axioms ⊆ `{propext, Quot.sound, Classical.choice}`.
-/
import WrelaIR.ParIR

namespace WrelaIR

open WrelaCore
open WrelaLang

/-! ## 1. Pure-Memory Expression Soundness (`exprIsPureMem`) -/

/-- Pure built-in intrinsics that unconditionally return `some _` in `evalIntrinsic`
    without touching `Mem` (arithmetic, casts, clamping, hypervector ops). -/
def isPureIntrinsic (fn : String) : Bool :=
  fn == "min" || fn == "max" || fn == "abs" || fn == "isqrt" ||
  fn == "$index_at" || fn == "clamp" || fn == "xor_bind" || fn == "permute" ||
  fn == "bundle_maj" || fn == "popcnt" || fn == "hamming" ||
  fn == "to_fix16" || fn == "to_i32" || fn == "to_u32"

mutual
/-- Structural predicate certifying that a `TypedExpr` performs ZERO memory writes
    (arithmetic, literals, variables, field/entity/slice loads, `prev`/`hold`, `let`, `if`,
    and pure built-in intrinsics). Pure structural recursion on `TypedExpr`. -/
def exprIsPureMem : TypedExpr → Bool
  | .lit _ _ _ _ _ => true
  | .boolLit _ _ _ _ => true
  | .strLit _ _ _ _ => true
  | .var _ _ _ _ _ => true
  | .sliceAll _ _ _ _ _ _ _ => true
  | .vec3Lit _ _ _ _ x y z => exprIsPureMem x && exprIsPureMem y && exprIsPureMem z
  | .binop _ _ _ _ _ a b => exprIsPureMem a && exprIsPureMem b
  | .unop _ _ _ _ _ a => exprIsPureMem a
  | .indexGet _ _ _ _ _ _ i => exprIsPureMem i
  | .entityField _ _ _ _ _ _ i _ => exprIsPureMem i
  | .fieldGet _ _ _ _ i _ => exprIsPureMem i
  | .indexGet2 _ _ _ _ _ _ _ i1 i2 => exprIsPureMem i1 && exprIsPureMem i2
  | .entityField2 _ _ _ _ _ _ _ i1 i2 _ => exprIsPureMem i1 && exprIsPureMem i2
  | .letE _ _ _ _ _ v b => exprIsPureMem v && exprIsPureMem b
  | .ifE _ _ _ _ c t el => exprIsPureMem c && exprIsPureMem t && exprIsPureMem el
  | .call _ _ _ _ fn args => isPureIntrinsic fn && exprListIsPureMem args
  | _ => false

def exprListIsPureMem : List TypedExpr → Bool
  | [] => true
  | a :: rest => exprIsPureMem a && exprListIsPureMem rest
end

private theorem evalIntrinsic_isSome_of_pure (p : TypedDeclProg) (ty : DeclTy)
    (fn : String) (args : List TypedExpr) (vals : List DeclVal)
    (h : isPureIntrinsic fn = true) :
    ∃ v, evalIntrinsic p ty fn args vals = some v := by
  unfold isPureIntrinsic at h
  simp only [Bool.or_eq_true, beq_iff_eq] at h
  rcases h with (((((((((((((rfl | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl)
  all_goals (unfold evalIntrinsic; simp; split <;> exact ⟨_, rfl⟩)

private theorem evalArgs_pure_mem (ev : ExprEvaluator)
    (hev : ∀ ctx m e, exprIsPureMem e = true → (ev ctx m e).2 = m)
    (ctx : EvalCtx) (args : List TypedExpr) (hargs : exprListIsPureMem args = true) :
    ∀ (acc : List DeclVal) (m : Mem) (ai : Nat),
      (args.foldl (fun (a, cm, i) ae =>
        let (av, cm') := ev (ctx.childHold ("arg" ++ toString i)) cm ae
        (av :: a, cm', i + 1)) (acc, m, ai)).2.1 = m := by
  induction args with
  | nil => intro acc m ai; rfl
  | cons a rest ih =>
    intro acc m ai
    simp only [exprListIsPureMem, Bool.and_eq_true] at hargs
    simp only [List.foldl_cons]
    have hm := hev (ctx.childHold ("arg" ++ toString ai)) m a hargs.1
    cases h : ev (ctx.childHold ("arg" ++ toString ai)) m a with
    | mk av cm' =>
      have hcm : cm' = m := by rw [← hm, h]
      subst cm'
      exact ih hargs.2 (av :: acc) m (ai + 1)

/-- **Theorem (`evalTypedExpr_pure_mem`)**:
    Evaluating any pure-memory `TypedExpr` (`exprIsPureMem e = true`) leaves `Mem` bit-identical!
    Uses 1-line constructor equations (zero global `unfold evalTypedExpr`) for fast, low-RAM checking. -/
theorem evalTypedExpr_pure_mem (fuel : Nat) :
    ∀ (ctx : EvalCtx) (m : Mem) (e : TypedExpr),
      exprIsPureMem e = true → (evalTypedExpr fuel ctx m e).2 = m := by
  induction fuel with
  | zero => intro _ _ _ _; rfl
  | succ f ih =>
      intro ctx m e hp
      cases e with
      | lit _ _ _ _ _ => rfl
      | boolLit _ _ _ _ => rfl
      | strLit _ _ _ _ => rfl
      | sliceAll _ _ _ _ _ _ _ => rfl
      | var sp ty ck bk nm =>
          have hstep : (evalTypedExpr (f + 1) ctx m (.var sp ty ck bk nm)).2 =
              (match ctx.findLocal nm with
               | some v => (v, m)
               | none =>
                   match ctx.prog.env.findVariant nm with
                   | some (enm, none) =>
                       match lookupTypeDeclSoa ctx.types enm with
                       | some (.enumT vs) =>
                           let tag := vs.findIdx (fun (pr : String × Option DeclTy) => pr.1 == nm)
                           (.enumV tag none, m)
                       | _ => (.intV 0, m)
                   | _ => (.intV 0, m)).2 := rfl
          rw [hstep]
          cases ctx.findLocal nm with
          | some _ => rfl
          | none =>
              dsimp only
              cases ctx.prog.env.findVariant nm with
              | none => rfl
              | some pr =>
                  rcases pr with ⟨enm, opt⟩
                  cases opt with
                  | some _ => rfl
                  | none =>
                      dsimp only
                      cases lookupTypeDeclSoa ctx.types enm with
                      | none => rfl
                      | some td => cases td <;> rfl
      | vec3Lit sp ty ck bk ex ey ez =>
          simp only [exprIsPureMem, Bool.and_eq_true] at hp
          have hstep : (evalTypedExpr (f + 1) ctx m (.vec3Lit sp ty ck bk ex ey ez)).2 =
              (let (vx, m1) := evalTypedExpr f (ctx.childHold "x") m ex
               let (vy, m2) := evalTypedExpr f (ctx.childHold "y") m1 ey
               let (vz, m3) := evalTypedExpr f (ctx.childHold "z") m2 ez
               (DeclVal.vec3V vx.asInt vy.asInt vz.asInt, m3)).2 := rfl
          rw [hstep]
          dsimp only
          rw [ih (ctx.childHold "x") m ex hp.1.1,
              ih (ctx.childHold "y") m ey hp.1.2,
              ih (ctx.childHold "z") m ez hp.2]
      | binop sp ty ck bk op a b =>
          simp only [exprIsPureMem, Bool.and_eq_true] at hp
          have hstep : (evalTypedExpr (f + 1) ctx m (.binop sp ty ck bk op a b)).2 =
              (let (va, m1) := evalTypedExpr f (ctx.childHold "l") m a
               let (vb, m2) := evalTypedExpr f (ctx.childHold "r") m1 b
               (evalBinOp op ty va vb, m2)).2 := rfl
          rw [hstep]
          dsimp only
          rw [ih (ctx.childHold "l") m a hp.1, ih (ctx.childHold "r") m b hp.2]
      | unop sp ty ck bk op a =>
          simp only [exprIsPureMem] at hp
          cases op with
          | prev => rfl
          | hold =>
              have hstep : (evalTypedExpr (f + 1) ctx m (.unop sp ty ck bk .hold a)).2 =
                  (match ctx.lay.findHoldSlotByKey ctx.holdPath with
                   | some slot =>
                       let idx := ctx.loopFlatIdx % max 1 slot.card
                       (readSoaVal 16 ctx.types ctx.lay m slot.colPrefix ty idx, m)
                   | none =>
                       let (va, _) := evalTypedExpr f (ctx.childHold "a") m a
                       (va, m)).2 := rfl
              rw [hstep]
              cases ctx.lay.findHoldSlotByKey ctx.holdPath <;> rfl
          | neg =>
              cases a with
              | lit _ _ _ _ _ => rfl
              | _ => exact ih (ctx.childHold "a") m _ hp
          | not =>
              have hstep : (evalTypedExpr (f + 1) ctx m (.unop sp ty ck bk .not a)).2 =
                  (evalTypedExpr f (ctx.childHold "a") m a).2 := rfl
              rw [hstep]
              exact ih (ctx.childHold "a") m a hp
          | bitNot =>
              have hstep : (evalTypedExpr (f + 1) ctx m (.unop sp ty ck bk .bitNot a)).2 =
                  (evalTypedExpr f (ctx.childHold "a") m a).2 := rfl
              rw [hstep]
              exact ih (ctx.childHold "a") m a hp
      | indexGet sp ty ck bk base dom i =>
          simp only [exprIsPureMem] at hp
          have hstep : (evalTypedExpr (f + 1) ctx m (.indexGet sp ty ck bk base dom i)).2 =
              (evalTypedExpr f (ctx.childHold "i") m i).2 := rfl
          rw [hstep]
          exact ih (ctx.childHold "i") m i hp
      | entityField sp ty ck bk ent dom i fld =>
          simp only [exprIsPureMem] at hp
          have hstep : (evalTypedExpr (f + 1) ctx m (.entityField sp ty ck bk ent dom i fld)).2 =
              (evalTypedExpr f (ctx.childHold "i") m i).2 := rfl
          rw [hstep]
          exact ih (ctx.childHold "i") m i hp
      | fieldGet sp ty ck bk base fld =>
          simp only [exprIsPureMem] at hp
          have hstep : (evalTypedExpr (f + 1) ctx m (.fieldGet sp ty ck bk base fld)).2 =
              (evalTypedExpr f (ctx.childHold "i") m base).2 := rfl
          rw [hstep]
          exact ih (ctx.childHold "i") m base hp
      | indexGet2 sp ty ck bk base d1 d2 i1 i2 =>
          simp only [exprIsPureMem, Bool.and_eq_true] at hp
          have hstep : (evalTypedExpr (f + 1) ctx m (.indexGet2 sp ty ck bk base d1 d2 i1 i2)).2 =
              (evalTypedExpr f (ctx.childHold "i2") (evalTypedExpr f (ctx.childHold "i1") m i1).2 i2).2 := rfl
          rw [hstep, ih (ctx.childHold "i1") m i1 hp.1]
          exact ih (ctx.childHold "i2") m i2 hp.2
      | entityField2 sp ty ck bk ent d1 d2 i1 i2 fld =>
          simp only [exprIsPureMem, Bool.and_eq_true] at hp
          have hstep : (evalTypedExpr (f + 1) ctx m (.entityField2 sp ty ck bk ent d1 d2 i1 i2 fld)).2 =
              (evalTypedExpr f (ctx.childHold "i2") (evalTypedExpr f (ctx.childHold "i1") m i1).2 i2).2 := rfl
          rw [hstep, ih (ctx.childHold "i1") m i1 hp.1]
          exact ih (ctx.childHold "i2") m i2 hp.2
      | letE sp ty ck bk x v b =>
          simp only [exprIsPureMem, Bool.and_eq_true] at hp
          have hstep : (evalTypedExpr (f + 1) ctx m (.letE sp ty ck bk x v b)).2 =
              (let (vv, m1) := evalTypedExpr f (ctx.childHold "v") m v
               evalTypedExpr f ((ctx.childHold "b").pushLocal x vv) m1 b).2 := rfl
          rw [hstep]
          dsimp only
          rw [ih (ctx.childHold "v") m v hp.1]
          exact ih ((ctx.childHold "b").pushLocal x _) m b hp.2
      | ifE sp ty ck bk c t el =>
          simp only [exprIsPureMem, Bool.and_eq_true] at hp
          have hstep : (evalTypedExpr (f + 1) ctx m (.ifE sp ty ck bk c t el)).2 =
              (let (vc, m1) := evalTypedExpr f (ctx.childHold "c") m c
               if vc.asBool then evalTypedExpr f (ctx.childHold "t") m1 t
               else evalTypedExpr f (ctx.childHold "e") m1 el).2 := rfl
          rw [hstep]
          dsimp only
          rw [ih (ctx.childHold "c") m c hp.1.1]
          split
          · exact ih (ctx.childHold "t") m t hp.1.2
          · exact ih (ctx.childHold "e") m el hp.2
      | call sp ty ck bk fn args =>
          simp only [exprIsPureMem, Bool.and_eq_true] at hp
          have hstep : (evalTypedExpr (f + 1) ctx m (.call sp ty ck bk fn args)).2 =
              (evalCall (evalTypedExpr f) ctx m ty fn args).2 := rfl
          rw [hstep]
          have hne_special : (fn == "sheaf_h1") = false ∧ (fn == "ht_get") = false ∧
              (fn == "ht_put") = false ∧ (fn == "sdf_raymarch") = false ∧ (fn == "$held_at") = false := by
            have hfn := hp.1
            unfold isPureIntrinsic at hfn
            simp only [Bool.or_eq_true, beq_iff_eq] at hfn
            rcases hfn with (((((((((((((rfl | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) <;> decide
          simp only [evalCall, hne_special.1, hne_special.2.1, hne_special.2.2.1, hne_special.2.2.2.1,
                     hne_special.2.2.2.2, Bool.false_eq_true, ↓reduceIte, evalOrdinaryCall]
          have hmA := evalArgs_pure_mem (evalTypedExpr f) ih ctx args hp.2 [] m 0
          cases ha : evalArgs (evalTypedExpr f) ctx m args with
          | mk revArgs p2 =>
            rcases p2 with ⟨mA, _⟩
            have hmA_eq : mA = m := by
              unfold evalArgs at ha
              rw [← hmA, ha]
            subst hmA_eq
            obtain ⟨v, hv⟩ := evalIntrinsic_isSome_of_pure ctx.prog ty fn args revArgs.reverse hp.1
            rw [hv]
      | _ => cases hp

/-! ## 2. Exact Lowering `TypedDeclProg → ParProg` -/

/-- Resolve the `SpaceKind` of a declared domain name (handling topologies, pools, and `fin`). -/
def spaceKindOfDom (env : ElabEnv) (dom : String) : Option SpaceKind :=
  match env.findTopo dom with
  | some topo => some topo.space
  | none =>
      match env.findPool dom with
      | some cap => some (.fin cap)
      | none =>
          match domainCardOf env dom with
          | some c => some (.fin c)
          | none => none

/-- Classifier for the 4 structured single-loop parallel `dynamics` bodies. -/
inductive SimpleDynKind where
  | fieldShear (sp1 sp2 : Span) (ck1 ck2 : ClockId) (bk1 bk2 : BlanketScope)
      (var dom fld idxVar : String) (ty : DeclTy) (op : ShearOp) (rhs : TypedExpr)
  | entityShear (sp1 sp2 : Span) (ck1 ck2 : ClockId) (bk1 bk2 : BlanketScope)
      (var dom ent idxVar fld : String) (ty : DeclTy) (op : ShearOp) (rhs : TypedExpr)
  | edgeFlux (sp1 sp2 : Span) (ck1 ck2 : ClockId) (bk1 bk2 : BlanketScope)
      (u v edgeDom baseDom : String) (r1 : Nat) (fld fu fv ed2 : String) (fty : DeclTy) (amt : TypedExpr)
  | letEdgeFlux (sp1 sp2 sp3 : Span) (ck1 ck2 ck3 : ClockId) (bk1 bk2 bk3 : BlanketScope)
      (u v edgeDom baseDom : String) (r1 : Nat) (q : String) (rhs : TypedExpr)
      (fld fu fv ed2 : String) (fty : DeclTy)
      (spV : Span) (tyV : DeclTy) (ckV : ClockId) (bkV : BlanketScope) (qv : String)

def matchSimpleDynBody (body : List TypedDynStmt) : Option SimpleDynKind :=
  match body with
  | [st] =>
      match st with
      | .forEach sp1 ck1 bk1 var dom [s2] =>
          match s2 with
          | .shear sp2 ck2 bk2 (.fieldT f idxVar) ty op rhs =>
              some (.fieldShear sp1 sp2 ck1 ck2 bk1 bk2 var dom f idxVar ty op rhs)
          | .shear sp2 ck2 bk2 (.entityT ent idxVar fld) ty op rhs =>
              some (.entityShear sp1 sp2 ck1 ck2 bk1 bk2 var dom ent idxVar fld ty op rhs)
          | _ => none
      | .forEdge sp1 ck1 bk1 u v edgeDom baseDom r1 [s2] =>
          match s2 with
          | .flux sp2 ck2 bk2 fld fu fv ed2 fty amt =>
              some (.edgeFlux sp1 sp2 ck1 ck2 bk1 bk2 u v edgeDom baseDom r1 fld fu fv ed2 fty amt)
          | _ => none
      | .forEdge sp1 ck1 bk1 u v edgeDom baseDom r1 [s2, s3] =>
          match s2 with
          | .letS sp2 ck2 bk2 q rhs =>
              match s3 with
              | .flux sp3 ck3 bk3 fld fu fv ed2 fty amt =>
                  match amt with
                  | .var spV tyV ckV bkV qv =>
                      some (.letEdgeFlux sp1 sp2 sp3 ck1 ck2 ck3 bk1 bk2 bk3 u v edgeDom baseDom r1 q rhs fld fu fv ed2 fty spV tyV ckV bkV qv)
                  | _ => none
              | _ => none
          | _ => none
      | _ => none
  | _ => none

private theorem matchSimpleDynBody_spec (body : List TypedDynStmt) :
    (∀ sp1 sp2 ck1 ck2 bk1 bk2 var dom f idxVar ty op rhs,
      matchSimpleDynBody body = some (.fieldShear sp1 sp2 ck1 ck2 bk1 bk2 var dom f idxVar ty op rhs) →
      body = [.forEach sp1 ck1 bk1 var dom [.shear sp2 ck2 bk2 (.fieldT f idxVar) ty op rhs]]) ∧
    (∀ sp1 sp2 ck1 ck2 bk1 bk2 var dom ent idxVar fld ty op rhs,
      matchSimpleDynBody body = some (.entityShear sp1 sp2 ck1 ck2 bk1 bk2 var dom ent idxVar fld ty op rhs) →
      body = [.forEach sp1 ck1 bk1 var dom [.shear sp2 ck2 bk2 (.entityT ent idxVar fld) ty op rhs]]) ∧
    (∀ sp1 sp2 ck1 ck2 bk1 bk2 u v edgeDom baseDom r1 fld fu fv ed2 fty amt,
      matchSimpleDynBody body = some (.edgeFlux sp1 sp2 ck1 ck2 bk1 bk2 u v edgeDom baseDom r1 fld fu fv ed2 fty amt) →
      body = [.forEdge sp1 ck1 bk1 u v edgeDom baseDom r1 [.flux sp2 ck2 bk2 fld fu fv ed2 fty amt]]) ∧
    (∀ sp1 sp2 sp3 ck1 ck2 ck3 bk1 bk2 bk3 u v edgeDom baseDom r1 q rhs fld fu fv ed2 fty spV tyV ckV bkV qv,
      matchSimpleDynBody body = some (.letEdgeFlux sp1 sp2 sp3 ck1 ck2 ck3 bk1 bk2 bk3 u v edgeDom baseDom r1 q rhs fld fu fv ed2 fty spV tyV ckV bkV qv) →
      body = [.forEdge sp1 ck1 bk1 u v edgeDom baseDom r1
                [.letS sp2 ck2 bk2 q rhs, .flux sp3 ck3 bk3 fld fu fv ed2 fty (.var spV tyV ckV bkV qv)]]) := by
  have hsingle : ∀ (st : TypedDynStmt) (k : SimpleDynKind),
      matchSimpleDynBody [st] = some k →
      match k with
      | .fieldShear sp1 sp2 ck1 ck2 bk1 bk2 var dom f idxVar ty op rhs =>
          st = .forEach sp1 ck1 bk1 var dom [.shear sp2 ck2 bk2 (.fieldT f idxVar) ty op rhs]
      | .entityShear sp1 sp2 ck1 ck2 bk1 bk2 var dom ent idxVar fld ty op rhs =>
          st = .forEach sp1 ck1 bk1 var dom [.shear sp2 ck2 bk2 (.entityT ent idxVar fld) ty op rhs]
      | .edgeFlux sp1 sp2 ck1 ck2 bk1 bk2 u v edgeDom baseDom r1 fld fu fv ed2 fty amt =>
          st = .forEdge sp1 ck1 bk1 u v edgeDom baseDom r1 [.flux sp2 ck2 bk2 fld fu fv ed2 fty amt]
      | .letEdgeFlux sp1 sp2 sp3 ck1 ck2 ck3 bk1 bk2 bk3 u v edgeDom baseDom r1 q rhs fld fu fv ed2 fty spV tyV ckV bkV qv =>
          st = .forEdge sp1 ck1 bk1 u v edgeDom baseDom r1
                 [.letS sp2 ck2 bk2 q rhs, .flux sp3 ck3 bk3 fld fu fv ed2 fty (.var spV tyV ckV bkV qv)] := by
    intro st k h
    unfold matchSimpleDynBody at h
    cases st with
    | forEach sp1 ck1 bk1 var dom b =>
        cases b with
        | nil => cases h
        | cons s2 t2 =>
            cases t2 with
            | cons _ _ => cases h
            | nil =>
                cases s2 with
                | shear sp2 ck2 bk2 tgt ty op rhs =>
                    cases tgt with
                    | fieldT f idxVar => injection h with hk; subst hk; rfl
                    | entityT ent idxVar fld => injection h with hk; subst hk; rfl
                    | _ => cases h
                | _ => cases h
    | forEdge sp1 ck1 bk1 u v edgeDom baseDom r1 b =>
        cases b with
        | nil => cases h
        | cons s2 t2 =>
            cases t2 with
            | nil =>
                cases s2 with
                | flux sp2 ck2 bk2 fld fu fv ed2 fty amt => injection h with hk; subst hk; rfl
                | _ => cases h
            | cons s3 t3 =>
                cases t3 with
                | cons _ _ => cases h
                | nil =>
                    cases s2 with
                    | letS sp2 ck2 bk2 q rhs =>
                        cases s3 with
                        | flux sp3 ck3 bk3 fld fu fv ed2 fty amt =>
                            cases amt with
                            | var spV tyV ckV bkV qv => injection h with hk; subst hk; rfl
                            | _ => cases h
                        | _ => cases h
                    | _ => cases h
    | _ => cases h
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro sp1 sp2 ck1 ck2 bk1 bk2 var dom f idxVar ty op rhs h
    cases body with
    | nil => cases h
    | cons st tl =>
        cases tl with
        | cons _ _ => cases h
        | nil => exact congrArg (fun x => [x]) (hsingle st _ h)
  · intro sp1 sp2 ck1 ck2 bk1 bk2 var dom ent idxVar fld ty op rhs h
    cases body with
    | nil => cases h
    | cons st tl =>
        cases tl with
        | cons _ _ => cases h
        | nil => exact congrArg (fun x => [x]) (hsingle st _ h)
  · intro sp1 sp2 ck1 ck2 bk1 bk2 u v edgeDom baseDom r1 fld fu fv ed2 fty amt h
    cases body with
    | nil => cases h
    | cons st tl =>
        cases tl with
        | cons _ _ => cases h
        | nil => exact congrArg (fun x => [x]) (hsingle st _ h)
  · intro sp1 sp2 sp3 ck1 ck2 ck3 bk1 bk2 bk3 u v edgeDom baseDom r1 q rhs fld fu fv ed2 fty spV tyV ckV bkV qv h
    cases body with
    | nil => cases h
    | cons st tl =>
        cases tl with
        | cons _ _ => cases h
        | nil => exact congrArg (fun x => [x]) (hsingle st _ h)

/-- Lower the body of one `TypedDynamicsDecl` into either a structured parallel `ParStmt`
    (`parShear` / `parEdgeFlux`) or a `seqKernel` fallback. -/
def lowerDynBodyToParStmt (p : TypedDeclProg) (lay : SoaLayout) (d : TypedDynamicsDecl) (di : Nat) : ParStmt :=
  match matchSimpleDynBody d.body with
  | some (.fieldShear _ _ _ _ _ bk2 var dom f idxVar ty op rhs) =>
      if idxVar == var && exprIsPureMem rhs then
        match spaceKindOfDom p.env dom with
        | some sk =>
            if spaceCard sk == (domainCardOf p.env dom).getD 0 then
              .parShear sk
                ((lay.pools.find? (fun pd => pd.poolName == dom)).map
                  (fun pd => { poolName := pd.poolName, maxCap := pd.maxCap }))
                { colPrefix := "field." ++ f, ty := ty, dom := dom, card := spaceCard sk, blanket := bk2 }
                op
                (.varExpr var rhs
                  (lay.holdChild (lay.holdChild (lay.holdChild ("dyn:" ++ d.name ++ "#" ++ toString di) "s0") "s0") "rhs"))
            else .seqKernel { ownerName := d.name, dynIdx := di, stmts := d.body }
        | none => .seqKernel { ownerName := d.name, dynIdx := di, stmts := d.body }
      else .seqKernel { ownerName := d.name, dynIdx := di, stmts := d.body }
  | some (.entityShear _ _ _ _ _ bk2 var dom ent idxVar fld ty op rhs) =>
      if idxVar == var && exprIsPureMem rhs then
        match spaceKindOfDom p.env dom with
        | some sk =>
            if spaceCard sk == (domainCardOf p.env dom).getD 0 then
              .parShear sk
                ((lay.pools.find? (fun pd => pd.poolName == dom)).map
                  (fun pd => { poolName := pd.poolName, maxCap := pd.maxCap }))
                { colPrefix := "entity." ++ ent ++ "." ++ fld, ty := ty, dom := dom, card := spaceCard sk, blanket := bk2 }
                op
                (.varExpr var rhs
                  (lay.holdChild (lay.holdChild (lay.holdChild ("dyn:" ++ d.name ++ "#" ++ toString di) "s0") "s0") "rhs"))
            else .seqKernel { ownerName := d.name, dynIdx := di, stmts := d.body }
        | none => .seqKernel { ownerName := d.name, dynIdx := di, stmts := d.body }
      else .seqKernel { ownerName := d.name, dynIdx := di, stmts := d.body }
  | some (.edgeFlux _ _ _ _ _ bk2 u v edgeDom baseDom _ fld fu fv _ fty amt) =>
      if fu == u && fv == v && u != v && exprIsPureMem amt then
        match topologyOfDom p.env edgeDom with
        | some topo =>
            .parEdgeFlux topo
              { colPrefix := "field." ++ fld, ty := fty, dom := baseDom, card := spaceCard topo.space, blanket := bk2 }
              (.edgeExpr u v amt
                (lay.holdChild (lay.holdChild (lay.holdChild ("dyn:" ++ d.name ++ "#" ++ toString di) "s0") "s0") "rhs"))
        | none => .seqKernel { ownerName := d.name, dynIdx := di, stmts := d.body }
      else .seqKernel { ownerName := d.name, dynIdx := di, stmts := d.body }
  | some (.letEdgeFlux _ _ _ _ _ _ _ _ bk3 u v edgeDom baseDom _ q rhs fld fu fv _ fty _ _ _ _ qv) =>
      if fu == u && fv == v && u != v && qv == q && q != u && q != v && exprIsPureMem rhs then
        match topologyOfDom p.env edgeDom with
        | some topo =>
            .parEdgeFlux topo
              { colPrefix := "field." ++ fld, ty := fty, dom := baseDom, card := spaceCard topo.space, blanket := bk3 }
              (.edgeExpr u v rhs
                (lay.holdChild (lay.holdChild (lay.holdChild ("dyn:" ++ d.name ++ "#" ++ toString di) "s0") "s0") "rhs"))
        | none => .seqKernel { ownerName := d.name, dynIdx := di, stmts := d.body }
      else .seqKernel { ownerName := d.name, dynIdx := di, stmts := d.body }
  | none => .seqKernel { ownerName := d.name, dynIdx := di, stmts := d.body }

/-- Lower one `TypedDynamicsDecl` block into a `clockGate` containing `.snapshot [] []` followed
    by either a structured parallel `ParStmt` (`parShear` / `parEdgeFlux`) or a `seqKernel`. -/
def lowerDynToParStmt (p : TypedDeclProg) (lay : SoaLayout) (d : TypedDynamicsDecl) (di : Nat) : ParStmt :=
  .clockGate (if p.env.findClock d.clk = some .rate1x then .always else .clk d.clk) [.snapshot [] [], lowerDynBodyToParStmt p lay d di]

/-- Lower an entire elaborated `TypedDeclProg` + `SoaLayout` into a `ParProg`. -/
def lowerToParIR (p : TypedDeclProg) (lay : SoaLayout) : ParProg :=
  let types : List TypeDecl := p.raw.items.filterMap fun | .typeDecl d => some d | _ => none
  let (revStmts, _) := p.dynamics.foldl (fun (acc, di) d =>
    (lowerDynToParStmt p lay d di :: acc, di + 1)) ([], 0)
  { worldName := p.name
    prog := p
    types := types
    layout := lay
    stmts := revStmts.reverse
    refreshHolds := !lay.holdSlots.isEmpty
    advanceTick := true }

/-! ## 3. Exact Lowering Soundness (`lowerToParIR_sound`) -/

private theorem evalParStmt_clockGate_snap (f : Nat) (pp : ParProg) (tick : Nat)
    (mPrev m : Mem) (clk : ClockCond) (body : ParStmt) :
    evalParStmt (f + 2) pp tick mPrev m (.clockGate clk [.snapshot [] [], body]) =
    if evalClockCond pp m tick clk then evalParStmt (f + 1) pp tick m m body else (mPrev, m) := by
  have h0 : evalParStmt (f + 2) pp tick mPrev m (.clockGate clk [.snapshot [] [], body]) =
      if evalClockCond pp m tick clk then
        ([.snapshot [] [], body].foldl (fun (mp, cm) s => evalParStmt (f + 1) pp tick mp cm s) (mPrev, m))
      else (mPrev, m) := rfl
  rw [h0]
  cases hc : evalClockCond pp m tick clk
  · rfl
  · simp only [↓reduceIte, List.foldl_cons, List.foldl_nil]
    have hsnap : evalParStmt (f + 1) pp tick mPrev m (.snapshot [] []) = (m, m) := rfl
    rw [hsnap]

private theorem evalParStmt_parShear_eq (f : Nat) (pp : ParProg) (tick : Nat) (mPrev m : Mem)
    (sk : SpaceKind) (pool? : Option PoolSlot) (col : ColRef) (op : ShearOp) (rhs : PureKernel) :
    (evalParStmt (f + 1) pp tick mPrev m (.parShear sk pool? col op rhs)).2 =
    (parActiveIndices pp m sk pool?).foldl (fun cm i =>
      let vr := evalPureKernel 1022 pp mPrev cm i 0 i rhs
      let old := readSoaVal 16 pp.types pp.layout cm col.colPrefix col.ty i
      writeSoaVal 16 pp.types pp.layout cm col.colPrefix col.ty i (evalShearOp op col.ty old vr)) m := rfl

private theorem evalParStmt_parEdgeFlux_eq (f : Nat) (pp : ParProg) (tick : Nat) (mPrev m : Mem)
    (topo : Topology) (fld : ColRef) (amt : PureKernel) :
    (evalParStmt (f + 1) pp tick mPrev m (.parEdgeFlux topo fld amt)).2 =
    ((edgeList topo.space topo.radius topo.boundary).foldl (fun (cm, eIdx) (u, v) =>
      let activeOk := match pp.layout.pools.find? (fun pd => pd.poolName == fld.dom) with
        | some pd => readBitset pp.layout cm pd.activeMaskCol u && readBitset pp.layout cm pd.activeMaskCol v
        | none => true
      if activeOk then
        let va := evalPureKernel 1022 pp mPrev cm u v eIdx amt
        let oldU := readSoaVal 16 pp.types pp.layout cm fld.colPrefix fld.ty u
        let oldV := readSoaVal 16 pp.types pp.layout cm fld.colPrefix fld.ty v
        let cm1 := writeSoaVal 16 pp.types pp.layout cm fld.colPrefix fld.ty u (evalBinOp .sub fld.ty oldU va)
        let cm2 := writeSoaVal 16 pp.types pp.layout cm1 fld.colPrefix fld.ty v (evalBinOp .add fld.ty oldV va)
        (cm2, eIdx + 1)
      else (cm, eIdx + 1)) (m, 0)).1 := rfl

private theorem evalParStmt_seqKernel (f : Nat) (pp : ParProg) (tick : Nat) (mPrev m : Mem)
    (sk : SeqKernel) :
    (evalParStmt (f + 1) pp tick mPrev m (.seqKernel sk)).2 =
    let ctx : EvalCtx :=
      { prog := pp.prog, types := pp.types, lay := pp.layout, mPrev := mPrev,
        holdPath := "dyn:" ++ sk.ownerName ++ "#" ++ toString sk.dynIdx }
    (sk.stmts.foldl (fun (c, mm, si) s =>
      let (c1, mm1) := evalTypedStmt 1024 (c.childHold ("s" ++ toString si)) mm s
      ({ c1 with holdPath := c.holdPath }, mm1, si + 1)) (ctx, m, 0)).2.1 := rfl

private theorem evalTypedStmt_forEach_fieldShear (f : Nat) (ctx : EvalCtx) (m : Mem)
    (sp1 sp2 : Span) (ck1 ck2 : ClockId) (bk1 bk2 : BlanketScope)
    (var dom fldNm : String) (ty : DeclTy) (op : ShearOp) (rhs : TypedExpr)
    (hpure : exprIsPureMem rhs = true) :
    (evalTypedStmt (f + 2) ctx m
      (.forEach sp1 ck1 bk1 var dom [.shear sp2 ck2 bk2 (.fieldT fldNm var) ty op rhs])).2 =
    let c := max 1 ((domainCardOf ctx.prog.env dom).getD 1)
    let idxs := match ctx.lay.pools.find? (fun pd => pd.poolName == dom) with
      | some pd => poolActiveIndices ctx.lay m pd
      | none => List.range ((domainCardOf ctx.prog.env dom).getD 0)
    idxs.foldl (fun cm i =>
      let eCtx : EvalCtx :=
        { (ctx.pushLocal var (.intV (Int.ofNat i))) with
          loopFlatIdx := ctx.loopFlatIdx * c + i,
          holdPath := ctx.lay.holdChild (ctx.lay.holdChild ctx.holdPath "s0") "rhs" }
      let vr := (evalTypedExpr f eCtx cm rhs).1
      let old := readSoaVal 16 ctx.types ctx.lay cm ("field." ++ fldNm) ty i
      writeSoaVal 16 ctx.types ctx.lay cm ("field." ++ fldNm) ty i (evalShearOp op ty old vr)) m := by
  have h1 : (evalTypedStmt (f + 2) ctx m
      (.forEach sp1 ck1 bk1 var dom [.shear sp2 ck2 bk2 (.fieldT fldNm var) ty op rhs])).2 =
      let c := max 1 ((domainCardOf ctx.prog.env dom).getD 1)
      let idxs := match ctx.lay.pools.find? (fun pd => pd.poolName == dom) with
        | some pd => poolActiveIndices ctx.lay m pd
        | none => List.range ((domainCardOf ctx.prog.env dom).getD 0)
      idxs.foldl (fun cm (idx : Nat) =>
        let bodyCtx := { ctx.pushLocal var (.intV (Int.ofNat idx)) with loopFlatIdx := ctx.loopFlatIdx * c + idx }
        let (_, cm', _) := ([.shear sp2 ck2 bk2 (.fieldT fldNm var) ty op rhs] : List TypedDynStmt).foldl
          (fun (c0, mm, si) st =>
            let (c1, mm1) := evalTypedStmt (f + 1) (c0.childHold ("s" ++ toString si)) mm st
            ({ c1 with holdPath := c0.holdPath }, mm1, si + 1)) (bodyCtx, cm, 0)
        cm') m := rfl
  rw [h1]
  dsimp only
  apply congrFun (congrFun (congrArg List.foldl ?_) m)
  funext cm i
  simp only [List.foldl_cons, List.foldl_nil]
  have hs0 : "s" ++ toString (0 : Nat) = "s0" := rfl
  rw [hs0]
  have h2 : evalTypedStmt (f + 1)
      ({ ctx.pushLocal var (.intV (Int.ofNat i)) with
         loopFlatIdx := ctx.loopFlatIdx * max 1 ((domainCardOf ctx.prog.env dom).getD 1) + i }.childHold "s0")
      cm (.shear sp2 ck2 bk2 (.fieldT fldNm var) ty op rhs) =
      let bodyCtx := { ctx.pushLocal var (.intV (Int.ofNat i)) with
        loopFlatIdx := ctx.loopFlatIdx * max 1 ((domainCardOf ctx.prog.env dom).getD 1) + i }.childHold "s0"
      let (vr, m1) := evalTypedExpr f (bodyCtx.childHold "rhs") cm rhs
      let idx := ((bodyCtx.findLocal var).getD (.intV 0)).asInt.natAbs
      let old := readSoaVal 16 ctx.types ctx.lay m1 ("field." ++ fldNm) ty idx
      (bodyCtx, writeSoaVal 16 ctx.types ctx.lay m1 ("field." ++ fldNm) ty idx (evalShearOp op ty old vr)) := rfl
  rw [h2]
  dsimp only [EvalCtx.childHold, EvalCtx.pushLocal, EvalCtx.findLocal]
  have hloc : ((var, DeclVal.intV (Int.ofNat i)) :: ctx.locals).find? (fun p => p.1 == var) =
      some (var, DeclVal.intV (Int.ofNat i)) := by simp
  have hpm := evalTypedExpr_pure_mem f
    { ctx with
      locals := (var, .intV (Int.ofNat i)) :: ctx.locals,
      loopFlatIdx := ctx.loopFlatIdx * max 1 ((domainCardOf ctx.prog.env dom).getD 1) + i,
      holdPath := ctx.lay.holdChild (ctx.lay.holdChild ctx.holdPath "s0") "rhs" }
    cm rhs hpure
  cases hev : evalTypedExpr f
    { ctx with
      locals := (var, .intV (Int.ofNat i)) :: ctx.locals,
      loopFlatIdx := ctx.loopFlatIdx * max 1 ((domainCardOf ctx.prog.env dom).getD 1) + i,
      holdPath := ctx.lay.holdChild (ctx.lay.holdChild ctx.holdPath "s0") "rhs" }
    cm rhs with
  | mk vr m1 =>
      have hm1 : m1 = cm := by rw [← hpm, hev]
      subst hm1
      have hi : (Int.ofNat i).natAbs = i := rfl
      simp only [hloc, Option.map_some, Option.getD_some, DeclVal.asInt, hi]

private theorem evalTypedStmt_forEach_entityShear (f : Nat) (ctx : EvalCtx) (m : Mem)
    (sp1 sp2 : Span) (ck1 ck2 : ClockId) (bk1 bk2 : BlanketScope)
    (var dom entNm fldNm : String) (ty : DeclTy) (op : ShearOp) (rhs : TypedExpr)
    (hpure : exprIsPureMem rhs = true) :
    (evalTypedStmt (f + 2) ctx m
      (.forEach sp1 ck1 bk1 var dom [.shear sp2 ck2 bk2 (.entityT entNm var fldNm) ty op rhs])).2 =
    let c := max 1 ((domainCardOf ctx.prog.env dom).getD 1)
    let idxs := match ctx.lay.pools.find? (fun pd => pd.poolName == dom) with
      | some pd => poolActiveIndices ctx.lay m pd
      | none => List.range ((domainCardOf ctx.prog.env dom).getD 0)
    idxs.foldl (fun cm i =>
      let eCtx : EvalCtx :=
        { (ctx.pushLocal var (.intV (Int.ofNat i))) with
          loopFlatIdx := ctx.loopFlatIdx * c + i,
          holdPath := ctx.lay.holdChild (ctx.lay.holdChild ctx.holdPath "s0") "rhs" }
      let vr := (evalTypedExpr f eCtx cm rhs).1
      let old := readSoaVal 16 ctx.types ctx.lay cm ("entity." ++ entNm ++ "." ++ fldNm) ty i
      writeSoaVal 16 ctx.types ctx.lay cm ("entity." ++ entNm ++ "." ++ fldNm) ty i (evalShearOp op ty old vr)) m := by
  have h1 : (evalTypedStmt (f + 2) ctx m
      (.forEach sp1 ck1 bk1 var dom [.shear sp2 ck2 bk2 (.entityT entNm var fldNm) ty op rhs])).2 =
      let c := max 1 ((domainCardOf ctx.prog.env dom).getD 1)
      let idxs := match ctx.lay.pools.find? (fun pd => pd.poolName == dom) with
        | some pd => poolActiveIndices ctx.lay m pd
        | none => List.range ((domainCardOf ctx.prog.env dom).getD 0)
      idxs.foldl (fun cm (idx : Nat) =>
        let bodyCtx := { ctx.pushLocal var (.intV (Int.ofNat idx)) with loopFlatIdx := ctx.loopFlatIdx * c + idx }
        let (_, cm', _) := ([.shear sp2 ck2 bk2 (.entityT entNm var fldNm) ty op rhs] : List TypedDynStmt).foldl
          (fun (c0, mm, si) st =>
            let (c1, mm1) := evalTypedStmt (f + 1) (c0.childHold ("s" ++ toString si)) mm st
            ({ c1 with holdPath := c0.holdPath }, mm1, si + 1)) (bodyCtx, cm, 0)
        cm') m := rfl
  rw [h1]
  dsimp only
  apply congrFun (congrFun (congrArg List.foldl ?_) m)
  funext cm i
  simp only [List.foldl_cons, List.foldl_nil]
  have hs0 : "s" ++ toString (0 : Nat) = "s0" := rfl
  rw [hs0]
  have h2 : evalTypedStmt (f + 1)
      ({ ctx.pushLocal var (.intV (Int.ofNat i)) with
         loopFlatIdx := ctx.loopFlatIdx * max 1 ((domainCardOf ctx.prog.env dom).getD 1) + i }.childHold "s0")
      cm (.shear sp2 ck2 bk2 (.entityT entNm var fldNm) ty op rhs) =
      let bodyCtx := { ctx.pushLocal var (.intV (Int.ofNat i)) with
        loopFlatIdx := ctx.loopFlatIdx * max 1 ((domainCardOf ctx.prog.env dom).getD 1) + i }.childHold "s0"
      let (vr, m1) := evalTypedExpr f (bodyCtx.childHold "rhs") cm rhs
      let idx := ((bodyCtx.findLocal var).getD (.intV 0)).asInt.natAbs
      let old := readSoaVal 16 ctx.types ctx.lay m1 ("entity." ++ entNm ++ "." ++ fldNm) ty idx
      (bodyCtx, writeSoaVal 16 ctx.types ctx.lay m1 ("entity." ++ entNm ++ "." ++ fldNm) ty idx (evalShearOp op ty old vr)) := rfl
  rw [h2]
  dsimp only [EvalCtx.childHold, EvalCtx.pushLocal, EvalCtx.findLocal]
  have hloc : ((var, DeclVal.intV (Int.ofNat i)) :: ctx.locals).find? (fun p => p.1 == var) =
      some (var, DeclVal.intV (Int.ofNat i)) := by simp
  have hpm := evalTypedExpr_pure_mem f
    { ctx with
      locals := (var, .intV (Int.ofNat i)) :: ctx.locals,
      loopFlatIdx := ctx.loopFlatIdx * max 1 ((domainCardOf ctx.prog.env dom).getD 1) + i,
      holdPath := ctx.lay.holdChild (ctx.lay.holdChild ctx.holdPath "s0") "rhs" }
    cm rhs hpure
  cases hev : evalTypedExpr f
    { ctx with
      locals := (var, .intV (Int.ofNat i)) :: ctx.locals,
      loopFlatIdx := ctx.loopFlatIdx * max 1 ((domainCardOf ctx.prog.env dom).getD 1) + i,
      holdPath := ctx.lay.holdChild (ctx.lay.holdChild ctx.holdPath "s0") "rhs" }
    cm rhs with
  | mk vr m1 =>
      have hm1 : m1 = cm := by rw [← hpm, hev]
      subst hm1
      have hi : (Int.ofNat i).natAbs = i := rfl
      simp only [hloc, Option.map_some, Option.getD_some, DeclVal.asInt, hi]

private theorem evalTypedStmt_forEdge_flux (f : Nat) (ctx : EvalCtx) (m : Mem)
    (sp1 sp2 : Span) (ck1 ck2 : ClockId) (bk1 bk2 : BlanketScope)
    (u v edgeDom baseDom fldNm ed2 : String) (r1 : Nat) (fty : DeclTy) (amt : TypedExpr)
    (huv : u ≠ v) (hpure : exprIsPureMem amt = true) :
    (evalTypedStmt (f + 2) ctx m
      (.forEdge sp1 ck1 bk1 u v edgeDom baseDom r1 [.flux sp2 ck2 bk2 fldNm u v ed2 fty amt])).2 =
    let rawEdges := match topologyOfDom ctx.prog.env edgeDom with
      | some topo => edgeList topo.space topo.radius topo.boundary
      | none => []
    let eCard := max 1 rawEdges.length
    let poolOpt := ctx.lay.pools.find? (fun pd => pd.poolName == baseDom)
    (rawEdges.foldl (fun (cm, eIdx) (iu, iv) =>
      let activeOk := match poolOpt with
        | some pd => readBitset ctx.lay cm pd.activeMaskCol iu && readBitset ctx.lay cm pd.activeMaskCol iv
        | none => true
      if activeOk then
        let eCtx : EvalCtx :=
          { (ctx.pushLocal u (.intV (Int.ofNat iu))).pushLocal v (.intV (Int.ofNat iv)) with
            loopFlatIdx := ctx.loopFlatIdx * eCard + eIdx,
            holdPath := ctx.lay.holdChild (ctx.lay.holdChild ctx.holdPath "s0") "rhs" }
        let va := (evalTypedExpr f eCtx cm amt).1
        let oldU := readSoaVal 16 ctx.types ctx.lay cm ("field." ++ fldNm) fty iu
        let oldV := readSoaVal 16 ctx.types ctx.lay cm ("field." ++ fldNm) fty iv
        let cm1 := writeSoaVal 16 ctx.types ctx.lay cm ("field." ++ fldNm) fty iu (evalBinOp .sub fty oldU va)
        let cm2 := writeSoaVal 16 ctx.types ctx.lay cm1 ("field." ++ fldNm) fty iv (evalBinOp .add fty oldV va)
        (cm2, eIdx + 1)
      else (cm, eIdx + 1)) (m, 0)).1 := by
  have h1 : (evalTypedStmt (f + 2) ctx m
      (.forEdge sp1 ck1 bk1 u v edgeDom baseDom r1 [.flux sp2 ck2 bk2 fldNm u v ed2 fty amt])).2 =
      let rawEdges := match topologyOfDom ctx.prog.env edgeDom with
        | some topo => edgeList topo.space topo.radius topo.boundary
        | none => []
      let eCard := max 1 rawEdges.length
      let poolOpt := ctx.lay.pools.find? (fun pd => pd.poolName == baseDom)
      (rawEdges.foldl (fun (cm, eIdx) (iu, iv) =>
        let activeOk := match poolOpt with
          | some pd => readBitset ctx.lay cm pd.activeMaskCol iu && readBitset ctx.lay cm pd.activeMaskCol iv
          | none => true
        if activeOk then
          let bodyCtx := { (ctx.pushLocal u (.intV (Int.ofNat iu))).pushLocal v (.intV (Int.ofNat iv)) with
            loopFlatIdx := ctx.loopFlatIdx * eCard + eIdx }
          let (_, cm', _) := ([.flux sp2 ck2 bk2 fldNm u v ed2 fty amt] : List TypedDynStmt).foldl
            (fun (c0, mm, si) st =>
              let (c1, mm1) := evalTypedStmt (f + 1) (c0.childHold ("s" ++ toString si)) mm st
              ({ c1 with holdPath := c0.holdPath }, mm1, si + 1)) (bodyCtx, cm, 0)
          (cm', eIdx + 1)
        else (cm, eIdx + 1)) (m, 0)).1 := rfl
  rw [h1]
  dsimp only
  apply congrArg Prod.fst
  apply congrFun (congrFun (congrArg List.foldl ?_) (m, 0))
  funext acc edge
  rcases acc with ⟨cm, eIdx⟩
  rcases edge with ⟨iu, iv⟩
  let eCard : Nat := max 1 (match topologyOfDom ctx.prog.env edgeDom with
    | some topo => edgeList topo.space topo.radius topo.boundary
    | none => []).length
  have hbranch : ∀ (b : Bool),
      (if b = true then
        let bodyCtx := { (ctx.pushLocal u (.intV (Int.ofNat iu))).pushLocal v (.intV (Int.ofNat iv)) with
          loopFlatIdx := ctx.loopFlatIdx * eCard + eIdx }
        let (_, cm', _) := ([.flux sp2 ck2 bk2 fldNm u v ed2 fty amt] : List TypedDynStmt).foldl
          (fun (c0, mm, si) st =>
            let (c1, mm1) := evalTypedStmt (f + 1) (c0.childHold ("s" ++ toString si)) mm st
            ({ c1 with holdPath := c0.holdPath }, mm1, si + 1)) (bodyCtx, cm, 0)
        (cm', eIdx + 1)
      else (cm, eIdx + 1)) =
      (if b = true then
        let eCtx : EvalCtx :=
          { (ctx.pushLocal u (.intV (Int.ofNat iu))).pushLocal v (.intV (Int.ofNat iv)) with
            loopFlatIdx := ctx.loopFlatIdx * eCard + eIdx,
            holdPath := ctx.lay.holdChild (ctx.lay.holdChild ctx.holdPath "s0") "rhs" }
        let va := (evalTypedExpr f eCtx cm amt).1
        let oldU := readSoaVal 16 ctx.types ctx.lay cm ("field." ++ fldNm) fty iu
        let oldV := readSoaVal 16 ctx.types ctx.lay cm ("field." ++ fldNm) fty iv
        let cm1 := writeSoaVal 16 ctx.types ctx.lay cm ("field." ++ fldNm) fty iu (evalBinOp .sub fty oldU va)
        let cm2 := writeSoaVal 16 ctx.types ctx.lay cm1 ("field." ++ fldNm) fty iv (evalBinOp .add fty oldV va)
        (cm2, eIdx + 1)
      else (cm, eIdx + 1)) := by
    intro b
    cases b with
    | false => simp only [Bool.false_eq_true, ↓reduceIte]
    | true =>
      simp only [↓reduceIte, List.foldl_cons, List.foldl_nil]
      have hs0 : "s" ++ toString (0 : Nat) = "s0" := rfl
      rw [hs0]
      have hne_vu : (v == u) = false := beq_false_of_ne (Ne.symm huv)
      have h2 : evalTypedStmt (f + 1)
          ({ (ctx.pushLocal u (.intV (Int.ofNat iu))).pushLocal v (.intV (Int.ofNat iv)) with
             loopFlatIdx := ctx.loopFlatIdx * eCard + eIdx }.childHold "s0")
          cm (.flux sp2 ck2 bk2 fldNm u v ed2 fty amt) =
          let bodyCtx := { (ctx.pushLocal u (.intV (Int.ofNat iu))).pushLocal v (.intV (Int.ofNat iv)) with
            loopFlatIdx := ctx.loopFlatIdx * eCard + eIdx }.childHold "s0"
          let (va, m1) := evalTypedExpr f (bodyCtx.childHold "rhs") cm amt
          let iu' := ((bodyCtx.findLocal u).getD (.intV 0)).asInt.natAbs
          let iv' := ((bodyCtx.findLocal v).getD (.intV 0)).asInt.natAbs
          let oldU := readSoaVal 16 ctx.types ctx.lay m1 ("field." ++ fldNm) fty iu'
          let oldV := readSoaVal 16 ctx.types ctx.lay m1 ("field." ++ fldNm) fty iv'
          let m2 := writeSoaVal 16 ctx.types ctx.lay m1 ("field." ++ fldNm) fty iu' (evalBinOp .sub fty oldU va)
          (bodyCtx, writeSoaVal 16 ctx.types ctx.lay m2 ("field." ++ fldNm) fty iv' (evalBinOp .add fty oldV va)) := rfl
      rw [h2]
      dsimp only [EvalCtx.childHold, EvalCtx.pushLocal, EvalCtx.findLocal]
      have hlocU : ((v, DeclVal.intV (Int.ofNat iv)) :: (u, DeclVal.intV (Int.ofNat iu)) :: ctx.locals).find?
          (fun p => p.1 == u) = some (u, DeclVal.intV (Int.ofNat iu)) := by
        simp [hne_vu]
      have hlocV : ((v, DeclVal.intV (Int.ofNat iv)) :: (u, DeclVal.intV (Int.ofNat iu)) :: ctx.locals).find?
          (fun p => p.1 == v) = some (v, DeclVal.intV (Int.ofNat iv)) := by simp
      have hpm := evalTypedExpr_pure_mem f
        { ctx with
          locals := (v, .intV (Int.ofNat iv)) :: (u, .intV (Int.ofNat iu)) :: ctx.locals,
          loopFlatIdx := ctx.loopFlatIdx * eCard + eIdx,
          holdPath := ctx.lay.holdChild (ctx.lay.holdChild ctx.holdPath "s0") "rhs" }
        cm amt hpure
      cases hev : evalTypedExpr f
        { ctx with
          locals := (v, .intV (Int.ofNat iv)) :: (u, .intV (Int.ofNat iu)) :: ctx.locals,
          loopFlatIdx := ctx.loopFlatIdx * eCard + eIdx,
          holdPath := ctx.lay.holdChild (ctx.lay.holdChild ctx.holdPath "s0") "rhs" }
        cm amt with
      | mk va m1 =>
          have hm1 : m1 = cm := by rw [← hpm, hev]
          subst hm1
          have hiu : (Int.ofNat iu).natAbs = iu := rfl
          have hiv : (Int.ofNat iv).natAbs = iv := rfl
          simp only [hlocU, hlocV, Option.map_some, Option.getD_some, DeclVal.asInt, hiu, hiv]
  exact hbranch _

private theorem evalTypedStmt_forEdge_letFlux (f : Nat) (ctx : EvalCtx) (m : Mem)
    (sp1 sp2 sp3 : Span) (ck1 ck2 ck3 : ClockId) (bk1 bk2 bk3 : BlanketScope)
    (u v edgeDom baseDom q fldNm ed2 : String) (r1 : Nat) (fty : DeclTy) (rhs : TypedExpr)
    (spV : Span) (tyV : DeclTy) (ckV : ClockId) (bkV : BlanketScope)
    (huv : u ≠ v) (hqu : q ≠ u) (hqv : q ≠ v) (hpure : exprIsPureMem rhs = true) :
    (evalTypedStmt (f + 3) ctx m
      (.forEdge sp1 ck1 bk1 u v edgeDom baseDom r1
        [.letS sp2 ck2 bk2 q rhs, .flux sp3 ck3 bk3 fldNm u v ed2 fty (.var spV tyV ckV bkV q)])).2 =
    let rawEdges := match topologyOfDom ctx.prog.env edgeDom with
      | some topo => edgeList topo.space topo.radius topo.boundary
      | none => []
    let eCard := max 1 rawEdges.length
    let poolOpt := ctx.lay.pools.find? (fun pd => pd.poolName == baseDom)
    (rawEdges.foldl (fun (cm, eIdx) (iu, iv) =>
      let activeOk := match poolOpt with
        | some pd => readBitset ctx.lay cm pd.activeMaskCol iu && readBitset ctx.lay cm pd.activeMaskCol iv
        | none => true
      if activeOk then
        let eCtx : EvalCtx :=
          { (ctx.pushLocal u (.intV (Int.ofNat iu))).pushLocal v (.intV (Int.ofNat iv)) with
            loopFlatIdx := ctx.loopFlatIdx * eCard + eIdx,
            holdPath := ctx.lay.holdChild (ctx.lay.holdChild ctx.holdPath "s0") "rhs" }
        let va := (evalTypedExpr (f + 1) eCtx cm rhs).1
        let oldU := readSoaVal 16 ctx.types ctx.lay cm ("field." ++ fldNm) fty iu
        let oldV := readSoaVal 16 ctx.types ctx.lay cm ("field." ++ fldNm) fty iv
        let cm1 := writeSoaVal 16 ctx.types ctx.lay cm ("field." ++ fldNm) fty iu (evalBinOp .sub fty oldU va)
        let cm2 := writeSoaVal 16 ctx.types ctx.lay cm1 ("field." ++ fldNm) fty iv (evalBinOp .add fty oldV va)
        (cm2, eIdx + 1)
      else (cm, eIdx + 1)) (m, 0)).1 := by
  have h1 : (evalTypedStmt (f + 3) ctx m
      (.forEdge sp1 ck1 bk1 u v edgeDom baseDom r1
        [.letS sp2 ck2 bk2 q rhs, .flux sp3 ck3 bk3 fldNm u v ed2 fty (.var spV tyV ckV bkV q)])).2 =
      let rawEdges := match topologyOfDom ctx.prog.env edgeDom with
        | some topo => edgeList topo.space topo.radius topo.boundary
        | none => []
      let eCard := max 1 rawEdges.length
      let poolOpt := ctx.lay.pools.find? (fun pd => pd.poolName == baseDom)
      (rawEdges.foldl (fun (cm, eIdx) (iu, iv) =>
        let activeOk := match poolOpt with
          | some pd => readBitset ctx.lay cm pd.activeMaskCol iu && readBitset ctx.lay cm pd.activeMaskCol iv
          | none => true
        if activeOk then
          let bodyCtx := { (ctx.pushLocal u (.intV (Int.ofNat iu))).pushLocal v (.intV (Int.ofNat iv)) with
            loopFlatIdx := ctx.loopFlatIdx * eCard + eIdx }
          let (_, cm', _) :=
            ([.letS sp2 ck2 bk2 q rhs, .flux sp3 ck3 bk3 fldNm u v ed2 fty (.var spV tyV ckV bkV q)] : List TypedDynStmt).foldl
              (fun (c0, mm, si) st =>
                let (c1, mm1) := evalTypedStmt (f + 2) (c0.childHold ("s" ++ toString si)) mm st
                ({ c1 with holdPath := c0.holdPath }, mm1, si + 1)) (bodyCtx, cm, 0)
          (cm', eIdx + 1)
        else (cm, eIdx + 1)) (m, 0)).1 := rfl
  rw [h1]
  dsimp only
  apply congrArg Prod.fst
  apply congrFun (congrFun (congrArg List.foldl ?_) (m, 0))
  funext acc edge
  rcases acc with ⟨cm, eIdx⟩
  rcases edge with ⟨iu, iv⟩
  let eCard : Nat := max 1 (match topologyOfDom ctx.prog.env edgeDom with
    | some topo => edgeList topo.space topo.radius topo.boundary
    | none => []).length
  have hbranch : ∀ (b : Bool),
      (if b = true then
        let bodyCtx := { (ctx.pushLocal u (.intV (Int.ofNat iu))).pushLocal v (.intV (Int.ofNat iv)) with
          loopFlatIdx := ctx.loopFlatIdx * eCard + eIdx }
        let (_, cm', _) :=
          ([.letS sp2 ck2 bk2 q rhs, .flux sp3 ck3 bk3 fldNm u v ed2 fty (.var spV tyV ckV bkV q)] : List TypedDynStmt).foldl
            (fun (c0, mm, si) st =>
              let (c1, mm1) := evalTypedStmt (f + 2) (c0.childHold ("s" ++ toString si)) mm st
              ({ c1 with holdPath := c0.holdPath }, mm1, si + 1)) (bodyCtx, cm, 0)
        (cm', eIdx + 1)
      else (cm, eIdx + 1)) =
      (if b = true then
        let eCtx : EvalCtx :=
          { (ctx.pushLocal u (.intV (Int.ofNat iu))).pushLocal v (.intV (Int.ofNat iv)) with
            loopFlatIdx := ctx.loopFlatIdx * eCard + eIdx,
            holdPath := ctx.lay.holdChild (ctx.lay.holdChild ctx.holdPath "s0") "rhs" }
        let va := (evalTypedExpr (f + 1) eCtx cm rhs).1
        let oldU := readSoaVal 16 ctx.types ctx.lay cm ("field." ++ fldNm) fty iu
        let oldV := readSoaVal 16 ctx.types ctx.lay cm ("field." ++ fldNm) fty iv
        let cm1 := writeSoaVal 16 ctx.types ctx.lay cm ("field." ++ fldNm) fty iu (evalBinOp .sub fty oldU va)
        let cm2 := writeSoaVal 16 ctx.types ctx.lay cm1 ("field." ++ fldNm) fty iv (evalBinOp .add fty oldV va)
        (cm2, eIdx + 1)
      else (cm, eIdx + 1)) := by
    intro b
    cases b with
    | false => simp only [Bool.false_eq_true, ↓reduceIte]
    | true =>
      simp only [↓reduceIte, List.foldl_cons, List.foldl_nil]
      have hs0 : "s" ++ toString (0 : Nat) = "s0" := rfl
      have hs1 : "s" ++ toString (0 + 1 : Nat) = "s1" := rfl
      rw [hs0, hs1]
      have hne_vu : (v == u) = false := beq_false_of_ne (Ne.symm huv)
      have hne_qu : (q == u) = false := beq_false_of_ne hqu
      have hne_qv : (q == v) = false := beq_false_of_ne hqv
      let bCtx := { (ctx.pushLocal u (.intV (Int.ofNat iu))).pushLocal v (.intV (Int.ofNat iv)) with
        loopFlatIdx := ctx.loopFlatIdx * eCard + eIdx }
      have hletEq : evalTypedStmt (f + 2) (bCtx.childHold "s0") cm (.letS sp2 ck2 bk2 q rhs) =
          let (vq, m1) := evalTypedExpr (f + 1) ((bCtx.childHold "s0").childHold "rhs") cm rhs
          ((bCtx.childHold "s0").pushLocal q vq, m1) := rfl
      have hpm := evalTypedExpr_pure_mem (f + 1) ((bCtx.childHold "s0").childHold "rhs") cm rhs hpure
      cases hev : evalTypedExpr (f + 1) ((bCtx.childHold "s0").childHold "rhs") cm rhs with
      | mk vq m1 =>
        have hm1 : m1 = cm := by rw [← hpm, hev]
        subst m1
        have hletVal : evalTypedStmt (f + 2) (bCtx.childHold "s0") cm (.letS sp2 ck2 bk2 q rhs) =
            ((bCtx.childHold "s0").pushLocal q vq, cm) := by
          rw [hletEq, hev]
        let fCtx := ({ (bCtx.childHold "s0").pushLocal q vq with holdPath := bCtx.holdPath }).childHold "s1"
        have hfluxEq : evalTypedStmt (f + 2) fCtx cm (.flux sp3 ck3 bk3 fldNm u v ed2 fty (.var spV tyV ckV bkV q)) =
            let (va, m2) := evalTypedExpr (f + 1) (fCtx.childHold "rhs") cm (.var spV tyV ckV bkV q)
            let iu' := ((fCtx.findLocal u).getD (.intV 0)).asInt.natAbs
            let iv' := ((fCtx.findLocal v).getD (.intV 0)).asInt.natAbs
            let oldU := readSoaVal 16 ctx.types ctx.lay m2 ("field." ++ fldNm) fty iu'
            let oldV := readSoaVal 16 ctx.types ctx.lay m2 ("field." ++ fldNm) fty iv'
            let m3 := writeSoaVal 16 ctx.types ctx.lay m2 ("field." ++ fldNm) fty iu' (evalBinOp .sub fty oldU va)
            (fCtx, writeSoaVal 16 ctx.types ctx.lay m3 ("field." ++ fldNm) fty iv' (evalBinOp .add fty oldV va)) := rfl
        have hvarEq : evalTypedExpr (f + 1) (fCtx.childHold "rhs") cm (.var spV tyV ckV bkV q) = (vq, cm) := by
          have hstep : evalTypedExpr (f + 1) (fCtx.childHold "rhs") cm (.var spV tyV ckV bkV q) =
              match (fCtx.childHold "rhs").findLocal q with
              | some val => (val, cm)
              | none =>
                  match (fCtx.childHold "rhs").prog.env.findVariant q with
                  | some (enm, none) =>
                      match lookupTypeDeclSoa (fCtx.childHold "rhs").types enm with
                      | some (.enumT vs) =>
                          let tag := vs.findIdx (fun (pr : String × Option DeclTy) => pr.1 == q)
                          (.enumV tag none, cm)
                      | _ => (.intV 0, cm)
                  | _ => (.intV 0, cm) := rfl
          have hfq : (fCtx.childHold "rhs").findLocal q = some vq := by
            simp [fCtx, EvalCtx.findLocal, EvalCtx.childHold, EvalCtx.pushLocal]
          rw [hstep, hfq]
        have hfU : fCtx.findLocal u = some (.intV (Int.ofNat iu)) := by
          simp [fCtx, bCtx, EvalCtx.findLocal, EvalCtx.childHold, EvalCtx.pushLocal, hne_qu, hne_vu]
        have hfV : fCtx.findLocal v = some (.intV (Int.ofNat iv)) := by
          simp [fCtx, bCtx, EvalCtx.findLocal, EvalCtx.childHold, EvalCtx.pushLocal, hne_qv]
        have hfluxVal : (evalTypedStmt (f + 2) fCtx cm (.flux sp3 ck3 bk3 fldNm u v ed2 fty (.var spV tyV ckV bkV q))).2 =
            let oldU := readSoaVal 16 ctx.types ctx.lay cm ("field." ++ fldNm) fty iu
            let oldV := readSoaVal 16 ctx.types ctx.lay cm ("field." ++ fldNm) fty iv
            let cm1 := writeSoaVal 16 ctx.types ctx.lay cm ("field." ++ fldNm) fty iu (evalBinOp .sub fty oldU vq)
            writeSoaVal 16 ctx.types ctx.lay cm1 ("field." ++ fldNm) fty iv (evalBinOp .add fty oldV vq) := by
          rw [hfluxEq, hvarEq]
          dsimp only
          rw [hfU, hfV]
          have hiu : (Int.ofNat iu).natAbs = iu := rfl
          have hiv : (Int.ofNat iv).natAbs = iv := rfl
          simp only [Option.getD_some, DeclVal.asInt, hiu, hiv]
        have hev1 : (evalTypedExpr (f + 1)
            { (ctx.pushLocal u (.intV (Int.ofNat iu))).pushLocal v (.intV (Int.ofNat iv)) with
              loopFlatIdx := ctx.loopFlatIdx * eCard + eIdx,
              holdPath := ctx.lay.holdChild (ctx.lay.holdChild ctx.holdPath "s0") "rhs" } cm rhs).1 = vq := by
          have hctxEq : ((bCtx.childHold "s0").childHold "rhs") =
              { (ctx.pushLocal u (.intV (Int.ofNat iu))).pushLocal v (.intV (Int.ofNat iv)) with
                loopFlatIdx := ctx.loopFlatIdx * eCard + eIdx,
                holdPath := ctx.lay.holdChild (ctx.lay.holdChild ctx.holdPath "s0") "rhs" } := rfl
          rw [← hctxEq, hev]
        rw [hletVal]
        dsimp only
        rw [hev1]
        exact Prod.ext hfluxVal rfl
  exact hbranch _

private theorem evalTypedStmt_forEdge_letFlux_1024 (ctx : EvalCtx) (m : Mem)
    (sp1 sp2 sp3 : Span) (ck1 ck2 ck3 : ClockId) (bk1 bk2 bk3 : BlanketScope)
    (u v edgeDom baseDom q fldNm ed2 : String) (r1 : Nat) (fty : DeclTy) (rhs : TypedExpr)
    (spV : Span) (tyV : DeclTy) (ckV : ClockId) (bkV : BlanketScope)
    (huv : u ≠ v) (hqu : q ≠ u) (hqv : q ≠ v) (hpure : exprIsPureMem rhs = true) :
    (evalTypedStmt 1024 ctx m
      (.forEdge sp1 ck1 bk1 u v edgeDom baseDom r1
        [.letS sp2 ck2 bk2 q rhs, .flux sp3 ck3 bk3 fldNm u v ed2 fty (.var spV tyV ckV bkV q)])).2 =
    let rawEdges := match topologyOfDom ctx.prog.env edgeDom with
      | some topo => edgeList topo.space topo.radius topo.boundary
      | none => []
    let eCard := max 1 rawEdges.length
    let poolOpt := ctx.lay.pools.find? (fun pd => pd.poolName == baseDom)
    (rawEdges.foldl (fun (cm, eIdx) (iu, iv) =>
      let activeOk := match poolOpt with
        | some pd => readBitset ctx.lay cm pd.activeMaskCol iu && readBitset ctx.lay cm pd.activeMaskCol iv
        | none => true
      if activeOk then
        let eCtx : EvalCtx :=
          { (ctx.pushLocal u (.intV (Int.ofNat iu))).pushLocal v (.intV (Int.ofNat iv)) with
            loopFlatIdx := ctx.loopFlatIdx * eCard + eIdx,
            holdPath := ctx.lay.holdChild (ctx.lay.holdChild ctx.holdPath "s0") "rhs" }
        let va := (evalTypedExpr 1022 eCtx cm rhs).1
        let oldU := readSoaVal 16 ctx.types ctx.lay cm ("field." ++ fldNm) fty iu
        let oldV := readSoaVal 16 ctx.types ctx.lay cm ("field." ++ fldNm) fty iv
        let cm1 := writeSoaVal 16 ctx.types ctx.lay cm ("field." ++ fldNm) fty iu (evalBinOp .sub fty oldU va)
        let cm2 := writeSoaVal 16 ctx.types ctx.lay cm1 ("field." ++ fldNm) fty iv (evalBinOp .add fty oldV va)
        (cm2, eIdx + 1)
      else (cm, eIdx + 1)) (m, 0)).1 :=
  evalTypedStmt_forEdge_letFlux 1021 ctx m sp1 sp2 sp3 ck1 ck2 ck3 bk1 bk2 bk3 u v edgeDom baseDom q fldNm ed2 r1 fty rhs spV tyV ckV bkV huv hqu hqv hpure

private theorem evalParStmt_clockGate_snap_1024 (pp : ParProg) (tick : Nat)
    (mPrev m : Mem) (clk : ClockCond) (body : ParStmt) :
    evalParStmt 1024 pp tick mPrev m (.clockGate clk [.snapshot [] [], body]) =
    if evalClockCond pp m tick clk then evalParStmt 1023 pp tick m m body else (mPrev, m) :=
  evalParStmt_clockGate_snap 1022 pp tick mPrev m clk body

private theorem evalParStmt_seqKernel_1023 (pp : ParProg) (tick : Nat) (mPrev m : Mem)
    (sk : SeqKernel) :
    (evalParStmt 1023 pp tick mPrev m (.seqKernel sk)).2 =
    let ctx : EvalCtx :=
      { prog := pp.prog, types := pp.types, lay := pp.layout, mPrev := mPrev,
        holdPath := "dyn:" ++ sk.ownerName ++ "#" ++ toString sk.dynIdx }
    (sk.stmts.foldl (fun (c, mm, si) s =>
      let (c1, mm1) := evalTypedStmt 1024 (c.childHold ("s" ++ toString si)) mm s
      ({ c1 with holdPath := c.holdPath }, mm1, si + 1)) (ctx, m, 0)).2.1 :=
  evalParStmt_seqKernel 1022 pp tick mPrev m sk

private theorem evalParStmt_parShear_1023 (pp : ParProg) (tick : Nat) (mPrev m : Mem)
    (sk : SpaceKind) (pool? : Option PoolSlot) (col : ColRef) (op : ShearOp) (rhs : PureKernel) :
    (evalParStmt 1023 pp tick mPrev m (.parShear sk pool? col op rhs)).2 =
    (parActiveIndices pp m sk pool?).foldl (fun cm i =>
      let vr := evalPureKernel 1022 pp mPrev cm i 0 i rhs
      let old := readSoaVal 16 pp.types pp.layout cm col.colPrefix col.ty i
      writeSoaVal 16 pp.types pp.layout cm col.colPrefix col.ty i (evalShearOp op col.ty old vr)) m :=
  evalParStmt_parShear_eq 1022 pp tick mPrev m sk pool? col op rhs

private theorem evalParStmt_parEdgeFlux_1023 (pp : ParProg) (tick : Nat) (mPrev m : Mem)
    (topo : Topology) (fld : ColRef) (amt : PureKernel) :
    (evalParStmt 1023 pp tick mPrev m (.parEdgeFlux topo fld amt)).2 =
    ((edgeList topo.space topo.radius topo.boundary).foldl (fun (cm, eIdx) (u, v) =>
      let activeOk := match pp.layout.pools.find? (fun pd => pd.poolName == fld.dom) with
        | some pd => readBitset pp.layout cm pd.activeMaskCol u && readBitset pp.layout cm pd.activeMaskCol v
        | none => true
      if activeOk then
        let va := evalPureKernel 1022 pp mPrev cm u v eIdx amt
        let oldU := readSoaVal 16 pp.types pp.layout cm fld.colPrefix fld.ty u
        let oldV := readSoaVal 16 pp.types pp.layout cm fld.colPrefix fld.ty v
        let cm1 := writeSoaVal 16 pp.types pp.layout cm fld.colPrefix fld.ty u (evalBinOp .sub fld.ty oldU va)
        let cm2 := writeSoaVal 16 pp.types pp.layout cm1 fld.colPrefix fld.ty v (evalBinOp .add fld.ty oldV va)
        (cm2, eIdx + 1)
      else (cm, eIdx + 1)) (m, 0)).1 :=
  evalParStmt_parEdgeFlux_eq 1022 pp tick mPrev m topo fld amt

private theorem evalTypedStmt_forEach_fieldShear_1024 (ctx : EvalCtx) (m : Mem)
    (sp1 sp2 : Span) (ck1 ck2 : ClockId) (bk1 bk2 : BlanketScope)
    (var dom fldNm : String) (ty : DeclTy) (op : ShearOp) (rhs : TypedExpr)
    (hpure : exprIsPureMem rhs = true) :
    (evalTypedStmt 1024 ctx m
      (.forEach sp1 ck1 bk1 var dom [.shear sp2 ck2 bk2 (.fieldT fldNm var) ty op rhs])).2 =
    let c := max 1 ((domainCardOf ctx.prog.env dom).getD 1)
    let idxs := match ctx.lay.pools.find? (fun pd => pd.poolName == dom) with
      | some pd => poolActiveIndices ctx.lay m pd
      | none => List.range ((domainCardOf ctx.prog.env dom).getD 0)
    idxs.foldl (fun cm i =>
      let eCtx : EvalCtx :=
        { (ctx.pushLocal var (.intV (Int.ofNat i))) with
          loopFlatIdx := ctx.loopFlatIdx * c + i,
          holdPath := ctx.lay.holdChild (ctx.lay.holdChild ctx.holdPath "s0") "rhs" }
      let vr := (evalTypedExpr 1022 eCtx cm rhs).1
      let old := readSoaVal 16 ctx.types ctx.lay cm ("field." ++ fldNm) ty i
      writeSoaVal 16 ctx.types ctx.lay cm ("field." ++ fldNm) ty i (evalShearOp op ty old vr)) m :=
  evalTypedStmt_forEach_fieldShear 1022 ctx m sp1 sp2 ck1 ck2 bk1 bk2 var dom fldNm ty op rhs hpure

private theorem evalTypedStmt_forEach_entityShear_1024 (ctx : EvalCtx) (m : Mem)
    (sp1 sp2 : Span) (ck1 ck2 : ClockId) (bk1 bk2 : BlanketScope)
    (var dom entNm fldNm : String) (ty : DeclTy) (op : ShearOp) (rhs : TypedExpr)
    (hpure : exprIsPureMem rhs = true) :
    (evalTypedStmt 1024 ctx m
      (.forEach sp1 ck1 bk1 var dom [.shear sp2 ck2 bk2 (.entityT entNm var fldNm) ty op rhs])).2 =
    let c := max 1 ((domainCardOf ctx.prog.env dom).getD 1)
    let idxs := match ctx.lay.pools.find? (fun pd => pd.poolName == dom) with
      | some pd => poolActiveIndices ctx.lay m pd
      | none => List.range ((domainCardOf ctx.prog.env dom).getD 0)
    idxs.foldl (fun cm i =>
      let eCtx : EvalCtx :=
        { (ctx.pushLocal var (.intV (Int.ofNat i))) with
          loopFlatIdx := ctx.loopFlatIdx * c + i,
          holdPath := ctx.lay.holdChild (ctx.lay.holdChild ctx.holdPath "s0") "rhs" }
      let vr := (evalTypedExpr 1022 eCtx cm rhs).1
      let old := readSoaVal 16 ctx.types ctx.lay cm ("entity." ++ entNm ++ "." ++ fldNm) ty i
      writeSoaVal 16 ctx.types ctx.lay cm ("entity." ++ entNm ++ "." ++ fldNm) ty i (evalShearOp op ty old vr)) m :=
  evalTypedStmt_forEach_entityShear 1022 ctx m sp1 sp2 ck1 ck2 bk1 bk2 var dom entNm fldNm ty op rhs hpure

private theorem evalTypedStmt_forEdge_flux_1024 (ctx : EvalCtx) (m : Mem)
    (sp1 sp2 : Span) (ck1 ck2 : ClockId) (bk1 bk2 : BlanketScope)
    (u v edgeDom baseDom fldNm ed2 : String) (r1 : Nat) (fty : DeclTy) (amt : TypedExpr)
    (huv : u ≠ v) (hpure : exprIsPureMem amt = true) :
    (evalTypedStmt 1024 ctx m
      (.forEdge sp1 ck1 bk1 u v edgeDom baseDom r1 [.flux sp2 ck2 bk2 fldNm u v ed2 fty amt])).2 =
    let rawEdges := match topologyOfDom ctx.prog.env edgeDom with
      | some topo => edgeList topo.space topo.radius topo.boundary
      | none => []
    let eCard := max 1 rawEdges.length
    let poolOpt := ctx.lay.pools.find? (fun pd => pd.poolName == baseDom)
    (rawEdges.foldl (fun (cm, eIdx) (iu, iv) =>
      let activeOk := match poolOpt with
        | some pd => readBitset ctx.lay cm pd.activeMaskCol iu && readBitset ctx.lay cm pd.activeMaskCol iv
        | none => true
      if activeOk then
        let eCtx : EvalCtx :=
          { (ctx.pushLocal u (.intV (Int.ofNat iu))).pushLocal v (.intV (Int.ofNat iv)) with
            loopFlatIdx := ctx.loopFlatIdx * eCard + eIdx,
            holdPath := ctx.lay.holdChild (ctx.lay.holdChild ctx.holdPath "s0") "rhs" }
        let va := (evalTypedExpr 1022 eCtx cm amt).1
        let oldU := readSoaVal 16 ctx.types ctx.lay cm ("field." ++ fldNm) fty iu
        let oldV := readSoaVal 16 ctx.types ctx.lay cm ("field." ++ fldNm) fty iv
        let cm1 := writeSoaVal 16 ctx.types ctx.lay cm ("field." ++ fldNm) fty iu (evalBinOp .sub fty oldU va)
        let cm2 := writeSoaVal 16 ctx.types ctx.lay cm1 ("field." ++ fldNm) fty iv (evalBinOp .add fty oldV va)
        (cm2, eIdx + 1)
      else (cm, eIdx + 1)) (m, 0)).1 :=
  evalTypedStmt_forEdge_flux 1022 ctx m sp1 sp2 ck1 ck2 bk1 bk2 u v edgeDom baseDom fldNm ed2 r1 fty amt huv hpure

private theorem foldl_single_stmt_snd (ctx : EvalCtx) (m : Mem) (st : TypedDynStmt) :
    ([st].foldl (fun (c, mm, si) s =>
      let (c1, mm1) := evalTypedStmt 1024 (c.childHold ("s" ++ toString si)) mm s
      ({ c1 with holdPath := c.holdPath }, mm1, si + 1)) (ctx, m, 0)).2.1 =
    (evalTypedStmt 1024 (ctx.childHold "s0") m st).2 := by
  simp only [List.foldl_cons, List.foldl_nil]
  have hs0 : "s" ++ toString (0 : Nat) = "s0" := rfl
  rw [hs0]

/-- Helper: execute one `TypedDynamicsDecl` body sequentially over `evalTypedStmt 1024`. -/
def execDynBody (p : TypedDeclProg) (types : List TypeDecl) (lay : SoaLayout)
    (d : TypedDynamicsDecl) (di : Nat) (m : Mem) : Mem :=
  let ctx : EvalCtx :=
    { prog := p, types := types, lay := lay, mPrev := m,
      holdPath := "dyn:" ++ d.name ++ "#" ++ toString di }
  (d.body.foldl (fun (c, mm, si) st =>
    let (c1, mm1) := evalTypedStmt 1024 (c.childHold ("s" ++ toString si)) mm st
    ({ c1 with holdPath := c.holdPath }, mm1, si + 1)) (ctx, m, 0)).2.1

/-- Helper: execute a list of `TypedDynamicsDecl`s sequentially (matching `evalDeclStep`). -/
def execDeclDyns (p : TypedDeclProg) (types : List TypeDecl) (lay : SoaLayout)
    (tick : Nat) (ds : List TypedDynamicsDecl) (di : Nat) (m : Mem) : Mem :=
  (ds.foldl (fun (cm, i) d =>
    if clockFiresAt p.env types lay cm tick (.clk d.clk) then
      (execDynBody p types lay d i cm, i + 1)
    else (cm, i + 1)) (m, di)).1

private theorem parActiveIndices_eq_dom (p : TypedDeclProg) (lay : SoaLayout) (m : Mem)
    (dom : String) (sk : SpaceKind) (hcard : spaceCard sk = (domainCardOf p.env dom).getD 0) :
    parActiveIndices (lowerToParIR p lay) m sk
      ((lay.pools.find? (fun pd => pd.poolName == dom)).map
        (fun pd => { poolName := pd.poolName, maxCap := pd.maxCap })) =
    (match List.find? (fun pd => pd.poolName == dom) lay.pools with
     | some pd => poolActiveIndices lay m pd
     | none => List.range ((domainCardOf p.env dom).getD 0)) := by
  unfold parActiveIndices lowerToParIR
  dsimp only
  cases hf : List.find? (fun pd => pd.poolName == dom) lay.pools with
  | none => simp [hcard]
  | some pd =>
      have hpd : pd.poolName = dom := by have := List.find?_some hf; simpa using this
      simp [hpd, hf]

private theorem lowerDynBody_sound (p : TypedDeclProg) (lay : SoaLayout)
    (d : TypedDynamicsDecl) (di : Nat) (tick : Nat) (m : Mem) :
    (evalParStmt 1023 (lowerToParIR p lay) tick m m (lowerDynBodyToParStmt p lay d di)).2 =
      execDynBody p (lowerToParIR p lay).types lay d di m := by
  have hprog : (lowerToParIR p lay).prog = p := rfl
  have hlay : (lowerToParIR p lay).layout = lay := rfl
  cases hmatch : matchSimpleDynBody d.body with
  | none =>
      have hbd : lowerDynBodyToParStmt p lay d di = .seqKernel { ownerName := d.name, dynIdx := di, stmts := d.body } := by
        unfold lowerDynBodyToParStmt; rw [hmatch]
      rw [hbd, evalParStmt_seqKernel_1023, hprog, hlay]; rfl
  | some kind =>
      cases kind with
      | fieldShear sp1 sp2 ck1 ck2 bk1 bk2 var dom f idxVar ty op rhs =>
          cases hcond : (idxVar == var && exprIsPureMem rhs) with
          | false =>
              have hbd : lowerDynBodyToParStmt p lay d di = .seqKernel { ownerName := d.name, dynIdx := di, stmts := d.body } := by
                unfold lowerDynBodyToParStmt; simp [hmatch, hcond]
              rw [hbd, evalParStmt_seqKernel_1023, hprog, hlay]; rfl
          | true =>
              cases hsk : spaceKindOfDom p.env dom with
              | none =>
                  have hbd : lowerDynBodyToParStmt p lay d di = .seqKernel { ownerName := d.name, dynIdx := di, stmts := d.body } := by
                    unfold lowerDynBodyToParStmt; simp [hmatch, hcond, hsk]
                  rw [hbd, evalParStmt_seqKernel_1023, hprog, hlay]; rfl
              | some sk =>
                  cases hcb : (spaceCard sk == (domainCardOf p.env dom).getD 0) with
                  | false =>
                      have hbd : lowerDynBodyToParStmt p lay d di = .seqKernel { ownerName := d.name, dynIdx := di, stmts := d.body } := by
                        unfold lowerDynBodyToParStmt; simp [hmatch, hcond, hsk, hcb]
                      rw [hbd, evalParStmt_seqKernel_1023, hprog, hlay]; rfl
                  | true =>
                      have hbd : lowerDynBodyToParStmt p lay d di =
                          .parShear sk
                            ((lay.pools.find? (fun pd => pd.poolName == dom)).map
                              (fun pd => { poolName := pd.poolName, maxCap := pd.maxCap }))
                            { colPrefix := "field." ++ f, ty := ty, dom := dom, card := spaceCard sk, blanket := bk2 }
                            op
                            (.varExpr var rhs
                              (lay.holdChild (lay.holdChild (lay.holdChild ("dyn:" ++ d.name ++ "#" ++ toString di) "s0") "s0") "rhs")) := by
                        unfold lowerDynBodyToParStmt; simp [hmatch, hcond, hsk, hcb]
                      rw [hbd]
                      have hbody := (matchSimpleDynBody_spec d.body).1 _ _ _ _ _ _ _ _ _ _ _ _ _ hmatch
                      simp only [Bool.and_eq_true, beq_iff_eq] at hcond
                      rcases hcond with ⟨rfl, hpure⟩
                      have hcard : spaceCard sk = (domainCardOf p.env dom).getD 0 := by simpa using hcb
                      unfold execDynBody
                      rw [hbody, foldl_single_stmt_snd, evalParStmt_parShear_1023,
                          parActiveIndices_eq_dom p lay m dom sk hcard,
                          evalTypedStmt_forEach_fieldShear_1024 _ m sp1 sp2 ck1 ck2 bk1 bk2 idxVar dom f ty op rhs hpure]
                      simp only [evalPureKernel, evalPureKernelAux, hprog, hlay, EvalCtx.childHold, EvalCtx.pushLocal, Nat.zero_mul, Nat.zero_add]
      | entityShear sp1 sp2 ck1 ck2 bk1 bk2 var dom ent idxVar fld ty op rhs =>
          cases hcond : (idxVar == var && exprIsPureMem rhs) with
          | false =>
              have hbd : lowerDynBodyToParStmt p lay d di = .seqKernel { ownerName := d.name, dynIdx := di, stmts := d.body } := by
                unfold lowerDynBodyToParStmt; simp [hmatch, hcond]
              rw [hbd, evalParStmt_seqKernel_1023, hprog, hlay]; rfl
          | true =>
              cases hsk : spaceKindOfDom p.env dom with
              | none =>
                  have hbd : lowerDynBodyToParStmt p lay d di = .seqKernel { ownerName := d.name, dynIdx := di, stmts := d.body } := by
                    unfold lowerDynBodyToParStmt; simp [hmatch, hcond, hsk]
                  rw [hbd, evalParStmt_seqKernel_1023, hprog, hlay]; rfl
              | some sk =>
                  cases hcb : (spaceCard sk == (domainCardOf p.env dom).getD 0) with
                  | false =>
                      have hbd : lowerDynBodyToParStmt p lay d di = .seqKernel { ownerName := d.name, dynIdx := di, stmts := d.body } := by
                        unfold lowerDynBodyToParStmt; simp [hmatch, hcond, hsk, hcb]
                      rw [hbd, evalParStmt_seqKernel_1023, hprog, hlay]; rfl
                  | true =>
                      have hbd : lowerDynBodyToParStmt p lay d di =
                          .parShear sk
                            ((lay.pools.find? (fun pd => pd.poolName == dom)).map
                              (fun pd => { poolName := pd.poolName, maxCap := pd.maxCap }))
                            { colPrefix := "entity." ++ ent ++ "." ++ fld, ty := ty, dom := dom, card := spaceCard sk, blanket := bk2 }
                            op
                            (.varExpr var rhs
                              (lay.holdChild (lay.holdChild (lay.holdChild ("dyn:" ++ d.name ++ "#" ++ toString di) "s0") "s0") "rhs")) := by
                        unfold lowerDynBodyToParStmt; simp [hmatch, hcond, hsk, hcb]
                      rw [hbd]
                      have hbody := (matchSimpleDynBody_spec d.body).2.1 _ _ _ _ _ _ _ _ _ _ _ _ _ _ hmatch
                      simp only [Bool.and_eq_true, beq_iff_eq] at hcond
                      rcases hcond with ⟨rfl, hpure⟩
                      have hcard : spaceCard sk = (domainCardOf p.env dom).getD 0 := by simpa using hcb
                      unfold execDynBody
                      rw [hbody, foldl_single_stmt_snd, evalParStmt_parShear_1023,
                          parActiveIndices_eq_dom p lay m dom sk hcard,
                          evalTypedStmt_forEach_entityShear_1024 _ m sp1 sp2 ck1 ck2 bk1 bk2 idxVar dom ent fld ty op rhs hpure]
                      simp only [evalPureKernel, evalPureKernelAux, hprog, hlay, EvalCtx.childHold, EvalCtx.pushLocal, Nat.zero_mul, Nat.zero_add]
      | edgeFlux sp1 sp2 ck1 ck2 bk1 bk2 u v edgeDom baseDom r1 fld fu fv ed2 fty amt =>
          cases hcond : (fu == u && fv == v && u != v && exprIsPureMem amt) with
          | false =>
              have hbd : lowerDynBodyToParStmt p lay d di = .seqKernel { ownerName := d.name, dynIdx := di, stmts := d.body } := by
                unfold lowerDynBodyToParStmt; simp [hmatch, hcond]
              rw [hbd, evalParStmt_seqKernel_1023, hprog, hlay]; rfl
          | true =>
              cases htopo : topologyOfDom p.env edgeDom with
              | none =>
                  have hbd : lowerDynBodyToParStmt p lay d di = .seqKernel { ownerName := d.name, dynIdx := di, stmts := d.body } := by
                    unfold lowerDynBodyToParStmt; simp [hmatch, hcond, htopo]
                  rw [hbd, evalParStmt_seqKernel_1023, hprog, hlay]; rfl
              | some topo =>
                  have hbd : lowerDynBodyToParStmt p lay d di =
                      .parEdgeFlux topo
                        { colPrefix := "field." ++ fld, ty := fty, dom := baseDom, card := spaceCard topo.space, blanket := bk2 }
                        (.edgeExpr u v amt
                          (lay.holdChild (lay.holdChild (lay.holdChild ("dyn:" ++ d.name ++ "#" ++ toString di) "s0") "s0") "rhs")) := by
                    unfold lowerDynBodyToParStmt; simp [hmatch, hcond, htopo]
                  rw [hbd]
                  have hbody := (matchSimpleDynBody_spec d.body).2.2.1 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ hmatch
                  simp only [Bool.and_eq_true, beq_iff_eq, bne_iff_ne] at hcond
                  rcases hcond with ⟨⟨⟨rfl, rfl⟩, huv⟩, hpure⟩
                  unfold execDynBody
                  rw [hbody, foldl_single_stmt_snd, evalParStmt_parEdgeFlux_1023,
                      evalTypedStmt_forEdge_flux_1024 _ m sp1 sp2 ck1 ck2 bk1 bk2 fu fv edgeDom baseDom fld ed2 r1 fty amt huv hpure]
                  simp only [evalPureKernel, evalPureKernelAux, hprog, hlay, htopo, EvalCtx.childHold, EvalCtx.pushLocal, Nat.zero_mul, Nat.zero_add]
      | letEdgeFlux sp1 sp2 sp3 ck1 ck2 ck3 bk1 bk2 bk3 u v edgeDom baseDom r1 q rhs fld fu fv ed2 fty spV tyV ckV bkV qv =>
          cases hcond : (fu == u && fv == v && u != v && qv == q && q != u && q != v && exprIsPureMem rhs) with
          | false =>
              have hbd : lowerDynBodyToParStmt p lay d di = .seqKernel { ownerName := d.name, dynIdx := di, stmts := d.body } := by
                unfold lowerDynBodyToParStmt; simp [hmatch, hcond]
              rw [hbd, evalParStmt_seqKernel_1023, hprog, hlay]; rfl
          | true =>
              cases htopo : topologyOfDom p.env edgeDom with
              | none =>
                  have hbd : lowerDynBodyToParStmt p lay d di = .seqKernel { ownerName := d.name, dynIdx := di, stmts := d.body } := by
                    unfold lowerDynBodyToParStmt; simp [hmatch, hcond, htopo]
                  rw [hbd, evalParStmt_seqKernel_1023, hprog, hlay]; rfl
              | some topo =>
                  have hbd : lowerDynBodyToParStmt p lay d di =
                      .parEdgeFlux topo
                        { colPrefix := "field." ++ fld, ty := fty, dom := baseDom, card := spaceCard topo.space, blanket := bk3 }
                        (.edgeExpr u v rhs
                          (lay.holdChild (lay.holdChild (lay.holdChild ("dyn:" ++ d.name ++ "#" ++ toString di) "s0") "s0") "rhs")) := by
                    unfold lowerDynBodyToParStmt; simp [hmatch, hcond, htopo]
                  rw [hbd]
                  have hbody := (matchSimpleDynBody_spec d.body).2.2.2 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ hmatch
                  simp only [Bool.and_eq_true, beq_iff_eq, bne_iff_ne] at hcond
                  rcases hcond with ⟨⟨⟨⟨⟨⟨rfl, rfl⟩, huv⟩, rfl⟩, hqu⟩, hqv⟩, hpure⟩
                  unfold execDynBody
                  rw [hbody, foldl_single_stmt_snd, evalParStmt_parEdgeFlux_1023,
                      evalTypedStmt_forEdge_letFlux_1024 _ m sp1 sp2 sp3 ck1 ck2 ck3 bk1 bk2 bk3 fu fv edgeDom baseDom qv fld ed2 r1 fty rhs spV tyV ckV bkV huv hqu hqv hpure]
                  simp only [evalPureKernel, evalPureKernelAux, hprog, hlay, htopo, EvalCtx.childHold, EvalCtx.pushLocal, Nat.zero_mul, Nat.zero_add]

private theorem lowerDynToParStmt_sound (p : TypedDeclProg) (lay : SoaLayout)
    (d : TypedDynamicsDecl) (di : Nat) (tick : Nat) (mPrev m : Mem) :
    (evalParStmt 1024 (lowerToParIR p lay) tick mPrev m (lowerDynToParStmt p lay d di)).2 =
      if clockFiresAt p.env (lowerToParIR p lay).types lay m tick (.clk d.clk) then
        execDynBody p (lowerToParIR p lay).types lay d di m
      else m := by
  unfold lowerDynToParStmt
  rw [evalParStmt_clockGate_snap_1024]
  have hclkEq : evalClockCond (lowerToParIR p lay) m tick
      (if p.env.findClock d.clk = some .rate1x then .always else .clk d.clk) =
      clockFiresAt p.env (lowerToParIR p lay).types lay m tick (.clk d.clk) := by
    split
    · rename_i h
      simp [evalClockCond, clockFiresAt, clockFiresAtFuel, h]
    · rfl
  rw [hclkEq]
  cases clockFiresAt p.env (lowerToParIR p lay).types lay m tick (.clk d.clk) with
  | false => rfl
  | true => exact lowerDynBody_sound p lay d di tick m

private theorem foldl_lowerDyn_sound (p : TypedDeclProg) (lay : SoaLayout) (tick : Nat) :
    ∀ (ds : List TypedDynamicsDecl) (di : Nat) (mPrev m : Mem),
      (((ds.foldl (fun (acc, i) d => (lowerDynToParStmt p lay d i :: acc, i + 1)) ([], di)).1.reverse).foldl
        (fun (mp, cm) st => evalParStmt 1024 (lowerToParIR p lay) tick mp cm st) (mPrev, m)).2 =
      execDeclDyns p (lowerToParIR p lay).types lay tick ds di m := by
  intro ds
  have hrev : ∀ (ds' : List TypedDynamicsDecl) (acc : List ParStmt) (i : Nat),
      (ds'.foldl (fun (a, k) d => (lowerDynToParStmt p lay d k :: a, k + 1)) (acc, i)).1.reverse =
      acc.reverse ++ (ds'.foldl (fun (a, k) d => (lowerDynToParStmt p lay d k :: a, k + 1)) ([], i)).1.reverse := by
    intro ds'
    induction ds' with
    | nil => intro acc i; simp
    | cons d rest ih =>
        intro acc i
        simp only [List.foldl_cons]
        rw [ih (lowerDynToParStmt p lay d i :: acc) (i + 1),
            ih [lowerDynToParStmt p lay d i] (i + 1)]
        simp [List.append_assoc]
  induction ds with
  | nil => intro di mPrev m; rfl
  | cons d rest ih =>
      intro di mPrev m
      unfold execDeclDyns
      simp only [List.foldl_cons]
      rw [hrev rest [lowerDynToParStmt p lay d di] (di + 1)]
      simp only [List.reverse_cons, List.reverse_nil, List.nil_append, List.singleton_append,
        List.foldl_cons]
      have hstep := lowerDynToParStmt_sound p lay d di tick mPrev m
      cases hpair : evalParStmt 1024 (lowerToParIR p lay) tick mPrev m (lowerDynToParStmt p lay d di) with
      | mk mp1 m1 =>
          have hm1 : m1 = (if clockFiresAt p.env (lowerToParIR p lay).types lay m tick (.clk d.clk) then
              execDynBody p (lowerToParIR p lay).types lay d di m else m) :=
            (congrArg Prod.snd hpair).symm.trans hstep
          have hih := ih (di + 1) mp1 m1
          unfold execDeclDyns at hih
          rw [hih, hm1]
          cases clockFiresAt p.env (lowerToParIR p lay).types lay m tick (.clk d.clk) <;> rfl

/-- Shared post-dynamics tail parameterized by abstract `f : Nat` so `1024` is never iota-reduced. -/
private def finishDeclStep (f : Nat) (p : TypedDeclProg) (types : List TypeDecl)
    (lay : SoaLayout) (tick : Nat) (mAfterDyn : Mem) : Mem × BitVec 64 :=
  let mAfterHold := refreshHoldSlots f p types lay mAfterDyn tick false
  let mNext := (tickLens.write mAfterHold (BitVec.ofNat 32 (tick + 1))).getD mAfterHold
  (mNext, stateHash mNext)

private theorem finishDeclStep_eta (f : Nat) (p : TypedDeclProg) (types : List TypeDecl)
    (lay : SoaLayout) (tick : Nat) (mAfterDyn : Mem) :
    finishDeclStep f p types lay tick mAfterDyn =
    ((finishDeclStep f p types lay tick mAfterDyn).1,
      stateHash (finishDeclStep f p types lay tick mAfterDyn).1) := rfl

private theorem evalParIR_eq_finish (f : Nat) (pp : ParProg) (m : Mem)
    (hrf : pp.refreshHolds = !pp.layout.holdSlots.isEmpty) (hadv : pp.advanceTick = true) :
    evalParIR pp m f =
    some (finishDeclStep f pp.prog pp.types pp.layout
      ((tickLens.read m).map BitVec.toNat |>.getD 0)
      ((pp.stmts.foldl (fun (mp, cm) st =>
        evalParStmt f pp ((tickLens.read m).map BitVec.toNat |>.getD 0) mp cm st) (m, m)).2)) := by
  unfold evalParIR finishDeclStep
  rw [hrf, hadv]
  cases h : pp.layout.holdSlots.isEmpty
  · rfl
  · simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, refreshHoldSlots, h]

private theorem evalDeclStep_eq_finish (f : Nat) (p : TypedDeclProg) (lay : SoaLayout) (m : Mem) :
    evalDeclStep p lay m f =
    finishDeclStep f p (p.raw.items.filterMap fun | .typeDecl d => some d | _ => none) lay
      ((tickLens.read m).map BitVec.toNat |>.getD 0)
      ((p.dynamics.foldl (fun (cm, di) d =>
        if clockFiresAt p.env (p.raw.items.filterMap fun | .typeDecl d => some d | _ => none) lay cm
            ((tickLens.read m).map BitVec.toNat |>.getD 0) (.clk d.clk) then
          let ctx : EvalCtx :=
            { prog := p, types := p.raw.items.filterMap fun | .typeDecl d => some d | _ => none,
              lay := lay, mPrev := cm, holdPath := "dyn:" ++ d.name ++ "#" ++ toString di }
          let (_, cm', _) := d.body.foldl (fun (c, mm, si) st =>
            let (c1, mm1) := evalTypedStmt f (c.childHold ("s" ++ toString si)) mm st
            ({ c1 with holdPath := c.holdPath }, mm1, si + 1)) (ctx, cm, 0)
          (cm', di + 1)
        else (cm, di + 1)) (m, 0)).1) := rfl

private theorem evalDeclStep_eta (p : TypedDeclProg) (lay : SoaLayout) (m : Mem) :
    evalDeclStep p lay m = ((evalDeclStep p lay m).1, stateHash (evalDeclStep p lay m).1) := by
  rw [evalDeclStep_eq_finish 1024 p lay m]
  exact finishDeclStep_eta 1024 p _ lay _ _

private theorem foldl_declDyns_eq_gen (stepStmt : EvalCtx → Mem → TypedDynStmt → EvalCtx × Mem)
    (p : TypedDeclProg) (lay : SoaLayout) (types : List TypeDecl) (tick : Nat) :
    ∀ (ds : List TypedDynamicsDecl) (di : Nat) (cm0 : Mem),
      (ds.foldl (fun (cm, i) d =>
        if clockFiresAt p.env types lay cm tick (.clk d.clk) then
          let ctx : EvalCtx :=
            { prog := p, types := types, lay := lay, mPrev := cm,
              holdPath := "dyn:" ++ d.name ++ "#" ++ toString i }
          let (_, cm', _) := d.body.foldl (fun (c, mm, si) st =>
            let (c1, mm1) := stepStmt (c.childHold ("s" ++ toString si)) mm st
            ({ c1 with holdPath := c.holdPath }, mm1, si + 1)) (ctx, cm, 0)
          (cm', i + 1)
        else (cm, i + 1)) (cm0, di)).1 =
      (ds.foldl (fun (cm, i) d =>
        if clockFiresAt p.env types lay cm tick (.clk d.clk) then
          let ctx : EvalCtx :=
            { prog := p, types := types, lay := lay, mPrev := cm,
              holdPath := "dyn:" ++ d.name ++ "#" ++ toString i }
          ((d.body.foldl (fun (c, mm, si) st =>
            let (c1, mm1) := stepStmt (c.childHold ("s" ++ toString si)) mm st
            ({ c1 with holdPath := c.holdPath }, mm1, si + 1)) (ctx, cm, 0)).2.1, i + 1)
        else (cm, i + 1)) (cm0, di)).1 := by
  intro ds di cm0
  apply congrArg Prod.fst
  apply congrFun (congrFun (congrArg List.foldl ?_) (cm0, di)) ds
  funext ⟨cm, i⟩ d
  cases clockFiresAt p.env types lay cm tick (.clk d.clk) <;> rfl

private theorem foldl_declDyns_eq (p : TypedDeclProg) (lay : SoaLayout) (types : List TypeDecl) (tick : Nat)
    (ds : List TypedDynamicsDecl) (di : Nat) (cm0 : Mem) :
    (ds.foldl (fun (cm, i) d =>
      if clockFiresAt p.env types lay cm tick (.clk d.clk) then
        let ctx : EvalCtx :=
          { prog := p, types := types, lay := lay, mPrev := cm,
            holdPath := "dyn:" ++ d.name ++ "#" ++ toString i }
        let (_, cm', _) := d.body.foldl (fun (c, mm, si) st =>
          let (c1, mm1) := evalTypedStmt 1024 (c.childHold ("s" ++ toString si)) mm st
          ({ c1 with holdPath := c.holdPath }, mm1, si + 1)) (ctx, cm, 0)
        (cm', i + 1)
      else (cm, i + 1)) (cm0, di)).1 =
    execDeclDyns p types lay tick ds di cm0 :=
  foldl_declDyns_eq_gen (evalTypedStmt 1024) p lay types tick ds di cm0

private theorem lowerToParIR_types_eq (p : TypedDeclProg) (lay : SoaLayout) :
    (p.raw.items.filterMap fun | .typeDecl d => some d | _ => none) = (lowerToParIR p lay).types := by
  apply congrArg (fun fn => p.raw.items.filterMap fn)
  funext w
  cases w <;> rfl

/-- **Theorem (`lowerToParIR_sound`)**:
    For EVERY elaborated `TypedDeclProg` `p`, `SoaLayout` `lay`, and memory state `m`,
    executing one tick of `lowerToParIR p lay` via `evalParIR` is **BIT-IDENTICAL**
    to executing `evalDeclStep p lay m`! -/
theorem lowerToParIR_sound (p : TypedDeclProg) (lay : SoaLayout) (m : Mem) :
    evalParIR (lowerToParIR p lay) m = some (evalDeclStep p lay m) := by
  have hrf : (lowerToParIR p lay).refreshHolds = !lay.holdSlots.isEmpty := rfl
  have hadv : (lowerToParIR p lay).advanceTick = true := rfl
  have hprog : (lowerToParIR p lay).prog = p := rfl
  have hlay : (lowerToParIR p lay).layout = lay := rfl
  have hstmts : (lowerToParIR p lay).stmts =
      (p.dynamics.foldl (fun (acc, di) d => (lowerDynToParStmt p lay d di :: acc, di + 1)) ([], 0)).1.reverse := rfl
  rw [evalParIR_eq_finish 1024 (lowerToParIR p lay) m hrf hadv,
      evalDeclStep_eq_finish 1024 p lay m,
      hprog, hlay, hstmts]
  rw [foldl_lowerDyn_sound p lay ((tickLens.read m).map BitVec.toNat |>.getD 0) p.dynamics 0 m m,
      foldl_declDyns_eq p lay _ ((tickLens.read m).map BitVec.toNat |>.getD 0) p.dynamics 0 m,
      lowerToParIR_types_eq p lay]

/-- **Theorem (`lowerToParIR_steps_sound`)**:
    Multi-tick induction: across ANY tick horizon `T : Nat`, `evalParIRSteps (lowerToParIR p lay) m T`
    is bit-identical to iterating `evalDeclStep` `T` times! -/
theorem lowerToParIR_steps_sound (p : TypedDeclProg) (lay : SoaLayout) :
    ∀ (T : Nat) (m : Mem),
      evalParIRSteps (lowerToParIR p lay) m T =
      some ((List.range T).foldl (fun (cm, _) _ => evalDeclStep p lay cm) (m, stateHash m)) := by
  intro T
  induction T with
  | zero => intro m; rfl
  | succ k ih =>
      intro m
      simp only [evalParIRSteps, lowerToParIR_sound]
      rw [ih (evalDeclStep p lay m).1]
      have hrange : List.range (k + 1) = 0 :: (List.range k).map (· + 1) := by
        rw [List.range_succ_eq_map]
      rw [hrange, List.foldl_cons, List.foldl_map]
      rw [← evalDeclStep_eta p lay m]

end WrelaIR
