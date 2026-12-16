/- Phase 39 / 39.5 / 42 Frontier Semantic Closure (`WrelaVerify.FrontierClosure`).

   Part 1 — Extended S4 Producer Noninterference on live `TypedDeclProg` worlds
   (`EmbodiedWorld.Wrela` and `FrontierWorld.Wrela`):
   Extends `ProducerNoninterference` cleanly to cover `sdf_luma8`, `sdf_raymarch`,
   pure SDF shape calls, `vec3` field reads (`pos[a]`, `vel[a]`), and `.fieldGet`
   projections (`(pos[a]).x`), eliminating the open packet-delivery equality premise
   directly on our flagship worlds and composing with `History.policy` /
   `History.private_commits` via `History.Sufficient.trans`.

   Part 2 — Emitted 64-Cell 4×4×4 Morton & 3-Clock `DeltaFlux` Chart Refinement
   (`VERIFICATION_BACKLOG.md:74`):
   - Proves exact bit-level refinement of the emitted `std/delta_flux.Wrela`
     4×4×4 Morton indexing (`axis`, `spread`, `morton`, `adjacent`, `at_face`,
     `incoming`) against 3D grid neighbors and `DeltaFlux.gather` across all
     64 × 6 = 384 cell-face pairs.
   - Proves exact 2-pass emitted `scatter -> propagate` dispatch refinement and
     exhibits a counterexample when `propagate` runs before `scatter`.
   - Proves the 3-clock (`@16` Grove -> `@4` Hall with dynamic `hold(opening)`
     shutter -> `@1` Study with `hold(hall_light)` + live lamp) multi-tier
     chart refinement against complete full-chart recomputation at every tick
     via `History.prefixes`, proves cross-clock `hold` stability and signed
     32-bit safety, and proves sharp `stale_shutter_counterexample` and
     `wrong_dispatch_order_counterexample` negative controls.

   ZERO forbidden TCB tokens; strictly within `{propext, Quot.sound, Classical.choice}`. -/
import WrelaVerify.ProducerNoninterference
import WrelaVerify.DynamicDeltaFlux

namespace WrelaVerify.FrontierClosure
open WrelaCore WrelaLang WrelaVerify.FieldEffects WrelaVerify.Projection
open WrelaVerify.History WrelaVerify.DeltaFlux WrelaVerify.DynamicDeltaFlux

/-! ## Part 1: Extended S4 Producer Noninterference for `EmbodiedWorld` & `FrontierWorld` -/

/-- Extended producer-call purity predicate: allows `sdf_luma8` (pure shape
    ray-luma intrinsic evaluated inside `evalOrdinaryCall`) while still
    rejecting memory/table/hold side effects (`$held_at`, `sheaf_h1`, `ht_put`,
    `ht_get`, and handling `sdf_raymarch` separately). -/
def ordinaryProd (fn : String) : Bool :=
  fn != "$held_at" && fn != "sheaf_h1" && fn != "ht_put" && fn != "ht_get" && fn != "sdf_raymarch"

private theorem ordinaryProd_call (ev : ExprEvaluator) (ctx : EvalCtx) (m : Mem) (ty : DeclTy)
    (fn : String) (args : List TypedExpr) (h : ordinaryProd fn = true) :
    evalCall ev ctx m ty fn args = evalOrdinaryCall ev ctx m ty fn args := by
  simp only [ordinaryProd, Bool.and_eq_true, bne_iff_ne] at h
  obtain ⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩ := h
  simp [evalCall, h1, h2, h3, h4, h5]

/-- Lane-local read access permitting both leaf types (`i32`, `fix16`, `fiber8`,
    `leech24`, ...) and `vec3` fields whose `.x`, `.y`, `.z` component columns
    at lane `l` all lie in view `v`. -/
def localReadAccess (v : View) (lay : SoaLayout) (l : Lane) (name : String)
    (ty : DeclTy) (x : String) : Bool :=
  match ty with
  | .vec3 inner =>
    localAccess v lay l (name ++ ".x") inner x &&
    localAccess v lay l (name ++ ".y") inner x &&
    localAccess v lay l (name ++ ".z") inner x
  | _ => localAccess v lay l name ty x

private theorem localReadAccess_read {v : View} {ctx : EvalCtx} {a b : Mem} {l : Lane}
    (h : Agrees v a b) (bound : BoundAt ctx l) {name : String} {ty : DeclTy} {x : String}
    (ok : localReadAccess v ctx.lay l name ty x = true) :
    ∃ i : Nat, ctx.findLocal x = some (.intV i) ∧
      readSoaVal 16 ctx.types ctx.lay a name ty i =
      readSoaVal 16 ctx.types ctx.lay b name ty i := by
  cases ty with
  | vec3 inner =>
    simp only [localReadAccess, Bool.and_eq_true] at ok
    obtain ⟨⟨hx, hy⟩, hz⟩ := ok
    obtain ⟨ix, hfx, htx, hcx⟩ := access_sound bound hx
    obtain ⟨iy, hfy, hty, hcy⟩ := access_sound bound hy
    obtain ⟨iz, hfz, htz, hcz⟩ := access_sound bound hz
    have hxy : ix = iy := by
      have h1 := Option.some.inj (hfx.symm.trans hfy)
      exact Int.ofNat.inj (DeclVal.intV.inj h1)
    have hxz : ix = iz := by
      have h1 := Option.some.inj (hfx.symm.trans hfz)
      exact Int.ofNat.inj (DeclVal.intV.inj h1)
    subst hxy; subst hxz
    refine ⟨ix, hfx, ?_⟩
    have rx := h.read hcx ctx.types inner htx 14
    have ry := h.read hcy ctx.types inner hty 14
    have rz := h.read hcz ctx.types inner htz 14
    change DeclVal.vec3V
        (readSoaVal 15 ctx.types ctx.lay a (name ++ ".x") inner ix).asInt
        (readSoaVal 15 ctx.types ctx.lay a (name ++ ".y") inner ix).asInt
        (readSoaVal 15 ctx.types ctx.lay a (name ++ ".z") inner ix).asInt =
      DeclVal.vec3V
        (readSoaVal 15 ctx.types ctx.lay b (name ++ ".x") inner ix).asInt
        (readSoaVal 15 ctx.types ctx.lay b (name ++ ".y") inner ix).asInt
        (readSoaVal 15 ctx.types ctx.lay b (name ++ ".z") inner ix).asInt
    rw [rx, ry, rz]
  | i8 | i16 | i32 | i64 | u8 | u16 | u32 | u64 | sat8 | sat16 | sat32 | sat64
  | fix16 | q15 | q12 | bam16 | bool | hv4k | leech24 | htable8 | fiber8 _ | idx _ | named _ =>
    obtain ⟨i, hfi, hti, hci⟩ := access_sound bound ok
    exact ⟨i, hfi, h.read hci ctx.types _ hti 15⟩

/-- Extended producer expression checker supporting `vec3` field reads, `.fieldGet`,
    `sdf_luma8`, `sdf_raymarch`, pure shape SDF calls, and `step` calls. -/
def checkProdExpr (v : View) (p : TypedDeclProg) (lay : SoaLayout) :
    Nat → Lane → TypedExpr → Bool
  | 0, _, _ => false
  | k + 1, l, e =>
    match e with
    | .lit .. | .var .. | .boolLit .. | .strLit .. => true
    | .indexGet _ ty _ _ name _ (.var _ _ _ _ x) =>
      k > 0 && localReadAccess v lay l ("field." ++ name) ty x
    | .entityField _ ty _ _ en _ (.var _ _ _ _ x) fld =>
      k > 0 && localReadAccess v lay l ("entity." ++ en ++ "." ++ fld) ty x
    | .fieldGet _ _ _ _ base _ => checkProdExpr v p lay k l base
    | .unop _ _ _ _ op a =>
      match op with
      | .neg | .not | .bitNot => checkProdExpr v p lay k l a
      | .prev | .hold => false
    | .binop _ _ _ _ _ a b => checkProdExpr v p lay k l a && checkProdExpr v p lay k l b
    | .letE _ _ _ _ x a b => FreshAt x l && checkProdExpr v p lay k l a && checkProdExpr v p lay k l b
    | .ifE _ _ _ _ a b c | .vec3Lit _ _ _ _ a b c =>
      checkProdExpr v p lay k l a && checkProdExpr v p lay k l b && checkProdExpr v p lay k l c
    | .foldE _ _ _ _ x dom acc init body =>
      (lay.pools.find? (fun pd => pd.poolName == dom)).isNone &&
        FreshAt x l && FreshAt acc l &&
        checkProdExpr v p lay k l init && checkProdExpr v p lay k l body
    | .call _ _ _ _ fn args =>
      if fn == "sdf_raymarch" then
        match args with
        | [.var .., origE, dirE, stepsE] =>
          checkProdExpr v p lay k l origE &&
          checkProdExpr v p lay k l dirE &&
          checkProdExpr v p lay k l stepsE
        | _ => false
      else
        ordinaryProd fn && args.all (checkProdExpr v p lay k l) &&
          match p.steps.find? (fun st => st.name == fn) with
          | none => true
          | some st => checkProdExpr v p lay k none st.body
    | _ => false

private theorem same_prod_args (ev : ExprEvaluator) (ctx : EvalCtx) (prior a b : Mem)
    (es : List TypedExpr)
    (h : ∀ e ∈ es, ∀ i : Nat,
       SameValue ev (ctx.childHold ("arg" ++ toString i)) prior a b e) :
    ∃ vs i, evalArgs ev ctx a es = (vs, a, i) ∧
      evalArgs ev {ctx with mPrev := prior} b es = (vs, b, i) := by
  let step := fun (c : EvalCtx) (acc : List DeclVal × Mem × Nat) (e : TypedExpr) =>
    let next := ev (c.childHold ("arg" ++ toString acc.2.2)) acc.2.1 e
    (next.1 :: acc.1, next.2, acc.2.2 + 1)
  have aux (vals : List DeclVal) (i : Nat) :
      ∃ vs j, es.foldl (step ctx) (vals, a, i) = (vs, a, j) ∧
        es.foldl (step {ctx with mPrev := prior}) (vals, b, i) = (vs, b, j) := by
    induction es generalizing vals i with
    | nil => exact ⟨_, _, rfl, rfl⟩
    | cons e es ih =>
      obtain ⟨val, ea, eb⟩ := h e (by simp) i
      have first : step ctx (vals, a, i) e = (val :: vals, a, i + 1) := by
        simp only [step, ea]
      have second : step {ctx with mPrev := prior} (vals, b, i) e = (val :: vals, b, i + 1) := by
        change ev ({ctx with mPrev := prior}.childHold ("arg" ++ toString i)) b e = _ at eb
        simp only [step, eb]
      rw [List.foldl_cons, List.foldl_cons, first, second]
      exact ih (fun x hx => h x (List.mem_cons_of_mem e hx)) _ _
  exact aux [] 0

private theorem prod_fold_same (ev : ExprEvaluator) (ctx : EvalCtx) (prior a b : Mem)
    (x acc : String) (body : TypedExpr) (xs : List Nat) (init : DeclVal) (card : Nat)
    (each : ∀ i ∈ xs, ∀ v, SameValue ev
      {((ctx.childHold "b").pushLocal x (.intV i)).pushLocal acc v with
        loopFlatIdx := ctx.loopFlatIdx * card + i} prior a b body) :
    let step := fun (c : EvalCtx) (st : DeclVal × Mem) (i : Nat) =>
      ev {((c.childHold "b").pushLocal x (.intV i)).pushLocal acc st.1 with
        loopFlatIdx := c.loopFlatIdx * card + i} st.2 body
    ∃ val, xs.foldl (step ctx) (init, a) = (val, a) ∧
      xs.foldl (step {ctx with mPrev := prior}) (init, b) = (val, b) := by
  induction xs generalizing init with
  | nil => exact ⟨init, rfl, rfl⟩
  | cons i xs ih =>
    obtain ⟨val, ea, eb⟩ := each i List.mem_cons_self init
    simp only [List.foldl_cons]
    have h1 : ev {((ctx.childHold "b").pushLocal x (.intV i)).pushLocal acc init with
        loopFlatIdx := ctx.loopFlatIdx * card + i} a body = (val, a) := ea
    have h2 : ev {((({ctx with mPrev := prior}).childHold "b").pushLocal x (.intV i)).pushLocal acc init with
        loopFlatIdx := ctx.loopFlatIdx * card + i} b body = (val, b) := eb
    rw [h1, h2]
    exact ih val (fun j hj => each j (List.mem_cons_of_mem i hj))

theorem checkProdExpr_sound (v : View) (k fuel : Nat) (ctx : EvalCtx) (prior a b : Mem)
    (l : Lane) (e : TypedExpr) (depth : k ≤ fuel) (h : Agrees v a b)
    (live : ctx.inPrev = false) (bound : BoundAt ctx l)
    (ok : checkProdExpr v ctx.prog ctx.lay k l e = true) :
    SameValue (evalTypedExpr fuel) ctx prior a b e := by
  induction k generalizing fuel ctx l e with
  | zero => cases ok
  | succ k ih =>
    cases fuel with
    | zero => omega
    | succ f =>
      cases e with
      | lit _ ty _ _ n => exact ⟨_, rfl, rfl⟩
      | boolLit _ _ _ _ => exact ⟨_, rfl, rfl⟩
      | strLit _ _ _ _ => exact ⟨_, rfl, rfl⟩
      | var _ ty _ _ x =>
        unfold SameValue
        simp only [evalTypedExpr, EvalCtx.findLocal]
        repeat' first | exact ⟨_, rfl, rfl⟩ | split
      | indexGet _ ty _ _ name dom idx =>
        cases idx with
        | var _ ity _ _ x =>
          simp only [checkProdExpr, Bool.and_eq_true, decide_eq_true_eq] at ok
          obtain ⟨hkPos, hacc⟩ := ok
          obtain ⟨i, hfi, hread⟩ := localReadAccess_read h bound hacc
          cases f with
          | zero => omega
          | succ f' =>
            unfold SameValue
            simp only [evalTypedExpr, EvalCtx.childHold, EvalCtx.findLocal, live,
              Bool.false_eq_true, ite_false] at hfi ⊢
            simp only [hfi, DeclVal.asInt, Int.natAbs_natCast, readIndexed, hread]
            exact ⟨_, rfl, rfl⟩
        | _ => cases ok
      | entityField _ ty _ _ en dom idx fld =>
        cases idx with
        | var _ ity _ _ x =>
          simp only [checkProdExpr, Bool.and_eq_true, decide_eq_true_eq] at ok
          obtain ⟨hkPos, hacc⟩ := ok
          obtain ⟨i, hfi, hread⟩ := localReadAccess_read h bound hacc
          cases f with
          | zero => omega
          | succ f' =>
            unfold SameValue
            simp only [evalTypedExpr, EvalCtx.childHold, EvalCtx.findLocal, live,
              Bool.false_eq_true, ite_false] at hfi ⊢
            simp only [hfi, DeclVal.asInt, Int.natAbs_natCast, readIndexed, hread]
            exact ⟨_, rfl, rfl⟩
        | _ => cases ok
      | fieldGet _ ty _ _ base fld =>
        obtain ⟨vb, ea, eb⟩ := ih f (ctx.childHold "i") l base (by omega) live (bound.child _) ok
        unfold SameValue
        simp only [EvalCtx.childHold] at ea eb
        simp only [evalTypedExpr, EvalCtx.childHold, ea, eb]
        exact ⟨_, rfl, rfl⟩
      | unop _ ty _ _ op u =>
        cases op with
        | prev | hold => cases ok
        | neg | not | bitNot =>
          obtain ⟨vu, ea, eb⟩ := ih f (ctx.childHold "a") l u (by omega) live (bound.child _) ok
          unfold SameValue
          simp only [EvalCtx.childHold] at ea eb
          simp only [evalTypedExpr, EvalCtx.childHold, ea, eb]
          first | exact ⟨_, rfl, rfl⟩ | (split <;> exact ⟨_, rfl, rfl⟩)
      | binop _ ty _ _ op lhs rhs =>
        obtain ⟨hl, hr⟩ := Bool.and_eq_true_iff.mp ok
        obtain ⟨vl, ela, elb⟩ := ih f (ctx.childHold "l") l lhs (by omega) live (bound.child _) hl
        obtain ⟨vr, era, erb⟩ := ih f (ctx.childHold "r") l rhs (by omega) live (bound.child _) hr
        unfold SameValue
        simp only [EvalCtx.childHold] at ela elb era erb
        simp only [evalTypedExpr, EvalCtx.childHold, ela, elb, era, erb]
        exact ⟨_, rfl, rfl⟩
      | letE _ _ _ _ x ve be =>
        simp only [checkProdExpr, Bool.and_eq_true] at ok
        obtain ⟨⟨hfr, hv⟩, hb⟩ := ok
        obtain ⟨vv, eva, evb⟩ := ih f (ctx.childHold "v") l ve (by omega) live (bound.child _) hv
        obtain ⟨vb, eba, ebb⟩ := ih f ((ctx.childHold "b").pushLocal x vv) l be (by omega)
          live ((bound.child _).push x vv hfr) hb
        refine ⟨vb, ?_, ?_⟩
        · rw [evalTypedExpr]; simp only [eva, eba]
        · rw [evalTypedExpr]; simp only [EvalCtx.childHold, EvalCtx.pushLocal] at evb ebb ⊢; simp only [evb, ebb]
      | ifE _ _ _ _ ce te fe =>
        simp only [checkProdExpr, Bool.and_eq_true] at ok
        obtain ⟨⟨hc, ht⟩, hf⟩ := ok
        obtain ⟨vc, eca, ecb⟩ := ih f (ctx.childHold "c") l ce (by omega) live (bound.child _) hc
        obtain ⟨vt, eta, etb⟩ := ih f (ctx.childHold "t") l te (by omega) live (bound.child _) ht
        obtain ⟨vf, efa, efb⟩ := ih f (ctx.childHold "e") l fe (by omega) live (bound.child _) hf
        unfold SameValue
        simp only [EvalCtx.childHold] at eca ecb eta etb efa efb
        simp only [evalTypedExpr, EvalCtx.childHold, eca, ecb, eta, etb, efa, efb]
        cases vc.asBool <;> simp only [Bool.false_eq_true, ite_false, ite_true] <;>
          exact ⟨_, rfl, rfl⟩
      | vec3Lit _ _ _ _ xe ye ze =>
        simp only [checkProdExpr, Bool.and_eq_true] at ok
        obtain ⟨⟨hx, hy⟩, hz⟩ := ok
        obtain ⟨vx, exa, exb⟩ := ih f (ctx.childHold "x") l xe (by omega) live (bound.child _) hx
        obtain ⟨vy, eya, eyb⟩ := ih f (ctx.childHold "y") l ye (by omega) live (bound.child _) hy
        obtain ⟨vz, eza, ezb⟩ := ih f (ctx.childHold "z") l ze (by omega) live (bound.child _) hz
        unfold SameValue
        simp only [EvalCtx.childHold] at exa exb eya eyb eza ezb
        simp only [evalTypedExpr, EvalCtx.childHold, exa, exb, eya, eyb, eza, ezb]
        exact ⟨_, rfl, rfl⟩
      | foldE _ _ _ _ x dom acc initE bodyE =>
        simp only [checkProdExpr, Bool.and_eq_true] at ok
        obtain ⟨⟨⟨⟨hpool, hfx⟩, hfa⟩, hinit⟩, hbody⟩ := ok
        have noPool := Option.isNone_iff_eq_none.mp hpool
        obtain ⟨vi, eia, eib⟩ := ih f (ctx.childHold "i") l initE (by omega) live (bound.child _) hinit
        let c := max 1 ((domainCardOf ctx.prog.env dom).getD 1)
        let xs := List.range ((domainCardOf ctx.prog.env dom).getD 0)
        have heach : ∀ i ∈ xs, ∀ val,
            SameValue (evalTypedExpr f)
              {((ctx.childHold "b").pushLocal x (.intV i)).pushLocal acc val with
                loopFlatIdx := ctx.loopFlatIdx * c + i}
              prior a b bodyE := by
          intro i _ val
          have hbd : BoundAt {((ctx.childHold "b").pushLocal x (.intV i)).pushLocal acc val with
              loopFlatIdx := ctx.loopFlatIdx * c + i} l := by
            have pushed := ((bound.child "b").push x (.intV i) hfx).push acc val hfa
            cases l <;> exact pushed
          exact ih f _ l bodyE (by omega) live hbd hbody
        change evalTypedExpr f ({ctx with mPrev := prior}.childHold "i") b initE = _ at eib
        unfold SameValue
        simp only [evalTypedExpr, eia, eib, noPool]
        exact prod_fold_same (evalTypedExpr f) ctx prior a b x acc bodyE xs vi c heach
      | call _ ty _ _ fn args =>
        simp only [checkProdExpr] at ok
        by_cases hray : (fn == "sdf_raymarch") = true
        · simp only [hray, ↓reduceIte] at ok
          have hfnEq : fn = "sdf_raymarch" := beq_iff_eq.mp hray
          subst hfnEq
          split at ok <;> try contradiction
          rename_i _ _ _ _ sNm origE dirE stepsE
          simp only [Bool.and_eq_true] at ok
          obtain ⟨⟨ho, hd⟩, hs⟩ := ok
          obtain ⟨vo, eoa, eob⟩ := ih f (ctx.childHold "arg1") l origE (by omega) live (bound.child _) ho
          obtain ⟨vd, eda, edb⟩ := ih f (ctx.childHold "arg2") l dirE (by omega) live (bound.child _) hd
          obtain ⟨vs, esa, esb⟩ := ih f (ctx.childHold "arg3") l stepsE (by omega) live (bound.child _) hs
          unfold SameValue
          simp only [EvalCtx.childHold] at eoa eob eda edb esa esb
          simp only [evalTypedExpr, evalCall, EvalCtx.childHold, beq_self_eq_true, ↓reduceIte,
            eoa, eob, eda, edb, esa, esb]
          exact ⟨_, rfl, rfl⟩
        · simp only [hray, Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true] at ok
          obtain ⟨⟨hord, hargs⟩, hstep⟩ := ok
          obtain ⟨vs, idx, eaa, eab⟩ := same_prod_args (evalTypedExpr f) ctx prior a b args
            (fun arg hmem i => ih f (ctx.childHold ("arg" ++ toString i)) l arg (by omega)
              live (bound.child _) (List.all_eq_true.mp hargs arg hmem))
          have hcalA := ordinaryProd_call (evalTypedExpr f) ctx a ty fn args hord
          have hcalB := ordinaryProd_call (evalTypedExpr f) {ctx with mPrev := prior} b ty fn args hord
          cases hintr : evalIntrinsic ctx.prog ty fn args vs.reverse with
          | some val =>
            refine ⟨val, ?_, ?_⟩
            · rw [evalTypedExpr, hcalA]; simp only [evalOrdinaryCall, eaa, hintr]
            · rw [evalTypedExpr, hcalB]; simp only [evalOrdinaryCall, eab, hintr]
          | none =>
            cases hst : ctx.prog.steps.find? (fun st => st.name == fn) with
            | none =>
              refine ⟨evalShapeOrVariant ctx ty fn vs.reverse, ?_, ?_⟩
              · rw [evalTypedExpr, hcalA]; simp only [evalOrdinaryCall, eaa, hintr, hst]
              · rw [evalTypedExpr, hcalB]; simp only [evalOrdinaryCall, eab, hintr, hst]; rfl
            | some st =>
              simp only [hst] at hstep
              obtain ⟨vret, era, erb⟩ := ih f {ctx with locals := List.zip (st.params.map Prod.fst) vs.reverse}
                none st.body (by omega) live trivial hstep
              refine ⟨vret, ?_, ?_⟩
              · rw [evalTypedExpr, hcalA]; simp only [evalOrdinaryCall, eaa, hintr, hst, era]
              · rw [evalTypedExpr, hcalB]; simp only [evalOrdinaryCall, eab, hintr, hst, erb]
      | _ => cases ok

/-- Extended producer statement checker (mirrors `checkOp` with `checkProdExpr`). -/
def checkProdOp (v : View) (p : TypedDeclProg) (lay : SoaLayout) (l : Lane) :
    TypedDynStmt → Bool
  | .letS _ _ _ x e => FreshAt x l && checkProdExpr v p lay 64 l e
  | .store _ _ _ f x ty e => checkProdExpr v p lay 64 l e && localAccess v lay l ("field." ++ f) ty x
  | .shear _ _ _ tgt ty _ e =>
    checkProdExpr v p lay 64 l e &&
    match tgt with
    | .fieldT f x => localAccess v lay l ("field." ++ f) ty x
    | .entityT en x f => localAccess v lay l ("entity." ++ en ++ "." ++ f) ty x
    | _ => false
  | _ => false

private theorem checkProdOp_sound (v : View) (fuel : Nat) (ctx : EvalCtx) (prior a b : Mem)
    (l : Lane) (s : TypedDynStmt) (depth : 65 ≤ fuel) (h : Agrees v a b)
    (live : ctx.inPrev = false) (bound : BoundAt ctx l)
    (ok : checkProdOp v ctx.prog ctx.lay l s = true) :
    Moves v ctx l prior (evalTypedStmt fuel ctx a s)
      (evalTypedStmt fuel {ctx with mPrev := prior} b s) := by
  cases fuel with
  | zero => omega
  | succ k =>
    have rhs (e : TypedExpr) (he : checkProdExpr v ctx.prog ctx.lay 64 l e = true) :=
      checkProdExpr_sound v 64 k (ctx.childHold "rhs") prior a b l e (by omega) h
        live (bound.child _) he
    cases s with
    | letS _ _ _ x e =>
      obtain ⟨hx, he⟩ := Bool.and_eq_true_iff.mp ok
      obtain ⟨val, ea, eb⟩ := rhs e he
      simp only [EvalCtx.childHold] at ea eb
      simp only [evalTypedStmt, EvalCtx.childHold, ea, eb]
      exact ⟨rfl, rfl, live, bound.push x val hx, rfl, h⟩
    | store _ _ _ f x ty e =>
      obtain ⟨he, ha⟩ := Bool.and_eq_true_iff.mp ok
      obtain ⟨val, ea, eb⟩ := rhs e he
      obtain ⟨i, hi, ht, hc⟩ := access_sound bound ha
      have hiB : ({ctx with mPrev := prior}).findLocal x = some (.intV i) := hi
      simp only [EvalCtx.childHold] at ea eb
      simp only [evalTypedStmt, EvalCtx.childHold, ea, eb, hi, hiB, Option.getD_some,
        DeclVal.asInt, Int.natAbs_natCast]
      exact ⟨rfl, rfl, live, bound, rfl, h.write hc ctx.types ty ht 15 val⟩
    | shear _ _ _ tgt ty op e =>
      obtain ⟨he, hacc⟩ := Bool.and_eq_true_iff.mp ok
      obtain ⟨val, ea, eb⟩ := rhs e he
      cases tgt with
      | fieldT f x =>
        obtain ⟨i, hi, ht, hc⟩ := access_sound bound hacc
        have hiB : ({ctx with mPrev := prior}).findLocal x = some (.intV i) := hi
        have hcur := h.read hc ctx.types ty ht 15
        simp only [EvalCtx.childHold] at ea eb
        simp only [evalTypedStmt, EvalCtx.childHold, ea, eb, hi, hiB, Option.getD_some,
          DeclVal.asInt, Int.natAbs_natCast, hcur]
        exact ⟨rfl, rfl, live, bound, rfl, h.write hc ctx.types ty ht 15 _⟩
      | entityT en x f =>
        obtain ⟨i, hi, ht, hc⟩ := access_sound bound hacc
        have hiB : ({ctx with mPrev := prior}).findLocal x = some (.intV i) := hi
        have hcur := h.read hc ctx.types ty ht 15
        simp only [EvalCtx.childHold] at ea eb
        simp only [evalTypedStmt, EvalCtx.childHold, ea, eb, hi, hiB, Option.getD_some,
          DeclVal.asInt, Int.natAbs_natCast, hcur]
        exact ⟨rfl, rfl, live, bound, rfl, h.write hc ctx.types ty ht 15 _⟩
      | _ => cases hacc
    | _ => cases ok

private theorem prodBody_agrees (v : View) (fuel : Nat) (ctx : EvalCtx) (prior a b : Mem)
    (l : Lane) (body : List TypedDynStmt) (i : Nat) (depth : 65 ≤ fuel)
    (h : Agrees v a b) (live : ctx.inPrev = false) (bound : BoundAt ctx l)
    (ok : body.all (checkProdOp v ctx.prog ctx.lay l) = true) :
    Agrees v (runBody fuel ctx a i body) (runBody fuel {ctx with mPrev := prior} b i body) := by
  induction body generalizing ctx a b i with
  | nil => exact h
  | cons s ss ih =>
    obtain ⟨hs, rest⟩ := Bool.and_eq_true_iff.mp ok
    let sub := ctx.childHold ("s" ++ toString i)
    have mv := checkProdOp_sound v fuel sub prior a b l s depth h live (bound.child _) hs
    let ra := evalTypedStmt fuel sub a s
    let rb := evalTypedStmt fuel {sub with mPrev := prior} b s
    have eqSub : ({ctx with mPrev := prior}).childHold ("s" ++ toString i) =
        {sub with mPrev := prior} := rfl
    simp only [runBody, List.foldl_cons, eqSub]
    change Agrees v (runBody fuel {ra.1 with holdPath := ctx.holdPath} ra.2 (i + 1) ss)
      (runBody fuel {rb.1 with holdPath := ctx.holdPath} rb.2 (i + 1) ss)
    have hrb : {rb.1 with holdPath := ctx.holdPath} =
        {{ra.1 with holdPath := ctx.holdPath} with mPrev := prior} := by
      simp only [rb, ra, mv.right]
    rw [hrb]
    have hnext : ss.all (checkProdOp v ({ra.1 with holdPath := ctx.holdPath}).prog
        ({ra.1 with holdPath := ctx.holdPath}).lay l) = true := by
      change ss.all (checkProdOp v ra.1.prog ra.1.lay l) = true
      rw [mv.prog, mv.lay]
      exact rest
    have hbd : BoundAt {ra.1 with holdPath := ctx.holdPath} l := by
      have hh := mv.bound
      cases l <;> exact hh
    exact ih {ra.1 with holdPath := ctx.holdPath} ra.2 rb.2 (i + 1) mv.frame mv.live hbd hnext

private theorem write_apart_leaf (v w : View) (sep : apartViews w v = true)
    (lay : SoaLayout) (name : String) (i : Nat) (hit : cell w lay name i = true)
    (types : List TypeDecl) (ty : DeclTy) (ht : leaf ty = true) (m : Mem) (val : DeclVal) :
    Agrees v (writeSoaVal 16 types lay m name ty i val) m := by
  obtain ⟨d, hd, mem, _⟩ := cell_sound hit
  have eq : writeSoaVal 16 types lay m name ty i val =
      (match lay.findCol name with
       | none => m
       | some c => (m.writeSpan (c.elemSpan i) (encodeLeafVal ty val)).getD m) := by
    cases ty <;> first | rfl | cases ht
  simp only [eq, hd]
  refine ⟨SameSize.write _ _ _, ?_⟩
  intro t mt
  have disj := List.all_eq_true.mp (List.all_eq_true.mp sep _ mem) t mt
  cases h : m.writeSpan (d.elemSpan i) (encodeLeafVal ty val) with
  | none => rfl
  | some out => exact readSpan_writeSpan_disjoint h disj

private theorem prodOp_apart (v w : View) (sep : apartViews w v = true)
    (fuel : Nat) (ctx : EvalCtx) (m : Mem) (l : Lane)
    (s : TypedDynStmt) (depth : 65 ≤ fuel)
    (live : ctx.inPrev = false) (bound : BoundAt ctx l)
    (ok : checkProdOp w ctx.prog ctx.lay l s = true) :
    Agrees v (evalTypedStmt fuel ctx m s).2 m := by
  cases fuel with
  | zero => omega
  | succ k =>
    have rhs (e : TypedExpr) (he : checkProdExpr w ctx.prog ctx.lay 64 l e = true) :=
      checkProdExpr_sound w 64 k (ctx.childHold "rhs") m m m l e (by omega) (.refl _ _)
        live (bound.child _) he
    cases s with
    | letS _ _ _ x e =>
      obtain ⟨_, he⟩ := Bool.and_eq_true_iff.mp ok
      obtain ⟨_, ea, _⟩ := rhs e he
      simp only [evalTypedStmt, ea]
      exact .refl _ _
    | store _ _ _ f x ty e =>
      obtain ⟨he, ha⟩ := Bool.and_eq_true_iff.mp ok
      obtain ⟨_, ea, _⟩ := rhs e he
      obtain ⟨i, hi, ht, hc⟩ := access_sound bound ha
      simp only [evalTypedStmt, ea, hi, Option.getD_some, DeclVal.asInt, Int.natAbs_natCast]
      exact write_apart_leaf _ _ sep _ _ _ hc _ _ ht _ _
    | shear _ _ _ tgt ty op e =>
      obtain ⟨he, ha⟩ := Bool.and_eq_true_iff.mp ok
      obtain ⟨_, ea, _⟩ := rhs e he
      cases tgt with
      | fieldT f x =>
        obtain ⟨i, hi, ht, hc⟩ := access_sound bound ha
        simp only [evalTypedStmt, ea, hi, Option.getD_some, DeclVal.asInt, Int.natAbs_natCast]
        exact write_apart_leaf _ _ sep _ _ _ hc _ _ ht _ _
      | entityT en x f =>
        obtain ⟨i, hi, ht, hc⟩ := access_sound bound ha
        simp only [evalTypedStmt, ea, hi, Option.getD_some, DeclVal.asInt, Int.natAbs_natCast]
        exact write_apart_leaf _ _ sep _ _ _ hc _ _ ht _ _
      | _ => cases ha
    | _ => cases ok

private theorem prodBody_apart (v w : View) (sep : apartViews w v = true)
    (fuel : Nat) (ctx : EvalCtx) (m : Mem) (l : Lane) (body : List TypedDynStmt)
    (i : Nat) (depth : 65 ≤ fuel) (live : ctx.inPrev = false) (bound : BoundAt ctx l)
    (ok : body.all (checkProdOp w ctx.prog ctx.lay l) = true) :
    Agrees v (runBody fuel ctx m i body) m := by
  induction body generalizing ctx m i with
  | nil => exact .refl _ _
  | cons s ss ih =>
    obtain ⟨hs, rest⟩ := Bool.and_eq_true_iff.mp ok
    let sub := ctx.childHold ("s" ++ toString i)
    have mv := checkProdOp_sound w fuel sub m m m l s depth (.refl _ _) live (bound.child _) hs
    have frame := prodOp_apart v w sep fuel sub m l s depth live (bound.child _) hs
    let r := evalTypedStmt fuel sub m s
    let next := {r.1 with holdPath := ctx.holdPath}
    have valid : BoundAt next l := by
      have hh : BoundAt r.1 l := mv.bound
      cases l <;> exact hh
    have more : ss.all (checkProdOp w next.prog next.lay l) = true := by
      change ss.all (checkProdOp w r.1.prog r.1.lay l) = true
      rw [mv.prog, mv.lay]
      exact rest
    exact (ih next r.2 (i + 1) mv.live valid more).trans frame

/-- Extended owner-isolated producer loop checker covering `optics` and `deliver`
    in `EmbodiedWorld.Wrela` and `FrontierWorld.Wrela`. -/
def checkFrontierProdLoop (v : View) (otherView : Nat → View) (p : TypedDeclProg)
    (lay : SoaLayout) (owner : Nat) : TypedDynStmt → Bool
  | .forEach _ _ _ x dom body =>
    !body.isEmpty &&
    (lay.pools.find? (·.poolName == dom)).isNone &&
    decide (owner < extent p lay dom) &&
    (List.range (extent p lay dom)).all fun j =>
      if j == owner then
        body.all (checkProdOp v p lay (some (x, j)))
      else
        apartViews (otherView j) v &&
        body.all (checkProdOp (otherView j) p lay (some (x, j)))
  | _ => false

theorem frontierProdLoop_sound (v : View) (otherView : Nat → View) (owner : Nat)
    (ctx : EvalCtx) (prior a b : Mem) (s : TypedDynStmt)
    (live : ctx.inPrev = false)
    (ok : checkFrontierProdLoop v otherView ctx.prog ctx.lay owner s = true)
    (h : Agrees v a b) :
    Agrees v (evalTypedStmt 1024 ctx a s).2
      (evalTypedStmt 1024 {ctx with mPrev := prior} b s).2 := by
  cases s with
  | forEach _ _ scope x dom body =>
    simp only [checkFrontierProdLoop, Bool.and_eq_true, decide_eq_true_eq] at ok
    obtain ⟨⟨⟨_, pool⟩, _⟩, lanes⟩ := ok
    have noPool := Option.isNone_iff_eq_none.mp pool
    let step := fun (c : EvalCtx) (mm : Mem) (i : Nat) =>
      runBody 1023 {c.pushLocal x (.intV i) with loopFlatIdx :=
        c.loopFlatIdx * (Nat.max 1 ((domainCardOf c.prog.env dom).getD 1)) + i} mm 0 body
    change Agrees v ((iterationList ctx.prog ctx.lay a dom).foldl (step ctx) a)
      ((iterationList ctx.prog ctx.lay b dom).foldl (step {ctx with mPrev := prior}) b)
    have eq : iterationList ctx.prog ctx.lay a dom = iterationList ctx.prog ctx.lay b dom := by
      simp only [iterationList, noPool]
    rw [eq]
    apply fold_agrees v _ _ _ _ _ h
    intro j hj c d same
    have hlane := List.all_eq_true.mp lanes j (List.mem_range.mpr (iteration_lt _ _ _ _ _ hj))
    let here := {ctx.pushLocal x (.intV j) with loopFlatIdx :=
      ctx.loopFlatIdx * (Nat.max 1 ((domainCardOf ctx.prog.env dom).getD 1)) + j}
    have bound : BoundAt here (some (x, j)) := by
      simp [here, BoundAt, EvalCtx.pushLocal, EvalCtx.findLocal]
    by_cases equal : j = owner
    · subst equal
      simp only [beq_self_eq_true, ↓reduceIte] at hlane
      exact prodBody_agrees v 1023 here prior c d (some (x, j)) body 0 (by decide) same live bound hlane
    · have neq : (j == owner) = false := beq_false_of_ne equal
      simp only [neq, Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true] at hlane
      obtain ⟨disj, localOps⟩ := hlane
      have left := prodBody_apart v (otherView j) disj 1023 here c (some (x, j))
        body 0 (by decide) live bound localOps
      have right := prodBody_apart v (otherView j) disj 1023 {here with mPrev := prior} d (some (x, j))
        body 0 (by decide) live bound localOps
      exact left.trans (same.trans right.symm)
  | _ => cases ok

/-- Single extended producer pass check (frame pass OR owner-isolated producer
    loop OR closed-view loop). -/
def checkFrontierProdPass (v : View) (otherView : Nat → View) (p : TypedDeclProg)
    (lay : SoaLayout) (owner : Nat) (d : TypedDynamicsDecl) : Bool :=
  (decide (v ≠ []) && checkTail v p lay [d]) ||
  (alwaysFires p (.clk d.clk) &&
    match d.body with
    | [s] => checkFrontierProdLoop v otherView p lay owner s || checkLoop v p lay s
    | body => body.all (checkLoop v p lay))

theorem frontierProdPass_sound (v : View) (otherView : Nat → View) (p : TypedDeclProg)
    (lay : SoaLayout) (owner : Nat) (d : TypedDynamicsDecl) (t1 t2 i : Nat) (a b : Mem)
    (ok : checkFrontierProdPass v otherView p lay owner d = true) (h : Agrees v a b) :
    Agrees v (runDynamics p lay t1 [d] a i) (runDynamics p lay t2 [d] b i) := by
  unfold checkFrontierProdPass at ok
  rcases Bool.or_eq_true_iff.mp ok with frame | active
  · obtain ⟨ne, tail⟩ := Bool.and_eq_true_iff.mp frame
    have ha := others_agree v p lay [d] t1 i a (of_decide_eq_true ne) tail
    have hb := others_agree v p lay [d] t2 i b (of_decide_eq_true ne) tail
    exact ha.trans (h.trans hb.symm)
  · obtain ⟨clk, bodyOk⟩ := Bool.and_eq_true_iff.mp active
    rw [dynamics_cons, dynamics_cons, fires clk, fires clk]
    simp only [↓reduceIte, runDynamics, List.foldl_nil]
    split at bodyOk
    · rename_i s hb
      rcases Bool.or_eq_true_iff.mp bodyOk with prod | closed
      · have each := frontierProdLoop_sound v otherView owner
          ((root p lay a ("dyn:" ++ d.name ++ "#" ++ toString i)).childHold ("s" ++ toString 0))
          b a b s rfl prod h
        have hc : ({(root p lay a ("dyn:" ++ d.name ++ "#" ++ toString i)).childHold ("s" ++ toString 0) with mPrev := b}) =
            (root p lay b ("dyn:" ++ d.name ++ "#" ++ toString i)).childHold ("s" ++ toString 0) := rfl
        rw [hc] at each
        simp only [executeAt, hb, single_body]
        exact each
      · have each := loops_agree v 1024 (by decide)
          (root p lay a ("dyn:" ++ d.name ++ "#" ++ toString i)) b a b [s] 0 h rfl
          (by simpa [root] using closed)
        have hr : {root p lay a ("dyn:" ++ d.name ++ "#" ++ toString i) with mPrev := b} =
            root p lay b ("dyn:" ++ d.name ++ "#" ++ toString i) := rfl
        rw [hr] at each
        simp only [executeAt, hb]
        exact each
    · rename_i body _
      have each := loops_agree v 1024 (by decide)
        (root p lay a ("dyn:" ++ d.name ++ "#" ++ toString i)) b a b d.body 0 h rfl
        bodyOk
      have hr : {root p lay a ("dyn:" ++ d.name ++ "#" ++ toString i) with mPrev := b} =
          root p lay b ("dyn:" ++ d.name ++ "#" ++ toString i) := rfl
      rw [hr] at each
      exact each

def checkFrontierProdSeq (v : View) (otherView : Nat → View) (p : TypedDeclProg)
    (lay : SoaLayout) (owner : Nat) (ds : List TypedDynamicsDecl) : Bool :=
  ds.all (checkFrontierProdPass v otherView p lay owner)

theorem frontierProdSeq_sound (v : View) (otherView : Nat → View) (p : TypedDeclProg)
    (lay : SoaLayout) (owner : Nat) (ds : List TypedDynamicsDecl) (t1 t2 i : Nat) (a b : Mem)
    (ok : checkFrontierProdSeq v otherView p lay owner ds = true) (h : Agrees v a b) :
    Agrees v (runDynamics p lay t1 ds a i) (runDynamics p lay t2 ds b i) := by
  induction ds generalizing a b i with
  | nil => exact h
  | cons d ds ih =>
    simp only [checkFrontierProdSeq, List.all_cons, Bool.and_eq_true] at ok
    have step := frontierProdPass_sound v otherView p lay owner d t1 t2 i a b ok.1 h
    have split (t : Nat) (m : Mem) :
        runDynamics p lay t (d :: ds) m i =
        runDynamics p lay t ds (runDynamics p lay t [d] m i) (i + 1) := by
      have h1 : runDynamics p lay t [d] m i =
          if clockFiresAt p.env (typesOf p) lay m t (.clk d.clk)
          then executeAt p lay d m i else m := by
        rw [dynamics_cons]; rfl
      rw [dynamics_cons, h1]
    rw [split t1 a, split t2 b]
    exact ih (i + 1) _ _ ok.2 step

/-- Live flagship producer noninterference certificate (`EmbodiedWorld` & `FrontierWorld`). -/
def frontierProducerCert (p : TypedDeclProg) (lay : SoaLayout) (k owner : Nat)
    (cone : View) (otherView : Nat → View) : Bool :=
  decide (k ≤ policySlot p) &&
  (packets p lay owner).all (fun sp => decide (sp ∈ cone)) &&
  checkFrontierProdSeq cone otherView p lay owner (producerSlice p k)

/-- Producer noninterference theorem on live flagship worlds: equal dependency-cone
    bytes at entry `k` yield bit-identical delivered `Sense__sensorium[owner]`
    packets at `policySlot p`, regardless of hidden world state or other minds. -/
theorem frontierProducer_packets_agree {p : TypedDeclProg} {lay : SoaLayout}
    {k owner : Nat} {cone : View} {otherView : Nat → View}
    (cert : frontierProducerCert p lay k owner cone otherView = true)
    (a b : Mem) (sameCone : Agrees cone (atEntry p lay k a) (atEntry p lay k b)) :
    Agrees (packets p lay owner)
      (atEntry p lay (policySlot p) a) (atEntry p lay (policySlot p) b) := by
  simp only [frontierProducerCert, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at cert
  obtain ⟨⟨hle, sub⟩, seqOk⟩ := cert
  have entryEq (m : Mem) :
      atEntry p lay (policySlot p) m =
      runDynamics p lay (tickOf m) (producerSlice p k) (atEntry p lay k m)
        (p.dynamics.take k).length := by
    unfold atEntry producerSlice
    rw [take_split p.dynamics hle, dynamics_append, Nat.zero_add]
  rw [entryEq a, entryEq b]
  exact agreesSub (frontierProdSeq_sound cone otherView p lay owner (producerSlice p k)
    (tickOf a) (tickOf b) (p.dynamics.take k).length _ _ seqOk sameCone) sub

/-- Multi-tick changing-tape causal sufficiency: `conePermitted → permitted`. -/
theorem frontierProducer_sufficient (p : TypedDeclProg) (lay : SoaLayout) (k owner : Nat)
    (cone : View) (otherView : Nat → View)
    (cert : frontierProducerCert p lay k owner cone otherView = true) :
    Sufficient (conePermitted p lay k owner cone) (permitted p lay owner) := by
  rintro ⟨a, xs⟩ ⟨b, ys⟩ eq
  simp only [conePermitted, permitted, Prod.mk.injEq] at eq ⊢
  obtain ⟨initEq, traceEq⟩ := eq
  refine ⟨initEq, ?_⟩
  clear initEq
  induction xs generalizing a b ys with
  | nil =>
    cases ys with
    | nil => rfl
    | cons => simp [coneDeliveries] at traceEq
  | cons x xs ih =>
    cases ys with
    | nil => simp [coneDeliveries] at traceEq
    | cons y ys =>
      simp only [coneDeliveries, deliveries, List.cons.injEq, Prod.mk.injEq,
        Twin.finish_entry] at traceEq ⊢
      obtain ⟨⟨lenEq, coneEq⟩, restEq⟩ := traceEq
      have coneAgrees : Agrees cone (atEntry p lay k {a with input := x})
          (atEntry p lay k {b with input := y}) :=
        (snapshot_eq cone _ _).mp coneEq
      have pktEq := (snapshot_eq (packets p lay owner) _ _).mpr
        (frontierProducer_packets_agree cert _ _ coneAgrees)
      exact ⟨⟨lenEq, pktEq⟩, ih _ _ _ restEq⟩

/-- End-to-end S4 Noninterference for live `EmbodiedWorld` & `FrontierWorld`
    composed directly with `History.policy` via `History.Sufficient.trans`. -/
theorem frontier_end_to_end_noninterference (p : TypedDeclProg) (lay : SoaLayout)
    (k owner : Nat) (cone : View) (otherView : Nat → View)
    (prodOk : frontierProducerCert p lay k owner cone otherView = true)
    (polOk : privateKernel p lay (policySlot p) owner = true)
    (state : ∀ sp ∈ owned p lay owner, sp.seg = .state) :
    Sufficient (conePermitted p lay k owner cone) (ownedTrace p lay owner) :=
  (frontierProducer_sufficient p lay k owner cone otherView prodOk).trans
    (policy p lay owner polOk state)

/-- End-to-end S4 Noninterference lifted to S6 `History.Segment` commits on
    live `EmbodiedWorld` & `FrontierWorld`. -/
theorem frontier_end_to_end_commits {D F R : Type} (p : TypedDeclProg) (lay : SoaLayout)
    (k owner : Nat) (cone : View) (otherView : Nat → View)
    (prodOk : frontierProducerCert p lay k owner cone otherView = true)
    (polOk : privateKernel p lay (policySlot p) owner = true)
    (state : ∀ sp ∈ owned p lay owner, sp.seg = .state)
    (guard : Policy Mem D F R) {a b c d : Cursor Mem D F R} {xs ys : List ByteArray}
    (left : Segment guard (load (fun x => (evalDeclStep p lay x).1)) a xs c)
    (right : Segment guard (load (fun x => (evalDeclStep p lay x).1)) b ys d)
    (sameCone : conePermitted p lay k owner cone (a.state.world, xs) =
                conePermitted p lay k owner cone (b.state.world, ys)) :
    let read := snapshot (owned p lay owner)
    (c.state.committedRev.take xs.length).map read =
      (d.state.committedRev.take ys.length).map read :=
  private_commits p lay owner polOk state guard left right
    (frontierProducer_sufficient p lay k owner cone otherView prodOk _ _ sameCone)

/-- Collect all leaf `ByteSpan`s (expanding `vec3` fields into `.x`, `.y`, `.z`)
    for a list of field names at lane index `j`. -/
def ownerFieldSpans (lay : SoaLayout) (names : List String) (j : Nat) : View :=
  names.flatMap fun name =>
    let pfx := "field." ++ name
    match lay.findCol pfx with
    | some c => [c.elemSpan j]
    | none =>
      [pfx ++ ".x", pfx ++ ".y", pfx ++ ".z"].filterMap fun sub =>
        (lay.findCol sub).map (·.elemSpan j)

/-- Unified all-owner flagship noninterference check: certifies `certifyHistory`
    (all owners' private blankets) AND `frontierProducerCert` (all owners'
    `optics -> deliver` producer slices) simultaneously! -/
def certifyFrontierWorld (p : TypedDeclProg) (lay : SoaLayout) (k : Nat)
    (coneFields : List String) : Bool :=
  let n := ownerCount p lay
  certifyHistory p lay &&
  (List.range n).all fun owner =>
    frontierProducerCert p lay k owner
      (ownerFieldSpans lay coneFields owner)
      (ownerFieldSpans lay coneFields) &&
    (owned p lay owner).all (fun sp => sp.seg == .state)

/-- Soundness of `certifyFrontierWorld`: for EVERY owner `owner < ownerCount p lay`,
    their declared physical cone `coneFields` is end-to-end causally sufficient
    for their entire committed private `ownedTrace` (zero packet-equality premise!). -/
theorem certifyFrontierWorld_sound (p : TypedDeclProg) (lay : SoaLayout) (k : Nat)
    (coneFields : List String)
    (ok : certifyFrontierWorld p lay k coneFields = true)
    (owner : Nat) (hown : owner < ownerCount p lay) :
    Sufficient (conePermitted p lay k owner (ownerFieldSpans lay coneFields owner))
      (ownedTrace p lay owner) := by
  simp only [certifyFrontierWorld, certifyHistory, Bool.and_eq_true, List.all_eq_true,
    beq_iff_eq] at ok
  obtain ⟨⟨_, hpols⟩, hprods⟩ := ok
  have hpol := hpols owner (List.mem_range.mpr hown)
  have ⟨hprod, hseg⟩ := hprods owner (List.mem_range.mpr hown)
  exact frontier_end_to_end_noninterference p lay k owner
    (ownerFieldSpans lay coneFields owner) (ownerFieldSpans lay coneFields)
    hprod hpol hseg

/-! ## Part 2: Emitted 64-Cell 4×4×4 Morton & 3-Clock `DeltaFlux` Chart Refinement -/

/-- Exact bitwise `Flux__axis` from `cartridges/std/delta_flux.Wrela:5`. -/
def mortonAxis (i : Nat) : Nat := (i &&& 1) ||| ((i >>> 2) &&& 2)

/-- Exact bitwise `Flux__spread` from `cartridges/std/delta_flux.Wrela:6`. -/
def mortonSpread (i : Nat) : Nat := (i &&& 1) ||| ((i &&& 2) <<< 2)

/-- Exact bitwise `Flux__morton` from `cartridges/std/delta_flux.Wrela:7`. -/
def mortonEncode (x y z : Nat) : Nat :=
  mortonSpread x ||| (mortonSpread y <<< 1) ||| (mortonSpread z <<< 2)

/-- Exact bitwise `Flux__adjacent` from `cartridges/std/delta_flux.Wrela:10-14`. -/
def mortonAdjacent (i axisMask : Nat) (positive : Bool) : Nat :=
  let lo := i &&& axisMask
  let flip := if (lo != 0) == positive then 9 else 1
  i ^^^ (axisMask * flip)

/-- Exact boundary guard `Flux__at_face` from `cartridges/std/delta_flux.Wrela:48-51`. -/
def mortonAtFace (i mask : Nat) (positive : Bool) (pkt : Int) : Int :=
  let limit := if positive then 9 * mask else 0
  if (i &&& (9 * mask)) == limit then 0 else pkt

/-- Exact emitted `Flux__incoming` from `cartridges/std/delta_flux.Wrela:52-55`. -/
def mortonIncoming (f : Field (Fin 64)) (c : Fin 64) : Int :=
  let i := c.val
  let read (mask : Nat) (pos : Bool) : Int :=
    let j := mortonAdjacent i mask pos
    if h : j < 64 then mortonAtFace i mask pos (f ⟨j, h⟩) else 0
  read 1 false + read 1 true + read 2 false + read 2 true + read 4 false + read 4 true

/-- Face-graph representation of the emitted 4×4×4 Morton 6-neighbor chart. -/
def mortonNeighbor (c : Fin 64) (mask : Nat) (pos : Bool) : Option (Fin 64) :=
  let limit := if pos then 9 * mask else 0
  if (c.val &&& (9 * mask)) == limit then none
  else
    let j := mortonAdjacent c.val mask pos
    if h : j < 64 then some ⟨j, h⟩ else none

def mortonFaces : Faces (Fin 64)
  | c, ⟨0, _⟩ => mortonNeighbor c 1 false
  | c, ⟨1, _⟩ => mortonNeighbor c 1 true
  | c, ⟨2, _⟩ => mortonNeighbor c 2 false
  | c, ⟨3, _⟩ => mortonNeighbor c 2 true
  | c, ⟨4, _⟩ => mortonNeighbor c 4 false
  | c, ⟨5, _⟩ => mortonNeighbor c 4 true

def oppFace : Fin 6 → Fin 6
  | ⟨0, _⟩ => ⟨1, by decide⟩
  | ⟨1, _⟩ => ⟨0, by decide⟩
  | ⟨2, _⟩ => ⟨3, by decide⟩
  | ⟨3, _⟩ => ⟨2, by decide⟩
  | ⟨4, _⟩ => ⟨5, by decide⟩
  | ⟨5, _⟩ => ⟨4, by decide⟩

/-- Exact 4×4×4 Morton bijection on all 64 cells (`std/delta_flux.Wrela:5-7`). -/
theorem morton_encode_decode_64 :
    ∀ x : Fin 4, ∀ y : Fin 4, ∀ z : Fin 4,
      let i := mortonEncode x.val y.val z.val
      i < 64 ∧
      mortonAxis i = x.val ∧
      mortonAxis (i >>> 1) = y.val ∧
      mortonAxis (i >>> 2) = z.val := by
  decide

/-- Exact 3D grid neighbor specification for all 64 × 6 = 384 Morton cell-face pairs:
    the bitwise XOR `Flux__adjacent` + `Flux__at_face` guard matches exact
    3D coordinate displacement `(x±1, y, z)`, `(x, y±1, z)`, `(x, y, z±1)`! -/
theorem morton_adjacent_exact_64 :
    ∀ x : Fin 4, ∀ y : Fin 4, ∀ z : Fin 4,
      let i := mortonEncode x.val y.val z.val
      (if x.val = 0 then (i &&& 9) = 0
       else (i &&& 9) ≠ 0 ∧ mortonAdjacent i 1 false = mortonEncode (x.val - 1) y.val z.val) ∧
      (if x.val = 3 then (i &&& 9) = 9
       else (i &&& 9) ≠ 9 ∧ mortonAdjacent i 1 true = mortonEncode (x.val + 1) y.val z.val) ∧
      (if y.val = 0 then (i &&& 18) = 0
       else (i &&& 18) ≠ 0 ∧ mortonAdjacent i 2 false = mortonEncode x.val (y.val - 1) z.val) ∧
      (if y.val = 3 then (i &&& 18) = 18
       else (i &&& 18) ≠ 18 ∧ mortonAdjacent i 2 true = mortonEncode x.val (y.val + 1) z.val) ∧
      (if z.val = 0 then (i &&& 36) = 0
       else (i &&& 36) ≠ 0 ∧ mortonAdjacent i 4 false = mortonEncode x.val y.val (z.val - 1)) ∧
      (if z.val = 3 then (i &&& 36) = 36
       else (i &&& 36) ≠ 36 ∧ mortonAdjacent i 4 true = mortonEncode x.val y.val (z.val + 1)) := by
  decide

/-- Symmetry of the emitted 4×4×4 Morton 6-neighbor chart (`384` directed edges). -/
theorem morton_faces_symmetric :
    ∀ c : Fin 64, ∀ f : Fin 6, ∀ c' : Fin 64,
      mortonFaces c f = some c' ↔ mortonFaces c' (oppFace f) = some c := by
  decide

private theorem mortonAdjacent_lt64 (c : Fin 64) (mask : Nat) (pos : Bool)
    (hmask : mask = 1 ∨ mask = 2 ∨ mask = 4) :
    mortonAdjacent c.val mask pos < 64 := by
  have hall : ∀ i : Fin 64, ∀ p : Bool,
      mortonAdjacent i.val 1 p < 64 ∧
      mortonAdjacent i.val 2 p < 64 ∧
      mortonAdjacent i.val 4 p < 64 := by decide
  rcases hmask with rfl | rfl | rfl
  · exact (hall c pos).1
  · exact (hall c pos).2.1
  · exact (hall c pos).2.2

private theorem read_eq_pull (f : Field (Fin 64)) (c : Fin 64) (mask : Nat) (pos : Bool)
    (slot : Fin 6) (hmask : mask = 1 ∨ mask = 2 ∨ mask = 4)
    (hface : mortonFaces c slot = mortonNeighbor c mask pos) :
    (let j := mortonAdjacent c.val mask pos
     if h : j < 64 then mortonAtFace c.val mask pos (f ⟨j, h⟩) else 0) =
    DeltaFlux.pull mortonFaces f c slot := by
  have hj := mortonAdjacent_lt64 c mask pos hmask
  simp only [mortonAtFace, DeltaFlux.pull, hface, mortonNeighbor, hj, ↓reduceDIte]
  by_cases hc : ((c.val &&& (9 * mask)) == (if pos then 9 * mask else 0)) = true
  · simp [hc]
  · simp [hc]

/-- Exact bit-level equivalence between the emitted `Flux__incoming` (`std/delta_flux.Wrela:52-55`)
    and `DeltaFlux.gather mortonFaces` on ALL 64 cells for ANY radiance field `f`! -/
theorem morton_incoming_eq_gather (f : Field (Fin 64)) (c : Fin 64) :
    mortonIncoming f c = gather mortonFaces f c := by
  unfold mortonIncoming gather
  dsimp only
  rw [read_eq_pull f c 1 false 0 (Or.inl rfl) rfl,
      read_eq_pull f c 1 true  1 (Or.inl rfl) rfl,
      read_eq_pull f c 2 false 2 (Or.inr (Or.inl rfl)) rfl,
      read_eq_pull f c 2 true  3 (Or.inr (Or.inl rfl)) rfl,
      read_eq_pull f c 4 false 4 (Or.inr (Or.inr rfl)) rfl,
      read_eq_pull f c 4 true  5 (Or.inr (Or.inr rfl)) rfl]

/-- Emitted 2-pass DeltaFlux chart state (`packet`, `change`, `light`), matching
    `grove_packet`/`grove_change`/`grove_light`, `hall_*`, and `study_*` in
    `cartridges/bench_v2/browser_walk.Wrela:317-439`. -/
structure EmittedChart64 where
  packet : Field (Fin 64)
  change : Field (Fin 64)
  light : Field (Fin 64)

/-- Pass 1 (`*_scatter`): computes `emitted`, stores `change := emitted - packet`,
    `packet := emitted`. -/
def emittedScatter (emit : Field (Fin 64) → Field (Fin 64)) (st : EmittedChart64) :
    EmittedChart64 :=
  let emitted := emit st.light
  ⟨emitted, fun c => emitted c - st.packet c, st.light⟩

/-- Pass 2 (`*_propagate`): gathers `Flux__incoming` of `change` and adds to `light`. -/
def emittedPropagate (st : EmittedChart64) : EmittedChart64 :=
  ⟨st.packet, st.change, fun c => st.light c + mortonIncoming st.change c⟩

/-- Exact refinement of the emitted 2-pass `scatter -> propagate` dispatch order:
    running `emittedScatter` followed by `emittedPropagate` on a consistent chart
    produces exact `gather mortonFaces (emit st.light)` on all 64 cells! -/
theorem emitted_scatter_propagate_exact (emit : Field (Fin 64) → Field (Fin 64))
    (st : EmittedChart64) (hcons : st.light = gather mortonFaces st.packet) :
    let after := emittedPropagate (emittedScatter emit st)
    after.packet = emit st.light ∧
    after.light = gather mortonFaces (emit st.light) := by
  dsimp only [emittedPropagate, emittedScatter]
  refine ⟨rfl, ?_⟩
  funext c
  rw [hcons, morton_incoming_eq_gather]
  exact congrFun (gather_exact mortonFaces st.packet (emit (gather mortonFaces st.packet))) c

/-- Negative control: reversing dispatch order (`propagate` BEFORE `scatter`) fails!
    Starting from zero chart with cell 0 emitting 100 at tick 1, correct
    `scatter -> propagate` delivers `light(1) = 100`, whereas reversed
    `propagate -> scatter` leaves `light(1) = 0 ≠ 100`! -/
theorem propagate_before_scatter_counterexample :
    let z : EmittedChart64 := ⟨fun _ => 0, fun _ => 0, fun _ => 0⟩
    let src : Field (Fin 64) → Field (Fin 64) := fun _ c => if c.val = 0 then 100 else 0
    let good := emittedPropagate (emittedScatter src z)
    let bad := emittedScatter src (emittedPropagate z)
    let cell1 : Fin 64 := ⟨1, by decide⟩
    good.light cell1 = 100 ∧
    good.light cell1 = gather mortonFaces (src z.light) cell1 ∧
    bad.light cell1 = 0 ∧
    bad.light cell1 ≠ gather mortonFaces (src z.light) cell1 := by
  decide

/-! ### 3-Clock Multi-Tier `DeltaFlux` Chart (`@16` Grove -> `@4` Hall -> `@1` Study) -/

/-- Configuration of the 3-clock Northlight `DeltaFlux` hierarchy
    (`browser_walk.Wrela:317-439`):
    - `Grove` ticks on `@slow` (period `16`),
    - `Hall` ticks on `@med` (period `4`), receiving `hold(groveLight)` and
      dynamic `shutter := hold(opening)` driving both `hallFaces(shutter)` and
      aperture emission `hallEmit`,
    - `Study` ticks on `@fast` (period `1`), receiving `hold(hallLight)` and
      combining it with live `lampPower(t)`. -/
structure ThreeClockConfig (G H S : Type) where
  groveFaces : Nat → Faces G
  groveEmit : Nat → Field G → Field G
  hallFaces : Int → Faces H
  hallEmit : Field G → Int → Field H → Field H
  studyFaces : Nat → Faces S
  studyEmit : Field H → Int → Field S → Field S
  opening : Nat → Int
  lampPower : Nat → Int

/-- Incremental 3-clock chart state carrying all 3 dynamic charts plus the two
    explicit cross-clock `hold` registers (`outerExposure`, `shutter`, `roomExposure`). -/
structure ThreeClockInc (G H S : Type) where
  grove : DynamicChart G
  outerExposure : Field G
  shutter : Int
  hall : DynamicChart H
  roomExposure : Field H
  study : DynamicChart S

/-- Full-recomputation reference state (stores only emitted packet fields and
    cross-clock held registers; recomputes `gather` from scratch on every tier). -/
structure ThreeClockFull (G H S : Type) where
  grovePkt : Field G
  outerExposure : Field G
  shutter : Int
  hallPkt : Field H
  roomExposure : Field H
  studyPkt : Field S

/-- Exact consistency relation lifting a full-recomputation state to a 3-tier
    incremental `DynamicChart` triple. -/
def threeClockComplete {G H S : Type} (cfg : ThreeClockConfig G H S) (t : Nat)
    (ref : ThreeClockFull G H S) : ThreeClockInc G H S :=
  ⟨dynamicComplete (cfg.groveFaces t) ref.grovePkt,
   ref.outerExposure,
   ref.shutter,
   dynamicComplete (cfg.hallFaces ref.shutter) ref.hallPkt,
   ref.roomExposure,
   dynamicComplete (cfg.studyFaces t) ref.studyPkt⟩

/-- One ordered tick `t → t + 1` of the incremental 3-clock dispatch schedule:
    1. `@slow` (`(t + 1) % 16 = 0`): update `grove` via `dynamicAdvance`.
    2. `@med` (`(t + 1) % 4 = 0`): `hall_receive` refreshes `outerExposure := grove.light`
       and `shutter := opening (t + 1)`, THEN `hall_scatter + hall_propagate` runs
       `dynamicAdvance` with dynamic faces `cfg.hallFaces shutter`.
    3. `@fast` (every tick): `study_receive` refreshes `roomExposure := hall.light`,
       THEN `study_scatter + study_propagate` runs `dynamicAdvance` with live `lampPower (t + 1)`. -/
def threeClockIncStep {G H S : Type} (cfg : ThreeClockConfig G H S) (t : Nat)
    (st : ThreeClockInc G H S) : ThreeClockInc G H S :=
  let t' := t + 1
  let grove' :=
    if t' % 16 == 0 then
      dynamicAdvance cfg.groveEmit t (cfg.groveFaces t') st.grove
    else
      ⟨cfg.groveFaces t', st.grove.packet,
       fun c => st.grove.light c + topoDelta st.grove.faces (cfg.groveFaces t') st.grove.packet c⟩
  let (outer', shutter', hall') :=
    if t' % 4 == 0 then
      let oe := grove'.light
      let sh := cfg.opening t'
      (oe, sh, dynamicAdvance (fun _ l => cfg.hallEmit oe sh l) t (cfg.hallFaces sh) st.hall)
    else
      (st.outerExposure, st.shutter, st.hall)
  let room' := hall'.light
  let study' :=
    dynamicAdvance (fun _ l => cfg.studyEmit room' (cfg.lampPower t') l) t (cfg.studyFaces t') st.study
  ⟨grove', outer', shutter', hall', room', study'⟩

/-- Corresponding ordered full-recomputation reference step (recomputes `gather`
    from scratch at every tier, with ZERO incremental delta accumulation). -/
def threeClockFullStep {G H S : Type} (cfg : ThreeClockConfig G H S) (t : Nat)
    (ref : ThreeClockFull G H S) : ThreeClockFull G H S :=
  let t' := t + 1
  let grovePkt' :=
    if t' % 16 == 0 then cfg.groveEmit t (gather (cfg.groveFaces t) ref.grovePkt)
    else ref.grovePkt
  let groveLight' := gather (cfg.groveFaces t') grovePkt'
  let (outer', shutter', hallPkt') :=
    if t' % 4 == 0 then
      let oe := groveLight'
      let sh := cfg.opening t'
      (oe, sh, cfg.hallEmit oe sh (gather (cfg.hallFaces ref.shutter) ref.hallPkt))
    else
      (ref.outerExposure, ref.shutter, ref.hallPkt)
  let hallLight' := gather (cfg.hallFaces shutter') hallPkt'
  let room' := hallLight'
  let studyPkt' := cfg.studyEmit room' (cfg.lampPower t') (gather (cfg.studyFaces t) ref.studyPkt)
  ⟨grovePkt', outer', shutter', hallPkt', room', studyPkt'⟩

private theorem topo_only_exact {Cell : Type} (gOld gNew : Faces Cell) (pkt : Field Cell) :
    (fun c => gather gOld pkt c + topoDelta gOld gNew pkt c) = gather gNew pkt := by
  funext c
  unfold gather topoDelta faceCorrection
  dsimp only
  omega

/-- Main Phase 42 §5.3 3-Clock Emitted Chart & Dispatch-Order Refinement Theorem
    (`VERIFICATION_BACKLOG.md:74`):
    Across ANY horizon `n`, ANY dynamic occluder schedule, and ANY solar/shutter/lamp
    inputs, the 3-clock incremental chart (`@16` Grove -> `@4` Hall with dynamic
    `hold(opening)` shutter -> `@1` Study with `hold(hallLight)` + live lamp)
    agrees BIT-FOR-BIT with complete full-chart recomputation at EVERY tick `t ≤ n`,
    proved via `History.prefixes`! -/
theorem threeClock_dispatch_exact {G H S : Type} (cfg : ThreeClockConfig G H S)
    (a : Nat → ThreeClockInc G H S) (b : Nat → ThreeClockFull G H S)
    (initial : a 0 = threeClockComplete cfg 0 (b 0))
    (inc : ∀ t, a (t + 1) = threeClockIncStep cfg t (a t))
    (full : ∀ t, b (t + 1) = threeClockFullStep cfg t (b t))
    (n : Nat) :
    ∀ t ≤ n, a t = threeClockComplete cfg t (b t) := by
  have h := History.prefixes
    (fun t => (t, a t)) (fun t => (t, b t))
    (fun x y => x.1 = y.1 ∧ x.2 = threeClockComplete cfg x.1 y.2)
    (fun _ => True)
    ⟨rfl, initial⟩
    (fun t ih _ => by
      obtain ⟨_, heq⟩ := ih
      dsimp only at heq ⊢
      refine ⟨rfl, ?_⟩
      rw [inc t, full t, heq]
      unfold threeClockIncStep threeClockFullStep threeClockComplete dynamicComplete
      dsimp only
      have hGrove :
          (if (t + 1) % 16 == 0 then
            dynamicAdvance cfg.groveEmit t (cfg.groveFaces (t + 1))
              ⟨cfg.groveFaces t, (b t).grovePkt, gather (cfg.groveFaces t) (b t).grovePkt⟩
          else
            ⟨cfg.groveFaces (t + 1), (b t).grovePkt,
             fun c => gather (cfg.groveFaces t) (b t).grovePkt c +
               topoDelta (cfg.groveFaces t) (cfg.groveFaces (t + 1)) (b t).grovePkt c⟩) =
          ⟨cfg.groveFaces (t + 1),
           if (t + 1) % 16 == 0 then cfg.groveEmit t (gather (cfg.groveFaces t) (b t).grovePkt)
           else (b t).grovePkt,
           gather (cfg.groveFaces (t + 1))
             (if (t + 1) % 16 == 0 then cfg.groveEmit t (gather (cfg.groveFaces t) (b t).grovePkt)
              else (b t).grovePkt)⟩ := by
        split
        · simp only [dynamicAdvance, dynamic_gather_exact]
        · congr 1
          exact topo_only_exact (cfg.groveFaces t) (cfg.groveFaces (t + 1)) (b t).grovePkt
      rw [hGrove]
      dsimp only
      by_cases h4 : ((t + 1) % 4 == 0) = true <;>
        simp only [h4, ↓reduceIte, Bool.false_eq_true, dynamicAdvance, dynamic_gather_exact])
    n (fun _ _ => trivial)
  intro t ht
  exact (h t ht).2

/-- Cross-clock `hold` stability theorem: on any non-`@med` tick (`(t + 1) % 4 ≠ 0`),
    `outerExposure`, `shutter`, and `hall` remain completely invariant while `study`
    responds immediately on `@fast` to live `lampPower (t + 1)`. -/
theorem threeClock_hold_piecewise_constant {G H S : Type} (cfg : ThreeClockConfig G H S)
    (t : Nat) (st : ThreeClockInc G H S) (hnot : (t + 1) % 4 ≠ 0) :
    let st' := threeClockIncStep cfg t st
    st'.outerExposure = st.outerExposure ∧
    st'.shutter = st.shutter ∧
    st'.hall = st.hall ∧
    st'.roomExposure = st.hall.light := by
  have hmod : ((t + 1) % 4 == 0) = false := beq_false_of_ne hnot
  simp [threeClockIncStep, hmod]

/-- Signed 32-bit safety across all 3 tiers of the 3-clock chart: if every tier's
    emitted packets lie in `[0, peak]`, every intermediate signed sum stays strictly
    within `[-(2^31), 2^31 - 1]` with zero wrap and zero inter-band carry leakage. -/
theorem threeClock_signed32_safe {G H S : Type} (cfg : ThreeClockConfig G H S)
    (t : Nat) (ref : ThreeClockFull G H S)
    (hG0 : ∀ c, 0 ≤ ref.grovePkt c ∧ ref.grovePkt c ≤ peak)
    (hG1 : ∀ c, 0 ≤ (threeClockFullStep cfg t ref).grovePkt c ∧
                (threeClockFullStep cfg t ref).grovePkt c ≤ peak)
    (hH0 : ∀ c, 0 ≤ ref.hallPkt c ∧ ref.hallPkt c ≤ peak)
    (hH1 : ∀ c, 0 ≤ (threeClockFullStep cfg t ref).hallPkt c ∧
                (threeClockFullStep cfg t ref).hallPkt c ≤ peak)
    (hS0 : ∀ c, 0 ≤ ref.studyPkt c ∧ ref.studyPkt c ≤ peak)
    (hS1 : ∀ c, 0 ≤ (threeClockFullStep cfg t ref).studyPkt c ∧
                (threeClockFullStep cfg t ref).studyPkt c ≤ peak) :
    (∀ c,
      let oldG := gather (cfg.groveFaces t) ref.grovePkt c;
      let pktG := gather (cfg.groveFaces (t + 1)) (fun i => (threeClockFullStep cfg t ref).grovePkt i - ref.grovePkt i) c;
      let topG := topoDelta (cfg.groveFaces t) (cfg.groveFaces (t + 1)) ref.grovePkt c;
      -(2^31) ≤ oldG + pktG ∧ oldG + pktG < 2^31 ∧ -(2^31) ≤ oldG + topG ∧ oldG + topG < 2^31) ∧
    (∀ c,
      let oldH := gather (cfg.hallFaces ref.shutter) ref.hallPkt c;
      let pktH := gather (cfg.hallFaces (threeClockFullStep cfg t ref).shutter)
                    (fun i => (threeClockFullStep cfg t ref).hallPkt i - ref.hallPkt i) c;
      let topH := topoDelta (cfg.hallFaces ref.shutter)
                    (cfg.hallFaces (threeClockFullStep cfg t ref).shutter) ref.hallPkt c;
      -(2^31) ≤ oldH + pktH ∧ oldH + pktH < 2^31 ∧ -(2^31) ≤ oldH + topH ∧ oldH + topH < 2^31) ∧
    (∀ c,
      let oldS := gather (cfg.studyFaces t) ref.studyPkt c;
      let pktS := gather (cfg.studyFaces (t + 1)) (fun i => (threeClockFullStep cfg t ref).studyPkt i - ref.studyPkt i) c;
      let topS := topoDelta (cfg.studyFaces t) (cfg.studyFaces (t + 1)) ref.studyPkt c;
      -(2^31) ≤ oldS + pktS ∧ oldS + pktS < 2^31 ∧ -(2^31) ≤ oldS + topS ∧ oldS + topS < 2^31) ∧
    (∀ c, let st := threeClockComplete cfg t ref
          let st' := threeClockIncStep cfg t st
          0 ≤ st'.grove.light c ∧ st'.grove.light c < 2^31) ∧
    (∀ c, let st := threeClockComplete cfg t ref
          let st' := threeClockIncStep cfg t st
          0 ≤ st'.hall.light c ∧ st'.hall.light c < 2^31) ∧
    (∀ c, let st := threeClockComplete cfg t ref
          let st' := threeClockIncStep cfg t st
          0 ≤ st'.study.light c ∧ st'.study.light c < 2^31) := by
  have heq : threeClockIncStep cfg t (threeClockComplete cfg t ref) =
      threeClockComplete cfg (t + 1) (threeClockFullStep cfg t ref) := by
    unfold threeClockIncStep threeClockFullStep threeClockComplete dynamicComplete
    dsimp only
    have hGrove :
        (if (t + 1) % 16 == 0 then
          dynamicAdvance cfg.groveEmit t (cfg.groveFaces (t + 1))
            ⟨cfg.groveFaces t, ref.grovePkt, gather (cfg.groveFaces t) ref.grovePkt⟩
        else
          ⟨cfg.groveFaces (t + 1), ref.grovePkt,
           fun c => gather (cfg.groveFaces t) ref.grovePkt c +
             topoDelta (cfg.groveFaces t) (cfg.groveFaces (t + 1)) ref.grovePkt c⟩) =
        ⟨cfg.groveFaces (t + 1),
         if (t + 1) % 16 == 0 then cfg.groveEmit t (gather (cfg.groveFaces t) ref.grovePkt)
         else ref.grovePkt,
         gather (cfg.groveFaces (t + 1))
           (if (t + 1) % 16 == 0 then cfg.groveEmit t (gather (cfg.groveFaces t) ref.grovePkt)
            else ref.grovePkt)⟩ := by
      split
      · simp only [dynamicAdvance, dynamic_gather_exact]
      · congr 1
        exact topo_only_exact (cfg.groveFaces t) (cfg.groveFaces (t + 1)) ref.grovePkt
    rw [hGrove]
    dsimp only
    by_cases h4 : ((t + 1) % 4 == 0) = true <;>
      simp only [h4, ↓reduceIte, Bool.false_eq_true, dynamicAdvance, dynamic_gather_exact]
  have hgb : ∀ {Cell : Type} (g : Faces Cell) (out : Field Cell),
      (∀ i, 0 ≤ out i ∧ out i ≤ peak) → ∀ c, 0 ≤ gather g out c ∧ gather g out c < 2^31 := by
    intro Cell g out hb c
    have hd := dynamic_signed_room g g out out hb hb c
    have h0 : topoDelta g g out c = 0 := topoDelta_zero_of_unchanged g g out c (fun _ => rfl)
    have h1 : gather g (fun i => out i - out i) c = 0 := by
      have hp (n : Fin 6) : DeltaFlux.pull g (fun i => out i - out i) c n = 0 := by
        unfold DeltaFlux.pull
        cases g c n <;> simp
      unfold gather
      dsimp only
      rw [hp 0, hp 1, hp 2, hp 3, hp 4, hp 5]
      rfl
    dsimp only at hd
    rw [h0, h1, Int.add_zero, Int.add_zero] at hd
    exact ⟨hd.2.2.2.2.1, hd.2.2.2.2.2.2⟩
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro c
    have hd := dynamic_signed_room (cfg.groveFaces t) (cfg.groveFaces (t + 1))
      ref.grovePkt (threeClockFullStep cfg t ref).grovePkt hG0 hG1 c
    exact ⟨hd.1, hd.2.1, hd.2.2.1, hd.2.2.2.1⟩
  · intro c
    have hd := dynamic_signed_room (cfg.hallFaces ref.shutter)
      (cfg.hallFaces (threeClockFullStep cfg t ref).shutter)
      ref.hallPkt (threeClockFullStep cfg t ref).hallPkt hH0 hH1 c
    exact ⟨hd.1, hd.2.1, hd.2.2.1, hd.2.2.2.1⟩
  · intro c
    have hd := dynamic_signed_room (cfg.studyFaces t) (cfg.studyFaces (t + 1))
      ref.studyPkt (threeClockFullStep cfg t ref).studyPkt hS0 hS1 c
    exact ⟨hd.1, hd.2.1, hd.2.2.1, hd.2.2.2.1⟩
  · intro c; dsimp only; rw [heq]; exact hgb _ _ hG1 c
  · intro c; dsimp only; rw [heq]; exact hgb _ _ hH1 c
  · intro c; dsimp only; rw [heq]; exact hgb _ _ hS1 c

/-! ### Sharp 3-Clock Negative Controls (Stale Shutter & Wrong Dispatch Order) -/

/-- Concrete 3-clock witness configuration (`Bool` = 2 cells per tier: `false` =
    window/source cell, `true` = interior/desk cell). Opening the sliding glass
    door at tick `t = 4` (`opening 4 = 1`) opens `hallFaces 1` and illuminates
    the Hall interior (`true`), which immediately propagates through `study_receive`
    into Study (`true`) on tick 4! -/
def doorThreeClockCfg : ThreeClockConfig Bool Bool Bool where
  groveFaces := fun _ => doorFaces true
  groveEmit := fun _ _ c => if c then 0 else 100
  hallFaces := fun sh => doorFaces (sh > 0)
  hallEmit := fun outer sh _ c => if !c && sh > 0 then outer true else 0
  studyFaces := fun _ => doorFaces true
  studyEmit := fun room lamp _ c => if c then 0 else room true + lamp
  opening := fun t => if t ≥ 4 then 1 else 0
  lampPower := fun _ => 0

/-- Buggy incremental step that forgets to refresh `shutter := hold(opening)`
    during `hall_receive` (stale shutter bug). -/
def staleShutterStep (cfg : ThreeClockConfig Bool Bool Bool) (t : Nat)
    (st : ThreeClockInc Bool Bool Bool) : ThreeClockInc Bool Bool Bool :=
  let t' := t + 1
  let grove' :=
    if t' % 16 == 0 then dynamicAdvance cfg.groveEmit t (cfg.groveFaces t') st.grove
    else st.grove
  let (outer', shutter', hall') :=
    if t' % 4 == 0 then
      let oe := grove'.light
      let sh := st.shutter  -- BUG: stale shutter instead of `cfg.opening t'`!
      (oe, sh, dynamicAdvance (fun _ l => cfg.hallEmit oe sh l) t (cfg.hallFaces sh) st.hall)
    else
      (st.outerExposure, st.shutter, st.hall)
  let room' := hall'.light
  let study' :=
    dynamicAdvance (fun _ l => cfg.studyEmit room' (cfg.lampPower t') l) t (cfg.studyFaces t') st.study
  ⟨grove', outer', shutter', hall', room', study'⟩

/-- Buggy dispatch order where `study_scatter` runs BEFORE `study_receive` on
    a `@med` boundary tick (`t = 4`), reading stale `st.roomExposure` instead
    of fresh `hall'.light`! -/
def wrongOrderStep (cfg : ThreeClockConfig Bool Bool Bool) (t : Nat)
    (st : ThreeClockInc Bool Bool Bool) : ThreeClockInc Bool Bool Bool :=
  let t' := t + 1
  let grove' :=
    if t' % 16 == 0 then dynamicAdvance cfg.groveEmit t (cfg.groveFaces t') st.grove
    else st.grove
  let (outer', shutter', hall') :=
    if t' % 4 == 0 then
      let oe := grove'.light
      let sh := cfg.opening t'
      (oe, sh, dynamicAdvance (fun _ l => cfg.hallEmit oe sh l) t (cfg.hallFaces sh) st.hall)
    else
      (st.outerExposure, st.shutter, st.hall)
  -- BUG: Study runs with stale `st.roomExposure` BEFORE `study_receive` updates it!
  let study' :=
    dynamicAdvance (fun _ l => cfg.studyEmit st.roomExposure (cfg.lampPower t') l) t (cfg.studyFaces t') st.study
  ⟨grove', outer', shutter', hall', hall'.light, study'⟩

/-- Concrete 3-clock witness & stale-shutter negative control:
    At `t = 3 -> 4` (first `@med` boundary when the sliding glass door opens),
    - exact `threeClockIncStep` matches `threeClockFullStep` (`hall.light true = 100`, `study.light true = 100`),
    - `staleShutterStep` (missing `hold(opening)` refresh) misses the door opening
      and leaves BOTH `hall.light true = 0 ≠ 100` and `study.light true = 0 ≠ 100`! -/
theorem stale_shutter_counterexample :
    let ref3 : ThreeClockFull Bool Bool Bool :=
      ⟨fun c => if c then 0 else 100, fun _ => 0, 0, fun _ => 0, fun _ => 0, fun _ => 0⟩
    let inc3 := threeClockComplete doorThreeClockCfg 3 ref3
    let good4 := threeClockIncStep doorThreeClockCfg 3 inc3
    let full4 := threeClockComplete doorThreeClockCfg 4 (threeClockFullStep doorThreeClockCfg 3 ref3)
    let stale4 := staleShutterStep doorThreeClockCfg 3 inc3
    good4.hall.light true = 100 ∧
    good4.study.light true = 100 ∧
    good4.hall.light true = full4.hall.light true ∧
    good4.study.light true = full4.study.light true ∧
    stale4.hall.light true = 0 ∧
    stale4.study.light true = 0 ∧
    stale4.study.light true ≠ full4.study.light true := by
  decide

/-- Concrete 3-clock dispatch-order negative control:
    Running `study_scatter` BEFORE `study_receive` on the `@med` tick `t = 3 -> 4`
    gets `hall.light true = 100` right, YET leaves `study.light true = 0 ≠ 100`
    (1-tick stale cross-clock lag vs exact `full4.study.light true = 100`)! -/
theorem wrong_dispatch_order_counterexample :
    let ref3 : ThreeClockFull Bool Bool Bool :=
      ⟨fun c => if c then 0 else 100, fun _ => 0, 0, fun _ => 0, fun _ => 0, fun _ => 0⟩
    let inc3 := threeClockComplete doorThreeClockCfg 3 ref3
    let full4 := threeClockComplete doorThreeClockCfg 4 (threeClockFullStep doorThreeClockCfg 3 ref3)
    let bad4 := wrongOrderStep doorThreeClockCfg 3 inc3
    bad4.hall.light true = 100 ∧
    bad4.study.light true = 0 ∧
    full4.study.light true = 100 ∧
    bad4.study.light true ≠ full4.study.light true := by
  decide

end WrelaVerify.FrontierClosure
