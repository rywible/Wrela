/-
  WrelaSpec.Comptime — staged comptime elaboration. Compile-time
  constructs are eliminated by evaluating them with the *same*
  `evalPure`/`evalExpr` used at runtime, with the frozen
  `comptimeFuel` budget. Programs that exhaust the budget are
  rejected (`none`) identically by every compiler.
-/
import WrelaSpec.Eval

namespace WrelaSpec

/-- The frozen compile-time fuel budget. -/
def comptimeFuel : Nat := 100000

/- Substitute a variable by a literal (used for `comptimeFor` unrolling). -/
mutual
def substExpr (x : String) (v : BitVec 128) : CoreExpr → CoreExpr
  | .var name => if name == x then .lit .i64 v else .var name
  | .binop ty op a b => .binop ty op (substExpr x v a) (substExpr x v b)
  | .unop ty op a => .unop ty op (substExpr x v a)
  | .loadE seg idx ty => .loadE seg (substExpr x v idx) ty
  | .laneE op a b => .laneE op (substExpr x v a) (substExpr x v b)
  | .castE ty a => .castE ty (substExpr x v a)
  | .enumMk ty tag p => .enumMk ty tag (substExpr x v p)
  | .structMk ty fs => .structMk ty (substExprList x v fs)
  | e => e

def substExprList (x : String) (v : BitVec 128) : ExprList → ExprList
  | .nil => .nil
  | .cons e rest => .cons (substExpr x v e) (substExprList x v rest)
end

mutual
def substStmt (x : String) (v : BitVec 128) : CoreStmt → CoreStmt
  | .seq a b => .seq (substStmt x v a) (substStmt x v b)
  | .assign name e => .assign name (substExpr x v e)
  | .store slice idx ty e =>
      .store slice (substExpr x v idx) ty (substExpr x v e)
  | .callStmt fn args res =>
      .callStmt fn (substExprList x v args) res
  | .assignComptime name fn args =>
      .assignComptime name fn (substExprList x v args)
  | .comptimeFor var lo hi body =>
      if var == x then .comptimeFor var lo hi body
      else .comptimeFor var lo hi (substStmt x v body)
  | .bakeLut off vals => .bakeLut off (substExprList x v vals)
  | .ifStmt c t e =>
      .ifStmt (substExpr x v c) (substStmt x v t) (substStmt x v e)
  | .whileStmt c b => .whileStmt (substExpr x v c) (substStmt x v b)
  | .matchStmt s arms d =>
      .matchStmt (substExpr x v s) (substArmList x v arms)
        (substStmt x v d)
  | .catchBreak b ob =>
      .catchBreak (substStmt x v b) (substStmt x v ob)
  | .returnStmt e => .returnStmt (substExpr x v e)
  | s => s

def substArmList (x : String) (v : BitVec 128) : ArmList → ArmList
  | .nil => .nil
  | .cons t b rest => .cons t (substStmt x v b) (substArmList x v rest)
end

/-- Unroll `count` iterations with a break flag: iteration `i`
    runs only while the flag is still 0; a `break` in the body sets
    the flag (via `catchBreak`) and stops later iterations, matching
    the runtime `while` semantics of `comptimeFor`. The loop variable
    is assigned `i` before each iteration (the checker forbids the
    body from assigning it, so substitution of reads is sound). -/
def unrollWithFlag (var flag : String) : Nat → Nat → CoreStmt → CoreStmt
  | 0, _, _ => .skip
  | count + 1, start, body =>
      .seq (.ifStmt (.binop .i64 .eq (.var flag) (.lit .i64 0))
        (.seq (.assign var (.lit .i64 (BitVec.ofNat 128 start)))
          (.catchBreak (substStmt var (BitVec.ofNat 128 start) body)
            (.assign flag (.lit .i64 1))))
        .skip)
        (unrollWithFlag var flag count (start + 1) body)

/- Replace sizeOf/alignOf/offsetOf queries by exact integer
    literals from the canonical ABI. Fails on invalid field offsets. -/
mutual
def rewriteExpr : CoreExpr → Option CoreExpr
  | .sizeOfE ty => some (.lit .i64 (BitVec.ofNat 128 ty.sizeOf))
  | .alignOfE ty => some (.lit .i64 (BitVec.ofNat 128 ty.alignOf))
  | .offsetOfE fs idx =>
      (offsetOf fs idx).map (fun o => .lit .i64 (BitVec.ofNat 128 o))
  | .binop ty op a b =>
      (rewriteExpr a).bind (fun a' =>
        (rewriteExpr b).map (fun b' => .binop ty op a' b'))
  | .unop ty op a =>
      (rewriteExpr a).map (fun a' => .unop ty op a')
  | .loadE seg idx ty =>
      (rewriteExpr idx).map (fun idx' => .loadE seg idx' ty)
  | .laneE op a b =>
      (rewriteExpr a).bind (fun a' =>
        (rewriteExpr b).map (fun b' => .laneE op a' b'))
  | .castE ty a => (rewriteExpr a).map (fun a' => .castE ty a')
  | .enumMk ty tag p =>
      (rewriteExpr p).map (fun p' => .enumMk ty tag p')
  | .structMk ty fs =>
      (rewriteExprList fs).map (fun fs' => .structMk ty fs')
  | e => some e

def rewriteExprList : ExprList → Option ExprList
  | .nil => some .nil
  | .cons e rest =>
      (rewriteExpr e).bind (fun e' =>
        (rewriteExprList rest).map (fun rest' => .cons e' rest'))
end

/-- Evaluate closed compile-time arguments (empty env, default memory). -/
def evalClosedArgs (args : ExprList) :
    Option (List Val × CovMask) :=
  evalExprList .pure [] [] defaultMem args

/-- Pack 4-bit values two per byte (low nibble first). -/
def packLut4 : List Nat → List Nat
  | [] => []
  | [v] => [v % 16]
  | v :: w :: rest => ((v % 16) + 16 * (w % 16)) :: packLut4 rest

mutual
/-- Elaborate match arms, returning the total budget charge. -/
def elaborateArmList (prog : CoreProg) (depth budget : Nat)
    (tbl : List Nat) (arms : ArmList) :
    Option (ArmList × List Nat × Nat) :=
  match depth, budget, tbl, arms with
  | _, _, tbl, .nil => some (.nil, tbl, 0)
  | depth, budget, tbl, .cons t b rest =>
      (elaborateStmt prog depth budget tbl b).bind
        (fun (b', tbl', c1) =>
          (elaborateArmList prog depth budget tbl' rest).map
            (fun (rest', tbl'', c2) =>
              (.cons t b' rest', tbl'', c1 + c2)))
termination_by (budget, armsSize arms)
decreasing_by
  all_goals
    first
      | (apply Prod.Lex.left _; omega)
      | (apply Prod.Lex.right _; simp [armsSize]; omega)

/-- Eliminate compile-time constructs from one statement, threading
    the nesting depth (for fresh unrolling flags), the baked-table
    accumulator, and returning the budget charge consumed: each
    unrolled `comptime_for` iteration costs 1 (charged per
    elaborated copy, so nesting multiplies) and each
    `assignComptime` costs 1 plus is evaluated with the full
    `comptimeFuel` as its `evalPure` fuel cap (the plan's
    per-evaluation fuel). A statement whose charge would exceed
    its budget is rejected (`none`). -/
def elaborateStmt (prog : CoreProg) (depth budget : Nat)
    (tbl : List Nat) (stmt : CoreStmt) :
    Option (CoreStmt × List Nat × Nat) :=
  match depth, budget, tbl, stmt with
  | _, _, tbl, .skip => some (.skip, tbl, 0)
  | depth, budget, tbl, .seq a b =>
      (elaborateStmt prog depth budget tbl a).bind (fun (a', tbl', ca) =>
        (elaborateStmt prog depth budget tbl' b).bind
          (fun (b', tbl'', cb) =>
            if ca + cb ≤ budget then
              some (.seq a' b', tbl'', ca + cb)
            else none))
  | _, _budget, tbl, .assign name e =>
      (rewriteExpr e).map (fun e' => (.assign name e', tbl, 0))
  | _, _budget, tbl, .store slice idx ty e =>
      (rewriteExpr idx).bind (fun idx' =>
        (rewriteExpr e).map (fun e' =>
          (.store slice idx' ty e', tbl, 0)))
  | _, _budget, tbl, .callStmt fn args res =>
      match lookupFn prog fn with
      | some f =>
          if f.isComptime then none
          else (rewriteExprList args).map (fun args' =>
            (.callStmt fn args' res, tbl, 0))
      | none =>
          (rewriteExprList args).map (fun args' =>
            (.callStmt fn args' res, tbl, 0))
  | _, 0, _, .assignComptime _ _ _ => none
  | _, _budget + 1, tbl, .assignComptime name fn args =>
      match lookupFn prog fn with
      | none => none
      | some callee =>
          if !callee.isComptime || !(callee.kind = .pure) ||
              !callee.retTy.isScalar ||
              loadsInCallGraph prog (prog.fns.length + 1) callee.body
            then none
          else
            (evalClosedArgs args).bind (fun (vals, _) =>
              match evalPure prog fn vals defaultMem comptimeFuel with
              | some (.scalar bits) =>
                  if (Val.maskToWidth callee.retTy.scalarWidth bits).toNat
                      == bits.toNat then
                    some (.assign name (.lit callee.retTy bits), tbl, 1)
                  else none
              | _ => none)
  | depth, budget, tbl, .comptimeFor var lo hi body =>
      if hi < lo then
        if lo < 2 ^ 63 then
          some (.assign var (.lit .i64 (BitVec.ofNat 128 lo)), tbl, 0)
        else none
      else if hi = lo then
        if hi < 2 ^ 63 then
          some (.seq (.assign (cfFlagFor depth) (.lit .i64 0))
            (.seq .skip
              (.ifStmt (.binop .i64 .eq (.var (cfFlagFor depth))
                  (.lit .i64 0))
                (.assign var (.lit .i64 (BitVec.ofNat 128 hi))) .skip)),
            tbl, 0)
        else none
      else if 2 ^ 63 ≤ hi then none
      else if hi - lo > budget then none
      else
        let form : CoreStmt :=
          .seq (.assign (cfFlagFor depth) (.lit .i64 0))
            (.seq (unrollWithFlag var (cfFlagFor depth) (hi - lo) lo body)
              (.ifStmt (.binop .i64 .eq (.var (cfFlagFor depth))
                  (.lit .i64 0))
                (.assign var (.lit .i64 (BitVec.ofNat 128 hi))) .skip))
        (elaborateStmt prog (depth + 1) (budget - (hi - lo)) tbl form).map
          (fun (form', tbl', fc) => (form', tbl', (hi - lo) + fc))
  | _, _budget, tbl, .bakeLut off vals =>
      (evalClosedArgs vals).bind (fun (vs, _) =>
        if vs.any (fun v => !(v matches .scalar _)) then none
        else
          let nums := vs.map (fun v => match v with
            | .scalar b => b.toNat
            | _ => 0)
          if nums.any (fun n => 16 ≤ n) then none
          else
            let packed := packLut4 nums
            if tbl.length < off + packed.length then none
            else
              some (.skip,
                tbl.take off ++ packed ++
                  tbl.drop (off + packed.length), 0))
  | depth, budget, tbl, .ifStmt cond t e =>
      (rewriteExpr cond).bind (fun cond' =>
        (elaborateStmt prog depth budget tbl t).bind
          (fun (t', tbl', ct) =>
            (elaborateStmt prog depth budget tbl' e).bind
              (fun (e', tbl'', ce) =>
                if ct + ce ≤ budget then
                  some (.ifStmt cond' t' e', tbl'', ct + ce)
                else none)))
  | depth, budget, tbl, .whileStmt cond body =>
      (rewriteExpr cond).bind (fun cond' =>
        (elaborateStmt prog depth budget tbl body).map
          (fun (body', tbl', cb) => (.whileStmt cond' body', tbl', cb)))
  | depth, budget, tbl, .matchStmt scrut arms d =>
      (rewriteExpr scrut).bind (fun scrut' =>
        (elaborateArmList prog depth budget tbl arms).bind
          (fun (arms', tbl', ca) =>
            (elaborateStmt prog depth budget tbl' d).bind
              (fun (d', tbl'', cd) =>
                if ca + cd ≤ budget then
                  some (.matchStmt scrut' arms' d', tbl'', ca + cd)
                else none)))
  | depth, budget, tbl, .catchBreak b ob =>
      (elaborateStmt prog depth budget tbl b).bind (fun (b', tbl', cb) =>
        (elaborateStmt prog depth budget tbl' ob).bind
          (fun (ob', tbl'', co) =>
            if cb + co ≤ budget then
              some (.catchBreak b' ob', tbl'', cb + co)
            else none))
  | _, _budget, tbl, .breakStmt => some (.breakStmt, tbl, 0)
  | _, _budget, tbl, .returnStmt e =>
      (rewriteExpr e).map (fun e' => (.returnStmt e', tbl, 0))
termination_by (budget, stmtSize stmt)
decreasing_by
  all_goals
    first
      | (apply Prod.Lex.left _; omega)
      | (apply Prod.Lex.right _; simp [stmtSize] <;> omega)
end

def elaborateFns : CoreProg → List CoreFn → Nat → List Nat →
    Option (List CoreFn × List Nat × Nat)
  | _, [], _, tbl => some ([], tbl, 0)
  | prog, f :: rest, budget, tbl =>
      (elaborateStmt prog 0 budget tbl f.body).bind
        (fun (body', tbl', c) =>
          (elaborateFns prog rest (budget - c) tbl').map
            (fun (rest', tbl'', c2) =>
              let extraLocals :=
                ((comptimeForVars f.body).map (fun v => (v, Ty.i64)) ++
                  (List.range (comptimeDepth f.body + 1)).map
                    (fun d => (cfFlagFor d, Ty.i64))).filter
                  (fun p => !f.locals.contains p && !f.params.contains p)
              ({ f with body := body', locals := f.locals ++ extraLocals } :: rest', tbl'', c + c2)))

/-- Lower all compile-time constructs: `@comptime` calls (via the
    runtime `evalPure` at the frozen `comptimeFuel` cap),
    `comptime_for` unrolling (depth-indexed break flag, per-iteration
    budget charges), `@bake_lut4` table bytes (also how `@init`
    bodies contribute table bytes), and size/align/offset queries.
    The table starts from the program's existing `tableBytes`, so
    elaboration is idempotent on baked data. Returns `none` when
    the comptime budget is exhausted or a compile-time evaluation
    fails — every compiler rejects alike. Restrictions (enforced
    here and by the checker): comptime call arguments must be
    closed (evaluate in the empty environment — loop variables
    become literals through unrolling before nested calls are
    elaborated), callees must be `@pure`, buffer-free, with scalar
    return type, and `comptime_for` bodies must not assign the loop
    variable, any flag variable, or bind the same loop variable in
    a nested `comptime_for`. Note: elaborated `comptimeFor`s emit
    no loop-coverage bits (they no longer exist at runtime); their
    iteration counts are accounted by budget charges instead. -/
def elaborateComptime (prog : CoreProg) :
    Option (CoreProg × ByteArray) :=
  (elaborateFns prog prog.fns comptimeFuel
    ((byteList (paddedTable prog.tableBytes)).map UInt8.toNat)).map
    (fun (fns, tbl, _) =>
      (⟨fns, ofBytesList (tbl.map UInt8.ofNat)⟩,
        ofBytesList (tbl.map UInt8.ofNat)))

/-! Staging soundness. -/

/- All size/align/offset query results in `e` fit in 64 bits. -/
mutual
def exprSizeBounded : CoreExpr → Bool
  | .sizeOfE ty => decide (ty.sizeOf < 2 ^ 64)
  | .alignOfE ty => decide (ty.alignOf < 2 ^ 64)
  | .offsetOfE fs _ => decide ((Ty.structTy fs).sizeOf < 2 ^ 64)
  | .binop _ _ a b => exprSizeBounded a && exprSizeBounded b
  | .unop _ _ a => exprSizeBounded a
  | .loadE _ idx _ => exprSizeBounded idx
  | .laneE _ a b => exprSizeBounded a && exprSizeBounded b
  | .castE _ a => exprSizeBounded a
  | .enumMk _ _ p => exprSizeBounded p
  | .structMk _ fs => exprListSizeBounded fs
  | _ => true

def exprListSizeBounded : ExprList → Bool
  | .nil => true
  | .cons e rest => exprSizeBounded e && exprListSizeBounded rest
end

theorem maskToWidth_64_ofNat {s : Nat} (hs : s < 2 ^ 64) :
    Val.maskToWidth 64 (BitVec.ofNat 128 s) = BitVec.ofNat 128 s := by
  unfold Val.maskToWidth
  rw [BitVec.toNat_ofNat]
  have h1 : s % 2 ^ 128 = s :=
    Nat.mod_eq_of_lt (Nat.lt_of_lt_of_le hs (by decide))
  rw [h1, Nat.mod_eq_of_lt hs]

theorem fieldAt_of_offsetFrom_some : ∀ (fs : TyList) (idx acc o : Nat),
    offsetFrom fs idx acc = some o → ∃ f, fieldAt fs idx = some f
  | .nil, _, _, _, h => by simp [offsetFrom] at h
  | .cons f _, 0, _, _, _ => ⟨f, rfl⟩
  | .cons _ rest, n + 1, acc, o, h => by
      simp only [offsetFrom] at h
      obtain ⟨f, hf⟩ := fieldAt_of_offsetFrom_some rest n _ o h
      exact ⟨f, hf⟩

mutual
theorem rewriteExprList_sound : ∀ (es : ExprList),
    exprListSizeBounded es = true → ∀ es',
    rewriteExprList es = some es' → ∀ kind slices env mem,
    evalExprList kind slices env mem es' =
      evalExprList kind slices env mem es
  | .nil, _, _, h, kind, slices, env, mem => by
      simp [rewriteExprList] at h
      rw [h]
  | .cons e rest, hb, es', h, kind, slices, env, mem => by
      simp only [exprListSizeBounded, Bool.and_eq_true_iff] at hb
      simp only [rewriteExprList] at h
      cases he : rewriteExpr e with
      | none => simp [he] at h
      | some e' =>
          cases hr : rewriteExprList rest with
          | none => simp [he, hr] at h
          | some rest' =>
              simp [he, hr] at h
              subst h
              simp only [evalExprList]
              rw [rewriteExpr_sound e hb.1 e' he kind slices env mem,
                rewriteExprList_sound rest hb.2 rest' hr kind slices
                  env mem]

theorem rewriteExpr_sound : ∀ (e : CoreExpr),
    exprSizeBounded e = true → ∀ e',
    rewriteExpr e = some e' → ∀ kind slices env mem,
    evalExpr kind slices env mem e' = evalExpr kind slices env mem e
  | .lit ty v, _, e', h, kind, slices, env, mem => by
      simp [rewriteExpr] at h
      rw [h]
  | .var name, _, e', h, kind, slices, env, mem => by
      simp [rewriteExpr] at h
      rw [h]
  | .sizeOfE ty, hb, e', h, kind, slices, env, mem => by
      simp only [exprSizeBounded, decide_eq_true_eq] at hb
      simp [rewriteExpr] at h
      subst h
      simp only [evalExpr]
      rw [show Val.ofTy .i64 (BitVec.ofNat 128 ty.sizeOf) =
          some (.scalar (BitVec.ofNat 128 ty.sizeOf)) from by
        simp [Val.ofTy, Ty.scalarWidth, maskToWidth_64_ofNat hb]]
  | .alignOfE ty, hb, e', h, kind, slices, env, mem => by
      simp only [exprSizeBounded, decide_eq_true_eq] at hb
      simp [rewriteExpr] at h
      subst h
      simp only [evalExpr]
      rw [show Val.ofTy .i64 (BitVec.ofNat 128 ty.alignOf) =
          some (.scalar (BitVec.ofNat 128 ty.alignOf)) from by
        simp [Val.ofTy, Ty.scalarWidth, maskToWidth_64_ofNat hb]]
  | .offsetOfE fs idx, hb, e', h, kind, slices, env, mem => by
      simp only [exprSizeBounded, decide_eq_true_eq] at hb
      simp [rewriteExpr] at h
      cases ho : offsetOf fs idx with
      | none => simp [ho] at h
      | some o =>
          simp [ho] at h
          subst h
          have ho_lt : o < 2 ^ 64 := by
            obtain ⟨f, hf⟩ := fieldAt_of_offsetFrom_some fs idx 0 o ho
            have hle := offsetOf_field_within_struct fs idx f hf o ho
            have h1 : o ≤ (Ty.structTy fs).sizeOf :=
              Nat.le_trans (Nat.le_add_right o f.sizeOf) hle
            omega
          simp only [evalExpr]
          rw [ho, show Val.ofTy .i64 (BitVec.ofNat 128 o) =
              some (.scalar (BitVec.ofNat 128 o)) from by
            simp [Val.ofTy, Ty.scalarWidth, maskToWidth_64_ofNat ho_lt]]
          rfl
  | .binop ty op a b, hb, e', h, kind, slices, env, mem => by
      simp only [exprSizeBounded, Bool.and_eq_true_iff] at hb
      simp only [rewriteExpr] at h
      cases ha : rewriteExpr a with
      | none => simp [ha] at h
      | some a' =>
          cases hb2 : rewriteExpr b with
          | none => simp [ha, hb2] at h
          | some b' =>
              simp [ha, hb2] at h
              subst h
              simp only [evalExpr]
              rw [rewriteExpr_sound a hb.1 a' ha kind slices env mem,
                rewriteExpr_sound b hb.2 b' hb2 kind slices env mem]
  | .unop ty op a, hb, e', h, kind, slices, env, mem => by
      simp only [exprSizeBounded] at hb
      simp only [rewriteExpr] at h
      cases ha : rewriteExpr a with
      | none => simp [ha] at h
      | some a' =>
          simp [ha] at h
          subst h
          simp only [evalExpr]
          rw [rewriteExpr_sound a hb a' ha kind slices env mem]
  | .loadE seg idx ty, hb, e', h, kind, slices, env, mem => by
      simp only [exprSizeBounded] at hb
      simp only [rewriteExpr] at h
      cases ha : rewriteExpr idx with
      | none => simp [ha] at h
      | some idx' =>
          simp [ha] at h
          subst h
          simp only [evalExpr]
          rw [rewriteExpr_sound idx hb idx' ha kind slices env mem]
  | .laneE op a b, hb, e', h, kind, slices, env, mem => by
      simp only [exprSizeBounded, Bool.and_eq_true_iff] at hb
      simp only [rewriteExpr] at h
      cases ha : rewriteExpr a with
      | none => simp [ha] at h
      | some a' =>
          cases hb2 : rewriteExpr b with
          | none => simp [ha, hb2] at h
          | some b' =>
              simp [ha, hb2] at h
              subst h
              simp only [evalExpr]
              rw [rewriteExpr_sound a hb.1 a' ha kind slices env mem,
                rewriteExpr_sound b hb.2 b' hb2 kind slices env mem]
  | .castE ty a, hb, e', h, kind, slices, env, mem => by
      simp only [exprSizeBounded] at hb
      simp only [rewriteExpr] at h
      cases ha : rewriteExpr a with
      | none => simp [ha] at h
      | some a' =>
          simp [ha] at h
          subst h
          simp only [evalExpr]
          rw [rewriteExpr_sound a hb a' ha kind slices env mem]
  | .enumMk ty tag p, hb, e', h, kind, slices, env, mem => by
      simp only [exprSizeBounded] at hb
      simp only [rewriteExpr] at h
      cases ha : rewriteExpr p with
      | none => simp [ha] at h
      | some p' =>
          simp [ha] at h
          subst h
          simp only [evalExpr]
          rw [rewriteExpr_sound p hb p' ha kind slices env mem]
  | .structMk ty fs, hb, e', h, kind, slices, env, mem => by
      simp only [exprSizeBounded] at hb
      simp only [rewriteExpr] at h
      cases ha : rewriteExprList fs with
      | none => simp [ha] at h
      | some fs' =>
          simp [ha] at h
          subst h
          simp only [evalExpr]
          rw [rewriteExprList_sound fs hb fs' ha kind slices env mem]

end

/-- Elaboration of an `assignComptime` with a successful comptime
    evaluation rewrites it to the literal assignment carrying the
    evaluated value (charge 1). -/
theorem elaborateStmt_assignComptime {prog : CoreProg} {f : CoreFn}
    {tbl : List Nat} {name fn : String} {args : ExprList}
    {vals : List Val} {c0 : CovMask} {bits : BitVec 128}
    (hfn : lookupFn prog fn = some f)
    (hcomp : f.isComptime = true)
    (hkind : f.kind = .pure)
    (hret : f.retTy.isScalar = true)
    (hload : loadsInCallGraph prog (prog.fns.length + 1) f.body = false)
    (hnorm : Val.maskToWidth f.retTy.scalarWidth bits = bits)
    (hargs : evalExprList .pure [] [] defaultMem args =
      some (vals, c0))
    (hval : evalPure prog fn vals defaultMem comptimeFuel =
      some (.scalar bits)) :
    elaborateStmt prog 0 comptimeFuel tbl (.assignComptime name fn args) =
      some (.assign name (.lit f.retTy bits), tbl, 1) := by
  have hval' : evalPure prog fn vals defaultMem 100000 =
      some (.scalar bits) := hval
  simp [elaborateStmt, evalClosedArgs, hfn, hcomp, hkind, hret, hload, hnorm, hargs,
    hval', comptimeFuel]

/-- A pure `@comptime` function whose body is a single return
    evaluates, at fuel `fuel+1`, exactly the runtime expression
    evaluation — comptime and runtime agree by construction. -/
theorem evalPure_returnStmt {prog : CoreProg} {f : CoreFn}
    {fn : String} {args : List Val} {mem : Mem} {fuel : Nat}
    {e : CoreExpr}
    (hfn : lookupFn prog fn = some f)
    (hbody : f.body = .returnStmt e) :
    evalPure prog fn args mem (fuel + 1) =
      (evalExpr f.kind f.slices (envInit f args) mem e).map Prod.fst := by
  cases he : evalExpr f.kind f.slices (envInit f args) mem e <;>
    simp [evalPure, evalStmt, hfn, hbody, he]

/-- Staging soundness for `@comptime` calls: running the elaborated
    literal assignment and running the original `assignComptime`
    statement at the comptime fuel produce the same environment
    binding and (for a memory-pure callee run) the same memory. -/
theorem staging_sound_assignComptime {prog : CoreProg} {f : CoreFn}
    {name fn : String} {args : ExprList} {vals : List Val}
    {c0 : CovMask} {bits : BitVec 128} {e2 : Env} {c2 : CovMask}
    (hfn : lookupFn prog fn = some f)
    (hcomp : f.isComptime = true)
    (hret : f.retTy.isScalar = true)
    (hnorm : Val.maskToWidth f.retTy.scalarWidth bits = bits)
    (hargs : evalExprList .pure [] [] defaultMem args =
      some (vals, c0))
    (hcallee : evalStmt prog comptimeFuel f.kind f.slices
        (envInit f vals) defaultMem f.body =
      some (e2, defaultMem, c2, .returnF (.scalar bits))) :
    evalStmt prog (comptimeFuel + 1) .pure [] [] defaultMem
        (.assignComptime name fn args) =
      some ((name, .scalar bits) :: [], defaultMem, c0 ||| c2, .normal) ∧
    evalStmt prog (comptimeFuel + 1) .pure [] [] defaultMem
        (.assign name (.lit f.retTy bits)) =
      some ((name, .scalar bits) :: [], defaultMem, 0, .normal) := by
  constructor
  · simp [evalStmt, hfn, hcomp, hargs, hcallee, List.append_nil, envSet]
  · have hexpr : evalExpr .pure [] [] defaultMem (.lit f.retTy bits) =
        some (.scalar bits, 0) := by
      cases hty : f.retTy <;> rw [hty] at hnorm hret <;>
        simp [Ty.isScalar] at hret
      all_goals simp [evalExpr, Val.ofTy, Ty.scalarWidth]
      all_goals exact hnorm
    simp [evalStmt, hexpr, envSet]

/-- End-to-end staging for one comptime assignment: the elaborated
    literal assignment and the original runtime `assignComptime`
    agree on the resulting environment binding and memory. -/
theorem elaborate_assignComptime_sound {prog : CoreProg} {f : CoreFn}
    {tbl : List Nat} {name fn : String} {args : ExprList}
    {vals : List Val} {c0 : CovMask} {bits : BitVec 128} {e2 : Env}
    {c2 : CovMask}
    (hfn : lookupFn prog fn = some f)
    (hcomp : f.isComptime = true)
    (hkind : f.kind = .pure)
    (hret : f.retTy.isScalar = true)
    (hnorm : Val.maskToWidth f.retTy.scalarWidth bits = bits)
    (hload : loadsInCallGraph prog (prog.fns.length + 1) f.body = false)
    (hargs : evalExprList .pure [] [] defaultMem args =
      some (vals, c0))
    (hcallee : evalStmt prog comptimeFuel f.kind f.slices
        (envInit f vals) defaultMem f.body =
      some (e2, defaultMem, c2, .returnF (.scalar bits))) :
    ∀ (stmt' : CoreStmt) (tbl' : List Nat)
      (r1 r2 : Env × Mem × CovMask × Flow),
      elaborateStmt prog 0 comptimeFuel tbl
          (.assignComptime name fn args) =
        some (stmt', tbl', 1) →
      evalStmt prog (comptimeFuel + 1) .pure [] [] defaultMem
          (.assignComptime name fn args) = some r1 →
      evalStmt prog (comptimeFuel + 1) .pure [] [] defaultMem stmt' =
        some r2 →
      r1.1 = r2.1 ∧ r1.2.1 = r2.2.1 := by
  intro stmt' tbl' r1 r2 helab h1 h2
  have hval : evalPure prog fn vals defaultMem comptimeFuel =
      some (.scalar bits) := by
    simp [evalPure, hfn, hcallee]
  have hform : elaborateStmt prog 0 comptimeFuel tbl
        (.assignComptime name fn args) =
      some (.assign name (.lit f.retTy bits), tbl, 1) :=
    elaborateStmt_assignComptime hfn hcomp hkind hret hload hnorm hargs
      hval
  rw [hform] at helab
  simp only [Option.some.injEq, Prod.mk.injEq] at helab
  obtain ⟨rfl, _, _⟩ := helab
  obtain ⟨hstmt1, hstmt2⟩ := staging_sound_assignComptime hfn hcomp
    hret hnorm hargs hcallee
  rw [hstmt1] at h1
  rw [hstmt2] at h2
  injection h1 with h1'
  injection h2 with h2'
  rw [← h1', ← h2']
  exact ⟨rfl, rfl⟩

theorem evalPure_fuel_zero {prog : CoreProg} {fn : String}
    {args : List Val} {mem : Mem} :
    evalPure prog fn args mem 0 = none := by
  cases hfn : lookupFn prog fn with
  | none => simp [evalPure, hfn]
  | some f => simp [evalPure, hfn, evalStmt]

def fuelRejectFn : CoreFn where
  name := "g"
  kind := .pure
  isComptime := true
  params := []
  locals := []
  slices := []
  body := .comptimeFor "i" 0 (comptimeFuel + 1) .skip
  retTy := .void

def fuelRejectProg : CoreProg where
  fns := [fuelRejectFn]
  tableBytes := ofBytesList []

theorem elaborateComptime_fuel_reject :
    elaborateComptime fuelRejectProg = none := by
  simp [elaborateComptime, elaborateFns, elaborateStmt, fuelRejectProg,
    fuelRejectFn, comptimeFuel]

#print axioms elaborateStmt_assignComptime
#print axioms staging_sound_assignComptime
#print axioms rewriteExpr_sound
#print axioms evalPure_returnStmt

end WrelaSpec
