/-
  WrelaSpec.CompileDevSound — universal forward simulation proof for the
  certified baseline (`Dev`) compiler (`compileDev_sound` &
  `compileDev_sound_step`) across the full post-comptime well-typed
  `CoreAST`.
-/
import WrelaSpec.CompileDevSteps

namespace WrelaSpec

/-! ## 1. Universal post-comptime well-typedness (`RuntimeProgOk`) -/

mutual
def isValueTy : Ty → Bool
  | .sliceTy _ _ => false
  | .structTy fs => isValueTyList fs
  | .enumTy n ps => enumWF n && decide (0 < n) && (TyList.length ps == n) && isValueTyList ps
  | _ => true

def isValueTyList : TyList → Bool
  | .nil => true
  | .cons t ts => isValueTy t && isValueTyList ts
end

def isScalarOrVecTy (ty : Ty) : Bool :=
  ty.isScalar || ty == .v128

mutual
def runtimeExprOk (scope : Scope) : CoreExpr → Bool
  | .lit ty _ => ty.isScalar || ty == .v128 || ty == .void
  | .var name => scopeHas scope name
  | .sizeOfE ty => decide (ty.sizeOf < 2 ^ 64)
  | .alignOfE ty => decide (ty.alignOf < 2 ^ 64)
  | .offsetOfE fs idx =>
      match offsetOf fs idx with
      | some o => decide (o < 2 ^ 64)
      | none => false
  | .binop ty op a b =>
      (ty.isScalar || (ty == .v128 && (op == .band || op == .bor || op == .bxor))) &&
      (typeOfExpr scope a == some ty) &&
      (typeOfExpr scope b == some ty) &&
      runtimeExprOk scope a && runtimeExprOk scope b
  | .unop ty _ a =>
      ty.isScalar && (typeOfExpr scope a == some ty) && runtimeExprOk scope a
  | .loadE _ idx ty =>
      isScalarOrVecTy ty &&
      (match typeOfExpr scope idx with | some t => isScalarOrVecTy t | none => false) &&
      runtimeExprOk scope idx
  | .laneE op a b =>
      match op with
      | .satAdd8 | .satSub8 | .satUAdd8 | .satUSub8
      | .satAdd16 | .satSub16 | .satUAdd16 | .satUSub16
      | .swizzle | .dotI16 =>
          (typeOfExpr scope a == some .v128) &&
          (typeOfExpr scope b == some .v128) &&
          runtimeExprOk scope a && runtimeExprOk scope b
      | .shl8 | .shr8 | .shrS8 | .shl16 | .shr16 | .shrS16
      | .insert8 _ | .insert16 _ =>
          (typeOfExpr scope a == some .v128) &&
          (match typeOfExpr scope b with | some t => isScalarOrVecTy t | none => false) &&
          runtimeExprOk scope a && runtimeExprOk scope b
      | .splat8 | .splat16 =>
          (match typeOfExpr scope a with | some t => isScalarOrVecTy t | none => false) &&
          runtimeExprOk scope a &&
          (match typeOfExpr scope b with | some t => isScalarOrVecTy t | none => false) &&
          runtimeExprOk scope b
      | .popcnt8 | .extract8 _ | .extract16 _ =>
          (typeOfExpr scope a == some .v128) && runtimeExprOk scope a &&
          (match typeOfExpr scope b with | some t => isScalarOrVecTy t | none => false) &&
          runtimeExprOk scope b
  | .castE ty a =>
      (ty.isScalar || ty == .v128 || ty == .void) &&
      (match typeOfExpr scope a with | some t => isScalarOrVecTy t | none => false) &&
      runtimeExprOk scope a
  | .enumMk ty tag p =>
      match ty with
      | .enumTy n ps =>
          decide (tag < n) && decide (tag < 2 ^ 32) &&
          (match fieldAt ps tag with
           | some pt => typeOfExpr scope p == some pt
           | none => false) &&
          runtimeExprOk scope p
      | _ => false
  | .structMk ty fields =>
      match ty with
      | .structTy fs => runtimeExprListTyped scope fs fields
      | _ => false

def runtimeExprListTyped (scope : Scope) : TyList → ExprList → Bool
  | .nil, .nil => true
  | .cons t ts, .cons e es =>
      (typeOfExpr scope e == some t) && runtimeExprOk scope e &&
      runtimeExprListTyped scope ts es
  | _, _ => false
end

def runtimeArgsTyped (scope : Scope) : List (String × Ty) → ExprList → Bool
  | [], .nil => true
  | (_, t) :: ps, .cons e es =>
      (typeOfExpr scope e == some t) && runtimeExprOk scope e &&
      runtimeArgsTyped scope ps es
  | _, _ => false

mutual
def runtimeStmtOk (prog : CoreProg) (scope : Scope) (retTy : Ty)
    (inLoop : Bool) : CoreStmt → Bool
  | .skip | .bakeLut _ _ => true
  | .seq a b =>
      runtimeStmtOk prog scope retTy inLoop a &&
      runtimeStmtOk prog scope retTy inLoop b
  | .assign name e =>
      scopeHas scope name &&
      (typeOfExpr scope e == scopeTy scope name) &&
      runtimeExprOk scope e
  | .store _ idx ty e =>
      isScalarOrVecTy ty &&
      (match typeOfExpr scope idx with | some t => isScalarOrVecTy t | none => false) &&
      (typeOfExpr scope e == some ty) &&
      runtimeExprOk scope idx && runtimeExprOk scope e
  | .ifStmt cond t e =>
      (match typeOfExpr scope cond with | some ty => isScalarOrVecTy ty | none => false) &&
      runtimeExprOk scope cond &&
      runtimeStmtOk prog scope retTy inLoop t &&
      runtimeStmtOk prog scope retTy inLoop e
  | .whileStmt cond body =>
      (match typeOfExpr scope cond with | some ty => isScalarOrVecTy ty | none => false) &&
      runtimeExprOk scope cond &&
      runtimeStmtOk prog scope retTy true body
  | .breakStmt => inLoop
  | .matchStmt scrut arms defS =>
      (match typeOfExpr scope scrut with
       | some (.enumTy _ _) => true
       | some ty => ty.isScalar
       | none => false) &&
      runtimeExprOk scope scrut &&
      runtimeArmsOk prog scope retTy inLoop arms &&
      runtimeStmtOk prog scope retTy inLoop defS
  | .callStmt fn args result =>
      match lookupFn prog fn with
      | some callee =>
          !callee.isComptime &&
          (scopeTy scope result == some callee.retTy) &&
          runtimeArgsTyped scope callee.params args
      | none => false
  | .catchBreak body onBreak =>
      runtimeStmtOk prog scope retTy true body &&
      runtimeStmtOk prog scope retTy inLoop onBreak
  | .returnStmt e =>
      (typeOfExpr scope e == some retTy) && runtimeExprOk scope e
  | .assignComptime _ _ _ | .comptimeFor _ _ _ _ => false

def runtimeArmsOk (prog : CoreProg) (scope : Scope) (retTy : Ty)
    (inLoop : Bool) : ArmList → Bool
  | .nil => true
  | .cons tag body rest =>
      decide (tag < 2 ^ 32) &&
      runtimeStmtOk prog scope retTy inLoop body &&
      runtimeArmsOk prog scope retTy inLoop rest
end

mutual
def definitelyReturns : CoreStmt → Bool
  | .returnStmt _ => true
  | .seq a b => definitelyReturns a || definitelyReturns b
  | .ifStmt _ t e => definitelyReturns t && definitelyReturns e
  | .matchStmt _ arms d => definitelyReturnsArms arms && definitelyReturns d
  | _ => false

def definitelyReturnsArms : ArmList → Bool
  | .nil => true
  | .cons _ b rest => definitelyReturns b && definitelyReturnsArms rest
end

/-- Well-formedness and certification precondition for post-comptime `.Wrela`
    programs compiled by `compileDev`:
    * passes `checkProg` (slice disjointness, capability/kind rules, AST checks);
    * respects the explicit proof-budget ceiling `progSize prog ≤ L.maxAstNodes` (`16384` in `defaultMicro`);
    * has pairwise-distinct function names AND valid distinct non-`"memory"`
      ASCII/UTF-8 sanitized export names (`ExportNamesOk prog`, preventing
      Wasmtime duplicate-export / invalid-UTF-8 rejections);
    * every function has duplicate-free parameter+local names, value-typed
      locals and return type (`isValueTy`), definite return on non-`void`
      functions (`f.retTy == .void || definitelyReturns f.body`), and
      post-comptime well-typed statements (`runtimeStmtOk`, excluding
      unelaborated `assignComptime`/`comptimeFor`). -/
def RuntimeProgOkLayout (L : MemoryLayout) (prog : CoreProg) : Prop :=
  checkProg prog = true ∧
  progSize prog ≤ L.maxAstNodes ∧
  (prog.fns.map CoreFn.name).Nodup ∧
  ExportNamesOk prog ∧
  ∀ f ∈ prog.fns,
    let scope := f.params ++ f.locals
    (scope.map Prod.fst).Nodup ∧
    (∀ p ∈ scope, isValueTy p.2 = true) ∧
    isValueTy f.retTy = true ∧
    (f.retTy == .void || definitelyReturns f.body) = true ∧
    runtimeStmtOk prog scope f.retTy false f.body = true

abbrev RuntimeProgOk (prog : CoreProg) : Prop :=
  RuntimeProgOkLayout MemoryLayout.defaultMicro prog

/-! ## 2. Locals correspondence invariant (`LocalsMatch`) -/

def LocalsMatch (scope : Scope) (env : Env) (locals : List WVal) : Prop :=
  locals.length = scope.length + 10 ∧
  ∀ (i : Nat) (hi : i < scope.length),
    let p := scope[i]
    ∃ v, envLookup env p.1 = some v ∧ checkTy v p.2 = true ∧
      locals[i]? = some (wasmValOfTy p.2 v)

theorem localsMatch_set_scratch {scope : Scope} {env : Env} {locals : List WVal}
    (hm : LocalsMatch scope env locals) (idx : Nat) (hge : scope.length ≤ idx)
    (w : WVal) :
    LocalsMatch scope env (locals.set idx w) := by
  refine ⟨by rw [List.length_set]; exact hm.1, ?_⟩
  intro i hi
  obtain ⟨v, hlu, hty, hloc⟩ := hm.2 i hi
  refine ⟨v, hlu, hty, ?_⟩
  rw [List.getElem?_set_ne (by omega)]
  exact hloc

theorem nodup_getElem_inj {α : Type} : ∀ {l : List α}, l.Nodup →
    ∀ {i j : Nat} (hi : i < l.length) (hj : j < l.length),
      l[i] = l[j] → i = j
  | [], _, _, _, hi, _, _ => by simp at hi
  | x :: xs, hnd, 0, 0, _, _, _ => rfl
  | x :: xs, hnd, 0, j + 1, _, hj, heq => by
      simp only [List.nodup_cons] at hnd
      simp only [List.getElem_cons_zero, List.getElem_cons_succ] at heq
      exact False.elim (hnd.1 (heq ▸ List.getElem_mem (by simp at hj; omega)))
  | x :: xs, hnd, i + 1, 0, hi, _, heq => by
      simp only [List.nodup_cons] at hnd
      simp only [List.getElem_cons_zero, List.getElem_cons_succ] at heq
      exact False.elim (hnd.1 (heq.symm ▸ List.getElem_mem (by simp at hi; omega)))
  | x :: xs, hnd, i + 1, j + 1, hi, hj, heq => by
      simp only [List.nodup_cons] at hnd
      simp only [List.getElem_cons_succ] at heq
      have := nodup_getElem_inj hnd.2 (by simp at hi; omega) (by simp at hj; omega) heq
      omega

theorem nameIndex_nodup_getElem : ∀ (scope : Scope) (name : String) (ty : Ty),
    (scope.map Prod.fst).Nodup →
    scopeTy scope name = some ty →
    ∃ (hi : nameIndex (scope.map Prod.fst) name < scope.length),
      scope[nameIndex (scope.map Prod.fst) name] = (name, ty) := by
  intro scope
  induction scope with
  | nil => intro _ _ _ h; simp [scopeTy] at h
  | cons p ps ih =>
      intro name ty hnd hty
      simp only [List.map_cons, List.nodup_cons] at hnd
      unfold scopeTy at hty
      simp only [List.find?] at hty
      by_cases heq : p.1 == name
      · have hname : p.1 = name := beq_iff_eq.mp heq
        simp only [heq, Option.map_some, Option.some.injEq] at hty
        have hidx : nameIndex ((p :: ps).map Prod.fst) name = 0 := by
          simp only [List.map_cons, nameIndex, heq, ↓reduceIte]
        refine ⟨by rw [hidx]; simp, ?_⟩
        have hge : (p :: ps)[nameIndex ((p :: ps).map Prod.fst) name]'(by rw [hidx]; simp) = p := by
          simp only [hidx, List.getElem_cons_zero]
        rw [hge]; exact Prod.ext hname hty
      · have hne : (p.1 == name) = false := by
          cases hb : (p.1 == name)
          · rfl
          · exact absurd hb heq
        simp only [hne] at hty
        simp only [List.map_cons, nameIndex, hne, Bool.false_eq_true, ↓reduceIte]
        obtain ⟨hi, hget⟩ := ih name ty hnd.2 hty
        exact ⟨by simp; omega, by simpa using hget⟩

theorem envLookup_envSet_eq (env : Env) (name : String) (v : Val) :
    envLookup (envSet env name v) name = some v := by
  simp [envLookup, envSet]

theorem envLookup_envSet_ne (env : Env) (name x : String) (v : Val)
    (hne : name ≠ x) :
    envLookup (envSet env name v) x = envLookup env x := by
  have hbeq : (name == x) = false := beq_false_of_ne hne
  simp [envLookup, envSet, hbeq]

theorem localsMatch_assign {scope : Scope} {env : Env} {locals : List WVal}
    (hm : LocalsMatch scope env locals) (hnd : (scope.map Prod.fst).Nodup)
    (name : String) (ty : Ty) (v : Val)
    (hsty : scopeTy scope name = some ty) (hct : checkTy v ty = true) :
    LocalsMatch scope (envSet env name v)
      (locals.set (nameIndex (scope.map Prod.fst) name) (wasmValOfTy ty v)) := by
  obtain ⟨hi0, hget0⟩ := nameIndex_nodup_getElem scope name ty hnd hsty
  have hlenL := hm.1
  refine ⟨by rw [List.length_set]; exact hlenL, ?_⟩
  intro i hi
  by_cases heq : i = nameIndex (scope.map Prod.fst) name
  · subst heq
    refine ⟨v, ?_, ?_, ?_⟩
    · rw [hget0]; exact envLookup_envSet_eq env name v
    · rw [hget0]; exact hct
    · rw [hget0, List.getElem?_set_self (by omega)]
  · obtain ⟨v', hlu', hct', hloc'⟩ := hm.2 i hi
    have hneName : name ≠ scope[i].1 := by
      intro hsame
      have h1 : (scope.map Prod.fst)[nameIndex (scope.map Prod.fst) name]'(by simp; omega) =
          (scope.map Prod.fst)[i]'(by simp; omega) := by
        simp only [List.getElem_map]
        rw [hget0, hsame]
      have hidxEq := nodup_getElem_inj hnd (by simp; omega) (by simp; omega) h1
      exact heq hidxEq.symm
    refine ⟨v', ?_, hct', ?_⟩
    · rw [envLookup_envSet_ne env name scope[i].1 v hneName]; exact hlu'
    · rw [List.getElem?_set_ne (by omega)]; exact hloc'

mutual
theorem checkTy_zeroValOfTy : ∀ (ty : Ty), isValueTy ty = true →
    checkTy (zeroValOfTy ty) ty = true
  | .i8, _ | .u8, _ | .i16, _ | .u16, _ | .fix16, _ | .q15, _ | .q12, _
  | .bam16, _ | .i32, _ | .i64, _ | .v128, _ | .void, _ => by decide
  | .sliceTy _ _, h => Bool.noConfusion h
  | .structTy fs, h => by
      change checkValList (zeroValList fs) fs = true
      exact checkValList_zeroValList fs h
  | .enumTy n ps, h => by
      simp only [isValueTy, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
      obtain ⟨⟨⟨_, hpos⟩, hlen⟩, hps⟩ := h
      cases ps with
      | nil => simp [TyList.length] at hlen; omega
      | cons p0 rest =>
          simp only [isValueTyList, Bool.and_eq_true] at hps
          change (match fieldAt (.cons p0 rest) 0 with
            | some pt => (0 < n) && checkTy (zeroValOfTy p0) pt
            | none => false) = true
          simp only [fieldAt, Bool.and_eq_true, decide_eq_true_eq]
          exact ⟨hpos, checkTy_zeroValOfTy p0 hps.1⟩

theorem checkValList_zeroValList : ∀ (ts : TyList), isValueTyList ts = true →
    checkValList (zeroValList ts) ts = true
  | .nil, _ => rfl
  | .cons t rest, h => by
      simp only [isValueTyList, Bool.and_eq_true] at h
      change checkTy (zeroValOfTy t) t && checkValList (zeroValList rest) rest = true
      simp only [Bool.and_eq_true]
      exact ⟨checkTy_zeroValOfTy t h.1, checkValList_zeroValList rest h.2⟩
end

theorem checkTy_scalar_lt {b : BitVec 128} {ty : Ty}
    (h : checkTy (.scalar b) ty = true) : b.toNat < 2 ^ ty.scalarWidth := by
  change (!(ty.scalarWidth == 0) &&
    ((Val.maskToWidth ty.scalarWidth b).toNat == b.toNat)) = true at h
  simp only [Bool.and_eq_true, Bool.not_eq_true', beq_eq_false_iff_ne, beq_iff_eq] at h
  have h1 : (Val.maskToWidth ty.scalarWidth b).toNat = b.toNat := h.2
  rw [← h1]
  unfold Val.maskToWidth
  simp only [BitVec.toNat_ofNat]
  have h2 : b.toNat % 2 ^ ty.scalarWidth < 2 ^ ty.scalarWidth :=
    Nat.mod_lt _ (Nat.pow_pos (by decide))
  exact Nat.lt_of_le_of_lt (Nat.mod_le _ _) h2

theorem checkTy_of_lt_width {ty : Ty} {b : BitVec 128}
    (hw : ty.scalarWidth ≠ 0) (hlt : b.toNat < 2 ^ ty.scalarWidth) :
    checkTy (.scalar b) ty = true := by
  change (!(ty.scalarWidth == 0) &&
    ((Val.maskToWidth ty.scalarWidth b).toNat == b.toNat)) = true
  simp only [Bool.and_eq_true, Bool.not_eq_true', beq_eq_false_iff_ne, beq_iff_eq]
  refine ⟨hw, ?_⟩
  unfold Val.maskToWidth
  simp only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt, Nat.mod_eq_of_lt b.isLt]

theorem checkTy_of_ofTy {ty : Ty} {b : BitVec 128} {v : Val}
    (h : Val.ofTy ty b = some v) : checkTy v ty = true := by
  unfold Val.ofTy at h
  by_cases hw : ty.scalarWidth = 0
  · rw [ite_eq_left hw] at h
    by_cases hv : ty = .void
    · subst hv; simp at h; subst h; rfl
    · rw [ite_eq_right hv] at h; cases h
  · rw [ite_eq_right hw] at h
    injection h with h; subst h
    apply checkTy_of_lt_width hw
    unfold Val.maskToWidth
    simp only [BitVec.toNat_ofNat]
    have hlt : b.toNat % 2 ^ ty.scalarWidth < 2 ^ ty.scalarWidth :=
      Nat.mod_lt _ (Nat.pow_pos (by decide))
    exact Nat.lt_of_le_of_lt (Nat.mod_le _ _) hlt

theorem checkTy_scalar_of_isScalarOrVec {ty : Ty} {v : Val}
    (hf : isScalarOrVecTy ty = true) (hc : checkTy v ty = true) :
    ∃ b, v = .scalar b := by
  cases v with
  | scalar b => exact ⟨b, rfl⟩
  | structVal _ =>
      cases ty with
      | i8 | i16 | u8 | u16 | i32 | i64 | fix16 | q15 | q12 | bam16 | v128 =>
          exact Bool.noConfusion hc
      | _ => exact Bool.noConfusion hf
  | enumVal _ _ =>
      cases ty with
      | i8 | i16 | u8 | u16 | i32 | i64 | fix16 | q15 | q12 | bam16 | v128 =>
          exact Bool.noConfusion hc
      | _ => exact Bool.noConfusion hf
  | voidVal =>
      cases ty with
      | i8 | i16 | u8 | u16 | i32 | i64 | fix16 | q15 | q12 | bam16 | v128 =>
          exact Bool.noConfusion hc
      | _ => exact Bool.noConfusion hf

theorem getLast?_append_single {α : Type} (s : List α) (x : α) :
    (s ++ [x]).getLast? = some x := by
  induction s with
  | nil => rfl
  | cons a tl ih =>
      cases tl with
      | nil => rfl
      | cons b bs => simpa [List.getLast?_cons_cons] using ih

/-! ## 3. Core Wasm building-block execution lemmas (`stepN_*`) -/

/-- Execute `clampI64Instrs t lo hi` in 12 `wasmStep` steps. -/
theorem stepN_clampI64 (mod : AuditModule) (st : WState)
    (pre post : List AuditInstr) (t : Nat) (lo hi : Int) (v0 : BitVec 64)
    (s0 : List WVal)
    (hbody : mod.funcBodies.getD st.func [] =
      pre ++ clampI64Instrs t lo hi ++ post)
    (hpc : st.pc = pre.length)
    (hstack : st.stack = s0 ++ [.i64 v0])
    (htlt : t % 4294967296 < st.locals.length) :
    let lo64 : BitVec 64 := BitVec.ofInt 64 lo
    let hi64 : BitVec 64 := BitVec.ofInt 64 hi
    let v1 : BitVec 64 := if WVal.s64 v0 < WVal.s64 lo64 then lo64 else v0
    let v2 : BitVec 64 := if WVal.s64 v1 > WVal.s64 hi64 then hi64 else v1
    stepN mod 12 st =
      some { st with
        pc := pre.length + 12,
        locals := (st.locals.set (t % 4294967296) (.i64 v0)).set (t % 4294967296) (.i64 v1),
        stack := s0 ++ [.i64 v2] } := by
  intro lo64 hi64 v1 v2
  let idx := t % 4294967296
  have hget : ∀ k (hk : k < 12),
      (mod.funcBodies.getD st.func [])[pre.length + k]? =
        (clampI64Instrs t lo hi)[k]? := by
    intro k hk; rw [hbody]; exact getElem?_pre_mid_post pre (clampI64Instrs t lo hi) post k hk
  have h0 : (mod.funcBodies.getD st.func [])[pre.length]? = some (.localTee idx) := by
    simpa [clampI64Instrs, idx] using hget 0 (by decide)
  have h1 : (mod.funcBodies.getD st.func [])[pre.length + 1]? = some (.i64Const lo64) := by
    simpa [clampI64Instrs, lo64] using hget 1 (by decide)
  have h2 : (mod.funcBodies.getD st.func [])[pre.length + 2]? = some (.localGet idx) := by
    simpa [clampI64Instrs, idx] using hget 2 (by decide)
  have h3 : (mod.funcBodies.getD st.func [])[pre.length + 3]? = some (.i64Const lo64) := by
    simpa [clampI64Instrs, lo64] using hget 3 (by decide)
  have h4 : (mod.funcBodies.getD st.func [])[pre.length + 4]? = some .i64GeS := by
    simpa [clampI64Instrs] using hget 4 (by decide)
  have h5 : (mod.funcBodies.getD st.func [])[pre.length + 5]? = some .select := by
    simpa [clampI64Instrs] using hget 5 (by decide)
  have h6 : (mod.funcBodies.getD st.func [])[pre.length + 6]? = some (.localTee idx) := by
    simpa [clampI64Instrs, idx] using hget 6 (by decide)
  have h7 : (mod.funcBodies.getD st.func [])[pre.length + 7]? = some (.i64Const hi64) := by
    simpa [clampI64Instrs, hi64] using hget 7 (by decide)
  have h8 : (mod.funcBodies.getD st.func [])[pre.length + 8]? = some (.localGet idx) := by
    simpa [clampI64Instrs, idx] using hget 8 (by decide)
  have h9 : (mod.funcBodies.getD st.func [])[pre.length + 9]? = some (.i64Const hi64) := by
    simpa [clampI64Instrs, hi64] using hget 9 (by decide)
  have h10 : (mod.funcBodies.getD st.func [])[pre.length + 10]? = some .i64LeS := by
    simpa [clampI64Instrs] using hget 10 (by decide)
  have h11 : (mod.funcBodies.getD st.func [])[pre.length + 11]? = some .select := by
    simpa [clampI64Instrs] using hget 11 (by decide)
  have hlt0 : idx < st.locals.length := htlt
  have hloc0 : st.locals[idx]? = some st.locals[idx] := List.getElem?_eq_getElem hlt0
  have hlt1 : idx < (st.locals.set idx (.i64 v0)).length := by rw [List.length_set]; exact hlt0
  have hloc1 : (st.locals.set idx (.i64 v0))[idx]? = some (.i64 v0) := List.getElem?_set_self hlt0
  have hloc2 : ((st.locals.set idx (.i64 v0)).set idx (.i64 v1))[idx]? = some (.i64 v1) :=
    List.getElem?_set_self hlt1
  have hv1_sel : (if (if decide (WVal.s64 v0 ≥ WVal.s64 lo64) = true then (1 : BitVec 32) else 0) ≠ 0
      then WVal.i64 v0 else WVal.i64 lo64) = WVal.i64 v1 := by
    show _ = WVal.i64 (if WVal.s64 v0 < WVal.s64 lo64 then lo64 else v0)
    by_cases h : WVal.s64 v0 < WVal.s64 lo64
    · have hge : ¬(WVal.s64 v0 ≥ WVal.s64 lo64) := by omega
      simp [h, hge]
    · have hge : WVal.s64 v0 ≥ WVal.s64 lo64 := by omega
      simp [h, hge]
  have hv2_sel : (if (if decide (WVal.s64 v1 ≤ WVal.s64 hi64) = true then (1 : BitVec 32) else 0) ≠ 0
      then WVal.i64 v1 else WVal.i64 hi64) = WVal.i64 v2 := by
    show _ = WVal.i64 (if WVal.s64 v1 > WVal.s64 hi64 then hi64 else v1)
    by_cases h : WVal.s64 v1 > WVal.s64 hi64
    · have hle : ¬(WVal.s64 v1 ≤ WVal.s64 hi64) := by omega
      simp [h, hle]
    · have hle : WVal.s64 v1 ≤ WVal.s64 hi64 := by omega
      simp [h, hle]
  have hp2 : ∀ (bs : List WVal) (x y : WVal), popN 2 (bs ++ [x] ++ [y]) = some ([x, y], bs) := by
    intro bs x y; rw [List.append_assoc]; exact popN_2 bs x y
  have hp3 : ∀ (bs : List WVal) (x y z : WVal),
      popN 3 (bs ++ [x] ++ [y] ++ [z]) = some ([x, y, z], bs) := by
    intro bs x y z; rw [List.append_assoc, List.append_assoc]; exact popN_3 bs x y z
  cases st with
  | mk func pc locals stack labels calls mem globals =>
      simp only at hpc hstack hlt0 h0 h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 hloc0 hlt1 hloc1 hloc2 ⊢
      subst hpc hstack
      simp only [stepN, wasmStep, i64Cmp, WVal.ty, h0, h1, h2, h3, h4, h5, h6, h7,
        h8, h9, h10, h11, hloc0, hloc1, hloc2, hlt0, hlt1, ↓reduceIte,
        getLast?_append_single, hp2, hp3, hv1_sel, hv2_sel, Nat.add_assoc,
        show (1:Nat)+1=2 by rfl, show (2:Nat)+1=3 by rfl, show (3:Nat)+1=4 by rfl,
        show (4:Nat)+1=5 by rfl, show (5:Nat)+1=6 by rfl, show (6:Nat)+1=7 by rfl,
        show (7:Nat)+1=8 by rfl, show (8:Nat)+1=9 by rfl, show (9:Nat)+1=10 by rfl,
        show (10:Nat)+1=11 by rfl, show (11:Nat)+1=12 by rfl]
      rfl

/-- Execute `widenToI64 ty` for any scalar type `ty` of width `≤ 32`:
    pushes `BitVec.ofInt 64 (Val.toIntOf ty a)` onto the stack. -/
theorem stepN_widenToI64 (mod : AuditModule) (st : WState)
    (pre post : List AuditInstr) (ty : Ty) (hs : ty.isScalar = true)
    (hw : ty.scalarWidth ≤ 32) (a : BitVec 128) (hct : checkTy (.scalar a) ty = true)
    (s0 : List WVal)
    (hbody : mod.funcBodies.getD st.func [] = pre ++ widenToI64 ty ++ post)
    (hpc : st.pc = pre.length)
    (hstack : st.stack = s0 ++ [.i32 (BitVec.ofNat 32 a.toNat)]) :
    stepN mod (widenToI64 ty).length st =
      some { st with
        pc := pre.length + (widenToI64 ty).length,
        stack := s0 ++ [.i64 (BitVec.ofInt 64 (Val.toIntOf ty a))] } := by
  have ha_lt : a.toNat < 2 ^ ty.scalarWidth := checkTy_scalar_lt hct
  have ha32 : (BitVec.ofNat 32 a.toNat).toNat = a.toNat := by
    have hpow : 2 ^ ty.scalarWidth ≤ 2 ^ 32 := Nat.pow_le_pow_right (by decide) hw
    simp [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega : a.toNat < 2 ^ 32)]
  have hp2 : ∀ (bs : List WVal) (x y : WVal), popN 2 (bs ++ [x] ++ [y]) = some ([x, y], bs) := by
    intro bs x y; rw [List.append_assoc]; exact popN_2 bs x y
  have htoi16s : ∀ t : Ty, t.scalarWidth = 16 → t.isSigned = true → a.toNat < 65536 →
      Val.toIntOf t a = if a.toNat < 32768 then (a.toNat : Int) else (a.toNat : Int) - 65536 := by
    intro t hw16 hs16 hlt16
    unfold Val.toIntOf Val.toSigned Val.maskToWidth
    rw [hs16, hw16]
    simp only [show ¬(16 = 0) by decide, ↓reduceIte, BitVec.toNat_ofNat,
      Nat.mod_eq_of_lt (by omega : a.toNat < 2 ^ 16),
      Nat.mod_eq_of_lt (by omega : a.toNat < 2 ^ 128)]
    rfl
  have htoi16u : ∀ t : Ty, t.scalarWidth = 16 → t.isSigned = false → a.toNat < 65536 →
      Val.toIntOf t a = (a.toNat : Int) := by
    intro t hw16 hs16 hlt16
    unfold Val.toIntOf Val.toUnsigned Val.maskToWidth
    rw [hs16, hw16]
    simp [Nat.mod_eq_of_lt (by omega : a.toNat < 2 ^ 16),
      Nat.mod_eq_of_lt (by omega : a.toNat < 2 ^ 128)]
  cases st with
  | mk func pc locals stack labels calls mem globals =>
      simp only at hpc hstack hbody ⊢
      subst hpc hstack
      cases ty <;> first
        | exact Bool.noConfusion hs
        | exact absurd hw (by decide)
        | ( -- i32
            change mod.funcBodies.getD func [] = pre ++ [AuditInstr.i64ExtendI32S] ++ post at hbody
            have h0 : (mod.funcBodies.getD func [])[pre.length]? = some .i64ExtendI32S := by
              rw [hbody]; exact getElem?_pre_single pre post .i64ExtendI32S
            have hlt32 : a.toNat < 2 ^ 32 := ha_lt
            have hti : Val.toIntOf .i32 a = WVal.s32 (BitVec.ofNat 32 a.toNat) := by
              unfold Val.toIntOf Val.toSigned Val.maskToWidth WVal.s32
              simp only [Ty.isSigned, Ty.scalarWidth, show ¬(32 = 0) by decide, ↓reduceIte,
                BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt32,
                Nat.mod_eq_of_lt (by omega : a.toNat < 2 ^ 128)]
            change stepN mod 1 _ = some (WState.mk func (pre.length + 1) locals
              (s0 ++ [.i64 (BitVec.ofInt 64 (Val.toIntOf .i32 a))]) labels calls mem globals)
            simp only [stepN, wasmStep, h0, popN_1, hti])
        | ( -- i8
            change mod.funcBodies.getD func [] =
              pre ++ [AuditInstr.i32Const 24, .i32Shl, .i32Const 24, .i32ShrS, .i64ExtendI32S] ++ post at hbody
            have hlt8 : a.toNat < 256 := ha_lt
            have hget : ∀ k (hk : k < 5), (mod.funcBodies.getD func [])[pre.length + k]? =
                ([AuditInstr.i32Const 24, .i32Shl, .i32Const 24, .i32ShrS, .i64ExtendI32S])[k]? := by
              intro k hk; rw [hbody]; exact getElem?_pre_mid_post pre _ post k hk
            have h0 : (mod.funcBodies.getD func [])[pre.length]? = some (.i32Const 24) := by simpa using hget 0 (by decide)
            have h1 : (mod.funcBodies.getD func [])[pre.length + 1]? = some .i32Shl := hget 1 (by decide)
            have h2 : (mod.funcBodies.getD func [])[pre.length + 2]? = some (.i32Const 24) := hget 2 (by decide)
            have h3 : (mod.funcBodies.getD func [])[pre.length + 3]? = some .i32ShrS := hget 3 (by decide)
            have h4 : (mod.funcBodies.getD func [])[pre.length + 4]? = some .i64ExtendI32S := hget 4 (by decide)
            have hsext := s32_sext8 (BitVec.ofNat 32 a.toNat) (by rw [ha32]; exact hlt8)
            rw [ha32] at hsext
            have hti : Val.toIntOf .i8 a =
                if a.toNat < 128 then (a.toNat : Int) else (a.toNat : Int) - 256 := by
              unfold Val.toIntOf Val.toSigned Val.maskToWidth
              simp only [Ty.isSigned, Ty.scalarWidth, show ¬(8 = 0) by decide, ↓reduceIte,
                BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega : a.toNat < 2 ^ 8),
                Nat.mod_eq_of_lt (by omega : a.toNat < 2 ^ 128)]
              rfl
            simp only [widenToI64, Ty.scalarWidth, Ty.isSigned, ↓reduceIte,
              show (8 == 32) = false by decide, show (8 == 8) = true by decide,
              Bool.false_eq_true, List.length_cons, List.length_nil,
              stepN, wasmStep, i32Bin, h0, h1, h2, h3, h4, hp2, popN_1, Nat.add_assoc,
              show (1:Nat)+1=2 by rfl, show (2:Nat)+1=3 by rfl,
              show (3:Nat)+1=4 by rfl, show (4:Nat)+1=5 by rfl,
              show (24 : BitVec 32).toNat % 32 = 24 by decide, hsext, hti])
        | ( -- u8
            change mod.funcBodies.getD func [] =
              pre ++ [AuditInstr.i32Const 255, .i32And, .i64ExtendI32S] ++ post at hbody
            have hlt8 : a.toNat < 256 := ha_lt
            have hget : ∀ k (hk : k < 3), (mod.funcBodies.getD func [])[pre.length + k]? =
                ([AuditInstr.i32Const 255, .i32And, .i64ExtendI32S])[k]? := by
              intro k hk; rw [hbody]; exact getElem?_pre_mid_post pre _ post k hk
            have h0 : (mod.funcBodies.getD func [])[pre.length]? = some (.i32Const 255) := by simpa using hget 0 (by decide)
            have h1 : (mod.funcBodies.getD func [])[pre.length + 1]? = some .i32And := hget 1 (by decide)
            have h2 : (mod.funcBodies.getD func [])[pre.length + 2]? = some .i64ExtendI32S := hget 2 (by decide)
            have hand : (BitVec.ofNat 32 a.toNat &&& (255 : BitVec 32)) = BitVec.ofNat 32 a.toNat := by
              apply BitVec.eq_of_toNat_eq
              simp only [BitVec.toNat_and, ha32, show (255 : BitVec 32).toNat = 2 ^ 8 - 1 by decide]
              rw [Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt hlt8]
            have hti : WVal.s32 (BitVec.ofNat 32 a.toNat) = (a.toNat : Int) := by
              unfold WVal.s32; rw [ha32, ite_eq_left (by omega)]
            have hti2 : Val.toIntOf .u8 a = (a.toNat : Int) := by
              unfold Val.toIntOf Val.toUnsigned Val.maskToWidth
              simp [Ty.isSigned, Ty.scalarWidth, Nat.mod_eq_of_lt (by omega : a.toNat < 2 ^ 8),
                Nat.mod_eq_of_lt (by omega : a.toNat < 2 ^ 128)]
            change stepN mod 3 _ = some (WState.mk func (pre.length + 3) locals
              (s0 ++ [.i64 (BitVec.ofInt 64 (Val.toIntOf .u8 a))]) labels calls mem globals)
            rw [hti2]
            simp only [stepN, wasmStep, i32Bin, h0, h1, h2, hp2, popN_1, hand, hti, Nat.add_assoc,
              show (1:Nat)+1=2 by rfl, show (2:Nat)+1=3 by rfl])
        | ( -- signed 16-bit (i16, fix16, q15, q12)
            change mod.funcBodies.getD func [] =
              pre ++ [AuditInstr.i32Const 16, .i32Shl, .i32Const 16, .i32ShrS, .i64ExtendI32S] ++ post at hbody
            have hlt16 : a.toNat < 65536 := ha_lt
            have hget : ∀ k (hk : k < 5), (mod.funcBodies.getD func [])[pre.length + k]? =
                ([AuditInstr.i32Const 16, .i32Shl, .i32Const 16, .i32ShrS, .i64ExtendI32S])[k]? := by
              intro k hk; rw [hbody]; exact getElem?_pre_mid_post pre _ post k hk
            have h0 : (mod.funcBodies.getD func [])[pre.length]? = some (.i32Const 16) := by simpa using hget 0 (by decide)
            have h1 : (mod.funcBodies.getD func [])[pre.length + 1]? = some .i32Shl := hget 1 (by decide)
            have h2 : (mod.funcBodies.getD func [])[pre.length + 2]? = some (.i32Const 16) := hget 2 (by decide)
            have h3 : (mod.funcBodies.getD func [])[pre.length + 3]? = some .i32ShrS := hget 3 (by decide)
            have h4 : (mod.funcBodies.getD func [])[pre.length + 4]? = some .i64ExtendI32S := hget 4 (by decide)
            have hsext := s32_sext16 (BitVec.ofNat 32 a.toNat) (by rw [ha32]; exact hlt16)
            rw [ha32] at hsext
            rw [htoi16s _ rfl rfl hlt16]
            simp only [widenToI64, Ty.scalarWidth, Ty.isSigned, ↓reduceIte,
              show (16 == 32) = false by decide, show (16 == 8) = false by decide,
              show (16 == 16) = true by decide, Bool.false_eq_true,
              List.length_cons, List.length_nil, stepN, wasmStep, i32Bin,
              h0, h1, h2, h3, h4, hp2, popN_1, Nat.add_assoc,
              show (1:Nat)+1=2 by rfl, show (2:Nat)+1=3 by rfl,
              show (3:Nat)+1=4 by rfl, show (4:Nat)+1=5 by rfl,
              show (16 : BitVec 32).toNat % 32 = 16 by decide, hsext])
        | ( -- unsigned 16-bit (u16, bam16)
            change mod.funcBodies.getD func [] =
              pre ++ [AuditInstr.i32Const 65535, .i32And, .i64ExtendI32S] ++ post at hbody
            have hlt16 : a.toNat < 65536 := ha_lt
            have hget : ∀ k (hk : k < 3), (mod.funcBodies.getD func [])[pre.length + k]? =
                ([AuditInstr.i32Const 65535, .i32And, .i64ExtendI32S])[k]? := by
              intro k hk; rw [hbody]; exact getElem?_pre_mid_post pre _ post k hk
            have h0 : (mod.funcBodies.getD func [])[pre.length]? = some (.i32Const 65535) := by simpa using hget 0 (by decide)
            have h1 : (mod.funcBodies.getD func [])[pre.length + 1]? = some .i32And := hget 1 (by decide)
            have h2 : (mod.funcBodies.getD func [])[pre.length + 2]? = some .i64ExtendI32S := hget 2 (by decide)
            have hand : (BitVec.ofNat 32 a.toNat &&& (65535 : BitVec 32)) = BitVec.ofNat 32 a.toNat := by
              apply BitVec.eq_of_toNat_eq
              simp only [BitVec.toNat_and, ha32, show (65535 : BitVec 32).toNat = 2 ^ 16 - 1 by decide]
              rw [Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt hlt16]
            have hti : WVal.s32 (BitVec.ofNat 32 a.toNat) = (a.toNat : Int) := by
              unfold WVal.s32; rw [ha32, ite_eq_left (by omega)]
            rw [htoi16u _ rfl rfl hlt16]
            simp only [widenToI64, Ty.scalarWidth, Ty.isSigned, Bool.false_eq_true, ↓reduceIte,
              show (16 == 32) = false by decide, show (16 == 8) = false by decide,
              show (16 == 16) = true by decide, List.length_cons, List.length_nil,
              stepN, wasmStep, i32Bin, h0, h1, h2, hp2, popN_1, hand, hti, Nat.add_assoc,
              show (1:Nat)+1=2 by rfl, show (2:Nat)+1=3 by rfl])

/-- Execute `narrowFromI64 ty` for any scalar type `ty` of width `≤ 32`. -/
theorem stepN_narrowFromI64 (mod : AuditModule) (st : WState)
    (pre post : List AuditInstr) (ty : Ty) (hs : ty.isScalar = true)
    (hw : ty.scalarWidth ≤ 32) (v : BitVec 64) (s0 : List WVal)
    (hbody : mod.funcBodies.getD st.func [] = pre ++ narrowFromI64 ty ++ post)
    (hpc : st.pc = pre.length)
    (hstack : st.stack = s0 ++ [.i64 v]) :
    let w32 : BitVec 32 := BitVec.ofNat 32 (v.toNat % 2 ^ 32)
    let res : BitVec 32 :=
      if ty.scalarWidth == 8 then w32 &&& BitVec.ofNat 32 255
      else if ty.scalarWidth == 16 then w32 &&& BitVec.ofNat 32 65535
      else w32
    stepN mod (narrowFromI64 ty).length st =
      some { st with
        pc := pre.length + (narrowFromI64 ty).length,
        stack := s0 ++ [.i32 res] } := by
  intro w32 res
  have hp2 : ∀ (bs : List WVal) (x y : WVal), popN 2 (bs ++ [x] ++ [y]) = some ([x, y], bs) := by
    intro bs x y; rw [List.append_assoc]; exact popN_2 bs x y
  cases st with
  | mk func pc locals stack labels calls mem globals =>
      simp only [res] at hpc hstack hbody ⊢
      subst hpc hstack
      cases ty <;> first
        | exact Bool.noConfusion hs
        | exact absurd hw (by decide)
        | ( change mod.funcBodies.getD func [] = pre ++ [AuditInstr.i32WrapI64] ++ post at hbody
            have h0 : (mod.funcBodies.getD func [])[pre.length]? = some .i32WrapI64 := by
              rw [hbody]; exact getElem?_pre_single pre post .i32WrapI64
            change stepN mod 1 _ = some (WState.mk func (pre.length + 1) locals
              (s0 ++ [.i32 w32]) labels calls mem globals)
            simp only [w32, stepN, wasmStep, h0, popN_1])
        | ( change mod.funcBodies.getD func [] =
              pre ++ [AuditInstr.i32WrapI64, .i32Const 255, .i32And] ++ post at hbody
            have hget : ∀ k (hk : k < 3), (mod.funcBodies.getD func [])[pre.length + k]? =
                ([AuditInstr.i32WrapI64, .i32Const 255, .i32And])[k]? := by
              intro k hk; rw [hbody]; exact getElem?_pre_mid_post pre _ post k hk
            have h0 : (mod.funcBodies.getD func [])[pre.length]? = some .i32WrapI64 := by simpa using hget 0 (by decide)
            have h1 : (mod.funcBodies.getD func [])[pre.length + 1]? = some (.i32Const 255) := hget 1 (by decide)
            have h2 : (mod.funcBodies.getD func [])[pre.length + 2]? = some .i32And := hget 2 (by decide)
            change stepN mod 3 _ = some (WState.mk func (pre.length + 3) locals
              (s0 ++ [.i32 (w32 &&& BitVec.ofNat 32 255)]) labels calls mem globals)
            simp only [w32, stepN, wasmStep, i32Bin, h0, h1, h2, popN_1, hp2, Nat.add_assoc,
              show (1:Nat)+1=2 by rfl, show (2:Nat)+1=3 by rfl]; rfl)
        | ( change mod.funcBodies.getD func [] =
              pre ++ [AuditInstr.i32WrapI64, .i32Const 65535, .i32And] ++ post at hbody
            have hget : ∀ k (hk : k < 3), (mod.funcBodies.getD func [])[pre.length + k]? =
                ([AuditInstr.i32WrapI64, .i32Const 65535, .i32And])[k]? := by
              intro k hk; rw [hbody]; exact getElem?_pre_mid_post pre _ post k hk
            have h0 : (mod.funcBodies.getD func [])[pre.length]? = some .i32WrapI64 := by simpa using hget 0 (by decide)
            have h1 : (mod.funcBodies.getD func [])[pre.length + 1]? = some (.i32Const 65535) := hget 1 (by decide)
            have h2 : (mod.funcBodies.getD func [])[pre.length + 2]? = some .i32And := hget 2 (by decide)
            change stepN mod 3 _ = some (WState.mk func (pre.length + 3) locals
              (s0 ++ [.i32 (w32 &&& BitVec.ofNat 32 65535)]) labels calls mem globals)
            simp only [w32, stepN, wasmStep, i32Bin, h0, h1, h2, popN_1, hp2, Nat.add_assoc,
              show (1:Nat)+1=2 by rfl, show (2:Nat)+1=3 by rfl]
            rfl)

/-! ## 4. Compositional `stepN` lemmas for `maskI32`, `idxToI32`, `condToI32`, `load`, `store` -/

theorem localsMatch_of_pres {scope : Scope} {env : Env} {locs locs' : List WVal}
    (hm : LocalsMatch scope env locs)
    (hlen : locs'.length = locs.length)
    (hpres : ∀ j < scope.length, locs'[j]? = locs[j]?) :
    LocalsMatch scope env locs' := by
  refine ⟨hlen.trans hm.1, fun i hi => ?_⟩
  obtain ⟨v, hlu, hty, hloc⟩ := hm.2 i hi
  exact ⟨v, hlu, hty, (hpres i hi).trans hloc⟩

theorem compileCoreExprLayout_balanced (L : MemoryLayout) (optI32 : Bool) (vb : VarBounds)
    (scope : Scope) (base : Nat) (e : CoreExpr) :
    IsBalanced (compileCoreExprLayout L optI32 vb scope base e) :=
  ((compileCoreExprLayout_props L optI32 vb [] scope base (exprSize2 e) 0).1 e (Nat.le_refl _)).1.2.1

theorem compileCoreListLayout_balanced (L : MemoryLayout) (optI32 : Bool) (vb : VarBounds)
    (scope : Scope) (base : Nat) (es : ExprList) :
    IsBalanced (compileCoreListLayout L optI32 vb scope base es) :=
  ((compileCoreExprLayout_props L optI32 vb [] scope base (exprListSize2 es) 0).2.1 es (Nat.le_refl _)).1.2.1

theorem compileCoreDropListLayout_balanced (L : MemoryLayout) (optI32 : Bool) (vb : VarBounds)
    (scope : Scope) (base : Nat) (es : ExprList) :
    IsBalanced (compileCoreDropListLayout L optI32 vb scope base es) :=
  ((compileCoreExprLayout_props L optI32 vb [] scope base (exprListSize2 es) 0).2.2 es (Nat.le_refl _)).1.2.1

theorem compileStmtCoreLayout_balanced (L : MemoryLayout) (optI32 : Bool)
    (fnTab : List (String × Nat)) (scope : Scope) (base : Nat) (vb : VarBounds)
    (bd : Option Nat) (s : CoreStmt) :
    IsBalanced (compileStmtCoreLayout L optI32 fnTab scope base vb bd s) := by
  cases bd with
  | none =>
      exact ((compileStmtCoreLayout_props L optI32 [] fnTab scope base (stmtSize2 s)).1 s vb 0 none
        (Nat.le_refl _) (by intro _ h; cases h)).1.2.1
  | some d =>
      exact ((compileStmtCoreLayout_props L optI32 [] fnTab scope base (stmtSize2 s)).1 s vb (d + 1) (some d)
        (Nat.le_refl _) (by intro b hb; injection hb with h; omega)).1.2.1

theorem compileArmsCoreLayout_balanced (L : MemoryLayout) (optI32 : Bool)
    (fnTab : List (String × Nat)) (scope : Scope) (base : Nat) (vb : VarBounds)
    (bd : Option Nat) (is64 : Bool) (scrutLoc : Nat)
    (arms : ArmList) (defS : CoreStmt) (hloc : scrutLoc < 4294967296) :
    IsBalanced (compileArmsCoreLayout L optI32 fnTab scope base vb bd is64 scrutLoc arms defS) := by
  cases bd with
  | none =>
      exact ((compileStmtCoreLayout_props L optI32 [] fnTab scope base (armsSize2 arms + stmtSize2 defS)).2
        arms defS vb 0 none is64 scrutLoc (Nat.le_refl _) (by intro _ h; cases h) hloc).1.2.1
  | some d =>
      exact ((compileStmtCoreLayout_props L optI32 [] fnTab scope base (armsSize2 arms + stmtSize2 defS)).2
        arms defS vb (d + 1) (some d) is64 scrutLoc (Nat.le_refl _)
        (by intro b hb; injection hb with h; omega) hloc).1.2.1

theorem compileCoreExpr_balanced (scope : Scope) (base : Nat) (e : CoreExpr) :
    IsBalanced (compileCoreExpr scope base e) :=
  compileCoreExprLayout_balanced MemoryLayout.defaultMicro false [] scope base e

theorem compileCoreList_balanced (scope : Scope) (base : Nat) (es : ExprList) :
    IsBalanced (compileCoreList scope base es) :=
  compileCoreListLayout_balanced MemoryLayout.defaultMicro false [] scope base es

theorem compileCoreDropList_balanced (scope : Scope) (base : Nat) (es : ExprList) :
    IsBalanced (compileCoreDropList scope base es) :=
  compileCoreDropListLayout_balanced MemoryLayout.defaultMicro false [] scope base es

theorem compileStmtCore_balanced (fnTab : List (String × Nat)) (scope : Scope)
    (base : Nat) (bd : Option Nat) (s : CoreStmt) :
    IsBalanced (compileStmtCore fnTab scope base bd s) :=
  compileStmtCoreLayout_balanced MemoryLayout.defaultMicro false fnTab scope base [] bd s

theorem compileArmsCore_balanced (fnTab : List (String × Nat)) (scope : Scope)
    (base : Nat) (bd : Option Nat) (is64 : Bool) (scrutLoc : Nat)
    (arms : ArmList) (defS : CoreStmt) (hloc : scrutLoc < 4294967296) :
    IsBalanced (compileArmsCore fnTab scope base bd is64 scrutLoc arms defS) :=
  compileArmsCoreLayout_balanced MemoryLayout.defaultMicro false fnTab scope base [] bd is64 scrutLoc arms defS hloc

theorem isBalanced_widenToI64 (ty : Ty) : IsBalanced (widenToI64 ty) := by
  cases ty <;>
    exact ((codeOk_of_allFlatOk (types := []) (d := 0) (by
      simp only [widenToI64, Ty.scalarWidth, Ty.isSigned]
      repeat (first
        | exact allFlatOk_nil _
        | refine allFlatOk_cons ⟨trivial, rfl, by decide, rfl⟩ ?_))).2.1)

theorem isBalanced_narrowFromI64 (ty : Ty) : IsBalanced (narrowFromI64 ty) := by
  cases ty <;>
    exact ((codeOk_of_allFlatOk (types := []) (d := 0) (by
      simp only [narrowFromI64, Ty.scalarWidth]
      repeat (first
        | exact allFlatOk_nil _
        | refine allFlatOk_cons ⟨trivial, rfl, by decide, rfl⟩ ?_))).2.1)

theorem isBalanced_idxToI32 (tyOpt : Option Ty) : IsBalanced (idxToI32 tyOpt) := by
  cases tyOpt with
  | none => exact .nil
  | some t => cases t <;> first | exact .nil | exact .flat _ trivial

theorem isBalanced_condToI32Code (base : Nat) (tyOpt : Option Ty) :
    IsBalanced (condToI32Code base tyOpt) := by
  have hm4 : (base + 4) % 4294967296 < 4294967296 := Nat.mod_lt _ (by decide)
  cases tyOpt with
  | none => exact .nil
  | some t =>
      cases t <;> first
        | exact .nil
        | exact ((codeOk_of_allFlatOk (types := []) (d := 0) (by
            simp only [condToI32Code]
            repeat (first
              | exact allFlatOk_nil _
              | refine allFlatOk_cons ⟨trivial, by simp [instrOk, hm4], encInstr_le_20 _ _ trivial, rfl⟩ ?_))).2.1)

theorem flatExec_maskI32 (ty : Ty) (l s0 : List WVal) (v : BitVec 32)
    (hs : ty.isScalar = true) (hw : ty.scalarWidth ≤ 32) :
    FlatExec (maskI32Instrs ty) l (s0 ++ [.i32 v]) l
      (s0 ++ [.i32 (BitVec.ofNat 32 (v.toNat % 2 ^ ty.scalarWidth))]) := by
  have hmod8 : v &&& (255 : BitVec 32) = BitVec.ofNat 32 (v.toNat % 2 ^ 8) := by
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_and, show (255 : BitVec 32).toNat = 2 ^ 8 - 1 by decide,
      Nat.and_two_pow_sub_one_eq_mod, BitVec.toNat_ofNat,
      Nat.mod_eq_of_lt (Nat.lt_trans (Nat.mod_lt _ (by decide)) (by decide))]
  have hmod16 : v &&& (65535 : BitVec 32) = BitVec.ofNat 32 (v.toNat % 2 ^ 16) := by
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_and, show (65535 : BitVec 32).toNat = 2 ^ 16 - 1 by decide,
      Nat.and_two_pow_sub_one_eq_mod, BitVec.toNat_ofNat,
      Nat.mod_eq_of_lt (Nat.lt_trans (Nat.mod_lt _ (by decide)) (by decide))]
  have hmod32 : v = BitVec.ofNat 32 (v.toNat % 2 ^ 32) := by
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_ofNat, Nat.mod_mod, Nat.mod_eq_of_lt v.isLt]
  cases ty <;> first
    | exact Bool.noConfusion hs
    | exact absurd hw (by decide)
    | (simp only [maskI32Instrs, Ty.scalarWidth, beq_self_eq_true, ↓reduceIte]
       apply fe_i32Const; apply fe_i32And; rw [hmod8]; exact fe_nil)
    | (simp only [maskI32Instrs, Ty.scalarWidth, show ¬((16 : Nat) == 8) by decide, beq_self_eq_true, ↓reduceIte]
       apply fe_i32Const; apply fe_i32And; rw [hmod16]; exact fe_nil)
    | (simp only [maskI32Instrs, Ty.scalarWidth, show ¬((32 : Nat) == 8) by decide,
        show ¬((32 : Nat) == 16) by decide, ↓reduceIte]
       rw [← hmod32]; exact fe_nil)

theorem flatExec_idxToI32 (ty : Ty) (b : BitVec 128) (l s0 : List WVal)
    (hsv : isScalarOrVecTy ty = true) (hck : checkTy (.scalar b) ty = true) :
    FlatExec (idxToI32 (some ty)) l (s0 ++ [wasmValOfTy ty (.scalar b)]) l
      (s0 ++ [.i32 (BitVec.ofNat 32 b.toNat)]) := by
  cases ty <;> first
    | exact Bool.noConfusion hsv
    | (simp only [idxToI32, wasmValOfTy]; exact fe_nil)
    | (simp only [idxToI32, wasmValOfTy]
       apply fe_i32WrapI64
       have hlt : b.toNat < 2 ^ 64 := by
         have h := checkTy_scalar_lt hck; simpa [Ty.scalarWidth] using h
       have heq : (BitVec.ofNat 64 b.toNat).toNat % 2 ^ 32 = b.toNat % 2 ^ 32 := by
         rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt]
       have hbv : BitVec.ofNat 32 ((BitVec.ofNat 64 b.toNat).toNat % 2 ^ 32) = BitVec.ofNat 32 b.toNat := by
         apply BitVec.eq_of_toNat_eq; simp [heq]
       rw [hbv]; exact fe_nil)
    | (dsimp only [idxToI32, wasmValOfTy]
       have hbv : BitVec.ofNat 32 (b.toNat / 2 ^ (32 * 0) % 2 ^ 32) = BitVec.ofNat 32 b.toNat := by
         apply BitVec.eq_of_toNat_eq; simp
       rw [← hbv]
       exact fe_v128Extract32 fe_nil)

theorem flatExec_condToI32 (base : Nat) (ty : Ty) (b : BitVec 128) (l s0 : List WVal)
    (hsv : isScalarOrVecTy ty = true) (hck : checkTy (.scalar b) ty = true)
    (hblen : base + 10 ≤ l.length) (hb32 : base + 10 < 4294967296) :
    ∃ (l' : List WVal) (c : BitVec 32),
      l'.length = l.length ∧
      (∀ j < base, l'[j]? = l[j]?) ∧
      (c ≠ 0 ↔ b ≠ 0) ∧
      FlatExec (condToI32Code base (some ty)) l (s0 ++ [wasmValOfTy ty (.scalar b)]) l'
        (s0 ++ [.i32 c]) := by
  cases ty
  case i64 =>
    have hlt : b.toNat < 2 ^ 64 := by
      have h := checkTy_scalar_lt hck; simpa [Ty.scalarWidth] using h
    refine ⟨l, if BitVec.ofNat 64 b.toNat ≠ 0 then 1 else 0, rfl, fun _ _ => rfl, ?_, ?_⟩
    · constructor
      · intro hne hb0; apply hne; subst hb0; decide
      · intro hne
        have hnz : BitVec.ofNat 64 b.toNat ≠ 0 := fun h0 => hne (by
          apply BitVec.eq_of_toNat_eq
          have h1 := congrArg BitVec.toNat h0
          rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt] at h1
          simpa using h1)
        rw [ite_eq_left hnz]; decide
    · dsimp only [condToI32Code, wasmValOfTy]
      apply fe_i64Const; apply fe_i64Ne; exact fe_nil
  case v128 =>
    have hm4 : (base + 4) % 4294967296 = base + 4 := Nat.mod_eq_of_lt (by omega)
    let lo64 : BitVec 64 := BitVec.ofNat 64 (b.toNat / 2 ^ (64 * 0) % 2 ^ 64)
    let hi64 : BitVec 64 := BitVec.ofNat 64 (b.toNat / 2 ^ (64 * 1) % 2 ^ 64)
    let c : BitVec 32 := (if lo64 ≠ 0 then 1 else 0) ||| (if hi64 ≠ 0 then 1 else 0)
    let l' := l.set (base + 4) (.v128 b)
    refine ⟨l', c, by simp [l'], fun j hj => List.getElem?_set_ne (by omega), ?_, ?_⟩
    · constructor
      · intro hc hb0; apply hc; subst hb0
        have hlo0 : lo64 = 0 := by decide
        have hhi0 : hi64 = 0 := by decide
        simp [c, hlo0, hhi0]
      · intro hbne
        have h128 : b.toNat = b.toNat % 2 ^ 64 + (b.toNat / 2 ^ 64) * 2 ^ 64 := by
          have := Nat.div_add_mod b.toNat (2 ^ 64); omega
        have hhi_lt : b.toNat / 2 ^ 64 < 2 ^ 64 := by
          have hblt := b.isLt
          exact Nat.div_lt_of_lt_mul (by simpa [show 2 ^ 64 * 2 ^ 64 = 2 ^ 128 by decide] using hblt)
        have hlo_eq : lo64.toNat = b.toNat % 2 ^ 64 := by
          simp only [lo64, Nat.mul_zero, Nat.pow_zero, Nat.div_one, BitVec.toNat_ofNat]
          exact Nat.mod_eq_of_lt (Nat.mod_lt _ (by decide))
        have hhi_eq : hi64.toNat = b.toNat / 2 ^ 64 := by
          simp only [hi64, Nat.mul_one, BitVec.toNat_ofNat]
          rw [Nat.mod_eq_of_lt hhi_lt, Nat.mod_eq_of_lt hhi_lt]
        by_cases hlo0 : lo64 = 0
        · have hhi_ne : hi64 ≠ 0 := by
            intro hhi0; apply hbne; apply BitVec.eq_of_toNat_eq
            have h1 : b.toNat % 2 ^ 64 = 0 := by rw [← hlo_eq, hlo0]; rfl
            have h2 : b.toNat / 2 ^ 64 = 0 := by rw [← hhi_eq, hhi0]; rfl
            have h0 : (0 : BitVec 128).toNat = 0 := rfl
            rw [h0, h128, h1, h2]
          dsimp only [c]; rw [if_neg (fun h => h hlo0), if_pos hhi_ne]; decide
        · dsimp only [c]; rw [if_pos hlo0]
          by_cases hhi0 : hi64 = 0
          · rw [if_neg (fun h => h hhi0)]; decide
          · rw [if_pos hhi0]; decide
    · dsimp only [condToI32Code, wasmValOfTy]; rw [hm4]
      apply fe_localTee (by omega)
      apply fe_v128Extract64; apply fe_i64Const; apply fe_i64Ne
      apply fe_localGet (List.getElem?_set_self (by omega))
      apply fe_v128Extract64; apply fe_i64Const; apply fe_i64Ne
      apply fe_i32Or; exact fe_nil
  all_goals
    first
    | exact Bool.noConfusion hsv
    | (have hlt : b.toNat < 2 ^ 32 := by
         have h := checkTy_scalar_lt hck
         exact Nat.lt_of_lt_of_le h (Nat.pow_le_pow_right (by decide) (by decide))
       refine ⟨l, BitVec.ofNat 32 b.toNat, rfl, fun _ _ => rfl, ?_, ?_⟩
       · constructor
         · intro hne hb0; apply hne; subst hb0; rfl
         · intro hne h0; apply hne; apply BitVec.eq_of_toNat_eq
           have h1 := congrArg BitVec.toNat h0
           rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt] at h1
           exact h1
       · simp only [condToI32Code, wasmValOfTy]; exact fe_nil)

private theorem decodeLE_lt_pow : ∀ (l : List Nat),
    (∀ x ∈ l, x < 256) → decodeLE l < 2 ^ (8 * l.length)
  | [], _ => by simp [decodeLE]
  | x :: xs, hall => by
      simp only [decodeLE, List.length_cons]
      have hx : x < 256 := hall x (by simp)
      have ih := decodeLE_lt_pow xs (fun y hy => hall y (by simp [hy]))
      have hpow : 2 ^ (8 * (xs.length + 1)) = 256 * 2 ^ (8 * xs.length) := by
        rw [Nat.mul_add, Nat.pow_add, Nat.mul_comm (2 ^ (8 * xs.length))]
      omega

private theorem getSeg_setSeg_eq' (m : Mem) (s : Segment) (v : ByteArray) :
    getSeg (setSeg m s v) s = v := by cases s <;> rfl

private theorem getSeg_setSeg_ne' (m : Mem) {s t : Segment} (h : s ≠ t) (v : ByteArray) :
    getSeg (setSeg m s v) t = getSeg m t := by cases s <;> cases t <;> simp_all [getSeg, setSeg]

/-- Exact `stepN` for `loadInstrFor ty (segBaseOf L seg)` reading `decodeScalar ty bs`
    from `wasmMemOfLayout L mem` under any valid `MemoryLayout L`. -/
theorem stepN_loadInstrLayout (L : MemoryLayout) (hL : L.valid = true)
    (mod : AuditModule) (st : WState)
    (pre post : List AuditInstr) (seg : Segment) (ty : Ty)
    (mem : Mem) (off : Nat) (s0 : List WVal)
    (hwf : mem.WFLayout L) (hsv : isScalarOrVecTy ty = true)
    (hbounds : off + ty.sizeOf ≤ segSizeOf L seg)
    (hbody : mod.funcBodies.getD st.func [] = pre ++ loadInstrFor ty (segBaseOf L seg) ++ post)
    (hpc : st.pc = pre.length)
    (hstack : st.stack = s0 ++ [.i32 (BitVec.ofNat 32 off)])
    (hmem : st.mem = wasmMemOfLayout L mem) :
    let bs : ByteArray := ofBytesList (((byteList (getSeg mem seg)).drop off).take ty.sizeOf)
    checkTy (.scalar (decodeScalar ty bs)) ty = true ∧
    stepN mod (loadInstrFor ty (segBaseOf L seg)).length st =
      some { st with
        pc := pre.length + (loadInstrFor ty (segBaseOf L seg)).length,
        stack := s0 ++ [wasmValOfTy ty (.scalar (decodeScalar ty bs))] } := by
  intro bs
  have hsegle : segBaseOf L seg + segSizeOf L seg ≤ L.totalBytes := segBaseOf_add_segSizeOf_le L seg
  have htot_le : L.totalBytes ≤ 4294967296 := by
    unfold MemoryLayout.valid at hL
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hL
    exact hL.1.1.1.2
  have hpg_le : L.totalBytes ≤ wasmPagesOf L * 65536 := totalBytes_le_wasmPages L
  have hsz_pos : 1 ≤ ty.sizeOf := by cases ty <;> first | exact Bool.noConfusion hsv | decide
  have hoff_lt : off < 2 ^ 32 := by omega
  have hseg_lt : segBaseOf L seg < 4294967296 := segBaseOf_lt_2p32_of_valid L hL seg
  have hmod_seg : segBaseOf L seg % 4294967296 = segBaseOf L seg := Nat.mod_eq_of_lt hseg_lt
  have hoff_bv : (BitVec.ofNat 32 off).toNat = off := by
    rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hoff_lt]
  have hmemlen : (wasmMemOfLayout L mem).length = wasmPagesOf L * 65536 := wasmMemOfLayout_length L mem hwf
  have hread := readLE_wasmMemOfLayout L mem hwf seg off ty.sizeOf hbounds
  have hbs_list : (byteList bs).take ty.sizeOf =
      ((byteList (getSeg mem seg)).drop off).take ty.sizeOf := by
    dsimp only [bs]
    rw [byteList_ofBytesList, List.take_take, Nat.min_self]
  have hbl : (((byteList (getSeg mem seg)).drop off).take ty.sizeOf).length = ty.sizeOf := by
    rw [List.length_take, List.length_drop, hwf seg]; omega
  have hdec_lt : decodeLE ((((byteList (getSeg mem seg)).drop off).take ty.sizeOf).map UInt8.toNat) <
      2 ^ (8 * ty.sizeOf) := by
    have hle := decodeLE_lt_pow ((((byteList (getSeg mem seg)).drop off).take ty.sizeOf).map UInt8.toNat) (by
      intro x hx
      obtain ⟨u, _, rfl⟩ := List.mem_map.mp hx
      exact u.toBitVec.isLt)
    rw [List.length_map, hbl] at hle; exact hle
  have hdec_val : (decodeScalar ty bs).toNat =
      decodeLE ((((byteList (getSeg mem seg)).drop off).take ty.sizeOf).map UInt8.toNat) := by
    unfold decodeScalar
    rw [hbs_list]
    have hsz : ty.sizeOf ≤ 16 := by cases ty <;> first | exact Bool.noConfusion hsv | decide
    have hpow_le : 2 ^ (8 * ty.sizeOf) ≤ 2 ^ 128 := Nat.pow_le_pow_right (by decide) (by omega)
    have hlt128 : decodeLE ((((byteList (getSeg mem seg)).drop off).take ty.sizeOf).map UInt8.toNat) < 2 ^ 128 := by omega
    have hm128 : (BitVec.ofNat 128 (decodeLE ((((byteList (getSeg mem seg)).drop off).take ty.sizeOf).map UInt8.toNat))).toNat =
        decodeLE ((((byteList (getSeg mem seg)).drop off).take ty.sizeOf).map UInt8.toNat) := by
      rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt128]
    unfold Val.maskToWidth
    rw [BitVec.toNat_ofNat, hm128, Nat.mul_comm, Nat.mod_eq_of_lt hdec_lt, Nat.mod_eq_of_lt hlt128]
  have hck : checkTy (.scalar (decodeScalar ty bs)) ty = true := by
    have hw_ne0 : ty.scalarWidth ≠ 0 := by cases ty <;> first | exact Bool.noConfusion hsv | decide
    have hw_eq : ty.scalarWidth = 8 * ty.sizeOf := by cases ty <;> first | exact Bool.noConfusion hsv | decide
    apply checkTy_of_lt_width hw_ne0
    rw [hdec_val, hw_eq]
    exact hdec_lt
  refine ⟨hck, ?_⟩
  have hadd_comm : off + segBaseOf L seg = segBaseOf L seg + off := Nat.add_comm _ _
  have hbd : segBaseOf L seg + off + ty.sizeOf ≤ wasmPagesOf L * 65536 := by omega
  cases ty <;> first
    | exact Bool.noConfusion hsv
    | (simp only [loadInstrFor, hmod_seg] at hbody ⊢
       simp only [Ty.sizeOf] at hbd hread hdec_val
       have hpc0 := congrArg (fun l => l[st.pc]?) hbody
       rw [hpc, getElem?_pre_single, ← hpc] at hpc0
       unfold stepN wasmStep
       simp only [List.length_singleton, stepN, hpc0, hstack, hmem,
         doLoad, popN_1, hoff_bv, hadd_comm, hmemlen, hbd, ↓reduceIte, wasmValOfTy]
       rw [hread, ← hdec_val, hpc]
       try (rw [show BitVec.ofNat 128 (decodeScalar .v128 bs).toNat = decodeScalar .v128 bs from
         BitVec.eq_of_toNat_eq (by simp)]))

theorem stepN_loadInstr (mod : AuditModule) (st : WState)
    (pre post : List AuditInstr) (seg : Segment) (ty : Ty)
    (mem : Mem) (off : Nat) (s0 : List WVal)
    (hwf : mem.WF) (hsv : isScalarOrVecTy ty = true)
    (hbounds : off + ty.sizeOf ≤ segSize seg)
    (hbody : mod.funcBodies.getD st.func [] = pre ++ loadInstrFor ty (segBase seg) ++ post)
    (hpc : st.pc = pre.length)
    (hstack : st.stack = s0 ++ [.i32 (BitVec.ofNat 32 off)])
    (hmem : st.mem = wasmMemOf mem) :
    let bs : ByteArray := ofBytesList (((byteList (getSeg mem seg)).drop off).take ty.sizeOf)
    checkTy (.scalar (decodeScalar ty bs)) ty = true ∧
    stepN mod (loadInstrFor ty (segBase seg)).length st =
      some { st with
        pc := pre.length + (loadInstrFor ty (segBase seg)).length,
        stack := s0 ++ [wasmValOfTy ty (.scalar (decodeScalar ty bs))] } := by
  simpa [segBaseOf_defaultMicro, segSizeOf_defaultMicro, wasmMemOfLayout_defaultMicro] using
    stepN_loadInstrLayout MemoryLayout.defaultMicro defaultMicro_valid mod st pre post seg ty mem off s0
      ((mem_WFLayout_defaultMicro_iff mem).mpr hwf) hsv
      (by simpa [segSizeOf_defaultMicro] using hbounds)
      (by simpa [segBaseOf_defaultMicro] using hbody) hpc hstack
      (by simpa [wasmMemOfLayout_defaultMicro] using hmem)

/-- Exact `stepN` for `storeInstrFor ty (segBaseOf L seg)` writing `encodeScalar ty b`
    into `wasmMemOfLayout L mem` under any valid `MemoryLayout L`. -/
theorem stepN_storeInstrLayout (L : MemoryLayout) (hL : L.valid = true)
    (mod : AuditModule) (st : WState)
    (pre post : List AuditInstr) (seg : Segment) (ty : Ty)
    (mem : Mem) (off : Nat) (b : BitVec 128) (s0 : List WVal)
    (hwf : mem.WFLayout L) (hsv : isScalarOrVecTy ty = true)
    (hck : checkTy (.scalar b) ty = true)
    (hbounds : off + ty.sizeOf ≤ segSizeOf L seg)
    (hbody : mod.funcBodies.getD st.func [] = pre ++ storeInstrFor ty (segBaseOf L seg) ++ post)
    (hpc : st.pc = pre.length)
    (hstack : st.stack = s0 ++ [.i32 (BitVec.ofNat 32 off), wasmValOfTy ty (.scalar b)])
    (hmem : st.mem = wasmMemOfLayout L mem) :
    let m2 := writeSegBytes mem ⟨seg, off, ty.sizeOf, true⟩ (byteList (encodeScalar ty b))
    m2.WFLayout L ∧
    stepN mod (storeInstrFor ty (segBaseOf L seg)).length st =
      some { st with
        pc := pre.length + (storeInstrFor ty (segBaseOf L seg)).length,
        stack := s0,
        mem := wasmMemOfLayout L m2 } := by
  intro m2
  have hsegle : segBaseOf L seg + segSizeOf L seg ≤ L.totalBytes := segBaseOf_add_segSizeOf_le L seg
  have htot_le : L.totalBytes ≤ 4294967296 := by
    unfold MemoryLayout.valid at hL
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hL
    exact hL.1.1.1.2
  have hpg_le : L.totalBytes ≤ wasmPagesOf L * 65536 := totalBytes_le_wasmPages L
  have hsz_pos : 1 ≤ ty.sizeOf := by cases ty <;> first | exact Bool.noConfusion hsv | decide
  have hoff_lt : off < 2 ^ 32 := by omega
  have hseg_lt : segBaseOf L seg < 4294967296 := segBaseOf_lt_2p32_of_valid L hL seg
  have hmod_seg : segBaseOf L seg % 4294967296 = segBaseOf L seg := Nat.mod_eq_of_lt hseg_lt
  have hoff_bv : (BitVec.ofNat 32 off).toNat = off := by
    rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hoff_lt]
  have hmemlen : (wasmMemOfLayout L mem).length = wasmPagesOf L * 65536 := wasmMemOfLayout_length L mem hwf
  have hadd_comm : off + segBaseOf L seg = segBaseOf L seg + off := Nat.add_comm _ _
  have hwrite := writeLE_wasmMemOfLayout L mem hwf seg off ty.sizeOf b.toNat hbounds
  have henc : byteList (encodeScalar ty b) = (encodeLE ty.sizeOf b.toNat).map UInt8.ofNat := by
    simp [encodeScalar, byteList_ofBytesList]
  have hwf2 : m2.WFLayout L := by
    intro s
    have hbl : (byteList (encodeScalar ty b)).length = ty.sizeOf := by
      rw [henc, List.length_map, encodeLE_length]
    by_cases hs : s = seg
    · subst hs
      simp only [m2, writeSegBytes, getSeg_setSeg_eq', byteList_ofBytesList, List.length_append,
        List.length_take, List.length_drop, hwf s, hbl]
      omega
    · simp only [m2, writeSegBytes, getSeg_setSeg_ne' mem (Ne.symm hs), hwf s]
  refine ⟨hwf2, ?_⟩
  have hbd : segBaseOf L seg + off + ty.sizeOf ≤ wasmPagesOf L * 65536 := by omega
  cases ty
  case v128 =>
    simp only [Ty.sizeOf] at hbd hwrite henc
    have hpc0 : (mod.funcBodies.getD st.func [])[st.pc]? = some (.v128Store 0 (segBaseOf L seg)) := by
      rw [hpc, hbody]; simp only [storeInstrFor, hmod_seg]; exact getElem?_pre_single pre post _
    simp only [storeInstrFor, hmod_seg, List.length_singleton, stepN, wasmStep, hpc0, hstack, hmem,
      doStore, popN_2, hoff_bv, hadd_comm, hmemlen, hbd, ↓reduceIte, wasmValOfTy]
    dsimp only [m2, Ty.sizeOf]
    rw [hwrite, ← henc, hpc]
  case i64 =>
    simp only [Ty.sizeOf] at hbd hwrite henc
    have hlt : b.toNat < 2 ^ 64 := by simpa [Ty.scalarWidth] using checkTy_scalar_lt hck
    have hpc0 : (mod.funcBodies.getD st.func [])[st.pc]? = some (.i64Store 0 (segBaseOf L seg)) := by
      rw [hpc, hbody]; simp only [storeInstrFor, hmod_seg]; exact getElem?_pre_single pre post _
    simp only [storeInstrFor, hmod_seg, List.length_singleton, stepN, wasmStep, hpc0, hstack, hmem,
      doStore, popN_2, hoff_bv, hadd_comm, hmemlen, hbd, ↓reduceIte, wasmValOfTy]
    have hval : (BitVec.ofNat 64 b.toNat).toNat = b.toNat := by
      rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt]
    dsimp only [m2, Ty.sizeOf]
    rw [hval, hwrite, ← henc, hpc]
  all_goals
    first
    | exact Bool.noConfusion hsv
    | (simp only [Ty.sizeOf] at hbd hwrite henc
       have hlt : b.toNat < 2 ^ 32 := by
         have h := checkTy_scalar_lt hck
         exact Nat.lt_of_lt_of_le h (Nat.pow_le_pow_right (by decide) (by decide))
       simp only [storeInstrFor, hmod_seg] at hbody ⊢
       have hpc0 := congrArg (fun l => l[st.pc]?) hbody
       rw [hpc, getElem?_pre_single, ← hpc] at hpc0
       unfold stepN wasmStep
       simp only [List.length_singleton, stepN, hpc0, hstack, hmem,
         doStore, popN_2, hoff_bv, hadd_comm, hmemlen, hbd, ↓reduceIte, wasmValOfTy]
       have hval : (BitVec.ofNat 32 b.toNat).toNat = b.toNat := by
         rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt]
       dsimp only [m2, Ty.sizeOf]
       rw [hval, hwrite, ← henc, hpc])

theorem stepN_storeInstr (mod : AuditModule) (st : WState)
    (pre post : List AuditInstr) (seg : Segment) (ty : Ty)
    (mem : Mem) (off : Nat) (b : BitVec 128) (s0 : List WVal)
    (hwf : mem.WF) (hsv : isScalarOrVecTy ty = true)
    (hck : checkTy (.scalar b) ty = true)
    (hbounds : off + ty.sizeOf ≤ segSize seg)
    (hbody : mod.funcBodies.getD st.func [] = pre ++ storeInstrFor ty (segBase seg) ++ post)
    (hpc : st.pc = pre.length)
    (hstack : st.stack = s0 ++ [.i32 (BitVec.ofNat 32 off), wasmValOfTy ty (.scalar b)])
    (hmem : st.mem = wasmMemOf mem) :
    let m2 := writeSegBytes mem ⟨seg, off, ty.sizeOf, true⟩ (byteList (encodeScalar ty b))
    m2.WF ∧
    stepN mod (storeInstrFor ty (segBase seg)).length st =
      some { st with
        pc := pre.length + (storeInstrFor ty (segBase seg)).length,
        stack := s0,
        mem := wasmMemOf m2 } := by
  simpa [mem_WFLayout_defaultMicro_iff, segBaseOf_defaultMicro, segSizeOf_defaultMicro, wasmMemOfLayout_defaultMicro] using
    stepN_storeInstrLayout MemoryLayout.defaultMicro defaultMicro_valid mod st pre post seg ty mem off b s0
      ((mem_WFLayout_defaultMicro_iff mem).mpr hwf) hsv hck
      (by simpa [segSizeOf_defaultMicro] using hbounds)
      (by simpa [segBaseOf_defaultMicro] using hbody) hpc hstack
      (by simpa [wasmMemOfLayout_defaultMicro] using hmem)

/-! ## 5. Certified `stepN` for `binop`, `unop`, `laneE`, `castE`, and `evalExpr` -/

theorem checkTy_evalBinop (ty : Ty) (op : BinOp) (a b : BitVec 128)
    (hok : (ty.isScalar || (ty == .v128 && (op == .band || op == .bor || op == .bxor))) = true) :
    checkTy (.scalar (evalBinop ty op a b).1) ty = true := by
  have hw0 : ty.scalarWidth ≠ 0 := by
    cases ty <;> first | exact Bool.noConfusion hok | decide
  have hmask : ∀ x : BitVec 128, (Val.maskToWidth ty.scalarWidth x).toNat < 2 ^ ty.scalarWidth := by
    intro x; unfold Val.maskToWidth; simp only [BitVec.toNat_ofNat]
    exact Nat.lt_of_le_of_lt (Nat.mod_le _ _) (Nat.mod_lt _ (Nat.pow_pos (by decide)))
  have hclamp : ∀ s z, (BitVec.ofNat 128 (clampPack ty.scalarWidth s z).toNat).toNat < 2 ^ ty.scalarWidth := by
    intro s z; rw [BitVec.toNat_ofNat]
    exact Nat.lt_of_le_of_lt (Nat.mod_le _ _) (clampPack ty.scalarWidth s z).isLt
  have h01 : ∀ (p : Prop) [Decidable p],
      (if p then (1 : BitVec 128) else 0).toNat < 2 ^ ty.scalarWidth := by
    intro p _
    have hge2 : 2 ≤ 2 ^ ty.scalarWidth := by
      cases ty <;> first | exact Bool.noConfusion hok | decide
    by_cases hp : p <;> simp [hp] <;> omega
  apply checkTy_of_lt_width hw0
  cases op
  · -- add
    simp only [evalBinop, satAdd, hw0, ↓reduceIte]
    cases hsc : ty.isScalar
    · simp; exact Nat.pow_pos (by decide)
    · simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]; exact hclamp _ _
  · -- sub
    simp only [evalBinop, satSub, hw0, ↓reduceIte]
    cases hsc : ty.isScalar
    · simp; exact Nat.pow_pos (by decide)
    · simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]; exact hclamp _ _
  · -- mul
    simp only [evalBinop, fixMul, hw0, ↓reduceIte]
    cases hsc : ty.isScalar
    · simp; exact Nat.pow_pos (by decide)
    · simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]; exact hclamp _ _
  · -- div
    simp only [evalBinop, safeDiv, hw0, ↓reduceIte]
    cases hsc : ty.isScalar
    · simp; exact Nat.pow_pos (by decide)
    · simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      split
      · simp; exact Nat.pow_pos (by decide)
      · exact hclamp _ _
  · -- rem
    simp only [evalBinop, safeRem, hw0, ↓reduceIte]
    cases hsc : ty.isScalar
    · simp; exact Nat.pow_pos (by decide)
    · simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      split
      · simp; exact Nat.pow_pos (by decide)
      · exact hclamp _ _
  · exact hmask _
  · exact hmask _
  · exact hmask _
  · exact hmask _
  · simp only [evalBinop]
    split
    · exact hclamp _ _
    · exact hmask _
  · exact h01 _
  · exact h01 _
  · exact h01 _
  · exact h01 _
  · exact h01 _
  · exact h01 _

theorem checkTy_evalUnop (ty : Ty) (op : UnOp) (a : BitVec 128)
    (hs : ty.isScalar = true) :
    checkTy (.scalar (evalUnop ty op a).1) ty = true := by
  cases op
  · exact checkTy_evalBinop ty .sub 0 a (by simp [hs])
  · have hw0 : ty.scalarWidth ≠ 0 := by cases ty <;> first | exact Bool.noConfusion hs | decide
    apply checkTy_of_lt_width hw0
    unfold evalUnop Val.maskToWidth; simp only [BitVec.toNat_ofNat]
    exact Nat.lt_of_le_of_lt (Nat.mod_le _ _) (Nat.mod_lt _ (Nat.pow_pos (by decide)))
  · have hw0 : ty.scalarWidth ≠ 0 := by cases ty <;> first | exact Bool.noConfusion hs | decide
    have hge2 : 2 ≤ 2 ^ ty.scalarWidth := by cases ty <;> first | exact Bool.noConfusion hs | decide
    apply checkTy_of_lt_width hw0
    unfold evalUnop; dsimp only
    split <;> simp <;> omega

theorem checkTy_evalLane (op : LaneOp) (a b : BitVec 128) :
    let resTy : Ty := match op with | .extract8 _ => .i8 | .extract16 _ => .i16 | _ => .v128
    checkTy (.scalar (evalLane op a b).1) resTy = true := by
  cases op
  case extract8 i =>
    apply checkTy_of_lt_width (ty := .i8) (by decide)
    simp only [evalLane, Ty.scalarWidth, BitVec.toNat_ofNat]
    have hlt : (bytesOf128 a).getD i 0 < 256 := by
      unfold bytesOf128
      rw [encodeLE_eq_map_range, List.getD_eq_getElem?_getD]
      by_cases hi : i < 16
      · simp [hi]; exact Nat.mod_lt _ (by decide)
      · rw [List.getElem?_eq_none (by simp; omega)]; decide
    exact Nat.lt_of_le_of_lt (Nat.mod_le _ _) hlt
  case extract16 i =>
    apply checkTy_of_lt_width (ty := .i16) (by decide)
    simp only [evalLane, Ty.scalarWidth, BitVec.toNat_ofNat]
    have hlt : (lanes16Of128 a).getD i 0 < 65536 := by
      unfold lanes16Of128
      rw [List.getD_eq_getElem?_getD]
      by_cases hi : i < 8
      · simp [hi]; exact Nat.mod_lt _ (by decide)
      · rw [List.getElem?_eq_none (by simp; omega)]; decide
    exact Nat.lt_of_le_of_lt (Nat.mod_le _ _) hlt
  all_goals
    exact checkTy_of_lt_width (ty := .v128) (by decide) (evalLane _ a b).1.isLt

private theorem toIntOf_shr_in_bounds (ty : Ty) (a : BitVec 128) (s : Nat)
    (hs : ty.isScalar = true) (hsig : ty.isSigned = true) :
    -(2 ^ (ty.scalarWidth - 1) : Int) ≤ Val.toIntOf ty a / (2 ^ s : Int) ∧
    Val.toIntOf ty a / (2 ^ s : Int) ≤ 2 ^ (ty.scalarWidth - 1) - 1 := by
  have hr : -(2 ^ (ty.scalarWidth - 1) : Int) ≤ Val.toIntOf ty a ∧
      Val.toIntOf ty a ≤ 2 ^ (ty.scalarWidth - 1) - 1 := by
    unfold Val.toIntOf Val.toSigned
    have hw0 : ty.scalarWidth ≠ 0 := by cases ty <;> first | exact Bool.noConfusion hs | decide
    simp only [hw0, ↓reduceIte, hsig]
    have hm_lt : (Val.maskToWidth ty.scalarWidth a).toNat < 2 ^ ty.scalarWidth := by
      unfold Val.maskToWidth; simp only [BitVec.toNat_ofNat]
      exact Nat.lt_of_le_of_lt (Nat.mod_le _ _) (Nat.mod_lt _ (Nat.pow_pos (by decide)))
    have hpow : 2 ^ ty.scalarWidth = 2 * 2 ^ (ty.scalarWidth - 1) := by
      cases h : ty.scalarWidth with
      | zero => exact absurd h hw0
      | succ k => simp [Nat.pow_succ, Nat.mul_comm]
    have hpowI : (2 ^ ty.scalarWidth : Int) = 2 * (2 ^ (ty.scalarWidth - 1) : Int) := by
      exact_mod_cast hpow
    have hm_ltI : ((Val.maskToWidth ty.scalarWidth a).toNat : Int) < (2 ^ ty.scalarWidth : Int) := by
      exact_mod_cast hm_lt
    by_cases hm : (Val.maskToWidth ty.scalarWidth a).toNat < 2 ^ (ty.scalarWidth - 1)
    · rw [ite_eq_left hm]
      have : ((Val.maskToWidth ty.scalarWidth a).toNat : Int) < (2 ^ (ty.scalarWidth - 1) : Int) := by exact_mod_cast hm
      omega
    · rw [ite_eq_right hm]
      have : (2 ^ (ty.scalarWidth - 1) : Int) ≤ ((Val.maskToWidth ty.scalarWidth a).toNat : Int) := by exact_mod_cast Nat.le_of_not_lt hm
      omega
  have hpos : (0 : Int) < (2 ^ s : Int) := by
    have : 0 < 2 ^ s := Nat.pow_pos (by decide); exact_mod_cast this
  have h1 : (1 : Int) ≤ (2 ^ s : Int) := by omega
  have hdiv_ge : ∀ x : Int, x < 0 → x ≤ x / (2 ^ s : Int) := by
    intro x hx
    have hmul := Int.mul_ediv_add_emod x (2 ^ s : Int)
    have hmod_ge : 0 ≤ x % (2 ^ s : Int) := Int.emod_nonneg x (by omega)
    have hmod_lt : x % (2 ^ s : Int) < (2 ^ s : Int) := Int.emod_lt_of_pos x hpos
    have hq_neg : x / (2 ^ s : Int) < 0 := by
      by_cases hlt : x / (2 ^ s : Int) < 0
      · exact hlt
      · have : 0 ≤ (2 ^ s : Int) * (x / (2 ^ s : Int)) := Int.mul_nonneg (by omega) (by omega)
        omega
    have hmul_le : (2 ^ s : Int) * (x / (2 ^ s : Int) + 1) ≤ (x / (2 ^ s : Int) + 1) := by
      have hnn : 0 ≤ -(x / (2 ^ s : Int) + 1) := by omega
      have h2 := Int.mul_le_mul_of_nonneg_right h1 hnn
      have hneg : (2 ^ s : Int) * (-(x / (2 ^ s : Int) + 1)) = -((2 ^ s : Int) * (x / (2 ^ s : Int) + 1)) :=
        Int.mul_neg _ _
      rw [Int.one_mul, hneg] at h2
      omega
    have hmul_expand : (2 ^ s : Int) * (x / (2 ^ s : Int) + 1) = (2 ^ s : Int) * (x / (2 ^ s : Int)) + (2 ^ s : Int) := by
      rw [Int.mul_add, Int.mul_one]
    omega
  by_cases ha0 : 0 ≤ Val.toIntOf ty a
  · have hle := Int.ediv_le_self (2 ^ s : Int) ha0
    have hnn : 0 ≤ Val.toIntOf ty a / (2 ^ s : Int) := Int.ediv_nonneg ha0 (by omega)
    have hpow_pos : (0 : Int) < (2 ^ (ty.scalarWidth - 1) : Int) := by
      have : 0 < 2 ^ (ty.scalarWidth - 1) := Nat.pow_pos (by decide); exact_mod_cast this
    omega
  · have hlt0 : Val.toIntOf ty a < 0 := by omega
    have hge := hdiv_ge _ hlt0
    have hle0 : Val.toIntOf ty a / (2 ^ s : Int) ≤ 0 := by
      have hmul := Int.mul_ediv_add_emod (Val.toIntOf ty a) (2 ^ s : Int)
      have hmod_ge : 0 ≤ Val.toIntOf ty a % (2 ^ s : Int) := Int.emod_nonneg _ (by omega)
      by_cases hle : Val.toIntOf ty a / (2 ^ s : Int) ≤ 0
      · exact hle
      · have hq_pos : 0 < Val.toIntOf ty a / (2 ^ s : Int) := by omega
        have hmp : 0 < (2 ^ s : Int) * (Val.toIntOf ty a / (2 ^ s : Int)) := Int.mul_pos hpos hq_pos
        omega
    have hpow_pos : (0 : Int) < (2 ^ (ty.scalarWidth - 1) : Int) := by
      have : 0 < 2 ^ (ty.scalarWidth - 1) := Nat.pow_pos (by decide); exact_mod_cast this
    omega

/-- Helper: execute `codeA ++ codeB ++ tail` for any binary operator. -/
private theorem runAB_tail_helper (mod : AuditModule) (st : WState)
    (pre post codeA codeB tail : List AuditInstr) (base : Nat) (ty : Ty)
    (va vb res : WVal) (s0 : List WVal)
    (hpre : PreOk pre) (hbalA : IsBalanced codeA) (hbalB : IsBalanced codeB)
    (hbody : mod.funcBodies.getD st.func [] = pre ++ (codeA ++ codeB ++ tail) ++ post)
    (hpc : st.pc = pre.length) (hstack : st.stack = s0)
    (hrunA : ∀ (preA postA : List AuditInstr) (stA : WState),
      PreOk preA →
      mod.funcBodies.getD stA.func [] = preA ++ codeA ++ postA →
      stA.pc = preA.length → stA.locals = st.locals → stA.mem = st.mem → stA.stack = s0 →
      ∃ kA lA, lA.length = st.locals.length ∧ (∀ j < base, lA[j]? = st.locals[j]?) ∧
        stepN mod kA stA = some { stA with
          pc := preA.length + codeA.length, locals := lA, stack := s0 ++ [va] })
    (hrunB : ∀ (preB postB : List AuditInstr) (stB : WState) (sB : List WVal),
      PreOk preB →
      mod.funcBodies.getD stB.func [] = preB ++ codeB ++ postB →
      stB.pc = preB.length → stB.locals.length = st.locals.length →
      (∀ j < base, stB.locals[j]? = st.locals[j]?) → stB.mem = st.mem → stB.stack = sB →
      ∃ kB lB, lB.length = st.locals.length ∧ (∀ j < base, lB[j]? = st.locals[j]?) ∧
        stepN mod kB stB = some { stB with
          pc := preB.length + codeB.length, locals := lB, stack := sB ++ [vb] })
    (htail : ∀ (stAB : WState),
      PreOk (pre ++ codeA ++ codeB) →
      mod.funcBodies.getD stAB.func [] = (pre ++ codeA ++ codeB) ++ tail ++ post →
      stAB.pc = (pre ++ codeA ++ codeB).length →
      stAB.locals.length = st.locals.length →
      (∀ j < base, stAB.locals[j]? = st.locals[j]?) →
      stAB.stack = s0 ++ [va, vb] →
      ∃ kt lt, lt.length = st.locals.length ∧ (∀ j < base, lt[j]? = st.locals[j]?) ∧
        stepN mod kt stAB = some { stAB with
          pc := (pre ++ codeA ++ codeB).length + tail.length, locals := lt, stack := s0 ++ [res] }) :
    ∃ k locs', locs'.length = st.locals.length ∧ (∀ j < base, locs'[j]? = st.locals[j]?) ∧
      stepN mod k st = some { st with
        pc := pre.length + (codeA ++ codeB ++ tail).length, locals := locs', stack := s0 ++ [res] } := by
  obtain ⟨kA, lA, hlA_len, hlA_pres, hsA⟩ := hrunA pre (codeB ++ tail ++ post) st hpre
    (by simpa [List.append_assoc] using hbody) hpc rfl rfl hstack
  let stA : WState := { st with
    pc := pre.length + codeA.length, locals := lA, stack := s0 ++ [va] }
  have hpreA : PreOk (pre ++ codeA) := preOk_append_balanced hpre hbalA
  obtain ⟨kB, lB, hlB_len, hlB_pres, hsB⟩ := hrunB (pre ++ codeA) (tail ++ post) stA (s0 ++ [va]) hpreA
    (by change mod.funcBodies.getD st.func [] = _; simpa [List.append_assoc] using hbody)
    (by simp [stA]) hlA_len hlA_pres rfl rfl
  let stAB : WState := { stA with
    pc := (pre ++ codeA).length + codeB.length, locals := lB, stack := s0 ++ [va, vb] }
  have hpreAB : PreOk (pre ++ codeA ++ codeB) := preOk_append_balanced hpreA hbalB
  obtain ⟨kt, lt, hlt_len, hlt_pres, hsT⟩ := htail stAB hpreAB
    (by change mod.funcBodies.getD st.func [] = _; simpa [List.append_assoc] using hbody)
    (by simp [stAB, List.length_append]; omega) hlB_len hlB_pres rfl
  have hsB' : stepN mod kB stA = some stAB := by simpa [stAB, List.append_assoc] using hsB
  have htot := stepN_trans (stepN_trans hsA hsB') hsT
  refine ⟨kA + kB + kt, lt, hlt_len, hlt_pres, ?_⟩
  have hpc_eq : (pre ++ codeA ++ codeB).length + tail.length = pre.length + (codeA ++ codeB ++ tail).length := by
    simp [List.length_append]; omega
  rw [← hpc_eq]
  exact htot

/-- `stepN_binopCode` specialized to `ty = .i64` (all 15 ops). -/
theorem stepN_binopCode_i64 (mod : AuditModule) (st : WState)
    (pre post codeA codeB : List AuditInstr) (base : Nat) (op : BinOp)
    (ba bb : BitVec 128) (s0 : List WVal)
    (hpre : PreOk pre) (hbalA : IsBalanced codeA) (hbalB : IsBalanced codeB)
    (hckA : checkTy (.scalar ba) .i64 = true) (hckB : checkTy (.scalar bb) .i64 = true)
    (hblen : base + 10 ≤ st.locals.length) (hb32 : base + 10 < 4294967296)
    (hbody : mod.funcBodies.getD st.func [] = pre ++ compileBinopCode base .i64 op codeA codeB ++ post)
    (hpc : st.pc = pre.length) (hstack : st.stack = s0)
    (hrunA : ∀ (preA postA : List AuditInstr) (stA : WState),
      PreOk preA → mod.funcBodies.getD stA.func [] = preA ++ codeA ++ postA →
      stA.pc = preA.length → stA.locals = st.locals → stA.mem = st.mem → stA.stack = s0 →
      ∃ kA lA, lA.length = st.locals.length ∧ (∀ j < base, lA[j]? = st.locals[j]?) ∧
        stepN mod kA stA = some { stA with
          pc := preA.length + codeA.length, locals := lA, stack := s0 ++ [wasmValOfTy .i64 (.scalar ba)] })
    (hrunB : ∀ (preB postB : List AuditInstr) (stB : WState) (sB : List WVal),
      PreOk preB → mod.funcBodies.getD stB.func [] = preB ++ codeB ++ postB →
      stB.pc = preB.length → stB.locals.length = st.locals.length →
      (∀ j < base, stB.locals[j]? = st.locals[j]?) → stB.mem = st.mem → stB.stack = sB →
      ∃ kB lB, lB.length = st.locals.length ∧ (∀ j < base, lB[j]? = st.locals[j]?) ∧
        stepN mod kB stB = some { stB with
          pc := preB.length + codeB.length, locals := lB, stack := sB ++ [wasmValOfTy .i64 (.scalar bb)] }) :
    ∃ k locs', locs'.length = st.locals.length ∧ (∀ j < base, locs'[j]? = st.locals[j]?) ∧
      stepN mod k st = some { st with
        pc := pre.length + (compileBinopCode base .i64 op codeA codeB).length,
        locals := locs',
        stack := s0 ++ [wasmValOfTy .i64 (.scalar (evalBinop .i64 op ba bb).1)] } := by
  have hltA : ba.toNat < 2 ^ 64 := by simpa [Ty.scalarWidth] using checkTy_scalar_lt hckA
  have hltB : bb.toNat < 2 ^ 64 := by simpa [Ty.scalarWidth] using checkTy_scalar_lt hckB
  let a64 : BitVec 64 := BitVec.ofNat 64 ba.toNat
  let b64 : BitVec 64 := BitVec.ofNat 64 bb.toNat
  have ha64_toNat : a64.toNat = ba.toNat := by simp [a64, Nat.mod_eq_of_lt hltA]
  have hb64_toNat : b64.toNat = bb.toNat := by simp [b64, Nat.mod_eq_of_lt hltB]
  have hsA : WVal.s64 a64 = Val.toIntOf .i64 ba := by
    unfold WVal.s64 Val.toIntOf Val.toSigned Val.maskToWidth
    simp only [Ty.scalarWidth, Ty.isSigned, show (64 : Nat) ≠ 0 by decide, ↓reduceIte,
      ha64_toNat, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hltA,
      Nat.mod_eq_of_lt (Nat.lt_trans hltA (by decide : 2 ^ 64 < 2 ^ 128))]
  have hsB : WVal.s64 b64 = Val.toIntOf .i64 bb := by
    unfold WVal.s64 Val.toIntOf Val.toSigned Val.maskToWidth
    simp only [Ty.scalarWidth, Ty.isSigned, show (64 : Nat) ≠ 0 by decide, ↓reduceIte,
      hb64_toNat, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hltB,
      Nat.mod_eq_of_lt (Nat.lt_trans hltB (by decide : 2 ^ 64 < 2 ^ 128))]
  have hclamp_eq : ∀ z : Int,
      wasmValOfTy .i64 (.scalar (BitVec.ofNat 128 (clampPack 64 true z).toNat)) =
        .i64 (clampPack 64 true z) := fun z => by
    simp only [wasmValOfTy]
    congr 1; apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_ofNat, BitVec.toNat_ofNat,
      Nat.mod_eq_of_lt (Nat.lt_trans (clampPack 64 true z).isLt (by decide : 2 ^ 64 < 2 ^ 128)),
      Nat.mod_eq_of_lt (clampPack 64 true z).isLt]
  have hcmp_ext : ∀ (p : Prop) [Decidable p],
      BitVec.ofInt 64 (WVal.s32 (if p then (1 : BitVec 32) else 0)) =
        BitVec.ofNat 64 (if p then (1 : BitVec 128) else 0).toNat := by
    intro p _; by_cases hp : p <;> simp [hp] <;> decide
  have runT : ∀ (tail : List AuditInstr) (res : WVal),
      compileBinopCode base .i64 op codeA codeB = codeA ++ codeB ++ tail →
      res = wasmValOfTy .i64 (.scalar (evalBinop .i64 op ba bb).1) →
      (∀ (stAB : WState), PreOk (pre ++ codeA ++ codeB) →
        mod.funcBodies.getD stAB.func [] = (pre ++ codeA ++ codeB) ++ tail ++ post →
        stAB.pc = (pre ++ codeA ++ codeB).length → stAB.locals.length = st.locals.length →
        (∀ j < base, stAB.locals[j]? = st.locals[j]?) →
        stAB.stack = s0 ++ [.i64 a64, .i64 b64] →
        ∃ kt lt, lt.length = st.locals.length ∧ (∀ j < base, lt[j]? = st.locals[j]?) ∧
          stepN mod kt stAB = some { stAB with
            pc := (pre ++ codeA ++ codeB).length + tail.length, locals := lt, stack := s0 ++ [res] }) →
      ∃ k locs', locs'.length = st.locals.length ∧ (∀ j < base, locs'[j]? = st.locals[j]?) ∧
        stepN mod k st = some { st with
          pc := pre.length + (compileBinopCode base .i64 op codeA codeB).length,
          locals := locs',
          stack := s0 ++ [wasmValOfTy .i64 (.scalar (evalBinop .i64 op ba bb).1)] } := by
    intro tail res hsh hres htail
    rw [hsh] at hbody ⊢; rw [← hres]
    exact runAB_tail_helper mod st pre post codeA codeB tail base .i64
      (.i64 a64) (.i64 b64) res s0 hpre hbalA hbalB hbody hpc hstack hrunA hrunB htail
  cases op
  case add =>
    apply runT _ (.i64 (clampPack 64 true (WVal.s64 a64 + WVal.s64 b64))) rfl
    · simp only [evalBinop, satAdd, Ty.scalarWidth, Ty.isScalar, Ty.isSigned,
        show (64 : Nat) ≠ 0 by decide, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      rw [hsA, hsB, hclamp_eq]
    · intro stAB _ hbd hpc' hl' hpr' hst'
      obtain ⟨lt, htl, htp, hst⟩ := stepN_satAdd64 mod stAB (pre ++ codeA ++ codeB) post base a64 b64 s0
        hbd hpc' hst' (by omega) hb32
      exact ⟨29, lt, htl.trans hl', fun j hj => (htp j hj).trans (hpr' j hj), hst⟩
  case sub =>
    apply runT _ (.i64 (clampPack 64 true (WVal.s64 a64 - WVal.s64 b64))) rfl
    · simp only [evalBinop, satSub, Ty.scalarWidth, Ty.isScalar, Ty.isSigned,
        show (64 : Nat) ≠ 0 by decide, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      rw [hsA, hsB, hclamp_eq]
    · intro stAB _ hbd hpc' hl' hpr' hst'
      obtain ⟨lt, htl, htp, hst⟩ := stepN_satSub64 mod stAB (pre ++ codeA ++ codeB) post base a64 b64 s0
        hbd hpc' hst' (by omega) hb32
      exact ⟨29, lt, htl.trans hl', fun j hj => (htp j hj).trans (hpr' j hj), hst⟩
  case mul =>
    apply runT (compileSatMul64Instrs base) (.i64 (clampPack 64 true (WVal.s64 a64 * WVal.s64 b64))) rfl
    · simp only [evalBinop, fixMul, Ty.scalarWidth, Ty.isScalar, Ty.isSigned, Ty.fracBits,
        show (64 : Nat) ≠ 0 by decide, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
        Int.pow_zero, Int.ediv_one]
      rw [hsA, hsB, hclamp_eq]
    · intro stAB _ hbd hpc' hl' hpr' hst'
      obtain ⟨lt, htl, htp, hst⟩ := stepN_satMul64 mod stAB (pre ++ codeA ++ codeB) post base a64 b64 s0
        hbd hpc' hst' (by omega) hb32
      exact ⟨(compileSatMul64Instrs base).length, lt, htl.trans hl',
        fun j hj => (htp j hj).trans (hpr' j hj), hst⟩
  case div =>
    apply runT (compileDivRem64Instrs base false)
      (.i64 (if WVal.s64 b64 = 0 then 0 else clampPack 64 true (WVal.s64 a64 / WVal.s64 b64))) rfl
    · simp only [evalBinop, safeDiv, Ty.scalarWidth, Ty.isScalar, Ty.isSigned, Ty.fracBits,
        show (64 : Nat) ≠ 0 by decide, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
        Int.pow_zero, Int.mul_one]
      rw [hsA, hsB]
      by_cases hbz : Val.toIntOf .i64 bb = 0
      · simp [hbz, wasmValOfTy]
      · simp only [hbz, ↓reduceIte]; rw [hclamp_eq]
    · intro stAB hpreAB hbd hpc' hl' hpr' hst'
      obtain ⟨kt, lt, htl, htp, hst⟩ := stepN_divRem64 mod stAB (pre ++ codeA ++ codeB) post base false a64 b64 s0
        hpreAB hbd hpc' hst' (by omega) hb32
      exact ⟨kt, lt, htl.trans hl', fun j hj => (htp j hj).trans (hpr' j hj), by simpa using hst⟩
  case rem =>
    apply runT (compileDivRem64Instrs base true)
      (.i64 (if WVal.s64 b64 = 0 then 0 else clampPack 64 true (WVal.s64 a64 % WVal.s64 b64))) rfl
    · simp only [evalBinop, safeRem, Ty.scalarWidth, Ty.isScalar, Ty.isSigned,
        show (64 : Nat) ≠ 0 by decide, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      rw [hsA, hsB]
      by_cases hbz : Val.toIntOf .i64 bb = 0
      · simp [hbz, wasmValOfTy]
      · simp only [hbz, ↓reduceIte]; rw [hclamp_eq]
    · intro stAB hpreAB hbd hpc' hl' hpr' hst'
      obtain ⟨kt, lt, htl, htp, hst⟩ := stepN_divRem64 mod stAB (pre ++ codeA ++ codeB) post base true a64 b64 s0
        hpreAB hbd hpc' hst' (by omega) hb32
      exact ⟨kt, lt, htl.trans hl', fun j hj => (htp j hj).trans (hpr' j hj), by simpa using hst⟩
  case band =>
    apply runT [.i64And] (.i64 (a64 &&& b64)) rfl
    · simp only [evalBinop, Val.maskToWidth, Ty.scalarWidth, wasmValOfTy]
      congr 1; apply BitVec.eq_of_toNat_eq
      rw [BitVec.toNat_and, ha64_toNat, hb64_toNat, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
        BitVec.toNat_and,
        Nat.mod_eq_of_lt (Nat.lt_trans (Nat.mod_lt _ (by decide : 0 < 2 ^ 64)) (by decide : 2 ^ 64 < 2 ^ 128)),
        Nat.mod_mod, Nat.mod_eq_of_lt (Nat.and_lt_two_pow ba.toNat hltB)]
    · intro stAB _ hbd hpc' hl' hpr' hst'
      exact ⟨1, stAB.locals, hl', hpr',
        (fe_i64And fe_nil) mod _ _ stAB hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩
  case bor =>
    apply runT [.i64Or] (.i64 (a64 ||| b64)) rfl
    · simp only [evalBinop, Val.maskToWidth, Ty.scalarWidth, wasmValOfTy]
      congr 1; apply BitVec.eq_of_toNat_eq
      rw [BitVec.toNat_or, ha64_toNat, hb64_toNat, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
        BitVec.toNat_or,
        Nat.mod_eq_of_lt (Nat.lt_trans (Nat.mod_lt _ (by decide : 0 < 2 ^ 64)) (by decide : 2 ^ 64 < 2 ^ 128)),
        Nat.mod_mod, Nat.mod_eq_of_lt (Nat.or_lt_two_pow hltA hltB)]
    · intro stAB _ hbd hpc' hl' hpr' hst'
      exact ⟨1, stAB.locals, hl', hpr',
        (fe_i64Or fe_nil) mod _ _ stAB hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩
  case bxor =>
    apply runT [.i64Xor] (.i64 (a64 ^^^ b64)) rfl
    · simp only [evalBinop, Val.maskToWidth, Ty.scalarWidth, wasmValOfTy]
      congr 1; apply BitVec.eq_of_toNat_eq
      rw [BitVec.toNat_xor, ha64_toNat, hb64_toNat, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
        BitVec.toNat_xor,
        Nat.mod_eq_of_lt (Nat.lt_trans (Nat.mod_lt _ (by decide : 0 < 2 ^ 64)) (by decide : 2 ^ 64 < 2 ^ 128)),
        Nat.mod_mod, Nat.mod_eq_of_lt (Nat.xor_lt_two_pow hltA hltB)]
    · intro stAB _ hbd hpc' hl' hpr' hst'
      exact ⟨1, stAB.locals, hl', hpr',
        (fe_i64Xor fe_nil) mod _ _ stAB hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩
  case shl =>
    apply runT [.i64Shl] (.i64 (a64 <<< (b64.toNat % 64))) rfl
    · simp only [evalBinop, Val.maskToWidth, Ty.scalarWidth, wasmValOfTy, show max 64 1 = 64 by decide]
      congr 1; apply BitVec.eq_of_toNat_eq
      rw [BitVec.toNat_shiftLeft, ha64_toNat, hb64_toNat, Nat.shiftLeft_eq,
        BitVec.toNat_ofNat, BitVec.toNat_ofNat, BitVec.toNat_shiftLeft, Nat.shiftLeft_eq,
        Nat.mod_eq_of_lt (Nat.lt_trans (Nat.mod_lt _ (by decide : 0 < 2 ^ 64)) (by decide : 2 ^ 64 < 2 ^ 128)),
        Nat.mod_mod]
      rw [show (2 ^ 128 : Nat) = 2 ^ 64 * 2 ^ 64 by decide, Nat.mod_mul_left_mod]
    · intro stAB _ hbd hpc' hl' hpr' hst'
      exact ⟨1, stAB.locals, hl', hpr',
        (fe_i64Shl fe_nil) mod _ _ stAB hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩
  case shr =>
    apply runT [.i64ShrS] (.i64 (BitVec.ofInt 64 (WVal.s64 a64 / 2 ^ (b64.toNat % 64)))) rfl
    · simp only [evalBinop, Ty.scalarWidth, Ty.isSigned, ↓reduceIte, show max 64 1 = 64 by decide]
      rw [hclamp_eq, hsA, hb64_toNat, Int.shiftRight_eq_div_pow]
      have hbd := toIntOf_shr_in_bounds .i64 ba (bb.toNat % 64) rfl rfl
      simp only [Ty.scalarWidth, show (64 - 1 : Nat) = 63 by decide] at hbd
      congr 1
      simp only [clampPack, show (64 : Nat) ≠ 0 by decide, ↓reduceIte, show (64 - 1 : Nat) = 63 by decide]
      have hcast : ((2 ^ (bb.toNat % 64) : Nat) : Int) = (2 ^ (bb.toNat % 64) : Int) := by simp
      rw [hcast]; congr 1; omega
    · intro stAB _ hbd hpc' hl' hpr' hst'
      exact ⟨1, stAB.locals, hl', hpr',
        (fe_i64ShrS fe_nil) mod _ _ stAB hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩
  case eq =>
    apply runT [.i64Eq, .i64ExtendI32S]
      (.i64 (BitVec.ofInt 64 (WVal.s32 (if a64 = b64 then 1 else 0)))) rfl
    · simp only [evalBinop, wasmValOfTy]
      have hiff : a64 = b64 ↔ Val.toIntOf .i64 ba = Val.toIntOf .i64 bb := by
        rw [← hsA, ← hsB]; exact ⟨fun h => by rw [h], fun h => s64_injective a64 b64 h⟩
      congr 1; simp only [hiff]; exact hcmp_ext _
    · intro stAB _ hbd hpc' hl' hpr' hst'
      exact ⟨2, stAB.locals, hl', hpr',
        (fe_i64Eq (fe_i64ExtendI32S fe_nil)) mod _ _ stAB hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩
  case ne =>
    apply runT [.i64Ne, .i64ExtendI32S]
      (.i64 (BitVec.ofInt 64 (WVal.s32 (if a64 ≠ b64 then 1 else 0)))) rfl
    · simp only [evalBinop, wasmValOfTy]
      have hiff : a64 ≠ b64 ↔ Val.toIntOf .i64 ba ≠ Val.toIntOf .i64 bb := by
        rw [← hsA, ← hsB]; exact ⟨fun h heq => h (s64_injective a64 b64 heq), fun h heq => h (by rw [heq])⟩
      congr 1; simp only [hiff]; exact hcmp_ext _
    · intro stAB _ hbd hpc' hl' hpr' hst'
      exact ⟨2, stAB.locals, hl', hpr',
        (fe_i64Ne (fe_i64ExtendI32S fe_nil)) mod _ _ stAB hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩
  case lt =>
    apply runT [.i64LtS, .i64ExtendI32S]
      (.i64 (BitVec.ofInt 64 (WVal.s32 (if WVal.s64 a64 < WVal.s64 b64 then 1 else 0)))) rfl
    · simp only [evalBinop, wasmValOfTy, ← hsA, ← hsB]; congr 1; exact hcmp_ext _
    · intro stAB _ hbd hpc' hl' hpr' hst'
      exact ⟨2, stAB.locals, hl', hpr',
        (fe_i64LtS (fe_i64ExtendI32S fe_nil)) mod _ _ stAB hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩
  case gt =>
    apply runT [.i64GtS, .i64ExtendI32S]
      (.i64 (BitVec.ofInt 64 (WVal.s32 (if WVal.s64 a64 > WVal.s64 b64 then 1 else 0)))) rfl
    · simp only [evalBinop, wasmValOfTy, ← hsA, ← hsB]; congr 1; exact hcmp_ext _
    · intro stAB _ hbd hpc' hl' hpr' hst'
      exact ⟨2, stAB.locals, hl', hpr',
        (fe_i64GtS (fe_i64ExtendI32S fe_nil)) mod _ _ stAB hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩
  case le =>
    apply runT [.i64LeS, .i64ExtendI32S]
      (.i64 (BitVec.ofInt 64 (WVal.s32 (if WVal.s64 a64 ≤ WVal.s64 b64 then 1 else 0)))) rfl
    · simp only [evalBinop, wasmValOfTy, ← hsA, ← hsB]; congr 1; exact hcmp_ext _
    · intro stAB _ hbd hpc' hl' hpr' hst'
      exact ⟨2, stAB.locals, hl', hpr',
        (fe_i64LeS (fe_i64ExtendI32S fe_nil)) mod _ _ stAB hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩
  case ge =>
    apply runT [.i64GeS, .i64ExtendI32S]
      (.i64 (BitVec.ofInt 64 (WVal.s32 (if WVal.s64 a64 ≥ WVal.s64 b64 then 1 else 0)))) rfl
    · simp only [evalBinop, wasmValOfTy, ← hsA, ← hsB]; congr 1; exact hcmp_ext _
    · intro stAB _ hbd hpc' hl' hpr' hst'
      exact ⟨2, stAB.locals, hl', hpr',
        (fe_i64GeS (fe_i64ExtendI32S fe_nil)) mod _ _ stAB hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩

set_option maxHeartbeats 800000 in
/-- `stepN_binopCode` specialized to scalars with `ty.scalarWidth ≤ 32`
    (`i8`, `u8`, `i16`, `u16`, `i32`, `fix16`, `q15`, `q12`, `bam16`). -/
theorem stepN_binopCode_w32 (mod : AuditModule) (st : WState)
    (pre post codeA codeB : List AuditInstr) (base : Nat) (ty : Ty) (op : BinOp)
    (ba bb : BitVec 128) (s0 : List WVal)
    (hpre : PreOk pre) (hbalA : IsBalanced codeA) (hbalB : IsBalanced codeB)
    (hs : ty.isScalar = true) (hw32 : ty.scalarWidth ≤ 32)
    (hckA : checkTy (.scalar ba) ty = true) (hckB : checkTy (.scalar bb) ty = true)
    (hblen : base + 10 ≤ st.locals.length) (hb32 : base + 10 < 4294967296)
    (hbody : mod.funcBodies.getD st.func [] = pre ++ compileBinopCode base ty op codeA codeB ++ post)
    (hpc : st.pc = pre.length) (hstack : st.stack = s0)
    (hrunA : ∀ (preA postA : List AuditInstr) (stA : WState),
      PreOk preA → mod.funcBodies.getD stA.func [] = preA ++ codeA ++ postA →
      stA.pc = preA.length → stA.locals = st.locals → stA.mem = st.mem → stA.stack = s0 →
      ∃ kA lA, lA.length = st.locals.length ∧ (∀ j < base, lA[j]? = st.locals[j]?) ∧
        stepN mod kA stA = some { stA with
          pc := preA.length + codeA.length, locals := lA, stack := s0 ++ [wasmValOfTy ty (.scalar ba)] })
    (hrunB : ∀ (preB postB : List AuditInstr) (stB : WState) (sB : List WVal),
      PreOk preB → mod.funcBodies.getD stB.func [] = preB ++ codeB ++ postB →
      stB.pc = preB.length → stB.locals.length = st.locals.length →
      (∀ j < base, stB.locals[j]? = st.locals[j]?) → stB.mem = st.mem → stB.stack = sB →
      ∃ kB lB, lB.length = st.locals.length ∧ (∀ j < base, lB[j]? = st.locals[j]?) ∧
        stepN mod kB stB = some { stB with
          pc := preB.length + codeB.length, locals := lB, stack := sB ++ [wasmValOfTy ty (.scalar bb)] }) :
    ∃ k locs', locs'.length = st.locals.length ∧ (∀ j < base, locs'[j]? = st.locals[j]?) ∧
      stepN mod k st = some { st with
        pc := pre.length + (compileBinopCode base ty op codeA codeB).length,
        locals := locs',
        stack := s0 ++ [wasmValOfTy ty (.scalar (evalBinop ty op ba bb).1)] } := by
  have hw0 : ty.scalarWidth ≠ 0 := by cases ty <;> first | exact Bool.noConfusion hs | decide
  have hi64 : ty ≠ .i64 := by intro h; subst h; exact absurd hw32 (by decide)
  have hw_val_eq : ∀ b : BitVec 128, wasmValOfTy ty (.scalar b) = .i32 (BitVec.ofNat 32 b.toNat) := fun b => by
    cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl hi64 | rfl
  have hltA : ba.toNat < 2 ^ ty.scalarWidth := checkTy_scalar_lt hckA
  have hltB : bb.toNat < 2 ^ ty.scalarWidth := checkTy_scalar_lt hckB
  have hltA32 : ba.toNat < 2 ^ 32 := Nat.lt_of_lt_of_le hltA (Nat.pow_le_pow_right (by decide) hw32)
  have hltB32 : bb.toNat < 2 ^ 32 := Nat.lt_of_lt_of_le hltB (Nat.pow_le_pow_right (by decide) hw32)
  let a32 : BitVec 32 := BitVec.ofNat 32 ba.toNat
  let b32 : BitVec 32 := BitVec.ofNat 32 bb.toNat
  have ha32_toNat : a32.toNat = ba.toNat := by simp [a32, Nat.mod_eq_of_lt hltA32]
  have hb32_toNat : b32.toNat = bb.toNat := by simp [b32, Nat.mod_eq_of_lt hltB32]
  have hboundA := toIntOf_in_scalarBounds ty hs hw32 ba
  have hboundB := toIntOf_in_scalarBounds ty hs hw32 bb
  have hbounds_i64 := scalarBounds_in_i64 ty hs hw32
  have hrangeA : -(2 ^ 31 : Int) ≤ Val.toIntOf ty ba ∧ Val.toIntOf ty ba ≤ 2 ^ 31 - 1 := by
    cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl hi64 |
      (simp only [scalarLoInt, scalarHiInt, Ty.scalarWidth, Ty.isSigned, ↓reduceIte] at hboundA; omega)
  have hrangeB : -(2 ^ 31 : Int) ≤ Val.toIntOf ty bb ∧ Val.toIntOf ty bb ≤ 2 ^ 31 - 1 := by
    cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl hi64 |
      (simp only [scalarLoInt, scalarHiInt, Ty.scalarWidth, Ty.isSigned, ↓reduceIte] at hboundB; omega)
  have hs64_A : WVal.s64 (BitVec.ofInt 64 (Val.toIntOf ty ba)) = Val.toIntOf ty ba :=
    s64_ofInt_in_range _ (by omega) (by omega)
  have hs64_B : WVal.s64 (BitVec.ofInt 64 (Val.toIntOf ty bb)) = Val.toIntOf ty bb :=
    s64_ofInt_in_range _ (by omega) (by omega)
  -- Helper: run `codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty ++ mid`
  have runWidened : ∀ (mid : List AuditInstr) (res : WVal),
      compileBinopCode base ty op codeA codeB =
        codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty ++ mid →
      res = wasmValOfTy ty (.scalar (evalBinop ty op ba bb).1) →
      (∀ (stW : WState),
        PreOk (pre ++ codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty) →
        mod.funcBodies.getD stW.func [] =
          (pre ++ codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty) ++ mid ++ post →
        stW.pc = (pre ++ codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty).length →
        stW.locals.length = st.locals.length →
        (∀ j < base, stW.locals[j]? = st.locals[j]?) →
        stW.stack = s0 ++ [.i64 (BitVec.ofInt 64 (Val.toIntOf ty ba)),
                           .i64 (BitVec.ofInt 64 (Val.toIntOf ty bb))] →
        ∃ km lm, lm.length = st.locals.length ∧ (∀ j < base, lm[j]? = st.locals[j]?) ∧
          stepN mod km stW = some { stW with
            pc := (pre ++ codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty).length + mid.length,
            locals := lm, stack := s0 ++ [res] }) →
      ∃ k locs', locs'.length = st.locals.length ∧ (∀ j < base, locs'[j]? = st.locals[j]?) ∧
        stepN mod k st = some { st with
          pc := pre.length + (compileBinopCode base ty op codeA codeB).length,
          locals := locs',
          stack := s0 ++ [wasmValOfTy ty (.scalar (evalBinop ty op ba bb).1)] } := by
    intro mid res hshape hres hmid
    rw [hshape] at hbody ⊢
    obtain ⟨kA, lA, hlA_len, hlA_pres, hsA⟩ := hrunA pre (widenToI64 ty ++ codeB ++ widenToI64 ty ++ mid ++ post)
      st hpre (by simpa [List.append_assoc] using hbody) hpc rfl rfl hstack
    let stA : WState := { st with
      pc := pre.length + codeA.length, locals := lA, stack := s0 ++ [.i32 a32] }
    have hsA' : stepN mod kA st = some stA := by simpa [stA, hw_val_eq, a32] using hsA
    have hsWA := stepN_widenToI64 mod stA (pre ++ codeA) (codeB ++ widenToI64 ty ++ mid ++ post)
      ty hs hw32 ba hckA s0
      (by change mod.funcBodies.getD st.func [] = _; simpa [List.append_assoc] using hbody)
      (by simp [stA]) rfl
    let stWA : WState := { stA with
      pc := (pre ++ codeA).length + (widenToI64 ty).length,
      stack := s0 ++ [.i64 (BitVec.ofInt 64 (Val.toIntOf ty ba))] }
    have hpreWA : PreOk (pre ++ codeA ++ widenToI64 ty) :=
      preOk_append_balanced (preOk_append_balanced hpre hbalA) (isBalanced_widenToI64 ty)
    obtain ⟨kB, lB, hlB_len, hlB_pres, hsB⟩ := hrunB (pre ++ codeA ++ widenToI64 ty)
      (widenToI64 ty ++ mid ++ post) stWA (s0 ++ [.i64 (BitVec.ofInt 64 (Val.toIntOf ty ba))]) hpreWA
      (by change mod.funcBodies.getD st.func [] = _; simpa [List.append_assoc] using hbody)
      (by simp [stWA, List.length_append]; omega) hlA_len hlA_pres rfl rfl
    let stB : WState := { stWA with
      pc := (pre ++ codeA ++ widenToI64 ty).length + codeB.length,
      locals := lB, stack := (s0 ++ [.i64 (BitVec.ofInt 64 (Val.toIntOf ty ba))]) ++ [.i32 b32] }
    have hsB' : stepN mod kB stWA = some stB := by simpa [stB, hw_val_eq, b32] using hsB
    have hsWB := stepN_widenToI64 mod stB (pre ++ codeA ++ widenToI64 ty ++ codeB) (mid ++ post)
      ty hs hw32 bb hckB (s0 ++ [.i64 (BitVec.ofInt 64 (Val.toIntOf ty ba))])
      (by change mod.funcBodies.getD st.func [] = _; simpa [List.append_assoc] using hbody)
      (by simp [stB, List.length_append]; omega) rfl
    let stW : WState := { stB with
      pc := (pre ++ codeA ++ widenToI64 ty ++ codeB).length + (widenToI64 ty).length,
      stack := s0 ++ [.i64 (BitVec.ofInt 64 (Val.toIntOf ty ba)),
                      .i64 (BitVec.ofInt 64 (Val.toIntOf ty bb))] }
    have hsWB' : stepN mod (widenToI64 ty).length stB = some stW := by
      simpa [stW, List.append_assoc] using hsWB
    have hpreW : PreOk (pre ++ codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty) :=
      preOk_append_balanced (preOk_append_balanced hpreWA hbalB) (isBalanced_widenToI64 ty)
    obtain ⟨km, lm, hlm_len, hlm_pres, hsM⟩ := hmid stW hpreW
      (by change mod.funcBodies.getD st.func [] = _; simpa [List.append_assoc] using hbody)
      (by simp [stW, List.length_append]; omega) hlB_len hlB_pres rfl
    have htot := stepN_trans (stepN_trans (stepN_trans (stepN_trans hsA' hsWA) hsB') hsWB') hsM
    refine ⟨kA + (widenToI64 ty).length + kB + (widenToI64 ty).length + km, lm, hlm_len, hlm_pres, ?_⟩
    simp only [stW, stB, stWA, stA, List.length_append] at htot ⊢
    rw [← hres]; simpa [Nat.add_assoc] using htot
  -- Helper: clamp + narrow from `i64 (BitVec.ofInt 64 z)` to `wasmValOfTy ty (clampPack ...)`
  have runClampNarrow : ∀ (preC : List AuditInstr) (stC : WState) (z : Int),
      -(2 ^ 63 : Int) ≤ z → z < 2 ^ 63 →
      mod.funcBodies.getD stC.func [] =
        preC ++ (clampI64Instrs (base % 4294967296) (scalarLoInt ty) (scalarHiInt ty) ++
          narrowFromI64 ty) ++ post →
      stC.pc = preC.length →
      stC.locals.length = st.locals.length →
      (∀ j < base, stC.locals[j]? = st.locals[j]?) →
      stC.stack = s0 ++ [.i64 (BitVec.ofInt 64 z)] →
      ∃ kc lc, lc.length = st.locals.length ∧ (∀ j < base, lc[j]? = st.locals[j]?) ∧
        stepN mod kc stC = some { stC with
          pc := preC.length + (clampI64Instrs (base % 4294967296) (scalarLoInt ty) (scalarHiInt ty) ++
            narrowFromI64 ty).length,
          locals := lc,
          stack := s0 ++ [wasmValOfTy ty (.scalar (BitVec.ofNat 128 (clampPack ty.scalarWidth ty.isSigned z).toNat))] } := by
    intro preC stC z hlo hhi hbd hpc' hl' hpr' hst'
    have hm0 : base % 4294967296 = base := Nat.mod_eq_of_lt (by omega)
    have hsCl := stepN_clampI64 mod stC preC (narrowFromI64 ty ++ post)
      (base % 4294967296) (scalarLoInt ty) (scalarHiInt ty) (BitVec.ofInt 64 z) s0
      (by simpa [List.append_assoc] using hbd) hpc' hst'
      (by rw [hm0, Nat.mod_eq_of_lt (by omega)]; omega)
    let lo64 : BitVec 64 := BitVec.ofInt 64 (scalarLoInt ty)
    let hi64 : BitVec 64 := BitVec.ofInt 64 (scalarHiInt ty)
    let v0 : BitVec 64 := BitVec.ofInt 64 z
    let v1 : BitVec 64 := if WVal.s64 v0 < WVal.s64 lo64 then lo64 else v0
    let v2 : BitVec 64 := if WVal.s64 v1 > WVal.s64 hi64 then hi64 else v1
    have hv2_eq : v2 = BitVec.ofInt 64 (max (scalarLoInt ty) (min (scalarHiInt ty) z)) := by
      have hs0 : WVal.s64 v0 = z := s64_ofInt_in_range z hlo hhi
      have hslo : WVal.s64 lo64 = scalarLoInt ty :=
        s64_ofInt_in_range _ hbounds_i64.1 (by omega)
      have hshi : WVal.s64 hi64 = scalarHiInt ty :=
        s64_ofInt_in_range _ (by omega) hbounds_i64.2.2
      dsimp only [v2, v1]
      by_cases h1 : z < scalarLoInt ty
      · have h1' : WVal.s64 v0 < WVal.s64 lo64 := by rw [hs0, hslo]; exact h1
        have h2' : ¬(WVal.s64 lo64 > WVal.s64 hi64) := by rw [hslo, hshi]; omega
        simp only [h1', h2', ↓reduceIte]; dsimp only [lo64]; congr 1; omega
      · have h1' : ¬(WVal.s64 v0 < WVal.s64 lo64) := by rw [hs0, hslo]; exact h1
        by_cases h2 : z > scalarHiInt ty
        · have h2' : WVal.s64 v0 > WVal.s64 hi64 := by rw [hs0, hshi]; exact h2
          simp only [h1', h2', ↓reduceIte]; dsimp only [hi64]; congr 1; omega
        · have h2' : ¬(WVal.s64 v0 > WVal.s64 hi64) := by rw [hs0, hshi]; exact h2
          simp only [h1', h2', ↓reduceIte]; dsimp only [v0]; congr 1; omega
    let stN : WState := { stC with
      pc := preC.length + (clampI64Instrs (base % 4294967296) (scalarLoInt ty) (scalarHiInt ty)).length,
      locals := (stC.locals.set (base % 4294967296 % 4294967296) (.i64 v0)).set (base % 4294967296 % 4294967296) (.i64 v1),
      stack := s0 ++ [.i64 v2] }
    have hsNar := stepN_narrowFromI64 mod stN
      (preC ++ clampI64Instrs (base % 4294967296) (scalarLoInt ty) (scalarHiInt ty)) post ty hs hw32 v2 s0
      (by change mod.funcBodies.getD stC.func [] = _; simpa [List.append_assoc] using hbd)
      (by simp [stN, List.length_append]) rfl
    have hcl_eq : (if ty.scalarWidth == 8 then BitVec.ofNat 32 (v2.toNat % 2 ^ 32) &&& BitVec.ofNat 32 255
        else if ty.scalarWidth == 16 then BitVec.ofNat 32 (v2.toNat % 2 ^ 32) &&& BitVec.ofNat 32 65535
        else BitVec.ofNat 32 (v2.toNat % 2 ^ 32)) =
        BitVec.ofNat 32 (BitVec.ofNat 128 (clampPack ty.scalarWidth ty.isSigned z).toNat).toNat := by
      have h1 := clampI64_to_ty_eq_clampPack ty hs hw32 z hlo hhi
      have hcp_lt : (clampPack ty.scalarWidth ty.isSigned z).toNat < 2 ^ 128 :=
        Nat.lt_of_lt_of_le (clampPack ty.scalarWidth ty.isSigned z).isLt (Nat.pow_le_pow_right (by decide) (by omega))
      rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hcp_lt]
      exact h1
    have htot := stepN_trans hsCl hsNar
    refine ⟨(clampI64Instrs (base % 4294967296) (scalarLoInt ty) (scalarHiInt ty)).length + (narrowFromI64 ty).length,
      stN.locals, by simp [stN, hl'], fun j hj => by
      simp [stN, hm0, List.getElem?_set_ne (show base ≠ j by omega), hpr' j hj], ?_⟩
    rw [hw_val_eq, ← hcl_eq]
    have hpc_eq : (preC ++ clampI64Instrs (base % 4294967296) (scalarLoInt ty) (scalarHiInt ty)).length +
        (narrowFromI64 ty).length =
        preC.length + (clampI64Instrs (base % 4294967296) (scalarLoInt ty) (scalarHiInt ty) ++
          narrowFromI64 ty).length := by simp [List.length_append]; omega
    rw [← hpc_eq]
    exact htot
  -- Dispatch all 15 `op` cases
  cases op
  case add =>
    have hsh : compileBinopCode base ty .add codeA codeB =
        codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty ++
          ([.i64Add] ++ (clampI64Instrs (base % 4294967296) (scalarLoInt ty) (scalarHiInt ty) ++ narrowFromI64 ty)) := by
      cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl hi64 |
        simp [compileBinopCode, Ty.isScalar, Ty.scalarWidth, List.append_assoc,
          show (8 : Nat) ≤ 32 by decide, show (16 : Nat) ≤ 32 by decide]
    apply runWidened _ (wasmValOfTy ty (.scalar (evalBinop ty .add ba bb).1)) hsh rfl
    intro stW _ hbd hpc' hl' hpr' hst'
    have hadd := (BitVec.ofInt_add (n := 64) (Val.toIntOf ty ba) (Val.toIntOf ty bb)).symm
    have hs1 := (fe_i64Add fe_nil) mod (pre ++ codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty)
      ((clampI64Instrs (base % 4294967296) (scalarLoInt ty) (scalarHiInt ty) ++ narrowFromI64 ty) ++ post)
      stW (by simpa [List.append_assoc] using hbd) hpc' rfl (by simpa [List.append_assoc] using hst')
    rw [hadd] at hs1
    let st1 : WState := { stW with
      pc := (pre ++ codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty).length + 1,
      stack := s0 ++ [.i64 (BitVec.ofInt 64 (Val.toIntOf ty ba + Val.toIntOf ty bb))] }
    obtain ⟨kc, lc, hcl, hcp, hsC⟩ := runClampNarrow
      (pre ++ codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty ++ [.i64Add]) st1
      (Val.toIntOf ty ba + Val.toIntOf ty bb) (by omega) (by omega)
      (by change mod.funcBodies.getD stW.func [] = _; simpa [List.append_assoc] using hbd)
      (by simp [st1, List.length_append]; omega) hl' hpr' rfl
    refine ⟨1 + kc, lc, hcl, hcp, ?_⟩
    have htot := stepN_trans hs1 hsC
    have hpc_e : (pre ++ codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty ++ [AuditInstr.i64Add]).length +
        (clampI64Instrs (base % 4294967296) (scalarLoInt ty) (scalarHiInt ty) ++ narrowFromI64 ty).length =
        (pre ++ codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty).length +
        ([AuditInstr.i64Add] ++ (clampI64Instrs (base % 4294967296) (scalarLoInt ty) (scalarHiInt ty) ++ narrowFromI64 ty)).length := by
      simp [List.length_append]; omega
    simp only [evalBinop, satAdd, hw0, hs, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    rw [← hpc_e]; exact htot
  case sub =>
    have hsh : compileBinopCode base ty .sub codeA codeB =
        codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty ++
          ([.i64Sub] ++ (clampI64Instrs (base % 4294967296) (scalarLoInt ty) (scalarHiInt ty) ++ narrowFromI64 ty)) := by
      cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl hi64 |
        simp [compileBinopCode, Ty.isScalar, Ty.scalarWidth, List.append_assoc,
          show (8 : Nat) ≤ 32 by decide, show (16 : Nat) ≤ 32 by decide]
    apply runWidened _ (wasmValOfTy ty (.scalar (evalBinop ty .sub ba bb).1)) hsh rfl
    intro stW _ hbd hpc' hl' hpr' hst'
    have hsub := bv64_ofInt_sub (Val.toIntOf ty ba) (Val.toIntOf ty bb)
    have hs1 := (fe_i64Sub fe_nil) mod (pre ++ codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty)
      ((clampI64Instrs (base % 4294967296) (scalarLoInt ty) (scalarHiInt ty) ++ narrowFromI64 ty) ++ post)
      stW (by simpa [List.append_assoc] using hbd) hpc' rfl (by simpa [List.append_assoc] using hst')
    rw [hsub] at hs1
    let st1 : WState := { stW with
      pc := (pre ++ codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty).length + 1,
      stack := s0 ++ [.i64 (BitVec.ofInt 64 (Val.toIntOf ty ba - Val.toIntOf ty bb))] }
    obtain ⟨kc, lc, hcl, hcp, hsC⟩ := runClampNarrow
      (pre ++ codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty ++ [.i64Sub]) st1
      (Val.toIntOf ty ba - Val.toIntOf ty bb) (by omega) (by omega)
      (by change mod.funcBodies.getD stW.func [] = _; simpa [List.append_assoc] using hbd)
      (by simp [st1, List.length_append]; omega) hl' hpr' rfl
    refine ⟨1 + kc, lc, hcl, hcp, ?_⟩
    have htot := stepN_trans hs1 hsC
    have hpc_e : (pre ++ codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty ++ [AuditInstr.i64Sub]).length +
        (clampI64Instrs (base % 4294967296) (scalarLoInt ty) (scalarHiInt ty) ++ narrowFromI64 ty).length =
        (pre ++ codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty).length +
        ([AuditInstr.i64Sub] ++ (clampI64Instrs (base % 4294967296) (scalarLoInt ty) (scalarHiInt ty) ++ narrowFromI64 ty)).length := by
      simp [List.length_append]; omega
    simp only [evalBinop, satSub, hw0, hs, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    rw [← hpc_e]; exact htot
  case mul =>
    let shiftCode : List AuditInstr :=
      if ty.fracBits > 0 then [.i64Const (BitVec.ofNat 64 ty.fracBits), .i64ShrS] else []
    have hsh : compileBinopCode base ty .mul codeA codeB =
        codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty ++
          ((.i64Mul :: shiftCode) ++
            (clampI64Instrs (base % 4294967296) (scalarLoInt ty) (scalarHiInt ty) ++ narrowFromI64 ty)) := by
      cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl hi64 |
        simp [compileBinopCode, shiftCode, Ty.isScalar, Ty.scalarWidth, Ty.fracBits, List.append_assoc,
          show (8 : Nat) ≤ 32 by decide, show (16 : Nat) ≤ 32 by decide]
    apply runWidened _ (wasmValOfTy ty (.scalar (evalBinop ty .mul ba bb).1)) hsh rfl
    intro stW _ hbd hpc' hl' hpr' hst'
    have hprod_bound : -(2 ^ 63 : Int) ≤ Val.toIntOf ty ba * Val.toIntOf ty bb ∧
        Val.toIntOf ty ba * Val.toIntOf ty bb < 2 ^ 63 := by
      have hAabs : (Val.toIntOf ty ba).natAbs ≤ 2 ^ 31 := by omega
      have hBabs : (Val.toIntOf ty bb).natAbs ≤ 2 ^ 31 := by omega
      have hmul_le : (Val.toIntOf ty ba * Val.toIntOf ty bb).natAbs ≤ 2 ^ 62 := by
        rw [Int.natAbs_mul]
        calc (Val.toIntOf ty ba).natAbs * (Val.toIntOf ty bb).natAbs
            ≤ 2 ^ 31 * 2 ^ 31 := Nat.mul_le_mul hAabs hBabs
          _ = 2 ^ 62 := by decide
      omega
    have hmul_bv : BitVec.ofInt 64 (Val.toIntOf ty ba) * BitVec.ofInt 64 (Val.toIntOf ty bb) =
        BitVec.ofInt 64 (Val.toIntOf ty ba * Val.toIntOf ty bb) :=
      (BitVec.ofInt_mul (n := 64) (Val.toIntOf ty ba) (Val.toIntOf ty bb)).symm
    have hq_bound : -(2 ^ 63 : Int) ≤ (Val.toIntOf ty ba * Val.toIntOf ty bb) / (2 ^ ty.fracBits : Int) ∧
        (Val.toIntOf ty ba * Val.toIntOf ty bb) / (2 ^ ty.fracBits : Int) < 2 ^ 63 := by
      cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl hi64 |
        (simp only [Ty.fracBits]; omega)
    have hfe_ms : FlatExec (.i64Mul :: shiftCode) stW.locals
        (s0 ++ [.i64 (BitVec.ofInt 64 (Val.toIntOf ty ba))] ++ [.i64 (BitVec.ofInt 64 (Val.toIntOf ty bb))])
        stW.locals (s0 ++ [.i64 (BitVec.ofInt 64 ((Val.toIntOf ty ba * Val.toIntOf ty bb) / (2 ^ ty.fracBits : Int)))]) := by
      apply fe_i64Mul; rw [hmul_bv]
      by_cases hfb : ty.fracBits > 0
      · simp only [shiftCode, hfb, ↓reduceIte]
        apply fe_i64Const; apply fe_i64ShrS
        have hfb_lt : ty.fracBits < 64 := by cases ty <;> first | exact Bool.noConfusion hs | decide
        rw [s64_ofInt_in_range _ hprod_bound.1 hprod_bound.2,
          BitVec.toNat_ofNat, Nat.mod_eq_of_lt (show ty.fracBits < 2 ^ 64 by omega), Nat.mod_eq_of_lt hfb_lt]
        exact fe_nil
      · have hfb0 : ty.fracBits = 0 := by omega
        simp only [shiftCode, hfb, ↓reduceIte, hfb0, Int.pow_zero, Int.ediv_one]
        exact fe_nil
    have hs1 := hfe_ms mod (pre ++ codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty)
      ((clampI64Instrs (base % 4294967296) (scalarLoInt ty) (scalarHiInt ty) ++ narrowFromI64 ty) ++ post)
      stW (by simpa [List.append_assoc] using hbd) hpc' rfl (by simpa [List.append_assoc] using hst')
    let st1 : WState := { stW with
      pc := (pre ++ codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty).length + (.i64Mul :: shiftCode).length,
      stack := s0 ++ [.i64 (BitVec.ofInt 64 ((Val.toIntOf ty ba * Val.toIntOf ty bb) / (2 ^ ty.fracBits : Int)))] }
    obtain ⟨kc, lc, hcl, hcp, hsC⟩ := runClampNarrow
      (pre ++ codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty ++ (.i64Mul :: shiftCode)) st1
      ((Val.toIntOf ty ba * Val.toIntOf ty bb) / (2 ^ ty.fracBits : Int)) hq_bound.1 hq_bound.2
      (by change mod.funcBodies.getD stW.func [] = _; simpa [List.append_assoc] using hbd)
      (by simp [st1, List.length_append]; omega) hl' hpr' rfl
    refine ⟨(.i64Mul :: shiftCode).length + kc, lc, hcl, hcp, ?_⟩
    have htot := stepN_trans hs1 hsC
    have hpc_e : (pre ++ codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty ++ (.i64Mul :: shiftCode)).length +
        (clampI64Instrs (base % 4294967296) (scalarLoInt ty) (scalarHiInt ty) ++ narrowFromI64 ty).length =
        (pre ++ codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty).length +
        ((.i64Mul :: shiftCode) ++ (clampI64Instrs (base % 4294967296) (scalarLoInt ty) (scalarHiInt ty) ++ narrowFromI64 ty)).length := by
      simp [List.length_append]; omega
    simp only [evalBinop, fixMul, hw0, hs, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    rw [← hpc_e]; exact htot
  case div =>
    let scaleCode : List AuditInstr :=
      if ty.fracBits > 0 then [.i64Const (BitVec.ofNat 64 ty.fracBits), .i64Shl] else []
    have hsh : compileBinopCode base ty .div codeA codeB =
        codeA ++ widenToI64 ty ++ scaleCode ++ codeB ++ widenToI64 ty ++
          compileDivRem64Instrs base false ++
          (clampI64Instrs (base % 4294967296) (scalarLoInt ty) (scalarHiInt ty) ++ narrowFromI64 ty) := by
      cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl hi64 |
        simp [compileBinopCode, scaleCode, Ty.isScalar, Ty.scalarWidth, Ty.fracBits, List.append_assoc,
          show (8 : Nat) ≤ 32 by decide, show (16 : Nat) ≤ 32 by decide]
    rw [hsh] at hbody ⊢
    obtain ⟨kA, lA, hlA_len, hlA_pres, hsA⟩ := hrunA pre
      (widenToI64 ty ++ scaleCode ++ codeB ++ widenToI64 ty ++ compileDivRem64Instrs base false ++
        (clampI64Instrs (base % 4294967296) (scalarLoInt ty) (scalarHiInt ty) ++ narrowFromI64 ty) ++ post)
      st hpre (by simpa [List.append_assoc] using hbody) hpc rfl rfl hstack
    let stA : WState := { st with
      pc := pre.length + codeA.length, locals := lA, stack := s0 ++ [.i32 a32] }
    have hsA' : stepN mod kA st = some stA := by simpa [stA, hw_val_eq, a32] using hsA
    have hsWA := stepN_widenToI64 mod stA (pre ++ codeA)
      (scaleCode ++ codeB ++ widenToI64 ty ++ compileDivRem64Instrs base false ++
        (clampI64Instrs (base % 4294967296) (scalarLoInt ty) (scalarHiInt ty) ++ narrowFromI64 ty) ++ post)
      ty hs hw32 ba hckA s0
      (by change mod.funcBodies.getD st.func [] = _; simpa [List.append_assoc] using hbody)
      (by simp [stA]) rfl
    let stWA : WState := { stA with
      pc := (pre ++ codeA).length + (widenToI64 ty).length,
      stack := s0 ++ [.i64 (BitVec.ofInt 64 (Val.toIntOf ty ba))] }
    have hscaled_bound : -(2 ^ 63 : Int) ≤ Val.toIntOf ty ba * (2 ^ ty.fracBits : Int) ∧
        Val.toIntOf ty ba * (2 ^ ty.fracBits : Int) < 2 ^ 63 := by
      cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl hi64 |
        (simp only [Ty.fracBits, scalarLoInt, scalarHiInt, Ty.scalarWidth, Ty.isSigned, ↓reduceIte] at hboundA ⊢; omega)
    have hfe_sc : FlatExec scaleCode lA (s0 ++ [.i64 (BitVec.ofInt 64 (Val.toIntOf ty ba))])
        lA (s0 ++ [.i64 (BitVec.ofInt 64 (Val.toIntOf ty ba * (2 ^ ty.fracBits : Int)))]) := by
      by_cases hfb : ty.fracBits > 0
      · simp only [scaleCode, hfb, ↓reduceIte]
        apply fe_i64Const; apply fe_i64Shl
        have hfb_lt : ty.fracBits < 64 := by cases ty <;> first | exact Bool.noConfusion hs | decide
        rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (show ty.fracBits < 2 ^ 64 by omega), Nat.mod_eq_of_lt hfb_lt]
        have hshl_eq : BitVec.ofInt 64 (Val.toIntOf ty ba) <<< ty.fracBits =
            BitVec.ofInt 64 (Val.toIntOf ty ba * (2 ^ ty.fracBits : Int)) := by
          have h1 : BitVec.ofInt 64 (Val.toIntOf ty ba) <<< ty.fracBits =
              BitVec.ofInt 64 (Val.toIntOf ty ba) * BitVec.ofInt 64 (2 ^ ty.fracBits : Int) := by
            apply BitVec.eq_of_toNat_eq
            rw [BitVec.toNat_shiftLeft, Nat.shiftLeft_eq, BitVec.toNat_mul, BitVec.toNat_ofInt, BitVec.toNat_ofInt]
            have hpow_lt : 2 ^ ty.fracBits < 2 ^ 64 := Nat.pow_lt_pow_right (by decide) hfb_lt
            have hpow_ltI : ((2 ^ ty.fracBits : Nat) : Int) < ((2 ^ 64 : Nat) : Int) := by exact_mod_cast hpow_lt
            have hcast : ((2 ^ ty.fracBits : Nat) : Int) = (2 ^ ty.fracBits : Int) := by simp
            have hmod : (((2 ^ ty.fracBits : Int) % (2 ^ 64 : Nat)).toNat) = 2 ^ ty.fracBits := by
              rw [← hcast, Int.emod_eq_of_lt (Int.natCast_nonneg _) hpow_ltI]; rfl
            rw [hmod]
          rw [h1, ← BitVec.ofInt_mul]
        rw [hshl_eq]; exact fe_nil
      · have hfb0 : ty.fracBits = 0 := by omega
        simp only [scaleCode, hfb, ↓reduceIte, hfb0, Int.pow_zero, Int.mul_one]
        exact fe_nil
    have hsSc := hfe_sc mod (pre ++ codeA ++ widenToI64 ty) _ stWA
      (by change mod.funcBodies.getD st.func [] = _; simpa [List.append_assoc] using hbody)
      (by simp [stWA, List.length_append]; omega) rfl rfl
    let scaledA : BitVec 64 := BitVec.ofInt 64 (Val.toIntOf ty ba * (2 ^ ty.fracBits : Int))
    let stSc : WState := { stWA with
      pc := (pre ++ codeA ++ widenToI64 ty).length + scaleCode.length,
      stack := s0 ++ [.i64 scaledA] }
    have hbalSc : IsBalanced scaleCode := by
      by_cases hfb : ty.fracBits > 0
      · simp only [scaleCode, hfb, ↓reduceIte]
        simpa using IsBalanced.append (.flat (.i64Const (BitVec.ofNat 64 ty.fracBits)) trivial) (.flat .i64Shl trivial)
      · simp only [scaleCode, hfb, ↓reduceIte]; exact .nil
    have hpreSc : PreOk (pre ++ codeA ++ widenToI64 ty ++ scaleCode) :=
      preOk_append_balanced (preOk_append_balanced (preOk_append_balanced hpre hbalA) (isBalanced_widenToI64 ty)) hbalSc
    obtain ⟨kB, lB, hlB_len, hlB_pres, hsB⟩ := hrunB (pre ++ codeA ++ widenToI64 ty ++ scaleCode) _ stSc
      (s0 ++ [.i64 scaledA]) hpreSc
      (by change mod.funcBodies.getD st.func [] = _; simpa [List.append_assoc] using hbody)
      (by simp [stSc, List.length_append]; omega) hlA_len hlA_pres rfl rfl
    let stB : WState := { stSc with
      pc := (pre ++ codeA ++ widenToI64 ty ++ scaleCode).length + codeB.length,
      locals := lB, stack := (s0 ++ [.i64 scaledA]) ++ [.i32 b32] }
    have hsB' : stepN mod kB stSc = some stB := by simpa [stB, hw_val_eq, b32] using hsB
    have hsWB := stepN_widenToI64 mod stB (pre ++ codeA ++ widenToI64 ty ++ scaleCode ++ codeB) _
      ty hs hw32 bb hckB (s0 ++ [.i64 scaledA])
      (by change mod.funcBodies.getD st.func [] = _; simpa [List.append_assoc] using hbody)
      (by simp [stB, List.length_append]; omega) rfl
    let preDiv := pre ++ codeA ++ widenToI64 ty ++ scaleCode ++ codeB ++ widenToI64 ty
    let stDiv : WState := { stB with
      pc := preDiv.length,
      stack := s0 ++ [.i64 scaledA, .i64 (BitVec.ofInt 64 (Val.toIntOf ty bb))] }
    have hsWB' : stepN mod (widenToI64 ty).length stB = some stDiv := by
      have hpc_eq : (pre ++ codeA ++ widenToI64 ty ++ scaleCode ++ codeB).length + (widenToI64 ty).length = preDiv.length := by
        simp [preDiv, List.length_append]; omega
      rw [hpc_eq] at hsWB
      simpa [stDiv, List.append_assoc] using hsWB
    have hpreDiv : PreOk preDiv :=
      preOk_append_balanced (preOk_append_balanced hpreSc hbalB) (isBalanced_widenToI64 ty)
    obtain ⟨kd, lD, hlD_len, hlD_pres, hsDiv⟩ := stepN_divRem64 mod stDiv preDiv
      ((clampI64Instrs (base % 4294967296) (scalarLoInt ty) (scalarHiInt ty) ++ narrowFromI64 ty) ++ post)
      base false scaledA (BitVec.ofInt 64 (Val.toIntOf ty bb)) s0 hpreDiv
      (by change mod.funcBodies.getD st.func [] = _; simpa [preDiv, List.append_assoc] using hbody)
      rfl rfl (by simp [stDiv, stB, hlB_len]; omega) hb32
    have hs64_sc : WVal.s64 scaledA = Val.toIntOf ty ba * (2 ^ ty.fracBits : Int) :=
      s64_ofInt_in_range _ hscaled_bound.1 hscaled_bound.2
    let divQ : Int :=
      if Val.toIntOf ty bb = 0 then 0 else (Val.toIntOf ty ba * (2 ^ ty.fracBits : Int)) / Val.toIntOf ty bb
    have h_ite_bd : ∀ (p : Prop) [Decidable p] (x y : Int),
        (-(2 ^ 63 : Int) ≤ x ∧ x < 2 ^ 63) → (-(2 ^ 63 : Int) ≤ y ∧ y < 2 ^ 63) →
        -(2 ^ 63 : Int) ≤ (if p then x else y) ∧ (if p then x else y) < 2 ^ 63 := fun p _ x y hx hy => by
      by_cases hp : p
      · simp only [hp, ↓reduceIte]; exact hx
      · simp only [hp, ↓reduceIte]; exact hy
    have hdivQ_bound : -(2 ^ 63 : Int) ≤ divQ ∧ divQ < 2 ^ 63 := by
      dsimp only [divQ]
      by_cases hbz : Val.toIntOf ty bb = 0
      · simp [hbz]
      · simp only [hbz, ↓reduceIte]
        have hnum_le : (Val.toIntOf ty ba * (2 ^ ty.fracBits : Int)).natAbs ≤ 2 ^ 33 := by
          cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl hi64 |
            (simp only [Ty.fracBits, scalarLoInt, scalarHiInt, Ty.scalarWidth, Ty.isSigned, ↓reduceIte] at hboundA ⊢; omega)
        have hed := ediv_emod_from_unsigned (Val.toIntOf ty ba * (2 ^ ty.fracBits : Int)) (Val.toIntOf ty bb) hbz
        dsimp only at hed; rw [hed.1]
        have hqle : (Val.toIntOf ty ba * (2 ^ ty.fracBits : Int)).natAbs / (Val.toIntOf ty bb).natAbs ≤ 2 ^ 33 :=
          Nat.le_trans (Nat.div_le_self _ _) hnum_le
        have hqleI : (((Val.toIntOf ty ba * (2 ^ ty.fracBits : Int)).natAbs / (Val.toIntOf ty bb).natAbs : Nat) : Int) ≤ 2 ^ 33 := by
          exact_mod_cast hqle
        have hq_nn : 0 ≤ (((Val.toIntOf ty ba * (2 ^ ty.fracBits : Int)).natAbs / (Val.toIntOf ty bb).natAbs : Nat) : Int) :=
          Int.natCast_nonneg _
        generalize (((Val.toIntOf ty ba * (2 ^ ty.fracBits : Int)).natAbs / (Val.toIntOf ty bb).natAbs : Nat) : Int) = q at hqleI hq_nn ⊢
        refine h_ite_bd _ _ _ (h_ite_bd _ _ _ (by omega) (by omega))
          (h_ite_bd _ _ _ (h_ite_bd _ _ _ (by omega) (by omega)) (h_ite_bd _ _ _ (by omega) (by omega)))
    have hdiv_bv : (if WVal.s64 (BitVec.ofInt 64 (Val.toIntOf ty bb)) = 0 then (0 : BitVec 64)
        else clampPack 64 true (WVal.s64 scaledA / WVal.s64 (BitVec.ofInt 64 (Val.toIntOf ty bb)))) =
        BitVec.ofInt 64 divQ := by
      rw [hs64_sc, hs64_B]; dsimp only [divQ]
      by_cases hbz : Val.toIntOf ty bb = 0
      · simp [hbz]
      · simp only [hbz, ↓reduceIte, clampPack, show (64 : Nat) ≠ 0 by decide,
          show (64 - 1 : Nat) = 63 by decide]
        congr 1; simp only [divQ, hbz, ↓reduceIte] at hdivQ_bound; omega
    simp only [Bool.false_eq_true, ↓reduceIte, hdiv_bv] at hsDiv
    let stC : WState := { stDiv with
      pc := preDiv.length + (compileDivRem64Instrs base false).length,
      locals := lD, stack := s0 ++ [.i64 (BitVec.ofInt 64 divQ)] }
    obtain ⟨kc, lc, hcl, hcp, hsC⟩ := runClampNarrow (preDiv ++ compileDivRem64Instrs base false) stC
      divQ hdivQ_bound.1 hdivQ_bound.2
      (by change mod.funcBodies.getD st.func [] = _; simpa [preDiv, List.append_assoc] using hbody)
      (by simp [stC, List.length_append]) (hlD_len.trans hlB_len) (fun j hj => (hlD_pres j hj).trans (hlB_pres j hj)) rfl
    have htot := stepN_trans (stepN_trans (stepN_trans (stepN_trans (stepN_trans (stepN_trans
      hsA' hsWA) hsSc) hsB') hsWB') hsDiv) hsC
    have hres_div : wasmValOfTy ty (.scalar (BitVec.ofNat 128 (clampPack ty.scalarWidth ty.isSigned divQ).toNat)) =
        wasmValOfTy ty (.scalar (evalBinop ty .div ba bb).1) := by
      simp only [evalBinop, safeDiv, hw0, hs, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      dsimp only [divQ]
      by_cases hbz : Val.toIntOf ty bb = 0
      · simp only [hbz, ↓reduceIte]
        cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl hi64 | decide
      · simp only [hbz, ↓reduceIte]
    have hpc_e : (preDiv ++ compileDivRem64Instrs base false).length +
        (clampI64Instrs (base % 4294967296) (scalarLoInt ty) (scalarHiInt ty) ++ narrowFromI64 ty).length =
        pre.length + (codeA ++ widenToI64 ty ++ scaleCode ++ codeB ++ widenToI64 ty ++
          compileDivRem64Instrs base false ++
          (clampI64Instrs (base % 4294967296) (scalarLoInt ty) (scalarHiInt ty) ++ narrowFromI64 ty)).length := by
      simp [preDiv, List.length_append]; omega
    refine ⟨kA + (widenToI64 ty).length + scaleCode.length + kB + (widenToI64 ty).length + kd + kc,
      lc, hcl, hcp, ?_⟩
    rw [← hres_div, ← hpc_e]
    exact htot
  case rem =>
    have hsh : compileBinopCode base ty .rem codeA codeB =
        codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty ++
          (compileDivRem64Instrs base true ++
            (clampI64Instrs (base % 4294967296) (scalarLoInt ty) (scalarHiInt ty) ++ narrowFromI64 ty)) := by
      cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl hi64 |
        simp [compileBinopCode, Ty.isScalar, Ty.scalarWidth, List.append_assoc,
          show (8 : Nat) ≤ 32 by decide, show (16 : Nat) ≤ 32 by decide]
    apply runWidened _ (wasmValOfTy ty (.scalar (evalBinop ty .rem ba bb).1)) hsh rfl
    intro stW hpreW hbd hpc' hl' hpr' hst'
    obtain ⟨kd, lD, hlD_len, hlD_pres, hsDiv⟩ := stepN_divRem64 mod stW
      (pre ++ codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty)
      ((clampI64Instrs (base % 4294967296) (scalarLoInt ty) (scalarHiInt ty) ++ narrowFromI64 ty) ++ post)
      base true (BitVec.ofInt 64 (Val.toIntOf ty ba)) (BitVec.ofInt 64 (Val.toIntOf ty bb)) s0 hpreW
      (by simpa [List.append_assoc] using hbd) hpc' hst' (by omega) hb32
    let remQ : Int := if Val.toIntOf ty bb = 0 then 0 else Val.toIntOf ty ba % Val.toIntOf ty bb
    have h_ite_bd : ∀ (p : Prop) [Decidable p] (x y : Int),
        (-(2 ^ 63 : Int) ≤ x ∧ x < 2 ^ 63) → (-(2 ^ 63 : Int) ≤ y ∧ y < 2 ^ 63) →
        -(2 ^ 63 : Int) ≤ (if p then x else y) ∧ (if p then x else y) < 2 ^ 63 := fun p _ x y hx hy => by
      by_cases hp : p
      · simp only [hp, ↓reduceIte]; exact hx
      · simp only [hp, ↓reduceIte]; exact hy
    have hremQ_bound : -(2 ^ 63 : Int) ≤ remQ ∧ remQ < 2 ^ 63 := by
      dsimp only [remQ]
      by_cases hbz : Val.toIntOf ty bb = 0
      · simp [hbz]
      · simp only [hbz, ↓reduceIte]
        have hed := ediv_emod_from_unsigned (Val.toIntOf ty ba) (Val.toIntOf ty bb) hbz
        dsimp only at hed; rw [hed.2]
        have hblt : (Val.toIntOf ty bb).natAbs ≤ 2 ^ 32 := by omega
        have hrlt : (Val.toIntOf ty ba).natAbs % (Val.toIntOf ty bb).natAbs < (Val.toIntOf ty bb).natAbs :=
          Nat.mod_lt _ (Int.natAbs_pos.mpr hbz)
        exact h_ite_bd _ _ _ (by omega) (h_ite_bd _ _ _ (by omega) (by omega))
    have hrem_bv : (if WVal.s64 (BitVec.ofInt 64 (Val.toIntOf ty bb)) = 0 then (0 : BitVec 64)
        else clampPack 64 true (WVal.s64 (BitVec.ofInt 64 (Val.toIntOf ty ba)) %
          WVal.s64 (BitVec.ofInt 64 (Val.toIntOf ty bb)))) = BitVec.ofInt 64 remQ := by
      rw [hs64_A, hs64_B]; dsimp only [remQ]
      by_cases hbz : Val.toIntOf ty bb = 0
      · simp [hbz]
      · simp only [hbz, ↓reduceIte, clampPack, show (64 : Nat) ≠ 0 by decide,
          show (64 - 1 : Nat) = 63 by decide]
        congr 1; simp only [remQ, hbz, ↓reduceIte] at hremQ_bound; omega
    simp only [↓reduceIte, hrem_bv] at hsDiv
    let stC : WState := { stW with
      pc := (pre ++ codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty).length + (compileDivRem64Instrs base true).length,
      locals := lD, stack := s0 ++ [.i64 (BitVec.ofInt 64 remQ)] }
    obtain ⟨kc, lc, hcl, hcp, hsC⟩ := runClampNarrow
      (pre ++ codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty ++ compileDivRem64Instrs base true) stC
      remQ hremQ_bound.1 hremQ_bound.2
      (by change mod.funcBodies.getD stW.func [] = _; simpa [List.append_assoc] using hbd)
      (by simp [stC, List.length_append]; omega) (hlD_len.trans hl') (fun j hj => (hlD_pres j hj).trans (hpr' j hj)) rfl
    have htot := stepN_trans hsDiv hsC
    have hres_rem : wasmValOfTy ty (.scalar (BitVec.ofNat 128 (clampPack ty.scalarWidth ty.isSigned remQ).toNat)) =
        wasmValOfTy ty (.scalar (evalBinop ty .rem ba bb).1) := by
      simp only [evalBinop, safeRem, hw0, hs, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      dsimp only [remQ]
      by_cases hbz : Val.toIntOf ty bb = 0
      · simp only [hbz, ↓reduceIte]
        cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl hi64 | decide
      · simp only [hbz, ↓reduceIte]
    have hpc_e : (pre ++ codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty ++ compileDivRem64Instrs base true).length +
        (clampI64Instrs (base % 4294967296) (scalarLoInt ty) (scalarHiInt ty) ++ narrowFromI64 ty).length =
        (pre ++ codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty).length +
        (compileDivRem64Instrs base true ++
          (clampI64Instrs (base % 4294967296) (scalarLoInt ty) (scalarHiInt ty) ++ narrowFromI64 ty)).length := by
      simp [List.length_append]; omega
    refine ⟨kd + kc, lc, hcl, hcp, ?_⟩
    rw [← hres_rem, ← hpc_e]
    exact htot
  case band =>
    have hsh : compileBinopCode base ty .band codeA codeB =
        codeA ++ codeB ++ ([.i32And] ++ maskI32Instrs ty) := by
      cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl hi64 |
        simp [compileBinopCode, Ty.isScalar, Ty.scalarWidth, List.append_assoc]
    rw [hsh] at hbody ⊢
    have hres : WVal.i32 (BitVec.ofNat 32 ((a32 &&& b32).toNat % 2 ^ ty.scalarWidth)) =
        wasmValOfTy ty (.scalar (evalBinop ty .band ba bb).1) := by
      rw [hw_val_eq]; congr 1; apply BitVec.eq_of_toNat_eq
      simp only [evalBinop, Val.maskToWidth, BitVec.toNat_and, ha32_toNat, hb32_toNat, BitVec.toNat_ofNat]
      have hmod128 : (ba.toNat &&& bb.toNat) % 2 ^ ty.scalarWidth < 2 ^ 128 :=
        Nat.lt_of_lt_of_le (Nat.mod_lt _ (Nat.pow_pos (by decide))) (Nat.pow_le_pow_right (by decide) (by omega))
      rw [Nat.mod_eq_of_lt hmod128]
    rw [← hres]
    exact runAB_tail_helper mod st pre post codeA codeB ([.i32And] ++ maskI32Instrs ty) base ty
      (.i32 a32) (.i32 b32) _ s0 hpre hbalA hbalB hbody hpc hstack
      (by intro pA poA stA hpA hbA hpcA hlA hmA hsA; simpa [hw_val_eq, a32] using hrunA pA poA stA hpA hbA hpcA hlA hmA hsA)
      (by intro pB poB stB sB hpB hbB hpcB hlB hprB hmB hsB; simpa [hw_val_eq, b32] using hrunB pB poB stB sB hpB hbB hpcB hlB hprB hmB hsB)
      (fun stAB _ hbd hpc' hl' hpr' hst' => ⟨_, stAB.locals, hl', hpr',
        (fe_i32And (flatExec_maskI32 ty _ _ _ hs hw32)) mod _ _ stAB hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩)
  case bor =>
    have hsh : compileBinopCode base ty .bor codeA codeB =
        codeA ++ codeB ++ ([.i32Or] ++ maskI32Instrs ty) := by
      cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl hi64 |
        simp [compileBinopCode, Ty.isScalar, Ty.scalarWidth, List.append_assoc]
    rw [hsh] at hbody ⊢
    have hres : WVal.i32 (BitVec.ofNat 32 ((a32 ||| b32).toNat % 2 ^ ty.scalarWidth)) =
        wasmValOfTy ty (.scalar (evalBinop ty .bor ba bb).1) := by
      rw [hw_val_eq]; congr 1; apply BitVec.eq_of_toNat_eq
      simp only [evalBinop, Val.maskToWidth, BitVec.toNat_or, ha32_toNat, hb32_toNat, BitVec.toNat_ofNat]
      have hmod128 : (ba.toNat ||| bb.toNat) % 2 ^ ty.scalarWidth < 2 ^ 128 :=
        Nat.lt_of_lt_of_le (Nat.mod_lt _ (Nat.pow_pos (by decide))) (Nat.pow_le_pow_right (by decide) (by omega))
      rw [Nat.mod_eq_of_lt hmod128]
    rw [← hres]
    exact runAB_tail_helper mod st pre post codeA codeB ([.i32Or] ++ maskI32Instrs ty) base ty
      (.i32 a32) (.i32 b32) _ s0 hpre hbalA hbalB hbody hpc hstack
      (by intro pA poA stA hpA hbA hpcA hlA hmA hsA; simpa [hw_val_eq, a32] using hrunA pA poA stA hpA hbA hpcA hlA hmA hsA)
      (by intro pB poB stB sB hpB hbB hpcB hlB hprB hmB hsB; simpa [hw_val_eq, b32] using hrunB pB poB stB sB hpB hbB hpcB hlB hprB hmB hsB)
      (fun stAB _ hbd hpc' hl' hpr' hst' => ⟨_, stAB.locals, hl', hpr',
        (fe_i32Or (flatExec_maskI32 ty _ _ _ hs hw32)) mod _ _ stAB hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩)
  case bxor =>
    have hsh : compileBinopCode base ty .bxor codeA codeB =
        codeA ++ codeB ++ ([.i32Xor] ++ maskI32Instrs ty) := by
      cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl hi64 |
        simp [compileBinopCode, Ty.isScalar, Ty.scalarWidth, List.append_assoc]
    rw [hsh] at hbody ⊢
    have hres : WVal.i32 (BitVec.ofNat 32 ((a32 ^^^ b32).toNat % 2 ^ ty.scalarWidth)) =
        wasmValOfTy ty (.scalar (evalBinop ty .bxor ba bb).1) := by
      rw [hw_val_eq]; congr 1; apply BitVec.eq_of_toNat_eq
      simp only [evalBinop, Val.maskToWidth, BitVec.toNat_xor, ha32_toNat, hb32_toNat, BitVec.toNat_ofNat]
      have hmod128 : (ba.toNat ^^^ bb.toNat) % 2 ^ ty.scalarWidth < 2 ^ 128 :=
        Nat.lt_of_lt_of_le (Nat.mod_lt _ (Nat.pow_pos (by decide))) (Nat.pow_le_pow_right (by decide) (by omega))
      rw [Nat.mod_eq_of_lt hmod128]
    rw [← hres]
    exact runAB_tail_helper mod st pre post codeA codeB ([.i32Xor] ++ maskI32Instrs ty) base ty
      (.i32 a32) (.i32 b32) _ s0 hpre hbalA hbalB hbody hpc hstack
      (by intro pA poA stA hpA hbA hpcA hlA hmA hsA; simpa [hw_val_eq, a32] using hrunA pA poA stA hpA hbA hpcA hlA hmA hsA)
      (by intro pB poB stB sB hpB hbB hpcB hlB hprB hmB hsB; simpa [hw_val_eq, b32] using hrunB pB poB stB sB hpB hbB hpcB hlB hprB hmB hsB)
      (fun stAB _ hbd hpc' hl' hpr' hst' => ⟨_, stAB.locals, hl', hpr',
        (fe_i32Xor (flatExec_maskI32 ty _ _ _ hs hw32)) mod _ _ stAB hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩)
  case shl =>
    by_cases hw32eq : ty.scalarWidth = 32
    · have hty32 : ty = .i32 := by cases ty <;> first | exact Bool.noConfusion hs | exact absurd hw32eq (by decide) | rfl
      subst hty32
      have hres : WVal.i32 (a32 <<< (b32.toNat % 32)) = wasmValOfTy .i32 (.scalar (evalBinop .i32 .shl ba bb).1) := by
        simp only [evalBinop, Val.maskToWidth, Ty.scalarWidth, wasmValOfTy, show max 32 1 = 32 by decide]
        congr 1; apply BitVec.eq_of_toNat_eq
        rw [BitVec.toNat_shiftLeft, ha32_toNat, hb32_toNat, Nat.shiftLeft_eq,
          BitVec.toNat_ofNat, BitVec.toNat_ofNat, BitVec.toNat_shiftLeft, Nat.shiftLeft_eq,
          Nat.mod_eq_of_lt (Nat.lt_trans (Nat.mod_lt _ (by decide : 0 < 2 ^ 32)) (by decide : 2 ^ 32 < 2 ^ 128)),
          Nat.mod_mod, show (2 ^ 128 : Nat) = 2 ^ 32 * 2 ^ 96 by decide, Nat.mod_mul_right_mod]
      have hsh : compileBinopCode base .i32 .shl codeA codeB = codeA ++ codeB ++ [.i32Shl] := by
        simp [compileBinopCode, Ty.isScalar, Ty.scalarWidth]
      rw [hsh] at hbody ⊢; rw [← hres]
      exact runAB_tail_helper mod st pre post codeA codeB [.i32Shl] base .i32
        (.i32 a32) (.i32 b32) _ s0 hpre hbalA hbalB hbody hpc hstack hrunA hrunB
        (fun stAB _ hbd hpc' hl' hpr' hst' => ⟨1, stAB.locals, hl', hpr',
          (fe_i32Shl fe_nil) mod _ _ stAB hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩)
    · have hsh : compileBinopCode base ty .shl codeA codeB =
          codeA ++ codeB ++ ([.i32Const (BitVec.ofNat 32 (ty.scalarWidth - 1)), .i32And, .i32Shl] ++ maskI32Instrs ty) := by
        cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl hi64 | exact absurd rfl hw32eq |
          simp [compileBinopCode, Ty.isScalar, Ty.scalarWidth, List.append_assoc]
      have hmask_b : (b32 &&& BitVec.ofNat 32 (ty.scalarWidth - 1)).toNat % 32 = bb.toNat % ty.scalarWidth := by
        cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl hi64 | exact absurd rfl hw32eq |
          (simp only [Ty.scalarWidth, BitVec.toNat_and, hb32_toNat, BitVec.toNat_ofNat,
             show 7 % 2 ^ 32 = 2 ^ 3 - 1 by decide, show 15 % 2 ^ 32 = 2 ^ 4 - 1 by decide,
             Nat.and_two_pow_sub_one_eq_mod]
           first
           | exact Nat.mod_eq_of_lt (Nat.lt_trans (Nat.mod_lt _ (by decide : 0 < 8)) (by decide : 8 < 32))
           | exact Nat.mod_eq_of_lt (Nat.lt_trans (Nat.mod_lt _ (by decide : 0 < 16)) (by decide : 16 < 32)))
      have hres : WVal.i32 (BitVec.ofNat 32 ((a32 <<< (bb.toNat % ty.scalarWidth)).toNat % 2 ^ ty.scalarWidth)) =
          wasmValOfTy ty (.scalar (evalBinop ty .shl ba bb).1) := by
        rw [hw_val_eq]; congr 1; apply BitVec.eq_of_toNat_eq
        have hmax : max ty.scalarWidth 1 = ty.scalarWidth := by omega
        simp only [evalBinop, Val.maskToWidth, hmax, BitVec.toNat_shiftLeft, ha32_toNat,
          Nat.shiftLeft_eq, BitVec.toNat_ofNat]
        have hlt32 : (ba.toNat * 2 ^ (bb.toNat % ty.scalarWidth)) % 2 ^ 32 % 2 ^ ty.scalarWidth =
            (ba.toNat * 2 ^ (bb.toNat % ty.scalarWidth)) % 2 ^ ty.scalarWidth := by
          cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl hi64 | exact absurd rfl hw32eq |
            (simp only [Ty.scalarWidth]
             first
             | (rw [show (2 ^ 32 : Nat) = 2 ^ 8 * 2 ^ 24 by decide, Nat.mod_mul_right_mod])
             | (rw [show (2 ^ 32 : Nat) = 2 ^ 16 * 2 ^ 16 by decide, Nat.mod_mul_right_mod]))
        have hlt128 : (ba.toNat * 2 ^ (bb.toNat % ty.scalarWidth)) % 2 ^ 128 % 2 ^ ty.scalarWidth =
            (ba.toNat * 2 ^ (bb.toNat % ty.scalarWidth)) % 2 ^ ty.scalarWidth := by
          cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl hi64 | exact absurd rfl hw32eq |
            (simp only [Ty.scalarWidth]
             first
             | (rw [show (2 ^ 128 : Nat) = 2 ^ 8 * 2 ^ 120 by decide, Nat.mod_mul_right_mod])
             | (rw [show (2 ^ 128 : Nat) = 2 ^ 16 * 2 ^ 112 by decide, Nat.mod_mul_right_mod]))
        rw [hlt32, hlt128,
          Nat.mod_eq_of_lt (Nat.lt_of_lt_of_le (Nat.mod_lt _ (Nat.pow_pos (by decide : 0 < 2))) (Nat.pow_le_pow_right (by decide : 0 < 2) (by omega : ty.scalarWidth ≤ 128))),
          Nat.mod_eq_of_lt (Nat.lt_of_lt_of_le (Nat.mod_lt _ (Nat.pow_pos (by decide : 0 < 2))) (Nat.pow_le_pow_right (by decide : 0 < 2) hw32))]
      rw [hsh] at hbody ⊢; rw [← hres]
      exact runAB_tail_helper mod st pre post codeA codeB
        ([.i32Const (BitVec.ofNat 32 (ty.scalarWidth - 1)), .i32And, .i32Shl] ++ maskI32Instrs ty) base ty
        (.i32 a32) (.i32 b32) _ s0 hpre hbalA hbalB hbody hpc hstack
        (by intro pA poA stA hpA hbA hpcA hlA hmA hsA; simpa [hw_val_eq, a32] using hrunA pA poA stA hpA hbA hpcA hlA hmA hsA)
        (by intro pB poB stB sB hpB hbB hpcB hlB hprB hmB hsB; simpa [hw_val_eq, b32] using hrunB pB poB stB sB hpB hbB hpcB hlB hprB hmB hsB)
        (fun stAB _ hbd hpc' hl' hpr' hst' => ⟨_, stAB.locals, hl', hpr', by
          have hfe : FlatExec ([.i32Const (BitVec.ofNat 32 (ty.scalarWidth - 1)), .i32And, .i32Shl] ++ maskI32Instrs ty)
              stAB.locals ((s0 ++ [.i32 a32]) ++ [.i32 b32]) stAB.locals
              (s0 ++ [.i32 (BitVec.ofNat 32 ((a32 <<< (bb.toNat % ty.scalarWidth)).toNat % 2 ^ ty.scalarWidth))]) := by
            apply fe_i32Const; apply fe_i32And; apply fe_i32Shl; rw [hmask_b]
            exact flatExec_maskI32 ty _ _ _ hs hw32
          exact hfe mod _ _ stAB hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩)
  case shr =>
    by_cases hw32eq : ty.scalarWidth = 32
    · have hty32 : ty = .i32 := by cases ty <;> first | exact Bool.noConfusion hs | exact absurd hw32eq (by decide) | rfl
      subst hty32
      have hs32A : WVal.s32 a32 = Val.toIntOf .i32 ba := by
        unfold WVal.s32 Val.toIntOf Val.toSigned Val.maskToWidth
        simp only [Ty.scalarWidth, Ty.isSigned, show (32 : Nat) ≠ 0 by decide, ↓reduceIte,
          ha32_toNat, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hltA32,
          Nat.mod_eq_of_lt (Nat.lt_trans hltA32 (by decide : 2 ^ 32 < 2 ^ 128))]
      have hres : WVal.i32 (BitVec.ofInt 32 (WVal.s32 a32 / 2 ^ (b32.toNat % 32))) =
          wasmValOfTy .i32 (.scalar (evalBinop .i32 .shr ba bb).1) := by
        simp only [evalBinop, Ty.scalarWidth, Ty.isSigned, ↓reduceIte, show max 32 1 = 32 by decide,
          wasmValOfTy, hs32A, hb32_toNat, Int.shiftRight_eq_div_pow]
        have hbd := toIntOf_shr_in_bounds .i32 ba (bb.toNat % 32) rfl rfl
        simp only [Ty.scalarWidth, show (32 - 1 : Nat) = 31 by decide] at hbd
        congr 1
        have hcp : clampPack 32 true (Val.toIntOf .i32 ba / (2 ^ (bb.toNat % 32) : Int)) =
            BitVec.ofInt 32 (Val.toIntOf .i32 ba / (2 ^ (bb.toNat % 32) : Int)) := by
          simp only [clampPack, show (32 : Nat) ≠ 0 by decide, ↓reduceIte, show (32 - 1 : Nat) = 31 by decide]
          congr 1; omega
        have hcast : ((2 ^ (bb.toNat % 32) : Nat) : Int) = (2 ^ (bb.toNat % 32) : Int) := by simp
        rw [hcast, hcp]
        apply BitVec.eq_of_toNat_eq
        rw [BitVec.toNat_ofNat, BitVec.toNat_ofNat,
          Nat.mod_eq_of_lt (Nat.lt_trans (BitVec.ofInt 32 _).isLt (by decide : 2 ^ 32 < 2 ^ 128)),
          Nat.mod_eq_of_lt (BitVec.ofInt 32 _).isLt]
      have hsh : compileBinopCode base .i32 .shr codeA codeB = codeA ++ codeB ++ [.i32ShrS] := by
        simp [compileBinopCode, Ty.isScalar, Ty.scalarWidth, Ty.isSigned]
      rw [hsh] at hbody ⊢; rw [← hres]
      exact runAB_tail_helper mod st pre post codeA codeB [.i32ShrS] base .i32
        (.i32 a32) (.i32 b32) _ s0 hpre hbalA hbalB hbody hpc hstack hrunA hrunB
        (fun stAB _ hbd hpc' hl' hpr' hst' => ⟨1, stAB.locals, hl', hpr',
          (fe_i32ShrS fe_nil) mod _ _ stAB hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩)
    · by_cases hsig : ty.isSigned = true
      · -- Sub-32-bit signed (`i8`, `i16`, `fix16`, `q15`, `q12`)
        let sextCode : List AuditInstr :=
          [.i32Const (BitVec.ofNat 32 (32 - ty.scalarWidth)), .i32Shl,
           .i32Const (BitVec.ofNat 32 (32 - ty.scalarWidth)), .i32ShrS]
        let shrTail : List AuditInstr :=
          [.i32Const (BitVec.ofNat 32 (ty.scalarWidth - 1)), .i32And, .i32ShrS] ++ maskI32Instrs ty
        have hsh : compileBinopCode base ty .shr codeA codeB =
            codeA ++ sextCode ++ codeB ++ shrTail := by
          cases ty <;> first | exact Bool.noConfusion hs | exact Bool.noConfusion hsig |
            exact absurd rfl hi64 | exact absurd rfl hw32eq |
            simp [compileBinopCode, sextCode, shrTail, Ty.isScalar, Ty.scalarWidth, Ty.isSigned, List.append_assoc]
        rw [hsh] at hbody ⊢
        obtain ⟨kA, lA, hlA_len, hlA_pres, hsA⟩ := hrunA pre (sextCode ++ codeB ++ shrTail ++ post) st hpre
          (by simpa [List.append_assoc] using hbody) hpc rfl rfl hstack
        let stA : WState := { st with
          pc := pre.length + codeA.length, locals := lA, stack := s0 ++ [.i32 a32] }
        have hsA' : stepN mod kA st = some stA := by simpa [stA, hw_val_eq, a32] using hsA
        let sextA : BitVec 32 := BitVec.ofInt 32 (WVal.s32 (a32 <<< (32 - ty.scalarWidth)) / 2 ^ (32 - ty.scalarWidth))
        have hsext_eq : WVal.s32 sextA = Val.toIntOf ty ba := by
          have ha_lt_w : a32.toNat < 2 ^ ty.scalarWidth := by rw [ha32_toNat]; exact hltA
          have hm_ba : (Val.maskToWidth ty.scalarWidth ba).toNat = ba.toNat := by
            unfold Val.maskToWidth
            rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hltA, Nat.mod_eq_of_lt ba.isLt]
          cases ty
          case i8 =>
            have h := s32_sext8 a32 (by simpa [Ty.scalarWidth] using ha_lt_w)
            unfold Val.toIntOf Val.toSigned
            simp only [Ty.scalarWidth, Ty.isSigned, show (8 : Nat) ≠ 0 by decide, ↓reduceIte] at hm_ba ⊢
            simp only [hm_ba, ← ha32_toNat]; exact h
          case i16 =>
            have h := s32_sext16 a32 (by simpa [Ty.scalarWidth] using ha_lt_w)
            unfold Val.toIntOf Val.toSigned
            simp only [Ty.scalarWidth, Ty.isSigned, show (16 : Nat) ≠ 0 by decide, ↓reduceIte] at hm_ba ⊢
            simp only [hm_ba, ← ha32_toNat]; exact h
          case fix16 =>
            have h := s32_sext16 a32 (by simpa [Ty.scalarWidth] using ha_lt_w)
            unfold Val.toIntOf Val.toSigned
            simp only [Ty.scalarWidth, Ty.isSigned, show (16 : Nat) ≠ 0 by decide, ↓reduceIte] at hm_ba ⊢
            simp only [hm_ba, ← ha32_toNat]; exact h
          case q15 =>
            have h := s32_sext16 a32 (by simpa [Ty.scalarWidth] using ha_lt_w)
            unfold Val.toIntOf Val.toSigned
            simp only [Ty.scalarWidth, Ty.isSigned, show (16 : Nat) ≠ 0 by decide, ↓reduceIte] at hm_ba ⊢
            simp only [hm_ba, ← ha32_toNat]; exact h
          case q12 =>
            have h := s32_sext16 a32 (by simpa [Ty.scalarWidth] using ha_lt_w)
            unfold Val.toIntOf Val.toSigned
            simp only [Ty.scalarWidth, Ty.isSigned, show (16 : Nat) ≠ 0 by decide, ↓reduceIte] at hm_ba ⊢
            simp only [hm_ba, ← ha32_toNat]; exact h
          all_goals first | exact Bool.noConfusion hs | exact Bool.noConfusion hsig | exact absurd rfl hi64 | exact absurd rfl hw32eq
        have hfe_sext : FlatExec sextCode lA (s0 ++ [.i32 a32]) lA (s0 ++ [.i32 sextA]) := by
          dsimp only [sextCode]
          apply fe_i32Const; apply fe_i32Shl; apply fe_i32Const; apply fe_i32ShrS
          have hshv : (BitVec.ofNat 32 (32 - ty.scalarWidth)).toNat % 32 = 32 - ty.scalarWidth := by
            cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl hi64 | exact absurd rfl hw32eq | decide
          rw [hshv]; exact fe_nil
        have hsSext := hfe_sext mod (pre ++ codeA) (codeB ++ shrTail ++ post) stA
          (by change mod.funcBodies.getD st.func [] = _; simpa [List.append_assoc] using hbody)
          (by simp [stA]) rfl rfl
        let stSext : WState := { stA with
          pc := (pre ++ codeA).length + sextCode.length, stack := s0 ++ [.i32 sextA] }
        have hbalSext : IsBalanced sextCode := by
          dsimp only [sextCode]
          have h1 := IsBalanced.append (.flat (.i32Const (BitVec.ofNat 32 (32 - ty.scalarWidth))) trivial)
            (IsBalanced.append (.flat .i32Shl trivial)
              (IsBalanced.append (.flat (.i32Const (BitVec.ofNat 32 (32 - ty.scalarWidth))) trivial)
                (.flat .i32ShrS trivial)))
          simpa using h1
        have hpreSext : PreOk (pre ++ codeA ++ sextCode) :=
          preOk_append_balanced (preOk_append_balanced hpre hbalA) hbalSext
        obtain ⟨kB, lB, hlB_len, hlB_pres, hsB⟩ := hrunB (pre ++ codeA ++ sextCode) (shrTail ++ post)
          stSext (s0 ++ [.i32 sextA]) hpreSext
          (by change mod.funcBodies.getD st.func [] = _; simpa [List.append_assoc] using hbody)
          (by simp [stSext, List.length_append]; omega) hlA_len hlA_pres rfl rfl
        let stB : WState := { stSext with
          pc := (pre ++ codeA ++ sextCode).length + codeB.length,
          locals := lB, stack := (s0 ++ [.i32 sextA]) ++ [.i32 b32] }
        have hsB' : stepN mod kB stSext = some stB := by simpa [stB, hw_val_eq, b32] using hsB
        have hmask_b : (b32 &&& BitVec.ofNat 32 (ty.scalarWidth - 1)).toNat % 32 = bb.toNat % ty.scalarWidth := by
          cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl hi64 | exact absurd rfl hw32eq |
            (simp only [Ty.scalarWidth, BitVec.toNat_and, hb32_toNat, BitVec.toNat_ofNat,
               show 7 % 2 ^ 32 = 2 ^ 3 - 1 by decide, show 15 % 2 ^ 32 = 2 ^ 4 - 1 by decide,
               Nat.and_two_pow_sub_one_eq_mod]
             first
             | exact Nat.mod_eq_of_lt (Nat.lt_trans (Nat.mod_lt _ (by decide : 0 < 8)) (by decide : 8 < 32))
             | exact Nat.mod_eq_of_lt (Nat.lt_trans (Nat.mod_lt _ (by decide : 0 < 16)) (by decide : 16 < 32)))
        have hfe_tail : FlatExec shrTail lB ((s0 ++ [.i32 sextA]) ++ [.i32 b32]) lB
            (s0 ++ [.i32 (BitVec.ofNat 32 ((BitVec.ofInt 32 (Val.toIntOf ty ba / 2 ^ (bb.toNat % ty.scalarWidth))).toNat % 2 ^ ty.scalarWidth))]) := by
          dsimp only [shrTail]
          apply fe_i32Const; apply fe_i32And; apply fe_i32ShrS
          rw [hsext_eq, hmask_b]
          exact flatExec_maskI32 ty _ _ _ hs hw32
        have hsTail := hfe_tail mod (pre ++ codeA ++ sextCode ++ codeB) post stB
          (by change mod.funcBodies.getD st.func [] = _; simpa [List.append_assoc] using hbody)
          (by simp [stB, List.length_append]; omega) rfl rfl
        have htot := stepN_trans (stepN_trans (stepN_trans hsA' hsSext) hsB') hsTail
        have hres_shr : WVal.i32 (BitVec.ofNat 32 ((BitVec.ofInt 32 (Val.toIntOf ty ba / 2 ^ (bb.toNat % ty.scalarWidth))).toNat % 2 ^ ty.scalarWidth)) =
            wasmValOfTy ty (.scalar (evalBinop ty .shr ba bb).1) := by
          rw [hw_val_eq]; congr 1
          have hmax : max ty.scalarWidth 1 = ty.scalarWidth := by omega
          simp only [evalBinop, hsig, ↓reduceIte, hmax, Int.shiftRight_eq_div_pow]
          have hbd := toIntOf_shr_in_bounds ty ba (bb.toNat % ty.scalarWidth) hs hsig
          have hcp : clampPack ty.scalarWidth true (Val.toIntOf ty ba / (2 ^ (bb.toNat % ty.scalarWidth) : Int)) =
              BitVec.ofInt ty.scalarWidth (Val.toIntOf ty ba / (2 ^ (bb.toNat % ty.scalarWidth) : Int)) := by
            simp only [clampPack, hw0, ↓reduceIte]; congr 1; omega
          have hcast : ((2 ^ (bb.toNat % ty.scalarWidth) : Nat) : Int) = (2 ^ (bb.toNat % ty.scalarWidth) : Int) := by simp
          rw [hcast, hcp]
          apply BitVec.eq_of_toNat_eq
          rw [BitVec.toNat_ofNat, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
            BitVec.toNat_ofInt, BitVec.toNat_ofInt]
          have hmod_w_lt32 : ∀ n, n % 2 ^ ty.scalarWidth < 2 ^ 32 := fun n =>
            Nat.lt_of_lt_of_le (Nat.mod_lt _ (Nat.pow_pos (by decide))) (Nat.pow_le_pow_right (by decide) hw32)
          rw [Nat.mod_eq_of_lt (hmod_w_lt32 _)]
          cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl hi64 | exact absurd rfl hw32eq |
            (simp only [Ty.scalarWidth]; omega)
        refine ⟨kA + sextCode.length + kB + shrTail.length, lB, hlB_len, hlB_pres, ?_⟩
        rw [← hres_shr]
        have hpc_e : (pre ++ codeA ++ sextCode ++ codeB).length + shrTail.length =
            pre.length + (codeA ++ sextCode ++ codeB ++ shrTail).length := by
          simp [List.length_append]; omega
        rw [← hpc_e]
        exact htot
      · -- Sub-32-bit unsigned (`u8`, `u16`, `bam16`)
        have hsh : compileBinopCode base ty .shr codeA codeB =
            codeA ++ maskI32Instrs ty ++ codeB ++
              [.i32Const (BitVec.ofNat 32 (ty.scalarWidth - 1)), .i32And, .i32ShrU] := by
          cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl hsig |
            exact absurd rfl hi64 | exact absurd rfl hw32eq |
            simp [compileBinopCode, Ty.isScalar, Ty.scalarWidth, Ty.isSigned, List.append_assoc,
              show (8 : Nat) ≤ 32 by decide, show (16 : Nat) ≤ 32 by decide]
        rw [hsh] at hbody ⊢
        obtain ⟨kA, lA, hlA_len, hlA_pres, hsA⟩ := hrunA pre _ st hpre
          (by simpa [List.append_assoc] using hbody) hpc rfl rfl hstack
        let stA : WState := { st with
          pc := pre.length + codeA.length, locals := lA, stack := s0 ++ [.i32 a32] }
        have hsA' : stepN mod kA st = some stA := by simpa [stA, hw_val_eq, a32] using hsA
        have ha32_mask : BitVec.ofNat 32 (a32.toNat % 2 ^ ty.scalarWidth) = a32 := by
          apply BitVec.eq_of_toNat_eq; rw [BitVec.toNat_ofNat, ha32_toNat, Nat.mod_eq_of_lt hltA, Nat.mod_eq_of_lt hltA32]
        have hsMA := (flatExec_maskI32 ty lA s0 a32 hs hw32) mod (pre ++ codeA) _ stA
          (by change mod.funcBodies.getD st.func [] = _; simpa [List.append_assoc] using hbody)
          (by simp [stA]) rfl rfl
        rw [ha32_mask] at hsMA
        let stMA : WState := { stA with
          pc := (pre ++ codeA).length + (maskI32Instrs ty).length, stack := s0 ++ [.i32 a32] }
        have hbalM : IsBalanced (maskI32Instrs ty) := by
          cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl hi64 | exact absurd rfl hw32eq |
            (simp only [maskI32Instrs, Ty.scalarWidth, beq_self_eq_true, show ((16 : Nat) == 8) = false by decide,
              Bool.false_eq_true, ↓reduceIte]
             first
             | simpa using IsBalanced.append (.flat (.i32Const 255) trivial) (.flat .i32And trivial)
             | simpa using IsBalanced.append (.flat (.i32Const 65535) trivial) (.flat .i32And trivial))
        have hpreMA : PreOk (pre ++ codeA ++ maskI32Instrs ty) :=
          preOk_append_balanced (preOk_append_balanced hpre hbalA) hbalM
        obtain ⟨kB, lB, hlB_len, hlB_pres, hsB⟩ := hrunB (pre ++ codeA ++ maskI32Instrs ty) _ stMA
          (s0 ++ [.i32 a32]) hpreMA
          (by change mod.funcBodies.getD st.func [] = _; simpa [List.append_assoc] using hbody)
          (by simp [stMA, List.length_append]; omega) hlA_len hlA_pres rfl rfl
        let stB : WState := { stMA with
          pc := (pre ++ codeA ++ maskI32Instrs ty).length + codeB.length,
          locals := lB, stack := (s0 ++ [.i32 a32]) ++ [.i32 b32] }
        have hsB' : stepN mod kB stMA = some stB := by simpa [stB, hw_val_eq, b32] using hsB
        have hmask_b : (b32 &&& BitVec.ofNat 32 (ty.scalarWidth - 1)).toNat % 32 = bb.toNat % ty.scalarWidth := by
          cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl hi64 | exact absurd rfl hw32eq |
            (simp only [Ty.scalarWidth, BitVec.toNat_and, hb32_toNat, BitVec.toNat_ofNat,
               show 7 % 2 ^ 32 = 2 ^ 3 - 1 by decide, show 15 % 2 ^ 32 = 2 ^ 4 - 1 by decide,
               Nat.and_two_pow_sub_one_eq_mod]
             first
             | exact Nat.mod_eq_of_lt (Nat.lt_trans (Nat.mod_lt _ (by decide : 0 < 8)) (by decide : 8 < 32))
             | exact Nat.mod_eq_of_lt (Nat.lt_trans (Nat.mod_lt _ (by decide : 0 < 16)) (by decide : 16 < 32)))
        have hfe_u : FlatExec [.i32Const (BitVec.ofNat 32 (ty.scalarWidth - 1)), .i32And, .i32ShrU]
            lB ((s0 ++ [.i32 a32]) ++ [.i32 b32]) lB (s0 ++ [.i32 (a32 >>> (bb.toNat % ty.scalarWidth))]) := by
          apply fe_i32Const; apply fe_i32And; apply fe_i32ShrU; rw [hmask_b]; exact fe_nil
        have hsU := hfe_u mod (pre ++ codeA ++ maskI32Instrs ty ++ codeB) post stB
          (by change mod.funcBodies.getD st.func [] = _; simpa [List.append_assoc] using hbody)
          (by simp [stB, List.length_append]; omega) rfl rfl
        have htot := stepN_trans (stepN_trans (stepN_trans hsA' hsMA) hsB') hsU
        have hres_u : WVal.i32 (a32 >>> (bb.toNat % ty.scalarWidth)) =
            wasmValOfTy ty (.scalar (evalBinop ty .shr ba bb).1) := by
          rw [hw_val_eq]; congr 1; apply BitVec.eq_of_toNat_eq
          have hmax : max ty.scalarWidth 1 = ty.scalarWidth := by omega
          simp only [evalBinop, hsig, Bool.false_eq_true, ↓reduceIte, hmax, Val.maskToWidth,
            BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, ha32_toNat, BitVec.toNat_ofNat]
          have hdiv_lt : ba.toNat / 2 ^ (bb.toNat % ty.scalarWidth) < 2 ^ ty.scalarWidth :=
            Nat.lt_of_le_of_lt (Nat.div_le_self _ _) hltA
          rw [Nat.mod_eq_of_lt hdiv_lt,
            Nat.mod_eq_of_lt (Nat.lt_of_lt_of_le hdiv_lt (Nat.pow_le_pow_right (by decide) (by omega))),
            Nat.mod_eq_of_lt (Nat.lt_of_lt_of_le hdiv_lt (Nat.pow_le_pow_right (by decide) hw32))]
        refine ⟨kA + (maskI32Instrs ty).length + kB + 3, lB, hlB_len, hlB_pres, ?_⟩
        rw [← hres_u]
        have hpc_e : (pre ++ codeA ++ maskI32Instrs ty ++ codeB).length + 3 =
            pre.length + (codeA ++ maskI32Instrs ty ++ codeB ++
              [AuditInstr.i32Const (BitVec.ofNat 32 (ty.scalarWidth - 1)), AuditInstr.i32And, AuditInstr.i32ShrU]).length := by
          simp [List.length_append]; omega
        rw [← hpc_e]
        exact htot
  -- Comparisons (`eq`, `ne`, `lt`, `gt`, `le`, `ge`) for `w ≤ 32`
  all_goals
    have hcmp_res : ∀ (p : Prop) [Decidable p],
        WVal.i32 (if p then 1 else 0) = wasmValOfTy ty (.scalar (if p then 1 else 0)) := fun p _ => by
      rw [hw_val_eq]; by_cases hp : p <;> simp [hp] <;> rfl
    by_cases hw32eq : ty.scalarWidth = 32
    · have hty32 : ty = .i32 := by cases ty <;> first | exact Bool.noConfusion hs | exact absurd hw32eq (by decide) | rfl
      subst hty32
      have hs32A : WVal.s32 a32 = Val.toIntOf .i32 ba := by
        unfold WVal.s32 Val.toIntOf Val.toSigned Val.maskToWidth
        simp only [Ty.scalarWidth, Ty.isSigned, show (32 : Nat) ≠ 0 by decide, ↓reduceIte,
          ha32_toNat, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hltA32,
          Nat.mod_eq_of_lt (Nat.lt_trans hltA32 (by decide : 2 ^ 32 < 2 ^ 128))]
      have hs32B : WVal.s32 b32 = Val.toIntOf .i32 bb := by
        unfold WVal.s32 Val.toIntOf Val.toSigned Val.maskToWidth
        simp only [Ty.scalarWidth, Ty.isSigned, show (32 : Nat) ≠ 0 by decide, ↓reduceIte,
          hb32_toNat, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hltB32,
          Nat.mod_eq_of_lt (Nat.lt_trans hltB32 (by decide : 2 ^ 32 < 2 ^ 128))]
      have h32_inj : a32 = b32 ↔ Val.toIntOf .i32 ba = Val.toIntOf .i32 bb := by
        rw [← hs32A, ← hs32B]
        exact ⟨fun h => by rw [h], fun h => by
          unfold WVal.s32 at h; apply BitVec.eq_of_toNat_eq; split at h <;> split at h <;> omega⟩
      have hne32 : a32 ≠ b32 ↔ Val.toIntOf .i32 ba ≠ Val.toIntOf .i32 bb := not_congr h32_inj
      simp only [compileBinopCode, evalBinop, Ty.isScalar, Ty.scalarWidth, Nat.le_refl, decide_true,
        Bool.true_and, ↓reduceIte, beq_self_eq_true] at hbody ⊢
      first
      | (rw [← hcmp_res (Val.toIntOf .i32 ba = Val.toIntOf .i32 bb)]; simp only [← h32_inj]
         exact runAB_tail_helper mod st pre post codeA codeB [.i32Eq] base .i32 (.i32 a32) (.i32 b32) _ s0
           hpre hbalA hbalB hbody hpc hstack hrunA hrunB
           (fun stAB _ hbd hpc' hl' hpr' hst' => ⟨1, stAB.locals, hl', hpr',
             (fe_i32Eq fe_nil) mod _ _ stAB hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩))
      | (rw [← hcmp_res (Val.toIntOf .i32 ba ≠ Val.toIntOf .i32 bb)]; simp only [← hne32]
         exact runAB_tail_helper mod st pre post codeA codeB [.i32Ne] base .i32 (.i32 a32) (.i32 b32) _ s0
           hpre hbalA hbalB hbody hpc hstack hrunA hrunB
           (fun stAB _ hbd hpc' hl' hpr' hst' => ⟨1, stAB.locals, hl', hpr',
             (fe_i32Ne fe_nil) mod _ _ stAB hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩))
      | (rw [← hcmp_res (Val.toIntOf .i32 ba < Val.toIntOf .i32 bb), ← hs32A, ← hs32B]
         exact runAB_tail_helper mod st pre post codeA codeB [.i32LtS] base .i32 (.i32 a32) (.i32 b32) _ s0
           hpre hbalA hbalB hbody hpc hstack hrunA hrunB
           (fun stAB _ hbd hpc' hl' hpr' hst' => ⟨1, stAB.locals, hl', hpr',
             (fe_i32LtS fe_nil) mod _ _ stAB hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩))
      | (rw [← hcmp_res (Val.toIntOf .i32 ba > Val.toIntOf .i32 bb), ← hs32A, ← hs32B]
         exact runAB_tail_helper mod st pre post codeA codeB [.i32GtS] base .i32 (.i32 a32) (.i32 b32) _ s0
           hpre hbalA hbalB hbody hpc hstack hrunA hrunB
           (fun stAB _ hbd hpc' hl' hpr' hst' => ⟨1, stAB.locals, hl', hpr',
             (fe_i32GtS fe_nil) mod _ _ stAB hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩))
      | (rw [← hcmp_res (Val.toIntOf .i32 ba ≤ Val.toIntOf .i32 bb), ← hs32A, ← hs32B]
         exact runAB_tail_helper mod st pre post codeA codeB [.i32LeS] base .i32 (.i32 a32) (.i32 b32) _ s0
           hpre hbalA hbalB hbody hpc hstack hrunA hrunB
           (fun stAB _ hbd hpc' hl' hpr' hst' => ⟨1, stAB.locals, hl', hpr',
             (fe_i32LeS fe_nil) mod _ _ stAB hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩))
      | (rw [← hcmp_res (Val.toIntOf .i32 ba ≥ Val.toIntOf .i32 bb), ← hs32A, ← hs32B]
         exact runAB_tail_helper mod st pre post codeA codeB [.i32GeS] base .i32 (.i32 a32) (.i32 b32) _ s0
           hpre hbalA hbalB hbody hpc hstack hrunA hrunB
           (fun stAB _ hbd hpc' hl' hpr' hst' => ⟨1, stAB.locals, hl', hpr',
             (fe_i32GeS fe_nil) mod _ _ stAB hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩))
    · have h64_inj : BitVec.ofInt 64 (Val.toIntOf ty ba) = BitVec.ofInt 64 (Val.toIntOf ty bb) ↔
          Val.toIntOf ty ba = Val.toIntOf ty bb :=
        ⟨fun h => by have := congrArg WVal.s64 h; rwa [hs64_A, hs64_B] at this, fun h => by rw [h]⟩
      have hne64 : BitVec.ofInt 64 (Val.toIntOf ty ba) ≠ BitVec.ofInt 64 (Val.toIntOf ty bb) ↔
          Val.toIntOf ty ba ≠ Val.toIntOf ty bb := not_congr h64_inj
      first
      | (apply runWidened [.i64Eq] (WVal.i32 (if BitVec.ofInt 64 (Val.toIntOf ty ba) = BitVec.ofInt 64 (Val.toIntOf ty bb) then 1 else 0)) (by
            cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl hi64 | exact absurd rfl hw32eq |
              simp [compileBinopCode, Ty.isScalar, Ty.scalarWidth, List.append_assoc,
                show (8 : Nat) ≤ 32 by decide, show (16 : Nat) ≤ 32 by decide])
         · simp only [evalBinop, h64_inj]; exact hcmp_res _
         · intro stW _ hbd hpc' hl' hpr' hst'
           exact ⟨1, stW.locals, hl', hpr',
             (fe_i64Eq fe_nil) mod _ _ stW hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩)
      | (apply runWidened [.i64Ne] (WVal.i32 (if BitVec.ofInt 64 (Val.toIntOf ty ba) ≠ BitVec.ofInt 64 (Val.toIntOf ty bb) then 1 else 0)) (by
            cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl hi64 | exact absurd rfl hw32eq |
              simp [compileBinopCode, Ty.isScalar, Ty.scalarWidth, List.append_assoc,
                show (8 : Nat) ≤ 32 by decide, show (16 : Nat) ≤ 32 by decide])
         · simp only [evalBinop, hne64]; exact hcmp_res _
         · intro stW _ hbd hpc' hl' hpr' hst'
           exact ⟨1, stW.locals, hl', hpr',
             (fe_i64Ne fe_nil) mod _ _ stW hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩)
      | (apply runWidened [.i64LtS] (WVal.i32 (if WVal.s64 (BitVec.ofInt 64 (Val.toIntOf ty ba)) < WVal.s64 (BitVec.ofInt 64 (Val.toIntOf ty bb)) then 1 else 0)) (by
            cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl hi64 | exact absurd rfl hw32eq |
              simp [compileBinopCode, Ty.isScalar, Ty.scalarWidth, List.append_assoc,
                show (8 : Nat) ≤ 32 by decide, show (16 : Nat) ≤ 32 by decide])
         · simp only [evalBinop, hs64_A, hs64_B]; exact hcmp_res _
         · intro stW _ hbd hpc' hl' hpr' hst'
           exact ⟨1, stW.locals, hl', hpr',
             (fe_i64LtS fe_nil) mod _ _ stW hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩)
      | (apply runWidened [.i64GtS] (WVal.i32 (if WVal.s64 (BitVec.ofInt 64 (Val.toIntOf ty ba)) > WVal.s64 (BitVec.ofInt 64 (Val.toIntOf ty bb)) then 1 else 0)) (by
            cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl hi64 | exact absurd rfl hw32eq |
              simp [compileBinopCode, Ty.isScalar, Ty.scalarWidth, List.append_assoc,
                show (8 : Nat) ≤ 32 by decide, show (16 : Nat) ≤ 32 by decide])
         · simp only [evalBinop, hs64_A, hs64_B]; exact hcmp_res _
         · intro stW _ hbd hpc' hl' hpr' hst'
           exact ⟨1, stW.locals, hl', hpr',
             (fe_i64GtS fe_nil) mod _ _ stW hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩)
      | (apply runWidened [.i64LeS] (WVal.i32 (if WVal.s64 (BitVec.ofInt 64 (Val.toIntOf ty ba)) ≤ WVal.s64 (BitVec.ofInt 64 (Val.toIntOf ty bb)) then 1 else 0)) (by
            cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl hi64 | exact absurd rfl hw32eq |
              simp [compileBinopCode, Ty.isScalar, Ty.scalarWidth, List.append_assoc,
                show (8 : Nat) ≤ 32 by decide, show (16 : Nat) ≤ 32 by decide])
         · simp only [evalBinop, hs64_A, hs64_B]; exact hcmp_res _
         · intro stW _ hbd hpc' hl' hpr' hst'
           exact ⟨1, stW.locals, hl', hpr',
             (fe_i64LeS fe_nil) mod _ _ stW hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩)
      | (apply runWidened [.i64GeS] (WVal.i32 (if WVal.s64 (BitVec.ofInt 64 (Val.toIntOf ty ba)) ≥ WVal.s64 (BitVec.ofInt 64 (Val.toIntOf ty bb)) then 1 else 0)) (by
            cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl hi64 | exact absurd rfl hw32eq |
              simp [compileBinopCode, Ty.isScalar, Ty.scalarWidth, List.append_assoc,
                show (8 : Nat) ≤ 32 by decide, show (16 : Nat) ≤ 32 by decide])
         · simp only [evalBinop, hs64_A, hs64_B]; exact hcmp_res _
         · intro stW _ hbd hpc' hl' hpr' hst'
           exact ⟨1, stW.locals, hl', hpr',
             (fe_i64GeS fe_nil) mod _ _ stW hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩)

/-- Unified `stepN_binopCode` across all 11 scalar/vec types × 15 binary ops. -/
theorem stepN_binopCode (mod : AuditModule) (st : WState)
    (pre post codeA codeB : List AuditInstr) (base : Nat) (ty : Ty) (op : BinOp)
    (ba bb : BitVec 128) (s0 : List WVal)
    (hpre : PreOk pre) (hbalA : IsBalanced codeA) (hbalB : IsBalanced codeB)
    (hok : (ty.isScalar || (ty == .v128 && (op == .band || op == .bor || op == .bxor))) = true)
    (hckA : checkTy (.scalar ba) ty = true) (hckB : checkTy (.scalar bb) ty = true)
    (hblen : base + 10 ≤ st.locals.length) (hb32 : base + 10 < 4294967296)
    (hbody : mod.funcBodies.getD st.func [] = pre ++ compileBinopCode base ty op codeA codeB ++ post)
    (hpc : st.pc = pre.length) (hstack : st.stack = s0)
    (hrunA : ∀ (preA postA : List AuditInstr) (stA : WState),
      PreOk preA → mod.funcBodies.getD stA.func [] = preA ++ codeA ++ postA →
      stA.pc = preA.length → stA.locals = st.locals → stA.mem = st.mem → stA.stack = s0 →
      ∃ kA lA, lA.length = st.locals.length ∧ (∀ j < base, lA[j]? = st.locals[j]?) ∧
        stepN mod kA stA = some { stA with
          pc := preA.length + codeA.length, locals := lA, stack := s0 ++ [wasmValOfTy ty (.scalar ba)] })
    (hrunB : ∀ (preB postB : List AuditInstr) (stB : WState) (sB : List WVal),
      PreOk preB → mod.funcBodies.getD stB.func [] = preB ++ codeB ++ postB →
      stB.pc = preB.length → stB.locals.length = st.locals.length →
      (∀ j < base, stB.locals[j]? = st.locals[j]?) → stB.mem = st.mem → stB.stack = sB →
      ∃ kB lB, lB.length = st.locals.length ∧ (∀ j < base, lB[j]? = st.locals[j]?) ∧
        stepN mod kB stB = some { stB with
          pc := preB.length + codeB.length, locals := lB, stack := sB ++ [wasmValOfTy ty (.scalar bb)] }) :
    ∃ k locs', locs'.length = st.locals.length ∧ (∀ j < base, locs'[j]? = st.locals[j]?) ∧
      stepN mod k st = some { st with
        pc := pre.length + (compileBinopCode base ty op codeA codeB).length,
        locals := locs',
        stack := s0 ++ [wasmValOfTy ty (.scalar (evalBinop ty op ba bb).1)] } := by
  by_cases hv128 : ty = .v128
  · subst hv128
    have hm128 : ∀ x : BitVec 128, Val.maskToWidth 128 x = x := fun x => by
      apply BitVec.eq_of_toNat_eq; unfold Val.maskToWidth
      rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt x.isLt, Nat.mod_eq_of_lt x.isLt]
    cases op
    case band =>
      have hres : WVal.v128 (ba &&& bb) = wasmValOfTy .v128 (.scalar (evalBinop .v128 .band ba bb).1) := by
        simp [evalBinop, Ty.scalarWidth, wasmValOfTy, hm128]
      rw [← hres]
      exact runAB_tail_helper mod st pre post codeA codeB [.v128And] base .v128
        (.v128 ba) (.v128 bb) _ s0 hpre hbalA hbalB hbody hpc hstack hrunA hrunB
        (fun stAB _ hbd hpc' hl' hpr' hst' => ⟨1, stAB.locals, hl', hpr',
          (fe_v128And fe_nil) mod _ _ stAB hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩)
    case bor =>
      have hres : WVal.v128 (ba ||| bb) = wasmValOfTy .v128 (.scalar (evalBinop .v128 .bor ba bb).1) := by
        simp [evalBinop, Ty.scalarWidth, wasmValOfTy, hm128]
      rw [← hres]
      exact runAB_tail_helper mod st pre post codeA codeB [.v128Or] base .v128
        (.v128 ba) (.v128 bb) _ s0 hpre hbalA hbalB hbody hpc hstack hrunA hrunB
        (fun stAB _ hbd hpc' hl' hpr' hst' => ⟨1, stAB.locals, hl', hpr',
          (fe_v128Or fe_nil) mod _ _ stAB hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩)
    case bxor =>
      have hres : WVal.v128 (ba ^^^ bb) = wasmValOfTy .v128 (.scalar (evalBinop .v128 .bxor ba bb).1) := by
        simp [evalBinop, Ty.scalarWidth, wasmValOfTy, hm128]
      rw [← hres]
      exact runAB_tail_helper mod st pre post codeA codeB [.v128Xor] base .v128
        (.v128 ba) (.v128 bb) _ s0 hpre hbalA hbalB hbody hpc hstack hrunA hrunB
        (fun stAB _ hbd hpc' hl' hpr' hst' => ⟨1, stAB.locals, hl', hpr',
          (fe_v128Xor fe_nil) mod _ _ stAB hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩)
    all_goals exact Bool.noConfusion hok
  · by_cases hi64 : ty = .i64
    · subst hi64
      exact stepN_binopCode_i64 mod st pre post codeA codeB base op ba bb s0
        hpre hbalA hbalB hckA hckB hblen hb32 hbody hpc hstack hrunA hrunB
    · have hs : ty.isScalar = true := by
        cases ty <;> first | exact Bool.noConfusion hok | exact absurd rfl hv128 | rfl
      have hw32 : ty.scalarWidth ≤ 32 := by
        cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl hi64 | decide
      exact stepN_binopCode_w32 mod st pre post codeA codeB base ty op ba bb s0
        hpre hbalA hbalB hs hw32 hckA hckB hblen hb32 hbody hpc hstack hrunA hrunB

private theorem fe_i32Mul {is l s l' s'} {a b : BitVec 32}
    (h : FlatExec is l (s ++ [.i32 (a * b)]) l' s') :
    FlatExec (.i32Mul :: is) l (s ++ [.i32 a] ++ [.i32 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, i32Bin, List.append_assoc, List.singleton_append, popN_2]) h

private theorem fe_select_i32 {is l s l' s'} {v1 v2 c : BitVec 32}
    (h : FlatExec is l (s ++ [.i32 (if c ≠ 0 then v1 else v2)]) l' s') :
    FlatExec (.select :: is) l (s ++ [.i32 v1] ++ [.i32 v2] ++ [.i32 c]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    have hp : popN 3 (s ++ [.i32 v1] ++ [.i32 v2] ++ [.i32 c]) = some ([.i32 v1, .i32 v2, .i32 c], s) := by
      rw [List.append_assoc, List.append_assoc]; exact popN_3 s _ _ _
    unfold wasmStep
    simp only [hpc, hl, hs, hp, WVal.ty, ↓reduceIte]
    split <;> rfl) h

private theorem fe_select_i32_prop {is l s l' s'} {v1 v2 : BitVec 32} {P : Prop} [Decidable P]
    (h : FlatExec is l (s ++ [.i32 (if P then v1 else v2)]) l' s') :
    FlatExec (.select :: is) l (s ++ [.i32 v1] ++ [.i32 v2] ++ [.i32 (if P then 1 else 0)]) l' s' := by
  apply fe_select_i32
  by_cases hp : P
  · simpa [hp] using h
  · simpa [hp] using h

private theorem evalExpr_lit_i32_val (kind : FnKind) (slices : List SliceRef) (env : Env) (mem : Mem)
    (cv ba : BitVec 128) (c : CovMask)
    (h : evalExpr kind slices env mem (.lit .i32 cv) = some (.scalar ba, c)) :
    ba = Val.maskToWidth 32 cv := by
  simp only [evalExpr, Val.ofTy, Ty.scalarWidth, show (32 : Nat) ≠ 0 by decide, ↓reduceIte,
    Option.map_some, Option.some.injEq, Prod.mk.injEq, Val.scalar.injEq] at h
  exact h.1.symm

private theorem bv32_ofNat_eq_ofInt_i32 (b : BitVec 128) :
    BitVec.ofNat 32 b.toNat = BitVec.ofInt 32 (Val.toIntOf .i32 b) := by
  apply BitVec.eq_of_toNat_eq
  have hlt128 : b.toNat % 2 ^ 32 < 2 ^ 128 := by
    have := Nat.mod_lt b.toNat (show 0 < 2 ^ 32 by decide); omega
  unfold Val.toIntOf Val.toSigned Val.maskToWidth
  simp only [Ty.scalarWidth, Ty.isSigned, show (32 : Nat) ≠ 0 by decide, ↓reduceIte,
    BitVec.toNat_ofNat, BitVec.toNat_ofInt, Nat.mod_eq_of_lt hlt128]
  have hlt32 := Nat.mod_lt b.toNat (show 0 < 2 ^ 32 by decide)
  by_cases h31 : b.toNat % 2 ^ 32 < 2 ^ 31
  · simp only [h31, ↓reduceIte]
    have hm : ((b.toNat % 2 ^ 32 : Nat) : Int) % ((2 ^ 32 : Nat) : Int) = ((b.toNat % 2 ^ 32 : Nat) : Int) :=
      Int.emod_eq_of_lt (by omega) (by omega)
    rw [hm]; omega
  · simp only [h31, ↓reduceIte]
    have hm : (((b.toNat % 2 ^ 32 : Nat) : Int) - (2 ^ 32 : Int)) % ((2 ^ 32 : Nat) : Int) =
        ((b.toNat % 2 ^ 32 : Nat) : Int) := by
      have h1 := Int.emod_eq_of_lt (a := ((b.toNat % 2 ^ 32 : Nat) : Int)) (b := ((2 ^ 32 : Nat) : Int)) (by omega) (by omega)
      rw [show ((b.toNat % 2 ^ 32 : Nat) : Int) - (2 ^ 32 : Int) =
        ((b.toNat % 2 ^ 32 : Nat) : Int) + (-1) * ((2 ^ 32 : Nat) : Int) by omega,
        Int.add_mul_emod_self_right]
      exact h1
    rw [hm]; omega

private theorem stepN_i32_sat_add_interval (scope : Scope) (vb : VarBounds)
    (kind : FnKind) (slices : List SliceRef) (env : Env) (mem : Mem)
    (mod : AuditModule) (st : WState)
    (pre post codeA codeB : List AuditInstr) (base : Nat)
    (b : CoreExpr) (ba bb : BitVec 128) (cb : CovMask) (s0 : List WVal)
    (hpre : PreOk pre) (hbalA : IsBalanced codeA) (hbalB : IsBalanced codeB)
    (hckA : checkTy (.scalar ba) .i32 = true) (hckB : checkTy (.scalar bb) .i32 = true)
    (htyp : EnvTyped scope env) (hvb' : BoundsHold scope env vb)
    (heb : evalExpr kind slices env mem b = some (.scalar bb, cb))
    (hblen : base + 10 ≤ st.locals.length) (hb32 : base + 10 < 4294967296)
    (hbd : mod.funcBodies.getD st.func [] = pre ++ (match exprInterval scope vb b with
      | some (loB, hiB) =>
          if 0 ≤ loB then
            codeA ++ codeB ++ ([.localSet ((base + 2) % 4294967296), .localTee ((base + 1) % 4294967296),
              .localGet ((base + 2) % 4294967296), .i32Add,
              .i32Const (BitVec.ofInt 32 i32Hi), .localGet ((base + 1) % 4294967296),
              .i32Const (BitVec.ofInt 32 i32Hi), .localGet ((base + 2) % 4294967296), .i32Sub, .i32LeS, .select] : List AuditInstr)
          else if i32Lo < loB && hiB ≤ 0 then
            codeA ++ codeB ++ ([.localSet ((base + 2) % 4294967296), .localTee ((base + 1) % 4294967296),
              .localGet ((base + 2) % 4294967296), .i32Add,
              .i32Const (BitVec.ofInt 32 i32Lo), .localGet ((base + 1) % 4294967296),
              .i32Const (BitVec.ofInt 32 i32Lo), .localGet ((base + 2) % 4294967296), .i32Sub, .i32GeS, .select] : List AuditInstr)
          else compileBinopCode base .i32 .add codeA codeB
      | none => compileBinopCode base .i32 .add codeA codeB) ++ post)
    (hpc : st.pc = pre.length) (hstack : st.stack = s0)
    (hrunA : ∀ (preA postA : List AuditInstr) (stA : WState),
      PreOk preA → mod.funcBodies.getD stA.func [] = preA ++ codeA ++ postA →
      stA.pc = preA.length → stA.locals = st.locals → stA.mem = st.mem → stA.stack = s0 →
      ∃ kA lA, lA.length = st.locals.length ∧ (∀ j < base, lA[j]? = st.locals[j]?) ∧
        stepN mod kA stA = some { stA with
          pc := preA.length + codeA.length, locals := lA, stack := s0 ++ [wasmValOfTy .i32 (.scalar ba)] })
    (hrunB : ∀ (preB postB : List AuditInstr) (stB : WState) (sB : List WVal),
      PreOk preB → mod.funcBodies.getD stB.func [] = preB ++ codeB ++ postB →
      stB.pc = preB.length → stB.locals.length = st.locals.length →
      (∀ j < base, stB.locals[j]? = st.locals[j]?) → stB.mem = st.mem → stB.stack = sB →
      ∃ kB lB, lB.length = st.locals.length ∧ (∀ j < base, lB[j]? = st.locals[j]?) ∧
        stepN mod kB stB = some { stB with
          pc := preB.length + codeB.length, locals := lB, stack := sB ++ [wasmValOfTy .i32 (.scalar bb)] }) :
    ∃ k locs', locs'.length = st.locals.length ∧ (∀ j < base, locs'[j]? = st.locals[j]?) ∧
      stepN mod k st = some { st with
        pc := pre.length + (match exprInterval scope vb b with
          | some (loB, hiB) =>
              if 0 ≤ loB then
                codeA ++ codeB ++ ([.localSet ((base + 2) % 4294967296), .localTee ((base + 1) % 4294967296),
                  .localGet ((base + 2) % 4294967296), .i32Add,
                  .i32Const (BitVec.ofInt 32 i32Hi), .localGet ((base + 1) % 4294967296),
                  .i32Const (BitVec.ofInt 32 i32Hi), .localGet ((base + 2) % 4294967296), .i32Sub, .i32LeS, .select] : List AuditInstr)
              else if i32Lo < loB && hiB ≤ 0 then
                codeA ++ codeB ++ ([.localSet ((base + 2) % 4294967296), .localTee ((base + 1) % 4294967296),
                  .localGet ((base + 2) % 4294967296), .i32Add,
                  .i32Const (BitVec.ofInt 32 i32Lo), .localGet ((base + 1) % 4294967296),
                  .i32Const (BitVec.ofInt 32 i32Lo), .localGet ((base + 2) % 4294967296), .i32Sub, .i32GeS, .select] : List AuditInstr)
              else compileBinopCode base .i32 .add codeA codeB
          | none => compileBinopCode base .i32 .add codeA codeB).length,
        locals := locs',
        stack := s0 ++ [wasmValOfTy .i32 (.scalar (evalBinop .i32 .add ba bb).1)] } := by
  have hm1 : (base + 1) % 4294967296 = base + 1 := Nat.mod_eq_of_lt (by omega)
  have hm2 : (base + 2) % 4294967296 = base + 2 := Nat.mod_eq_of_lt (by omega)
  cases hiv : exprInterval scope vb b with
  | none =>
      simp only [hiv] at hbd ⊢
      exact stepN_binopCode mod st pre post codeA codeB base .i32 .add ba bb s0
        hpre hbalA hbalB rfl hckA hckB hblen hb32 hbd hpc hstack hrunA hrunB
  | some iv =>
      rcases iv with ⟨loB, hiB⟩
      obtain ⟨bb', hvb_eq, hloB, hhiB⟩ := exprInterval_sound scope kind slices env mem vb htyp hvb' b loB hiB _ cb hiv heb
      injection hvb_eq with hbb_eq; subst hbb_eq
      simp only [hiv] at hbd ⊢
      by_cases hpos : 0 ≤ loB
      · simp only [hpos, ↓reduceIte] at hbd ⊢
        have hsat := satAdd_i32_pos_rhs ba bb (by omega)
        rw [show (evalBinop .i32 .add ba bb).1 = satAdd .i32 ba bb from rfl]
        simp only [wasmValOfTy, ← hsat]
        let tail : List AuditInstr :=
          [.localSet ((base + 2) % 4294967296), .localTee ((base + 1) % 4294967296),
           .localGet ((base + 2) % 4294967296), .i32Add,
           .i32Const (BitVec.ofInt 32 i32Hi), .localGet ((base + 1) % 4294967296),
           .i32Const (BitVec.ofInt 32 i32Hi), .localGet ((base + 2) % 4294967296), .i32Sub, .i32LeS, .select]
        exact runAB_tail_helper mod st pre post codeA codeB tail base .i32
          (.i32 (BitVec.ofNat 32 ba.toNat)) (.i32 (BitVec.ofNat 32 bb.toNat)) _ s0
          hpre hbalA hbalB hbd hpc hstack hrunA hrunB
          (fun stAB _ hbd' hpc' hl' hpr' hst' => by
            let l1 := stAB.locals.set (base + 2) (.i32 (BitVec.ofNat 32 bb.toNat))
            let l2 := l1.set (base + 1) (.i32 (BitVec.ofNat 32 ba.toNat))
            have hfe : FlatExec tail stAB.locals
                ((s0 ++ [.i32 (BitVec.ofNat 32 ba.toNat)]) ++ [.i32 (BitVec.ofNat 32 bb.toNat)]) l2
                (s0 ++ [.i32 (if WVal.s32 (BitVec.ofNat 32 ba.toNat) ≤
                    WVal.s32 (BitVec.ofInt 32 (2 ^ 31 - 1) - BitVec.ofNat 32 bb.toNat)
                  then BitVec.ofNat 32 ba.toNat + BitVec.ofNat 32 bb.toNat
                  else BitVec.ofInt 32 (2 ^ 31 - 1))]) := by
              simp only [tail, hm1, hm2, i32Hi]
              apply fe_localSet (by omega)
              apply fe_localTee (by simp [l1]; omega)
              apply fe_localGet (by rw [List.getElem?_set_ne (by omega)]; exact List.getElem?_set_self (by omega))
              apply fe_i32Add; apply fe_i32Const
              apply fe_localGet (List.getElem?_set_self (by simp [l1]; omega))
              apply fe_i32Const
              apply fe_localGet (by rw [List.getElem?_set_ne (by omega)]; exact List.getElem?_set_self (by omega))
              apply fe_i32Sub; apply fe_i32LeS; apply fe_select_i32_prop; exact fe_nil
            exact ⟨_, l2, by simp [l2, l1, hl'], fun j hj => by
              simp [l2, l1, List.getElem?_set_ne (show base + 1 ≠ j by omega),
                List.getElem?_set_ne (show base + 2 ≠ j by omega), hpr' j hj],
              hfe mod _ _ stAB hbd' hpc' rfl (by simpa [List.append_assoc] using hst')⟩)
      · simp only [hpos, ↓reduceIte] at hbd ⊢
        by_cases hneg : i32Lo < loB ∧ hiB ≤ 0
        · have hnegB : (decide (i32Lo < loB) && decide (hiB ≤ 0)) = true := by simp [hneg.1, hneg.2]
          simp only [hnegB, ↓reduceIte] at hbd ⊢
          have hsat := satAdd_i32_neg_rhs ba bb (by unfold i32Lo at hneg; omega) (by omega)
          rw [show (evalBinop .i32 .add ba bb).1 = satAdd .i32 ba bb from rfl]
          simp only [wasmValOfTy, ← hsat]
          let tail : List AuditInstr :=
            [.localSet ((base + 2) % 4294967296), .localTee ((base + 1) % 4294967296),
             .localGet ((base + 2) % 4294967296), .i32Add,
             .i32Const (BitVec.ofInt 32 i32Lo), .localGet ((base + 1) % 4294967296),
             .i32Const (BitVec.ofInt 32 i32Lo), .localGet ((base + 2) % 4294967296), .i32Sub, .i32GeS, .select]
          exact runAB_tail_helper mod st pre post codeA codeB tail base .i32
            (.i32 (BitVec.ofNat 32 ba.toNat)) (.i32 (BitVec.ofNat 32 bb.toNat)) _ s0
            hpre hbalA hbalB hbd hpc hstack hrunA hrunB
            (fun stAB _ hbd' hpc' hl' hpr' hst' => by
              let l1 := stAB.locals.set (base + 2) (.i32 (BitVec.ofNat 32 bb.toNat))
              let l2 := l1.set (base + 1) (.i32 (BitVec.ofNat 32 ba.toNat))
              have hfe : FlatExec tail stAB.locals
                  ((s0 ++ [.i32 (BitVec.ofNat 32 ba.toNat)]) ++ [.i32 (BitVec.ofNat 32 bb.toNat)]) l2
                  (s0 ++ [.i32 (if WVal.s32 (BitVec.ofNat 32 ba.toNat) ≥
                      WVal.s32 (BitVec.ofInt 32 (-(2 ^ 31 : Int)) - BitVec.ofNat 32 bb.toNat)
                    then BitVec.ofNat 32 ba.toNat + BitVec.ofNat 32 bb.toNat
                    else BitVec.ofInt 32 (-(2 ^ 31 : Int)))]) := by
                simp only [tail, hm1, hm2, i32Lo]
                apply fe_localSet (by omega)
                apply fe_localTee (by simp [l1]; omega)
                apply fe_localGet (by rw [List.getElem?_set_ne (by omega)]; exact List.getElem?_set_self (by omega))
                apply fe_i32Add; apply fe_i32Const
                apply fe_localGet (List.getElem?_set_self (by simp [l1]; omega))
                apply fe_i32Const
                apply fe_localGet (by rw [List.getElem?_set_ne (by omega)]; exact List.getElem?_set_self (by omega))
                apply fe_i32Sub; apply fe_i32GeS; apply fe_select_i32_prop; exact fe_nil
              exact ⟨_, l2, by simp [l2, l1, hl'], fun j hj => by
                simp [l2, l1, List.getElem?_set_ne (show base + 1 ≠ j by omega),
                  List.getElem?_set_ne (show base + 2 ≠ j by omega), hpr' j hj],
                hfe mod _ _ stAB hbd' hpc' rfl (by simpa [List.append_assoc] using hst')⟩)
        · have hnegB : (decide (i32Lo < loB) && decide (hiB ≤ 0)) = false := by
            by_cases ha1 : i32Lo < loB
            · have ha2 : ¬(hiB ≤ 0) := fun h => hneg ⟨ha1, h⟩; simp [ha1, ha2]
            · simp [ha1]
          simp only [hnegB, Bool.false_eq_true, ↓reduceIte] at hbd ⊢
          exact stepN_binopCode mod st pre post codeA codeB base .i32 .add ba bb s0
            hpre hbalA hbalB rfl hckA hckB hblen hb32 hbd hpc hstack hrunA hrunB

private theorem stepN_i32_sat_sub_interval (scope : Scope) (vb : VarBounds)
    (kind : FnKind) (slices : List SliceRef) (env : Env) (mem : Mem)
    (mod : AuditModule) (st : WState)
    (pre post codeA codeB : List AuditInstr) (base : Nat)
    (b : CoreExpr) (ba bb : BitVec 128) (cb : CovMask) (s0 : List WVal)
    (hpre : PreOk pre) (hbalA : IsBalanced codeA) (hbalB : IsBalanced codeB)
    (hckA : checkTy (.scalar ba) .i32 = true) (hckB : checkTy (.scalar bb) .i32 = true)
    (htyp : EnvTyped scope env) (hvb' : BoundsHold scope env vb)
    (heb : evalExpr kind slices env mem b = some (.scalar bb, cb))
    (hblen : base + 10 ≤ st.locals.length) (hb32 : base + 10 < 4294967296)
    (hbd : mod.funcBodies.getD st.func [] = pre ++ (match exprInterval scope vb b with
      | some (loB, hiB) =>
          if 0 ≤ loB then
            codeA ++ codeB ++ ([.localSet ((base + 2) % 4294967296), .localTee ((base + 1) % 4294967296),
              .localGet ((base + 2) % 4294967296), .i32Sub,
              .i32Const (BitVec.ofInt 32 i32Lo), .localGet ((base + 1) % 4294967296),
              .i32Const (BitVec.ofInt 32 i32Lo), .localGet ((base + 2) % 4294967296), .i32Add, .i32GeS, .select] : List AuditInstr)
          else if i32Lo < loB && hiB ≤ 0 then
            codeA ++ codeB ++ ([.localSet ((base + 2) % 4294967296), .localTee ((base + 1) % 4294967296),
              .localGet ((base + 2) % 4294967296), .i32Sub,
              .i32Const (BitVec.ofInt 32 i32Hi), .localGet ((base + 1) % 4294967296),
              .i32Const (BitVec.ofInt 32 i32Hi), .localGet ((base + 2) % 4294967296), .i32Add, .i32LeS, .select] : List AuditInstr)
          else compileBinopCode base .i32 .sub codeA codeB
      | none => compileBinopCode base .i32 .sub codeA codeB) ++ post)
    (hpc : st.pc = pre.length) (hstack : st.stack = s0)
    (hrunA : ∀ (preA postA : List AuditInstr) (stA : WState),
      PreOk preA → mod.funcBodies.getD stA.func [] = preA ++ codeA ++ postA →
      stA.pc = preA.length → stA.locals = st.locals → stA.mem = st.mem → stA.stack = s0 →
      ∃ kA lA, lA.length = st.locals.length ∧ (∀ j < base, lA[j]? = st.locals[j]?) ∧
        stepN mod kA stA = some { stA with
          pc := preA.length + codeA.length, locals := lA, stack := s0 ++ [wasmValOfTy .i32 (.scalar ba)] })
    (hrunB : ∀ (preB postB : List AuditInstr) (stB : WState) (sB : List WVal),
      PreOk preB → mod.funcBodies.getD stB.func [] = preB ++ codeB ++ postB →
      stB.pc = preB.length → stB.locals.length = st.locals.length →
      (∀ j < base, stB.locals[j]? = st.locals[j]?) → stB.mem = st.mem → stB.stack = sB →
      ∃ kB lB, lB.length = st.locals.length ∧ (∀ j < base, lB[j]? = st.locals[j]?) ∧
        stepN mod kB stB = some { stB with
          pc := preB.length + codeB.length, locals := lB, stack := sB ++ [wasmValOfTy .i32 (.scalar bb)] }) :
    ∃ k locs', locs'.length = st.locals.length ∧ (∀ j < base, locs'[j]? = st.locals[j]?) ∧
      stepN mod k st = some { st with
        pc := pre.length + (match exprInterval scope vb b with
          | some (loB, hiB) =>
              if 0 ≤ loB then
                codeA ++ codeB ++ ([.localSet ((base + 2) % 4294967296), .localTee ((base + 1) % 4294967296),
                  .localGet ((base + 2) % 4294967296), .i32Sub,
                  .i32Const (BitVec.ofInt 32 i32Lo), .localGet ((base + 1) % 4294967296),
                  .i32Const (BitVec.ofInt 32 i32Lo), .localGet ((base + 2) % 4294967296), .i32Add, .i32GeS, .select] : List AuditInstr)
              else if i32Lo < loB && hiB ≤ 0 then
                codeA ++ codeB ++ ([.localSet ((base + 2) % 4294967296), .localTee ((base + 1) % 4294967296),
                  .localGet ((base + 2) % 4294967296), .i32Sub,
                  .i32Const (BitVec.ofInt 32 i32Hi), .localGet ((base + 1) % 4294967296),
                  .i32Const (BitVec.ofInt 32 i32Hi), .localGet ((base + 2) % 4294967296), .i32Add, .i32LeS, .select] : List AuditInstr)
              else compileBinopCode base .i32 .sub codeA codeB
          | none => compileBinopCode base .i32 .sub codeA codeB).length,
        locals := locs',
        stack := s0 ++ [wasmValOfTy .i32 (.scalar (evalBinop .i32 .sub ba bb).1)] } := by
  have hm1 : (base + 1) % 4294967296 = base + 1 := Nat.mod_eq_of_lt (by omega)
  have hm2 : (base + 2) % 4294967296 = base + 2 := Nat.mod_eq_of_lt (by omega)
  cases hiv : exprInterval scope vb b with
  | none =>
      simp only [hiv] at hbd ⊢
      exact stepN_binopCode mod st pre post codeA codeB base .i32 .sub ba bb s0
        hpre hbalA hbalB rfl hckA hckB hblen hb32 hbd hpc hstack hrunA hrunB
  | some iv =>
      rcases iv with ⟨loB, hiB⟩
      obtain ⟨bb', hvb_eq, hloB, hhiB⟩ := exprInterval_sound scope kind slices env mem vb htyp hvb' b loB hiB _ cb hiv heb
      injection hvb_eq with hbb_eq; subst hbb_eq
      simp only [hiv] at hbd ⊢
      by_cases hpos : 0 ≤ loB
      · simp only [hpos, ↓reduceIte] at hbd ⊢
        have hsat := satSub_i32_pos_rhs ba bb (by omega)
        rw [show (evalBinop .i32 .sub ba bb).1 = satSub .i32 ba bb from rfl]
        simp only [wasmValOfTy, ← hsat]
        let tail : List AuditInstr :=
          [.localSet ((base + 2) % 4294967296), .localTee ((base + 1) % 4294967296),
           .localGet ((base + 2) % 4294967296), .i32Sub,
           .i32Const (BitVec.ofInt 32 i32Lo), .localGet ((base + 1) % 4294967296),
           .i32Const (BitVec.ofInt 32 i32Lo), .localGet ((base + 2) % 4294967296), .i32Add, .i32GeS, .select]
        exact runAB_tail_helper mod st pre post codeA codeB tail base .i32
          (.i32 (BitVec.ofNat 32 ba.toNat)) (.i32 (BitVec.ofNat 32 bb.toNat)) _ s0
          hpre hbalA hbalB hbd hpc hstack hrunA hrunB
          (fun stAB _ hbd' hpc' hl' hpr' hst' => by
            let l1 := stAB.locals.set (base + 2) (.i32 (BitVec.ofNat 32 bb.toNat))
            let l2 := l1.set (base + 1) (.i32 (BitVec.ofNat 32 ba.toNat))
            have hfe : FlatExec tail stAB.locals
                ((s0 ++ [.i32 (BitVec.ofNat 32 ba.toNat)]) ++ [.i32 (BitVec.ofNat 32 bb.toNat)]) l2
                (s0 ++ [.i32 (if WVal.s32 (BitVec.ofNat 32 ba.toNat) ≥
                    WVal.s32 (BitVec.ofInt 32 (-(2 ^ 31 : Int)) + BitVec.ofNat 32 bb.toNat)
                  then BitVec.ofNat 32 ba.toNat - BitVec.ofNat 32 bb.toNat
                  else BitVec.ofInt 32 (-(2 ^ 31 : Int)))]) := by
              simp only [tail, hm1, hm2, i32Lo]
              apply fe_localSet (by omega)
              apply fe_localTee (by simp [l1]; omega)
              apply fe_localGet (by rw [List.getElem?_set_ne (by omega)]; exact List.getElem?_set_self (by omega))
              apply fe_i32Sub; apply fe_i32Const
              apply fe_localGet (List.getElem?_set_self (by simp [l1]; omega))
              apply fe_i32Const
              apply fe_localGet (by rw [List.getElem?_set_ne (by omega)]; exact List.getElem?_set_self (by omega))
              apply fe_i32Add; apply fe_i32GeS; apply fe_select_i32_prop; exact fe_nil
            exact ⟨_, l2, by simp [l2, l1, hl'], fun j hj => by
              simp [l2, l1, List.getElem?_set_ne (show base + 1 ≠ j by omega),
                List.getElem?_set_ne (show base + 2 ≠ j by omega), hpr' j hj],
              hfe mod _ _ stAB hbd' hpc' rfl (by simpa [List.append_assoc] using hst')⟩)
      · simp only [hpos, ↓reduceIte] at hbd ⊢
        by_cases hneg : i32Lo < loB ∧ hiB ≤ 0
        · have hnegB : (decide (i32Lo < loB) && decide (hiB ≤ 0)) = true := by simp [hneg.1, hneg.2]
          simp only [hnegB, ↓reduceIte] at hbd ⊢
          have hsat := satSub_i32_neg_rhs ba bb (by unfold i32Lo at hneg; omega) (by omega)
          rw [show (evalBinop .i32 .sub ba bb).1 = satSub .i32 ba bb from rfl]
          simp only [wasmValOfTy, ← hsat]
          let tail : List AuditInstr :=
            [.localSet ((base + 2) % 4294967296), .localTee ((base + 1) % 4294967296),
             .localGet ((base + 2) % 4294967296), .i32Sub,
             .i32Const (BitVec.ofInt 32 i32Hi), .localGet ((base + 1) % 4294967296),
             .i32Const (BitVec.ofInt 32 i32Hi), .localGet ((base + 2) % 4294967296), .i32Add, .i32LeS, .select]
          exact runAB_tail_helper mod st pre post codeA codeB tail base .i32
            (.i32 (BitVec.ofNat 32 ba.toNat)) (.i32 (BitVec.ofNat 32 bb.toNat)) _ s0
            hpre hbalA hbalB hbd hpc hstack hrunA hrunB
            (fun stAB _ hbd' hpc' hl' hpr' hst' => by
              let l1 := stAB.locals.set (base + 2) (.i32 (BitVec.ofNat 32 bb.toNat))
              let l2 := l1.set (base + 1) (.i32 (BitVec.ofNat 32 ba.toNat))
              have hfe : FlatExec tail stAB.locals
                  ((s0 ++ [.i32 (BitVec.ofNat 32 ba.toNat)]) ++ [.i32 (BitVec.ofNat 32 bb.toNat)]) l2
                  (s0 ++ [.i32 (if WVal.s32 (BitVec.ofNat 32 ba.toNat) ≤
                      WVal.s32 (BitVec.ofInt 32 (2 ^ 31 - 1) + BitVec.ofNat 32 bb.toNat)
                    then BitVec.ofNat 32 ba.toNat - BitVec.ofNat 32 bb.toNat
                    else BitVec.ofInt 32 (2 ^ 31 - 1))]) := by
                simp only [tail, hm1, hm2, i32Hi]
                apply fe_localSet (by omega)
                apply fe_localTee (by simp [l1]; omega)
                apply fe_localGet (by rw [List.getElem?_set_ne (by omega)]; exact List.getElem?_set_self (by omega))
                apply fe_i32Sub; apply fe_i32Const
                apply fe_localGet (List.getElem?_set_self (by simp [l1]; omega))
                apply fe_i32Const
                apply fe_localGet (by rw [List.getElem?_set_ne (by omega)]; exact List.getElem?_set_self (by omega))
                apply fe_i32Add; apply fe_i32LeS; apply fe_select_i32_prop; exact fe_nil
              exact ⟨_, l2, by simp [l2, l1, hl'], fun j hj => by
                simp [l2, l1, List.getElem?_set_ne (show base + 1 ≠ j by omega),
                  List.getElem?_set_ne (show base + 2 ≠ j by omega), hpr' j hj],
                hfe mod _ _ stAB hbd' hpc' rfl (by simpa [List.append_assoc] using hst')⟩)
        · have hnegB : (decide (i32Lo < loB) && decide (hiB ≤ 0)) = false := by
            by_cases ha1 : i32Lo < loB
            · have ha2 : ¬(hiB ≤ 0) := fun h => hneg ⟨ha1, h⟩; simp [ha1, ha2]
            · simp [ha1]
          simp only [hnegB, Bool.false_eq_true, ↓reduceIte] at hbd ⊢
          exact stepN_binopCode mod st pre post codeA codeB base .i32 .sub ba bb s0
            hpre hbalA hbalB rfl hckA hckB hblen hb32 hbd hpc hstack hrunA hrunB

private theorem stepN_narrow_cmp32
    (kind : FnKind) (slices : List SliceRef) (env : Env) (mem : Mem)
    (mod : AuditModule) (st : WState)
    (pre post codeA codeB : List AuditInstr) (base : Nat) (ty : Ty) (op : BinOp)
    (a b : CoreExpr) (ba bb : BitVec 128) (ca cb : CovMask) (s0 : List WVal)
    (hpre : PreOk pre) (hbalA : IsBalanced codeA) (hbalB : IsBalanced codeB)
    (hs : ty.isScalar = true) (hwlt : ty.scalarWidth < 32)
    (hop3 : (op == .eq || op == .ne || op == .lt || op == .gt || op == .le || op == .ge) = true)
    (hckA : checkTy (.scalar ba) ty = true) (hckB : checkTy (.scalar bb) ty = true)
    (hea : evalExpr kind slices env mem a = some (.scalar ba, ca))
    (heb : evalExpr kind slices env mem b = some (.scalar bb, cb))
    (hbody : mod.funcBodies.getD st.func [] = pre ++ (
      if op == .eq || op == .ne || !ty.isSigned then
        codeA ++ codeB ++ [cmp32InstrOf op]
      else
        shiftNarrowCmpArg ty a codeA ++ shiftNarrowCmpArg ty b codeB ++ [cmp32InstrOf op]) ++ post)
    (hpc : st.pc = pre.length) (hstack : st.stack = s0)
    (hrunA : ∀ (preA postA : List AuditInstr) (stA : WState),
      PreOk preA → mod.funcBodies.getD stA.func [] = preA ++ codeA ++ postA →
      stA.pc = preA.length → stA.locals = st.locals → stA.mem = st.mem → stA.stack = s0 →
      ∃ kA lA, lA.length = st.locals.length ∧ (∀ j < base, lA[j]? = st.locals[j]?) ∧
        stepN mod kA stA = some { stA with
          pc := preA.length + codeA.length, locals := lA, stack := s0 ++ [wasmValOfTy ty (.scalar ba)] })
    (hrunB : ∀ (preB postB : List AuditInstr) (stB : WState) (sB : List WVal),
      PreOk preB → mod.funcBodies.getD stB.func [] = preB ++ codeB ++ postB →
      stB.pc = preB.length → stB.locals.length = st.locals.length →
      (∀ j < base, stB.locals[j]? = st.locals[j]?) → stB.mem = st.mem → stB.stack = sB →
      ∃ kB lB, lB.length = st.locals.length ∧ (∀ j < base, lB[j]? = st.locals[j]?) ∧
        stepN mod kB stB = some { stB with
          pc := preB.length + codeB.length, locals := lB, stack := sB ++ [wasmValOfTy ty (.scalar bb)] }) :
    ∃ k locs', locs'.length = st.locals.length ∧ (∀ j < base, locs'[j]? = st.locals[j]?) ∧
      stepN mod k st = some { st with
        pc := pre.length + (if op == .eq || op == .ne || !ty.isSigned then
          codeA ++ codeB ++ [cmp32InstrOf op]
        else
          shiftNarrowCmpArg ty a codeA ++ shiftNarrowCmpArg ty b codeB ++ [cmp32InstrOf op]).length,
        locals := locs',
        stack := s0 ++ [wasmValOfTy ty (.scalar (evalBinop ty op ba bb).1)] } := by
  have hltA : ba.toNat < 2 ^ ty.scalarWidth := checkTy_scalar_lt hckA
  have hltB : bb.toNat < 2 ^ ty.scalarWidth := checkTy_scalar_lt hckB
  have hwv : ∀ x, wasmValOfTy ty (.scalar x) = .i32 (BitVec.ofNat 32 x.toNat) := fun x => by
    cases ty <;> first | exact Bool.noConfusion hs | exact absurd hwlt (by decide) | rfl
  have hltA32 : ba.toNat < 2 ^ 32 := Nat.lt_of_lt_of_le hltA (Nat.pow_le_pow_right (by decide) (by omega))
  have hltB32 : bb.toNat < 2 ^ 32 := Nat.lt_of_lt_of_le hltB (Nat.pow_le_pow_right (by decide) (by omega))
  have hbv_eq_iff : (BitVec.ofNat 32 ba.toNat = BitVec.ofNat 32 bb.toNat) ↔
      (Val.toIntOf ty ba = Val.toIntOf ty bb) := by
    have htoNat : (BitVec.ofNat 32 ba.toNat = BitVec.ofNat 32 bb.toNat) ↔ ba.toNat = bb.toNat := by
      constructor
      · intro heq; have h := congrArg BitVec.toNat heq
        simpa [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hltA32, Nat.mod_eq_of_lt hltB32] using h
      · intro h; rw [h]
    rw [htoNat]
    have hmA : (Val.maskToWidth ty.scalarWidth ba).toNat = ba.toNat := by
      unfold Val.maskToWidth; rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hltA, Nat.mod_eq_of_lt ba.isLt]
    have hmB : (Val.maskToWidth ty.scalarWidth bb).toNat = bb.toNat := by
      unfold Val.maskToWidth; rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hltB, Nat.mod_eq_of_lt bb.isLt]
    cases ty <;> first
      | exact Bool.noConfusion hs
      | exact absurd hwlt (by decide)
      | (unfold Val.toIntOf Val.toSigned Val.toUnsigned
         simp only [Ty.scalarWidth] at hmA hmB hltA hltB
         simp only [Ty.scalarWidth, Ty.isSigned, hmA, hmB,
           show (8 : Nat) ≠ 0 by decide, show (16 : Nat) ≠ 0 by decide,
           Bool.false_eq_true, ↓reduceIte] at hltA hltB ⊢
         constructor
         · intro h; rw [h]
         · intro h; (try split at h) <;> (try split at h) <;> omega)
  have runCmp32 : ∀ (cA cB : List AuditInstr) (vA vB : BitVec 32),
      IsBalanced cA → IsBalanced cB →
      mod.funcBodies.getD st.func [] = pre ++ (cA ++ cB ++ [cmp32InstrOf op]) ++ post →
      (∀ (preA postA : List AuditInstr) (stA : WState),
        PreOk preA → mod.funcBodies.getD stA.func [] = preA ++ cA ++ postA →
        stA.pc = preA.length → stA.locals = st.locals → stA.mem = st.mem → stA.stack = s0 →
        ∃ kA lA, lA.length = st.locals.length ∧ (∀ j < base, lA[j]? = st.locals[j]?) ∧
          stepN mod kA stA = some { stA with pc := preA.length + cA.length, locals := lA, stack := s0 ++ [.i32 vA] }) →
      (∀ (preB postB : List AuditInstr) (stB : WState) (sB : List WVal),
        PreOk preB → mod.funcBodies.getD stB.func [] = preB ++ cB ++ postB →
        stB.pc = preB.length → stB.locals.length = st.locals.length →
        (∀ j < base, stB.locals[j]? = st.locals[j]?) → stB.mem = st.mem → stB.stack = sB →
        ∃ kB lB, lB.length = st.locals.length ∧ (∀ j < base, lB[j]? = st.locals[j]?) ∧
          stepN mod kB stB = some { stB with pc := preB.length + cB.length, locals := lB, stack := sB ++ [.i32 vB] }) →
      (match op with
       | .eq => (vA = vB) ↔ (Val.toIntOf ty ba = Val.toIntOf ty bb)
       | .ne => (vA ≠ vB) ↔ (Val.toIntOf ty ba ≠ Val.toIntOf ty bb)
       | .lt => (WVal.s32 vA < WVal.s32 vB) ↔ (Val.toIntOf ty ba < Val.toIntOf ty bb)
       | .gt => (WVal.s32 vA > WVal.s32 vB) ↔ (Val.toIntOf ty ba > Val.toIntOf ty bb)
       | .le => (WVal.s32 vA ≤ WVal.s32 vB) ↔ (Val.toIntOf ty ba ≤ Val.toIntOf ty bb)
       | .ge => (WVal.s32 vA ≥ WVal.s32 vB) ↔ (Val.toIntOf ty ba ≥ Val.toIntOf ty bb)
       | _ => False) →
      ∃ k locs', locs'.length = st.locals.length ∧ (∀ j < base, locs'[j]? = st.locals[j]?) ∧
        stepN mod k st = some { st with
          pc := pre.length + (cA ++ cB ++ [cmp32InstrOf op]).length,
          locals := locs',
          stack := s0 ++ [wasmValOfTy ty (.scalar (evalBinop ty op ba bb).1)] } := by
    intro cA cB vA vB hbcA hbcB hbdC hrA hrB hiff
    have hres_bit : ∀ (P Q : Prop) [Decidable P] [Decidable Q], (P ↔ Q) →
        WVal.i32 (if P then 1 else 0) = wasmValOfTy ty (.scalar (if Q then 1 else 0)) := by
      intro P Q _ _ hpq
      rw [hwv]; congr 1
      by_cases hq : Q
      · have hp : P := hpq.mpr hq; simp [hp, hq]
      · have hp : ¬P := fun h => hq (hpq.mp h); simp [hp, hq]
    cases op <;> try (simp at hop3; done)
    · rw [show (evalBinop ty .eq ba bb).1 = (if Val.toIntOf ty ba = Val.toIntOf ty bb then 1 else 0) by simp [evalBinop]]
      rw [← hres_bit (vA = vB) _ hiff]
      exact runAB_tail_helper mod st pre post cA cB [.i32Eq] base ty (.i32 vA) (.i32 vB) _ s0
        hpre hbcA hbcB hbdC hpc hstack hrA hrB
        (fun stAB _ hbd' hpc' hl' hpr' hst' => ⟨1, stAB.locals, hl', hpr',
          (fe_i32Eq fe_nil) mod _ _ stAB hbd' hpc' rfl (by simpa [List.append_assoc] using hst')⟩)
    · rw [show (evalBinop ty .ne ba bb).1 = (if Val.toIntOf ty ba ≠ Val.toIntOf ty bb then 1 else 0) by simp [evalBinop]]
      rw [← hres_bit (vA ≠ vB) _ hiff]
      exact runAB_tail_helper mod st pre post cA cB [.i32Ne] base ty (.i32 vA) (.i32 vB) _ s0
        hpre hbcA hbcB hbdC hpc hstack hrA hrB
        (fun stAB _ hbd' hpc' hl' hpr' hst' => ⟨1, stAB.locals, hl', hpr',
          (fe_i32Ne fe_nil) mod _ _ stAB hbd' hpc' rfl (by simpa [List.append_assoc] using hst')⟩)
    · rw [show (evalBinop ty .lt ba bb).1 = (if Val.toIntOf ty ba < Val.toIntOf ty bb then 1 else 0) by simp [evalBinop]]
      rw [← hres_bit (WVal.s32 vA < WVal.s32 vB) _ hiff]
      exact runAB_tail_helper mod st pre post cA cB [.i32LtS] base ty (.i32 vA) (.i32 vB) _ s0
        hpre hbcA hbcB hbdC hpc hstack hrA hrB
        (fun stAB _ hbd' hpc' hl' hpr' hst' => ⟨1, stAB.locals, hl', hpr',
          (fe_i32LtS fe_nil) mod _ _ stAB hbd' hpc' rfl (by simpa [List.append_assoc] using hst')⟩)
    · rw [show (evalBinop ty .gt ba bb).1 = (if Val.toIntOf ty ba > Val.toIntOf ty bb then 1 else 0) by simp [evalBinop]]
      rw [← hres_bit (WVal.s32 vA > WVal.s32 vB) _ hiff]
      exact runAB_tail_helper mod st pre post cA cB [.i32GtS] base ty (.i32 vA) (.i32 vB) _ s0
        hpre hbcA hbcB hbdC hpc hstack hrA hrB
        (fun stAB _ hbd' hpc' hl' hpr' hst' => ⟨1, stAB.locals, hl', hpr',
          (fe_i32GtS fe_nil) mod _ _ stAB hbd' hpc' rfl (by simpa [List.append_assoc] using hst')⟩)
    · rw [show (evalBinop ty .le ba bb).1 = (if Val.toIntOf ty ba ≤ Val.toIntOf ty bb then 1 else 0) by simp [evalBinop]]
      rw [← hres_bit (WVal.s32 vA ≤ WVal.s32 vB) _ hiff]
      exact runAB_tail_helper mod st pre post cA cB [.i32LeS] base ty (.i32 vA) (.i32 vB) _ s0
        hpre hbcA hbcB hbdC hpc hstack hrA hrB
        (fun stAB _ hbd' hpc' hl' hpr' hst' => ⟨1, stAB.locals, hl', hpr',
          (fe_i32LeS fe_nil) mod _ _ stAB hbd' hpc' rfl (by simpa [List.append_assoc] using hst')⟩)
    · rw [show (evalBinop ty .ge ba bb).1 = (if Val.toIntOf ty ba ≥ Val.toIntOf ty bb then 1 else 0) by simp [evalBinop]]
      rw [← hres_bit (WVal.s32 vA ≥ WVal.s32 vB) _ hiff]
      exact runAB_tail_helper mod st pre post cA cB [.i32GeS] base ty (.i32 vA) (.i32 vB) _ s0
        hpre hbcA hbcB hbdC hpc hstack hrA hrB
        (fun stAB _ hbd' hpc' hl' hpr' hst' => ⟨1, stAB.locals, hl', hpr',
          (fe_i32GeS fe_nil) mod _ _ stAB hbd' hpc' rfl (by simpa [List.append_assoc] using hst')⟩)
  by_cases hraw : (op == .eq || op == .ne || !ty.isSigned) = true
  · simp only [hraw, ↓reduceIte] at hbody ⊢
    exact runCmp32 codeA codeB (BitVec.ofNat 32 ba.toNat) (BitVec.ofNat 32 bb.toNat)
      hbalA hbalB hbody
      (fun pA poA stA hpA hbA hpcA hlA hmA hsA => by simpa [hwv] using hrunA pA poA stA hpA hbA hpcA hlA hmA hsA)
      (fun pB poB stB sB hpB hbB hpcB hlB hprB hmB hsB => by simpa [hwv] using hrunB pB poB stB sB hpB hbB hpcB hlB hprB hmB hsB)
      (by
        cases op <;> try (simp at hop3; done)
        · exact hbv_eq_iff
        · exact not_congr hbv_eq_iff
        all_goals
          have huns : ty.isSigned = false := by simp at hraw; exact hraw
          rw [s32_narrow_unsigned ty ba hs hwlt huns hltA,
            s32_narrow_unsigned ty bb hs hwlt huns hltB])
  · have hrawF : (op == .eq || op == .ne || !ty.isSigned) = false := Bool.eq_false_iff.mpr hraw
    have hsig : ty.isSigned = true := by cases hsg : ty.isSigned <;> simp_all
    simp only [hrawF, Bool.false_eq_true, ↓reduceIte] at hbody ⊢
    have hsh_mod : (BitVec.ofNat 32 (32 - ty.scalarWidth)).toNat % 32 = 32 - ty.scalarWidth := by
      cases ty <;> first | exact Bool.noConfusion hs | exact absurd hwlt (by decide) | decide
    have hbalShift : ∀ (e : CoreExpr) (c : List AuditInstr), IsBalanced c → IsBalanced (shiftNarrowCmpArg ty e c) := by
      intro e c hbc
      have hsh2 : IsBalanced ([AuditInstr.i32Const (BitVec.ofNat 32 (32 - ty.scalarWidth)), AuditInstr.i32Shl] : List AuditInstr) :=
        IsBalanced.append (.flat (AuditInstr.i32Const (BitVec.ofNat 32 (32 - ty.scalarWidth))) trivial) (.flat AuditInstr.i32Shl trivial)
      unfold shiftNarrowCmpArg
      cases e with
      | lit _ _ =>
          dsimp only
          split
          · exact .flat _ trivial
          · exact IsBalanced.append hbc hsh2
      | _ => exact IsBalanced.append hbc hsh2
    have runShift : ∀ (e : CoreExpr) (c : List AuditInstr) (bx : BitVec 128) (cx : CovMask),
        evalExpr kind slices env mem e = some (.scalar bx, cx) →
        ∀ (preX postX : List AuditInstr) (stX : WState) (sX : List WVal),
          PreOk preX →
          mod.funcBodies.getD stX.func [] = preX ++ shiftNarrowCmpArg ty e c ++ postX →
          stX.pc = preX.length → stX.locals.length = st.locals.length →
          (∀ j < base, stX.locals[j]? = st.locals[j]?) → stX.mem = st.mem → stX.stack = sX →
          (mod.funcBodies.getD stX.func [] =
              preX ++ c ++ ([.i32Const (BitVec.ofNat 32 (32 - ty.scalarWidth)), .i32Shl] ++ postX) →
            ∃ k0 l0, l0.length = st.locals.length ∧ (∀ j < base, l0[j]? = st.locals[j]?) ∧
              stepN mod k0 stX = some { stX with pc := preX.length + c.length, locals := l0, stack := sX ++ [.i32 (BitVec.ofNat 32 bx.toNat)] }) →
          ∃ kX lX, lX.length = st.locals.length ∧ (∀ j < base, lX[j]? = st.locals[j]?) ∧
            stepN mod kX stX = some { stX with
              pc := preX.length + (shiftNarrowCmpArg ty e c).length,
              locals := lX,
              stack := sX ++ [.i32 (BitVec.ofNat 32 bx.toNat <<< (32 - ty.scalarWidth))] } := by
      intro e c bx cx hevX preX postX stX sX hpreX hbdX hpcX hlX hprX hmX hsX hrX
      have hfallback :
          mod.funcBodies.getD stX.func [] = preX ++ (c ++ ([AuditInstr.i32Const (BitVec.ofNat 32 (32 - ty.scalarWidth)), AuditInstr.i32Shl] : List AuditInstr)) ++ postX →
          ∃ kX lX, lX.length = st.locals.length ∧ (∀ j < base, lX[j]? = st.locals[j]?) ∧
            stepN mod kX stX = some { stX with
              pc := preX.length + (c ++ ([AuditInstr.i32Const (BitVec.ofNat 32 (32 - ty.scalarWidth)), AuditInstr.i32Shl] : List AuditInstr)).length,
              locals := lX,
              stack := sX ++ [.i32 (BitVec.ofNat 32 bx.toNat <<< (32 - ty.scalarWidth))] } := by
        intro hbdF
        obtain ⟨k0, l0, hl0_len, hl0_pres, hs0⟩ := hrX (by simpa [List.append_assoc] using hbdF)
        let st0 : WState := { stX with pc := preX.length + c.length, locals := l0, stack := sX ++ [.i32 (BitVec.ofNat 32 bx.toNat)] }
        have hfe := (fe_i32Const (fe_i32Shl fe_nil)) mod (preX ++ c) postX st0
          (by change mod.funcBodies.getD stX.func [] = _; simpa [List.append_assoc] using hbdF)
          (by simp [st0]) rfl rfl
        rw [hsh_mod] at hfe
        refine ⟨k0 + 2, l0, hl0_len, hl0_pres, ?_⟩
        have hpc_e : (preX ++ c).length + 2 = preX.length + (c ++ [AuditInstr.i32Const (BitVec.ofNat 32 (32 - ty.scalarWidth)), AuditInstr.i32Shl]).length := by
          simp [List.length_append]; omega
        rw [← hpc_e]; exact stepN_trans hs0 hfe
      unfold shiftNarrowCmpArg at hbdX ⊢
      cases e with
      | lit ty' v =>
          dsimp only at hbdX ⊢
          by_cases hty' : (ty' == ty) = true
          · simp only [hty', ↓reduceIte] at hbdX ⊢
            rcases beq_iff_eq.mp hty' with rfl
            have hw0 : ty'.scalarWidth ≠ 0 := by cases ty' <;> first | exact Bool.noConfusion hs | decide
            simp only [evalExpr, Val.ofTy, hw0, ↓reduceIte, Option.map_some,
              Option.some.injEq, Prod.mk.injEq, Val.scalar.injEq] at hevX
            have hbx_eq : bx = Val.maskToWidth ty'.scalarWidth v := hevX.1.symm
            subst hbx_eq
            exact ⟨1, stX.locals, hlX, hprX, (fe_i32Const fe_nil) mod preX postX stX hbdX hpcX rfl hsX⟩
          · simp only [hty', Bool.false_eq_true, ↓reduceIte] at hbdX ⊢
            exact hfallback hbdX
      | _ => exact hfallback hbdX
    have hscA := s32_shl_narrow_signed ty ba hs hwlt hsig hltA
    have hscB := s32_shl_narrow_signed ty bb hs hwlt hsig hltB
    have hscale_lt : ∀ (x y : Int),
        ((2 ^ (32 - ty.scalarWidth) : Int) * x < (2 ^ (32 - ty.scalarWidth) : Int) * y) ↔ x < y := by
      intro x y
      cases ty <;> first | exact Bool.noConfusion hs | exact Bool.noConfusion hsig | exact absurd hwlt (by decide) |
        (simp only [Ty.scalarWidth]; omega)
    have hscale_le : ∀ (x y : Int),
        ((2 ^ (32 - ty.scalarWidth) : Int) * x ≤ (2 ^ (32 - ty.scalarWidth) : Int) * y) ↔ x ≤ y := by
      intro x y
      cases ty <;> first | exact Bool.noConfusion hs | exact Bool.noConfusion hsig | exact absurd hwlt (by decide) |
        (simp only [Ty.scalarWidth]; omega)
    exact runCmp32 (shiftNarrowCmpArg ty a codeA) (shiftNarrowCmpArg ty b codeB)
      (BitVec.ofNat 32 ba.toNat <<< (32 - ty.scalarWidth))
      (BitVec.ofNat 32 bb.toNat <<< (32 - ty.scalarWidth))
      (hbalShift a codeA hbalA) (hbalShift b codeB hbalB) hbody
      (fun pA poA stA hpA hbA hpcA hlA hmA hsA =>
        runShift a codeA ba ca hea pA poA stA s0 hpA hbA hpcA (by rw [hlA]) (fun _ _ => by rw [hlA]) hmA hsA
          (fun hbd0 => by simpa [hwv] using hrunA pA _ stA hpA hbd0 hpcA hlA hmA hsA))
      (fun pB poB stB sB hpB hbB hpcB hlB hprB hmB hsB =>
        runShift b codeB bb cb heb pB poB stB sB hpB hbB hpcB hlB hprB hmB hsB
          (fun hbd0 => by simpa [hwv] using hrunB pB _ stB sB hpB hbd0 hpcB hlB hprB hmB hsB))
      (by
        cases op <;> try (simp at hop3; done)
        · simp at hrawF
        · simp at hrawF
        · rw [hscA, hscB]; exact hscale_lt _ _
        · rw [hscA, hscB]; exact hscale_lt _ _
        · rw [hscA, hscB]; exact hscale_le _ _
        · rw [hscA, hscB]; exact hscale_le _ _)

/-- Certified `stepN` proof for `compileBinopOpt`, covering:
    1. Overflow-free `i32` `.add`/`.sub`/`.mul` → single native opcode.
    2. One-sided `i32` `.add`/`.sub` (literal or proved half-line interval RHS).
    3. Narrow scalar comparisons (`w < 32`) → 32-bit comparisons.
    4. Exact fallback to `stepN_binopCode` otherwise. -/
theorem stepN_binopOpt (optI32 : Bool) (scope : Scope) (vb : VarBounds)
    (kind : FnKind) (slices : List SliceRef) (env : Env) (mem : Mem)
    (mod : AuditModule) (st : WState)
    (pre post codeA codeB : List AuditInstr) (base : Nat) (ty : Ty) (op : BinOp)
    (a b : CoreExpr) (ba bb : BitVec 128) (ca cb : CovMask) (s0 : List WVal)
    (hpre : PreOk pre) (hbalA : IsBalanced codeA) (hbalB : IsBalanced codeB)
    (hok : (ty.isScalar || (ty == .v128 && (op == .band || op == .bor || op == .bxor))) = true)
    (hckA : checkTy (.scalar ba) ty = true) (hckB : checkTy (.scalar bb) ty = true)
    (htyp : EnvTyped scope env) (hvb : optI32 = true → BoundsHold scope env vb)
    (hea : evalExpr kind slices env mem a = some (.scalar ba, ca))
    (heb : evalExpr kind slices env mem b = some (.scalar bb, cb))
    (hblen : base + 10 ≤ st.locals.length) (hb32 : base + 10 < 4294967296)
    (hbody : mod.funcBodies.getD st.func [] = pre ++ compileBinopOpt optI32 scope vb base ty op a b codeA codeB ++ post)
    (hpc : st.pc = pre.length) (hstack : st.stack = s0)
    (hrunA : ∀ (preA postA : List AuditInstr) (stA : WState),
      PreOk preA → mod.funcBodies.getD stA.func [] = preA ++ codeA ++ postA →
      stA.pc = preA.length → stA.locals = st.locals → stA.mem = st.mem → stA.stack = s0 →
      ∃ kA lA, lA.length = st.locals.length ∧ (∀ j < base, lA[j]? = st.locals[j]?) ∧
        stepN mod kA stA = some { stA with
          pc := preA.length + codeA.length, locals := lA, stack := s0 ++ [wasmValOfTy ty (.scalar ba)] })
    (hrunB : ∀ (preB postB : List AuditInstr) (stB : WState) (sB : List WVal),
      PreOk preB → mod.funcBodies.getD stB.func [] = preB ++ codeB ++ postB →
      stB.pc = preB.length → stB.locals.length = st.locals.length →
      (∀ j < base, stB.locals[j]? = st.locals[j]?) → stB.mem = st.mem → stB.stack = sB →
      ∃ kB lB, lB.length = st.locals.length ∧ (∀ j < base, lB[j]? = st.locals[j]?) ∧
        stepN mod kB stB = some { stB with
          pc := preB.length + codeB.length, locals := lB, stack := sB ++ [wasmValOfTy ty (.scalar bb)] }) :
    ∃ k locs', locs'.length = st.locals.length ∧ (∀ j < base, locs'[j]? = st.locals[j]?) ∧
      stepN mod k st = some { st with
        pc := pre.length + (compileBinopOpt optI32 scope vb base ty op a b codeA codeB).length,
        locals := locs',
        stack := s0 ++ [wasmValOfTy ty (.scalar (evalBinop ty op ba bb).1)] } := by
  have hm1 : (base + 1) % 4294967296 = base + 1 := Nat.mod_eq_of_lt (by omega)
  cases optI32 with
  | false =>
      unfold compileBinopOpt at hbody ⊢
      simp only [Bool.not_false, ↓reduceIte] at hbody ⊢
      exact stepN_binopCode mod st pre post codeA codeB base ty op ba bb s0
        hpre hbalA hbalB hok hckA hckB hblen hb32 hbody hpc hstack hrunA hrunB
  | true =>
      have hvb' : BoundsHold scope env vb := hvb rfl
      by_cases h1 : (ty == .i32 && binopFitsI32 scope vb op a b) = true
      · have hc := h1
        simp only [Bool.and_eq_true, beq_iff_eq] at hc
        obtain ⟨rfl, hfit⟩ := hc
        have hsound := binopFitsI32_sound scope kind slices env mem vb op a b ba bb ca cb
          htyp hvb' hfit hea heb
        unfold compileBinopOpt at hbody ⊢
        simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, h1] at hbody ⊢
        cases op with
        | add =>
            have hres : WVal.i32 (BitVec.ofNat 32 ba.toNat + BitVec.ofNat 32 bb.toNat) =
                wasmValOfTy .i32 (.scalar (evalBinop .i32 .add ba bb).1) := by
              simp only [evalBinop, wasmValOfTy]
              exact congrArg WVal.i32 (bv32_add_eq_satAdd_i32 ba bb hsound.1 hsound.2)
            rw [← hres]
            exact runAB_tail_helper mod st pre post codeA codeB [.i32Add] base .i32
              (.i32 (BitVec.ofNat 32 ba.toNat)) (.i32 (BitVec.ofNat 32 bb.toNat)) _ s0
              hpre hbalA hbalB hbody hpc hstack hrunA hrunB
              (fun stAB _ hbd hpc' hl' hpr' hst' => ⟨1, stAB.locals, hl', hpr',
                (fe_i32Add fe_nil) mod _ _ stAB hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩)
        | sub =>
            have hres : WVal.i32 (BitVec.ofNat 32 ba.toNat - BitVec.ofNat 32 bb.toNat) =
                wasmValOfTy .i32 (.scalar (evalBinop .i32 .sub ba bb).1) := by
              simp only [evalBinop, wasmValOfTy]
              exact congrArg WVal.i32 (bv32_sub_eq_satSub_i32 ba bb hsound.1 hsound.2)
            rw [← hres]
            exact runAB_tail_helper mod st pre post codeA codeB [.i32Sub] base .i32
              (.i32 (BitVec.ofNat 32 ba.toNat)) (.i32 (BitVec.ofNat 32 bb.toNat)) _ s0
              hpre hbalA hbalB hbody hpc hstack hrunA hrunB
              (fun stAB _ hbd hpc' hl' hpr' hst' => ⟨1, stAB.locals, hl', hpr',
                (fe_i32Sub fe_nil) mod _ _ stAB hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩)
        | mul =>
            have hres : WVal.i32 (BitVec.ofNat 32 ba.toNat * BitVec.ofNat 32 bb.toNat) =
                wasmValOfTy .i32 (.scalar (evalBinop .i32 .mul ba bb).1) := by
              simp only [evalBinop, wasmValOfTy]
              exact congrArg WVal.i32 (bv32_mul_eq_fixMul_i32 ba bb hsound.1 hsound.2)
            rw [← hres]
            exact runAB_tail_helper mod st pre post codeA codeB [.i32Mul] base .i32
              (.i32 (BitVec.ofNat 32 ba.toNat)) (.i32 (BitVec.ofNat 32 bb.toNat)) _ s0
              hpre hbalA hbalB hbody hpc hstack hrunA hrunB
              (fun stAB _ hbd hpc' hl' hpr' hst' => ⟨1, stAB.locals, hl', hpr',
                (fe_i32Mul fe_nil) mod _ _ stAB hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩)
        | _ => exact False.elim hsound
      · have h1f : (ty == .i32 && binopFitsI32 scope vb op a b) = false := Bool.eq_false_iff.mpr h1
        by_cases h2 : (ty == .i32 && (op == .add || op == .sub)) = true
        · have hc2 := h2
          simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at hc2
          obtain ⟨rfl, hop2⟩ := hc2
          unfold compileBinopOpt at hbody ⊢
          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, h1f, h2] at hbody ⊢
          have runLitTail : ∀ (tail : List AuditInstr) (res32 : BitVec 32),
              mod.funcBodies.getD st.func [] = pre ++ (codeA ++ tail) ++ post →
              WVal.i32 res32 = wasmValOfTy .i32 (.scalar (evalBinop .i32 op ba bb).1) →
              (∀ (l : List WVal), l.length = st.locals.length →
                ∃ l', l'.length = st.locals.length ∧ (∀ j < base, l'[j]? = l[j]?) ∧
                  FlatExec tail l (s0 ++ [.i32 (BitVec.ofNat 32 ba.toNat)]) l' (s0 ++ [.i32 res32])) →
              ∃ k locs', locs'.length = st.locals.length ∧ (∀ j < base, locs'[j]? = st.locals[j]?) ∧
                stepN mod k st = some { st with
                  pc := pre.length + (codeA ++ tail).length,
                  locals := locs',
                  stack := s0 ++ [wasmValOfTy .i32 (.scalar (evalBinop .i32 op ba bb).1)] } := by
            intro tail res32 hbd hres hfe
            obtain ⟨kA, lA, hlA_len, hlA_pres, hsA⟩ := hrunA pre (tail ++ post) st hpre
              (by simpa [List.append_assoc] using hbd) hpc rfl rfl hstack
            let stA : WState := { st with
              pc := pre.length + codeA.length, locals := lA,
              stack := s0 ++ [.i32 (BitVec.ofNat 32 ba.toNat)] }
            obtain ⟨lT, hlT_len, hlT_pres, hfeT⟩ := hfe lA hlA_len
            have hsT := hfeT mod (pre ++ codeA) post stA
              (by change mod.funcBodies.getD st.func [] = _; simpa [List.append_assoc] using hbd)
              (by simp [stA]) rfl rfl
            have htot := stepN_trans hsA hsT
            refine ⟨kA + tail.length, lT, hlT_len, fun j hj => (hlT_pres j hj).trans (hlA_pres j hj), ?_⟩
            have hpc_e : (pre ++ codeA).length + tail.length = pre.length + (codeA ++ tail).length := by
              simp [List.length_append]; omega
            rw [← hres, ← hpc_e]; exact htot
          rcases hop2 with rfl | rfl
          · cases b with
            | lit tyB cv =>
                cases tyB with
                | i32 =>
                    have hbb_eq := evalExpr_lit_i32_val kind slices env mem cv bb cb heb
                    subst hbb_eq
                    dsimp only at hbody ⊢
                    have hbvB : BitVec.ofNat 32 (Val.maskToWidth 32 cv).toNat =
                        BitVec.ofInt 32 (Val.toIntOf .i32 (Val.maskToWidth 32 cv)) :=
                      bv32_ofNat_eq_ofInt_i32 _
                    by_cases hc0 : (Val.toIntOf .i32 (Val.maskToWidth 32 cv) == 0) = true
                    · simp only [hc0, ↓reduceIte] at hbody ⊢
                      have hsat := satAdd_i32_zero_rhs ba (Val.maskToWidth 32 cv) (beq_iff_eq.mp hc0)
                      obtain ⟨kA, lA, hlA_len, hlA_pres, hsA⟩ := hrunA pre post st hpre hbody hpc rfl rfl hstack
                      exact ⟨kA, lA, hlA_len, hlA_pres, by simpa [evalBinop, wasmValOfTy, ← hsat] using hsA⟩
                    · simp only [hc0, Bool.false_eq_true, ↓reduceIte] at hbody ⊢
                      by_cases hcp : 0 < Val.toIntOf .i32 (Val.maskToWidth 32 cv)
                      · simp only [hcp, ↓reduceIte] at hbody ⊢
                        have hsat := satAdd_i32_pos_rhs ba (Val.maskToWidth 32 cv) (by omega)
                        dsimp only at hsat
                        have hsub_c : BitVec.ofInt 32 (2 ^ 31 - 1) - BitVec.ofInt 32 (Val.toIntOf .i32 (Val.maskToWidth 32 cv)) =
                            BitVec.ofInt 32 (i32Hi - Val.toIntOf .i32 (Val.maskToWidth 32 cv)) := by
                          unfold i32Hi; rw [BitVec.sub_eq_add_neg, ← BitVec.ofInt_neg, ← BitVec.ofInt_add]; rfl
                        rw [hbvB, hsub_c] at hsat
                        exact runLitTail _ _ hbody (by simp only [evalBinop, wasmValOfTy, ← hsat]; rfl) (fun l hl => by
                          let l1 := l.set (base + 1) (.i32 (BitVec.ofNat 32 ba.toNat))
                          refine ⟨l1, by simp [l1, hl], fun j hj => List.getElem?_set_ne (by omega), ?_⟩
                          simp only [hm1, i32Hi]
                          apply fe_localTee (by omega); apply fe_i32Const; apply fe_i32Add
                          apply fe_i32Const; apply fe_localGet (List.getElem?_set_self (by omega))
                          apply fe_i32Const; apply fe_i32LeS; apply fe_select_i32_prop; exact fe_nil)
                      · simp only [hcp, ↓reduceIte] at hbody ⊢
                        by_cases hcn : i32Lo < Val.toIntOf .i32 (Val.maskToWidth 32 cv)
                        · simp only [hcn, ↓reduceIte] at hbody ⊢
                          have hsat := satAdd_i32_neg_rhs ba (Val.maskToWidth 32 cv) (by unfold i32Lo at hcn; omega) (by omega)
                          dsimp only at hsat
                          have hsub_c : BitVec.ofInt 32 (-(2 ^ 31 : Int)) - BitVec.ofInt 32 (Val.toIntOf .i32 (Val.maskToWidth 32 cv)) =
                              BitVec.ofInt 32 (i32Lo - Val.toIntOf .i32 (Val.maskToWidth 32 cv)) := by
                            unfold i32Lo; rw [BitVec.sub_eq_add_neg, ← BitVec.ofInt_neg, ← BitVec.ofInt_add]; rfl
                          rw [hbvB, hsub_c] at hsat
                          exact runLitTail _ _ hbody (by simp only [evalBinop, wasmValOfTy, ← hsat]; rfl) (fun l hl => by
                            let l1 := l.set (base + 1) (.i32 (BitVec.ofNat 32 ba.toNat))
                            refine ⟨l1, by simp [l1, hl], fun j hj => List.getElem?_set_ne (by omega), ?_⟩
                            simp only [hm1, i32Lo]
                            apply fe_localTee (by omega); apply fe_i32Const; apply fe_i32Add
                            apply fe_i32Const; apply fe_localGet (List.getElem?_set_self (by omega))
                            apply fe_i32Const; apply fe_i32GeS; apply fe_select_i32_prop; exact fe_nil)
                        · simp only [hcn, ↓reduceIte] at hbody ⊢
                          exact stepN_binopCode mod st pre post codeA codeB base .i32 .add ba _ s0
                            hpre hbalA hbalB hok hckA hckB hblen hb32 hbody hpc hstack hrunA hrunB
                | _ =>
                    dsimp only at hbody ⊢
                    exact stepN_i32_sat_add_interval scope vb kind slices env mem mod st pre post codeA codeB base _ ba bb cb s0
                      hpre hbalA hbalB hckA hckB htyp hvb' heb hblen hb32 hbody hpc hstack hrunA hrunB
            | _ =>
                dsimp only at hbody ⊢
                exact stepN_i32_sat_add_interval scope vb kind slices env mem mod st pre post codeA codeB base _ ba bb cb s0
                  hpre hbalA hbalB hckA hckB htyp hvb' heb hblen hb32 hbody hpc hstack hrunA hrunB
          · cases b with
            | lit tyB cv =>
                cases tyB with
                | i32 =>
                    have hbb_eq := evalExpr_lit_i32_val kind slices env mem cv bb cb heb
                    subst hbb_eq
                    dsimp only at hbody ⊢
                    have hbvB : BitVec.ofNat 32 (Val.maskToWidth 32 cv).toNat =
                        BitVec.ofInt 32 (Val.toIntOf .i32 (Val.maskToWidth 32 cv)) :=
                      bv32_ofNat_eq_ofInt_i32 _
                    by_cases hc0 : (Val.toIntOf .i32 (Val.maskToWidth 32 cv) == 0) = true
                    · simp only [hc0, ↓reduceIte] at hbody ⊢
                      have hsat := satSub_i32_zero_rhs ba (Val.maskToWidth 32 cv) (beq_iff_eq.mp hc0)
                      obtain ⟨kA, lA, hlA_len, hlA_pres, hsA⟩ := hrunA pre post st hpre hbody hpc rfl rfl hstack
                      exact ⟨kA, lA, hlA_len, hlA_pres, by simpa [evalBinop, wasmValOfTy, ← hsat] using hsA⟩
                    · simp only [hc0, Bool.false_eq_true, ↓reduceIte] at hbody ⊢
                      by_cases hcp : 0 < Val.toIntOf .i32 (Val.maskToWidth 32 cv)
                      · simp only [hcp, ↓reduceIte] at hbody ⊢
                        have hsat := satSub_i32_pos_rhs ba (Val.maskToWidth 32 cv) (by omega)
                        dsimp only at hsat
                        have hadd_c : BitVec.ofInt 32 (-(2 ^ 31 : Int)) + BitVec.ofInt 32 (Val.toIntOf .i32 (Val.maskToWidth 32 cv)) =
                            BitVec.ofInt 32 (i32Lo + Val.toIntOf .i32 (Val.maskToWidth 32 cv)) := by
                          unfold i32Lo; exact (BitVec.ofInt_add _ _).symm
                        rw [hbvB, hadd_c] at hsat
                        exact runLitTail _ _ hbody (by simp only [evalBinop, wasmValOfTy, ← hsat]; rfl) (fun l hl => by
                          let l1 := l.set (base + 1) (.i32 (BitVec.ofNat 32 ba.toNat))
                          refine ⟨l1, by simp [l1, hl], fun j hj => List.getElem?_set_ne (by omega), ?_⟩
                          simp only [hm1, i32Lo]
                          apply fe_localTee (by omega); apply fe_i32Const; apply fe_i32Sub
                          apply fe_i32Const; apply fe_localGet (List.getElem?_set_self (by omega))
                          apply fe_i32Const; apply fe_i32GeS; apply fe_select_i32_prop; exact fe_nil)
                      · simp only [hcp, ↓reduceIte] at hbody ⊢
                        by_cases hcn : i32Lo < Val.toIntOf .i32 (Val.maskToWidth 32 cv)
                        · simp only [hcn, ↓reduceIte] at hbody ⊢
                          have hsat := satSub_i32_neg_rhs ba (Val.maskToWidth 32 cv) (by unfold i32Lo at hcn; omega) (by omega)
                          dsimp only at hsat
                          have hadd_c : BitVec.ofInt 32 (2 ^ 31 - 1) + BitVec.ofInt 32 (Val.toIntOf .i32 (Val.maskToWidth 32 cv)) =
                              BitVec.ofInt 32 (i32Hi + Val.toIntOf .i32 (Val.maskToWidth 32 cv)) := by
                            unfold i32Hi; exact (BitVec.ofInt_add _ _).symm
                          rw [hbvB, hadd_c] at hsat
                          exact runLitTail _ _ hbody (by simp only [evalBinop, wasmValOfTy, ← hsat]; rfl) (fun l hl => by
                            let l1 := l.set (base + 1) (.i32 (BitVec.ofNat 32 ba.toNat))
                            refine ⟨l1, by simp [l1, hl], fun j hj => List.getElem?_set_ne (by omega), ?_⟩
                            simp only [hm1, i32Hi]
                            apply fe_localTee (by omega); apply fe_i32Const; apply fe_i32Sub
                            apply fe_i32Const; apply fe_localGet (List.getElem?_set_self (by omega))
                            apply fe_i32Const; apply fe_i32LeS; apply fe_select_i32_prop; exact fe_nil)
                        · simp only [hcn, ↓reduceIte] at hbody ⊢
                          exact stepN_binopCode mod st pre post codeA codeB base .i32 .sub ba _ s0
                            hpre hbalA hbalB hok hckA hckB hblen hb32 hbody hpc hstack hrunA hrunB
                | _ =>
                    dsimp only at hbody ⊢
                    exact stepN_i32_sat_sub_interval scope vb kind slices env mem mod st pre post codeA codeB base _ ba bb cb s0
                      hpre hbalA hbalB hckA hckB htyp hvb' heb hblen hb32 hbody hpc hstack hrunA hrunB
            | _ =>
                dsimp only at hbody ⊢
                exact stepN_i32_sat_sub_interval scope vb kind slices env mem mod st pre post codeA codeB base _ ba bb cb s0
                  hpre hbalA hbalB hckA hckB htyp hvb' heb hblen hb32 hbody hpc hstack hrunA hrunB
        · have h2f : (ty == .i32 && (op == .add || op == .sub)) = false := Bool.eq_false_iff.mpr h2
          by_cases h3 : (ty.isScalar && decide (ty.scalarWidth < 32) &&
              (op == .eq || op == .ne || op == .lt || op == .gt || op == .le || op == .ge)) = true
          · have hc3 := h3
            simp only [Bool.and_eq_true, decide_eq_true_eq] at hc3
            obtain ⟨⟨hs, hwlt⟩, hop3⟩ := hc3
            unfold compileBinopOpt at hbody ⊢
            simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, h1f, h2f, h3] at hbody ⊢
            exact stepN_narrow_cmp32 kind slices env mem mod st pre post codeA codeB base ty op a b ba bb ca cb s0
              hpre hbalA hbalB hs hwlt hop3 hckA hckB hea heb hbody hpc hstack hrunA hrunB
          · have h3f : (ty.isScalar && decide (ty.scalarWidth < 32) &&
                (op == .eq || op == .ne || op == .lt || op == .gt || op == .le || op == .ge)) = false :=
              Bool.eq_false_iff.mpr h3
            unfold compileBinopOpt at hbody ⊢
            simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, h1f, h2f, h3f] at hbody ⊢
            exact stepN_binopCode mod st pre post codeA codeB base ty op ba bb s0
              hpre hbalA hbalB hok hckA hckB hblen hb32 hbody hpc hstack hrunA hrunB

/-- Compositional `stepN` proof for `compileUnopCode base ty op codeA`
    (all 3 unary ops × all 10 scalar types). -/
theorem stepN_unopCode (mod : AuditModule) (st : WState)
    (pre post codeA : List AuditInstr) (base : Nat) (ty : Ty) (op : UnOp)
    (ba : BitVec 128) (s0 : List WVal)
    (hpre : PreOk pre) (hbalA : IsBalanced codeA)
    (hs : ty.isScalar = true) (hckA : checkTy (.scalar ba) ty = true)
    (hblen : base + 10 ≤ st.locals.length) (hb32 : base + 10 < 4294967296)
    (hbody : mod.funcBodies.getD st.func [] = pre ++ compileUnopCode base ty op codeA ++ post)
    (hpc : st.pc = pre.length) (hstack : st.stack = s0)
    (hrunA : ∀ (preA postA : List AuditInstr) (stA : WState) (sA : List WVal),
      PreOk preA → mod.funcBodies.getD stA.func [] = preA ++ codeA ++ postA →
      stA.pc = preA.length → stA.locals.length = st.locals.length →
      (∀ j < base, stA.locals[j]? = st.locals[j]?) → stA.mem = st.mem → stA.stack = sA →
      ∃ kA lA, lA.length = st.locals.length ∧ (∀ j < base, lA[j]? = st.locals[j]?) ∧
        stepN mod kA stA = some { stA with
          pc := preA.length + codeA.length, locals := lA, stack := sA ++ [wasmValOfTy ty (.scalar ba)] }) :
    ∃ k locs', locs'.length = st.locals.length ∧ (∀ j < base, locs'[j]? = st.locals[j]?) ∧
      stepN mod k st = some { st with
        pc := pre.length + (compileUnopCode base ty op codeA).length,
        locals := locs',
        stack := s0 ++ [wasmValOfTy ty (.scalar (evalUnop ty op ba).1)] } := by
  have hw0 : ty.scalarWidth ≠ 0 := by cases ty <;> first | exact Bool.noConfusion hs | decide
  have hck0 : checkTy (.scalar 0) ty = true := checkTy_of_lt_width hw0 (Nat.pow_pos (by decide))
  have hxor_sub : ∀ (w : Nat) (x : Nat), x < 2 ^ w → x ^^^ (2 ^ w - 1) = 2 ^ w - 1 - x := fun w x hx => by
    have h1 : (~~~(BitVec.ofNat w x)).toNat = 2 ^ w - 1 - (BitVec.ofNat w x).toNat := BitVec.toNat_not
    have h2 : (BitVec.ofNat w x ^^^ BitVec.allOnes w) = ~~~(BitVec.ofNat w x) := by
      apply BitVec.eq_of_getLsbD_eq; intro i; simp
    have h3 := congrArg BitVec.toNat h2
    rw [BitVec.toNat_xor, BitVec.toNat_allOnes, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hx] at h3
    rw [h3, h1, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hx]
  cases op
  case neg =>
    have hsh : compileUnopCode base ty .neg codeA =
        compileBinopCode base ty .sub [if ty = .i64 then .i64Const 0 else .i32Const 0] codeA := by
      cases ty <;> first | exact Bool.noConfusion hs | rfl
    rw [hsh] at hbody ⊢
    have hbal0 : IsBalanced [if ty = .i64 then AuditInstr.i64Const 0 else AuditInstr.i32Const 0] := by
      split <;> exact .flat _ trivial
    have hres := stepN_binopCode mod st pre post
      [if ty = .i64 then .i64Const 0 else .i32Const 0] codeA
      base ty .sub 0 ba s0 hpre hbal0 hbalA (by simp [hs]) hck0 hckA
      hblen hb32 hbody hpc hstack
      (fun pre0 post0 st0 _ hbd0 hpc0 hl0 _ hst0 => by
        refine ⟨1, st.locals, rfl, fun _ _ => rfl, ?_⟩
        by_cases h64 : ty = .i64
        · subst h64; simp only [↓reduceIte, wasmValOfTy] at hbd0 ⊢
          exact (fe_i64Const fe_nil) mod pre0 post0 st0 hbd0 hpc0 hl0 hst0
        · simp only [h64, ↓reduceIte] at hbd0 ⊢
          have hwv : wasmValOfTy ty (.scalar 0) = .i32 0 := by
            cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl h64 | rfl
          rw [hwv]; exact (fe_i32Const fe_nil) mod pre0 post0 st0 hbd0 hpc0 hl0 hst0)
      hrunA
    simpa [evalUnop, evalBinop] using hres
  case bnot =>
    by_cases h64 : ty = .i64
    · subst h64
      have hltA : ba.toNat < 2 ^ 64 := by simpa [Ty.scalarWidth] using checkTy_scalar_lt hckA
      obtain ⟨kA, lA, hlA_len, hlA_pres, hsA⟩ := hrunA pre ([.i64Const (BitVec.allOnes 64), .i64Xor] ++ post)
        st s0 hpre (by simpa [compileUnopCode, List.append_assoc] using hbody) hpc rfl (fun _ _ => rfl) rfl hstack
      let stA : WState := { st with
        pc := pre.length + codeA.length, locals := lA,
        stack := s0 ++ [.i64 (BitVec.ofNat 64 ba.toNat)] }
      have hsT := (fe_i64Const (fe_i64Xor fe_nil)) mod (pre ++ codeA) post stA
        (by change mod.funcBodies.getD st.func [] = _; simpa [compileUnopCode, List.append_assoc] using hbody)
        (by simp [stA]) rfl rfl
      have htot := stepN_trans hsA hsT
      have hval : (BitVec.ofNat 64 ba.toNat ^^^ BitVec.allOnes 64) =
          BitVec.ofNat 64 (Val.maskToWidth 64 (~~~ba)).toNat := by
        apply BitVec.eq_of_toNat_eq
        rw [BitVec.toNat_xor, BitVec.toNat_allOnes, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hltA,
          hxor_sub 64 ba.toNat hltA]
        simp only [Val.maskToWidth, BitVec.toNat_ofNat, BitVec.toNat_not,
          Nat.mod_eq_of_lt (Nat.lt_trans (Nat.mod_lt _ (by decide : 0 < 2 ^ 64)) (by decide : 2 ^ 64 < 2 ^ 128)),
          Nat.mod_mod]
        have h128 : (2 ^ 128 - 1 - ba.toNat) % 2 ^ 64 = 2 ^ 64 - 1 - ba.toNat := by
          have : 2 ^ 128 - 1 - ba.toNat = (2 ^ 64 - 1) * 2 ^ 64 + (2 ^ 64 - 1 - ba.toNat) := by omega
          rw [this, Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt (by omega)]
        rw [h128]
      refine ⟨kA + 2, lA, hlA_len, hlA_pres, ?_⟩
      simp only [compileUnopCode, evalUnop, Ty.scalarWidth, wasmValOfTy, ← hval]
      have hpc_e : (pre ++ codeA).length + 2 =
          pre.length + (codeA ++ [AuditInstr.i64Const (BitVec.allOnes 64), AuditInstr.i64Xor]).length := by
        simp [List.length_append]; omega
      rw [← hpc_e]; simpa [stA] using htot
    · have hw32 : ty.scalarWidth ≤ 32 := by cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl h64 | decide
      have hltA : ba.toNat < 2 ^ ty.scalarWidth := checkTy_scalar_lt hckA
      have hltA32 : ba.toNat < 2 ^ 32 := Nat.lt_of_lt_of_le hltA (Nat.pow_le_pow_right (by decide) hw32)
      have hwv : ∀ x, wasmValOfTy ty (.scalar x) = .i32 (BitVec.ofNat 32 x.toNat) := fun x => by
        cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl h64 | rfl
      have hsh : compileUnopCode base ty .bnot codeA =
          codeA ++ [.i32Const (BitVec.ofNat 32 (2 ^ ty.scalarWidth - 1)), .i32Xor] := by
        cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl h64 |
          simp [compileUnopCode, Ty.isScalar, Ty.scalarWidth]
      rw [hsh] at hbody ⊢
      obtain ⟨kA, lA, hlA_len, hlA_pres, hsA⟩ := hrunA pre _ st s0 hpre
        (by simpa [List.append_assoc] using hbody) hpc rfl (fun _ _ => rfl) rfl hstack
      let stA : WState := { st with
        pc := pre.length + codeA.length, locals := lA,
        stack := s0 ++ [.i32 (BitVec.ofNat 32 ba.toNat)] }
      have hsA' : stepN mod kA st = some stA := by simpa [stA, hwv] using hsA
      have hsT := (fe_i32Const (fe_i32Xor fe_nil)) mod (pre ++ codeA) post stA
        (by change mod.funcBodies.getD st.func [] = _; simpa [List.append_assoc] using hbody)
        (by simp [stA]) rfl rfl
      have htot := stepN_trans hsA' hsT
      have hval : (BitVec.ofNat 32 ba.toNat ^^^ BitVec.ofNat 32 (2 ^ ty.scalarWidth - 1)) =
          BitVec.ofNat 32 (Val.maskToWidth ty.scalarWidth (~~~ba)).toNat := by
        apply BitVec.eq_of_toNat_eq
        have hmask_lt : 2 ^ ty.scalarWidth - 1 < 2 ^ 32 := by
          have := Nat.pow_le_pow_right (by decide : 0 < 2) hw32; omega
        simp only [Val.maskToWidth, BitVec.toNat_xor, BitVec.toNat_ofNat, BitVec.toNat_not,
          Nat.mod_eq_of_lt hltA32, Nat.mod_eq_of_lt hmask_lt]
        rw [hxor_sub ty.scalarWidth ba.toNat hltA]
        have h128 : (2 ^ 128 - 1 - ba.toNat) % 2 ^ ty.scalarWidth = 2 ^ ty.scalarWidth - 1 - ba.toNat := by
          have hdiv : 2 ^ ty.scalarWidth ∣ 2 ^ 128 := Nat.pow_dvd_pow 2 (by omega)
          obtain ⟨q, hq⟩ := hdiv
          have hq1 : 1 ≤ q := by cases q with | zero => simp at hq | succ _ => omega
          have heq : 2 ^ 128 - 1 - ba.toNat = (q - 1) * 2 ^ ty.scalarWidth + (2 ^ ty.scalarWidth - 1 - ba.toNat) := by
            have : q * 2 ^ ty.scalarWidth = (q - 1) * 2 ^ ty.scalarWidth + 2 ^ ty.scalarWidth := by
              rw [← Nat.add_one_mul]; congr 1; omega
            rw [Nat.mul_comm] at hq; omega
          rw [heq, Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt (by omega)]
        rw [h128,
          Nat.mod_eq_of_lt (Nat.lt_of_lt_of_le (by omega : 2 ^ ty.scalarWidth - 1 - ba.toNat < 2 ^ ty.scalarWidth)
            (Nat.pow_le_pow_right (by decide) (by omega))),
          Nat.mod_eq_of_lt (Nat.lt_of_lt_of_le (by omega : 2 ^ ty.scalarWidth - 1 - ba.toNat < 2 ^ ty.scalarWidth)
            (Nat.pow_le_pow_right (by decide) hw32))]
      refine ⟨kA + 2, lA, hlA_len, hlA_pres, ?_⟩
      rw [evalUnop, hwv, ← hval]
      have hpc_e : (pre ++ codeA).length + 2 =
          pre.length + (codeA ++ [AuditInstr.i32Const (BitVec.ofNat 32 (2 ^ ty.scalarWidth - 1)), AuditInstr.i32Xor]).length := by
        simp [List.length_append]; omega
      rw [← hpc_e]; simpa [stA] using htot
  case lnot =>
    by_cases h64 : ty = .i64
    · subst h64
      have hltA : ba.toNat < 2 ^ 64 := by simpa [Ty.scalarWidth] using checkTy_scalar_lt hckA
      obtain ⟨kA, lA, hlA_len, hlA_pres, hsA⟩ := hrunA pre ([.i64Eqz, .i64ExtendI32S] ++ post)
        st s0 hpre (by simpa [compileUnopCode, List.append_assoc] using hbody) hpc rfl (fun _ _ => rfl) rfl hstack
      let stA : WState := { st with
        pc := pre.length + codeA.length, locals := lA,
        stack := s0 ++ [.i64 (BitVec.ofNat 64 ba.toNat)] }
      have hsT := (fe_i64Eqz (fe_i64ExtendI32S fe_nil)) mod (pre ++ codeA) post stA
        (by change mod.funcBodies.getD st.func [] = _; simpa [compileUnopCode, List.append_assoc] using hbody)
        (by simp [stA]) rfl rfl
      have htot := stepN_trans hsA hsT
      have hmask_ba : Val.maskToWidth 64 ba = ba := by
        apply BitVec.eq_of_toNat_eq; unfold Val.maskToWidth
        rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hltA, Nat.mod_eq_of_lt ba.isLt]
      have hiff : BitVec.ofNat 64 ba.toNat = 0 ↔ ba = 0 := by
        constructor
        · intro h; apply BitVec.eq_of_toNat_eq
          have h1 := congrArg BitVec.toNat h; rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hltA] at h1; simpa using h1
        · intro h; subst h; decide
      have hval : BitVec.ofInt 64 (WVal.s32 (if BitVec.ofNat 64 ba.toNat = 0 then 1 else 0)) =
          BitVec.ofNat 64 (if Val.maskToWidth Ty.i64.scalarWidth ba = 0 then (1 : BitVec 128) else 0).toNat := by
        simp only [Ty.scalarWidth, hmask_ba, hiff]
        by_cases h0 : ba = 0 <;> simp only [h0, ↓reduceIte] <;> decide
      refine ⟨kA + 2, lA, hlA_len, hlA_pres, ?_⟩
      have hpc_e : (pre ++ codeA).length + 2 =
          pre.length + (codeA ++ [AuditInstr.i64Eqz, AuditInstr.i64ExtendI32S]).length := by
        simp [List.length_append]; omega
      simp only [compileUnopCode, evalUnop, wasmValOfTy]
      rw [← hval, ← hpc_e]
      exact htot
    · have hw32 : ty.scalarWidth ≤ 32 := by cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl h64 | decide
      have hltA : ba.toNat < 2 ^ ty.scalarWidth := checkTy_scalar_lt hckA
      have hltA32 : ba.toNat < 2 ^ 32 := Nat.lt_of_lt_of_le hltA (Nat.pow_le_pow_right (by decide) hw32)
      have hwv : ∀ x, wasmValOfTy ty (.scalar x) = .i32 (BitVec.ofNat 32 x.toNat) := fun x => by
        cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl h64 | rfl
      have hsh : compileUnopCode base ty .lnot codeA = codeA ++ maskI32Instrs ty ++ [.i32Eqz] := by
        cases ty <;> first | exact Bool.noConfusion hs | exact absurd rfl h64 |
          simp [compileUnopCode, Ty.isScalar, Ty.scalarWidth, List.append_assoc]
      rw [hsh] at hbody ⊢
      obtain ⟨kA, lA, hlA_len, hlA_pres, hsA⟩ := hrunA pre _ st s0 hpre
        (by simpa [List.append_assoc] using hbody) hpc rfl (fun _ _ => rfl) rfl hstack
      let stA : WState := { st with
        pc := pre.length + codeA.length, locals := lA,
        stack := s0 ++ [.i32 (BitVec.ofNat 32 ba.toNat)] }
      have hsA' : stepN mod kA st = some stA := by simpa [stA, hwv] using hsA
      have hfe_t : FlatExec (maskI32Instrs ty ++ [.i32Eqz]) lA (s0 ++ [.i32 (BitVec.ofNat 32 ba.toNat)]) lA
          (s0 ++ [.i32 (if BitVec.ofNat 32 ((BitVec.ofNat 32 ba.toNat).toNat % 2 ^ ty.scalarWidth) = 0 then 1 else 0)]) :=
        fe_append (flatExec_maskI32 ty lA s0 (BitVec.ofNat 32 ba.toNat) hs hw32) (fe_i32Eqz fe_nil)
      have hsT := hfe_t mod (pre ++ codeA) post stA
        (by change mod.funcBodies.getD st.func [] = _; simpa [List.append_assoc] using hbody)
        (by simp [stA]) rfl rfl
      have htot := stepN_trans hsA' hsT
      have hmask_ba : Val.maskToWidth ty.scalarWidth ba = ba := by
        apply BitVec.eq_of_toNat_eq; unfold Val.maskToWidth
        rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hltA, Nat.mod_eq_of_lt ba.isLt]
      have hiff : BitVec.ofNat 32 ((BitVec.ofNat 32 ba.toNat).toNat % 2 ^ ty.scalarWidth) = 0 ↔ ba = 0 := by
        rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hltA32, Nat.mod_eq_of_lt hltA]
        constructor
        · intro h; apply BitVec.eq_of_toNat_eq
          have h1 := congrArg BitVec.toNat h; rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hltA32] at h1; simpa using h1
        · intro h; subst h; decide
      have hval : WVal.i32 (if BitVec.ofNat 32 ((BitVec.ofNat 32 ba.toNat).toNat % 2 ^ ty.scalarWidth) = 0 then 1 else 0) =
          wasmValOfTy ty (.scalar (evalUnop ty .lnot ba).1) := by
        rw [evalUnop, hmask_ba, hwv]; simp only [hiff]
        by_cases h0 : ba = 0 <;> simp only [h0, ↓reduceIte] <;> rfl
      refine ⟨kA + (maskI32Instrs ty ++ [AuditInstr.i32Eqz]).length, lA, hlA_len, hlA_pres, ?_⟩
      rw [← hval]
      have hpc_e : (pre ++ codeA).length + (maskI32Instrs ty ++ [AuditInstr.i32Eqz]).length =
          pre.length + (codeA ++ maskI32Instrs ty ++ [AuditInstr.i32Eqz]).length := by
        simp [List.length_append]; omega
      rw [← hpc_e]; exact htot

/-! ## 6. Certified `stepN` for `laneE` (all 23 `v128` ops), `castE`, and `evalExpr` -/

private theorem fe_v128Splat8 {is l s l' s'} {v : BitVec 32}
    (h : FlatExec is l (s ++ [.v128 (BitVec.ofNat 128
      ((List.range 16).foldl (fun acc i => acc + (v.toNat % 256) * 2 ^ (8 * i)) 0))]) l' s') :
    FlatExec (.v128Splat8 :: is) l (s ++ [.i32 v]) l' s' :=
  fe_step (fun mod st hpc hl hs => by unfold wasmStep; simp only [hpc, hl, hs, popN_1]) h

private theorem fe_v128Splat16 {is l s l' s'} {v : BitVec 32}
    (h : FlatExec is l (s ++ [.v128 (BitVec.ofNat 128
      ((List.range 8).foldl (fun acc i => acc + (v.toNat % 65536) * 2 ^ (16 * i)) 0))]) l' s') :
    FlatExec (.v128Splat16 :: is) l (s ++ [.i32 v]) l' s' :=
  fe_step (fun mod st hpc hl hs => by unfold wasmStep; simp only [hpc, hl, hs, popN_1]) h

private theorem fe_v128Swizzle {is l s l' s'} {a ix : BitVec 128}
    (h : FlatExec is l (s ++ [.v128 (BitVec.ofNat 128
      ((List.range 16).foldl (fun acc i =>
        let k := (ix.toNat / 2 ^ (8 * i)) % 256
        acc + (if k < 16 then (a.toNat / 2 ^ (8 * k)) % 256 else 0) * 2 ^ (8 * i)) 0))]) l' s') :
    FlatExec (.v128Swizzle :: is) l (s ++ [.v128 a] ++ [.v128 ix]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, List.append_assoc, List.singleton_append, popN_2]) h

private theorem fe_v128Dot16 {is l s l' s'} {a b : BitVec 128}
    (h : FlatExec is l (s ++ [.v128 (packLanes 32 4 (fun j =>
      (((sLane 16 a (2 * j) * sLane 16 b (2 * j) +
        sLane 16 a (2 * j + 1) * sLane 16 b (2 * j + 1)) % 4294967296).toNat)))]) l' s') :
    FlatExec (.v128Dot16 :: is) l (s ++ [.v128 a] ++ [.v128 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, v128BinLanes, List.append_assoc, List.singleton_append, popN_2]) h

private theorem fe_v128AddSat8s {is l s l' s'} {a b : BitVec 128}
    (h : FlatExec is l (s ++ [.v128 (packLanes 8 16 (fun i =>
      ((max (-128 : Int) (min (127 : Int) (sLane 8 a i + sLane 8 b i))) % 256).toNat))]) l' s') :
    FlatExec (.v128AddSat8s :: is) l (s ++ [.v128 a] ++ [.v128 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, v128BinLanes, List.append_assoc, List.singleton_append, popN_2]) h

private theorem fe_v128SubSat8s {is l s l' s'} {a b : BitVec 128}
    (h : FlatExec is l (s ++ [.v128 (packLanes 8 16 (fun i =>
      ((max (-128 : Int) (min (127 : Int) (sLane 8 a i - sLane 8 b i))) % 256).toNat))]) l' s') :
    FlatExec (.v128SubSat8s :: is) l (s ++ [.v128 a] ++ [.v128 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, v128BinLanes, List.append_assoc, List.singleton_append, popN_2]) h

private theorem fe_v128AddSat8u {is l s l' s'} {a b : BitVec 128}
    (h : FlatExec is l (s ++ [.v128 (packLanes 8 16 (fun i =>
      min 255 (laneU 8 a i + laneU 8 b i)))]) l' s') :
    FlatExec (.v128AddSat8u :: is) l (s ++ [.v128 a] ++ [.v128 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, v128BinLanes, List.append_assoc, List.singleton_append, popN_2]) h

private theorem fe_v128SubSat8u {is l s l' s'} {a b : BitVec 128}
    (h : FlatExec is l (s ++ [.v128 (packLanes 8 16 (fun i =>
      laneU 8 a i - laneU 8 b i))]) l' s') :
    FlatExec (.v128SubSat8u :: is) l (s ++ [.v128 a] ++ [.v128 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, v128BinLanes, List.append_assoc, List.singleton_append, popN_2]) h

private theorem fe_v128AddSat16s {is l s l' s'} {a b : BitVec 128}
    (h : FlatExec is l (s ++ [.v128 (packLanes 16 8 (fun i =>
      ((max (-32768 : Int) (min (32767 : Int) (sLane 16 a i + sLane 16 b i))) % 65536).toNat))]) l' s') :
    FlatExec (.v128AddSat16s :: is) l (s ++ [.v128 a] ++ [.v128 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, v128BinLanes, List.append_assoc, List.singleton_append, popN_2]) h

private theorem fe_v128SubSat16s {is l s l' s'} {a b : BitVec 128}
    (h : FlatExec is l (s ++ [.v128 (packLanes 16 8 (fun i =>
      ((max (-32768 : Int) (min (32767 : Int) (sLane 16 a i - sLane 16 b i))) % 65536).toNat))]) l' s') :
    FlatExec (.v128SubSat16s :: is) l (s ++ [.v128 a] ++ [.v128 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, v128BinLanes, List.append_assoc, List.singleton_append, popN_2]) h

private theorem fe_v128AddSat16u {is l s l' s'} {a b : BitVec 128}
    (h : FlatExec is l (s ++ [.v128 (packLanes 16 8 (fun i =>
      min 65535 (laneU 16 a i + laneU 16 b i)))]) l' s') :
    FlatExec (.v128AddSat16u :: is) l (s ++ [.v128 a] ++ [.v128 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, v128BinLanes, List.append_assoc, List.singleton_append, popN_2]) h

private theorem fe_v128SubSat16u {is l s l' s'} {a b : BitVec 128}
    (h : FlatExec is l (s ++ [.v128 (packLanes 16 8 (fun i =>
      laneU 16 a i - laneU 16 b i))]) l' s') :
    FlatExec (.v128SubSat16u :: is) l (s ++ [.v128 a] ++ [.v128 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, v128BinLanes, List.append_assoc, List.singleton_append, popN_2]) h

private theorem packBytes128_bytesOf128 (a : BitVec 128) :
    packBytes128 (bytesOf128 a) = a := by
  have h := replace8_spec a 0 (by decide) (BitVec.ofNat 32 (a.toNat % 256))
  -- Direct proof via `decodeLE_encodeLE`!
  unfold packBytes128 bytesOf128
  rw [decodeLE_encodeLE]
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_ofNat, show (256 ^ 16 : Nat) = 2 ^ 128 by decide, Nat.mod_eq_of_lt a.isLt, Nat.mod_eq_of_lt a.isLt]

private theorem packLanes16_lanes16Of128 (a : BitVec 128) :
    packLanes16 (lanes16Of128 a) = a := by
  have h0 := replace16_spec a 0 (by decide) (BitVec.ofNat 32 (a.toNat % 65536))
  have hset0 : (lanes16Of128 a).set 0 ((BitVec.ofNat 32 (a.toNat % 65536)).toNat % 65536) = lanes16Of128 a := by
    have hval : (BitVec.ofNat 32 (a.toNat % 65536)).toNat % 65536 = a.toNat % 65536 := by
      rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (Nat.lt_trans (Nat.mod_lt _ (by decide : 0 < 65536)) (by decide : 65536 < 2 ^ 32)), Nat.mod_mod]
    rw [hval]
    apply List.ext_getElem
    · simp
    · intro i h1 h2
      by_cases hi0 : i = 0
      · subst hi0; simp [lanes16Of128]
      · simp [List.getElem_set_ne (Ne.symm hi0)]
  rw [hset0] at h0
  rw [← h0]
  apply BitVec.eq_of_toNat_eq
  have hval : (BitVec.ofNat 32 (a.toNat % 65536)).toNat % 65536 = a.toNat % 65536 := by
    rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (Nat.lt_trans (Nat.mod_lt _ (by decide : 0 < 65536)) (by decide : 65536 < 2 ^ 32)), Nat.mod_mod]
  rw [hval, BitVec.toNat_ofNat]
  simp only [Nat.mul_zero, Nat.pow_zero, Nat.mod_one, Nat.zero_add, Nat.mul_one]
  have hdm := Nat.div_add_mod a.toNat 65536
  have heq : a.toNat / 2 ^ 16 * 2 ^ 16 + a.toNat % 65536 = a.toNat := by
    rw [show (2 ^ 16 : Nat) = 65536 by decide, Nat.mul_comm]; exact hdm
  rw [heq, Nat.mod_eq_of_lt a.isLt]

/-- Compositional `stepN` proof for `compileLaneCode` covering ALL 23 `v128` `LaneOp`s! -/
theorem stepN_laneCode (mod : AuditModule) (st : WState)
    (pre post codeA codeB : List AuditInstr) (base : Nat) (op : LaneOp)
    (tyA tyB : Ty) (ba bb : BitVec 128) (s0 : List WVal)
    (hpre : PreOk pre) (hbalA : IsBalanced codeA) (hbalB : IsBalanced codeB)
    (hsvA : isScalarOrVecTy tyA = true) (hsvB : isScalarOrVecTy tyB = true)
    (hckA : checkTy (.scalar ba) tyA = true) (hckB : checkTy (.scalar bb) tyB = true)
    (htyOk : match op with
      | .satAdd8 | .satSub8 | .satUAdd8 | .satUSub8
      | .satAdd16 | .satSub16 | .satUAdd16 | .satUSub16
      | .swizzle | .dotI16 => tyA = .v128 ∧ tyB = .v128
      | .shl8 | .shr8 | .shrS8 | .shl16 | .shr16 | .shrS16
      | .insert8 _ | .insert16 _ | .popcnt8 | .extract8 _ | .extract16 _ => tyA = .v128
      | .splat8 | .splat16 => True)
    (hblen : base + 10 ≤ st.locals.length) (hb32 : base + 10 < 4294967296)
    (hbody : mod.funcBodies.getD st.func [] =
      pre ++ compileLaneCode base op codeA codeB (some tyA) (some tyB) ++ post)
    (hpc : st.pc = pre.length) (hstack : st.stack = s0)
    (hrunA : ∀ (preA postA : List AuditInstr) (stA : WState),
      PreOk preA → mod.funcBodies.getD stA.func [] = preA ++ codeA ++ postA →
      stA.pc = preA.length → stA.locals = st.locals → stA.mem = st.mem → stA.stack = s0 →
      ∃ kA lA, lA.length = st.locals.length ∧ (∀ j < base, lA[j]? = st.locals[j]?) ∧
        stepN mod kA stA = some { stA with
          pc := preA.length + codeA.length, locals := lA, stack := s0 ++ [wasmValOfTy tyA (.scalar ba)] })
    (hrunB : ∀ (preB postB : List AuditInstr) (stB : WState) (sB : List WVal),
      PreOk preB → mod.funcBodies.getD stB.func [] = preB ++ codeB ++ postB →
      stB.pc = preB.length → stB.locals.length = st.locals.length →
      (∀ j < base, stB.locals[j]? = st.locals[j]?) → stB.mem = st.mem → stB.stack = sB →
      ∃ kB lB, lB.length = st.locals.length ∧ (∀ j < base, lB[j]? = st.locals[j]?) ∧
        stepN mod kB stB = some { stB with
          pc := preB.length + codeB.length, locals := lB, stack := sB ++ [wasmValOfTy tyB (.scalar bb)] }) :
    let resTy : Ty := match op with | .extract8 _ => .i8 | .extract16 _ => .i16 | _ => .v128
    ∃ k locs', locs'.length = st.locals.length ∧ (∀ j < base, locs'[j]? = st.locals[j]?) ∧
      stepN mod k st = some { st with
        pc := pre.length + (compileLaneCode base op codeA codeB (some tyA) (some tyB)).length,
        locals := locs',
        stack := s0 ++ [wasmValOfTy resTy (.scalar (evalLane op ba bb).1)] } := by
  intro resTy
  have hbv32_mod8 : (BitVec.ofNat 32 bb.toNat).toNat % 8 = bb.toNat % 8 := by
    rw [BitVec.toNat_ofNat, show (2 ^ 32 : Nat) = 8 * 2 ^ 29 by decide, Nat.mod_mul_right_mod]
  have hbv32_mod16 : (BitVec.ofNat 32 bb.toNat).toNat % 16 = bb.toNat % 16 := by
    rw [BitVec.toNat_ofNat, show (2 ^ 32 : Nat) = 16 * 2 ^ 28 by decide, Nat.mod_mul_right_mod]
  have hbv32_mod256 : (BitVec.ofNat 32 bb.toNat).toNat % 256 = bb.toNat % 256 := by
    rw [BitVec.toNat_ofNat, show (2 ^ 32 : Nat) = 256 * 2 ^ 24 by decide, Nat.mod_mul_right_mod]
  have hbv32_mod65536 : (BitVec.ofNat 32 bb.toNat).toNat % 65536 = bb.toNat % 65536 := by
    rw [BitVec.toNat_ofNat, show (2 ^ 32 : Nat) = 65536 * 2 ^ 16 by decide, Nat.mod_mul_right_mod]
  -- Helper for binary `v128 × v128 → v128` single-opcode lane ops
  have runBin128 : ∀ (instr : AuditInstr) (res : BitVec 128),
      tyA = .v128 → tyB = .v128 →
      compileLaneCode base op codeA codeB (some tyA) (some tyB) = codeA ++ codeB ++ [instr] →
      (∀ l, FlatExec [instr] l ((s0 ++ [.v128 ba]) ++ [.v128 bb]) l (s0 ++ [.v128 res])) →
      res = (evalLane op ba bb).1 →
      resTy = .v128 →
      ∃ k locs', locs'.length = st.locals.length ∧ (∀ j < base, locs'[j]? = st.locals[j]?) ∧
        stepN mod k st = some { st with
          pc := pre.length + (compileLaneCode base op codeA codeB (some tyA) (some tyB)).length,
          locals := locs',
          stack := s0 ++ [wasmValOfTy resTy (.scalar (evalLane op ba bb).1)] } := by
    intro instr res hA hB hsh hfe hres hrt
    subst hA hB; rw [hsh] at hbody ⊢; rw [hrt]; simp only [wasmValOfTy, ← hres]
    exact runAB_tail_helper mod st pre post codeA codeB [instr] base .v128
      (.v128 ba) (.v128 bb) (.v128 res) s0 hpre hbalA hbalB hbody hpc hstack hrunA hrunB
      (fun stAB _ hbd hpc' hl' hpr' hst' => ⟨1, stAB.locals, hl', hpr',
        hfe stAB.locals mod _ _ stAB hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩)
  -- Helper for `codeA ++ codeB ++ idxToI32 (some tyB) ++ tail` (shifts & inserts)
  have runV128Idx : ∀ (tail : List AuditInstr) (res : BitVec 128),
      tyA = .v128 →
      compileLaneCode base op codeA codeB (some tyA) (some tyB) =
        codeA ++ codeB ++ (idxToI32 (some tyB) ++ tail) →
      (∀ l, l.length = st.locals.length → (∀ j < base, l[j]? = st.locals[j]?) →
        ∃ l', l'.length = st.locals.length ∧ (∀ j < base, l'[j]? = st.locals[j]?) ∧
          FlatExec tail l ((s0 ++ [.v128 ba]) ++ [.i32 (BitVec.ofNat 32 bb.toNat)]) l' (s0 ++ [.v128 res])) →
      res = (evalLane op ba bb).1 →
      resTy = .v128 →
      ∃ k locs', locs'.length = st.locals.length ∧ (∀ j < base, locs'[j]? = st.locals[j]?) ∧
        stepN mod k st = some { st with
          pc := pre.length + (compileLaneCode base op codeA codeB (some tyA) (some tyB)).length,
          locals := locs',
          stack := s0 ++ [wasmValOfTy resTy (.scalar (evalLane op ba bb).1)] } := by
    intro tail res hA hsh hfe hres hrt
    subst hA; rw [hsh] at hbody ⊢; rw [hrt]; simp only [wasmValOfTy, ← hres]
    exact runAB_tail_helper mod st pre post codeA codeB (idxToI32 (some tyB) ++ tail) base .v128
      (.v128 ba) (wasmValOfTy tyB (.scalar bb)) (.v128 res) s0 hpre hbalA hbalB hbody hpc hstack hrunA hrunB
      (fun stAB _ hbd hpc' hl' hpr' hst' => by
        obtain ⟨l', hl'l, hl'p, hfeT⟩ := hfe stAB.locals hl' hpr'
        have hfeAll := fe_append (flatExec_idxToI32 tyB bb stAB.locals (s0 ++ [.v128 ba]) hsvB hckB) hfeT
        exact ⟨_, l', hl'l, hl'p,
          hfeAll mod _ _ stAB hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩)
  cases op
  case satAdd8 => exact runBin128 .v128AddSat8s _ htyOk.1 htyOk.2 rfl (fun _ => fe_v128AddSat8s fe_nil) (evalLane_satAdd8_eq ba bb).symm rfl
  case satSub8 => exact runBin128 .v128SubSat8s _ htyOk.1 htyOk.2 rfl (fun _ => fe_v128SubSat8s fe_nil) (evalLane_satSub8_eq ba bb).symm rfl
  case satUAdd8 => exact runBin128 .v128AddSat8u _ htyOk.1 htyOk.2 rfl (fun _ => fe_v128AddSat8u fe_nil) (evalLane_satUAdd8_eq ba bb).symm rfl
  case satUSub8 => exact runBin128 .v128SubSat8u _ htyOk.1 htyOk.2 rfl (fun _ => fe_v128SubSat8u fe_nil) (evalLane_satUSub8_eq ba bb).symm rfl
  case satAdd16 => exact runBin128 .v128AddSat16s _ htyOk.1 htyOk.2 rfl (fun _ => fe_v128AddSat16s fe_nil) (evalLane_satAdd16_eq ba bb).symm rfl
  case satSub16 => exact runBin128 .v128SubSat16s _ htyOk.1 htyOk.2 rfl (fun _ => fe_v128SubSat16s fe_nil) (evalLane_satSub16_eq ba bb).symm rfl
  case satUAdd16 => exact runBin128 .v128AddSat16u _ htyOk.1 htyOk.2 rfl (fun _ => fe_v128AddSat16u fe_nil) (evalLane_satUAdd16_eq ba bb).symm rfl
  case satUSub16 => exact runBin128 .v128SubSat16u _ htyOk.1 htyOk.2 rfl (fun _ => fe_v128SubSat16u fe_nil) (evalLane_satUSub16_eq ba bb).symm rfl
  case swizzle => exact runBin128 .v128Swizzle _ htyOk.1 htyOk.2 rfl (fun _ => fe_v128Swizzle fe_nil) (evalLane_swizzle_eq ba bb).symm rfl
  case dotI16 => exact runBin128 .v128Dot16 _ htyOk.1 htyOk.2 rfl (fun _ => fe_v128Dot16 fe_nil) (evalLane_dotI16_eq ba bb).symm rfl
  case splat8 =>
    obtain ⟨kA, lA, hlA_len, hlA_pres, hsA⟩ := hrunA pre (idxToI32 (some tyA) ++ [.v128Splat8] ++ post) st hpre
      (by simpa [compileLaneCode, List.append_assoc] using hbody) hpc rfl rfl hstack
    let stA : WState := { st with
      pc := pre.length + codeA.length, locals := lA, stack := s0 ++ [wasmValOfTy tyA (.scalar ba)] }
    have hfe := fe_append (flatExec_idxToI32 tyA ba lA s0 hsvA hckA) (fe_v128Splat8 fe_nil)
    have hsT := hfe mod (pre ++ codeA) post stA
      (by change mod.funcBodies.getD st.func [] = _; simpa [compileLaneCode, List.append_assoc] using hbody)
      (by simp [stA]) rfl rfl
    have htot := stepN_trans hsA hsT
    have hsp8 : (evalLane .splat8 ba bb).1 =
        (evalLane .splat8 (BitVec.ofNat 128 (BitVec.ofNat 32 ba.toNat).toNat) 0).1 := by
      simp only [evalLane, bytesOf128, encodeLE_getD_eq 16 _ 0 (by decide), Nat.mul_zero, Nat.pow_zero, Nat.div_one,
        BitVec.toNat_ofNat, show (2 ^ 128 : Nat) = 256 * 2 ^ 120 by decide,
        show (2 ^ 32 : Nat) = 256 * 2 ^ 24 by decide, Nat.mod_mul_right_mod]
    have heq : (evalLane .splat8 ba bb).1 =
        BitVec.ofNat 128 ((List.range 16).foldl (fun acc i => acc + ((BitVec.ofNat 32 ba.toNat).toNat % 256) * 2 ^ (8 * i)) 0) :=
      hsp8.trans (evalLane_splat8_eq (BitVec.ofNat 32 ba.toNat))
    refine ⟨kA + (idxToI32 (some tyA) ++ [AuditInstr.v128Splat8]).length, lA, hlA_len, hlA_pres, ?_⟩
    have hpc_e : (pre ++ codeA).length + (idxToI32 (some tyA) ++ [AuditInstr.v128Splat8]).length =
        pre.length + (compileLaneCode base .splat8 codeA codeB (some tyA) (some tyB)).length := by
      simp [compileLaneCode, List.length_append]; omega
    simp only [resTy, wasmValOfTy, heq, ← hpc_e]
    exact htot
  case splat16 =>
    obtain ⟨kA, lA, hlA_len, hlA_pres, hsA⟩ := hrunA pre (idxToI32 (some tyA) ++ [.v128Splat16] ++ post) st hpre
      (by simpa [compileLaneCode, List.append_assoc] using hbody) hpc rfl rfl hstack
    let stA : WState := { st with
      pc := pre.length + codeA.length, locals := lA, stack := s0 ++ [wasmValOfTy tyA (.scalar ba)] }
    have hfe := fe_append (flatExec_idxToI32 tyA ba lA s0 hsvA hckA) (fe_v128Splat16 fe_nil)
    have hsT := hfe mod (pre ++ codeA) post stA
      (by change mod.funcBodies.getD st.func [] = _; simpa [compileLaneCode, List.append_assoc] using hbody)
      (by simp [stA]) rfl rfl
    have htot := stepN_trans hsA hsT
    have hsp16 : (evalLane .splat16 ba bb).1 =
        (evalLane .splat16 (BitVec.ofNat 128 (BitVec.ofNat 32 ba.toNat).toNat) 0).1 := by
      simp only [evalLane, lanes16Of128_eq_range, List.getD_eq_getElem?_getD,
        List.getElem?_map, List.getElem?_range (by decide : 0 < 8), Option.map_some, Option.getD_some,
        laneU, Nat.mul_zero, Nat.pow_zero, Nat.div_one,
        BitVec.toNat_ofNat, show (2 ^ 128 : Nat) = 2 ^ 16 * 2 ^ 112 by decide,
        show (2 ^ 32 : Nat) = 2 ^ 16 * 2 ^ 16 by decide, Nat.mod_mul_right_mod]
    have heq : (evalLane .splat16 ba bb).1 =
        BitVec.ofNat 128 ((List.range 8).foldl (fun acc i => acc + ((BitVec.ofNat 32 ba.toNat).toNat % 65536) * 2 ^ (16 * i)) 0) :=
      hsp16.trans (evalLane_splat16_eq (BitVec.ofNat 32 ba.toNat))
    refine ⟨kA + (idxToI32 (some tyA) ++ [AuditInstr.v128Splat16]).length, lA, hlA_len, hlA_pres, ?_⟩
    have hpc_e : (pre ++ codeA).length + (idxToI32 (some tyA) ++ [AuditInstr.v128Splat16]).length =
        pre.length + (compileLaneCode base .splat16 codeA codeB (some tyA) (some tyB)).length := by
      simp [compileLaneCode, List.length_append]; omega
    simp only [resTy, wasmValOfTy, heq, ← hpc_e]
    exact htot
  case extract8 i =>
    subst htyOk
    by_cases hi : i < 16
    · obtain ⟨kA, lA, hlA_len, hlA_pres, hsA⟩ := hrunA pre ([.v128Extract8u i] ++ post) st hpre
        (by simpa [compileLaneCode, hi, List.append_assoc] using hbody) hpc rfl rfl hstack
      let stA : WState := { st with
        pc := pre.length + codeA.length, locals := lA, stack := s0 ++ [.v128 ba] }
      have hsT := (fe_v128Extract8u fe_nil) mod (pre ++ codeA) post stA
        (by change mod.funcBodies.getD st.func [] = _; simpa [compileLaneCode, hi, List.append_assoc] using hbody)
        (by simp [stA]) rfl rfl
      have htot := stepN_trans hsA hsT
      have heq : BitVec.ofNat 32 ((ba.toNat / 2 ^ (8 * i)) % 256) =
          BitVec.ofNat 32 (evalLane (.extract8 i) ba bb).1.toNat := by
        simpa [evalLane] using (evalLane_extract8_eq ba i hi).symm
      refine ⟨kA + 1, lA, hlA_len, hlA_pres, ?_⟩
      have hpc_e : (pre ++ codeA).length + 1 =
          pre.length + (compileLaneCode base (.extract8 i) codeA codeB (some .v128) (some tyB)).length := by
        simp [compileLaneCode, hi, List.length_append]; omega
      simp only [resTy, wasmValOfTy, ← heq, ← hpc_e]
      exact htot
    · obtain ⟨kA, lA, hlA_len, hlA_pres, hsA⟩ := hrunA pre ([.drop_, .i32Const 0] ++ post) st hpre
        (by simpa [compileLaneCode, hi, List.append_assoc] using hbody) hpc rfl rfl hstack
      let stA : WState := { st with
        pc := pre.length + codeA.length, locals := lA, stack := s0 ++ [.v128 ba] }
      have hsT := (fe_drop (fe_i32Const fe_nil)) mod (pre ++ codeA) post stA
        (by change mod.funcBodies.getD st.func [] = _; simpa [compileLaneCode, hi, List.append_assoc] using hbody)
        (by simp [stA]) rfl rfl
      have htot := stepN_trans hsA hsT
      have hgd : (bytesOf128 ba).getD i 0 = 0 := by
        rw [List.getD_eq_getElem?_getD, List.getElem?_eq_none (by simp [bytesOf128, encodeLE_length]; omega)]; rfl
      refine ⟨kA + 2, lA, hlA_len, hlA_pres, ?_⟩
      have hpc_e : (pre ++ codeA).length + 2 =
          pre.length + (compileLaneCode base (.extract8 i) codeA codeB (some .v128) (some tyB)).length := by
        simp [compileLaneCode, hi, List.length_append]; omega
      simp only [resTy, wasmValOfTy, evalLane, hgd, ← hpc_e]
      exact htot
  case extract16 i =>
    subst htyOk
    by_cases hi : i < 8
    · obtain ⟨kA, lA, hlA_len, hlA_pres, hsA⟩ := hrunA pre ([.v128Extract16u i] ++ post) st hpre
        (by simpa [compileLaneCode, hi, List.append_assoc] using hbody) hpc rfl rfl hstack
      let stA : WState := { st with
        pc := pre.length + codeA.length, locals := lA, stack := s0 ++ [.v128 ba] }
      have hsT := (fe_v128Extract16u fe_nil) mod (pre ++ codeA) post stA
        (by change mod.funcBodies.getD st.func [] = _; simpa [compileLaneCode, hi, List.append_assoc] using hbody)
        (by simp [stA]) rfl rfl
      have htot := stepN_trans hsA hsT
      have heq : BitVec.ofNat 32 ((ba.toNat / 2 ^ (16 * i)) % 65536) =
          BitVec.ofNat 32 (evalLane (.extract16 i) ba bb).1.toNat := by
        simpa [evalLane] using (evalLane_extract16_eq ba i hi).symm
      refine ⟨kA + 1, lA, hlA_len, hlA_pres, ?_⟩
      have hpc_e : (pre ++ codeA).length + 1 =
          pre.length + (compileLaneCode base (.extract16 i) codeA codeB (some .v128) (some tyB)).length := by
        simp [compileLaneCode, hi, List.length_append]; omega
      simp only [resTy, wasmValOfTy, ← heq, ← hpc_e]
      exact htot
    · obtain ⟨kA, lA, hlA_len, hlA_pres, hsA⟩ := hrunA pre ([.drop_, .i32Const 0] ++ post) st hpre
        (by simpa [compileLaneCode, hi, List.append_assoc] using hbody) hpc rfl rfl hstack
      let stA : WState := { st with
        pc := pre.length + codeA.length, locals := lA, stack := s0 ++ [.v128 ba] }
      have hsT := (fe_drop (fe_i32Const fe_nil)) mod (pre ++ codeA) post stA
        (by change mod.funcBodies.getD st.func [] = _; simpa [compileLaneCode, hi, List.append_assoc] using hbody)
        (by simp [stA]) rfl rfl
      have htot := stepN_trans hsA hsT
      have hgd : (lanes16Of128 ba).getD i 0 = 0 := by
        rw [List.getD_eq_getElem?_getD, List.getElem?_eq_none (by simp [lanes16Of128]; omega)]; rfl
      refine ⟨kA + 2, lA, hlA_len, hlA_pres, ?_⟩
      have hpc_e : (pre ++ codeA).length + 2 =
          pre.length + (compileLaneCode base (.extract16 i) codeA codeB (some .v128) (some tyB)).length := by
        simp [compileLaneCode, hi, List.length_append]; omega
      simp only [resTy, wasmValOfTy, evalLane, hgd, ← hpc_e]
      exact htot
  case insert8 i =>
    by_cases hi : i < 16
    · apply runV128Idx [.v128Replace8 i] _ htyOk (by simp [compileLaneCode, hi, List.append_assoc])
      · intro l hll hlp
        exact ⟨l, hll, hlp, fe_v128Replace8 fe_nil⟩
      · exact (replace8_spec ba i hi (BitVec.ofNat 32 bb.toNat)).trans (by simp only [evalLane, hbv32_mod256])
      · rfl
    · subst htyOk
      have hsh : compileLaneCode base (.insert8 i) codeA codeB (some .v128) (some tyB) =
          codeA ++ codeB ++ [.drop_] := by simp [compileLaneCode, hi]
      rw [hsh] at hbody ⊢
      have hres : WVal.v128 ba = wasmValOfTy resTy (.scalar (evalLane (.insert8 i) ba bb).1) := by
        simp only [resTy, wasmValOfTy, evalLane]
        rw [List.set_eq_of_length_le (by simp [bytesOf128, encodeLE_length]; omega), packBytes128_bytesOf128]
      rw [← hres]
      exact runAB_tail_helper mod st pre post codeA codeB [.drop_] base .v128
        (.v128 ba) (wasmValOfTy tyB (.scalar bb)) (.v128 ba) s0 hpre hbalA hbalB hbody hpc hstack hrunA hrunB
        (fun stAB _ hbd hpc' hl' hpr' hst' => ⟨1, stAB.locals, hl', hpr',
          (fe_drop fe_nil) mod _ _ stAB hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩)
  case insert16 i =>
    by_cases hi : i < 8
    · apply runV128Idx [.v128Replace16 i] _ htyOk (by simp [compileLaneCode, hi, List.append_assoc])
      · intro l hll hlp
        exact ⟨l, hll, hlp, fe_v128Replace16 fe_nil⟩
      · exact (replace16_spec ba i hi (BitVec.ofNat 32 bb.toNat)).trans (by simp only [evalLane, hbv32_mod65536])
      · rfl
    · subst htyOk
      have hsh : compileLaneCode base (.insert16 i) codeA codeB (some .v128) (some tyB) =
          codeA ++ codeB ++ [.drop_] := by simp [compileLaneCode, hi]
      rw [hsh] at hbody ⊢
      have hres : WVal.v128 ba = wasmValOfTy resTy (.scalar (evalLane (.insert16 i) ba bb).1) := by
        simp only [resTy, wasmValOfTy, evalLane]
        rw [List.set_eq_of_length_le (by simp [lanes16Of128]; omega), packLanes16_lanes16Of128]
      rw [← hres]
      exact runAB_tail_helper mod st pre post codeA codeB [.drop_] base .v128
        (.v128 ba) (wasmValOfTy tyB (.scalar bb)) (.v128 ba) s0 hpre hbalA hbalB hbody hpc hstack hrunA hrunB
        (fun stAB _ hbd hpc' hl' hpr' hst' => ⟨1, stAB.locals, hl', hpr',
          (fe_drop fe_nil) mod _ _ stAB hbd hpc' rfl (by simpa [List.append_assoc] using hst')⟩)
  case popcnt8 =>
    subst htyOk
    let tail := ([AuditInstr.localSet ((base + 4) % 4294967296), AuditInstr.v128Const 0] ++
      (List.range 16).flatMap (fun i =>
        [AuditInstr.localGet ((base + 4) % 4294967296), AuditInstr.v128Extract8u i,
         AuditInstr.i32Popcnt, AuditInstr.v128Replace8 i]))
    obtain ⟨kA, lA, hlA_len, hlA_pres, hsA⟩ := hrunA pre (tail ++ post) st hpre
      (by simpa [compileLaneCode, tail, List.append_assoc] using hbody) hpc rfl rfl hstack
    let stA : WState := { st with
      pc := pre.length + codeA.length, locals := lA, stack := s0 ++ [.v128 ba] }
    have hfe := flatExec_lane_popcnt8 lA s0 base ba (by omega) hb32
    have hsT := hfe mod (pre ++ codeA) post stA
      (by change mod.funcBodies.getD st.func [] = _; simpa [compileLaneCode, tail, List.append_assoc] using hbody)
      (by simp [stA]) rfl rfl
    have htot := stepN_trans hsA hsT
    refine ⟨kA + tail.length, lA.set (base + 4) (.v128 ba), by simp [hlA_len],
      fun j hj => by rw [List.getElem?_set_ne (by omega)]; exact hlA_pres j hj, ?_⟩
    have hpc_e : (pre ++ codeA).length + tail.length =
        pre.length + (compileLaneCode base .popcnt8 codeA codeB (some .v128) (some tyB)).length := by
      simp [compileLaneCode, tail, List.length_append]; omega
    simp only [resTy, wasmValOfTy, evalLane, ← hpc_e]
    exact htot
  case shl8 =>
    apply runV128Idx _ (laneShift 8 true ba (BitVec.ofNat 32 bb.toNat).toNat) htyOk
      (by simp only [compileLaneCode, List.append_assoc]; rfl)
    · intro l hll hlp
      refine ⟨(l.set (base + 1) (.i32 (BitVec.ofNat 32 bb.toNat &&& 7))).set (base + 4) (.v128 ba),
        by simp [hll], fun j hj => by
          rw [List.getElem?_set_ne (by omega), List.getElem?_set_ne (by omega)]; exact hlp j hj,
        flatExec_lane_shl8 l s0 base ba (BitVec.ofNat 32 bb.toNat) (by omega) hb32⟩
    · simp only [evalLane]; unfold laneShift; dsimp only; simp only [hbv32_mod8]
    · rfl
  case shr8 =>
    apply runV128Idx _ (laneShift 8 false ba (BitVec.ofNat 32 bb.toNat).toNat) htyOk
      (by simp only [compileLaneCode, List.append_assoc]; rfl)
    · intro l hll hlp
      refine ⟨(l.set (base + 1) (.i32 (BitVec.ofNat 32 bb.toNat &&& 7))).set (base + 4) (.v128 ba),
        by simp [hll], fun j hj => by
          rw [List.getElem?_set_ne (by omega), List.getElem?_set_ne (by omega)]; exact hlp j hj,
        flatExec_lane_shr8 l s0 base ba (BitVec.ofNat 32 bb.toNat) (by omega) hb32⟩
    · simp only [evalLane]; unfold laneShift; dsimp only; simp only [hbv32_mod8]
    · rfl
  case shrS8 =>
    apply runV128Idx _ (laneShiftArith 8 ba (BitVec.ofNat 32 bb.toNat).toNat) htyOk
      (by simp only [compileLaneCode, List.append_assoc]; rfl)
    · intro l hll hlp
      refine ⟨(l.set (base + 1) (.i32 (BitVec.ofNat 32 bb.toNat &&& 7))).set (base + 4) (.v128 ba),
        by simp [hll], fun j hj => by
          rw [List.getElem?_set_ne (by omega), List.getElem?_set_ne (by omega)]; exact hlp j hj,
        flatExec_lane_shrS8 l s0 base ba (BitVec.ofNat 32 bb.toNat) (by omega) hb32⟩
    · simp only [evalLane]; unfold laneShiftArith; dsimp only; simp only [hbv32_mod8]
    · rfl
  case shl16 =>
    apply runV128Idx _ (laneShift 16 true ba (BitVec.ofNat 32 bb.toNat).toNat) htyOk
      (by simp only [compileLaneCode, List.append_assoc]; rfl)
    · intro l hll hlp
      refine ⟨(l.set (base + 1) (.i32 (BitVec.ofNat 32 bb.toNat &&& 15))).set (base + 4) (.v128 ba),
        by simp [hll], fun j hj => by
          rw [List.getElem?_set_ne (by omega), List.getElem?_set_ne (by omega)]; exact hlp j hj,
        flatExec_lane_shl16 l s0 base ba (BitVec.ofNat 32 bb.toNat) (by omega) hb32⟩
    · simp only [evalLane]; unfold laneShift; dsimp only; simp only [hbv32_mod16]
    · rfl
  case shr16 =>
    apply runV128Idx _ (laneShift 16 false ba (BitVec.ofNat 32 bb.toNat).toNat) htyOk
      (by simp only [compileLaneCode, List.append_assoc]; rfl)
    · intro l hll hlp
      refine ⟨(l.set (base + 1) (.i32 (BitVec.ofNat 32 bb.toNat &&& 15))).set (base + 4) (.v128 ba),
        by simp [hll], fun j hj => by
          rw [List.getElem?_set_ne (by omega), List.getElem?_set_ne (by omega)]; exact hlp j hj,
        flatExec_lane_shr16 l s0 base ba (BitVec.ofNat 32 bb.toNat) (by omega) hb32⟩
    · simp only [evalLane]; unfold laneShift; dsimp only; simp only [hbv32_mod16]
    · rfl
  case shrS16 =>
    apply runV128Idx _ (laneShiftArith 16 ba (BitVec.ofNat 32 bb.toNat).toNat) htyOk
      (by simp only [compileLaneCode, List.append_assoc]; rfl)
    · intro l hll hlp
      refine ⟨(l.set (base + 1) (.i32 (BitVec.ofNat 32 bb.toNat &&& 15))).set (base + 4) (.v128 ba),
        by simp [hll], fun j hj => by
          rw [List.getElem?_set_ne (by omega), List.getElem?_set_ne (by omega)]; exact hlp j hj,
        flatExec_lane_shrS16 l s0 base ba (BitVec.ofNat 32 bb.toNat) (by omega) hb32⟩
    · simp only [evalLane]; unfold laneShiftArith; dsimp only; simp only [hbv32_mod16]
    · rfl

private theorem flatExec_swarPopcnt64 (l s0 : List WVal) (t : Nat) (x : BitVec 64)
    (ht : t < l.length) (ht32 : t < 4294967296) :
    ∃ l', l'.length = l.length ∧ (∀ j, j ≠ t → l'[j]? = l[j]?) ∧
      FlatExec (swarPopcnt64Instrs t) l (s0 ++ [.i64 x]) l' (s0 ++ [.i64 (swarPopcnt64Val x)]) := by
  have hmt : t % 4294967296 = t := Nat.mod_eq_of_lt ht32
  let s1 : BitVec 64 := x - ((x >>> 1) &&& BitVec.ofNat 64 0x5555555555555555)
  let s2 : BitVec 64 := (s1 &&& BitVec.ofNat 64 0x3333333333333333) +
    ((s1 >>> 2) &&& BitVec.ofNat 64 0x3333333333333333)
  let l1 := l.set t (.i64 x)
  let l2 := l1.set t (.i64 s1)
  let l3 := l2.set t (.i64 s2)
  have hl1 : l1.length = l.length := by simp [l1]
  have hl2 : l2.length = l.length := by simp [l2, l1]
  have hl3 : l3.length = l.length := by simp [l3, l2, l1]
  refine ⟨l3, hl3, fun j hne => by
    simp [l3, l2, l1, List.getElem?_set_ne (Ne.symm hne)], ?_⟩
  unfold swarPopcnt64Instrs swarPopcnt64Val
  simp only [hmt]
  apply fe_localTee (by omega)
  apply fe_localGet (List.getElem?_set_self (by omega))
  apply fe_i64Const; apply fe_i64ShrU; apply fe_i64Const; apply fe_i64And; apply fe_i64Sub
  have hsh1 : (1 : BitVec 64).toNat % 64 = 1 := by decide
  rw [hsh1]
  change FlatExec _ l1 (s0 ++ [.i64 s1]) l3 _
  apply fe_localTee (by omega)
  apply fe_i64Const; apply fe_i64And
  apply fe_localGet (List.getElem?_set_self (by omega))
  apply fe_i64Const; apply fe_i64ShrU; apply fe_i64Const; apply fe_i64And; apply fe_i64Add
  have hsh2 : (2 : BitVec 64).toNat % 64 = 2 := by decide
  rw [hsh2]
  change FlatExec _ l2 (s0 ++ [.i64 s2]) l3 _
  apply fe_localTee (by omega)
  apply fe_localGet (List.getElem?_set_self (by omega))
  apply fe_i64Const; apply fe_i64ShrU; apply fe_i64Add; apply fe_i64Const; apply fe_i64And
  have hsh4 : (4 : BitVec 64).toNat % 64 = 4 := by decide
  rw [hsh4]
  exact fe_nil

/-- Certified `stepN` proof for `compileLaneOpt` (all 23 `v128` ops + SWAR `popcnt8`). -/
theorem stepN_laneOpt (optI32 : Bool) (mod : AuditModule) (st : WState)
    (pre post codeA codeB : List AuditInstr) (base : Nat) (op : LaneOp)
    (tyA tyB : Ty) (ba bb : BitVec 128) (s0 : List WVal)
    (hpre : PreOk pre) (hbalA : IsBalanced codeA) (hbalB : IsBalanced codeB)
    (hsvA : isScalarOrVecTy tyA = true) (hsvB : isScalarOrVecTy tyB = true)
    (hckA : checkTy (.scalar ba) tyA = true) (hckB : checkTy (.scalar bb) tyB = true)
    (htyOk : match op with
      | .satAdd8 | .satSub8 | .satUAdd8 | .satUSub8
      | .satAdd16 | .satSub16 | .satUAdd16 | .satUSub16
      | .swizzle | .dotI16 => tyA = .v128 ∧ tyB = .v128
      | .shl8 | .shr8 | .shrS8 | .shl16 | .shr16 | .shrS16
      | .insert8 _ | .insert16 _ | .popcnt8 | .extract8 _ | .extract16 _ => tyA = .v128
      | .splat8 | .splat16 => True)
    (hblen : base + 10 ≤ st.locals.length) (hb32 : base + 10 < 4294967296)
    (hbody : mod.funcBodies.getD st.func [] =
      pre ++ compileLaneOpt optI32 base op codeA codeB (some tyA) (some tyB) ++ post)
    (hpc : st.pc = pre.length) (hstack : st.stack = s0)
    (hrunA : ∀ (preA postA : List AuditInstr) (stA : WState),
      PreOk preA → mod.funcBodies.getD stA.func [] = preA ++ codeA ++ postA →
      stA.pc = preA.length → stA.locals = st.locals → stA.mem = st.mem → stA.stack = s0 →
      ∃ kA lA, lA.length = st.locals.length ∧ (∀ j < base, lA[j]? = st.locals[j]?) ∧
        stepN mod kA stA = some { stA with
          pc := preA.length + codeA.length, locals := lA, stack := s0 ++ [wasmValOfTy tyA (.scalar ba)] })
    (hrunB : ∀ (preB postB : List AuditInstr) (stB : WState) (sB : List WVal),
      PreOk preB → mod.funcBodies.getD stB.func [] = preB ++ codeB ++ postB →
      stB.pc = preB.length → stB.locals.length = st.locals.length →
      (∀ j < base, stB.locals[j]? = st.locals[j]?) → stB.mem = st.mem → stB.stack = sB →
      ∃ kB lB, lB.length = st.locals.length ∧ (∀ j < base, lB[j]? = st.locals[j]?) ∧
        stepN mod kB stB = some { stB with
          pc := preB.length + codeB.length, locals := lB, stack := sB ++ [wasmValOfTy tyB (.scalar bb)] }) :
    let resTy : Ty := match op with | .extract8 _ => .i8 | .extract16 _ => .i16 | _ => .v128
    ∃ k locs', locs'.length = st.locals.length ∧ (∀ j < base, locs'[j]? = st.locals[j]?) ∧
      stepN mod k st = some { st with
        pc := pre.length + (compileLaneOpt optI32 base op codeA codeB (some tyA) (some tyB)).length,
        locals := locs',
        stack := s0 ++ [wasmValOfTy resTy (.scalar (evalLane op ba bb).1)] } := by
  cases optI32 with
  | false =>
      unfold compileLaneOpt at hbody ⊢
      simp only [Bool.false_eq_true, ↓reduceIte] at hbody ⊢
      exact stepN_laneCode mod st pre post codeA codeB base op tyA tyB ba bb s0
        hpre hbalA hbalB hsvA hsvB hckA hckB htyOk hblen hb32 hbody hpc hstack hrunA hrunB
  | true =>
      cases op with
      | popcnt8 =>
          subst htyOk
          have hm0 : base % 4294967296 = base := Nat.mod_eq_of_lt (by omega)
          have hm4 : (base + 4) % 4294967296 = base + 4 := Nat.mod_eq_of_lt (by omega)
          let tail := [.localSet (base + 4), .v128Const 0, .localGet (base + 4), .v128Extract64 0] ++
            swarPopcnt64Instrs base ++
            [.v128Replace64 0, .localGet (base + 4), .v128Extract64 1] ++
            swarPopcnt64Instrs base ++
            [.v128Replace64 1]
          have hsh : compileLaneOpt true base .popcnt8 codeA codeB (some .v128) (some tyB) = codeA ++ tail := by
            simp [compileLaneOpt, tail, hm0, hm4, List.append_assoc]
          rw [hsh] at hbody ⊢
          obtain ⟨kA, lA, hlA_len, hlA_pres, hsA⟩ := hrunA pre (tail ++ post) st hpre
            (by simpa [List.append_assoc] using hbody) hpc rfl rfl hstack
          let stA : WState := { st with
            pc := pre.length + codeA.length, locals := lA, stack := s0 ++ [.v128 ba] }
          let loIn := BitVec.ofNat 64 (ba.toNat / 2 ^ (64 * 0) % 2 ^ 64)
          let hiIn := BitVec.ofNat 64 (ba.toNat / 2 ^ (64 * 1) % 2 ^ 64)
          let lo64 := swarPopcnt64Val loIn
          let hi64 := swarPopcnt64Val hiIn
          let lV := lA.set (base + 4) (.v128 ba)
          have hlV_len : lV.length = st.locals.length := by simp [lV, hlA_len]
          obtain ⟨l1, hl1_len, hl1_pres, hfe1⟩ := flatExec_swarPopcnt64 lV (s0 ++ [.v128 0]) base loIn
            (by omega) (by omega)
          let mid128 : BitVec 128 := BitVec.ofNat 128
            ((0 : BitVec 128).toNat % 2 ^ (64 * 0) + (0 : BitVec 128).toNat / 2 ^ (64 * 0 + 64) * 2 ^ (64 * 0 + 64) + lo64.toNat * 2 ^ (64 * 0))
          obtain ⟨l2, hl2_len, hl2_pres, hfe2⟩ := flatExec_swarPopcnt64 l1 (s0 ++ [.v128 mid128]) base hiIn
            (by omega) (by omega)
          have hl1_getV : l1[base + 4]? = some (.v128 ba) := by
            rw [hl1_pres (base + 4) (by omega)]
            exact List.getElem?_set_self (by omega)
          have hfeAll : FlatExec tail lA (s0 ++ [.v128 ba]) l2
              (s0 ++ [.v128 (BitVec.ofNat 128 (lo64.toNat + hi64.toNat * 2 ^ 64))]) := by
            dsimp only [tail]
            have hp1 : FlatExec [.localSet (base + 4), .v128Const 0, .localGet (base + 4), .v128Extract64 0]
                lA (s0 ++ [.v128 ba]) lV ((s0 ++ [.v128 0]) ++ [.i64 loIn]) := by
              apply fe_localSet (by omega); apply fe_v128Const
              apply fe_localGet (List.getElem?_set_self (by omega)); apply fe_v128Extract64; exact fe_nil
            have hp2 : FlatExec [.v128Replace64 0, .localGet (base + 4), .v128Extract64 1]
                l1 ((s0 ++ [.v128 0]) ++ [.i64 lo64]) l1 ((s0 ++ [.v128 mid128]) ++ [.i64 hiIn]) := by
              apply fe_v128Replace64; apply fe_localGet hl1_getV; apply fe_v128Extract64; exact fe_nil
            have hmid_eq : mid128.toNat = lo64.toNat := by
              simp only [mid128, BitVec.toNat_ofNat, Nat.mul_zero, Nat.pow_zero, Nat.zero_add,
                Nat.mul_one, Nat.mod_one, show (0 : BitVec 128).toNat = 0 by decide, Nat.zero_div, Nat.zero_mul]
              exact Nat.mod_eq_of_lt (Nat.lt_trans lo64.isLt (by decide))
            have hfin_eq : BitVec.ofNat 128
                (mid128.toNat % 2 ^ (64 * 1) + mid128.toNat / 2 ^ (64 * 1 + 64) * 2 ^ (64 * 1 + 64) + hi64.toNat * 2 ^ (64 * 1)) =
                BitVec.ofNat 128 (lo64.toNat + hi64.toNat * 2 ^ 64) := by
              rw [hmid_eq, Nat.mod_eq_of_lt lo64.isLt,
                Nat.div_eq_of_lt (Nat.lt_trans lo64.isLt (by decide : 2 ^ 64 < 2 ^ (64 * 1 + 64))),
                Nat.zero_mul, Nat.add_zero, Nat.mul_one]
            have hp3 : FlatExec [.v128Replace64 1] l2 ((s0 ++ [.v128 mid128]) ++ [.i64 hi64])
                l2 (s0 ++ [.v128 (BitVec.ofNat 128 (lo64.toNat + hi64.toNat * 2 ^ 64))]) := by
              apply fe_v128Replace64; rw [hfin_eq]; exact fe_nil
            exact fe_append (fe_append (fe_append (fe_append hp1 hfe1) hp2) hfe2) hp3
          have hsT := hfeAll mod (pre ++ codeA) post stA
            (by change mod.funcBodies.getD st.func [] = _; simpa [List.append_assoc] using hbody)
            (by simp [stA]) rfl rfl
          have htot := stepN_trans hsA hsT
          have heq := swarPopcnt64_v128_eq_evalLane_popcnt8 ba bb
          have hlo_eq : loIn = BitVec.ofNat 64 (ba.toNat % 2 ^ 64) := by simp [loIn]
          have hhi_eq : hiIn = BitVec.ofNat 64 (ba.toNat / 2 ^ 64 % 2 ^ 64) := by simp [hiIn]
          rw [← hlo_eq, ← hhi_eq] at heq
          refine ⟨kA + tail.length, l2, by omega, fun j hj => ?_, ?_⟩
          · rw [hl2_pres j (by omega), hl1_pres j (by omega)]
            simp only [lV, List.getElem?_set_ne (show base + 4 ≠ j by omega), hlA_pres j hj]
          · have hpc_e : (pre ++ codeA).length + tail.length = pre.length + (codeA ++ tail).length := by
              simp [List.length_append]; omega
            simp only [wasmValOfTy, ← heq, ← hpc_e]
            exact htot
      | _ =>
          unfold compileLaneOpt at hbody ⊢
          simp only [↓reduceIte] at hbody ⊢
          exact stepN_laneCode mod st pre post codeA codeB base _ tyA tyB ba bb s0
            hpre hbalA hbalB hsvA hsvB hckA hckB htyOk hblen hb32 hbody hpc hstack hrunA hrunB

/-- Certified `FlatExec` for the tail emitted by `compileCoreExpr (.castE ty a)`
    across all `(srcTy, dstTy)` combinations. -/
theorem flatExec_castTail (base : Nat) (srcTy dstTy : Ty) (ba : BitVec 128) (v : Val)
    (l s0 : List WVal)
    (hsvS : isScalarOrVecTy srcTy = true)
    (hdst : (dstTy.isScalar || dstTy == .v128 || dstTy == .void) = true)
    (hckS : checkTy (.scalar ba) srcTy = true)
    (hof : Val.ofTy dstTy ba = some v)
    (hblen : base + 10 ≤ l.length) (hb32 : base + 10 < 4294967296) :
    let t64 := base % 4294967296
    let t32 := (base + 1) % 4294967296
    let tail : List AuditInstr :=
      if dstTy == .void then [.drop_, .i32Const 0]
      else match some srcTy, tyToWTy dstTy with
        | some .i64, .i32 => [.i32WrapI64] ++ maskI32Instrs dstTy
        | some .i64, .i64 => []
        | some .i64, .v128 => [.localSet t64, .v128Const 0, .localGet t64, .v128Replace64 0]
        | some .v128, .i32 => [.v128Extract32 0] ++ maskI32Instrs dstTy
        | some .v128, .i64 => [.v128Extract64 0]
        | some .v128, .v128 => []
        | some _, .i32 => maskI32Instrs dstTy
        | some _, .i64 => [.i64ExtendI32S, .i64Const (BitVec.ofNat 64 (2 ^ 32 - 1)), .i64And]
        | some _, .v128 => [.localSet t32, .v128Const 0, .localGet t32, .v128Replace32 0]
        | none, _ => [.unreachable]
    ∃ l', l'.length = l.length ∧ (∀ j < base, l'[j]? = l[j]?) ∧
      FlatExec tail l (s0 ++ [wasmValOfTy srcTy (.scalar ba)]) l' (s0 ++ [wasmValOfTy dstTy v]) := by
  intro t64 t32 tail
  have hm0 : t64 = base := Nat.mod_eq_of_lt (by omega)
  have hm1 : t32 = base + 1 := Nat.mod_eq_of_lt (by omega)
  by_cases hvoid : dstTy = .void
  · subst hvoid
    simp only [Val.ofTy, Ty.scalarWidth, ↓reduceIte, Option.some.injEq] at hof
    subst hof
    refine ⟨l, rfl, fun _ _ => rfl, ?_⟩
    simp only [tail, beq_self_eq_true, ↓reduceIte, wasmValOfTy]
    exact fe_drop (fe_i32Const fe_nil)
  · have hdst_sv : isScalarOrVecTy dstTy = true := by
      cases dstTy <;> first | exact Bool.noConfusion hdst | exact absurd rfl hvoid | rfl
    have hdw0 : dstTy.scalarWidth ≠ 0 := by cases dstTy <;> first | exact Bool.noConfusion hdst_sv | decide
    simp only [Val.ofTy, hdw0, ↓reduceIte, Option.some.injEq] at hof
    subst hof
    have hne_v : (dstTy == .void) = false := by cases dstTy <;> first | exact absurd rfl hvoid | rfl
    have hmask_toNat : (Val.maskToWidth dstTy.scalarWidth ba).toNat = ba.toNat % 2 ^ dstTy.scalarWidth := by
      unfold Val.maskToWidth; rw [BitVec.toNat_ofNat]
      exact Nat.mod_eq_of_lt (Nat.lt_of_lt_of_le (Nat.mod_lt _ (Nat.pow_pos (by decide)))
        (Nat.pow_le_pow_right (by decide) (by cases dstTy <;> first | exact Bool.noConfusion hdst_sv | decide)))
    -- Case split on `dstTy` (`v128`, `i64`, or `w ≤ 32`) and `srcTy` (`i64`, `v128`, or `w ≤ 32`)
    by_cases hd128 : dstTy = .v128
    · subst hd128
      have hm128 : Val.maskToWidth 128 ba = ba := by
        apply BitVec.eq_of_toNat_eq; simp only [Ty.scalarWidth] at hmask_toNat
        rw [hmask_toNat, Nat.mod_eq_of_lt ba.isLt]
      cases srcTy
      case i64 =>
        have hltS : ba.toNat < 2 ^ 64 := by simpa [Ty.scalarWidth] using checkTy_scalar_lt hckS
        refine ⟨l.set base (.i64 (BitVec.ofNat 64 ba.toNat)), by simp, fun j hj => List.getElem?_set_ne (by omega), ?_⟩
        simp only [tail, hne_v, Bool.false_eq_true, ↓reduceIte, tyToWTy, Ty.scalarWidth, wasmValOfTy, hm0, hm128]
        apply fe_localSet (by omega); apply fe_v128Const
        apply fe_localGet (List.getElem?_set_self (by omega)); apply fe_v128Replace64
        have heq : BitVec.ofNat 128 ((0 : BitVec 128).toNat % 2 ^ (64 * 0) +
            (0 : BitVec 128).toNat / 2 ^ (64 * 0 + 64) * 2 ^ (64 * 0 + 64) +
            (BitVec.ofNat 64 ba.toNat).toNat * 2 ^ (64 * 0)) = ba := by
          apply BitVec.eq_of_toNat_eq
          simp [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hltS, Nat.mod_eq_of_lt ba.isLt]
        rw [heq]; exact fe_nil
      case v128 =>
        refine ⟨l, rfl, fun _ _ => rfl, ?_⟩
        simp only [tail, hne_v, Bool.false_eq_true, ↓reduceIte, tyToWTy, Ty.scalarWidth, wasmValOfTy, hm128]; exact fe_nil
      all_goals
        first
        | exact Bool.noConfusion hsvS
        | (have hltS : ba.toNat < 2 ^ 32 :=
             Nat.lt_of_lt_of_le (checkTy_scalar_lt hckS)
               (Nat.pow_le_pow_right (by decide : 0 < 2) (by decide))
           refine ⟨l.set (base + 1) (.i32 (BitVec.ofNat 32 ba.toNat)), by simp, fun j hj => List.getElem?_set_ne (by omega), ?_⟩
           simp only [tail, hne_v, Bool.false_eq_true, ↓reduceIte, tyToWTy, Ty.scalarWidth, wasmValOfTy, hm1, hm128]
           apply fe_localSet (by omega); apply fe_v128Const
           apply fe_localGet (List.getElem?_set_self (by omega)); apply fe_v128Replace32
           have heq : BitVec.ofNat 128 ((0 : BitVec 128).toNat % 2 ^ (32 * 0) +
               (0 : BitVec 128).toNat / 2 ^ (32 * 0 + 32) * 2 ^ (32 * 0 + 32) +
               (BitVec.ofNat 32 ba.toNat).toNat * 2 ^ (32 * 0)) = ba := by
             apply BitVec.eq_of_toNat_eq
             simp [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hltS, Nat.mod_eq_of_lt ba.isLt]
           rw [heq]; exact fe_nil)
    · by_cases hd64 : dstTy = .i64
      · subst hd64
        have hm64 : BitVec.ofNat 64 (Val.maskToWidth 64 ba).toNat = BitVec.ofNat 64 ba.toNat := by
          apply BitVec.eq_of_toNat_eq; simp only [Ty.scalarWidth] at hmask_toNat
          rw [BitVec.toNat_ofNat, BitVec.toNat_ofNat, hmask_toNat, Nat.mod_mod]
        cases srcTy
        case i64 =>
          refine ⟨l, rfl, fun _ _ => rfl, ?_⟩
          simp only [tail, hne_v, Bool.false_eq_true, ↓reduceIte, tyToWTy, Ty.scalarWidth, wasmValOfTy, hm64]; exact fe_nil
        case v128 =>
          refine ⟨l, rfl, fun _ _ => rfl, ?_⟩
          simp only [tail, hne_v, Bool.false_eq_true, ↓reduceIte, tyToWTy, Ty.scalarWidth, wasmValOfTy, hm64]
          apply fe_v128Extract64
          have heq : BitVec.ofNat 64 (ba.toNat / 2 ^ (64 * 0) % 2 ^ 64) = BitVec.ofNat 64 ba.toNat := by
            apply BitVec.eq_of_toNat_eq; simp
          rw [heq]; exact fe_nil
        all_goals
          first
          | exact Bool.noConfusion hsvS
          | (have hltS : ba.toNat < 2 ^ 32 :=
               Nat.lt_of_lt_of_le (checkTy_scalar_lt hckS)
                 (Nat.pow_le_pow_right (by decide : 0 < 2) (by decide))
             refine ⟨l, rfl, fun _ _ => rfl, ?_⟩
             simp only [tail, hne_v, Bool.false_eq_true, ↓reduceIte, tyToWTy, Ty.scalarWidth, wasmValOfTy, hm64]
             apply fe_i64ExtendI32S; apply fe_i64Const; apply fe_i64And
             have heq : BitVec.ofInt 64 (WVal.s32 (BitVec.ofNat 32 ba.toNat)) &&& BitVec.ofNat 64 (2 ^ 32 - 1) =
                 BitVec.ofNat 64 ba.toNat := by
               apply BitVec.eq_of_toNat_eq
               rw [BitVec.toNat_and, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
                 Nat.mod_eq_of_lt (by decide : 2 ^ 32 - 1 < 2 ^ 64), Nat.and_two_pow_sub_one_eq_mod,
                 BitVec.toNat_ofInt, Nat.mod_eq_of_lt (by omega : ba.toNat < 2 ^ 64)]
               unfold WVal.s32; rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hltS]
               split <;> omega
             rw [heq]; exact fe_nil)
      · -- `dstTy` has `scalarWidth ≤ 32`
        have hds : dstTy.isScalar = true := by
          cases dstTy <;> first | exact Bool.noConfusion hdst_sv | exact absurd rfl hd128 | rfl
        have hdw32 : dstTy.scalarWidth ≤ 32 := by
          cases dstTy <;> first | exact Bool.noConfusion hds | exact absurd rfl hd64 | decide
        have hdt_wty : tyToWTy dstTy = .i32 := by
          cases dstTy <;> first | exact Bool.noConfusion hds | exact absurd rfl hd64 | rfl
        have hdwv : wasmValOfTy dstTy (.scalar (Val.maskToWidth dstTy.scalarWidth ba)) =
            .i32 (BitVec.ofNat 32 (ba.toNat % 2 ^ dstTy.scalarWidth)) := by
          have : wasmValOfTy dstTy (.scalar (Val.maskToWidth dstTy.scalarWidth ba)) =
              .i32 (BitVec.ofNat 32 (Val.maskToWidth dstTy.scalarWidth ba).toNat) := by
            cases dstTy <;> first | exact Bool.noConfusion hds | exact absurd rfl hd64 | rfl
          rw [this, hmask_toNat]
        have hmod32_w : ∀ n, n % 2 ^ 32 % 2 ^ dstTy.scalarWidth = n % 2 ^ dstTy.scalarWidth := fun n => by
          cases dstTy <;> first | exact Bool.noConfusion hds | exact absurd rfl hd64 |
            (simp only [Ty.scalarWidth]
             first
             | (rw [show (2 ^ 32 : Nat) = 2 ^ 8 * 2 ^ 24 by decide, Nat.mod_mul_right_mod])
             | (rw [show (2 ^ 32 : Nat) = 2 ^ 16 * 2 ^ 16 by decide, Nat.mod_mul_right_mod])
             | (rw [Nat.mod_mod]))
        cases srcTy
        case i64 =>
          have hltS : ba.toNat < 2 ^ 64 := by simpa [Ty.scalarWidth] using checkTy_scalar_lt hckS
          refine ⟨l, rfl, fun _ _ => rfl, ?_⟩
          rw [hdwv]; simp only [tail, hne_v, Bool.false_eq_true, ↓reduceIte, hdt_wty, wasmValOfTy]
          apply fe_i32WrapI64
          have hbv : BitVec.ofNat 32 ((BitVec.ofNat 32 ((BitVec.ofNat 64 ba.toNat).toNat % 2 ^ 32)).toNat % 2 ^ dstTy.scalarWidth) =
              BitVec.ofNat 32 (ba.toNat % 2 ^ dstTy.scalarWidth) := by
            apply BitVec.eq_of_toNat_eq
            rw [BitVec.toNat_ofNat, BitVec.toNat_ofNat, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
              Nat.mod_eq_of_lt hltS, Nat.mod_mod, hmod32_w]
          rw [← hbv]
          exact flatExec_maskI32 dstTy l s0 _ hds hdw32
        case v128 =>
          refine ⟨l, rfl, fun _ _ => rfl, ?_⟩
          rw [hdwv]; simp only [tail, hne_v, Bool.false_eq_true, ↓reduceIte, hdt_wty, wasmValOfTy]
          apply fe_v128Extract32
          have hbv : BitVec.ofNat 32 ((BitVec.ofNat 32 (ba.toNat / 2 ^ (32 * 0) % 2 ^ 32)).toNat % 2 ^ dstTy.scalarWidth) =
              BitVec.ofNat 32 (ba.toNat % 2 ^ dstTy.scalarWidth) := by
            apply BitVec.eq_of_toNat_eq
            simp only [Nat.mul_zero, Nat.pow_zero, Nat.div_one, BitVec.toNat_ofNat, Nat.mod_mod, hmod32_w]
          rw [← hbv]
          exact flatExec_maskI32 dstTy l s0 _ hds hdw32
        all_goals
          first
          | exact Bool.noConfusion hsvS
          | (refine ⟨l, rfl, fun _ _ => rfl, ?_⟩
             rw [hdwv]; simp only [tail, hne_v, Bool.false_eq_true, ↓reduceIte, hdt_wty, wasmValOfTy]
             have hbv : BitVec.ofNat 32 ((BitVec.ofNat 32 ba.toNat).toNat % 2 ^ dstTy.scalarWidth) =
                 BitVec.ofNat 32 (ba.toNat % 2 ^ dstTy.scalarWidth) := by
               apply BitVec.eq_of_toNat_eq
               simp only [BitVec.toNat_ofNat, hmod32_w]
             rw [← hbv]
             exact flatExec_maskI32 dstTy l s0 _ hds hdw32)

theorem scalarOf_eq_some {v : Val} {b : BitVec 128} (h : scalarOf v = some b) : v = .scalar b := by
  cases v with
  | scalar b' => injection h with h; rw [h]
  | _ => simp [scalarOf] at h

def laneResTy : LaneOp → Ty
  | .extract8 _ => .i8
  | .extract16 _ => .i16
  | _ => .v128

-- Pure type preservation for `evalExpr` / `evalExprList` (independent of Wasm state).
mutual
theorem evalExpr_checkTy (kind : FnKind) (slices : List SliceRef)
    (scope : Scope) (env : Env) (mem : Mem)
    (hnd : (scope.map Prod.fst).Nodup)
    (henv : ∀ (i : Nat) (hi : i < scope.length),
      ∃ v, envLookup env (scope[i]).1 = some v ∧ checkTy v (scope[i]).2 = true) :
    ∀ (e : CoreExpr) (ty : Ty) (val : Val) (cov : CovMask),
      runtimeExprOk scope e = true →
      typeOfExpr scope e = some ty →
      evalExpr kind slices env mem e = some (val, cov) →
      checkTy val ty = true
  | .lit ty0 v0, ty, val, cov, _, hty, hev => by
      simp only [typeOfExpr, Option.some.injEq] at hty; subst hty
      simp only [evalExpr] at hev
      cases hof : Val.ofTy ty0 v0 with
      | none => simp [hof] at hev
      | some v' =>
          rw [hof] at hev; simp only [Option.some.injEq, Prod.mk.injEq] at hev
          obtain ⟨rfl, rfl⟩ := hev; exact checkTy_of_ofTy hof
  | .var name, ty, val, cov, _, hty, hev => by
      simp only [typeOfExpr] at hty
      simp only [evalExpr, Option.map_eq_some_iff, Prod.mk.injEq] at hev
      obtain ⟨v', hlu, rfl, rfl⟩ := hev
      obtain ⟨hidx_len, hidx_eq⟩ := nameIndex_nodup_getElem scope name ty hnd hty
      obtain ⟨v0, hlu0, hck0⟩ := henv (nameIndex (scope.map Prod.fst) name) hidx_len
      rw [hidx_eq] at hlu0 hck0
      rw [hlu] at hlu0; injection hlu0 with hv0; subst hv0; exact hck0
  | .sizeOfE ty0, ty, val, cov, hok, hty, hev => by
      simp only [typeOfExpr, Option.some.injEq] at hty; subst hty
      simp only [evalExpr, Option.some.injEq, Prod.mk.injEq] at hev; obtain ⟨rfl, rfl⟩ := hev
      have hlt64 : ty0.sizeOf < 2 ^ 64 := of_decide_eq_true hok
      exact checkTy_of_lt_width (ty := .i64) (by decide)
        (by rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (Nat.lt_trans hlt64 (by decide))]; exact hlt64)
  | .alignOfE ty0, ty, val, cov, hok, hty, hev => by
      simp only [typeOfExpr, Option.some.injEq] at hty; subst hty
      simp only [evalExpr, Option.some.injEq, Prod.mk.injEq] at hev; obtain ⟨rfl, rfl⟩ := hev
      have hlt64 : ty0.alignOf < 2 ^ 64 := of_decide_eq_true hok
      exact checkTy_of_lt_width (ty := .i64) (by decide)
        (by rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (Nat.lt_trans hlt64 (by decide))]; exact hlt64)
  | .offsetOfE fs idx, ty, val, cov, hok, hty, hev => by
      simp only [typeOfExpr, Option.some.injEq] at hty; subst hty
      simp only [evalExpr, Option.map_eq_some_iff, Prod.mk.injEq] at hev
      obtain ⟨o, ho, rfl, rfl⟩ := hev
      simp only [runtimeExprOk, ho, decide_eq_true_eq] at hok
      exact checkTy_of_lt_width (ty := .i64) (by decide)
        (by rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (Nat.lt_trans hok (by decide))]; exact hok)
  | .loadE seg idxE ty0, ty, val, cov, hok, hty, hev => by
      simp only [typeOfExpr, Option.some.injEq] at hty; subst hty
      simp only [runtimeExprOk, Bool.and_eq_true] at hok
      have hsv0 := hok.1.1
      simp only [evalExpr] at hev
      cases h1 : evalExpr kind slices env mem idxE with
      | none => simp [h1] at hev
      | some pI =>
          rw [h1] at hev; dsimp only at hev
          cases h2 : scalarOf pI.1 with
          | none => simp [h2] at hev
          | some bi =>
              rw [h2] at hev; simp only [Option.bind_some] at hev; split at hev
              · cases hlb : loadBytes kind mem { seg := seg, off := bi.toNat, len := ty0.sizeOf, isMut := false } slices with
                | none => simp [hlb] at hev
                | some bs =>
                    rw [hlb] at hev; simp only [Option.some.injEq, Prod.mk.injEq] at hev
                    obtain ⟨rfl, rfl⟩ := hev
                    have hw0 : ty0.scalarWidth ≠ 0 := by cases ty0 <;> first | exact Bool.noConfusion hsv0 | decide
                    have hw_eq : ty0.scalarWidth = ty0.sizeOf * 8 := by cases ty0 <;> first | exact Bool.noConfusion hsv0 | decide
                    apply checkTy_of_lt_width hw0
                    unfold decodeScalar Val.maskToWidth; rw [BitVec.toNat_ofNat, ← hw_eq]
                    exact Nat.lt_of_le_of_lt (Nat.mod_le _ _) (Nat.mod_lt _ (Nat.pow_pos (by decide)))
              · cases hev
  | .binop ty0 op a b, ty, val, cov, hok, hty, hev => by
      simp only [typeOfExpr, Option.some.injEq] at hty; subst hty
      simp only [runtimeExprOk, Bool.and_eq_true] at hok
      simp only [evalExpr] at hev
      cases h1 : evalExpr kind slices env mem a with
      | none => simp [h1] at hev
      | some pA =>
          cases h2 : evalExpr kind slices env mem b with
          | none => simp [h1, h2] at hev
          | some pB =>
              rw [h1, h2] at hev; dsimp only at hev
              cases h3 : scalarOf pA.1 with
              | none => simp [h3] at hev
              | some ba =>
                  cases h4 : scalarOf pB.1 with
                  | none => simp [h3, h4] at hev
                  | some bb =>
                      rw [h3, h4] at hev; simp only [Option.some.injEq, Prod.mk.injEq] at hev
                      obtain ⟨rfl, rfl⟩ := hev
                      exact checkTy_evalBinop ty0 op ba bb hok.1.1.1.1
  | .unop ty0 op a, ty, val, cov, hok, hty, hev => by
      simp only [typeOfExpr, Option.some.injEq] at hty; subst hty
      simp only [runtimeExprOk, Bool.and_eq_true] at hok
      simp only [evalExpr] at hev
      cases h1 : evalExpr kind slices env mem a with
      | none => simp [h1] at hev
      | some pA =>
          rw [h1] at hev; dsimp only at hev
          cases h2 : scalarOf pA.1 with
          | none => simp [h2] at hev
          | some ba =>
              rw [h2] at hev; simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at hev
              obtain ⟨rfl, rfl⟩ := hev
              exact checkTy_evalUnop ty0 op ba hok.1.1
  | .laneE op a b, ty, val, cov, _, hty, hev => by
      have hty_eq : ty = laneResTy op := by
        cases op <;> simp [typeOfExpr, laneResTy] at hty ⊢ <;> exact hty.symm
      rw [hty_eq]
      simp only [evalExpr] at hev
      cases h1 : evalExpr kind slices env mem a with
      | none => simp [h1] at hev
      | some pA =>
          cases h2 : evalExpr kind slices env mem b with
          | none => simp [h1, h2] at hev
          | some pB =>
              rw [h1, h2] at hev; dsimp only at hev
              cases h3 : scalarOf pA.1 with
              | none => simp [h3] at hev
              | some ba =>
                  cases h4 : scalarOf pB.1 with
                  | none => simp [h3, h4] at hev
                  | some bb =>
                      rw [h3, h4] at hev; simp only [Option.some.injEq, Prod.mk.injEq] at hev
                      obtain ⟨rfl, rfl⟩ := hev
                      cases op <;> simpa [laneResTy] using checkTy_evalLane _ ba bb
  | .castE ty0 a, ty, val, cov, _, hty, hev => by
      simp only [typeOfExpr, Option.some.injEq] at hty; subst hty
      simp only [evalExpr] at hev
      cases h1 : evalExpr kind slices env mem a with
      | none => simp [h1] at hev
      | some pA =>
          rw [h1] at hev; dsimp only at hev
          cases h2 : scalarOf pA.1 with
          | none => simp [h2] at hev
          | some ba =>
              rw [h2] at hev; simp only [Option.bind_some] at hev
              cases hof : Val.ofTy ty0 ba with
              | none => simp [hof] at hev
              | some v' =>
                  rw [hof] at hev; simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at hev
                  obtain ⟨rfl, rfl⟩ := hev; exact checkTy_of_ofTy hof
  | .enumMk ty0 tag p, ty, val, cov, hok, hty, hev => by
      simp only [typeOfExpr, Option.some.injEq] at hty; subst hty
      simp only [evalExpr, Option.map_eq_some_iff, Prod.mk.injEq] at hev
      obtain ⟨⟨vp, cp⟩, hevP, rfl, rfl⟩ := hev
      cases ty0 with
      | enumTy n ps =>
          simp only [runtimeExprOk, Bool.and_eq_true, decide_eq_true_eq] at hok
          obtain ⟨⟨⟨htag, _⟩, hpt⟩, hokP⟩ := hok
          cases hfa : fieldAt ps tag with
          | none => simp [hfa] at hpt
          | some pt =>
              rw [hfa, beq_iff_eq] at hpt
              have hckP := evalExpr_checkTy kind slices scope env mem hnd henv p pt vp cp hokP hpt hevP
              change (match fieldAt ps tag with | some t => decide (tag < n) && checkTy vp t | none => false) = true
              simp [htag, hfa, hckP]
      | _ => simp [runtimeExprOk] at hok
  | .structMk ty0 fs, ty, val, cov, hok, hty, hev => by
      simp only [typeOfExpr, Option.some.injEq] at hty; subst hty
      simp only [evalExpr, Option.map_eq_some_iff, Prod.mk.injEq] at hev
      obtain ⟨⟨vs, cs⟩, hevF, rfl, rfl⟩ := hev
      cases ty0 with
      | structTy ts =>
          have hckF := evalExprList_checkTy kind slices scope env mem hnd henv fs ts vs cs hok hevF
          change checkValList (ValList.ofList vs) ts = true
          exact hckF
      | _ => simp [runtimeExprOk] at hok

theorem evalExprList_checkTy (kind : FnKind) (slices : List SliceRef)
    (scope : Scope) (env : Env) (mem : Mem)
    (hnd : (scope.map Prod.fst).Nodup)
    (henv : ∀ (i : Nat) (hi : i < scope.length),
      ∃ v, envLookup env (scope[i]).1 = some v ∧ checkTy v (scope[i]).2 = true) :
    ∀ (es : ExprList) (ts : TyList) (vals : List Val) (cov : CovMask),
      runtimeExprListTyped scope ts es = true →
      evalExprList kind slices env mem es = some (vals, cov) →
      checkValList (ValList.ofList vals) ts = true
  | .nil, ts, vals, cov, hok, hev => by
      cases ts with
      | cons _ _ => simp [runtimeExprListTyped] at hok
      | nil =>
          simp only [evalExprList, Option.some.injEq, Prod.mk.injEq] at hev
          obtain ⟨rfl, rfl⟩ := hev; rfl
  | .cons e rest, ts, vals, cov, hok, hev => by
      cases ts with
      | nil => simp [runtimeExprListTyped] at hok
      | cons t ts' =>
          simp only [runtimeExprListTyped, Bool.and_eq_true, beq_iff_eq] at hok
          obtain ⟨⟨hte, hokE⟩, hokR⟩ := hok
          simp only [evalExprList] at hev
          cases h1 : evalExpr kind slices env mem e with
          | none => simp [h1] at hev
          | some pE =>
              cases h2 : evalExprList kind slices env mem rest with
              | none => simp [h1, h2] at hev
              | some pR =>
                  rw [h1, h2] at hev; simp only [Option.some.injEq, Prod.mk.injEq] at hev
                  obtain ⟨rfl, rfl⟩ := hev
                  have hckE := evalExpr_checkTy kind slices scope env mem hnd henv e t pE.1 pE.2 hokE hte h1
                  have hckR := evalExprList_checkTy kind slices scope env mem hnd henv rest ts' pR.1 pR.2 hokR h2
                  change (checkTy pE.1 t && checkValList (ValList.ofList pR.1) ts') = true
                  simp [hckE, hckR]
end

theorem envTyped_of_localsMatch {scope : Scope} {env : Env} {locs : List WVal}
    (hnd : (scope.map Prod.fst).Nodup) (hlm : LocalsMatch scope env locs) :
    EnvTyped scope env := by
  intro x ty hty
  obtain ⟨hidx_len, hidx_eq⟩ := nameIndex_nodup_getElem scope x ty hnd hty
  obtain ⟨v, hlu, hck, _⟩ := hlm.2 (nameIndex (scope.map Prod.fst) x) hidx_len
  rw [hidx_eq] at hlu hck
  exact ⟨v, hlu, hck⟩

-- Master expression forward simulation (mutually with `evalExprList` and
-- `compileCoreDropListLayout`) across ALL post-comptime `CoreExpr` forms,
-- parameterized by valid `MemoryLayout L` and optional certified `i32` lowering.
mutual
theorem stepN_evalExpr (L : MemoryLayout) (hL : L.valid = true)
    (optI32 : Bool) (vb : VarBounds)
    (mod : AuditModule) (kind : FnKind)
    (slices : List SliceRef) (scope : Scope) (env : Env) (mem : Mem)
    (hnd : (scope.map Prod.fst).Nodup) (hwf : mem.WFLayout L)
    (hvb : optI32 = true → BoundsHold scope env vb)
    (hb32 : scope.length + 10 < 4294967296) :
    ∀ (e : CoreExpr) (ty : Ty) (val : Val) (cov : CovMask)
      (pre post : List AuditInstr) (st : WState) (s0 : List WVal),
      runtimeExprOk scope e = true →
      typeOfExpr scope e = some ty →
      evalExpr kind slices env mem e = some (val, cov) →
      PreOk pre →
      LocalsMatch scope env st.locals →
      st.mem = wasmMemOfLayout L mem →
      mod.funcBodies.getD st.func [] = pre ++ compileCoreExprLayout L optI32 vb scope scope.length e ++ post →
      st.pc = pre.length →
      st.stack = s0 →
      ∃ k locs',
        LocalsMatch scope env locs' ∧
        checkTy val ty = true ∧
        stepN mod k st = some { st with
          pc := pre.length + (compileCoreExprLayout L optI32 vb scope scope.length e).length,
          locals := locs',
          stack := s0 ++ [wasmValOfTy ty val] }
  | .lit ty0 v0, ty, val, cov, pre, post, st, s0, hok, hty, hev, _, hlm, _, hbody, hpc, hstack => by
      simp only [typeOfExpr, Option.some.injEq] at hty; subst hty
      simp only [evalExpr] at hev
      cases hof : Val.ofTy ty0 v0 with
      | none => simp [hof] at hev
      | some v' =>
          rw [hof] at hev; simp only [Option.some.injEq, Prod.mk.injEq] at hev
          obtain ⟨rfl, rfl⟩ := hev
          have hck := checkTy_of_ofTy hof
          refine ⟨1, st.locals, hlm, hck, ?_⟩
          by_cases hv : ty0 = .void
          · subst hv
            simp only [Val.ofTy, Ty.scalarWidth, ↓reduceIte, Option.some.injEq] at hof; subst hof
            simp only [compileCoreExprLayout, tyToWTy, Val.maskToWidth, Ty.scalarWidth, Nat.pow_zero,
              Nat.mod_one, BitVec.toNat_ofNat, wasmValOfTy] at hbody ⊢
            exact (fe_i32Const fe_nil) mod pre post st hbody hpc rfl hstack
          · have hw0 : ty0.scalarWidth ≠ 0 := by
              cases ty0 <;> first | exact Bool.noConfusion hok | exact absurd rfl hv | decide
            simp only [Val.ofTy, hw0, ↓reduceIte, Option.some.injEq] at hof; subst hof
            cases ty0 <;> first
              | exact Bool.noConfusion hok
              | exact absurd rfl hv
              | exact (fe_i32Const fe_nil) mod pre post st hbody hpc rfl hstack
              | exact (fe_i64Const fe_nil) mod pre post st hbody hpc rfl hstack
              | (have hm128 : Val.maskToWidth 128 v0 = v0 := by
                   apply BitVec.eq_of_toNat_eq; unfold Val.maskToWidth
                   rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt v0.isLt, Nat.mod_eq_of_lt v0.isLt]
                 simp only [compileCoreExprLayout, tyToWTy, wasmValOfTy, Ty.scalarWidth, hm128] at hbody ⊢
                 exact (fe_v128Const fe_nil) mod pre post st hbody hpc rfl hstack)
  | .var name, ty, val, cov, pre, post, st, s0, _, hty, hev, _, hlm, _, hbody, hpc, hstack => by
      simp only [typeOfExpr] at hty
      simp only [evalExpr, Option.map_eq_some_iff, Prod.mk.injEq] at hev
      obtain ⟨v', hlu, rfl, rfl⟩ := hev
      obtain ⟨hidx_len, hidx_eq⟩ := nameIndex_nodup_getElem scope name ty hnd hty
      have hmod : nameIndex (scope.map Prod.fst) name % 4294967296 = nameIndex (scope.map Prod.fst) name :=
        Nat.mod_eq_of_lt (by omega)
      obtain ⟨v0, hlu0, hck0, hloc0⟩ := hlm.2 (nameIndex (scope.map Prod.fst) name) hidx_len
      rw [hidx_eq] at hlu0 hck0 hloc0
      rw [hlu] at hlu0; injection hlu0 with hv0; subst hv0
      refine ⟨1, st.locals, hlm, hck0, ?_⟩
      simp only [compileCoreExprLayout, hmod] at hbody ⊢
      exact (fe_localGet hloc0 fe_nil) mod pre post st hbody hpc rfl hstack
  | .sizeOfE ty0, ty, val, cov, pre, post, st, s0, hok, hty, hev, _, hlm, _, hbody, hpc, hstack => by
      simp only [typeOfExpr, Option.some.injEq] at hty; subst hty
      simp only [evalExpr, Option.some.injEq, Prod.mk.injEq] at hev
      obtain ⟨rfl, rfl⟩ := hev
      have hlt64 : ty0.sizeOf < 2 ^ 64 := of_decide_eq_true hok
      have hlt128 : ty0.sizeOf < 2 ^ 128 := Nat.lt_trans hlt64 (by decide)
      have hck : checkTy (.scalar (BitVec.ofNat 128 ty0.sizeOf)) .i64 = true :=
        checkTy_of_lt_width (ty := .i64) (by decide) (by rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt128]; exact hlt64)
      refine ⟨1, st.locals, hlm, hck, ?_⟩
      have hbv : BitVec.ofNat 64 (BitVec.ofNat 128 ty0.sizeOf).toNat = BitVec.ofNat 64 ty0.sizeOf := by
        rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt128]
      simp only [compileCoreExprLayout, wasmValOfTy, hbv] at hbody ⊢
      exact (fe_i64Const fe_nil) mod pre post st hbody hpc rfl hstack
  | .alignOfE ty0, ty, val, cov, pre, post, st, s0, hok, hty, hev, _, hlm, _, hbody, hpc, hstack => by
      simp only [typeOfExpr, Option.some.injEq] at hty; subst hty
      simp only [evalExpr, Option.some.injEq, Prod.mk.injEq] at hev
      obtain ⟨rfl, rfl⟩ := hev
      have hlt64 : ty0.alignOf < 2 ^ 64 := of_decide_eq_true hok
      have hlt128 : ty0.alignOf < 2 ^ 128 := Nat.lt_trans hlt64 (by decide)
      have hck : checkTy (.scalar (BitVec.ofNat 128 ty0.alignOf)) .i64 = true :=
        checkTy_of_lt_width (ty := .i64) (by decide) (by rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt128]; exact hlt64)
      refine ⟨1, st.locals, hlm, hck, ?_⟩
      have hbv : BitVec.ofNat 64 (BitVec.ofNat 128 ty0.alignOf).toNat = BitVec.ofNat 64 ty0.alignOf := by
        rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt128]
      simp only [compileCoreExprLayout, wasmValOfTy, hbv] at hbody ⊢
      exact (fe_i64Const fe_nil) mod pre post st hbody hpc rfl hstack
  | .offsetOfE fs idx, ty, val, cov, pre, post, st, s0, hok, hty, hev, _, hlm, _, hbody, hpc, hstack => by
      simp only [typeOfExpr, Option.some.injEq] at hty; subst hty
      simp only [evalExpr, Option.map_eq_some_iff, Prod.mk.injEq] at hev
      obtain ⟨o, ho, rfl, rfl⟩ := hev
      simp only [runtimeExprOk, ho, decide_eq_true_eq] at hok
      have hlt128 : o < 2 ^ 128 := Nat.lt_trans hok (by decide)
      have hck : checkTy (.scalar (BitVec.ofNat 128 o)) .i64 = true :=
        checkTy_of_lt_width (ty := .i64) (by decide) (by rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt128]; exact hok)
      refine ⟨1, st.locals, hlm, hck, ?_⟩
      have hbv : BitVec.ofNat 64 (BitVec.ofNat 128 o).toNat = BitVec.ofNat 64 o := by
        rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt128]
      simp only [compileCoreExprLayout, ho, Option.getD_some, wasmValOfTy, hbv] at hbody ⊢
      exact (fe_i64Const fe_nil) mod pre post st hbody hpc rfl hstack
  | .loadE seg idxE ty0, ty, val, cov, pre, post, st, s0, hok, hty, hev, hpre, hlm, hmem, hbody, hpc, hstack => by
      simp only [typeOfExpr, Option.some.injEq] at hty; subst hty
      simp only [runtimeExprOk, Bool.and_eq_true] at hok
      obtain ⟨⟨hsv0, hidxTyOk⟩, hokIdx⟩ := hok
      cases hti : typeOfExpr scope idxE with
      | none => simp [hti] at hidxTyOk
      | some tyI =>
          rw [hti] at hidxTyOk; dsimp only at hidxTyOk
          simp only [evalExpr] at hev
          cases hevI : evalExpr kind slices env mem idxE with
          | none => simp [hevI] at hev
          | some pI =>
              obtain ⟨vI, cI⟩ := pI; rw [hevI] at hev; dsimp only at hev
              cases hscI : scalarOf vI with
              | none => simp [hscI] at hev
              | some bi =>
                  rw [hscI] at hev; simp only [Option.bind_some] at hev
                  have hvI := scalarOf_eq_some hscI; subst hvI
                  split at hev
                  · cases hlb : loadBytes kind mem { seg := seg, off := bi.toNat, len := ty0.sizeOf, isMut := false } slices with
                    | none => simp [hlb] at hev
                    | some bs =>
                        rw [hlb] at hev; simp only [Option.some.injEq, Prod.mk.injEq] at hev
                        obtain ⟨rfl, rfl⟩ := hev
                        have hib := loadBytes_some_inBounds hlb
                        have hbounds : bi.toNat + ty0.sizeOf ≤ segSizeOf L seg := by
                          unfold SliceRef.inBounds at hib; rw [hwf seg] at hib; exact of_decide_eq_true hib
                        have hbs_eq : bs = ofBytesList (((byteList (getSeg mem seg)).drop bi.toNat).take ty0.sizeOf) := by
                          unfold loadBytes at hlb
                          split at hlb
                          · injection hlb with h; exact h.symm
                          · cases hlb
                        obtain ⟨kI, lI, hlmI, hckI, hsI⟩ := stepN_evalExpr L hL optI32 vb mod kind slices scope env mem hnd hwf hvb hb32
                          idxE tyI (.scalar bi) cI pre
                          (idxToI32 (some tyI) ++ loadInstrFor ty0 (segBaseOf L seg) ++ post) st s0
                          hokIdx hti hevI hpre hlm hmem
                          (by simpa [compileCoreExprLayout, hti, List.append_assoc] using hbody) hpc hstack
                        let stI : WState := { st with
                          pc := pre.length + (compileCoreExprLayout L optI32 vb scope scope.length idxE).length,
                          locals := lI, stack := s0 ++ [wasmValOfTy tyI (.scalar bi)] }
                        have hsIdx := (flatExec_idxToI32 tyI bi lI s0 hidxTyOk hckI) mod
                          (pre ++ compileCoreExprLayout L optI32 vb scope scope.length idxE) (loadInstrFor ty0 (segBaseOf L seg) ++ post) stI
                          (by change mod.funcBodies.getD st.func [] = _; simpa [compileCoreExprLayout, hti, List.append_assoc] using hbody)
                          (by simp [stI]) rfl rfl
                        let stLd : WState := { stI with
                          pc := (pre ++ compileCoreExprLayout L optI32 vb scope scope.length idxE).length + (idxToI32 (some tyI)).length,
                          stack := s0 ++ [.i32 (BitVec.ofNat 32 bi.toNat)] }
                        obtain ⟨hckR, hsLd⟩ := stepN_loadInstrLayout L hL mod stLd
                          (pre ++ compileCoreExprLayout L optI32 vb scope scope.length idxE ++ idxToI32 (some tyI)) post seg ty0
                          mem bi.toNat s0 hwf hsv0 hbounds
                          (by change mod.funcBodies.getD st.func [] = _; simpa [compileCoreExprLayout, hti, List.append_assoc] using hbody)
                          (by simp [stLd, stI, List.length_append]; omega) rfl hmem
                        have htot := stepN_trans (stepN_trans hsI hsIdx) hsLd
                        rw [hbs_eq]
                        refine ⟨kI + (idxToI32 (some tyI)).length + (loadInstrFor ty0 (segBaseOf L seg)).length, lI, hlmI, hckR, ?_⟩
                        have hpc_e : (pre ++ compileCoreExprLayout L optI32 vb scope scope.length idxE ++ idxToI32 (some tyI)).length +
                            (loadInstrFor ty0 (segBaseOf L seg)).length =
                            pre.length + (compileCoreExprLayout L optI32 vb scope scope.length (.loadE seg idxE ty0)).length := by
                          simp [compileCoreExprLayout, hti, List.length_append]; omega
                        rw [← hpc_e]; exact htot
                  · cases hev
  | .binop ty0 op a b, ty, val, cov, pre, post, st, s0, hok, hty, hev, hpre, hlm, hmem, hbody, hpc, hstack => by
      simp only [typeOfExpr, Option.some.injEq] at hty; subst hty
      simp only [runtimeExprOk, Bool.and_eq_true, beq_iff_eq] at hok
      obtain ⟨⟨⟨⟨htyOp, hta⟩, htb⟩, hokA⟩, hokB⟩ := hok
      simp only [evalExpr] at hev
      cases hevA : evalExpr kind slices env mem a with
      | none => simp [hevA] at hev
      | some pA =>
          obtain ⟨vA, cA⟩ := pA; rw [hevA] at hev
          cases hevB : evalExpr kind slices env mem b with
          | none => simp [hevB] at hev
          | some pB =>
              obtain ⟨vB, cB⟩ := pB; rw [hevB] at hev; dsimp only at hev
              cases hscA : scalarOf vA with
              | none => simp [hscA] at hev
              | some ba =>
                  cases hscB : scalarOf vB with
                  | none => simp [hscA, hscB] at hev
                  | some bb =>
                      rw [hscA, hscB] at hev
                      have hvA := scalarOf_eq_some hscA
                      have hvB := scalarOf_eq_some hscB
                      subst hvA hvB
                      simp only [Option.some.injEq, Prod.mk.injEq] at hev
                      obtain ⟨rfl, rfl⟩ := hev
                      have henv : ∀ (i : Nat) (hi : i < scope.length),
                          ∃ v, envLookup env (scope[i]).1 = some v ∧ checkTy v (scope[i]).2 = true :=
                        fun i hi => by obtain ⟨v, hl, hc, _⟩ := hlm.2 i hi; exact ⟨v, hl, hc⟩
                      have hckA := evalExpr_checkTy kind slices scope env mem hnd henv a ty0 (.scalar ba) cA hokA hta hevA
                      have hckB := evalExpr_checkTy kind slices scope env mem hnd henv b ty0 (.scalar bb) cB hokB htb hevB
                      have hpres_lm : ∀ (locs' : List WVal), LocalsMatch scope env locs' →
                          locs'.length = st.locals.length ∧ ∀ j < scope.length, locs'[j]? = st.locals[j]? := by
                        intro locs' hlm'
                        refine ⟨hlm'.1.trans hlm.1.symm, fun j hj => ?_⟩
                        obtain ⟨v1, hl1, _, hloc1⟩ := hlm.2 j hj
                        obtain ⟨v2, hl2, _, hloc2⟩ := hlm'.2 j hj
                        rw [hl1] at hl2; injection hl2 with hv; subst hv; rw [hloc1, hloc2]
                      obtain ⟨k, locs', hlen, hpres, hstep⟩ := stepN_binopOpt optI32 scope vb kind slices env mem mod st pre post
                        (compileCoreExprLayout L optI32 vb scope scope.length a)
                        (compileCoreExprLayout L optI32 vb scope scope.length b) scope.length ty0 op a b ba bb cA cB s0
                        hpre (compileCoreExprLayout_balanced L optI32 vb scope scope.length a)
                        (compileCoreExprLayout_balanced L optI32 vb scope scope.length b)
                        htyOp hckA hckB (envTyped_of_localsMatch hnd hlm) hvb hevA hevB
                        (by rw [hlm.1]; omega) hb32 hbody hpc hstack
                        (fun preA postA stA hpreA hbdA hpcA hlA hmA hsA => by
                          have hlmA : LocalsMatch scope env stA.locals := hlA.symm ▸ hlm
                          obtain ⟨kA, lA, hlmA', _, hsA'⟩ := stepN_evalExpr L hL optI32 vb mod kind slices scope env mem hnd hwf hvb hb32
                            a ty0 (.scalar ba) cA preA postA stA s0
                            hokA hta hevA hpreA hlmA (hmA.trans hmem) hbdA hpcA hsA
                          have hp := hpres_lm lA hlmA'
                          exact ⟨kA, lA, hp.1, hp.2, hsA'⟩)
                        (fun preB postB stB sB hpreB hbdB hpcB hlB hprB hmB hsB => by
                          have hlmB : LocalsMatch scope env stB.locals := localsMatch_of_pres hlm hlB hprB
                          obtain ⟨kB, lB, hlmB', _, hsB'⟩ := stepN_evalExpr L hL optI32 vb mod kind slices scope env mem hnd hwf hvb hb32
                            b ty0 (.scalar bb) cB preB postB stB sB
                            hokB htb hevB hpreB hlmB (hmB.trans hmem) hbdB hpcB hsB
                          have hp := hpres_lm lB hlmB'
                          exact ⟨kB, lB, hp.1, hp.2, hsB'⟩)
                      exact ⟨k, locs', localsMatch_of_pres hlm hlen hpres, checkTy_evalBinop ty0 op ba bb htyOp, hstep⟩
  | .unop ty0 op a, ty, val, cov, pre, post, st, s0, hok, hty, hev, hpre, hlm, hmem, hbody, hpc, hstack => by
      simp only [typeOfExpr, Option.some.injEq] at hty; subst hty
      simp only [runtimeExprOk, Bool.and_eq_true, beq_iff_eq] at hok
      obtain ⟨⟨hs0, hta⟩, hokA⟩ := hok
      simp only [evalExpr] at hev
      cases hevA : evalExpr kind slices env mem a with
      | none => simp [hevA] at hev
      | some pA =>
          obtain ⟨vA, cA⟩ := pA; rw [hevA] at hev; dsimp only at hev
          cases hscA : scalarOf vA with
          | none => simp [hscA] at hev
          | some ba =>
              rw [hscA] at hev
              have hvA := scalarOf_eq_some hscA
              subst hvA
              simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at hev
              obtain ⟨rfl, rfl⟩ := hev
              have henv : ∀ (i : Nat) (hi : i < scope.length),
                  ∃ v, envLookup env (scope[i]).1 = some v ∧ checkTy v (scope[i]).2 = true :=
                fun i hi => by obtain ⟨v, hl, hc, _⟩ := hlm.2 i hi; exact ⟨v, hl, hc⟩
              have hckA := evalExpr_checkTy kind slices scope env mem hnd henv a ty0 (.scalar ba) cA hokA hta hevA
              have hpres_lm : ∀ (locs' : List WVal), LocalsMatch scope env locs' →
                  locs'.length = st.locals.length ∧ ∀ j < scope.length, locs'[j]? = st.locals[j]? := by
                intro locs' hlm'
                refine ⟨hlm'.1.trans hlm.1.symm, fun j hj => ?_⟩
                obtain ⟨v1, hl1, _, hloc1⟩ := hlm.2 j hj
                obtain ⟨v2, hl2, _, hloc2⟩ := hlm'.2 j hj
                rw [hl1] at hl2; injection hl2 with hv; subst hv; rw [hloc1, hloc2]
              obtain ⟨k, locs', hlen, hpres, hstep⟩ := stepN_unopCode mod st pre post
                (compileCoreExprLayout L optI32 vb scope scope.length a) scope.length ty0 op ba s0
                hpre (compileCoreExprLayout_balanced L optI32 vb scope scope.length a) hs0 hckA (by rw [hlm.1]; omega) hb32 hbody hpc hstack
                (fun preA postA stA sA hpreA hbdA hpcA hlA hprA hmA hsA => by
                  have hlmA : LocalsMatch scope env stA.locals := localsMatch_of_pres hlm hlA hprA
                  obtain ⟨kA, lA, hlmA', _, hsA'⟩ := stepN_evalExpr L hL optI32 vb mod kind slices scope env mem hnd hwf hvb hb32
                    a ty0 (.scalar ba) cA preA postA stA sA
                    hokA hta hevA hpreA hlmA (hmA.trans hmem) hbdA hpcA hsA
                  have hp := hpres_lm lA hlmA'
                  exact ⟨kA, lA, hp.1, hp.2, hsA'⟩)
              exact ⟨k, locs', localsMatch_of_pres hlm hlen hpres, checkTy_evalUnop ty0 op ba hs0, hstep⟩
  | .laneE op a b, ty, val, cov, pre, post, st, s0, hok, hty, hev, hpre, hlm, hmem, hbody, hpc, hstack => by
      have hty_eq : ty = laneResTy op := by
        cases op <;> simp [typeOfExpr, laneResTy] at hty ⊢ <;> exact hty.symm
      rw [hty_eq]
      simp only [evalExpr] at hev
      cases hevA : evalExpr kind slices env mem a with
      | none => simp [hevA] at hev
      | some pA =>
          obtain ⟨vA, cA⟩ := pA; rw [hevA] at hev
          cases hevB : evalExpr kind slices env mem b with
          | none => simp [hevB] at hev
          | some pB =>
              obtain ⟨vB, cB⟩ := pB; rw [hevB] at hev; dsimp only at hev
              cases hscA : scalarOf vA with
              | none => simp [hscA] at hev
              | some ba =>
                  cases hscB : scalarOf vB with
                  | none => simp [hscA, hscB] at hev
                  | some bb =>
                      rw [hscA, hscB] at hev
                      have hvA := scalarOf_eq_some hscA
                      have hvB := scalarOf_eq_some hscB
                      subst hvA hvB
                      simp only [Option.some.injEq, Prod.mk.injEq] at hev
                      obtain ⟨rfl, rfl⟩ := hev
                      have hparts : ∃ tyA tyB,
                          typeOfExpr scope a = some tyA ∧ typeOfExpr scope b = some tyB ∧
                          isScalarOrVecTy tyA = true ∧ isScalarOrVecTy tyB = true ∧
                          runtimeExprOk scope a = true ∧ runtimeExprOk scope b = true ∧
                          (match op with
                            | .satAdd8 | .satSub8 | .satUAdd8 | .satUSub8
                            | .satAdd16 | .satSub16 | .satUAdd16 | .satUSub16
                            | .swizzle | .dotI16 => tyA = .v128 ∧ tyB = .v128
                            | .shl8 | .shr8 | .shrS8 | .shl16 | .shr16 | .shrS16
                            | .insert8 _ | .insert16 _ | .popcnt8 | .extract8 _ | .extract16 _ => tyA = .v128
                            | .splat8 | .splat16 => True) := by
                        cases op
                        all_goals
                          simp only [runtimeExprOk, Bool.and_eq_true, beq_iff_eq] at hok
                          first
                          | exact ⟨.v128, .v128, hok.1.1.1, hok.1.1.2, rfl, rfl, hok.1.2, hok.2, ⟨rfl, rfl⟩⟩
                          | (cases htb : typeOfExpr scope b with
                             | none => simp [htb] at hok
                             | some tyB =>
                                 rw [htb] at hok
                                 first
                                 | exact ⟨.v128, tyB, hok.1.1.1, rfl, rfl, hok.1.1.2, hok.1.2, hok.2, rfl⟩
                                 | exact ⟨.v128, tyB, hok.1.1.1, rfl, rfl, hok.1.2, hok.1.1.2, hok.2, rfl⟩)
                          | (cases hta : typeOfExpr scope a with
                             | none => simp [hta] at hok
                             | some tyA =>
                                 cases htb : typeOfExpr scope b with
                                 | none => simp [hta, htb] at hok
                                 | some tyB =>
                                     rw [hta, htb] at hok
                                     exact ⟨tyA, tyB, rfl, rfl, hok.1.1.1, hok.1.2, hok.1.1.2, hok.2, trivial⟩)
                      obtain ⟨tyA, tyB, hta, htb, hsvA, hsvB, hokA, hokB, htyOk⟩ := hparts
                      have henv : ∀ (i : Nat) (hi : i < scope.length),
                          ∃ v, envLookup env (scope[i]).1 = some v ∧ checkTy v (scope[i]).2 = true :=
                        fun i hi => by obtain ⟨v, hl, hc, _⟩ := hlm.2 i hi; exact ⟨v, hl, hc⟩
                      have hckA := evalExpr_checkTy kind slices scope env mem hnd henv a tyA (.scalar ba) cA hokA hta hevA
                      have hckB := evalExpr_checkTy kind slices scope env mem hnd henv b tyB (.scalar bb) cB hokB htb hevB
                      have hpres_lm : ∀ (locs' : List WVal), LocalsMatch scope env locs' →
                          locs'.length = st.locals.length ∧ ∀ j < scope.length, locs'[j]? = st.locals[j]? := by
                        intro locs' hlm'
                        refine ⟨hlm'.1.trans hlm.1.symm, fun j hj => ?_⟩
                        obtain ⟨v1, hl1, _, hloc1⟩ := hlm.2 j hj
                        obtain ⟨v2, hl2, _, hloc2⟩ := hlm'.2 j hj
                        rw [hl1] at hl2; injection hl2 with hv; subst hv; rw [hloc1, hloc2]
                      simp only [compileCoreExprLayout, hta, htb] at hbody ⊢
                      obtain ⟨k, locs', hlen, hpres, hstep⟩ := stepN_laneOpt optI32 mod st pre post
                        (compileCoreExprLayout L optI32 vb scope scope.length a)
                        (compileCoreExprLayout L optI32 vb scope scope.length b) scope.length op tyA tyB ba bb s0
                        hpre (compileCoreExprLayout_balanced L optI32 vb scope scope.length a)
                        (compileCoreExprLayout_balanced L optI32 vb scope scope.length b)
                        hsvA hsvB hckA hckB (by cases op <;> exact htyOk) (by rw [hlm.1]; omega) hb32 hbody hpc hstack
                        (fun preA postA stA hpreA hbdA hpcA hlA hmA hsA => by
                          have hlmA : LocalsMatch scope env stA.locals := hlA.symm ▸ hlm
                          obtain ⟨kA, lA, hlmA', _, hsA'⟩ := stepN_evalExpr L hL optI32 vb mod kind slices scope env mem hnd hwf hvb hb32
                            a tyA (.scalar ba) cA preA postA stA s0
                            hokA hta hevA hpreA hlmA (hmA.trans hmem) hbdA hpcA hsA
                          have hp := hpres_lm lA hlmA'
                          exact ⟨kA, lA, hp.1, hp.2, hsA'⟩)
                        (fun preB postB stB sB hpreB hbdB hpcB hlB hprB hmB hsB => by
                          have hlmB : LocalsMatch scope env stB.locals := localsMatch_of_pres hlm hlB hprB
                          obtain ⟨kB, lB, hlmB', _, hsB'⟩ := stepN_evalExpr L hL optI32 vb mod kind slices scope env mem hnd hwf hvb hb32
                            b tyB (.scalar bb) cB preB postB stB sB
                            hokB htb hevB hpreB hlmB (hmB.trans hmem) hbdB hpcB hsB
                          have hp := hpres_lm lB hlmB'
                          exact ⟨kB, lB, hp.1, hp.2, hsB'⟩)
                      exact ⟨k, locs', localsMatch_of_pres hlm hlen hpres,
                        (by cases op <;> simpa [laneResTy] using checkTy_evalLane _ ba bb),
                        (by cases op <;> simpa [laneResTy] using hstep)⟩
  | .castE ty0 a, ty, val, cov, pre, post, st, s0, hok, hty, hev, hpre, hlm, hmem, hbody, hpc, hstack => by
      simp only [typeOfExpr, Option.some.injEq] at hty; subst hty
      simp only [runtimeExprOk, Bool.and_eq_true] at hok
      obtain ⟨⟨hdst, hsrcOk⟩, hokA⟩ := hok
      cases hta : typeOfExpr scope a with
      | none => simp [hta] at hsrcOk
      | some srcTy =>
          rw [hta] at hsrcOk; dsimp only at hsrcOk
          simp only [evalExpr] at hev
          cases hevA : evalExpr kind slices env mem a with
          | none => simp [hevA] at hev
          | some pA =>
              obtain ⟨vA, cA⟩ := pA; rw [hevA] at hev; dsimp only at hev
              cases hscA : scalarOf vA with
              | none => simp [hscA] at hev
              | some ba =>
                  rw [hscA] at hev; simp only [Option.bind_some] at hev
                  have hvA := scalarOf_eq_some hscA
                  subst hvA
                  cases hof : Val.ofTy ty0 ba with
                  | none => simp [hof] at hev
                  | some v' =>
                      rw [hof] at hev; simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at hev
                      obtain ⟨rfl, rfl⟩ := hev
                      let t64 := scope.length % 4294967296
                      let t32 := (scope.length + 1) % 4294967296
                      let tail : List AuditInstr :=
                        if ty0 == .void then [.drop_, .i32Const 0]
                        else match some srcTy, tyToWTy ty0 with
                          | some .i64, .i32 => [.i32WrapI64] ++ maskI32Instrs ty0
                          | some .i64, .i64 => []
                          | some .i64, .v128 => [.localSet t64, .v128Const 0, .localGet t64, .v128Replace64 0]
                          | some .v128, .i32 => [.v128Extract32 0] ++ maskI32Instrs ty0
                          | some .v128, .i64 => [.v128Extract64 0]
                          | some .v128, .v128 => []
                          | some _, .i32 => maskI32Instrs ty0
                          | some _, .i64 => [.i64ExtendI32S, .i64Const (BitVec.ofNat 64 (2 ^ 32 - 1)), .i64And]
                          | some _, .v128 => [.localSet t32, .v128Const 0, .localGet t32, .v128Replace32 0]
                          | none, _ => [.unreachable]
                      have hsh : compileCoreExprLayout L optI32 vb scope scope.length (.castE ty0 a) =
                          compileCoreExprLayout L optI32 vb scope scope.length a ++ tail := by
                        simp only [compileCoreExprLayout, hta, tail]
                        by_cases hv : (ty0 == .void) = true
                        · simp [hv]
                        · simp only [hv, Bool.false_eq_true, ↓reduceIte]
                          cases srcTy <;> cases tyToWTy ty0 <;> simp [t32, t64, List.append_assoc]
                      rw [hsh] at hbody ⊢
                      obtain ⟨kA, lA, hlmA, hckA, hsA⟩ := stepN_evalExpr L hL optI32 vb mod kind slices scope env mem hnd hwf hvb hb32
                        a srcTy (.scalar ba) cA pre (tail ++ post) st s0
                        hokA hta hevA hpre hlm hmem (by simpa [List.append_assoc] using hbody) hpc hstack
                      let stA : WState := { st with
                        pc := pre.length + (compileCoreExprLayout L optI32 vb scope scope.length a).length,
                        locals := lA, stack := s0 ++ [wasmValOfTy srcTy (.scalar ba)] }
                      obtain ⟨l', hl'l, hl'p, hfeT⟩ := flatExec_castTail scope.length srcTy ty0 ba v' lA s0
                        hsrcOk hdst hckA hof (by rw [hlmA.1]; omega) hb32
                      have hsT := hfeT mod (pre ++ compileCoreExprLayout L optI32 vb scope scope.length a) post stA
                        (by change mod.funcBodies.getD st.func [] = _; simpa [tail, List.append_assoc] using hbody)
                        (by simp [stA]) rfl rfl
                      have htot := stepN_trans hsA hsT
                      refine ⟨kA + tail.length, l', localsMatch_of_pres hlmA hl'l hl'p, checkTy_of_ofTy hof, ?_⟩
                      have hpc_e : (pre ++ compileCoreExprLayout L optI32 vb scope scope.length a).length + tail.length =
                          pre.length + (compileCoreExprLayout L optI32 vb scope scope.length a ++ tail).length := by
                        simp [List.length_append]; omega
                      rw [← hpc_e]; exact htot
  | .enumMk ty0 tag p, ty, val, cov, pre, post, st, s0, hok, hty, hev, hpre, hlm, hmem, hbody, hpc, hstack => by
      simp only [typeOfExpr, Option.some.injEq] at hty; subst hty
      simp only [evalExpr, Option.map_eq_some_iff, Prod.mk.injEq] at hev
      obtain ⟨⟨vp, cp⟩, hevP, rfl, rfl⟩ := hev
      cases ty0 with
      | enumTy n ps =>
          simp only [runtimeExprOk, Bool.and_eq_true, decide_eq_true_eq] at hok
          obtain ⟨⟨⟨htag, _⟩, hpt⟩, hokP⟩ := hok
          cases hfa : fieldAt ps tag with
          | none => simp [hfa] at hpt
          | some pt =>
              rw [hfa, beq_iff_eq] at hpt
              obtain ⟨kP, lP, hlmP, hckP, hsP⟩ := stepN_evalExpr L hL optI32 vb mod kind slices scope env mem hnd hwf hvb hb32
                p pt vp cp pre ([.drop_, .i32Const (BitVec.ofNat 32 tag)] ++ post)
                st s0 hokP hpt hevP hpre hlm hmem
                (by simpa [compileCoreExprLayout, List.append_assoc] using hbody) hpc hstack
              let stP : WState := { st with
                pc := pre.length + (compileCoreExprLayout L optI32 vb scope scope.length p).length,
                locals := lP, stack := s0 ++ [wasmValOfTy pt vp] }
              have hsT := (fe_drop (fe_i32Const fe_nil)) mod (pre ++ compileCoreExprLayout L optI32 vb scope scope.length p) post stP
                (by change mod.funcBodies.getD st.func [] = _; simpa [compileCoreExprLayout, List.append_assoc] using hbody)
                (by simp [stP]) rfl rfl
              have htot := stepN_trans hsP hsT
              have hckE : checkTy (.enumVal tag vp) (.enumTy n ps) = true := by
                change (match fieldAt ps tag with | some t => decide (tag < n) && checkTy vp t | none => false) = true
                simp [htag, hfa, hckP]
              refine ⟨kP + 2, lP, hlmP, hckE, ?_⟩
              have hpc_e : (pre ++ compileCoreExprLayout L optI32 vb scope scope.length p).length + 2 =
                  pre.length + (compileCoreExprLayout L optI32 vb scope scope.length (.enumMk (.enumTy n ps) tag p)).length := by
                simp [compileCoreExprLayout, List.length_append]; omega
              simp only [wasmValOfTy, ← hpc_e]; exact htot
      | _ => simp [runtimeExprOk] at hok
  | .structMk ty0 fs, ty, val, cov, pre, post, st, s0, hok, hty, hev, hpre, hlm, hmem, hbody, hpc, hstack => by
      simp only [typeOfExpr, Option.some.injEq] at hty; subst hty
      simp only [evalExpr, Option.map_eq_some_iff, Prod.mk.injEq] at hev
      obtain ⟨⟨vs, cs⟩, hevF, rfl, rfl⟩ := hev
      cases ty0 with
      | structTy ts =>
          obtain ⟨kF, lF, hlmF, hckF, hsF⟩ := stepN_evalExprDropList L hL optI32 vb mod kind slices scope env mem hnd hwf hvb hb32
            fs ts vs cs pre ([.i32Const 0] ++ post) st s0
            hok hevF hpre hlm hmem
            (by simpa [compileCoreExprLayout, List.append_assoc] using hbody) hpc hstack
          let stF : WState := { st with
            pc := pre.length + (compileCoreDropListLayout L optI32 vb scope scope.length fs).length, locals := lF, stack := s0 }
          have hsT := (fe_i32Const fe_nil) mod (pre ++ compileCoreDropListLayout L optI32 vb scope scope.length fs) post stF
            (by change mod.funcBodies.getD st.func [] = _; simpa [compileCoreExprLayout, List.append_assoc] using hbody)
            (by simp [stF]) rfl rfl
          have htot := stepN_trans hsF hsT
          have hckS : checkTy (.structVal (ValList.ofList vs)) (.structTy ts) = true := hckF
          refine ⟨kF + 1, lF, hlmF, hckS, ?_⟩
          have hpc_e : (pre ++ compileCoreDropListLayout L optI32 vb scope scope.length fs).length + 1 =
              pre.length + (compileCoreExprLayout L optI32 vb scope scope.length (.structMk (.structTy ts) fs)).length := by
            simp [compileCoreExprLayout, List.length_append]; omega
          simp only [wasmValOfTy, ← hpc_e]; exact htot
      | _ => simp [runtimeExprOk] at hok

theorem stepN_evalExprList (L : MemoryLayout) (hL : L.valid = true)
    (optI32 : Bool) (vb : VarBounds)
    (mod : AuditModule) (kind : FnKind)
    (slices : List SliceRef) (scope : Scope) (env : Env) (mem : Mem)
    (hnd : (scope.map Prod.fst).Nodup) (hwf : mem.WFLayout L)
    (hvb : optI32 = true → BoundsHold scope env vb)
    (hb32 : scope.length + 10 < 4294967296) :
    ∀ (es : ExprList) (params : List (String × Ty)) (vals : List Val) (cov : CovMask)
      (pre post : List AuditInstr) (st : WState) (s0 : List WVal),
      runtimeArgsTyped scope params es = true →
      evalExprList kind slices env mem es = some (vals, cov) →
      PreOk pre →
      LocalsMatch scope env st.locals →
      st.mem = wasmMemOfLayout L mem →
      mod.funcBodies.getD st.func [] = pre ++ compileCoreListLayout L optI32 vb scope scope.length es ++ post →
      st.pc = pre.length →
      st.stack = s0 →
      ∃ k locs',
        LocalsMatch scope env locs' ∧
        vals.length = params.length ∧
        (∀ i (hi : i < params.length), checkTy (vals.getD i .voidVal) (params[i]).2 = true) ∧
        stepN mod k st = some { st with
          pc := pre.length + (compileCoreListLayout L optI32 vb scope scope.length es).length,
          locals := locs',
          stack := s0 ++ List.zipWith (fun p v => wasmValOfTy p.2 v) params vals }
  | .nil, params, vals, cov, pre, post, st, s0, hok, hev, _, hlm, _, _, hpc, hstack => by
      cases params with
      | cons _ _ => simp [runtimeArgsTyped] at hok
      | nil =>
          simp only [evalExprList, Option.some.injEq, Prod.mk.injEq] at hev
          obtain ⟨rfl, rfl⟩ := hev
          refine ⟨0, st.locals, hlm, rfl, (fun _ hi => by cases hi), ?_⟩
          cases st; simp only [stepN, compileCoreListLayout, List.length_nil, Nat.add_zero,
            List.zipWith_nil_left, List.append_nil] at hpc hstack ⊢; subst hpc hstack; rfl
  | .cons e rest, params, vals, cov, pre, post, st, s0, hok, hev, hpre, hlm, hmem, hbody, hpc, hstack => by
      cases params with
      | nil => simp [runtimeArgsTyped] at hok
      | cons p ps =>
          simp only [runtimeArgsTyped, Bool.and_eq_true, beq_iff_eq] at hok
          obtain ⟨⟨hte, hokE⟩, hokR⟩ := hok
          simp only [evalExprList] at hev
          cases h1 : evalExpr kind slices env mem e with
          | none => simp [h1] at hev
          | some p1 =>
              cases h2 : evalExprList kind slices env mem rest with
              | none => simp [h1, h2] at hev
              | some p2 =>
                  rw [h1, h2] at hev; simp only [Option.some.injEq, Prod.mk.injEq] at hev
                  obtain ⟨rfl, rfl⟩ := hev
                  obtain ⟨k1, l1, hlm1, hck1, hs1⟩ := stepN_evalExpr L hL optI32 vb mod kind slices scope env mem hnd hwf hvb hb32
                    e p.2 p1.1 p1.2 pre (compileCoreListLayout L optI32 vb scope scope.length rest ++ post) st s0
                    hokE hte h1 hpre hlm hmem
                    (by simpa [compileCoreListLayout, List.append_assoc] using hbody) hpc hstack
                  let st1 : WState := { st with
                    pc := pre.length + (compileCoreExprLayout L optI32 vb scope scope.length e).length,
                    locals := l1, stack := s0 ++ [wasmValOfTy p.2 p1.1] }
                  obtain ⟨k2, l2, hlm2, hlen2, hck2, hs2⟩ := stepN_evalExprList L hL optI32 vb mod kind slices scope env mem hnd hwf hvb hb32
                    rest ps p2.1 p2.2 (pre ++ compileCoreExprLayout L optI32 vb scope scope.length e) post st1 (s0 ++ [wasmValOfTy p.2 p1.1])
                    hokR h2 (preOk_append_balanced hpre (compileCoreExprLayout_balanced L optI32 vb scope scope.length e)) hlm1 hmem
                    (by change mod.funcBodies.getD st.func [] = _; simpa [compileCoreListLayout, List.append_assoc] using hbody)
                    (by simp [st1]) rfl
                  refine ⟨k1 + k2, l2, hlm2, by simp [hlen2], ?_, ?_⟩
                  · intro i hi; cases i with
                    | zero => simpa using hck1
                    | succ i' => simpa using hck2 i' (by simp at hi; omega)
                  · have htot := stepN_trans hs1 hs2
                    have hpc_e : (pre ++ compileCoreExprLayout L optI32 vb scope scope.length e).length + (compileCoreListLayout L optI32 vb scope scope.length rest).length =
                        pre.length + (compileCoreListLayout L optI32 vb scope scope.length (.cons e rest)).length := by
                      simp [compileCoreListLayout, List.length_append]; omega
                    have hst_e : s0 ++ [wasmValOfTy p.2 p1.1] ++ List.zipWith (fun p v => wasmValOfTy p.2 v) ps p2.1 =
                        s0 ++ List.zipWith (fun p v => wasmValOfTy p.2 v) (p :: ps) (p1.1 :: p2.1) := by
                      simp [List.append_assoc]
                    rw [← hpc_e, ← hst_e]; exact htot

theorem stepN_evalExprDropList (L : MemoryLayout) (hL : L.valid = true)
    (optI32 : Bool) (vb : VarBounds)
    (mod : AuditModule) (kind : FnKind)
    (slices : List SliceRef) (scope : Scope) (env : Env) (mem : Mem)
    (hnd : (scope.map Prod.fst).Nodup) (hwf : mem.WFLayout L)
    (hvb : optI32 = true → BoundsHold scope env vb)
    (hb32 : scope.length + 10 < 4294967296) :
    ∀ (es : ExprList) (ts : TyList) (vals : List Val) (cov : CovMask)
      (pre post : List AuditInstr) (st : WState) (s0 : List WVal),
      runtimeExprListTyped scope ts es = true →
      evalExprList kind slices env mem es = some (vals, cov) →
      PreOk pre →
      LocalsMatch scope env st.locals →
      st.mem = wasmMemOfLayout L mem →
      mod.funcBodies.getD st.func [] = pre ++ compileCoreDropListLayout L optI32 vb scope scope.length es ++ post →
      st.pc = pre.length →
      st.stack = s0 →
      ∃ k locs',
        LocalsMatch scope env locs' ∧
        checkValList (ValList.ofList vals) ts = true ∧
        stepN mod k st = some { st with
          pc := pre.length + (compileCoreDropListLayout L optI32 vb scope scope.length es).length,
          locals := locs',
          stack := s0 }
  | .nil, ts, vals, cov, pre, post, st, s0, hok, hev, _, hlm, _, _, hpc, hstack => by
      cases ts with
      | cons _ _ => simp [runtimeExprListTyped] at hok
      | nil =>
          simp only [evalExprList, Option.some.injEq, Prod.mk.injEq] at hev
          obtain ⟨rfl, rfl⟩ := hev
          refine ⟨0, st.locals, hlm, rfl, ?_⟩
          cases st; simp only [stepN, compileCoreDropListLayout, List.length_nil, Nat.add_zero] at hpc hstack ⊢
          subst hpc hstack; rfl
  | .cons e rest, ts, vals, cov, pre, post, st, s0, hok, hev, hpre, hlm, hmem, hbody, hpc, hstack => by
      cases ts with
      | nil => simp [runtimeExprListTyped] at hok
      | cons t ts' =>
          simp only [runtimeExprListTyped, Bool.and_eq_true, beq_iff_eq] at hok
          obtain ⟨⟨hte, hokE⟩, hokR⟩ := hok
          simp only [evalExprList] at hev
          cases h1 : evalExpr kind slices env mem e with
          | none => simp [h1] at hev
          | some p1 =>
              cases h2 : evalExprList kind slices env mem rest with
              | none => simp [h1, h2] at hev
              | some p2 =>
                  rw [h1, h2] at hev; simp only [Option.some.injEq, Prod.mk.injEq] at hev
                  obtain ⟨rfl, rfl⟩ := hev
                  obtain ⟨k1, l1, hlm1, hck1, hs1⟩ := stepN_evalExpr L hL optI32 vb mod kind slices scope env mem hnd hwf hvb hb32
                    e t p1.1 p1.2 pre ([.drop_] ++ compileCoreDropListLayout L optI32 vb scope scope.length rest ++ post) st s0
                    hokE hte h1 hpre hlm hmem
                    (by simpa [compileCoreDropListLayout, List.append_assoc] using hbody) hpc hstack
                  let st1 : WState := { st with
                    pc := pre.length + (compileCoreExprLayout L optI32 vb scope scope.length e).length,
                    locals := l1, stack := s0 ++ [wasmValOfTy t p1.1] }
                  have hsDrop := (fe_drop fe_nil) mod (pre ++ compileCoreExprLayout L optI32 vb scope scope.length e)
                    (compileCoreDropListLayout L optI32 vb scope scope.length rest ++ post) st1
                    (by change mod.funcBodies.getD st.func [] = _; simpa [compileCoreDropListLayout, List.append_assoc] using hbody)
                    (by simp [st1]) rfl rfl
                  let st2 : WState := { st1 with
                    pc := (pre ++ compileCoreExprLayout L optI32 vb scope scope.length e).length + 1, stack := s0 }
                  obtain ⟨k2, l2, hlm2, hck2, hs2⟩ := stepN_evalExprDropList L hL optI32 vb mod kind slices scope env mem hnd hwf hvb hb32
                    rest ts' p2.1 p2.2 (pre ++ compileCoreExprLayout L optI32 vb scope scope.length e ++ [.drop_]) post st2 s0
                    hokR h2 (preOk_append_balanced (preOk_append_balanced hpre (compileCoreExprLayout_balanced L optI32 vb scope scope.length e)) (.flat AuditInstr.drop_ trivial))
                    hlm1 hmem
                    (by change mod.funcBodies.getD st.func [] = _; simpa [compileCoreDropListLayout, List.append_assoc] using hbody)
                    (by simp [st2, List.length_append]; omega) rfl
                  refine ⟨k1 + 1 + k2, l2, hlm2, ?_, ?_⟩
                  · change (checkTy p1.1 t && checkValList (ValList.ofList p2.1) ts') = true
                    simp [hck1, hck2]
                  · have htot := stepN_trans (stepN_trans hs1 hsDrop) hs2
                    have hpc_e : (pre ++ compileCoreExprLayout L optI32 vb scope scope.length e ++ [AuditInstr.drop_]).length +
                        (compileCoreDropListLayout L optI32 vb scope scope.length rest).length =
                        pre.length + (compileCoreDropListLayout L optI32 vb scope scope.length (.cons e rest)).length := by
                      simp [compileCoreDropListLayout, List.length_append]; omega
                    rw [← hpc_e]; exact htot
end

/-! ## 7. Statement simulation, function calls, and `compileDev_sound` / `compileDev_sound_step` -/

theorem envLookup_nodup_getElem : ∀ (l : List (String × Val)),
    (l.map Prod.fst).Nodup →
    ∀ (i : Nat) (hi : i < l.length),
      envLookup l (l[i]).1 = some (l[i]).2
  | [], _, _, hi => by cases hi
  | (k, v) :: rest, hnd, 0, _ => by simp [envLookup]
  | (k, v) :: rest, hnd, i + 1, hi => by
      have hi' : i < rest.length := by simp at hi; omega
      simp only [List.map_cons, List.nodup_cons] at hnd
      simp only [List.getElem_cons_succ, envLookup, List.find?]
      have hne : (k == (rest[i]'hi').1) = false := by
        rw [beq_eq_false_iff_ne]; intro heq
        exact hnd.1 (heq ▸ List.mem_map.mpr ⟨rest[i]'hi', List.getElem_mem hi', rfl⟩)
      rw [hne]; exact envLookup_nodup_getElem rest hnd.2 i hi'

theorem envOfParams_map_fst : ∀ (ps : List (String × Ty)) (args : List Val),
    (envOfParams ps args).map Prod.fst = ps.map Prod.fst
  | [], _ => rfl
  | _ :: ps, [] => by simp [envOfParams, envOfParams_map_fst ps []]
  | _ :: ps, _ :: vs => by simp [envOfParams, envOfParams_map_fst ps vs]

theorem envOfParams_length (ps : List (String × Ty)) (args : List Val) :
    (envOfParams ps args).length = ps.length := by
  have := congrArg List.length (envOfParams_map_fst ps args)
  simpa using this

theorem envOfParams_getElem_nil : ∀ (ps : List (String × Ty)) (i : Nat) (hi : i < ps.length),
    (envOfParams ps [])[i]'(by rw [envOfParams_length]; exact hi) =
      ((ps[i]).1, zeroValOfTy (ps[i]).2)
  | [], _, hi => by cases hi
  | _ :: _, 0, _ => rfl
  | _ :: ps, i + 1, hi => envOfParams_getElem_nil ps i (by simp at hi; omega)

theorem envOfParams_getElem_args : ∀ (ps : List (String × Ty)) (args : List Val),
    args.length = ps.length →
    ∀ (i : Nat) (hi : i < ps.length),
      (envOfParams ps args)[i]'(by rw [envOfParams_length]; exact hi) =
        ((ps[i]).1, args.getD i .voidVal)
  | [], [], _, _, hi => by cases hi
  | _ :: _, [], hlen, _, _ => by simp at hlen
  | [], _ :: _, hlen, _, _ => by simp at hlen
  | _ :: _, _ :: _, _, 0, _ => rfl
  | (_, _) :: ps, _ :: vs, hlen, i + 1, hi => by
      simp only [List.length_cons, Nat.add_right_cancel_iff] at hlen
      simpa [envOfParams] using envOfParams_getElem_args ps vs hlen i (by simp at hi; omega)

theorem localsMatch_envInit_args (f : CoreFn) (args : List Val)
    (hnd : ((f.params ++ f.locals).map Prod.fst).Nodup)
    (hval : ∀ p ∈ f.params ++ f.locals, isValueTy p.2 = true)
    (hlen : args.length = f.params.length)
    (hck : ∀ i (hi : i < f.params.length), checkTy (args.getD i .voidVal) (f.params[i]).2 = true) :
    LocalsMatch (f.params ++ f.locals) (envInit f args)
      (List.zipWith (fun p a => wasmValOfTy p.2 a) f.params args ++
        (f.locals.map (fun p => tyToWTy p.2) ++ scratchLocalTys).map WVal.zeroOf) := by
  have hlen_w : (List.zipWith (fun p a => wasmValOfTy p.2 a) f.params args).length = f.params.length := by
    simp [hlen]
  have hfst : (envInit f args).map Prod.fst = (f.params ++ f.locals).map Prod.fst := by
    simp [envInit, List.map_append, envOfParams_map_fst, List.map_map, Function.comp_def]
  have hnd_env : ((envInit f args).map Prod.fst).Nodup := hfst ▸ hnd
  have helen : (envInit f args).length = (f.params ++ f.locals).length := by
    simp [envInit, envOfParams_length]
  refine ⟨by simp [hlen_w, scratchLocalTys]; omega, ?_⟩
  intro i hi
  have hlu := envLookup_nodup_getElem (envInit f args) hnd_env i (by omega)
  by_cases hp : i < f.params.length
  · have hsc : (f.params ++ f.locals)[i] = f.params[i] := List.getElem_append_left hp
    have hei : (envInit f args)[i]'(by omega) = ((f.params[i]).1, args.getD i .voidVal) := by
      simp only [envInit]
      rw [List.getElem_append_left (by rw [envOfParams_length]; exact hp)]
      exact envOfParams_getElem_args f.params args hlen i hp
    rw [hei] at hlu
    refine ⟨args.getD i .voidVal, by rw [hsc]; exact hlu, by rw [hsc]; exact hck i hp, ?_⟩
    rw [hsc, List.getElem?_append_left (by omega),
      List.getElem?_eq_getElem (by omega), List.getElem_zipWith]
    have hgd : args.getD i .voidVal = args[i]'(by omega) := by
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by omega)]; rfl
    rw [hgd]
  · have hj : i - f.params.length < f.locals.length := by simp at hi; omega
    have hsc : (f.params ++ f.locals)[i] = f.locals[i - f.params.length] :=
      List.getElem_append_right (by omega)
    have hei : (envInit f args)[i]'(by omega) =
        ((f.locals[i - f.params.length]).1, zeroValOfTy (f.locals[i - f.params.length]).2) := by
      simp only [envInit]
      rw [List.getElem_append_right (by rw [envOfParams_length]; omega)]
      simp only [envOfParams_length, List.getElem_map]
    rw [hei] at hlu
    have hvt : isValueTy (f.locals[i - f.params.length]).2 = true :=
      hval _ (List.mem_append_right _ (List.getElem_mem hj))
    refine ⟨zeroValOfTy (f.locals[i - f.params.length]).2,
      by rw [hsc]; exact hlu,
      by rw [hsc]; exact checkTy_zeroValOfTy _ hvt, ?_⟩
    rw [hsc, List.getElem?_append_right (by omega), hlen_w,
      List.getElem?_map, List.getElem?_append_left (by simp; omega),
      List.getElem?_map, List.getElem?_eq_getElem hj, Option.map_some, Option.map_some,
      wasmValOfTy_zeroValOfTy]

theorem localsMatch_envInit_nil (f : CoreFn)
    (hnd : ((f.params ++ f.locals).map Prod.fst).Nodup)
    (hval : ∀ p ∈ f.params ++ f.locals, isValueTy p.2 = true) :
    LocalsMatch (f.params ++ f.locals) (envInit f [])
      (f.params.map (fun p => WVal.zeroOf (tyToWTy p.2)) ++
        (f.locals.map (fun p => tyToWTy p.2) ++ scratchLocalTys).map WVal.zeroOf) := by
  have hfst : (envInit f []).map Prod.fst = (f.params ++ f.locals).map Prod.fst := by
    simp [envInit, List.map_append, envOfParams_map_fst, List.map_map, Function.comp_def]
  have hnd_env : ((envInit f []).map Prod.fst).Nodup := hfst ▸ hnd
  have helen : (envInit f []).length = (f.params ++ f.locals).length := by
    simp [envInit, envOfParams_length]
  refine ⟨by simp [scratchLocalTys]; omega, ?_⟩
  intro i hi
  have hlu := envLookup_nodup_getElem (envInit f []) hnd_env i (by omega)
  by_cases hp : i < f.params.length
  · have hsc : (f.params ++ f.locals)[i] = f.params[i] := List.getElem_append_left hp
    have hei : (envInit f [])[i]'(by omega) = ((f.params[i]).1, zeroValOfTy (f.params[i]).2) := by
      simp only [envInit]
      rw [List.getElem_append_left (by rw [envOfParams_length]; exact hp)]
      exact envOfParams_getElem_nil f.params i hp
    rw [hei] at hlu
    have hvt : isValueTy (f.params[i]).2 = true :=
      hval _ (List.mem_append_left _ (List.getElem_mem hp))
    refine ⟨zeroValOfTy (f.params[i]).2,
      by rw [hsc]; exact hlu,
      by rw [hsc]; exact checkTy_zeroValOfTy _ hvt, ?_⟩
    rw [hsc, List.getElem?_append_left (by simp; omega), List.getElem?_map,
      List.getElem?_eq_getElem hp, Option.map_some, wasmValOfTy_zeroValOfTy]
  · have hj : i - f.params.length < f.locals.length := by simp at hi; omega
    have hsc : (f.params ++ f.locals)[i] = f.locals[i - f.params.length] :=
      List.getElem_append_right (by omega)
    have hei : (envInit f [])[i]'(by omega) =
        ((f.locals[i - f.params.length]).1, zeroValOfTy (f.locals[i - f.params.length]).2) := by
      simp only [envInit]
      rw [List.getElem_append_right (by rw [envOfParams_length]; omega)]
      simp only [envOfParams_length, List.getElem_map]
    rw [hei] at hlu
    have hvt : isValueTy (f.locals[i - f.params.length]).2 = true :=
      hval _ (List.mem_append_right _ (List.getElem_mem hj))
    refine ⟨zeroValOfTy (f.locals[i - f.params.length]).2,
      by rw [hsc]; exact hlu,
      by rw [hsc]; exact checkTy_zeroValOfTy _ hvt, ?_⟩
    rw [hsc, List.getElem?_append_right (by simp; omega), List.length_map,
      List.getElem?_map, List.getElem?_append_left (by simp; omega),
      List.getElem?_map, List.getElem?_eq_getElem hj, Option.map_some, Option.map_some,
      wasmValOfTy_zeroValOfTy]

theorem boundsHold_initFnBounds (f : CoreFn) (args : List Val)
    (hnd : ((f.params ++ f.locals).map Prod.fst).Nodup) :
    BoundsHold (f.params ++ f.locals) (envInit f args) (initFnBounds f) := by
  intro x lo hi hlu
  have hmem := vbLookup_mem (initFnBounds f) x (lo, hi) hlu
  unfold initFnBounds at hmem
  obtain ⟨⟨nx, tyx⟩, hp_mem, hfm⟩ := List.mem_filterMap.mp hmem
  by_cases hc : (tyx == .i32 && scopeTy (f.params ++ f.locals) nx == some .i32) = true
  · simp only [hc, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hfm
    obtain ⟨rfl, rfl, rfl⟩ := hfm
    simp only [Bool.and_eq_true, beq_iff_eq] at hc
    obtain ⟨rfl, hsty⟩ := hc
    obtain ⟨j, hj, hget⟩ := List.mem_iff_getElem.mp hp_mem
    have hfst : (envInit f args).map Prod.fst = (f.params ++ f.locals).map Prod.fst := by
      simp [envInit, List.map_append, envOfParams_map_fst, List.map_map, Function.comp_def]
    have hnd_env : ((envInit f args).map Prod.fst).Nodup := hfst ▸ hnd
    have helen : (envInit f args).length = f.params.length + f.locals.length := by
      simp [envInit, envOfParams_length]
    have hi_lt : f.params.length + j < (envInit f args).length := by omega
    have hlu_env := envLookup_nodup_getElem (envInit f args) hnd_env (f.params.length + j) hi_lt
    have hei : (envInit f args)[f.params.length + j]'hi_lt = (nx, zeroValOfTy .i32) := by
      simp only [envInit]
      rw [List.getElem_append_right (by rw [envOfParams_length]; omega)]
      simp only [envOfParams_length, Nat.add_sub_cancel_left, List.getElem_map, hget]
    rw [hei] at hlu_env
    refine ⟨hsty, 0, hlu_env, by decide, by decide, by decide⟩
  · have hcf : (tyx == .i32 && scopeTy (f.params ++ f.locals) nx == some .i32) = false :=
      Bool.eq_false_iff.mpr hc
    simp only [hcf, Bool.false_eq_true, ↓reduceIte] at hfm
    cases hfm

def compileDevFnTab (prog : CoreProg) : List (String × Nat) :=
  (List.range prog.fns.length).map (fun i => ((prog.fns.getD i default).name, i))

theorem fnIdxOf_range_nodup (fns : List CoreFn) (hnd : (fns.map CoreFn.name).Nodup)
    (i : Nat) (hi : i < fns.length) :
    fnIdxOf ((List.range fns.length).map (fun j => ((fns.getD j default).name, j))) (fns[i]).name = some i := by
  have hgen : ∀ (k : Nat) (hk : k ≤ fns.length), i < k →
      fnIdxOf ((List.range k).map (fun j => ((fns.getD j default).name, j))) (fns[i]).name = some i := by
    intro k
    induction k with
    | zero => intro _ hlt; omega
    | succ k ih =>
        intro hk hlt
        rw [List.range_succ, List.map_append, List.map_singleton]
        have happend : ∀ (xs ys : List (String × Nat)) (nm : String),
            fnIdxOf (xs ++ ys) nm = match fnIdxOf xs nm with | some r => some r | none => fnIdxOf ys nm := by
          intro xs ys nm; induction xs with
          | nil => rfl
          | cons p xs' ihx =>
              simp only [List.cons_append, fnIdxOf]
              by_cases he : (p.1 == nm) = true
              · simp [he]
              · simp [he, ihx]
        rw [happend]
        by_cases hik : i < k
        · rw [ih (by omega) hik]
        · have heq : i = k := by omega
          subst heq
          have hnone : fnIdxOf ((List.range i).map (fun j => ((fns.getD j default).name, j))) (fns[i]).name = none := by
            have hnot : ∀ (m : Nat), m ≤ i →
                fnIdxOf ((List.range m).map (fun j => ((fns.getD j default).name, j))) (fns[i]).name = none := by
              intro m; induction m with
              | zero => intro _; rfl
              | succ m ihm =>
                  intro hm
                  rw [List.range_succ, List.map_append, List.map_singleton, happend, ihm (by omega)]
                  simp only [fnIdxOf]
                  have hgd : fns.getD m default = fns[m]'(by omega) := by
                    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by omega)]; rfl
                  rw [hgd]
                  have hne : ((fns[m]'(by omega)).name == (fns[i]).name) = false := by
                    rw [beq_eq_false_iff_ne]; intro heq
                    have hinj := nodup_getElem_inj hnd (i := m) (j := i) (by simp; omega) (by simp; omega)
                      (by simpa using heq)
                    omega
                  simp [hne]
            exact hnot i (Nat.le_refl _)
          rw [hnone]
          simp [fnIdxOf, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi]
  exact hgen fns.length (Nat.le_refl _) hi

theorem find?_eq_some_mem_pred {α : Type} (p : α → Bool) :
    ∀ {l : List α} {x : α}, l.find? p = some x → x ∈ l ∧ p x = true
  | [], _, h => by cases h
  | a :: rest, x, h => by
      simp only [List.find?] at h
      cases hpa : p a with
      | true =>
          rw [hpa] at h; injection h with h; subst h
          exact ⟨List.mem_cons_self, hpa⟩
      | false =>
          rw [hpa] at h
          obtain ⟨hm, hp⟩ := find?_eq_some_mem_pred p h
          exact ⟨List.mem_cons_of_mem _ hm, hp⟩

theorem lookupFn_getElem_nodup (prog : CoreProg) (hnd : (prog.fns.map CoreFn.name).Nodup)
    (name : String) (callee : CoreFn) (hlu : lookupFn prog name = some callee) :
    ∃ (fIdx : Nat) (hi : fIdx < prog.fns.length),
      prog.fns[fIdx] = callee ∧ fnIdxOf (compileDevFnTab prog) name = some fIdx := by
  have hmem : callee ∈ prog.fns ∧ callee.name = name := by
    unfold lookupFn at hlu
    obtain ⟨hm, hb⟩ := find?_eq_some_mem_pred _ hlu
    exact ⟨hm, beq_iff_eq.mp hb⟩
  obtain ⟨fIdx, hi, heq⟩ := List.mem_iff_getElem.mp hmem.1
  refine ⟨fIdx, hi, heq, ?_⟩
  have hnm : (prog.fns[fIdx]).name = name := by rw [heq, hmem.2]
  rw [← hnm]; exact fnIdxOf_range_nodup prog.fns hnd fIdx hi

theorem export_find_compileDevLayout (L : MemoryLayout) (optI32 : Bool) (prog : CoreProg)
    (hnd : (prog.fns.map (fun f => sanitizeExportName f.name)).Nodup)
    (fIdx : Nat) (hi : fIdx < prog.fns.length) :
    ((compileDevLayout L optI32 prog).exports.find? (fun e => e.1 == sanitizeExportName (prog.fns[fIdx]).name)).map Prod.snd =
      some fIdx := by
  simp only [compileDevLayout]
  have hgen : ∀ (k : Nat) (hk : k ≤ prog.fns.length), fIdx < k →
      (((List.range k).map (fun j => (sanitizeExportName (prog.fns.getD j default).name, j))).find?
        (fun e => e.1 == sanitizeExportName (prog.fns[fIdx]).name)).map Prod.snd = some fIdx := by
    intro k; induction k with
    | zero => intro _ hlt; omega
    | succ k ih =>
        intro hk hlt
        rw [List.range_succ, List.map_append, List.map_singleton, List.find?_append]
        by_cases hik : fIdx < k
        · cases h1 : ((List.range k).map (fun j => (sanitizeExportName (prog.fns.getD j default).name, j))).find?
              (fun e => e.1 == sanitizeExportName (prog.fns[fIdx]).name) with
          | none =>
              have := ih (by omega) hik; rw [h1] at this; cases this
          | some p =>
              have := ih (by omega) hik; rw [h1] at this
              simpa [Option.or_some] using this
        · have heq : fIdx = k := by omega
          subst heq
          have hnone : ((List.range fIdx).map (fun j => (sanitizeExportName (prog.fns.getD j default).name, j))).find?
              (fun e => e.1 == sanitizeExportName (prog.fns[fIdx]).name) = none := by
            rw [List.find?_eq_none]
            intro p hp
            obtain ⟨j, hjr, rfl⟩ := List.mem_map.mp hp
            have hjl : j < fIdx := List.mem_range.mp hjr
            have hgd : prog.fns.getD j default = prog.fns[j]'(by omega) := by
              rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by omega)]; rfl
            rw [hgd]
            intro hbeq
            have heq := beq_iff_eq.mp hbeq
            have hinj := nodup_getElem_inj hnd (i := j) (j := fIdx) (by simp; omega) (by simp; omega)
              (by simpa using heq)
            omega
          rw [hnone]
          simp [List.find?, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi]
  exact hgen prog.fns.length (Nat.le_refl _) hi

theorem export_find_compileDev (prog : CoreProg)
    (hnd : (prog.fns.map (fun f => sanitizeExportName f.name)).Nodup)
    (fIdx : Nat) (hi : fIdx < prog.fns.length) :
    ((compileDev prog).exports.find? (fun e => e.1 == sanitizeExportName (prog.fns[fIdx]).name)).map Prod.snd =
      some fIdx :=
  export_find_compileDevLayout MemoryLayout.defaultMicro false prog hnd fIdx hi

theorem le_list_sum_of_mem : ∀ {l : List Nat} {x : Nat}, x ∈ l → x ≤ l.sum
  | [], _, h => by cases h
  | a :: rest, x, h => by
      simp only [List.mem_cons] at h
      simp only [List.sum_cons]
      rcases h with rfl | h
      · omega
      · have := le_list_sum_of_mem h; omega

theorem progSize_fn_bound_layout (bound : Nat) (prog : CoreProg) (hsz : progSize prog ≤ bound)
    (f : CoreFn) (hf : f ∈ prog.fns) :
    1 + f.params.length + f.locals.length + f.name.toList.length + stmtSize2 f.body ≤ bound := by
  have hle : (1 + f.params.length + f.locals.length + f.name.toList.length + stmtSize2 f.body) ≤
      (prog.fns.map (fun f =>
        1 + f.params.length + f.locals.length + f.name.toList.length + stmtSize2 f.body)).sum :=
    le_list_sum_of_mem (List.mem_map.mpr ⟨f, hf, rfl⟩)
  unfold progSize at hsz; omega

theorem progSize_fn_bound (prog : CoreProg) (hsz : progSize prog ≤ 1000)
    (f : CoreFn) (hf : f ∈ prog.fns) :
    1 + f.params.length + f.locals.length + f.name.toList.length + stmtSize2 f.body ≤ 1000 :=
  progSize_fn_bound_layout 1000 prog hsz f hf

theorem progSize_fns_len_layout (bound : Nat) (prog : CoreProg) (hsz : progSize prog ≤ bound) :
    prog.fns.length ≤ bound := by
  have hge : ∀ (l : List CoreFn), l.length ≤
      (l.map (fun f =>
        1 + f.params.length + f.locals.length + f.name.toList.length + stmtSize2 f.body)).sum := by
    intro l; induction l with
    | nil => simp
    | cons f rest ih => simp; omega
  have := hge prog.fns; unfold progSize at hsz; omega

theorem progSize_fns_len (prog : CoreProg) (hsz : progSize prog ≤ 1000) :
    prog.fns.length ≤ 1000 :=
  progSize_fns_len_layout 1000 prog hsz

mutual
def stmtNestDepth : CoreStmt → Nat
  | .seq a b => max (stmtNestDepth a) (stmtNestDepth b)
  | .ifStmt _ t e => 1 + max (stmtNestDepth t) (stmtNestDepth e)
  | .whileStmt _ b => stmtNestDepth b
  | .matchStmt _ arms d => armsNestDepth arms (stmtNestDepth d)
  | .catchBreak b ob => 1 + max (stmtNestDepth b) (stmtNestDepth ob)
  | _ => 0

def armsNestDepth : ArmList → Nat → Nat
  | .nil, d => d
  | .cons _ b rest, d => 1 + max (stmtNestDepth b) (armsNestDepth rest d)
end

mutual
theorem stmtNestDepth_le_size2 : ∀ s : CoreStmt, stmtNestDepth s ≤ stmtSize2 s
  | .seq a b => by
      have ha := stmtNestDepth_le_size2 a; have hb := stmtNestDepth_le_size2 b
      simp only [stmtNestDepth, stmtSize2, Nat.max_def]; split <;> omega
  | .ifStmt _ t e => by
      have ht := stmtNestDepth_le_size2 t; have he := stmtNestDepth_le_size2 e
      simp only [stmtNestDepth, stmtSize2, Nat.max_def]; split <;> omega
  | .whileStmt _ b => by
      have hb := stmtNestDepth_le_size2 b
      simp only [stmtNestDepth, stmtSize2]; omega
  | .matchStmt _ arms d => by
      have ha := armsNestDepth_le_size2 arms (stmtNestDepth d)
      have hd := stmtNestDepth_le_size2 d
      simp only [stmtNestDepth, stmtSize2]; omega
  | .catchBreak b ob => by
      have hb := stmtNestDepth_le_size2 b; have ho := stmtNestDepth_le_size2 ob
      simp only [stmtNestDepth, stmtSize2, Nat.max_def]; split <;> omega
  | .skip | .assign _ _ | .store _ _ _ _ | .callStmt _ _ _
  | .assignComptime _ _ _ | .comptimeFor _ _ _ _ | .bakeLut _ _
  | .breakStmt | .returnStmt _ => by simp [stmtNestDepth]

theorem armsNestDepth_le_size2 : ∀ (arms : ArmList) (d : Nat), armsNestDepth arms d ≤ armsSize2 arms + d
  | .nil, d => by simp [armsNestDepth, armsSize2]
  | .cons _ b rest, d => by
      have hb := stmtNestDepth_le_size2 b; have hr := armsNestDepth_le_size2 rest d
      simp only [armsNestDepth, armsSize2, Nat.max_def]; split <;> omega
end

theorem enum_tag_lt_2p32 (kind : FnKind) (slices : List SliceRef)
    (scope : Scope) (env : Env) (mem : Mem)
    (hnd : (scope.map Prod.fst).Nodup)
    (hval : ∀ p ∈ scope, isValueTy p.2 = true)
    (henv : ∀ (i : Nat) (hi : i < scope.length),
      ∃ v, envLookup env (scope[i]).1 = some v ∧ checkTy v (scope[i]).2 = true)
    (e : CoreExpr) (n : Nat) (ps : TyList) (tag : Nat) (vp : Val) (cov : CovMask)
    (hok : runtimeExprOk scope e = true)
    (hty : typeOfExpr scope e = some (.enumTy n ps))
    (hev : evalExpr kind slices env mem e = some (.enumVal tag vp, cov)) :
    tag < 2 ^ 32 := by
  cases e with
  | var name =>
      simp only [typeOfExpr] at hty
      obtain ⟨hidx_len, hidx_eq⟩ := nameIndex_nodup_getElem scope name (.enumTy n ps) hnd hty
      have hv_ty : isValueTy (.enumTy n ps) = true := by
        have hm := List.getElem_mem hidx_len; rw [hidx_eq] at hm; exact hval _ hm
      simp only [isValueTy, enumWF, Bool.and_eq_true, decide_eq_true_eq] at hv_ty
      have hn : n ≤ 4294967296 := hv_ty.1.1.1
      have hck := evalExpr_checkTy kind slices scope env mem hnd henv (.var name) (.enumTy n ps) (.enumVal tag vp) cov hok hty hev
      change (match fieldAt ps tag with | some pt => decide (tag < n) && checkTy vp pt | none => false) = true at hck
      cases hfa : fieldAt ps tag with
      | none => simp [hfa] at hck
      | some pt =>
          rw [hfa] at hck; simp only [Bool.and_eq_true, decide_eq_true_eq] at hck; omega
  | enumMk ty0 tag0 p =>
      simp only [typeOfExpr, Option.some.injEq] at hty; subst hty
      simp only [evalExpr, Option.map_eq_some_iff, Prod.mk.injEq] at hev
      obtain ⟨_, _, htag_eq, _⟩ := hev
      injection htag_eq with ht _; subst ht
      simp only [runtimeExprOk, Bool.and_eq_true, decide_eq_true_eq] at hok
      exact hok.1.1.2
  | lit ty0 _ =>
      simp only [typeOfExpr, Option.some.injEq] at hty; subst hty
      simp [runtimeExprOk, Ty.isScalar] at hok
  | sizeOfE _ | alignOfE _ | offsetOfE _ _ =>
      simp [typeOfExpr] at hty
  | structMk ty0 _ =>
      simp only [typeOfExpr, Option.some.injEq] at hty; subst hty
      simp [runtimeExprOk] at hok
  | loadE _ _ ty0 =>
      simp only [typeOfExpr, Option.some.injEq] at hty; subst hty
      simp [runtimeExprOk, isScalarOrVecTy, Ty.isScalar] at hok
  | binop ty0 _ _ _ =>
      simp only [typeOfExpr, Option.some.injEq] at hty; subst hty
      simp [runtimeExprOk, Ty.isScalar] at hok
  | unop ty0 _ _ =>
      simp only [typeOfExpr, Option.some.injEq] at hty; subst hty
      simp [runtimeExprOk, Ty.isScalar] at hok
  | castE ty0 _ =>
      simp only [typeOfExpr, Option.some.injEq] at hty; subst hty
      simp [runtimeExprOk, Ty.isScalar] at hok
  | laneE op _ _ =>
      cases op <;> simp [typeOfExpr] at hty

theorem findArm_runtimeArmsOk (prog : CoreProg) (scope : Scope) (retTy : Ty) (inLoop : Bool) :
    ∀ (arms : ArmList) (tag : Nat) (body : CoreStmt),
      runtimeArmsOk prog scope retTy inLoop arms = true →
      findArm arms tag = some body →
      runtimeStmtOk prog scope retTy inLoop body = true
  | .nil, _, _, _, h => by simp [findArm] at h
  | .cons t b rest, tag, body, hok, hf => by
      simp only [runtimeArmsOk, Bool.and_eq_true] at hok
      simp only [findArm] at hf
      split at hf
      · injection hf with hb; subst hb; exact hok.1.2
      · exact findArm_runtimeArmsOk prog scope retTy inLoop rest tag body hok.2 hf

theorem findArm_definitelyReturns : ∀ (arms : ArmList) (tag : Nat) (body : CoreStmt),
    definitelyReturnsArms arms = true → findArm arms tag = some body →
    definitelyReturns body = true
  | .nil, _, _, _, hf => by simp [findArm] at hf
  | .cons t b rest, tag, body, hdr, hf => by
      simp only [definitelyReturnsArms, Bool.and_eq_true] at hdr
      simp only [findArm] at hf
      split at hf
      · injection hf with hb; subst hb; exact hdr.1
      · exact findArm_definitelyReturns rest tag body hdr.2 hf

theorem runtimeStmtOk_no_break (prog : CoreProg) :
    ∀ (fuel : Nat) (kind : FnKind) (slices : List SliceRef) (scope : Scope) (retTy : Ty)
      (env env' : Env) (mem mem' : Mem) (s : CoreStmt) (cov : CovMask) (flow : Flow),
      runtimeStmtOk prog scope retTy false s = true →
      evalStmt prog fuel kind slices env mem s = some (env', mem', cov, flow) →
      flow ≠ .breakF := by
  intro fuel
  induction fuel with
  | zero => intro _ _ _ _ _ _ _ _ _ _ _ _ hev; simp [evalStmt] at hev
  | succ fuel ih =>
      intro kind slices scope retTy env env' mem mem' s cov flow hok hev
      cases s with
      | skip => simp [evalStmt] at hev; obtain ⟨_, _, _, rfl⟩ := hev; intro h; cases h
      | bakeLut _ _ => simp [evalStmt] at hev; obtain ⟨_, _, _, rfl⟩ := hev; intro h; cases h
      | assign name e =>
          simp only [evalStmt] at hev
          cases h1 : evalExpr kind slices env mem e with
          | none => simp [h1] at hev
          | some p => rw [h1] at hev; simp only [Option.some.injEq, Prod.mk.injEq] at hev; rw [← hev.2.2.2]; intro h; cases h
      | store sl idx ty e =>
          simp only [evalStmt] at hev
          cases h1 : evalExpr kind slices env mem idx with
          | none => simp [h1] at hev
          | some p1 =>
              cases h2 : evalExpr kind slices env mem e with
              | none => simp [h1, h2] at hev
              | some p2 =>
                  rw [h1, h2] at hev; dsimp only at hev
                  cases h3 : scalarOf p1.1 with
                  | none => simp [h3] at hev
                  | some b1 =>
                      cases h4 : scalarOf p2.1 with
                      | none => simp [h3, h4] at hev
                      | some b2 =>
                          rw [h3, h4] at hev; dsimp only at hev; split at hev
                          · cases h5 : storeBytes kind mem { sl with off := sl.off + b1.toNat, len := ty.sizeOf } (encodeScalar ty b2) (slices.filter fun o => !(o == sl)) with
                            | none => simp [h5] at hev
                            | some m2 =>
                                rw [h5] at hev; simp only [Option.some.injEq, Prod.mk.injEq] at hev
                                rw [← hev.2.2.2]; intro h; cases h
                          · cases hev
      | breakStmt => simp [runtimeStmtOk] at hok
      | assignComptime _ _ _ | comptimeFor _ _ _ _ => simp [runtimeStmtOk] at hok
      | returnStmt e =>
          simp only [evalStmt] at hev
          cases h1 : evalExpr kind slices env mem e with
          | none => simp [h1] at hev
          | some p => rw [h1] at hev; simp only [Option.some.injEq, Prod.mk.injEq] at hev; rw [← hev.2.2.2]; intro h; cases h
      | callStmt fn args result =>
          simp only [evalStmt] at hev
          cases h1 : lookupFn prog fn with
          | none => simp [h1] at hev
          | some callee =>
              rw [h1] at hev; dsimp only at hev
              cases h2 : evalExprList kind slices env mem args with
              | none => simp [h2] at hev
              | some p =>
                  rw [h2] at hev; dsimp only at hev
                  cases h3 : evalStmt prog fuel callee.kind (callee.slices ++ slices) (envInit callee p.1) mem callee.body with
                  | none => simp [h3] at hev
                  | some r =>
                      rcases r with ⟨_, _, _, fl⟩; rw [h3] at hev
                      cases fl <;> simp only [Option.some.injEq, Prod.mk.injEq] at hev
                      · rw [← hev.2.2.2]; intro h; cases h
                      · cases hev
                      · rw [← hev.2.2.2]; intro h; cases h
      | seq a b =>
          simp only [runtimeStmtOk, Bool.and_eq_true] at hok
          simp only [evalStmt] at hev
          cases h1 : evalStmt prog fuel kind slices env mem a with
          | none => simp [h1] at hev
          | some r1 =>
              rcases r1 with ⟨e1, m1, c1, f1⟩; rw [h1] at hev
              cases f1 with
              | returnF v => simp only [Option.some.injEq, Prod.mk.injEq] at hev; rw [← hev.2.2.2]; intro h; cases h
              | breakF => exact absurd rfl (ih kind slices scope retTy env e1 mem m1 a c1 .breakF hok.1 h1)
              | normal =>
                  dsimp only at hev
                  cases h2 : evalStmt prog fuel kind slices e1 m1 b with
                  | none => simp [h2] at hev
                  | some r2 =>
                      rcases r2 with ⟨e2, m2, c2, f2⟩; rw [h2] at hev
                      simp only [Option.some.injEq, Prod.mk.injEq] at hev
                      obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                      exact ih kind slices scope retTy e1 e2 m1 m2 b c2 f2 hok.2 h2
      | ifStmt cond t e =>
          simp only [runtimeStmtOk, Bool.and_eq_true] at hok
          simp only [evalStmt] at hev
          cases h1 : evalExpr kind slices env mem cond with
          | none => simp [h1] at hev
          | some p1 =>
              rw [h1] at hev; dsimp only at hev
              cases h2 : scalarOf p1.1 with
              | none => simp [h2] at hev
              | some bc =>
                  rw [h2] at hev; dsimp only at hev; split at hev
                  · cases h3 : evalStmt prog fuel kind slices env mem e with
                    | none => simp [h3] at hev
                    | some r =>
                        rcases r with ⟨e2, m2, c2, f2⟩; rw [h3] at hev
                        simp only [Option.some.injEq, Prod.mk.injEq] at hev
                        obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                        exact ih kind slices scope retTy env e2 mem m2 e c2 f2 hok.2 h3
                  · cases h3 : evalStmt prog fuel kind slices env mem t with
                    | none => simp [h3] at hev
                    | some r =>
                        rcases r with ⟨e2, m2, c2, f2⟩; rw [h3] at hev
                        simp only [Option.some.injEq, Prod.mk.injEq] at hev
                        obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                        exact ih kind slices scope retTy env e2 mem m2 t c2 f2 hok.1.2 h3
      | whileStmt cond body =>
          have hw : ∀ (f' : Nat) (cnt : Nat) (e0 e' : Env) (m0 m' : Mem) (c' : CovMask) (fl' : Flow),
              evalWhile prog f' kind slices cnt e0 m0 cond body = some (e', m', c', fl') → fl' ≠ .breakF := by
            intro f'; induction f' with
            | zero => intro _ _ _ _ _ _ _ h; simp [evalWhile] at h
            | succ f' ihw =>
                intro cnt e0 e' m0 m' c' fl' h
                simp only [evalWhile] at h
                cases h1 : evalExpr kind slices e0 m0 cond with
                | none => simp [h1] at h
                | some p1 =>
                    rw [h1] at h; dsimp only at h
                    cases h2 : scalarOf p1.1 with
                    | none => simp [h2] at h
                    | some bc =>
                        rw [h2] at h; dsimp only at h; split at h
                        · simp only [Option.some.injEq, Prod.mk.injEq] at h; rw [← h.2.2.2]; intro hx; cases hx
                        · cases h3 : evalStmt prog f' kind slices e0 m0 body with
                          | none => simp [h3] at h
                          | some r =>
                              rcases r with ⟨e1, m1, c1, f1⟩; rw [h3] at h
                              cases f1 with
                              | breakF => simp only [Option.some.injEq, Prod.mk.injEq] at h; rw [← h.2.2.2]; intro hx; cases hx
                              | returnF v => simp only [Option.some.injEq, Prod.mk.injEq] at h; rw [← h.2.2.2]; intro hx; cases hx
                              | normal =>
                                  dsimp only at h
                                  cases h4 : evalWhile prog f' kind slices (cnt + 1) e1 m1 cond body with
                                  | none => simp [h4] at h
                                  | some r2 =>
                                      rcases r2 with ⟨e2, m2, c2, f2⟩; rw [h4] at h
                                      simp only [Option.some.injEq, Prod.mk.injEq] at h
                                      obtain ⟨rfl, rfl, rfl, rfl⟩ := h
                                      exact ihw (cnt + 1) e1 e2 m1 m2 c2 f2 h4
          exact hw fuel 0 env env' mem mem' cov flow hev
      | matchStmt scrut arms d =>
          simp only [runtimeStmtOk, Bool.and_eq_true] at hok
          simp only [evalStmt] at hev
          cases h1 : evalExpr kind slices env mem scrut with
          | none => simp [h1] at hev
          | some p1 =>
              rw [h1] at hev; dsimp only at hev
              split at hev
              · cases hev
              · rename_i tag _
                cases hfa : findArm arms tag with
                | some b =>
                    rw [hfa] at hev; dsimp only at hev
                    cases h3 : evalStmt prog fuel kind slices env mem b with
                    | none => simp [h3] at hev
                    | some r =>
                        rcases r with ⟨e2, m2, c2, f2⟩; rw [h3] at hev
                        simp only [Option.some.injEq, Prod.mk.injEq] at hev
                        obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                        exact ih kind slices scope retTy env e2 mem m2 b c2 f2
                          (findArm_runtimeArmsOk prog scope retTy false arms tag b hok.1.2 hfa) h3
                | none =>
                    rw [hfa] at hev; dsimp only at hev
                    cases h3 : evalStmt prog fuel kind slices env mem d with
                    | none => simp [h3] at hev
                    | some r =>
                        rcases r with ⟨e2, m2, c2, f2⟩; rw [h3] at hev
                        simp only [Option.some.injEq, Prod.mk.injEq] at hev
                        obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                        exact ih kind slices scope retTy env e2 mem m2 d c2 f2 hok.2 h3
      | catchBreak body onBreak =>
          simp only [runtimeStmtOk, Bool.and_eq_true] at hok
          simp only [evalStmt] at hev
          cases h1 : evalStmt prog fuel kind slices env mem body with
          | none => simp [h1] at hev
          | some r =>
              rcases r with ⟨e1, m1, c1, f1⟩; rw [h1] at hev
              cases f1 with
              | normal => simp only [Option.some.injEq, Prod.mk.injEq] at hev; rw [← hev.2.2.2]; intro hx; cases hx
              | returnF v => simp only [Option.some.injEq, Prod.mk.injEq] at hev; rw [← hev.2.2.2]; intro hx; cases hx
              | breakF =>
                  dsimp only at hev
                  cases h2 : evalStmt prog fuel kind slices e1 m1 onBreak with
                  | none => simp [h2] at hev
                  | some r2 =>
                      rcases r2 with ⟨e2, m2, c2, f2⟩; rw [h2] at hev
                      simp only [Option.some.injEq, Prod.mk.injEq] at hev
                      obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                      exact ih kind slices scope retTy e1 e2 m1 m2 onBreak c2 f2 hok.2 h2

theorem definitelyReturns_returns (prog : CoreProg) :
    ∀ (fuel : Nat) (kind : FnKind) (slices : List SliceRef) (scope : Scope) (retTy : Ty)
      (env env' : Env) (mem mem' : Mem) (s : CoreStmt) (cov : CovMask) (flow : Flow),
      runtimeStmtOk prog scope retTy false s = true →
      definitelyReturns s = true →
      evalStmt prog fuel kind slices env mem s = some (env', mem', cov, flow) →
      ∃ v, flow = .returnF v := by
  intro fuel
  induction fuel with
  | zero => intro _ _ _ _ _ _ _ _ _ _ _ _ _ hev; simp [evalStmt] at hev
  | succ fuel ih =>
      intro kind slices scope retTy env env' mem mem' s cov flow hok hdr hev
      cases s with
      | returnStmt e =>
          simp only [evalStmt] at hev
          cases h1 : evalExpr kind slices env mem e with
          | none => simp [h1] at hev
          | some p =>
              rw [h1] at hev; simp only [Option.some.injEq, Prod.mk.injEq] at hev
              exact ⟨p.1, hev.2.2.2.symm⟩
      | seq a b =>
          simp only [runtimeStmtOk, Bool.and_eq_true] at hok
          simp only [definitelyReturns, Bool.or_eq_true] at hdr
          simp only [evalStmt] at hev
          cases h1 : evalStmt prog fuel kind slices env mem a with
          | none => simp [h1] at hev
          | some r1 =>
              rcases r1 with ⟨e1, m1, c1, f1⟩; rw [h1] at hev
              cases f1 with
              | returnF v =>
                  simp only [Option.some.injEq, Prod.mk.injEq] at hev
                  exact ⟨v, hev.2.2.2.symm⟩
              | breakF => exact absurd rfl (runtimeStmtOk_no_break prog fuel kind slices scope retTy env e1 mem m1 a c1 .breakF hok.1 h1)
              | normal =>
                  dsimp only at hev
                  rcases hdr with hdrA | hdrB
                  · obtain ⟨_, hcontra⟩ := ih kind slices scope retTy env e1 mem m1 a c1 .normal hok.1 hdrA h1
                    cases hcontra
                  · cases h2 : evalStmt prog fuel kind slices e1 m1 b with
                    | none => simp [h2] at hev
                    | some r2 =>
                        rcases r2 with ⟨e2, m2, c2, f2⟩; rw [h2] at hev
                        simp only [Option.some.injEq, Prod.mk.injEq] at hev
                        obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                        exact ih kind slices scope retTy e1 e2 m1 m2 b c2 f2 hok.2 hdrB h2
      | ifStmt cond t e =>
          simp only [runtimeStmtOk, Bool.and_eq_true] at hok
          simp only [definitelyReturns, Bool.and_eq_true] at hdr
          simp only [evalStmt] at hev
          cases h1 : evalExpr kind slices env mem cond with
          | none => simp [h1] at hev
          | some p1 =>
              rw [h1] at hev; dsimp only at hev
              cases h2 : scalarOf p1.1 with
              | none => simp [h2] at hev
              | some bc =>
                  rw [h2] at hev; dsimp only at hev; split at hev
                  · cases h3 : evalStmt prog fuel kind slices env mem e with
                    | none => simp [h3] at hev
                    | some r =>
                        rcases r with ⟨e2, m2, c2, f2⟩; rw [h3] at hev
                        simp only [Option.some.injEq, Prod.mk.injEq] at hev
                        obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                        exact ih kind slices scope retTy env e2 mem m2 e c2 f2 hok.2 hdr.2 h3
                  · cases h3 : evalStmt prog fuel kind slices env mem t with
                    | none => simp [h3] at hev
                    | some r =>
                        rcases r with ⟨e2, m2, c2, f2⟩; rw [h3] at hev
                        simp only [Option.some.injEq, Prod.mk.injEq] at hev
                        obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                        exact ih kind slices scope retTy env e2 mem m2 t c2 f2 hok.1.2 hdr.1 h3
      | matchStmt scrut arms d =>
          simp only [runtimeStmtOk, Bool.and_eq_true] at hok
          simp only [definitelyReturns, Bool.and_eq_true] at hdr
          simp only [evalStmt] at hev
          cases h1 : evalExpr kind slices env mem scrut with
          | none => simp [h1] at hev
          | some p1 =>
              rw [h1] at hev; dsimp only at hev
              split at hev
              · cases hev
              · rename_i tag _
                cases hfa : findArm arms tag with
                | some b =>
                    rw [hfa] at hev; dsimp only at hev
                    cases h3 : evalStmt prog fuel kind slices env mem b with
                    | none => simp [h3] at hev
                    | some r =>
                        rcases r with ⟨e2, m2, c2, f2⟩; rw [h3] at hev
                        simp only [Option.some.injEq, Prod.mk.injEq] at hev
                        obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                        exact ih kind slices scope retTy env e2 mem m2 b c2 f2
                          (findArm_runtimeArmsOk prog scope retTy false arms tag b hok.1.2 hfa)
                          (findArm_definitelyReturns arms tag b hdr.1 hfa) h3
                | none =>
                    rw [hfa] at hev; dsimp only at hev
                    cases h3 : evalStmt prog fuel kind slices env mem d with
                    | none => simp [h3] at hev
                    | some r =>
                        rcases r with ⟨e2, m2, c2, f2⟩; rw [h3] at hev
                        simp only [Option.some.injEq, Prod.mk.injEq] at hev
                        obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                        exact ih kind slices scope retTy env e2 mem m2 d c2 f2 hok.2 hdr.2 h3
      | _ => simp [definitelyReturns] at hdr

/-! ### Structured-control single-step lemmas for statements -/

theorem step_block_empty (mod : AuditModule) (st : WState)
    (pre inner post : List AuditInstr)
    (hpre : PreOk pre) (hin : IsBalanced inner)
    (hbody : mod.funcBodies.getD st.func [] = pre ++ [.block [] []] ++ inner ++ [.end_] ++ post)
    (hpc : st.pc = pre.length) :
    wasmStep mod st = .cont { st with
      pc := pre.length + 1,
      labels := ⟨pre.length + 1 + inner.length + 1, 0, st.stack.length, false⟩ :: st.labels } := by
  unfold wasmStep; dsimp only
  have hget : (mod.funcBodies.getD st.func [])[st.pc]? = some (.block [] []) := by
    rw [hbody, hpc]; simpa [List.append_assoc] using getElem?_pre_single pre (inner ++ [.end_] ++ post) (.block [] [])
  have hmt := matchTables_block pre inner post hin hpre
  rw [hget, hbody, hpc]
  simp only [List.append_assoc] at hmt ⊢
  rw [hmt]; simp

theorem step_loop_empty (mod : AuditModule) (st : WState)
    (pre post : List AuditInstr)
    (hbody : mod.funcBodies.getD st.func [] = pre ++ [.loop [] []] ++ post)
    (hpc : st.pc = pre.length) :
    wasmStep mod st = .cont { st with
      pc := pre.length + 1,
      labels := ⟨pre.length + 1, 0, st.stack.length, true⟩ :: st.labels } := by
  unfold wasmStep; dsimp only
  have hget : (mod.funcBodies.getD st.func [])[st.pc]? = some (.loop [] []) := by
    rw [hbody, hpc]; exact getElem?_pre_single pre post (.loop [] [])
  rw [hget, hpc]; simp

theorem step_if_empty_true (mod : AuditModule) (st : WState)
    (pre tCode eCode post : List AuditInstr) (c : BitVec 32) (s0 : List WVal)
    (hpre : PreOk pre) (ht : IsBalanced tCode) (he : IsBalanced eCode) (hc : c ≠ 0)
    (hbody : mod.funcBodies.getD st.func [] =
      pre ++ [.if_ [] []] ++ tCode ++ [.else_] ++ eCode ++ [.end_] ++ post)
    (hpc : st.pc = pre.length) (hstack : st.stack = s0 ++ [.i32 c]) :
    wasmStep mod st = .cont { st with
      pc := pre.length + 1,
      stack := s0,
      labels := ⟨pre.length + 1 + tCode.length + 1 + eCode.length + 1, 0, s0.length, false⟩ :: st.labels } := by
  unfold wasmStep; dsimp only
  have hget : (mod.funcBodies.getD st.func [])[st.pc]? = some (.if_ [] []) := by
    rw [hbody, hpc]
    simpa [List.append_assoc] using getElem?_pre_single pre (tCode ++ [.else_] ++ eCode ++ [.end_] ++ post) (.if_ [] [])
  have ⟨hend, _⟩ := matchTables_ifElse pre tCode eCode post ht he hpre
  rw [hget, hbody, hpc, hstack, popN_1]
  simp only [List.append_assoc] at hend ⊢
  rw [hend]
  simp only [List.length_nil, Nat.zero_le, ↓reduceIte, hc, ne_eq, not_false_eq_true, Nat.sub_zero]

theorem step_if_empty_false (mod : AuditModule) (st : WState)
    (pre tCode eCode post : List AuditInstr) (s0 : List WVal)
    (hpre : PreOk pre) (ht : IsBalanced tCode) (he : IsBalanced eCode)
    (hbody : mod.funcBodies.getD st.func [] =
      pre ++ [.if_ [] []] ++ tCode ++ [.else_] ++ eCode ++ [.end_] ++ post)
    (hpc : st.pc = pre.length) (hstack : st.stack = s0 ++ [.i32 0]) :
    wasmStep mod st = .cont { st with
      pc := pre.length + 1 + tCode.length + 1,
      stack := s0,
      labels := ⟨pre.length + 1 + tCode.length + 1 + eCode.length + 1, 0, s0.length, false⟩ :: st.labels } := by
  unfold wasmStep; dsimp only
  have hget : (mod.funcBodies.getD st.func [])[st.pc]? = some (.if_ [] []) := by
    rw [hbody, hpc]
    simpa [List.append_assoc] using getElem?_pre_single pre (tCode ++ [.else_] ++ eCode ++ [.end_] ++ post) (.if_ [] [])
  have ⟨hend, helse⟩ := matchTables_ifElse pre tCode eCode post ht he hpre
  rw [hget, hbody, hpc, hstack, popN_1]
  simp only [List.append_assoc] at hend helse ⊢
  rw [hend, helse]; simp

theorem step_else_jump (mod : AuditModule) (st : WState)
    (pre post : List AuditInstr) (lab : WLabel) (labs : List WLabel)
    (hbody : mod.funcBodies.getD st.func [] = pre ++ [.else_] ++ post)
    (hpc : st.pc = pre.length) (hlabs : st.labels = lab :: labs) :
    wasmStep mod st = .cont { st with pc := lab.target, labels := labs } := by
  unfold wasmStep; dsimp only
  have hget : (mod.funcBodies.getD st.func [])[st.pc]? = some .else_ := by
    rw [hbody, hpc]; exact getElem?_pre_single pre post .else_
  rw [hget, hlabs]

theorem step_end_pop (mod : AuditModule) (st : WState)
    (pre post : List AuditInstr) (lab : WLabel) (labs : List WLabel)
    (hbody : mod.funcBodies.getD st.func [] = pre ++ [.end_] ++ post)
    (hpc : st.pc = pre.length) (hlabs : st.labels = lab :: labs) :
    wasmStep mod st = .cont { st with pc := pre.length + 1, labels := labs } := by
  unfold wasmStep; dsimp only
  have hget : (mod.funcBodies.getD st.func [])[st.pc]? = some .end_ := by
    rw [hbody, hpc]; exact getElem?_pre_single pre post .end_
  rw [hget, hlabs, hpc]

theorem step_br_nonloop (mod : AuditModule) (st : WState)
    (pre post : List AuditInstr) (d : Nat) (lab : WLabel)
    (hbody : mod.funcBodies.getD st.func [] = pre ++ [.br d] ++ post)
    (hpc : st.pc = pre.length)
    (hlab : st.labels[d]? = some lab) (ha : lab.arity = 0) (hh : lab.height = 0) (hl : lab.isLoop = false) :
    wasmStep mod st = .cont { st with
      pc := lab.target, stack := [], labels := st.labels.drop (d + 1) } := by
  unfold wasmStep; dsimp only
  have hget : (mod.funcBodies.getD st.func [])[st.pc]? = some (.br d) := by
    rw [hbody, hpc]; exact getElem?_pre_single pre post (.br d)
  rw [hget]; unfold doBr; simp only [hlab, ha, hh, hl, Bool.false_eq_true, ↓reduceIte, popN,
    Nat.zero_le, Nat.sub_zero, List.drop_length, List.take_zero, List.nil_append]

theorem step_br_loop0 (mod : AuditModule) (st : WState)
    (pre post : List AuditInstr) (lab : WLabel) (labs : List WLabel)
    (hbody : mod.funcBodies.getD st.func [] = pre ++ [.br 0] ++ post)
    (hpc : st.pc = pre.length) (hlabs : st.labels = lab :: labs)
    (ha : lab.arity = 0) (hh : lab.height = 0) (hl : lab.isLoop = true) :
    wasmStep mod st = .cont { st with
      pc := lab.target, stack := [], labels := lab :: labs } := by
  unfold wasmStep; dsimp only
  have hget : (mod.funcBodies.getD st.func [])[st.pc]? = some (.br 0) := by
    rw [hbody, hpc]; exact getElem?_pre_single pre post (.br 0)
  rw [hget]; unfold doBr; rw [hlabs]; simp [ha, hh, hl, popN]

theorem step_brIf_zero (mod : AuditModule) (st : WState)
    (pre post : List AuditInstr) (d : Nat) (s0 : List WVal)
    (hbody : mod.funcBodies.getD st.func [] = pre ++ [.brIf d] ++ post)
    (hpc : st.pc = pre.length) (hstack : st.stack = s0 ++ [.i32 0]) :
    wasmStep mod st = .cont { st with pc := pre.length + 1, stack := s0 } := by
  unfold wasmStep; dsimp only
  have hget : (mod.funcBodies.getD st.func [])[st.pc]? = some (.brIf d) := by
    rw [hbody, hpc]; exact getElem?_pre_single pre post (.brIf d)
  rw [hget, hstack, hpc, popN_1]; simp

theorem step_brIf_nonzero (mod : AuditModule) (st : WState)
    (pre post : List AuditInstr) (d : Nat) (c : BitVec 32) (s0 : List WVal) (lab : WLabel)
    (hc : c ≠ 0)
    (hbody : mod.funcBodies.getD st.func [] = pre ++ [.brIf d] ++ post)
    (hpc : st.pc = pre.length) (hstack : st.stack = s0 ++ [.i32 c])
    (hlab : st.labels[d]? = some lab) (ha : lab.arity = 0) (hh : lab.height = 0) (hl : lab.isLoop = false) :
    wasmStep mod st = .cont { st with
      pc := lab.target, stack := [], labels := st.labels.drop (d + 1) } := by
  unfold wasmStep; dsimp only
  have hget : (mod.funcBodies.getD st.func [])[st.pc]? = some (.brIf d) := by
    rw [hbody, hpc]; exact getElem?_pre_single pre post (.brIf d)
  rw [hget, hstack, popN_1]; simp only [hc, ne_eq, not_false_eq_true, ↓reduceIte]
  unfold doBr; simp only [hlab, ha, hh, hl, Bool.false_eq_true, ↓reduceIte, popN,
    Nat.zero_le, Nat.sub_zero, List.drop_length, List.take_zero, List.nil_append]

/-! ### Statement simulation invariants (`BreakInv`, `StmtOutcome`) and arms simulation -/

def BreakInv (inLoop : Bool) (breakDepth : Option Nat) (labs : List WLabel) (nestDepth : Nat) : Prop :=
  match breakDepth with
  | none => inLoop = false
  | some d =>
      inLoop = true ∧ d + nestDepth < 4294967296 ∧
      ∃ brLab, labs[d]? = some brLab ∧ brLab.arity = 0 ∧ brLab.height = 0 ∧ brLab.isLoop = false

theorem breakInv_push_label {inLoop : Bool} {bd : Option Nat} {labs : List WLabel}
    {nd nd' : Nat} (lab : WLabel)
    (h : BreakInv inLoop bd labs nd) (hle : nd' + 1 ≤ nd) :
    BreakInv inLoop (bd.map (· + 1)) (lab :: labs) nd' := by
  cases bd with
  | none => exact h
  | some d =>
      obtain ⟨hl, hd, brLab, hget, ha, hh, hil⟩ := h
      simp only [Option.map_some, BreakInv]
      refine ⟨hl, by omega, brLab, ?_, ha, hh, hil⟩
      simpa using hget

theorem breakInv_mono {inLoop : Bool} {bd : Option Nat} {labs : List WLabel}
    {nd nd' : Nat} (h : BreakInv inLoop bd labs nd) (hle : nd' ≤ nd) :
    BreakInv inLoop bd labs nd' := by
  cases bd with
  | none => exact h
  | some d =>
      obtain ⟨hl, hd, brLab, hget, ha, hh, hil⟩ := h
      exact ⟨hl, by omega, brLab, hget, ha, hh, hil⟩

def StmtOutcomeLayout (L : MemoryLayout) (optI32 : Bool) (vbOut : VarBounds)
    (mod : AuditModule) (scope : Scope) (retTy : Ty)
    (endPc : Nat) (st0 : WState) (breakDepth : Option Nat)
    (env' : Env) (mem' : Mem) (flow : Flow) : Prop :=
  mem'.WFLayout L ∧
  match flow with
  | .normal =>
      (optI32 = true → BoundsHold scope env' vbOut) ∧
      ∃ k locs',
        LocalsMatch scope env' locs' ∧
        stepN mod k st0 = some { st0 with
          pc := endPc, locals := locs', stack := [], mem := wasmMemOfLayout L mem' }
  | .breakF =>
      ∃ d brLab,
        breakDepth = some d ∧
        st0.labels[d]? = some brLab ∧
        brLab.arity = 0 ∧ brLab.height = 0 ∧ brLab.isLoop = false ∧
        ∃ k locs',
          LocalsMatch scope env' locs' ∧
          stepN mod k st0 = some { st0 with
            pc := brLab.target, locals := locs', stack := [],
            labels := st0.labels.drop (d + 1), mem := wasmMemOfLayout L mem' }
  | .returnF v =>
      checkTy v retTy = true ∧
      ∃ k stRet,
        stRet.func = st0.func ∧
        stRet.calls = st0.calls ∧
        stRet.globals = st0.globals ∧
        stRet.mem = wasmMemOfLayout L mem' ∧
        stRet.stack = [wasmValOfTy retTy v] ∧
        (mod.funcBodies.getD st0.func [])[stRet.pc]? = some .return_ ∧
        stepN mod k st0 = some stRet

theorem compileDevLayout_funcSig (L : MemoryLayout) (optI32 : Bool)
    (prog : CoreProg) (fIdx : Nat) (hi : fIdx < prog.fns.length) :
    funcSig (compileDevLayout L optI32 prog) fIdx =
      some ((prog.fns[fIdx]).params.map (fun p => tyToWTy p.2), [tyToWTy (prog.fns[fIdx]).retTy]) := by
  simp [funcSig, compileDevLayout, List.getElem?_range hi, List.getElem?_map, List.getElem?_eq_getElem hi]

theorem compileDevLayout_funcBody (L : MemoryLayout) (optI32 : Bool)
    (prog : CoreProg) (fIdx : Nat) (hi : fIdx < prog.fns.length) :
    (compileDevLayout L optI32 prog).funcBodies[fIdx]? =
      some (compileFnBodyLayout L optI32 (compileDevFnTab prog) prog.fns[fIdx]) := by
  simp [compileDevLayout, compileDevFnTab, List.getElem?_map, List.getElem?_eq_getElem hi]

theorem compileDevLayout_funcBody_getD (L : MemoryLayout) (optI32 : Bool)
    (prog : CoreProg) (fIdx : Nat) (hi : fIdx < prog.fns.length) :
    (compileDevLayout L optI32 prog).funcBodies.getD fIdx [] =
      compileFnBodyLayout L optI32 (compileDevFnTab prog) prog.fns[fIdx] := by
  rw [List.getD_eq_getElem?_getD, compileDevLayout_funcBody L optI32 prog fIdx hi]; rfl

theorem compileDevLayout_funcLocals_getD (L : MemoryLayout) (optI32 : Bool)
    (prog : CoreProg) (fIdx : Nat) (hi : fIdx < prog.fns.length) :
    (compileDevLayout L optI32 prog).funcLocals.getD fIdx [] =
      (prog.fns[fIdx]).locals.map (fun p => tyToWTy p.2) ++ scratchLocalTys := by
  rw [List.getD_eq_getElem?_getD]
  simp [compileDevLayout, List.getElem?_map, List.getElem?_eq_getElem hi]

theorem compileDev_funcSig (prog : CoreProg) (fIdx : Nat) (hi : fIdx < prog.fns.length) :
    funcSig (compileDev prog) fIdx =
      some ((prog.fns[fIdx]).params.map (fun p => tyToWTy p.2), [tyToWTy (prog.fns[fIdx]).retTy]) :=
  compileDevLayout_funcSig MemoryLayout.defaultMicro false prog fIdx hi

theorem compileDev_funcBody (prog : CoreProg) (fIdx : Nat) (hi : fIdx < prog.fns.length) :
    (compileDev prog).funcBodies[fIdx]? = some (compileFnBody (compileDevFnTab prog) prog.fns[fIdx]) :=
  compileDevLayout_funcBody MemoryLayout.defaultMicro false prog fIdx hi

theorem compileDev_funcBody_getD (prog : CoreProg) (fIdx : Nat) (hi : fIdx < prog.fns.length) :
    (compileDev prog).funcBodies.getD fIdx [] = compileFnBody (compileDevFnTab prog) prog.fns[fIdx] :=
  compileDevLayout_funcBody_getD MemoryLayout.defaultMicro false prog fIdx hi

theorem compileDev_funcLocals_getD (prog : CoreProg) (fIdx : Nat) (hi : fIdx < prog.fns.length) :
    (compileDev prog).funcLocals.getD fIdx [] =
      (prog.fns[fIdx]).locals.map (fun p => tyToWTy p.2) ++ scratchLocalTys :=
  compileDevLayout_funcLocals_getD MemoryLayout.defaultMicro false prog fIdx hi

theorem evalWasmFuel_of_stepN_done (mod : AuditModule) :
    ∀ (k : Nat) (st stEnd : WState) (vals : List WVal),
      stepN mod k st = some stEnd →
      wasmStep mod stEnd = .done vals →
      evalWasmFuel mod (k + 1) st = some (vals, stEnd.mem)
  | 0, st, stEnd, vals, hs, hdone => by
      simp only [stepN, Option.some.injEq] at hs; subst hs
      simp [evalWasmFuel, hdone]
  | k + 1, st, stEnd, vals, hs, hdone => by
      simp only [stepN] at hs
      cases h1 : wasmStep mod st with
      | cont st1 =>
          rw [h1] at hs
          simp only [evalWasmFuel, h1]
          exact evalWasmFuel_of_stepN_done mod k st1 stEnd vals hs hdone
      | done _ => rw [h1] at hs; cases hs
      | trap => rw [h1] at hs; cases hs

/-- Helper for `compileArmsCoreLayout` parameterized by a statement-simulation oracle
    at the inner fuel level. -/
theorem stepN_evalArms (L : MemoryLayout) (optI32 : Bool) (vb : VarBounds)
    (prog : CoreProg) (kind : FnKind) (slices : List SliceRef)
    (scope : Scope) (retTy : Ty) (env env' : Env) (mem mem' : Mem) (cov : CovMask) (flow : Flow)
    (is64 : Bool) (scrutLoc : Nat) (hscr32 : scrutLoc < 4294967296) (tag : Nat) (defaultS : CoreStmt)
    (ihStmt : ∀ (s : CoreStmt) (inLoop : Bool) (bd : Option Nat) (pre post : List AuditInstr) (st : WState),
      runtimeStmtOk prog scope retTy inLoop s = true →
      stmtNestDepth s < 2 ^ 30 →
      BreakInv inLoop bd st.labels (stmtNestDepth s) →
      PreOk pre →
      LocalsMatch scope env st.locals →
      st.mem = wasmMemOfLayout L mem →
      (compileDevLayout L optI32 prog).funcBodies.getD st.func [] =
        pre ++ compileStmtCoreLayout L optI32 (compileDevFnTab prog) scope scope.length vb bd s ++ post →
      st.pc = pre.length →
      st.stack = [] →
      evalStmt prog fuel_inner kind slices env mem s = some (env', mem', cov, flow) →
      StmtOutcomeLayout L optI32 (stepBoundsStmt scope vb s) (compileDevLayout L optI32 prog) scope retTy
        (pre.length + (compileStmtCoreLayout L optI32 (compileDevFnTab prog) scope scope.length vb bd s).length)
        st bd env' mem' flow) :
    ∀ (arms : ArmList) (inLoop : Bool) (bd : Option Nat) (pre post : List AuditInstr) (st : WState),
      runtimeArmsOk prog scope retTy inLoop arms = true →
      runtimeStmtOk prog scope retTy inLoop defaultS = true →
      armsNestDepth arms (stmtNestDepth defaultS) < 2 ^ 30 →
      BreakInv inLoop bd st.labels (armsNestDepth arms (stmtNestDepth defaultS)) →
      PreOk pre →
      LocalsMatch scope env st.locals →
      (if is64 then tag < 2 ^ 64 ∧ st.locals[scrutLoc]? = some (.i64 (BitVec.ofNat 64 tag))
       else tag < 2 ^ 32 ∧ st.locals[scrutLoc]? = some (.i32 (BitVec.ofNat 32 tag))) →
      st.mem = wasmMemOfLayout L mem →
      (compileDevLayout L optI32 prog).funcBodies.getD st.func [] =
        pre ++ compileArmsCoreLayout L optI32 (compileDevFnTab prog) scope scope.length vb bd is64 scrutLoc arms defaultS ++ post →
      st.pc = pre.length →
      st.stack = [] →
      evalStmt prog fuel_inner kind slices env mem (match findArm arms tag with | some b => b | none => defaultS) =
        some (env', mem', cov, flow) →
      StmtOutcomeLayout L optI32 (stepBoundsArms scope vb arms defaultS) (compileDevLayout L optI32 prog) scope retTy
        (pre.length + (compileArmsCoreLayout L optI32 (compileDevFnTab prog) scope scope.length vb bd is64 scrutLoc arms defaultS).length)
        st bd env' mem' flow
  | .nil, inLoop, bd, pre, post, st, _, hokD, hndA, hbi, hpre, hlm, _, hmem, hbody, hpc, hst, hev => by
      simp only [findArm, compileArmsCoreLayout, armsNestDepth, stepBoundsArms] at hev hbody hndA hbi ⊢
      exact ihStmt defaultS inLoop bd pre post st hokD hndA hbi hpre hlm hmem hbody hpc hst hev
  | .cons armTag armBody rest, inLoop, bd, pre, post, st, hokA, hokD, hndA, hbi, hpre, hlm, hscr, hmem, hbody, hpc, hst, hev => by
      let mod := compileDevLayout L optI32 prog
      let fnTab := compileDevFnTab prog
      let bd' := bd.map (· + 1)
      let cmpCode : List AuditInstr :=
        if is64 then [.localGet scrutLoc, .i64Const (BitVec.ofNat 64 armTag), .i64Eq]
        else [.localGet scrutLoc, .i32Const (BitVec.ofNat 32 armTag), .i32Eq]
      let bCode := compileStmtCoreLayout L optI32 fnTab scope scope.length vb bd' armBody
      let rCode := compileArmsCoreLayout L optI32 fnTab scope scope.length vb bd' is64 scrutLoc rest defaultS
      simp only [runtimeArmsOk, Bool.and_eq_true, decide_eq_true_eq] at hokA
      obtain ⟨⟨htag32, hokB⟩, hokR⟩ := hokA
      have hsh : compileArmsCoreLayout L optI32 fnTab scope scope.length vb bd is64 scrutLoc (.cons armTag armBody rest) defaultS =
          cmpCode ++ [.if_ [] []] ++ bCode ++ [.else_] ++ rCode ++ [.end_] := by
        simp [compileArmsCoreLayout, cmpCode, bd', bCode, rCode, List.append_assoc]
      have hcmp_bal : IsBalanced cmpCode := by
        cases is64
        · exact IsBalanced.append (.flat (AuditInstr.localGet scrutLoc) trivial)
            (IsBalanced.append (.flat (AuditInstr.i32Const (BitVec.ofNat 32 armTag)) trivial)
              (.flat AuditInstr.i32Eq trivial))
        · exact IsBalanced.append (.flat (AuditInstr.localGet scrutLoc) trivial)
            (IsBalanced.append (.flat (AuditInstr.i64Const (BitVec.ofNat 64 armTag)) trivial)
              (.flat AuditInstr.i64Eq trivial))
      have hb_bal : IsBalanced bCode := compileStmtCoreLayout_balanced L optI32 fnTab scope scope.length vb bd' armBody
      have hr_bal : IsBalanced rCode := compileArmsCoreLayout_balanced L optI32 fnTab scope scope.length vb bd' is64 scrutLoc rest defaultS hscr32
      -- Step 1: evaluate `cmpCode` (3 flat instructions) -> pushes `.i32 (if armTag = tag then 1 else 0)`
      have hcmp_fe : ∃ c : BitVec 32, (c ≠ 0 ↔ armTag = tag) ∧
          FlatExec cmpCode st.locals [] st.locals [.i32 c] := by
        cases is64
        · simp only [Bool.false_eq_true, ↓reduceIte] at hscr
          obtain ⟨ht32, hloc⟩ := hscr
          refine ⟨if BitVec.ofNat 32 tag == BitVec.ofNat 32 armTag then 1 else 0, ?_, ?_⟩
          · constructor
            · intro hne
              have heq : BitVec.ofNat 32 tag = BitVec.ofNat 32 armTag := by
                by_cases hc : BitVec.ofNat 32 tag = BitVec.ofNat 32 armTag
                · exact hc
                · simp [hc] at hne
              have htn := congrArg BitVec.toNat heq
              rw [BitVec.toNat_ofNat, BitVec.toNat_ofNat, Nat.mod_eq_of_lt ht32, Nat.mod_eq_of_lt htag32] at htn
              exact htn.symm
            · intro heq; subst heq; simp
          · simp only [cmpCode, Bool.false_eq_true, ↓reduceIte]
            simpa using fe_localGet (s := []) hloc (fe_i32Const (fe_i32Eq fe_nil))
        · simp only [↓reduceIte] at hscr
          obtain ⟨ht64, hloc⟩ := hscr
          refine ⟨if BitVec.ofNat 64 tag == BitVec.ofNat 64 armTag then 1 else 0, ?_, ?_⟩
          · constructor
            · intro hne
              have heq : BitVec.ofNat 64 tag = BitVec.ofNat 64 armTag := by
                by_cases hc : BitVec.ofNat 64 tag = BitVec.ofNat 64 armTag
                · exact hc
                · simp [hc] at hne
              have htn := congrArg BitVec.toNat heq
              rw [BitVec.toNat_ofNat, BitVec.toNat_ofNat, Nat.mod_eq_of_lt ht64,
                Nat.mod_eq_of_lt (Nat.lt_trans htag32 (by decide))] at htn
              exact htn.symm
            · intro heq; subst heq; simp
          · simp only [cmpCode, ↓reduceIte]
            simpa using fe_localGet (s := []) hloc (fe_i64Const (fe_i64Eq fe_nil))
      obtain ⟨c, hc_iff, hfe_cmp⟩ := hcmp_fe
      have hsCmp := hfe_cmp mod pre ([.if_ [] []] ++ bCode ++ [.else_] ++ rCode ++ [.end_] ++ post) st
        (by simpa [mod, fnTab, hsh, List.append_assoc] using hbody) hpc rfl hst
      let stCmp : WState := { st with pc := pre.length + cmpCode.length, stack := [.i32 c] }
      have hpreCmp : PreOk (pre ++ cmpCode) := preOk_append_balanced hpre hcmp_bal
      have hendPc_eq : (pre ++ cmpCode).length + 1 + bCode.length + 1 + rCode.length + 1 =
          pre.length + (compileArmsCoreLayout L optI32 fnTab scope scope.length vb bd is64 scrutLoc (.cons armTag armBody rest) defaultS).length := by
        rw [hsh]; simp [List.length_append]; omega
      let labIf : WLabel := ⟨(pre ++ cmpCode).length + 1 + bCode.length + 1 + rCode.length + 1, 0, 0, false⟩
      by_cases hhit : armTag = tag
      · -- Matched this arm!
        have hcne : c ≠ 0 := hc_iff.mpr hhit
        have hsIf := stepN_one mod stCmp _ (step_if_empty_true mod stCmp (pre ++ cmpCode) bCode rCode post c []
          hpreCmp hb_bal hr_bal hcne
          (by change mod.funcBodies.getD st.func [] = _; simpa [mod, fnTab, hsh, List.append_assoc] using hbody)
          (by simp [stCmp, List.length_append]) rfl)
        let stIn : WState := { st with
          pc := (pre ++ cmpCode).length + 1, stack := [], labels := labIf :: st.labels }
        have hstIn : stepN mod (cmpCode.length + 1) st = some stIn := by
          have := stepN_trans hsCmp hsIf
          simpa [stIn, stCmp, labIf] using this
        have hevB : evalStmt prog fuel_inner kind slices env mem armBody = some (env', mem', cov, flow) := by
          simpa [findArm, hhit] using hev
        have hbiB : BreakInv inLoop bd' stIn.labels (stmtNestDepth armBody) :=
          breakInv_push_label labIf hbi (by simp only [armsNestDepth, Nat.max_def]; split <;> omega)
        have hpreIn : PreOk (pre ++ cmpCode ++ [AuditInstr.if_ [] []]) := preOk_append_if hpreCmp [] []
        have hout := ihStmt armBody inLoop bd' (pre ++ cmpCode ++ [AuditInstr.if_ [] []]) ([.else_] ++ rCode ++ [.end_] ++ post) stIn
          hokB (by simp only [armsNestDepth, Nat.max_def] at hndA; split at hndA <;> omega) hbiB hpreIn hlm hmem
          (by change mod.funcBodies.getD st.func [] = _; simpa [mod, fnTab, hsh, List.append_assoc] using hbody)
          (by simp [stIn, List.length_append]; omega) rfl hevB
        refine ⟨hout.1, ?_⟩
        cases flow with
        | normal =>
            obtain ⟨hvbB, kB, lB, hlmB, hsB⟩ := hout.2
            let stElse : WState := { stIn with
              pc := (pre ++ cmpCode ++ [AuditInstr.if_ [] []]).length + bCode.length,
              locals := lB, stack := [], mem := wasmMemOfLayout L mem' }
            have hsElse := stepN_one mod stElse _ (step_else_jump mod stElse
              (pre ++ cmpCode ++ [AuditInstr.if_ [] []] ++ bCode) (rCode ++ [.end_] ++ post) labIf st.labels
              (by change mod.funcBodies.getD st.func [] = _; simpa [mod, fnTab, hsh, List.append_assoc] using hbody)
              (by simp [stElse, List.length_append]; omega) rfl)
            refine ⟨fun hopt => by simp only [stepBoundsArms]; exact boundsHold_join_left (hvbB hopt),
              cmpCode.length + 1 + kB + 1, lB, hlmB, ?_⟩
            have htot := stepN_trans (stepN_trans hstIn hsB) hsElse
            have hlt : labIf.target = pre.length +
                (compileArmsCoreLayout L optI32 fnTab scope scope.length vb bd is64 scrutLoc (.cons armTag armBody rest) defaultS).length := hendPc_eq
            simpa [stIn, stElse, hlt] using htot
        | breakF =>
            obtain ⟨d', brLab, hbd', hlab', ha, hh, hil, kB, lB, hlmB, hsB⟩ := hout.2
            cases bd with
            | none => simp [bd'] at hbd'
            | some d =>
                simp only [bd', Option.map_some, Option.some.injEq] at hbd'; subst hbd'
                have hlab_orig : st.labels[d]? = some brLab := by simpa [stIn] using hlab'
                refine ⟨d, brLab, rfl, hlab_orig, ha, hh, hil, cmpCode.length + 1 + kB, lB, hlmB, ?_⟩
                have htot := stepN_trans hstIn hsB
                simpa [stIn, List.drop_succ_cons] using htot
        | returnF v =>
            obtain ⟨hckV, kB, stRet, hrf, hrc, hrg, hrm, hrs, hri, hsB⟩ := hout.2
            exact ⟨hckV, cmpCode.length + 1 + kB, stRet, hrf, hrc, hrg, hrm, hrs, hri, stepN_trans hstIn hsB⟩
      · -- Did not match this arm -> take `.else_` branch and recurse on `rest`!
        have hc0 : c = 0 := by
          by_cases hcz : c = 0
          · exact hcz
          · exact False.elim (hhit (hc_iff.mp hcz))
        have hsIf := stepN_one mod stCmp _ (step_if_empty_false mod stCmp (pre ++ cmpCode) bCode rCode post []
          hpreCmp hb_bal hr_bal
          (by change mod.funcBodies.getD st.func [] = _; simpa [mod, fnTab, hsh, List.append_assoc] using hbody)
          (by simp [stCmp, List.length_append]) (by simp [stCmp, hc0]))
        let stEl : WState := { st with
          pc := (pre ++ cmpCode).length + 1 + bCode.length + 1, stack := [], labels := labIf :: st.labels }
        have hstEl : stepN mod (cmpCode.length + 1) st = some stEl := by
          have := stepN_trans hsCmp hsIf
          simpa [stEl, stCmp, labIf] using this
        have hevR : evalStmt prog fuel_inner kind slices env mem
            (match findArm rest tag with | some b => b | none => defaultS) = some (env', mem', cov, flow) := by
          simpa [findArm, hhit] using hev
        have hbiR : BreakInv inLoop bd' stEl.labels (armsNestDepth rest (stmtNestDepth defaultS)) :=
          breakInv_push_label labIf hbi (by simp only [armsNestDepth, Nat.max_def]; split <;> omega)
        have hpreEl : PreOk (pre ++ cmpCode ++ [AuditInstr.if_ [] []] ++ bCode ++ [AuditInstr.else_]) :=
          preOk_append_else (preOk_append_balanced (preOk_append_if hpreCmp [] []) hb_bal)
        have hout := stepN_evalArms L optI32 vb prog kind slices scope retTy env env' mem mem' cov flow
          is64 scrutLoc hscr32 tag defaultS ihStmt rest inLoop bd'
          (pre ++ cmpCode ++ [AuditInstr.if_ [] []] ++ bCode ++ [AuditInstr.else_]) ([.end_] ++ post) stEl
          hokR hokD (by simp only [armsNestDepth, Nat.max_def] at hndA; split at hndA <;> omega) hbiR hpreEl hlm hscr hmem
          (by change mod.funcBodies.getD st.func [] = _; simpa [mod, fnTab, hsh, List.append_assoc] using hbody)
          (by simp [stEl, List.length_append]; omega) rfl hevR
        refine ⟨hout.1, ?_⟩
        cases flow with
        | normal =>
            obtain ⟨hvbR, kR, lR, hlmR, hsR⟩ := hout.2
            let stEnd : WState := { stEl with
              pc := (pre ++ cmpCode ++ [AuditInstr.if_ [] []] ++ bCode ++ [AuditInstr.else_]).length + rCode.length,
              locals := lR, stack := [], mem := wasmMemOfLayout L mem' }
            have hsEnd := stepN_one mod stEnd _ (step_end_pop mod stEnd
              (pre ++ cmpCode ++ [AuditInstr.if_ [] []] ++ bCode ++ [AuditInstr.else_] ++ rCode) post labIf st.labels
              (by change mod.funcBodies.getD st.func [] = _; simpa [mod, fnTab, hsh, List.append_assoc] using hbody)
              (by simp [stEnd, List.length_append]; omega) rfl)
            refine ⟨fun hopt => by simp only [stepBoundsArms]; exact boundsHold_join_right (hvbR hopt),
              cmpCode.length + 1 + kR + 1, lR, hlmR, ?_⟩
            have htot := stepN_trans (stepN_trans hstEl hsR) hsEnd
            have hpc_e : (pre ++ cmpCode ++ [AuditInstr.if_ [] []] ++ bCode ++ [AuditInstr.else_] ++ rCode).length + 1 =
                pre.length + (compileArmsCoreLayout L optI32 fnTab scope scope.length vb bd is64 scrutLoc (.cons armTag armBody rest) defaultS).length := by
              rw [hsh]; simp [List.length_append]; omega
            rw [hpc_e] at htot; simpa [stEl, stEnd] using htot
        | breakF =>
            obtain ⟨d', brLab, hbd', hlab', ha, hh, hil, kR, lR, hlmR, hsR⟩ := hout.2
            cases bd with
            | none => simp [bd'] at hbd'
            | some d =>
                simp only [bd', Option.map_some, Option.some.injEq] at hbd'; subst hbd'
                have hlab_orig : st.labels[d]? = some brLab := by simpa [stEl] using hlab'
                refine ⟨d, brLab, rfl, hlab_orig, ha, hh, hil, cmpCode.length + 1 + kR, lR, hlmR, ?_⟩
                have htot := stepN_trans hstEl hsR
                simpa [stEl, List.drop_succ_cons] using htot
        | returnF v =>
            obtain ⟨hckV, kR, stRet, hrf, hrc, hrg, hrm, hrs, hri, hsR⟩ := hout.2
            exact ⟨hckV, cmpCode.length + 1 + kR, stRet, hrf, hrc, hrg, hrm, hrs, hri, stepN_trans hstEl hsR⟩

/-- Master fuel-inductive forward simulation for `evalStmt` and `evalWhile` across
    ALL post-comptime statements (including `callStmt`, `whileStmt`, `matchStmt`,
    `catchBreak`, `ifStmt`, `store`, `assign`, `returnStmt`, `breakStmt`, `skip`,
    `bakeLut`), parameterized by ANY valid `MemoryLayout L` and optional certified
    overflow-free `i32` lowering (`optI32`). -/
theorem stepN_evalStmt_while (L : MemoryLayout) (hL : L.valid = true) (optI32 : Bool)
    (prog : CoreProg) (hprog : RuntimeProgOkLayout L prog) :
    ∀ (fuel : Nat),
      (∀ (kind : FnKind) (slices : List SliceRef) (scope : Scope) (retTy : Ty)
          (vb : VarBounds) (inLoop : Bool) (bd : Option Nat) (s : CoreStmt)
          (env env' : Env) (mem mem' : Mem) (cov : CovMask) (flow : Flow)
          (pre post : List AuditInstr) (st : WState),
        (scope.map Prod.fst).Nodup →
        (∀ p ∈ scope, isValueTy p.2 = true) →
        scope.length + 10 < 4294967296 →
        mem.WFLayout L →
        (optI32 = true → BoundsHold scope env vb) →
        runtimeStmtOk prog scope retTy inLoop s = true →
        stmtNestDepth s < 2 ^ 30 →
        BreakInv inLoop bd st.labels (stmtNestDepth s) →
        PreOk pre →
        LocalsMatch scope env st.locals →
        st.mem = wasmMemOfLayout L mem →
        (compileDevLayout L optI32 prog).funcBodies.getD st.func [] =
          pre ++ compileStmtCoreLayout L optI32 (compileDevFnTab prog) scope scope.length vb bd s ++ post →
        st.pc = pre.length →
        st.stack = [] →
        evalStmt prog fuel kind slices env mem s = some (env', mem', cov, flow) →
        StmtOutcomeLayout L optI32 (stepBoundsStmt scope vb s) (compileDevLayout L optI32 prog) scope retTy
          (pre.length + (compileStmtCoreLayout L optI32 (compileDevFnTab prog) scope scope.length vb bd s).length)
          st bd env' mem' flow) ∧
      (∀ (kind : FnKind) (slices : List SliceRef) (scope : Scope) (retTy : Ty)
          (vbInv : VarBounds) (cnt : Nat) (cond : CoreExpr) (body : CoreStmt)
          (env env' : Env) (mem mem' : Mem) (cov : CovMask) (flow : Flow)
          (pre post : List AuditInstr) (st : WState) (labOut : WLabel) (labs : List WLabel),
        (scope.map Prod.fst).Nodup →
        (∀ p ∈ scope, isValueTy p.2 = true) →
        scope.length + 10 < 4294967296 →
        mem.WFLayout L →
        (optI32 = true → BoundsHold scope env vbInv) →
        (optI32 = true → vbSubset (stepBoundsStmt scope (refineCond scope vbInv cond) body) vbInv = true) →
        runtimeStmtOk prog scope retTy false (.whileStmt cond body) = true →
        stmtNestDepth body < 2 ^ 30 →
        PreOk pre →
        LocalsMatch scope env st.locals →
        st.mem = wasmMemOfLayout L mem →
        let vbBody := if optI32 then refineCond scope vbInv cond else []
        let loopBody :=
          compileCoreExprLayout L optI32 vbInv scope scope.length cond ++
          condToI32Code scope.length (typeOfExpr scope cond) ++
          [.i32Eqz, .brIf 1] ++
          compileStmtCoreLayout L optI32 (compileDevFnTab prog) scope scope.length vbBody (some 1) body ++
          [.br 0]
        (compileDevLayout L optI32 prog).funcBodies.getD st.func [] =
          pre ++ loopBody ++ [.end_, .end_] ++ post →
        st.pc = pre.length →
        st.stack = [] →
        st.labels = ⟨pre.length, 0, 0, true⟩ :: labOut :: labs →
        labOut.arity = 0 → labOut.height = 0 → labOut.isLoop = false →
        evalWhile prog fuel kind slices cnt env mem cond body = some (env', mem', cov, flow) →
        mem'.WFLayout L ∧
        match flow with
        | .normal =>
            (optI32 = true → BoundsHold scope env' (if hasBreakStmt body then [] else vbInv)) ∧
            ∃ k locs',
              LocalsMatch scope env' locs' ∧
              stepN (compileDevLayout L optI32 prog) k st = some { st with
                pc := labOut.target, locals := locs', stack := [],
                labels := labs, mem := wasmMemOfLayout L mem' }
        | .breakF => False
        | .returnF v =>
            checkTy v retTy = true ∧
            ∃ k stRet,
              stRet.func = st.func ∧
              stRet.calls = st.calls ∧
              stRet.globals = st.globals ∧
              stRet.mem = wasmMemOfLayout L mem' ∧
              stRet.stack = [wasmValOfTy retTy v] ∧
              ((compileDevLayout L optI32 prog).funcBodies.getD st.func [])[stRet.pc]? = some .return_ ∧
              stepN (compileDevLayout L optI32 prog) k st = some stRet) := by
  let mod := compileDevLayout L optI32 prog
  let fnTab := compileDevFnTab prog
  have hmaxAst : L.maxAstNodes ≤ 16384 := maxAstNodes_le_of_valid L hL
  intro fuel
  induction fuel with
  | zero =>
      constructor
      · intro _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ hev; simp [evalStmt] at hev
      · intros; simp [evalWhile] at *
  | succ fuel ih =>
      obtain ⟨ihS, ihW⟩ := ih
      constructor
      · -- Statement simulation at `fuel + 1`
        intro kind slices scope retTy vb inLoop bd s env env' mem mem' cov flow pre post st
          hnd hval hb32 hwf hvb hok hndep hbi hpre hlm hmem hbody hpc hst hev
        cases s with
        | skip =>
            simp only [evalStmt, Option.some.injEq, Prod.mk.injEq] at hev
            obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
            refine ⟨hwf, by simpa [stepBoundsStmt] using hvb, 0, st.locals, hlm, ?_⟩
            cases st; simp only [stepN, compileStmtCoreLayout, List.length_nil, Nat.add_zero] at hpc hst hmem ⊢
            subst hpc hst hmem; rfl
        | bakeLut _ _ =>
            simp only [evalStmt, Option.some.injEq, Prod.mk.injEq] at hev
            obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
            refine ⟨hwf, by simpa [stepBoundsStmt] using hvb, 0, st.locals, hlm, ?_⟩
            cases st; simp only [stepN, compileStmtCoreLayout, List.length_nil, Nat.add_zero] at hpc hst hmem ⊢
            subst hpc hst hmem; rfl
        | assignComptime _ _ _ | comptimeFor _ _ _ _ =>
            simp [runtimeStmtOk] at hok
        | seq a b =>
            simp only [runtimeStmtOk, Bool.and_eq_true] at hok
            simp only [evalStmt] at hev
            let vb1 := if optI32 then stepBoundsStmt scope vb a else []
            cases h1 : evalStmt prog fuel kind slices env mem a with
            | none => simp [h1] at hev
            | some r1 =>
                rcases r1 with ⟨e1, m1, c1, f1⟩; rw [h1] at hev
                have hbiA := breakInv_mono hbi (by simp only [stmtNestDepth]; exact Nat.le_max_left _ _)
                have houtA := ihS kind slices scope retTy vb inLoop bd a env e1 mem m1 c1 f1 pre
                  (compileStmtCoreLayout L optI32 fnTab scope scope.length vb1 bd b ++ post) st
                  hnd hval hb32 hwf hvb hok.1 (Nat.lt_of_le_of_lt (Nat.le_max_left _ _) hndep) hbiA hpre hlm hmem
                  (by simpa [mod, fnTab, vb1, compileStmtCoreLayout, List.append_assoc] using hbody) hpc hst h1
                cases f1 with
                | returnF v =>
                    simp only [Option.some.injEq, Prod.mk.injEq] at hev
                    obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                    exact houtA
                | breakF =>
                    simp only [Option.some.injEq, Prod.mk.injEq] at hev
                    obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                    exact houtA
                | normal =>
                    dsimp only at hev
                    cases h2 : evalStmt prog fuel kind slices e1 m1 b with
                    | none => simp [h2] at hev
                    | some r2 =>
                        rcases r2 with ⟨e2, m2, c2, f2⟩; rw [h2] at hev
                        simp only [Option.some.injEq, Prod.mk.injEq] at hev
                        obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                        obtain ⟨hwf1, hvb1_raw, kA, lA, hlmA, hsA⟩ := houtA
                        have hvb1 : optI32 = true → BoundsHold scope e1 vb1 := fun hopt => by
                          simp only [vb1, hopt, ↓reduceIte]; exact hvb1_raw hopt
                        let stA : WState := { st with
                          pc := pre.length + (compileStmtCoreLayout L optI32 fnTab scope scope.length vb bd a).length,
                          locals := lA, stack := [], mem := wasmMemOfLayout L m1 }
                        have hpreB := preOk_append_balanced hpre (compileStmtCoreLayout_balanced L optI32 fnTab scope scope.length vb bd a)
                        have hbiB := breakInv_mono hbi (by simp only [stmtNestDepth]; exact Nat.le_max_right _ _)
                        have houtB := ihS kind slices scope retTy vb1 inLoop bd b e1 e2 m1 m2 c2 f2
                          (pre ++ compileStmtCoreLayout L optI32 fnTab scope scope.length vb bd a) post stA
                          hnd hval hb32 hwf1 hvb1 hok.2 (Nat.lt_of_le_of_lt (Nat.le_max_right _ _) hndep) hbiB hpreB hlmA rfl
                          (by change mod.funcBodies.getD st.func [] = _; simpa [mod, fnTab, vb1, compileStmtCoreLayout, List.append_assoc] using hbody)
                          (by simp [stA]) rfl h2
                        refine ⟨houtB.1, ?_⟩
                        cases f2 with
                        | normal =>
                            obtain ⟨hvb2, kB, lB, hlmB, hsB⟩ := houtB.2
                            refine ⟨fun hopt => by
                              have h := hvb2 hopt
                              simpa [vb1, hopt, stepBoundsStmt] using h,
                              kA + kB, lB, hlmB, ?_⟩
                            have hpc_e : (pre ++ compileStmtCoreLayout L optI32 fnTab scope scope.length vb bd a).length +
                                (compileStmtCoreLayout L optI32 fnTab scope scope.length vb1 bd b).length =
                                pre.length + (compileStmtCoreLayout L optI32 fnTab scope scope.length vb bd (.seq a b)).length := by
                              simp [compileStmtCoreLayout, vb1, List.length_append]; omega
                            have htot := stepN_trans hsA hsB
                            rw [hpc_e] at htot; simpa [stA, fnTab] using htot
                        | breakF =>
                            obtain ⟨d, brLab, hbd, hlab, ha, hh, hil, kB, lB, hlmB, hsB⟩ := houtB.2
                            exact ⟨d, brLab, hbd, hlab, ha, hh, hil, kA + kB, lB, hlmB,
                              by simpa [stA] using stepN_trans hsA hsB⟩
                        | returnF v =>
                            obtain ⟨hckV, kB, stRet, hrf, hrc, hrg, hrm, hrs, hri, hsB⟩ := houtB.2
                            exact ⟨hckV, kA + kB, stRet, hrf, hrc, hrg, hrm, hrs, hri, stepN_trans hsA hsB⟩
        | assign name e =>
            simp only [runtimeStmtOk, Bool.and_eq_true, beq_iff_eq] at hok
            obtain ⟨⟨hhas, htyEq⟩, hokE⟩ := hok
            simp only [evalStmt] at hev
            cases hevE : evalExpr kind slices env mem e with
            | none => simp [hevE] at hev
            | some pE =>
                obtain ⟨vE, cE⟩ := pE; rw [hevE] at hev
                simp only [Option.some.injEq, Prod.mk.injEq] at hev
                obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                cases hst_ty : scopeTy scope name with
                | none =>
                    -- Impossible because `scopeHas scope name = true`
                    exfalso
                    unfold scopeHas at hhas
                    obtain ⟨p, hp, hpn⟩ := List.any_eq_true.mp hhas
                    rw [beq_iff_eq] at hpn
                    have hsome : ∀ (sc : Scope), (∃ q ∈ sc, q.1 = name) → scopeTy sc name ≠ none := by
                      intro sc; induction sc with
                      | nil => intro ⟨_, hm, _⟩; cases hm
                      | cons q qs ihq =>
                          intro ⟨q', hq', hqn⟩; simp only [scopeTy, List.find?]
                          by_cases hq1 : (q.1 == name) = true
                          · simp [hq1]
                          · have hq1f : (q.1 == name) = false := Bool.eq_false_iff.mpr hq1
                            rw [hq1f]
                            rcases List.mem_cons.mp hq' with rfl | hm'
                            · exact absurd (beq_iff_eq.mpr hqn) hq1
                            · exact ihq ⟨q', hm', hqn⟩
                    exact hsome scope ⟨p, hp, hpn⟩ hst_ty
                | some tyE =>
                    rw [hst_ty] at htyEq
                    obtain ⟨hidx_lt, hidx_eq⟩ := nameIndex_nodup_getElem scope name tyE hnd hst_ty
                    have hmod : nameIndex (scope.map Prod.fst) name % 4294967296 =
                        nameIndex (scope.map Prod.fst) name := Nat.mod_eq_of_lt (by omega)
                    obtain ⟨kE, lE, hlmE, hckE, hsE⟩ := stepN_evalExpr L hL optI32 vb mod kind slices scope env mem hnd hwf hvb hb32
                      e tyE vE cE pre ([.localSet (nameIndex (scope.map Prod.fst) name % 4294967296)] ++ post) st []
                      hokE htyEq hevE hpre hlm hmem
                      (by simpa [mod, compileStmtCoreLayout, List.append_assoc] using hbody) hpc hst
                    let stE : WState := { st with
                      pc := pre.length + (compileCoreExprLayout L optI32 vb scope scope.length e).length,
                      locals := lE, stack := [wasmValOfTy tyE vE] }
                    have hfeSet : FlatExec [.localSet (nameIndex (scope.map Prod.fst) name)] lE [wasmValOfTy tyE vE]
                        (lE.set (nameIndex (scope.map Prod.fst) name) (wasmValOfTy tyE vE)) [] := by
                      exact fe_localSet (s := []) (by rw [hlmE.1]; omega) fe_nil
                    have hsSet := hfeSet mod (pre ++ compileCoreExprLayout L optI32 vb scope scope.length e) post stE
                      (by change mod.funcBodies.getD st.func [] = _; simpa [mod, compileStmtCoreLayout, hmod, List.append_assoc] using hbody)
                      (by simp [stE]) rfl rfl
                    have hlm' : LocalsMatch scope (envSet env name vE)
                        (lE.set (nameIndex (scope.map Prod.fst) name) (wasmValOfTy tyE vE)) :=
                      localsMatch_assign hlmE hnd name tyE vE hst_ty hckE
                    have hvbOut : optI32 = true → BoundsHold scope (envSet env name vE) (stepBoundsStmt scope vb (.assign name e)) := by
                      intro hopt
                      simp only [stepBoundsStmt, hst_ty]
                      by_cases hi32 : tyE = .i32
                      · subst hi32
                        simp only [beq_self_eq_true, ↓reduceIte]
                        cases heiv : exprInterval scope vb e with
                        | none => exact boundsHold_set_none (hvb hopt) name vE
                        | some iv =>
                            rcases iv with ⟨lo, hi⟩
                            obtain ⟨bE, rfl, hlo, hhi⟩ := exprInterval_sound scope kind slices env mem vb
                              (envTyped_of_localsMatch hnd hlm) (hvb hopt) e lo hi vE cE heiv hevE
                            exact boundsHold_set_some (hvb hopt) name bE lo hi hst_ty hckE hlo hhi
                      · have hne : (some tyE == some Ty.i32) = false := by
                          rw [beq_eq_false_iff_ne]; intro h; injection h with h'; exact hi32 h'
                        simp only [hne, Bool.false_eq_true, ↓reduceIte]
                        exact boundsHold_erase (hvb hopt) name vE
                    refine ⟨hwf, hvbOut, kE + 1, lE.set (nameIndex (scope.map Prod.fst) name) (wasmValOfTy tyE vE), hlm', ?_⟩
                    have htot := stepN_trans hsE hsSet
                    have hpc_e : (pre ++ compileCoreExprLayout L optI32 vb scope scope.length e).length + 1 =
                        pre.length + (compileStmtCoreLayout L optI32 fnTab scope scope.length vb bd (.assign name e)).length := by
                      simp [compileStmtCoreLayout, List.length_append]; omega
                    simp only [List.length_singleton] at htot
                    rw [hpc_e] at htot; simpa [stE, fnTab, hmem] using htot
        | store sl idx ty e =>
            simp only [runtimeStmtOk, Bool.and_eq_true, beq_iff_eq] at hok
            obtain ⟨⟨⟨⟨hsv, hidxTyOk⟩, hte⟩, hokIdx⟩, hokE⟩ := hok
            cases hti : typeOfExpr scope idx with
            | none => simp [hti] at hidxTyOk
            | some tyI =>
                rw [hti] at hidxTyOk; dsimp only at hidxTyOk
                simp only [evalStmt] at hev
                cases hevI : evalExpr kind slices env mem idx with
                | none => simp [hevI] at hev
                | some pI =>
                    obtain ⟨vI, cI⟩ := pI
                    cases hevE : evalExpr kind slices env mem e with
                    | none => simp [hevI, hevE] at hev
                    | some pE =>
                        obtain ⟨vE, cE⟩ := pE
                        rw [hevI, hevE] at hev; dsimp only at hev
                        cases hscI : scalarOf vI with
                        | none => simp [hscI] at hev
                        | some bi =>
                            cases hscE : scalarOf vE with
                            | none => simp [hscI, hscE] at hev
                            | some be =>
                                rw [hscI, hscE] at hev; dsimp only at hev
                                have hvI := scalarOf_eq_some hscI; subst hvI
                                have hvE := scalarOf_eq_some hscE; subst hvE
                                split at hev
                                · rename_i hle_sl
                                  let eff : SliceRef := { sl with off := sl.off + bi.toNat, len := ty.sizeOf }
                                  let others := slices.filter (fun o => !(o == sl))
                                  cases hsb : storeBytes kind mem { sl with off := sl.off + bi.toNat, len := ty.sizeOf } (encodeScalar ty be) (slices.filter fun o => !(o == sl)) with
                                  | none => simp [hsb] at hev
                                  | some m2 =>
                                      rw [hsb] at hev; simp only [Option.some.injEq, Prod.mk.injEq] at hev
                                      obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                                      -- Extract `eff.inBounds mem = true` and `m2 = writeSegBytes ...` from `storeBytes`
                                      have hsb_parts : eff.isMut = true ∧ eff.inBounds mem = true ∧
                                          m2 = writeSegBytes mem eff (byteList (encodeScalar ty be)) := by
                                        unfold storeBytes storeBytesDisjoint at hsb
                                        split at hsb
                                        · rename_i hc
                                          simp only [Bool.and_eq_true] at hc
                                          injection hsb with hm2
                                          exact ⟨hc.1.1.1.1, hc.1.1.2, hm2.symm⟩
                                        · cases hsb
                                      obtain ⟨hmut, hib, hm2_eq⟩ := hsb_parts
                                      have hbounds : (sl.off + bi.toNat) + ty.sizeOf ≤ segSizeOf L sl.seg := by
                                        unfold SliceRef.inBounds at hib; rw [hwf sl.seg] at hib
                                        exact of_decide_eq_true hib
                                      let idxCode := compileCoreExprLayout L optI32 vb scope scope.length idx ++ idxToI32 (some tyI)
                                      let addrCode := if sl.off == 0 then idxCode else idxCode ++ [.i32Const (BitVec.ofNat 32 sl.off), .i32Add]
                                      let eCode := compileCoreExprLayout L optI32 vb scope scope.length e
                                      let stCode := storeInstrFor ty (segBaseOf L sl.seg)
                                      have hsh : compileStmtCoreLayout L optI32 fnTab scope scope.length vb bd (.store sl idx ty e) =
                                          addrCode ++ eCode ++ stCode := by
                                        simp [compileStmtCoreLayout, hti, idxCode, addrCode, eCode, stCode]
                                      have haddr_bal : IsBalanced addrCode := by
                                        have hi_bal : IsBalanced idxCode :=
                                          IsBalanced.append (compileCoreExprLayout_balanced L optI32 vb scope scope.length idx)
                                            (isBalanced_idxToI32 (some tyI))
                                        by_cases h0 : (sl.off == 0) = true
                                        · simp [addrCode, h0, hi_bal]
                                        · simp only [addrCode, h0, Bool.false_eq_true, ↓reduceIte]
                                          exact IsBalanced.append hi_bal
                                            (IsBalanced.append (.flat (AuditInstr.i32Const (BitVec.ofNat 32 sl.off)) trivial)
                                              (.flat AuditInstr.i32Add trivial))
                                      -- Step 1: evaluate `idx` + `idxToI32` + optional `+ sl.off`
                                      have hrunAddr : ∃ kA lA, LocalsMatch scope env lA ∧
                                          stepN mod kA st = some { st with
                                            pc := pre.length + addrCode.length, locals := lA,
                                            stack := [.i32 (BitVec.ofNat 32 (sl.off + bi.toNat))] } := by
                                        by_cases h0 : sl.off = 0
                                        · have hb0 : (sl.off == 0) = true := beq_iff_eq.mpr h0
                                          have haeq : addrCode = idxCode := by simp [addrCode, hb0]
                                          obtain ⟨kI, lI, hlmI, hckI, hsI⟩ := stepN_evalExpr L hL optI32 vb mod kind slices scope env mem hnd hwf hvb hb32
                                            idx tyI (.scalar bi) cI pre (idxToI32 (some tyI) ++ eCode ++ stCode ++ post) st []
                                            hokIdx hti hevI hpre hlm hmem
                                            (by simpa [mod, fnTab, hsh, haeq, idxCode, List.append_assoc] using hbody) hpc hst
                                          let stI : WState := { st with
                                            pc := pre.length + (compileCoreExprLayout L optI32 vb scope scope.length idx).length,
                                            locals := lI, stack := [wasmValOfTy tyI (.scalar bi)] }
                                          have hsIdx := (flatExec_idxToI32 tyI bi lI [] hidxTyOk hckI) mod
                                            (pre ++ compileCoreExprLayout L optI32 vb scope scope.length idx) (eCode ++ stCode ++ post) stI
                                            (by change mod.funcBodies.getD st.func [] = _; simpa [mod, fnTab, hsh, haeq, idxCode, List.append_assoc] using hbody)
                                            (by simp [stI]) rfl rfl
                                          refine ⟨kI + (idxToI32 (some tyI)).length, lI, hlmI, ?_⟩
                                          have hpc_a : (pre ++ compileCoreExprLayout L optI32 vb scope scope.length idx).length + (idxToI32 (some tyI)).length =
                                              pre.length + addrCode.length := by rw [haeq]; simp [idxCode, List.length_append]; omega
                                          have htot := stepN_trans hsI hsIdx
                                          rw [hpc_a] at htot; simpa [stI, h0] using htot
                                        · have hb0 : (sl.off == 0) = false := beq_eq_false_iff_ne.mpr h0
                                          have haeq : addrCode = idxCode ++ [.i32Const (BitVec.ofNat 32 sl.off), .i32Add] := by
                                            simp [addrCode, hb0]
                                          obtain ⟨kI, lI, hlmI, hckI, hsI⟩ := stepN_evalExpr L hL optI32 vb mod kind slices scope env mem hnd hwf hvb hb32
                                            idx tyI (.scalar bi) cI pre
                                            (idxToI32 (some tyI) ++ [.i32Const (BitVec.ofNat 32 sl.off), .i32Add] ++ eCode ++ stCode ++ post) st []
                                            hokIdx hti hevI hpre hlm hmem
                                            (by simpa [mod, fnTab, hsh, haeq, idxCode, List.append_assoc] using hbody) hpc hst
                                          let stI : WState := { st with
                                            pc := pre.length + (compileCoreExprLayout L optI32 vb scope scope.length idx).length,
                                            locals := lI, stack := [wasmValOfTy tyI (.scalar bi)] }
                                          have hfeAdd := fe_append (flatExec_idxToI32 tyI bi lI [] hidxTyOk hckI)
                                            (fe_i32Const (v := BitVec.ofNat 32 sl.off) (s := [.i32 (BitVec.ofNat 32 bi.toNat)])
                                              (fe_i32Add (s := []) fe_nil))
                                          have hsAdd := hfeAdd mod (pre ++ compileCoreExprLayout L optI32 vb scope scope.length idx)
                                            (eCode ++ stCode ++ post) stI
                                            (by change mod.funcBodies.getD st.func [] = _; simpa [mod, fnTab, hsh, haeq, idxCode, List.append_assoc] using hbody)
                                            (by simp [stI]) rfl rfl
                                          have hbvAdd : BitVec.ofNat 32 bi.toNat + BitVec.ofNat 32 sl.off =
                                              BitVec.ofNat 32 (sl.off + bi.toNat) := by
                                            apply BitVec.eq_of_toNat_eq
                                            simp [BitVec.toNat_add, BitVec.toNat_ofNat, Nat.add_comm]
                                          refine ⟨kI + (idxToI32 (some tyI) ++ [AuditInstr.i32Const (BitVec.ofNat 32 sl.off), AuditInstr.i32Add]).length, lI, hlmI, ?_⟩
                                          have hpc_a : (pre ++ compileCoreExprLayout L optI32 vb scope scope.length idx).length +
                                              (idxToI32 (some tyI) ++ [AuditInstr.i32Const (BitVec.ofNat 32 sl.off), AuditInstr.i32Add]).length =
                                              pre.length + addrCode.length := by rw [haeq]; simp [idxCode, List.length_append]; omega
                                          have htot := stepN_trans hsI hsAdd
                                          rw [hpc_a, hbvAdd] at htot; simpa [stI] using htot
                                      obtain ⟨kA, lA, hlmA, hsA⟩ := hrunAddr
                                      let stA : WState := { st with
                                        pc := pre.length + addrCode.length, locals := lA,
                                        stack := [.i32 (BitVec.ofNat 32 (sl.off + bi.toNat))] }
                                      -- Step 2: evaluate `e` onto `[.i32 (off + bi)]`
                                      obtain ⟨kE, lE, hlmE, hckE, hsE⟩ := stepN_evalExpr L hL optI32 vb mod kind slices scope env mem hnd hwf hvb hb32
                                        e ty (.scalar be) cE (pre ++ addrCode) (stCode ++ post) stA
                                        [.i32 (BitVec.ofNat 32 (sl.off + bi.toNat))]
                                        hokE hte hevE (preOk_append_balanced hpre haddr_bal) hlmA hmem
                                        (by change mod.funcBodies.getD st.func [] = _; simpa [mod, fnTab, hsh, List.append_assoc] using hbody)
                                        (by simp [stA, List.length_append]) rfl
                                      let stE : WState := { stA with
                                        pc := (pre ++ addrCode).length + eCode.length, locals := lE,
                                        stack := [.i32 (BitVec.ofNat 32 (sl.off + bi.toNat)), wasmValOfTy ty (.scalar be)] }
                                      -- Step 3: execute `storeInstrFor`
                                      obtain ⟨hwf2, hsSt⟩ := stepN_storeInstrLayout L hL mod stE (pre ++ addrCode ++ eCode) post
                                        sl.seg ty mem (sl.off + bi.toNat) be [] hwf hsv hckE hbounds
                                        (by change mod.funcBodies.getD st.func [] = _; simpa [mod, fnTab, hsh, List.append_assoc] using hbody)
                                        (by simp [stE, stA, List.length_append]; omega) rfl hmem
                                      have heff_eq : eff = ⟨sl.seg, sl.off + bi.toNat, ty.sizeOf, true⟩ := by
                                        cases sl; simp [eff] at hmut ⊢; exact hmut
                                      rw [heff_eq] at hm2_eq
                                      rw [hm2_eq]
                                      refine ⟨hwf2, by simpa [stepBoundsStmt] using hvb, kA + kE + stCode.length, lE, hlmE, ?_⟩
                                      have htot := stepN_trans (stepN_trans hsA hsE) hsSt
                                      have hpc_e : (pre ++ addrCode ++ eCode).length + stCode.length =
                                          pre.length + (compileStmtCoreLayout L optI32 fnTab scope scope.length vb bd (.store sl idx ty e)).length := by
                                        rw [hsh]; simp [List.length_append]; omega
                                      rw [hpc_e] at htot; simpa [stA, stE, fnTab] using htot
                                · cases hev
        | breakStmt =>
            simp only [evalStmt, Option.some.injEq, Prod.mk.injEq] at hev
            obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
            cases bd with
            | none => simp [BreakInv] at hbi; simp [runtimeStmtOk, hbi] at hok
            | some d =>
                obtain ⟨_, hd32, brLab, hlab, ha, hh, hil⟩ := hbi
                have hmod : d % 4294967296 = d := Nat.mod_eq_of_lt (by omega)
                have hsBr := stepN_one mod st _ (step_br_nonloop mod st pre post d brLab
                  (by simpa [mod, compileStmtCoreLayout, hmod] using hbody) hpc hlab ha hh hil)
                exact ⟨hwf, d, brLab, rfl, hlab, ha, hh, hil, 1, st.locals, hlm, by simpa [hmem] using hsBr⟩
        | returnStmt e =>
            simp only [runtimeStmtOk, Bool.and_eq_true, beq_iff_eq] at hok
            obtain ⟨hte, hokE⟩ := hok
            simp only [evalStmt] at hev
            cases hevE : evalExpr kind slices env mem e with
            | none => simp [hevE] at hev
            | some pE =>
                obtain ⟨vE, cE⟩ := pE; rw [hevE] at hev
                simp only [Option.some.injEq, Prod.mk.injEq] at hev
                obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                obtain ⟨kE, lE, hlmE, hckE, hsE⟩ := stepN_evalExpr L hL optI32 vb mod kind slices scope env mem hnd hwf hvb hb32
                  e retTy vE cE pre ([.return_] ++ post) st [] hokE hte hevE hpre hlm hmem
                  (by simpa [mod, compileStmtCoreLayout, List.append_assoc] using hbody) hpc hst
                refine ⟨hwf, hckE, kE, { st with
                  pc := pre.length + (compileCoreExprLayout L optI32 vb scope scope.length e).length,
                  locals := lE, stack := [wasmValOfTy retTy vE] }, rfl, rfl, rfl, hmem, rfl, ?_, hsE⟩
                have hget : (mod.funcBodies.getD st.func [])[(pre ++ compileCoreExprLayout L optI32 vb scope scope.length e).length]? = some .return_ := by
                  rw [show mod.funcBodies.getD st.func [] =
                    (pre ++ compileCoreExprLayout L optI32 vb scope scope.length e) ++ [.return_] ++ post by
                    simpa [mod, compileStmtCoreLayout, List.append_assoc] using hbody]
                  exact getElem?_pre_single (pre ++ compileCoreExprLayout L optI32 vb scope scope.length e) post .return_
                simpa [List.length_append] using hget
        | ifStmt cond t e =>
            simp only [runtimeStmtOk, Bool.and_eq_true] at hok
            obtain ⟨⟨⟨hcTyOk, hokC⟩, hokT⟩, hokE⟩ := hok
            cases htc : typeOfExpr scope cond with
            | none => simp [htc] at hcTyOk
            | some tyC =>
                rw [htc] at hcTyOk; dsimp only at hcTyOk
                simp only [evalStmt] at hev
                cases hevC : evalExpr kind slices env mem cond with
                | none => simp [hevC] at hev
                | some pC =>
                    obtain ⟨vC, cC⟩ := pC; rw [hevC] at hev; dsimp only at hev
                    cases hscC : scalarOf vC with
                    | none => simp [hscC] at hev
                    | some bc =>
                        rw [hscC] at hev; dsimp only at hev
                        have hvC := scalarOf_eq_some hscC; subst hvC
                        let bd' := bd.map (· + 1)
                        let vbt := if optI32 then refineCond scope vb cond else []
                        let cCode := compileCoreExprLayout L optI32 vb scope scope.length cond
                        let c2i := condToI32Code scope.length (some tyC)
                        let tCode := compileStmtCoreLayout L optI32 fnTab scope scope.length vbt bd' t
                        let eCode := compileStmtCoreLayout L optI32 fnTab scope scope.length vb bd' e
                        have hsh : compileStmtCoreLayout L optI32 fnTab scope scope.length vb bd (.ifStmt cond t e) =
                            cCode ++ c2i ++ [.if_ [] []] ++ tCode ++ [.else_] ++ eCode ++ [.end_] := by
                          simp [compileStmtCoreLayout, htc, bd', vbt, cCode, c2i, tCode, eCode, List.append_assoc]
                        obtain ⟨kC, lC, hlmC, hckC, hsC⟩ := stepN_evalExpr L hL optI32 vb mod kind slices scope env mem hnd hwf hvb hb32
                          cond tyC (.scalar bc) cC pre (c2i ++ [.if_ [] []] ++ tCode ++ [.else_] ++ eCode ++ [.end_] ++ post) st []
                          hokC htc hevC hpre hlm hmem
                          (by simpa [mod, fnTab, hsh, List.append_assoc] using hbody) hpc hst
                        let stC : WState := { st with pc := pre.length + cCode.length, locals := lC, stack := [wasmValOfTy tyC (.scalar bc)] }
                        obtain ⟨lI, cv, hlI_len, hlI_pres, hcv_iff, hfeI⟩ := flatExec_condToI32 scope.length tyC bc lC []
                          hcTyOk hckC (by rw [hlmC.1]; omega) hb32
                        have hsI := hfeI mod (pre ++ cCode) ([.if_ [] []] ++ tCode ++ [.else_] ++ eCode ++ [.end_] ++ post) stC
                          (by change mod.funcBodies.getD st.func [] = _; simpa [mod, fnTab, hsh, List.append_assoc] using hbody)
                          (by simp [stC]) rfl rfl
                        have hlmI := localsMatch_of_pres hlmC hlI_len hlI_pres
                        let stI : WState := { st with pc := (pre ++ cCode).length + c2i.length, locals := lI, stack := [.i32 cv] }
                        have hstI : stepN mod (kC + c2i.length) st = some stI := by simpa [stC, stI] using stepN_trans hsC hsI
                        have hpreI : PreOk (pre ++ cCode ++ c2i) :=
                          preOk_append_balanced (preOk_append_balanced hpre (compileCoreExprLayout_balanced L optI32 vb scope scope.length cond))
                            (isBalanced_condToI32Code scope.length (some tyC))
                        have ht_bal := compileStmtCoreLayout_balanced L optI32 fnTab scope scope.length vbt bd' t
                        have he_bal := compileStmtCoreLayout_balanced L optI32 fnTab scope scope.length vb bd' e
                        let labIf : WLabel := ⟨(pre ++ cCode ++ c2i).length + 1 + tCode.length + 1 + eCode.length + 1, 0, 0, false⟩
                        have hendPc_eq : labIf.target = pre.length +
                            (compileStmtCoreLayout L optI32 fnTab scope scope.length vb bd (.ifStmt cond t e)).length := by
                          rw [hsh]; simp [labIf, List.length_append]; omega
                        split at hev
                        · -- `bc = 0`: take `else` branch `e`
                          rename_i hbc0
                          have hcv0 : cv = 0 := by
                            by_cases hcz : cv = 0
                            · exact hcz
                            · exact False.elim ((hcv_iff.mp hcz) hbc0)
                          cases hevE : evalStmt prog fuel kind slices env mem e with
                          | none => simp [hevE] at hev
                          | some rE =>
                              rcases rE with ⟨e2, m2, c2, f2⟩; rw [hevE] at hev
                              simp only [Option.some.injEq, Prod.mk.injEq] at hev
                              obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                              have hsIf := stepN_one mod stI _ (step_if_empty_false mod stI (pre ++ cCode ++ c2i) tCode eCode post []
                                hpreI ht_bal he_bal
                                (by change mod.funcBodies.getD st.func [] = _; simpa [mod, fnTab, hsh, List.append_assoc] using hbody)
                                (by simp [stI, List.length_append]; omega) (by simp [stI, hcv0]))
                              let stE : WState := { st with
                                pc := (pre ++ cCode ++ c2i).length + 1 + tCode.length + 1,
                                locals := lI, stack := [], labels := labIf :: st.labels }
                              have hstE : stepN mod (kC + c2i.length + 1) st = some stE := by
                                simpa [stI, stE, labIf] using stepN_trans hstI hsIf
                              have hpreE : PreOk (pre ++ cCode ++ c2i ++ [AuditInstr.if_ [] []] ++ tCode ++ [AuditInstr.else_]) :=
                                preOk_append_else (preOk_append_balanced (preOk_append_if hpreI [] []) ht_bal)
                              have hbiE := breakInv_push_label labIf hbi (by
                                simp only [stmtNestDepth]; rw [Nat.add_comm 1 (max _ _)]; exact Nat.add_le_add_right (Nat.le_max_right _ _) 1)
                              have hout := ihS kind slices scope retTy vb inLoop bd' e env e2 mem m2 c2 f2
                                (pre ++ cCode ++ c2i ++ [AuditInstr.if_ [] []] ++ tCode ++ [AuditInstr.else_]) ([.end_] ++ post) stE
                                hnd hval hb32 hwf hvb hokE (by
                                  simp only [stmtNestDepth, Nat.max_def] at hndep; split at hndep <;> omega) hbiE hpreE hlmI hmem
                                (by change mod.funcBodies.getD st.func [] = _; simpa [mod, fnTab, hsh, List.append_assoc] using hbody)
                                (by simp [stE, List.length_append]; omega) rfl hevE
                              refine ⟨hout.1, ?_⟩
                              cases f2 with
                              | normal =>
                                  obtain ⟨hvbE, kE, lE, hlmE, hsE⟩ := hout.2
                                  let stEnd : WState := { stE with
                                    pc := (pre ++ cCode ++ c2i ++ [AuditInstr.if_ [] []] ++ tCode ++ [AuditInstr.else_]).length + eCode.length,
                                    locals := lE, stack := [], mem := wasmMemOfLayout L m2 }
                                  have hsEnd := stepN_one mod stEnd _ (step_end_pop mod stEnd
                                    (pre ++ cCode ++ c2i ++ [AuditInstr.if_ [] []] ++ tCode ++ [AuditInstr.else_] ++ eCode) post labIf st.labels
                                    (by change mod.funcBodies.getD st.func [] = _; simpa [mod, fnTab, hsh, List.append_assoc] using hbody)
                                    (by simp [stEnd, List.length_append]; omega) rfl)
                                  refine ⟨fun hopt => by simp only [stepBoundsStmt]; exact boundsHold_join_right (hvbE hopt),
                                    kC + c2i.length + 1 + kE + 1, lE, hlmE, ?_⟩
                                  have hpc_e : (pre ++ cCode ++ c2i ++ [AuditInstr.if_ [] []] ++ tCode ++ [AuditInstr.else_] ++ eCode).length + 1 =
                                      pre.length + (compileStmtCoreLayout L optI32 fnTab scope scope.length vb bd (.ifStmt cond t e)).length := by
                                    rw [hsh]; simp [List.length_append]; omega
                                  have htot := stepN_trans (stepN_trans hstE hsE) hsEnd
                                  rw [hpc_e] at htot; simpa [stE, stEnd, fnTab] using htot
                              | breakF =>
                                  obtain ⟨d', brLab, hbd', hlab', ha, hh, hil, kE, lE, hlmE, hsE⟩ := hout.2
                                  cases bd with
                                  | none => simp [bd'] at hbd'
                                  | some d =>
                                      simp only [bd', Option.map_some, Option.some.injEq] at hbd'; subst hbd'
                                      refine ⟨d, brLab, rfl, by simpa [stE] using hlab', ha, hh, hil,
                                        kC + c2i.length + 1 + kE, lE, hlmE, ?_⟩
                                      simpa [stE, List.drop_succ_cons] using stepN_trans hstE hsE
                              | returnF v =>
                                  obtain ⟨hckV, kE, stRet, hrf, hrc, hrg, hrm, hrs, hri, hsE⟩ := hout.2
                                  exact ⟨hckV, kC + c2i.length + 1 + kE, stRet, hrf, hrc, hrg, hrm, hrs, hri, stepN_trans hstE hsE⟩
                        · -- `bc ≠ 0`: take `then` branch `t`
                          rename_i hbcne
                          have hcvne : cv ≠ 0 := hcv_iff.mpr hbcne
                          have hvbt : optI32 = true → BoundsHold scope env vbt := fun hopt => by
                            simp only [vbt, hopt, ↓reduceIte]
                            exact refineCond_sound scope kind slices env mem vb cond bc cC
                              (envTyped_of_localsMatch hnd hlm) (hvb hopt) hevC hbcne
                          cases hevT : evalStmt prog fuel kind slices env mem t with
                          | none => simp [hevT] at hev
                          | some rT =>
                              rcases rT with ⟨e2, m2, c2, f2⟩; rw [hevT] at hev
                              simp only [Option.some.injEq, Prod.mk.injEq] at hev
                              obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                              have hsIf := stepN_one mod stI _ (step_if_empty_true mod stI (pre ++ cCode ++ c2i) tCode eCode post cv []
                                hpreI ht_bal he_bal hcvne
                                (by change mod.funcBodies.getD st.func [] = _; simpa [mod, fnTab, hsh, List.append_assoc] using hbody)
                                (by simp [stI, List.length_append]; omega) rfl)
                              let stT : WState := { st with
                                pc := (pre ++ cCode ++ c2i).length + 1,
                                locals := lI, stack := [], labels := labIf :: st.labels }
                              have hstT : stepN mod (kC + c2i.length + 1) st = some stT := by
                                simpa [stI, stT, labIf] using stepN_trans hstI hsIf
                              have hpreT : PreOk (pre ++ cCode ++ c2i ++ [AuditInstr.if_ [] []]) := preOk_append_if hpreI [] []
                              have hbiT := breakInv_push_label labIf hbi (by
                                simp only [stmtNestDepth]; rw [Nat.add_comm 1 (max _ _)]; exact Nat.add_le_add_right (Nat.le_max_left _ _) 1)
                              have hout := ihS kind slices scope retTy vbt inLoop bd' t env e2 mem m2 c2 f2
                                (pre ++ cCode ++ c2i ++ [AuditInstr.if_ [] []]) ([.else_] ++ eCode ++ [.end_] ++ post) stT
                                hnd hval hb32 hwf hvbt hokT (by
                                  simp only [stmtNestDepth, Nat.max_def] at hndep; split at hndep <;> omega) hbiT hpreT hlmI hmem
                                (by change mod.funcBodies.getD st.func [] = _; simpa [mod, fnTab, hsh, List.append_assoc] using hbody)
                                (by simp [stT, List.length_append]; omega) rfl hevT
                              refine ⟨hout.1, ?_⟩
                              cases f2 with
                              | normal =>
                                  obtain ⟨hvbT, kT, lT, hlmT, hsT⟩ := hout.2
                                  let stElse : WState := { stT with
                                    pc := (pre ++ cCode ++ c2i ++ [AuditInstr.if_ [] []]).length + tCode.length,
                                    locals := lT, stack := [], mem := wasmMemOfLayout L m2 }
                                  have hsElse := stepN_one mod stElse _ (step_else_jump mod stElse
                                    (pre ++ cCode ++ c2i ++ [AuditInstr.if_ [] []] ++ tCode) (eCode ++ [.end_] ++ post) labIf st.labels
                                    (by change mod.funcBodies.getD st.func [] = _; simpa [mod, fnTab, hsh, List.append_assoc] using hbody)
                                    (by simp [stElse, List.length_append]; omega) rfl)
                                  refine ⟨fun hopt => by
                                    have h := hvbT hopt
                                    simp only [vbt, hopt, ↓reduceIte] at h
                                    simp only [stepBoundsStmt]; exact boundsHold_join_left h,
                                    kC + c2i.length + 1 + kT + 1, lT, hlmT, ?_⟩
                                  have htot := stepN_trans (stepN_trans hstT hsT) hsElse
                                  simpa [stT, stElse, fnTab, hendPc_eq] using htot
                              | breakF =>
                                  obtain ⟨d', brLab, hbd', hlab', ha, hh, hil, kT, lT, hlmT, hsT⟩ := hout.2
                                  cases bd with
                                  | none => simp [bd'] at hbd'
                                  | some d =>
                                      simp only [bd', Option.map_some, Option.some.injEq] at hbd'; subst hbd'
                                      refine ⟨d, brLab, rfl, by simpa [stT] using hlab', ha, hh, hil,
                                        kC + c2i.length + 1 + kT, lT, hlmT, ?_⟩
                                      simpa [stT, List.drop_succ_cons] using stepN_trans hstT hsT
                              | returnF v =>
                                  obtain ⟨hckV, kT, stRet, hrf, hrc, hrg, hrm, hrs, hri, hsT⟩ := hout.2
                                  exact ⟨hckV, kC + c2i.length + 1 + kT, stRet, hrf, hrc, hrg, hrm, hrs, hri, stepN_trans hstT hsT⟩
        | whileStmt cond body =>
            simp only [evalStmt] at hev
            let vbInv := if optI32 then loopInvFor scope vb cond body else []
            let vbBody := if optI32 then refineCond scope vbInv cond else []
            let loopBody :=
              compileCoreExprLayout L optI32 vbInv scope scope.length cond ++
              condToI32Code scope.length (typeOfExpr scope cond) ++
              [.i32Eqz, .brIf 1] ++
              compileStmtCoreLayout L optI32 fnTab scope scope.length vbBody (some 1) body ++
              [.br 0]
            let innerLoop := [.loop [] []] ++ loopBody ++ [.end_]
            have hsh : compileStmtCoreLayout L optI32 fnTab scope scope.length vb bd (.whileStmt cond body) =
                [.block [] []] ++ innerLoop ++ [.end_] := by
              simp [compileStmtCoreLayout, innerLoop, loopBody, vbInv, vbBody, List.append_assoc]
            have hlb_bal : IsBalanced loopBody :=
              IsBalanced.append
                (IsBalanced.append
                  (IsBalanced.append
                    (IsBalanced.append (compileCoreExprLayout_balanced L optI32 vbInv scope scope.length cond)
                      (isBalanced_condToI32Code scope.length (typeOfExpr scope cond)))
                    (IsBalanced.append (.flat AuditInstr.i32Eqz trivial) (.flat (AuditInstr.brIf 1) trivial)))
                  (compileStmtCoreLayout_balanced L optI32 fnTab scope scope.length vbBody (some 1) body))
                (.flat (AuditInstr.br 0) trivial)
            have hin_bal : IsBalanced innerLoop := IsBalanced.loop hlb_bal
            have hsBlk := stepN_one mod st _ (step_block_empty mod st pre innerLoop post hpre hin_bal
              (by simpa [mod, fnTab, hsh, List.append_assoc] using hbody) hpc)
            let labOut : WLabel := ⟨pre.length + 1 + innerLoop.length + 1, 0, 0, false⟩
            let stBlk : WState := { st with pc := pre.length + 1, stack := [], labels := labOut :: st.labels }
            have hsLp := stepN_one mod stBlk _ (step_loop_empty mod stBlk (pre ++ [AuditInstr.block [] []])
              (loopBody ++ [.end_, .end_] ++ post)
              (by change mod.funcBodies.getD st.func [] = _; simpa [mod, fnTab, hsh, innerLoop, List.append_assoc] using hbody)
              (by simp [stBlk, List.length_append]))
            let stLp : WState := { st with
              pc := (pre ++ [AuditInstr.block [] []]).length + 1, stack := [],
              labels := ⟨(pre ++ [AuditInstr.block [] []]).length + 1, 0, 0, true⟩ :: labOut :: st.labels }
            have hstLp : stepN mod 2 st = some stLp := by
              have := stepN_trans (by simpa [stBlk, labOut, hst] using hsBlk) hsLp
              simpa [stBlk, stLp, labOut] using this
            have hpreLp : PreOk (pre ++ [AuditInstr.block [] [], AuditInstr.loop [] []]) := by
              simpa [List.append_assoc] using preOk_append_loop (preOk_append_block hpre [] []) [] []
            have hokW : runtimeStmtOk prog scope retTy false (.whileStmt cond body) = true := hok
            have hspec := verifyLoopInv_spec scope vb cond body (stepBoundsStmt scope · body)
            have hvbInv : optI32 = true → BoundsHold scope env vbInv := fun hopt => by
              simp only [vbInv, hopt, ↓reduceIte, loopInvFor]
              exact boundsHold_of_vbSubset hspec.1 (hvb hopt)
            have hinvStep : optI32 = true → vbSubset (stepBoundsStmt scope (refineCond scope vbInv cond) body) vbInv = true := fun hopt => by
              simp only [vbInv, hopt, ↓reduceIte, loopInvFor]
              exact hspec.2
            have hout := ihW kind slices scope retTy vbInv 0 cond body env env' mem mem' cov flow
              (pre ++ [AuditInstr.block [] [], AuditInstr.loop [] []]) post stLp labOut st.labels
              hnd hval hb32 hwf hvbInv hinvStep hokW hndep hpreLp hlm hmem
              (by change mod.funcBodies.getD st.func [] = _; simpa [mod, fnTab, hsh, innerLoop, loopBody, vbBody, List.append_assoc] using hbody)
              (by simp [stLp, List.length_append]) rfl (by simp [stLp, List.length_append]) rfl rfl rfl hev
            refine ⟨hout.1, ?_⟩
            cases flow with
            | normal =>
                obtain ⟨hvbW, kW, lW, hlmW, hsW⟩ := hout.2
                refine ⟨fun hopt => by
                  have h := hvbW hopt
                  simpa [vbInv, hopt, loopInvFor, stepBoundsStmt] using h,
                  2 + kW, lW, hlmW, ?_⟩
                have htarget : labOut.target = pre.length +
                    (compileStmtCoreLayout L optI32 fnTab scope scope.length vb bd (.whileStmt cond body)).length := by
                  rw [hsh]; simp [labOut, List.length_append]; omega
                simpa [stLp, fnTab, htarget] using stepN_trans hstLp hsW
            | breakF => exact False.elim hout.2
            | returnF v =>
                obtain ⟨hckV, kW, stRet, hrf, hrc, hrg, hrm, hrs, hri, hsW⟩ := hout.2
                exact ⟨hckV, 2 + kW, stRet, hrf, hrc, hrg, hrm, hrs, hri, stepN_trans hstLp hsW⟩
        | catchBreak body onBreak =>
            simp only [runtimeStmtOk, Bool.and_eq_true] at hok
            obtain ⟨hokB, hokOB⟩ := hok
            simp only [evalStmt] at hev
            let bd' := bd.map (· + 1)
            let bCode := compileStmtCoreLayout L optI32 fnTab scope scope.length vb (some 0) body
            let obCode := compileStmtCoreLayout L optI32 fnTab scope scope.length [] bd' onBreak
            let innerBlk := [AuditInstr.block [] []] ++ bCode ++ [AuditInstr.br 1, AuditInstr.end_]
            have hsh : compileStmtCoreLayout L optI32 fnTab scope scope.length vb bd (.catchBreak body onBreak) =
                [.block [] []] ++ (innerBlk ++ obCode) ++ [.end_] := by
              simp [compileStmtCoreLayout, innerBlk, bd', bCode, obCode, List.append_assoc]
            have hb_bal := compileStmtCoreLayout_balanced L optI32 fnTab scope scope.length vb (some 0) body
            have hob_bal := compileStmtCoreLayout_balanced L optI32 fnTab scope scope.length [] bd' onBreak
            have hinner1_bal : IsBalanced (bCode ++ [AuditInstr.br 1]) := IsBalanced.append hb_bal (.flat (AuditInstr.br 1) trivial)
            have hinnerBlk_bal : IsBalanced innerBlk := by
              simpa [innerBlk, List.append_assoc] using IsBalanced.block (p := []) (r := []) hinner1_bal
            have houter_bal : IsBalanced (innerBlk ++ obCode) := IsBalanced.append hinnerBlk_bal hob_bal
            -- Enter outer block and inner block (2 steps)
            have hsOut := stepN_one mod st _ (step_block_empty mod st pre (innerBlk ++ obCode) post hpre houter_bal
              (by simpa [mod, fnTab, hsh, List.append_assoc] using hbody) hpc)
            let labOut : WLabel := ⟨pre.length + 1 + (innerBlk ++ obCode).length + 1, 0, 0, false⟩
            let stOut : WState := { st with pc := pre.length + 1, stack := [], labels := labOut :: st.labels }
            have hpreOut : PreOk (pre ++ [AuditInstr.block [] []]) := preOk_append_block hpre [] []
            have hsIn := stepN_one mod stOut _ (step_block_empty mod stOut (pre ++ [AuditInstr.block [] []])
              (bCode ++ [AuditInstr.br 1]) (obCode ++ [.end_] ++ post) hpreOut hinner1_bal
              (by change mod.funcBodies.getD st.func [] = _; simpa [mod, fnTab, hsh, innerBlk, List.append_assoc] using hbody)
              (by simp [stOut, List.length_append]))
            let labIn : WLabel := ⟨(pre ++ [AuditInstr.block [] []]).length + 1 + (bCode ++ [AuditInstr.br 1]).length + 1, 0, 0, false⟩
            let stIn : WState := { st with
              pc := (pre ++ [AuditInstr.block [] []]).length + 1, stack := [], labels := labIn :: labOut :: st.labels }
            have hstIn : stepN mod 2 st = some stIn := by
              simpa [stOut, stIn, labOut, labIn] using stepN_trans (by simpa [stOut, labOut, hst] using hsOut) hsIn
            have hpreIn : PreOk (pre ++ [AuditInstr.block [] [], AuditInstr.block [] []]) := by
              simpa [List.append_assoc] using preOk_append_block hpreOut [] []
            cases h1 : evalStmt prog fuel kind slices env mem body with
            | none => simp [h1] at hev
            | some r1 =>
                rcases r1 with ⟨e1, m1, c1, f1⟩; rw [h1] at hev
                have hndB : stmtNestDepth body < 2 ^ 30 := by
                  have h1 := Nat.le_max_left (stmtNestDepth body) (stmtNestDepth onBreak)
                  simp only [stmtNestDepth] at hndep; omega
                have hndOB : stmtNestDepth onBreak < 2 ^ 30 := by
                  have h1 := Nat.le_max_right (stmtNestDepth body) (stmtNestDepth onBreak)
                  simp only [stmtNestDepth] at hndep; omega
                have hbiB : BreakInv true (some 0) stIn.labels (stmtNestDepth body) :=
                  ⟨rfl, by omega, labIn, rfl, rfl, rfl, rfl⟩
                have houtB := ihS kind slices scope retTy vb true (some 0) body env e1 mem m1 c1 f1
                  (pre ++ [AuditInstr.block [] [], AuditInstr.block [] []]) ([.br 1, .end_] ++ obCode ++ [.end_] ++ post) stIn
                  hnd hval hb32 hwf hvb hokB hndB hbiB hpreIn hlm hmem
                  (by change mod.funcBodies.getD st.func [] = _; simpa [mod, fnTab, hsh, innerBlk, List.append_assoc] using hbody)
                  (by simp [stIn, List.length_append]) rfl h1
                have htargetOut : labOut.target = pre.length +
                    (compileStmtCoreLayout L optI32 fnTab scope scope.length vb bd (.catchBreak body onBreak)).length := by
                  rw [hsh]; simp [labOut, List.length_append]; omega
                cases f1 with
                | normal =>
                    simp only [Option.some.injEq, Prod.mk.injEq] at hev
                    obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                    obtain ⟨hwf1, hvbB, kB, lB, hlmB, hsB⟩ := houtB
                    let stBr1 : WState := { stIn with
                      pc := (pre ++ [AuditInstr.block [] [], AuditInstr.block [] []]).length + bCode.length,
                      locals := lB, stack := [], mem := wasmMemOfLayout L m1 }
                    have hsBr1 := stepN_one mod stBr1 _ (step_br_nonloop mod stBr1
                      (pre ++ [AuditInstr.block [] [], AuditInstr.block [] []] ++ bCode) ([.end_] ++ obCode ++ [.end_] ++ post) 1 labOut
                      (by change mod.funcBodies.getD st.func [] = _; simpa [mod, fnTab, hsh, innerBlk, List.append_assoc] using hbody)
                      (by simp [stBr1, List.length_append]; omega) rfl rfl rfl rfl)
                    refine ⟨hwf1, fun hopt => by simp only [stepBoundsStmt]; exact boundsHold_join_left (hvbB hopt),
                      2 + kB + 1, lB, hlmB, ?_⟩
                    have htot := stepN_trans (stepN_trans hstIn hsB) hsBr1
                    simpa [stIn, stBr1, fnTab, htargetOut] using htot
                | returnF v =>
                    simp only [Option.some.injEq, Prod.mk.injEq] at hev
                    obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                    obtain ⟨hwf1, hckV, kB, stRet, hrf, hrc, hrg, hrm, hrs, hri, hsB⟩ := houtB
                    exact ⟨hwf1, hckV, 2 + kB, stRet, hrf, hrc, hrg, hrm, hrs, hri, stepN_trans hstIn hsB⟩
                | breakF =>
                    dsimp only at hev
                    cases h2 : evalStmt prog fuel kind slices e1 m1 onBreak with
                    | none => simp [h2] at hev
                    | some r2 =>
                        rcases r2 with ⟨e2, m2, c2, f2⟩; rw [h2] at hev
                        simp only [Option.some.injEq, Prod.mk.injEq] at hev
                        obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                        obtain ⟨hwf1, d0, brLab0, hd0, hlab0, _, _, _, kB, lB, hlmB, hsB⟩ := houtB
                        injection hd0 with hd0'; subst hd0'
                        simp only [stIn, List.getElem?_cons_zero, Option.some.injEq] at hlab0; subst hlab0
                        let stOB : WState := { st with
                          pc := labIn.target, locals := lB, stack := [],
                          labels := labOut :: st.labels, mem := wasmMemOfLayout L m1 }
                        have hstOB : stepN mod (2 + kB) st = some stOB := by
                          simpa [stIn, stOB] using stepN_trans hstIn hsB
                        have hpreOB : PreOk (pre ++ [AuditInstr.block [] []] ++ innerBlk) :=
                          preOk_append_balanced hpreOut hinnerBlk_bal
                        have hbiOB := breakInv_push_label labOut hbi (by
                          simp only [stmtNestDepth]; rw [Nat.add_comm 1 (max _ _)]; exact Nat.add_le_add_right (Nat.le_max_right _ _) 1)
                        have hpcOB : stOB.pc = (pre ++ [AuditInstr.block [] []] ++ innerBlk).length := by
                          simp [stOB, labIn, innerBlk, List.length_append]; omega
                        have houtOB := ihS kind slices scope retTy [] inLoop bd' onBreak e1 e2 m1 m2 c2 f2
                          (pre ++ [AuditInstr.block [] []] ++ innerBlk) ([.end_] ++ post) stOB
                          hnd hval hb32 hwf1 (fun _ => boundsHold_nil scope e1) hokOB hndOB hbiOB hpreOB hlmB rfl
                          (by change mod.funcBodies.getD st.func [] = _; simpa [mod, fnTab, hsh, List.append_assoc] using hbody)
                          hpcOB rfl h2
                        refine ⟨houtOB.1, ?_⟩
                        cases f2 with
                        | normal =>
                            obtain ⟨hvbOB, kOB, lOB, hlmOB, hsOB⟩ := houtOB.2
                            let stEnd : WState := { stOB with
                              pc := (pre ++ [AuditInstr.block [] []] ++ innerBlk).length + obCode.length,
                              locals := lOB, stack := [], mem := wasmMemOfLayout L m2 }
                            have hsEnd := stepN_one mod stEnd _ (step_end_pop mod stEnd
                              (pre ++ [AuditInstr.block [] []] ++ innerBlk ++ obCode) post labOut st.labels
                              (by change mod.funcBodies.getD st.func [] = _; simpa [mod, fnTab, hsh, List.append_assoc] using hbody)
                              (by simp [stEnd, List.length_append]; omega) rfl)
                            refine ⟨fun hopt => by simp only [stepBoundsStmt]; exact boundsHold_join_right (hvbOB hopt),
                              2 + kB + kOB + 1, lOB, hlmOB, ?_⟩
                            have hpc_e : (pre ++ [AuditInstr.block [] []] ++ innerBlk ++ obCode).length + 1 =
                                pre.length + (compileStmtCoreLayout L optI32 fnTab scope scope.length vb bd (.catchBreak body onBreak)).length := by
                              rw [hsh]; simp [List.length_append]; omega
                            have htot := stepN_trans (stepN_trans hstOB hsOB) hsEnd
                            rw [hpc_e] at htot; simpa [stOB, stEnd, fnTab] using htot
                        | breakF =>
                            obtain ⟨d', brLab, hbd', hlab', ha, hh, hil, kOB, lOB, hlmOB, hsOB⟩ := houtOB.2
                            cases bd with
                            | none => simp [bd'] at hbd'
                            | some d =>
                                simp only [bd', Option.map_some, Option.some.injEq] at hbd'; subst hbd'
                                refine ⟨d, brLab, rfl, by simpa [stOB] using hlab', ha, hh, hil,
                                  2 + kB + kOB, lOB, hlmOB, ?_⟩
                                simpa [stOB, List.drop_succ_cons] using stepN_trans hstOB hsOB
                        | returnF v =>
                            obtain ⟨hckV, kOB, stRet, hrf, hrc, hrg, hrm, hrs, hri, hsOB⟩ := houtOB.2
                            exact ⟨hckV, 2 + kB + kOB, stRet, hrf, hrc, hrg, hrm, hrs, hri, stepN_trans hstOB hsOB⟩
        | matchStmt scrut arms defS =>
            simp only [runtimeStmtOk, Bool.and_eq_true] at hok
            obtain ⟨⟨⟨hscrTyOk, hokS⟩, hokA⟩, hokD⟩ := hok
            cases hts : typeOfExpr scope scrut with
            | none => simp [hts] at hscrTyOk
            | some tyS =>
                rw [hts] at hscrTyOk
                simp only [evalStmt] at hev
                cases hevS : evalExpr kind slices env mem scrut with
                | none => simp [hevS] at hev
                | some pS =>
                    obtain ⟨vS, cS⟩ := pS; rw [hevS] at hev; dsimp only at hev
                    -- Evaluate `scrut`
                    let sCode := compileCoreExprLayout L optI32 vb scope scope.length scrut
                    -- Extract tag and handle `tyS = .i64` vs `tyS ≠ .i64`
                    have htag_ex : ∃ tag,
                        (match vS with | .enumVal t _ => some t | .scalar b => some b.toNat | _ => none) = some tag ∧
                        ∃ covArm, evalStmt prog fuel kind slices env mem (match findArm arms tag with | some b => b | none => defS) =
                          some (env', mem', covArm, flow) := by
                      have extractArm : ∀ (tag : Nat),
                          (match findArm arms tag with
                           | some body =>
                               match evalStmt prog fuel kind slices env mem body with
                               | none => none
                               | some (e2, m2, c2, f) => some (e2, m2, cS ||| c2 ||| covMatch, f)
                           | none =>
                               match evalStmt prog fuel kind slices env mem defS with
                               | none => none
                               | some (e2, m2, c2, f) => some (e2, m2, cS ||| c2 ||| covMatchDefault, f)) =
                            some (env', mem', cov, flow) →
                          ∃ covArm, evalStmt prog fuel kind slices env mem (match findArm arms tag with | some b => b | none => defS) =
                            some (env', mem', covArm, flow) := by
                        intro tag h
                        cases hfa : findArm arms tag with
                        | some b =>
                            rw [hfa] at h; dsimp only at h
                            cases h3 : evalStmt prog fuel kind slices env mem b with
                            | none => simp [h3] at h
                            | some r =>
                                rcases r with ⟨e2, m2, c2, f2⟩; rw [h3] at h
                                simp only [Option.some.injEq, Prod.mk.injEq] at h
                                obtain ⟨rfl, rfl, rfl, rfl⟩ := h; exact ⟨c2, rfl⟩
                        | none =>
                            rw [hfa] at h; dsimp only at h
                            cases h3 : evalStmt prog fuel kind slices env mem defS with
                            | none => simp [h3] at h
                            | some r =>
                                rcases r with ⟨e2, m2, c2, f2⟩; rw [h3] at h
                                simp only [Option.some.injEq, Prod.mk.injEq] at h
                                obtain ⟨rfl, rfl, rfl, rfl⟩ := h; exact ⟨c2, rfl⟩
                      cases vS with
                      | structVal _ => cases hev
                      | voidVal => cases hev
                      | enumVal tag vp => exact ⟨tag, rfl, extractArm tag hev⟩
                      | scalar b => exact ⟨b.toNat, rfl, extractArm b.toNat hev⟩
                    obtain ⟨tag, hvS_tag, covArm, hevArm⟩ := htag_ex
                    by_cases h64 : tyS = .i64
                    · subst h64
                      let t64 := scope.length % 4294967296
                      let aCode := compileArmsCoreLayout L optI32 fnTab scope scope.length vb bd true t64 arms defS
                      have hsh : compileStmtCoreLayout L optI32 fnTab scope scope.length vb bd (.matchStmt scrut arms defS) =
                          sCode ++ [.localSet t64] ++ aCode := by
                        simp [compileStmtCoreLayout, hts, sCode, t64, aCode, List.append_assoc]
                      obtain ⟨kS, lS, hlmS, hckS, hsS⟩ := stepN_evalExpr L hL optI32 vb mod kind slices scope env mem hnd hwf hvb hb32
                        scrut .i64 vS cS pre ([.localSet t64] ++ aCode ++ post) st []
                        hokS hts hevS hpre hlm hmem
                        (by simpa [mod, fnTab, hsh, List.append_assoc] using hbody) hpc hst
                      have htag_sc : ∃ b : BitVec 128, vS = .scalar b ∧ b.toNat = tag ∧ tag < 2 ^ 64 := by
                        cases vS with
                        | scalar b =>
                            simp only [Option.some.injEq] at hvS_tag
                            have hlt : b.toNat < 2 ^ 64 := by simpa [Ty.scalarWidth] using checkTy_scalar_lt hckS
                            exact ⟨b, rfl, hvS_tag, hvS_tag ▸ hlt⟩
                        | _ => exact Bool.noConfusion hckS
                      obtain ⟨b, rfl, hbt, htag64⟩ := htag_sc
                      have hm64 : t64 = scope.length := Nat.mod_eq_of_lt (by omega)
                      let stS : WState := { st with pc := pre.length + sCode.length, locals := lS, stack := [.i64 (BitVec.ofNat 64 tag)] }
                      have hfeSet64 : FlatExec [.localSet scope.length] lS [.i64 (BitVec.ofNat 64 tag)]
                          (lS.set scope.length (.i64 (BitVec.ofNat 64 tag))) [] := by
                        exact fe_localSet (s := []) (by rw [hlmS.1]; omega) fe_nil
                      have hsSet := hfeSet64 mod (pre ++ sCode) (aCode ++ post) stS
                        (by change mod.funcBodies.getD st.func [] = _; simpa [mod, fnTab, hsh, hm64, List.append_assoc] using hbody)
                        (by simp [stS]) rfl rfl
                      have hstA : stepN mod (kS + 1) st = some { st with
                          pc := (pre ++ sCode).length + 1,
                          locals := lS.set scope.length (.i64 (BitVec.ofNat 64 tag)), stack := [] } := by
                        have hsS' : stepN mod kS st = some stS := by simpa [stS, wasmValOfTy, hbt] using hsS
                        simpa [stS] using stepN_trans hsS' hsSet
                      have hlmA := localsMatch_set_scratch hlmS scope.length (Nat.le_refl _) (.i64 (BitVec.ofNat 64 tag))
                      let stA : WState := { st with
                        pc := (pre ++ sCode).length + 1,
                        locals := lS.set scope.length (.i64 (BitVec.ofNat 64 tag)), stack := [] }
                      have hpreA := preOk_append_balanced
                        (preOk_append_balanced hpre (compileCoreExprLayout_balanced L optI32 vb scope scope.length scrut))
                        (.flat (AuditInstr.localSet t64) trivial)
                      have hloc64 : stA.locals[t64]? = some (.i64 (BitVec.ofNat 64 tag)) := by
                        simp only [stA, hm64]; exact List.getElem?_set_self (by rw [hlmS.1]; omega)
                      have hout := stepN_evalArms L optI32 vb prog kind slices scope retTy env env' mem mem' covArm flow
                        true t64 (by rw [hm64]; omega) tag defS
                        (fun s' il bd' pre' post' st' hok' hnd' hbi' hpre' hlm' hmem' hbd' hpc' hst' hev' =>
                          ihS kind slices scope retTy vb il bd' s' env env' mem mem' covArm flow pre' post' st'
                            hnd hval hb32 hwf hvb hok' hnd' hbi' hpre' hlm' hmem' hbd' hpc' hst' hev')
                        arms inLoop bd (pre ++ sCode ++ [AuditInstr.localSet t64]) post stA
                        hokA hokD hndep hbi hpreA hlmA ⟨htag64, hloc64⟩ hmem
                        (by change mod.funcBodies.getD st.func [] = _; simpa [mod, fnTab, hsh, List.append_assoc] using hbody)
                        (by simp [stA, List.length_append]; omega) rfl hevArm
                      refine ⟨hout.1, ?_⟩
                      cases flow with
                      | normal =>
                          obtain ⟨hvbA, kA, lA, hlmA', hsA⟩ := hout.2
                          refine ⟨by simpa [stepBoundsStmt] using hvbA, kS + 1 + kA, lA, hlmA', ?_⟩
                          have hpc_e : (pre ++ sCode ++ [AuditInstr.localSet t64]).length + aCode.length =
                              pre.length + (compileStmtCoreLayout L optI32 fnTab scope scope.length vb bd (.matchStmt scrut arms defS)).length := by
                            rw [hsh]; simp [List.length_append]; omega
                          have htot := stepN_trans hstA hsA
                          rw [hpc_e] at htot; simpa [stA, fnTab] using htot
                      | breakF =>
                          obtain ⟨d, brLab, hbd, hlab, ha, hh, hil, kA, lA, hlmA', hsA⟩ := hout.2
                          exact ⟨d, brLab, hbd, hlab, ha, hh, hil, kS + 1 + kA, lA, hlmA',
                            by simpa [stA] using stepN_trans hstA hsA⟩
                      | returnF v =>
                          obtain ⟨hckV, kA, stRet, hrf, hrc, hrg, hrm, hrs, hri, hsA⟩ := hout.2
                          exact ⟨hckV, kS + 1 + kA, stRet, hrf, hrc, hrg, hrm, hrs, hri, stepN_trans hstA hsA⟩
                    · -- `tyS ≠ .i64`: either scalar with `width ≤ 32` or `.enumTy n ps`
                      let t32 := (scope.length + 1) % 4294967296
                      let aCode := compileArmsCoreLayout L optI32 fnTab scope scope.length vb bd false t32 arms defS
                      have hsh : compileStmtCoreLayout L optI32 fnTab scope scope.length vb bd (.matchStmt scrut arms defS) =
                          sCode ++ [.localSet t32] ++ aCode := by
                        unfold compileStmtCoreLayout; dsimp only; rw [hts]
                        cases tyS <;> first
                          | exact absurd rfl h64
                          | (simp [Ty.isScalar] at hscrTyOk; done)
                          | simp [sCode, t32, aCode, idxToI32, List.append_assoc]
                      obtain ⟨kS, lS, hlmS, hckS, hsS⟩ := stepN_evalExpr L hL optI32 vb mod kind slices scope env mem hnd hwf hvb hb32
                        scrut tyS vS cS pre ([.localSet t32] ++ aCode ++ post) st []
                        hokS hts hevS hpre hlm hmem
                        (by simpa [mod, fnTab, hsh, List.append_assoc] using hbody) hpc hst
                      have htag_w32 : tag < 2 ^ 32 ∧ wasmValOfTy tyS vS = .i32 (BitVec.ofNat 32 tag) := by
                        cases tyS
                        case enumTy n ps =>
                          cases vS with
                          | enumVal t vp =>
                              simp only [Option.some.injEq] at hvS_tag; subst hvS_tag
                              have henv : ∀ (i : Nat) (hi : i < scope.length),
                                  ∃ v, envLookup env (scope[i]).1 = some v ∧ checkTy v (scope[i]).2 = true :=
                                fun i hi => by obtain ⟨v, hl, hc, _⟩ := hlm.2 i hi; exact ⟨v, hl, hc⟩
                              exact ⟨enum_tag_lt_2p32 kind slices scope env mem hnd hval henv scrut n ps t vp cS hokS hts hevS, rfl⟩
                          | _ => exact Bool.noConfusion hckS
                        case i64 => exact absurd rfl h64
                        all_goals
                          first
                          | exact Bool.noConfusion hscrTyOk
                          | (cases vS with
                             | scalar b =>
                                 simp only [Option.some.injEq] at hvS_tag; subst hvS_tag
                                 have hlt32 : b.toNat < 2 ^ 32 :=
                                   Nat.lt_of_lt_of_le (checkTy_scalar_lt hckS)
                                     (Nat.pow_le_pow_right (by decide : 0 < 2) (by decide))
                                 exact ⟨hlt32, rfl⟩
                             | _ => exact Bool.noConfusion hckS)
                      obtain ⟨htag32, hwv32⟩ := htag_w32
                      have hm32 : t32 = scope.length + 1 := Nat.mod_eq_of_lt (by omega)
                      let stS : WState := { st with pc := pre.length + sCode.length, locals := lS, stack := [.i32 (BitVec.ofNat 32 tag)] }
                      have hfeSet32 : FlatExec [.localSet (scope.length + 1)] lS [.i32 (BitVec.ofNat 32 tag)]
                          (lS.set (scope.length + 1) (.i32 (BitVec.ofNat 32 tag))) [] := by
                        exact fe_localSet (s := []) (by rw [hlmS.1]; omega) fe_nil
                      have hsSet := hfeSet32 mod (pre ++ sCode) (aCode ++ post) stS
                        (by change mod.funcBodies.getD st.func [] = _; simpa [mod, fnTab, hsh, hm32, List.append_assoc] using hbody)
                        (by simp [stS]) rfl rfl
                      have hstA : stepN mod (kS + 1) st = some { st with
                          pc := (pre ++ sCode).length + 1,
                          locals := lS.set (scope.length + 1) (.i32 (BitVec.ofNat 32 tag)), stack := [] } := by
                        have hsS' : stepN mod kS st = some stS := by simpa [stS, hwv32] using hsS
                        simpa [stS] using stepN_trans hsS' hsSet
                      have hlmA := localsMatch_set_scratch hlmS (scope.length + 1) (by omega) (.i32 (BitVec.ofNat 32 tag))
                      let stA : WState := { st with
                        pc := (pre ++ sCode).length + 1,
                        locals := lS.set (scope.length + 1) (.i32 (BitVec.ofNat 32 tag)), stack := [] }
                      have hpreA := preOk_append_balanced
                        (preOk_append_balanced hpre (compileCoreExprLayout_balanced L optI32 vb scope scope.length scrut))
                        (.flat (AuditInstr.localSet t32) trivial)
                      have hloc32 : stA.locals[t32]? = some (.i32 (BitVec.ofNat 32 tag)) := by
                        simp only [stA, hm32]; exact List.getElem?_set_self (by rw [hlmS.1]; omega)
                      have hout := stepN_evalArms L optI32 vb prog kind slices scope retTy env env' mem mem' covArm flow
                        false t32 (by rw [hm32]; omega) tag defS
                        (fun s' il bd' pre' post' st' hok' hnd' hbi' hpre' hlm' hmem' hbd' hpc' hst' hev' =>
                          ihS kind slices scope retTy vb il bd' s' env env' mem mem' covArm flow pre' post' st'
                            hnd hval hb32 hwf hvb hok' hnd' hbi' hpre' hlm' hmem' hbd' hpc' hst' hev')
                        arms inLoop bd (pre ++ sCode ++ [AuditInstr.localSet t32]) post stA
                        hokA hokD hndep hbi hpreA hlmA ⟨htag32, hloc32⟩ hmem
                        (by change mod.funcBodies.getD st.func [] = _; simpa [mod, fnTab, hsh, List.append_assoc] using hbody)
                        (by simp [stA, List.length_append]; omega) rfl hevArm
                      refine ⟨hout.1, ?_⟩
                      cases flow with
                      | normal =>
                          obtain ⟨hvbA, kA, lA, hlmA', hsA⟩ := hout.2
                          refine ⟨by simpa [stepBoundsStmt] using hvbA, kS + 1 + kA, lA, hlmA', ?_⟩
                          have hpc_e : (pre ++ sCode ++ [AuditInstr.localSet t32]).length + aCode.length =
                              pre.length + (compileStmtCoreLayout L optI32 fnTab scope scope.length vb bd (.matchStmt scrut arms defS)).length := by
                            rw [hsh]; simp [List.length_append]; omega
                          have htot := stepN_trans hstA hsA
                          rw [hpc_e] at htot; simpa [stA, fnTab] using htot
                      | breakF =>
                          obtain ⟨d, brLab, hbd, hlab, ha, hh, hil, kA, lA, hlmA', hsA⟩ := hout.2
                          exact ⟨d, brLab, hbd, hlab, ha, hh, hil, kS + 1 + kA, lA, hlmA',
                            by simpa [stA] using stepN_trans hstA hsA⟩
                      | returnF v =>
                          obtain ⟨hckV, kA, stRet, hrf, hrc, hrg, hrm, hrs, hri, hsA⟩ := hout.2
                          exact ⟨hckV, kS + 1 + kA, stRet, hrf, hrc, hrg, hrm, hrs, hri, stepN_trans hstA hsA⟩
        | callStmt fn args result =>
            simp only [evalStmt] at hev
            cases hlu : lookupFn prog fn with
            | none => simp [hlu] at hev
            | some callee =>
                rw [hlu] at hev; dsimp only at hev
                simp only [runtimeStmtOk, hlu, Bool.and_eq_true, beq_iff_eq] at hok
                obtain ⟨⟨_, hresTy⟩, hargsOk⟩ := hok
                obtain ⟨fIdx, hfIdx_lt, hfn_eq, hfnIdx⟩ := lookupFn_getElem_nodup prog hprog.2.2.1 fn callee hlu
                have hfMem : callee ∈ prog.fns := hfn_eq ▸ List.getElem_mem hfIdx_lt
                obtain ⟨hndC, hvalC, _, hretC, hokC⟩ := hprog.2.2.2.2 callee hfMem
                have hszC := progSize_fn_bound_layout L.maxAstNodes prog hprog.2.1 callee hfMem
                have hnfns := progSize_fns_len_layout L.maxAstNodes prog hprog.2.1
                have hfIdx_mod : fIdx % 4294967296 = fIdx := Nat.mod_eq_of_lt (by omega)
                cases hevArgs : evalExprList kind slices env mem args with
                | none => simp [hevArgs] at hev
                | some pArgs =>
                    obtain ⟨vals, c0⟩ := pArgs; rw [hevArgs] at hev; dsimp only at hev
                    let aCode := compileCoreListLayout L optI32 vb scope scope.length args
                    let resLoc := nameIndex (scope.map Prod.fst) result % 4294967296
                    have hsh : compileStmtCoreLayout L optI32 fnTab scope scope.length vb bd (.callStmt fn args result) =
                        aCode ++ [.call fIdx, .localSet resLoc] := by
                      simp [compileStmtCoreLayout, fnTab, hfnIdx, hfIdx_mod, aCode, resLoc]
                    -- Step 1: evaluate arguments onto stack
                    obtain ⟨kA, lA, hlmA, hvals_len, hvals_ck, hsA⟩ := stepN_evalExprList L hL optI32 vb mod kind slices scope env mem hnd hwf hvb hb32
                      args callee.params vals c0 pre ([.call fIdx, .localSet resLoc] ++ post) st []
                      hargsOk hevArgs hpre hlm hmem
                      (by simpa [mod, fnTab, hsh, List.append_assoc] using hbody) hpc hst
                    let wargs := List.zipWith (fun p v => wasmValOfTy p.2 v) callee.params vals
                    let stCall : WState := { st with pc := pre.length + aCode.length, locals := lA, stack := wargs }
                    -- Step 2: execute `.call fIdx`
                    have hwargs_len : wargs.length = callee.params.length := by simp [wargs, hvals_len]
                    have hwargs_ty : wargs.map WVal.ty = callee.params.map (fun p => tyToWTy p.2) := by
                      apply List.ext_getElem (by simp [hwargs_len])
                      intro i hi1 hi2
                      simp only [List.getElem_map, wargs, List.getElem_zipWith]
                      exact wasmValOfTy_ty _ _
                    let calleeLocs := wargs ++ (callee.locals.map (fun p => tyToWTy p.2) ++ scratchLocalTys).map WVal.zeroOf
                    let save : WSave := ⟨st.func, (pre ++ aCode).length + 1, lA, [], st.labels⟩
                    let stCallee : WState := ⟨fIdx, 0, calleeLocs, [], [], save :: st.calls, wasmMemOfLayout L mem, st.globals⟩
                    have hsCall : wasmStep mod stCall = .cont stCallee := by
                      unfold wasmStep; dsimp only
                      have hget : (mod.funcBodies.getD st.func [])[stCall.pc]? = some (.call fIdx) := by
                        rw [show mod.funcBodies.getD st.func [] = (pre ++ aCode) ++ [.call fIdx] ++ ([.localSet resLoc] ++ post) by
                          simpa [mod, fnTab, hsh, List.append_assoc] using hbody]
                        simpa [stCall, List.length_append] using getElem?_pre_single (pre ++ aCode) ([.localSet resLoc] ++ post) (.call fIdx)
                      rw [hget]; dsimp only
                      rw [compileDevLayout_funcSig L optI32 prog fIdx hfIdx_lt, compileDevLayout_funcBody L optI32 prog fIdx hfIdx_lt, hfn_eq]
                      simp only [mod, stCall, popN, List.length_map, hwargs_len, Nat.le_refl, ↓reduceIte,
                        Nat.sub_self, List.drop_zero, List.take_zero, hwargs_ty,
                        compileDevLayout_funcLocals_getD L optI32 prog fIdx hfIdx_lt, hfn_eq, hmem, stCallee, calleeLocs, save, List.length_append]
                    -- Step 3: run `callee.body` via `ihS`
                    have hlmC := localsMatch_envInit_args callee vals hndC hvalC hvals_len hvals_ck
                    have hcb32 : (callee.params ++ callee.locals).length + 10 < 4294967296 := by
                      simp only [List.length_append]; omega
                    have hcndep : stmtNestDepth callee.body < 2 ^ 30 :=
                      Nat.lt_of_le_of_lt (stmtNestDepth_le_size2 callee.body) (by omega)
                    let vbC := if optI32 then initFnBounds callee else []
                    have hvbC : optI32 = true → BoundsHold (callee.params ++ callee.locals) (envInit callee vals) vbC := fun hopt => by
                      simp only [vbC, hopt, ↓reduceIte]; exact boundsHold_initFnBounds callee vals hndC
                    cases hevC : evalStmt prog fuel callee.kind (callee.slices ++ slices) (envInit callee vals) mem callee.body with
                    | none => simp [hevC] at hev
                    | some rC =>
                        rcases rC with ⟨eC, m2, c2, fC⟩; rw [hevC] at hev
                        have houtC := ihS callee.kind (callee.slices ++ slices) (callee.params ++ callee.locals) callee.retTy
                          vbC false none callee.body (envInit callee vals) eC mem m2 c2 fC []
                          [zeroConstOfWTy (tyToWTy callee.retTy)] stCallee
                          hndC hvalC hcb32 hwf hvbC hokC hcndep rfl preOk_nil hlmC rfl
                          (by change mod.funcBodies.getD fIdx [] = _; rw [compileDevLayout_funcBody_getD L optI32 prog fIdx hfIdx_lt, hfn_eq]; rfl)
                          rfl rfl hevC
                        -- Unify `.returnF v` and `.normal` (only when `callee.retTy = .void`) into a return back to caller!
                        have hret_back : ∃ resVal, env' = envSet env result resVal ∧ mem' = m2 ∧ flow = .normal ∧
                            checkTy resVal callee.retTy = true ∧
                            ∃ kRet, stepN mod kRet stCallee = some { st with
                              pc := (pre ++ aCode).length + 1, locals := lA,
                              stack := [wasmValOfTy callee.retTy resVal], mem := wasmMemOfLayout L m2 } := by
                          cases fC with
                          | breakF => cases hev
                          | returnF v =>
                              simp only [Option.some.injEq, Prod.mk.injEq] at hev
                              obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                              obtain ⟨_, hckV, kB, stRet, hrf, hrc, hrg, hrm, hrs, hri, hsB⟩ := houtC
                              have hsRet : wasmStep mod stRet = .cont { st with
                                  pc := (pre ++ aCode).length + 1, locals := lA,
                                  stack := [wasmValOfTy callee.retTy v], mem := wasmMemOfLayout L m2 } := by
                                unfold wasmStep; dsimp only
                                rw [hrf]
                                rw [hri, compileDevLayout_funcSig L optI32 prog fIdx hfIdx_lt, hfn_eq]
                                unfold doReturn; rw [hrs, hrc, hrg]
                                simp only [stCallee, List.length_singleton, popN, Nat.le_refl, ↓reduceIte,
                                  Nat.sub_self, List.drop_zero, List.take_zero, List.nil_append, save, hrm]
                              exact ⟨v, rfl, rfl, rfl, hckV, kB + 1, stepN_trans hsB (stepN_one mod stRet _ hsRet)⟩
                          | normal =>
                              simp only [Option.some.injEq, Prod.mk.injEq] at hev
                              obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                              have hvoid : callee.retTy = .void := by
                                simp only [Bool.or_eq_true, beq_iff_eq] at hretC
                                rcases hretC with hv | hdr
                                · exact hv
                                · obtain ⟨_, hc⟩ := definitelyReturns_returns prog fuel callee.kind (callee.slices ++ slices)
                                    (callee.params ++ callee.locals) callee.retTy (envInit callee vals) eC mem m2 callee.body c2 .normal
                                    hokC hdr hevC
                                  cases hc
                              obtain ⟨_, _, kB, lB, _, hsB⟩ := houtC
                              let bBody := compileStmtCoreLayout L optI32 fnTab (callee.params ++ callee.locals) (callee.params ++ callee.locals).length vbC none callee.body
                              let stZero : WState := { stCallee with pc := bBody.length, locals := lB, stack := [], mem := wasmMemOfLayout L m2 }
                              have hsZero := (fe_i32Const (v := 0) (s := []) fe_nil) mod bBody [] stZero
                                (by change mod.funcBodies.getD fIdx [] = _; rw [compileDevLayout_funcBody_getD L optI32 prog fIdx hfIdx_lt, hfn_eq]; simp [compileFnBodyLayout, bBody, vbC, fnTab, compileDevFnTab, hvoid, tyToWTy, zeroConstOfWTy])
                                rfl rfl rfl
                              let stEnd : WState := { stZero with pc := bBody.length + 1, stack := [.i32 0] }
                              have hsRet : wasmStep mod stEnd = .cont { st with
                                  pc := (pre ++ aCode).length + 1, locals := lA,
                                  stack := [.i32 0], mem := wasmMemOfLayout L m2 } := by
                                unfold wasmStep; dsimp only
                                have hnone : (mod.funcBodies.getD fIdx [])[bBody.length + 1]? = none := by
                                  rw [compileDevLayout_funcBody_getD L optI32 prog fIdx hfIdx_lt, hfn_eq]
                                  apply List.getElem?_eq_none; simp [compileFnBodyLayout, bBody, vbC, fnTab, compileDevFnTab, hvoid, tyToWTy, zeroConstOfWTy]
                                rw [show stEnd.func = fIdx from rfl, show stEnd.pc = bBody.length + 1 from rfl, hnone,
                                  compileDevLayout_funcSig L optI32 prog fIdx hfIdx_lt, hfn_eq]
                                unfold doReturn
                                simp only [stEnd, stZero, stCallee, save, List.length_singleton, popN,
                                  Nat.le_refl, ↓reduceIte, Nat.sub_self, List.drop_zero, List.take_zero, List.nil_append]
                              refine ⟨.voidVal, rfl, rfl, rfl, by rw [hvoid]; rfl, kB + 1 + 1, ?_⟩
                              rw [hvoid]
                              exact stepN_trans (stepN_trans (by simpa [stZero, bBody, fnTab] using hsB) hsZero)
                                (stepN_one mod stEnd _ hsRet)
                        obtain ⟨resVal, rfl, rfl, rfl, hckRes, kRet, hsRet⟩ := hret_back
                        -- Step 4: `.localSet resLoc` in caller
                        obtain ⟨hidx_lt, _⟩ := nameIndex_nodup_getElem scope result callee.retTy hnd hresTy
                        have hres_mod : resLoc = nameIndex (scope.map Prod.fst) result := Nat.mod_eq_of_lt (by omega)
                        let stPostCall : WState := { st with
                          pc := (pre ++ aCode).length + 1, locals := lA,
                          stack := [wasmValOfTy callee.retTy resVal], mem := wasmMemOfLayout L mem' }
                        have hfeSetR : FlatExec [.localSet (nameIndex (scope.map Prod.fst) result)] lA
                            [wasmValOfTy callee.retTy resVal]
                            (lA.set (nameIndex (scope.map Prod.fst) result) (wasmValOfTy callee.retTy resVal)) [] := by
                          exact fe_localSet (s := []) (by rw [hlmA.1]; omega) fe_nil
                        have hsSet := hfeSetR mod (pre ++ aCode ++ [AuditInstr.call fIdx]) post stPostCall
                          (by change mod.funcBodies.getD st.func [] = _; simpa [mod, fnTab, hsh, hres_mod, List.append_assoc] using hbody)
                          (by simp [stPostCall, List.length_append]; omega) rfl rfl
                        have hlm' := localsMatch_assign hlmA hnd result callee.retTy resVal hresTy hckRes
                        refine ⟨houtC.1, fun hopt => by simp only [stepBoundsStmt]; exact boundsHold_erase (hvb hopt) result resVal,
                          kA + 1 + kRet + 1,
                          lA.set (nameIndex (scope.map Prod.fst) result) (wasmValOfTy callee.retTy resVal), hlm', ?_⟩
                        have htot := stepN_trans (stepN_trans (stepN_trans hsA (stepN_one mod stCall _ hsCall)) hsRet) hsSet
                        have hpc_e : (pre ++ aCode ++ [AuditInstr.call fIdx]).length + 1 =
                            pre.length + (compileStmtCoreLayout L optI32 fnTab scope scope.length vb bd (.callStmt fn args result)).length := by
                          rw [hsh]; simp [List.length_append]; omega
                        simp only [List.length_singleton] at htot
                        rw [hpc_e] at htot; simpa [stCall, stPostCall, fnTab] using htot
      · -- `evalWhile` simulation at `fuel + 1`
        intro kind slices scope retTy vbInv cnt cond body env env' mem mem' cov flow pre post st labOut labs
          hnd hval hb32 hwf hvbInv hinvStep hok hndep hpre hlm hmem vbBody loopBody hbody hpc hst hlabs ha hh hil hev
        simp only [runtimeStmtOk, Bool.and_eq_true] at hok
        obtain ⟨⟨hcTyOk, hokC⟩, hokB⟩ := hok
        cases htc : typeOfExpr scope cond with
        | none => simp [htc] at hcTyOk
        | some tyC =>
            rw [htc] at hcTyOk; dsimp only at hcTyOk
            simp only [evalWhile] at hev
            cases hevC : evalExpr kind slices env mem cond with
            | none => simp [hevC] at hev
            | some pC =>
                obtain ⟨vC, cC⟩ := pC; rw [hevC] at hev; dsimp only at hev
                cases hscC : scalarOf vC with
                | none => simp [hscC] at hev
                | some bc =>
                    rw [hscC] at hev; dsimp only at hev
                    have hvC := scalarOf_eq_some hscC; subst hvC
                    let cCode := compileCoreExprLayout L optI32 vbInv scope scope.length cond
                    let c2i := condToI32Code scope.length (some tyC)
                    let bCode := compileStmtCoreLayout L optI32 fnTab scope scope.length vbBody (some 1) body
                    have hlb_eq : loopBody = cCode ++ c2i ++ [AuditInstr.i32Eqz, AuditInstr.brIf 1] ++ bCode ++ [AuditInstr.br 0] := by
                      simp [loopBody, htc, cCode, c2i, bCode, fnTab]
                    -- Step 1: evaluate `cond` + `condToI32` + `.i32Eqz`
                    obtain ⟨kC, lC, hlmC, hckC, hsC⟩ := stepN_evalExpr L hL optI32 vbInv mod kind slices scope env mem hnd hwf hvbInv hb32
                      cond tyC (.scalar bc) cC pre
                      (c2i ++ [.i32Eqz, .brIf 1] ++ bCode ++ [.br 0, .end_, .end_] ++ post) st []
                      hokC htc hevC hpre hlm hmem
                      (by simpa [mod, fnTab, hlb_eq, List.append_assoc] using hbody) hpc hst
                    let stC : WState := { st with pc := pre.length + cCode.length, locals := lC, stack := [wasmValOfTy tyC (.scalar bc)] }
                    obtain ⟨lI, cv, hlI_len, hlI_pres, hcv_iff, hfeI⟩ := flatExec_condToI32 scope.length tyC bc lC []
                      hcTyOk hckC (by rw [hlmC.1]; omega) hb32
                    have hfeEqz := fe_append hfeI (fe_i32Eqz fe_nil)
                    have hsEqz := hfeEqz mod (pre ++ cCode) ([.brIf 1] ++ bCode ++ [.br 0, .end_, .end_] ++ post) stC
                      (by change mod.funcBodies.getD st.func [] = _; simpa [mod, fnTab, hlb_eq, List.append_assoc] using hbody)
                      (by simp [stC]) rfl rfl
                    have hlmI := localsMatch_of_pres hlmC hlI_len hlI_pres
                    let eqzVal : BitVec 32 := if cv == 0 then 1 else 0
                    let stEqz : WState := { st with
                      pc := (pre ++ cCode).length + (c2i ++ [AuditInstr.i32Eqz]).length,
                      locals := lI, stack := [.i32 eqzVal] }
                    have hstEqz : stepN mod (kC + (c2i ++ [AuditInstr.i32Eqz]).length) st = some stEqz := by
                      simpa [stC, stEqz, eqzVal] using stepN_trans hsC hsEqz
                    split at hev
                    · -- `bc = 0`: exit loop via `brIf 1`!
                      rename_i hbc0
                      simp only [Option.some.injEq, Prod.mk.injEq] at hev
                      obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                      have hcv0 : cv = 0 := by
                        by_cases hcz : cv = 0
                        · exact hcz
                        · exact False.elim ((hcv_iff.mp hcz) hbc0)
                      have heqz1 : eqzVal = 1 := by simp [eqzVal, hcv0]
                      have hsBr := stepN_one mod stEqz _ (step_brIf_nonzero mod stEqz
                        (pre ++ cCode ++ c2i ++ [AuditInstr.i32Eqz]) (bCode ++ [.br 0, .end_, .end_] ++ post) 1 eqzVal [] labOut
                        (by rw [heqz1]; decide)
                        (by change mod.funcBodies.getD st.func [] = _; simpa [mod, fnTab, hlb_eq, List.append_assoc] using hbody)
                        (by simp [stEqz, List.length_append]; omega) rfl (by simp [stEqz, hlabs]) ha hh hil)
                      refine ⟨hwf, fun hopt => by
                        split
                        · exact boundsHold_nil scope env
                        · exact hvbInv hopt,
                        kC + (c2i ++ [AuditInstr.i32Eqz]).length + 1, lI, hlmI, ?_⟩
                      simpa [stEqz, hlabs, hmem] using stepN_trans hstEqz hsBr
                    · -- `bc ≠ 0`: `brIf 1` does NOT jump; run `body`!
                      rename_i hbcne
                      have hcvne : cv ≠ 0 := hcv_iff.mpr hbcne
                      have heqz0 : eqzVal = 0 := by simp only [eqzVal, beq_iff_eq, hcvne, ↓reduceIte]
                      have hsNoBr := stepN_one mod stEqz _ (step_brIf_zero mod stEqz
                        (pre ++ cCode ++ c2i ++ [AuditInstr.i32Eqz]) (bCode ++ [.br 0, .end_, .end_] ++ post) 1 []
                        (by change mod.funcBodies.getD st.func [] = _; simpa [mod, fnTab, hlb_eq, List.append_assoc] using hbody)
                        (by simp [stEqz, List.length_append]; omega) (by simp [stEqz, heqz0]))
                      let stB : WState := { st with
                        pc := (pre ++ cCode ++ c2i ++ [AuditInstr.i32Eqz]).length + 1, locals := lI, stack := [] }
                      have hstB : stepN mod (kC + (c2i ++ [AuditInstr.i32Eqz]).length + 1) st = some stB := by
                        simpa [stEqz, stB] using stepN_trans hstEqz hsNoBr
                      have hpreB : PreOk (pre ++ cCode ++ c2i ++ [AuditInstr.i32Eqz, AuditInstr.brIf 1]) :=
                        preOk_append_balanced
                          (preOk_append_balanced
                            (preOk_append_balanced hpre (compileCoreExprLayout_balanced L optI32 vbInv scope scope.length cond))
                            (isBalanced_condToI32Code scope.length (some tyC)))
                          (IsBalanced.append (.flat AuditInstr.i32Eqz trivial) (.flat (AuditInstr.brIf 1) trivial))
                      have hbiB : BreakInv true (some 1) stB.labels (stmtNestDepth body) :=
                        ⟨rfl, by omega, labOut, by simp [stB, hlabs], ha, hh, hil⟩
                      have hvbBody : optI32 = true → BoundsHold scope env vbBody := fun hopt => by
                        simp only [vbBody, hopt, ↓reduceIte]
                        exact refineCond_sound scope kind slices env mem vbInv cond bc cC
                          (envTyped_of_localsMatch hnd hlm) (hvbInv hopt) hevC hbcne
                      cases hevB : evalStmt prog fuel kind slices env mem body with
                      | none => simp [hevB] at hev
                      | some rB =>
                          rcases rB with ⟨e1, m1, c1, f1⟩; rw [hevB] at hev
                          have houtB := ihS kind slices scope retTy vbBody true (some 1) body env e1 mem m1 c1 f1
                            (pre ++ cCode ++ c2i ++ [AuditInstr.i32Eqz, AuditInstr.brIf 1]) ([.br 0, .end_, .end_] ++ post) stB
                            hnd hval hb32 hwf hvbBody hokB hndep hbiB hpreB hlmI hmem
                            (by change mod.funcBodies.getD st.func [] = _; simpa [mod, fnTab, hlb_eq, List.append_assoc] using hbody)
                            (by simp [stB, List.length_append]; omega) rfl hevB
                          cases f1 with
                          | breakF =>
                              simp only [Option.some.injEq, Prod.mk.injEq] at hev
                              obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                              obtain ⟨hwf1, d1, brLab1, hd1, hlab1, _, _, _, kB, lB, hlmB, hsB⟩ := houtB
                              injection hd1 with hd1'; subst hd1'
                              simp only [stB, hlabs, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hlab1
                              subst hlab1
                              have hhb : hasBreakStmt body = true := by
                                cases hb : hasBreakStmt body with
                                | true => rfl
                                | false =>
                                    exact absurd rfl (hasBreakStmt_false_no_break fuel prog kind slices env mem body e1 m1 c1 .breakF hb hevB)
                              refine ⟨hwf1, fun _ => by simp only [hhb, ↓reduceIte]; exact boundsHold_nil scope e1,
                                kC + (c2i ++ [AuditInstr.i32Eqz]).length + 1 + kB, lB, hlmB, ?_⟩
                              simpa [stB, hlabs] using stepN_trans hstB hsB
                          | returnF v =>
                              simp only [Option.some.injEq, Prod.mk.injEq] at hev
                              obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                              obtain ⟨hwf1, hckV, kB, stRet, hrf, hrc, hrg, hrm, hrs, hri, hsB⟩ := houtB
                              exact ⟨hwf1, hckV, kC + (c2i ++ [AuditInstr.i32Eqz]).length + 1 + kB, stRet,
                                hrf, hrc, hrg, hrm, hrs, hri, stepN_trans hstB hsB⟩
                          | normal =>
                              dsimp only at hev
                              cases hevW2 : evalWhile prog fuel kind slices (cnt + 1) e1 m1 cond body with
                              | none => simp [hevW2] at hev
                              | some rW2 =>
                                  rcases rW2 with ⟨e2, m2, c2, f2⟩; rw [hevW2] at hev
                                  simp only [Option.some.injEq, Prod.mk.injEq] at hev
                                  obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
                                  obtain ⟨hwf1, hvb1_raw, kB, lB, hlmB, hsB⟩ := houtB
                                  have hvbInv1 : optI32 = true → BoundsHold scope e1 vbInv := fun hopt => by
                                    have h1 := hvb1_raw hopt
                                    simp only [vbBody, hopt, ↓reduceIte] at h1
                                    exact boundsHold_of_vbSubset (hinvStep hopt) h1
                                  let stBr0 : WState := { stB with
                                    pc := (pre ++ cCode ++ c2i ++ [AuditInstr.i32Eqz, AuditInstr.brIf 1]).length + bCode.length,
                                    locals := lB, stack := [], mem := wasmMemOfLayout L m1 }
                                  have hsBr0 := stepN_one mod stBr0 _ (step_br_loop0 mod stBr0
                                    (pre ++ cCode ++ c2i ++ [AuditInstr.i32Eqz, AuditInstr.brIf 1] ++ bCode) ([.end_, .end_] ++ post)
                                    ⟨pre.length, 0, 0, true⟩ (labOut :: labs)
                                    (by change mod.funcBodies.getD st.func [] = _; simpa [mod, fnTab, hlb_eq, List.append_assoc] using hbody)
                                    (by simp [stBr0, List.length_append]; omega) (by simp [stBr0, stB, hlabs]) rfl rfl rfl)
                                  let stNext : WState := { st with
                                    pc := pre.length, locals := lB, stack := [], mem := wasmMemOfLayout L m1 }
                                  have hstNext : stepN mod (kC + (c2i ++ [AuditInstr.i32Eqz]).length + 1 + kB + 1) st = some stNext := by
                                    simpa [stB, stBr0, stNext, hlabs] using stepN_trans (stepN_trans hstB hsB) hsBr0
                                  have hout2 := ihW kind slices scope retTy vbInv (cnt + 1) cond body e1 e2 m1 m2 c2 f2
                                    pre post stNext labOut labs hnd hval hb32 hwf1 hvbInv1 hinvStep
                                    (by simp [runtimeStmtOk, htc, hcTyOk, hokC, hokB]) hndep hpre hlmB rfl
                                    hbody rfl rfl hlabs ha hh hil hevW2
                                  refine ⟨hout2.1, ?_⟩
                                  cases f2 with
                                  | normal =>
                                      obtain ⟨hvb2, k2, l2, hlm2, hs2⟩ := hout2.2
                                      exact ⟨hvb2, kC + (c2i ++ [AuditInstr.i32Eqz]).length + 1 + kB + 1 + k2, l2, hlm2,
                                        by simpa [stNext] using stepN_trans hstNext hs2⟩
                                  | breakF => exact False.elim hout2.2
                                  | returnF v =>
                                      obtain ⟨hckV, k2, stRet, hrf, hrc, hrg, hrm, hrs, hri, hs2⟩ := hout2.2
                                      exact ⟨hckV, kC + (c2i ++ [AuditInstr.i32Eqz]).length + 1 + kB + 1 + k2, stRet,
                                        hrf, hrc, hrg, hrm, hrs, hri, stepN_trans hstNext hs2⟩

/-! ## 8. Top-level universal certified compiler theorems -/

/-- Execute an exported function of an audited Wasm module starting from an
    explicit caller-supplied linear memory `wmem` (modeling a Wasmtime host
    that writes `input`/`state`/`table` bytes into memory 0 before invoking
    the exported step function). -/
def evalWasmCallMem (mod : AuditModule) (name : String) (args : List WVal)
    (wmem : List UInt8) (fuel : Nat) : Option (List WVal × List UInt8) :=
  match (mod.exports.find? (fun e => e.1 == name)).map Prod.snd with
  | none => none
  | some f =>
      match funcSig mod f, mod.funcBodies[f]? with
      | some (params, _), some _ =>
          if (args.map WVal.ty) = params then
            let locs := mod.funcLocals.getD f []
            let st : WState := ⟨f, 0, args ++ locs.map WVal.zeroOf,
              [], [], [], wmem, mod.globals⟩
            evalWasmFuel mod fuel st
          else none
      | _, _ => none

theorem evalWasmCall_eq_evalWasmCallMem (mod : AuditModule) (name : String)
    (args : List WVal) (wmem : List UInt8) (fuel : Nat)
    (hmem : initialMem mod = some wmem) :
    evalWasmCall mod name args fuel = evalWasmCallMem mod name args wmem fuel := by
  unfold evalWasmCall evalWasmCallMem
  cases (mod.exports.find? (fun e => e.1 == name)).map Prod.snd with
  | none => rfl
  | some f =>
      dsimp only
      cases funcSig mod f with
      | none => rfl
      | some sig =>
          cases mod.funcBodies[f]? with
          | none => rfl
          | some body =>
              dsimp only
              split <;> simp [hmem]

/-- **Universal Soundness Theorem over Parameterized `MemoryLayout L` and
    Optional Certified `i32` Lowering (`compileDev_sound_mem_layout`)**:
    For ANY valid `MemoryLayout L`, ANY `optI32 : Bool`, ANY program `prog`
    satisfying `RuntimeProgOkLayout L prog` (`progSize prog ≤ L.maxAstNodes ≤ 16384`
    and `ExportNamesOk prog`), ANY well-formed initial memory `mem` (`mem.WFLayout L`),
    ANY exported function `name` in `prog`, ANY well-typed argument list `args`,
    and ANY defined terminating `evalPure` execution:
    1. `compileDevLayoutBytes L optI32 prog` passes `wellFormedAudit`,
       `passesBinaryAudit`, and decodes cleanly through `decodeAuditWasm`.
    2. Evaluating the exported function from `wasmMemOfLayout L mem` terminates
       without trapping and returns `[wasmValOfTy f.retTy v]`. -/
theorem compileDev_sound_mem_layout (L : MemoryLayout) (hL : L.valid = true) (optI32 : Bool)
    (prog : CoreProg) (name : String)
    (args : List Val) (mem : Mem) (fuel : Nat) (v : Val)
    (hok : RuntimeProgOkLayout L prog) (hwf0 : mem.WFLayout L)
    (hargs : ∀ f, lookupFn prog name = some f →
      args.length = f.params.length ∧
      ∀ i (hi : i < f.params.length),
        checkTy (args.getD i .voidVal) (f.params[i]).2 = true)
    (heval : evalPure prog name args mem fuel = some v) :
    ∃ (mod : AuditModule) (f : CoreFn) (wfuel : Nat) (wmem : List UInt8),
      lookupFn prog name = some f ∧
      wellFormedAudit mod = true ∧
      decodeAuditWasm (compileDevLayoutBytes L optI32 prog) = some mod ∧
      evalWasmCallMem mod (sanitizeExportName name)
        (List.zipWith (fun p a => wasmValOfTy p.2 a) f.params args)
        (wasmMemOfLayout L mem) wfuel =
        some ([wasmValOfTy f.retTy v], wmem) := by
  have hmaxAst : L.maxAstNodes ≤ 16384 := maxAstNodes_le_of_valid L hL
  unfold evalPure at heval
  cases hlu : lookupFn prog name with
  | none => simp [hlu] at heval
  | some f =>
      rw [hlu] at heval; dsimp only at heval
      obtain ⟨hlen, hck⟩ := hargs f hlu
      obtain ⟨fIdx, hfIdx_lt, hfn_eq, _⟩ := lookupFn_getElem_nodup prog hok.2.2.1 name f hlu
      have hfMem : f ∈ prog.fns := hfn_eq ▸ List.getElem_mem hfIdx_lt
      obtain ⟨hnd, hval, _, hretF, hokB⟩ := hok.2.2.2.2 f hfMem
      have hsz := progSize_fn_bound_layout L.maxAstNodes prog hok.2.1 f hfMem
      have htotC := compileDev_total_layout L hL optI32 prog hok.2.1 hok.2.2.2.1
      have hwfMod : wellFormedAudit (compileDevLayout L optI32 prog) = true := htotC.1
      have hdec : decodeAuditWasm (compileDevLayoutBytes L optI32 prog) = some (compileDevLayout L optI32 prog) := htotC.2.1
      let mod := compileDevLayout L optI32 prog
      let wargs := List.zipWith (fun p a => wasmValOfTy p.2 a) f.params args
      let initLocs := wargs ++ (f.locals.map (fun p => tyToWTy p.2) ++ scratchLocalTys).map WVal.zeroOf
      let st0 : WState := ⟨fIdx, 0, initLocs, [], [], [], wasmMemOfLayout L mem, mod.globals⟩
      have hlm0 := localsMatch_envInit_args f args hnd hval hlen hck
      have hwargs_ty : wargs.map WVal.ty = f.params.map (fun p => tyToWTy p.2) := by
        apply List.ext_getElem (by simp [wargs, hlen])
        intro i _ _; simp only [List.getElem_map, wargs, List.getElem_zipWith]; exact wasmValOfTy_ty _ _
      have hexp := export_find_compileDevLayout L optI32 prog hok.2.2.2.1.1 fIdx hfIdx_lt
      have hfn_name : (prog.fns[fIdx]).name = name := by
        unfold lookupFn at hlu; obtain ⟨_, hb⟩ := find?_eq_some_mem_pred _ hlu
        rw [hfn_eq]; exact beq_iff_eq.mp hb
      rw [hfn_name] at hexp
      let vb0 := if optI32 then initFnBounds f else []
      have hvb0 : optI32 = true → BoundsHold (f.params ++ f.locals) (envInit f args) vb0 := fun hopt => by
        simp only [vb0, hopt, ↓reduceIte]; exact boundsHold_initFnBounds f args hnd
      cases hevS : evalStmt prog fuel f.kind f.slices (envInit f args) mem f.body with
      | none => simp [hevS] at heval
      | some rS =>
          rcases rS with ⟨e1, m2, c1, fl⟩; rw [hevS] at heval
          have hout := (stepN_evalStmt_while L hL optI32 prog hok fuel).1 f.kind f.slices (f.params ++ f.locals) f.retTy
            vb0 false none f.body (envInit f args) e1 mem m2 c1 fl
            [] [zeroConstOfWTy (tyToWTy f.retTy)] st0
            hnd hval (by simp only [List.length_append]; omega) hwf0 hvb0 hokB
            (Nat.lt_of_le_of_lt (stmtNestDepth_le_size2 f.body) (by omega)) rfl preOk_nil hlm0 rfl
            (by change mod.funcBodies.getD fIdx [] = _; rw [compileDevLayout_funcBody_getD L optI32 prog fIdx hfIdx_lt, hfn_eq]; rfl)
            rfl rfl hevS
          have hrun : ∃ wfuel, evalWasmFuel mod wfuel st0 = some ([wasmValOfTy f.retTy v], wasmMemOfLayout L m2) := by
            cases fl with
            | breakF => cases heval
            | returnF rv =>
                simp only [Option.some.injEq] at heval; subst heval
                obtain ⟨_, _, kB, stRet, hrf, hrc, _, hrm, hrs, hri, hsB⟩ := hout
                have hdone : wasmStep mod stRet = .done [wasmValOfTy f.retTy rv] := by
                  unfold wasmStep; dsimp only; rw [hrf]
                  rw [hri, compileDevLayout_funcSig L optI32 prog fIdx hfIdx_lt, hfn_eq]
                  unfold doReturn; rw [hrs, hrc]
                  simp [st0, popN]
                exact ⟨kB + 1, by simpa [hrm] using evalWasmFuel_of_stepN_done mod kB st0 stRet _ hsB hdone⟩
            | normal =>
                simp only [Option.some.injEq] at heval; obtain rfl := heval
                have hvoid : f.retTy = .void := by
                  simp only [Bool.or_eq_true, beq_iff_eq] at hretF
                  rcases hretF with hv | hdr
                  · exact hv
                  · obtain ⟨_, hc⟩ := definitelyReturns_returns prog fuel f.kind f.slices
                      (f.params ++ f.locals) f.retTy (envInit f args) e1 mem m2 f.body c1 .normal
                      hokB hdr hevS
                    cases hc
                obtain ⟨_, _, kB, lB, _, hsB⟩ := hout
                let bBody := compileStmtCoreLayout L optI32 (compileDevFnTab prog) (f.params ++ f.locals) (f.params ++ f.locals).length vb0 none f.body
                let stZero : WState := { st0 with pc := bBody.length, locals := lB, stack := [], mem := wasmMemOfLayout L m2 }
                have hsZero := (fe_i32Const (v := 0) (s := []) fe_nil) mod bBody [] stZero
                  (by change mod.funcBodies.getD fIdx [] = _; rw [compileDevLayout_funcBody_getD L optI32 prog fIdx hfIdx_lt, hfn_eq]; simp [compileFnBodyLayout, bBody, vb0, compileDevFnTab, hvoid, tyToWTy, zeroConstOfWTy])
                  rfl rfl rfl
                let stEnd : WState := { stZero with pc := bBody.length + 1, stack := [.i32 0] }
                have hdone : wasmStep mod stEnd = .done [.i32 0] := by
                  unfold wasmStep; dsimp only
                  have hnone : (mod.funcBodies.getD fIdx [])[bBody.length + 1]? = none := by
                    rw [compileDevLayout_funcBody_getD L optI32 prog fIdx hfIdx_lt, hfn_eq]
                    apply List.getElem?_eq_none; simp [compileFnBodyLayout, bBody, vb0, compileDevFnTab, hvoid, tyToWTy, zeroConstOfWTy]
                  rw [show stEnd.func = fIdx from rfl, show stEnd.pc = bBody.length + 1 from rfl, hnone,
                    compileDevLayout_funcSig L optI32 prog fIdx hfIdx_lt, hfn_eq]
                  unfold doReturn; simp [stEnd, stZero, st0, popN]
                refine ⟨kB + 1 + 1, ?_⟩
                rw [hvoid]
                exact evalWasmFuel_of_stepN_done mod (kB + 1) st0 stEnd [.i32 0]
                  (stepN_trans (by simpa [stZero, bBody] using hsB) hsZero) hdone
          obtain ⟨wfuel, hwfuel⟩ := hrun
          refine ⟨mod, f, wfuel, wasmMemOfLayout L m2, rfl, hwfMod, hdec, ?_⟩
          unfold evalWasmCallMem
          rw [hexp]; dsimp only
          rw [compileDevLayout_funcSig L optI32 prog fIdx hfIdx_lt, compileDevLayout_funcBody L optI32 prog fIdx hfIdx_lt, hfn_eq]
          simp only [wargs] at hwargs_ty
          rw [hwargs_ty]
          simp only [↓reduceIte, mod, compileDevLayout_funcLocals_getD L optI32 prog fIdx hfIdx_lt, hfn_eq]
          exact hwfuel

theorem compileDev_sound_mem (prog : CoreProg) (name : String)
    (args : List Val) (mem : Mem) (fuel : Nat) (v : Val)
    (hok : RuntimeProgOk prog) (hwf0 : mem.WF)
    (hargs : ∀ f, lookupFn prog name = some f →
      args.length = f.params.length ∧
      ∀ i (hi : i < f.params.length),
        checkTy (args.getD i .voidVal) (f.params[i]).2 = true)
    (heval : evalPure prog name args mem fuel = some v) :
    ∃ (mod : AuditModule) (f : CoreFn) (wfuel : Nat) (wmem : List UInt8),
      lookupFn prog name = some f ∧
      wellFormedAudit mod = true ∧
      decodeAuditWasm (compileDevBytes prog) = some mod ∧
      evalWasmCallMem mod (sanitizeExportName name)
        (List.zipWith (fun p a => wasmValOfTy p.2 a) f.params args)
        (wasmMemOf mem) wfuel =
        some ([wasmValOfTy f.retTy v], wmem) := by
  simpa [compileDevBytes, compileDevLayoutBytes, compileDev, wasmMemOfLayout_defaultMicro] using
    compileDev_sound_mem_layout MemoryLayout.defaultMicro defaultMicro_valid false prog name args mem fuel v hok
      ((mem_WFLayout_defaultMicro_iff mem).mpr hwf0) hargs heval

/-- **Universal Soundness Theorem (`compileDev_sound`)** instantiated on the
    module's canonical initial memory (`withTable prog defaultMem`), using
    `evalWasmCall` (which installs the baked `table` data segment automatically). -/
theorem compileDev_sound (prog : CoreProg) (name : String)
    (args : List Val) (fuel : Nat) (v : Val)
    (hok : RuntimeProgOk prog)
    (hargs : ∀ f, lookupFn prog name = some f →
      args.length = f.params.length ∧
      ∀ i (hi : i < f.params.length),
        checkTy (args.getD i .voidVal) (f.params[i]).2 = true)
    (heval : evalPure prog name args (withTable prog defaultMem) fuel = some v) :
    ∃ (mod : AuditModule) (f : CoreFn) (wfuel : Nat) (wmem : List UInt8),
      lookupFn prog name = some f ∧
      decodeAuditWasm (compileDevBytes prog) = some mod ∧
      evalWasmCall mod (sanitizeExportName name)
        (List.zipWith (fun p a => wasmValOfTy p.2 a) f.params args) wfuel =
        some ([wasmValOfTy f.retTy v], wmem) := by
  obtain ⟨mod, f, wfuel, wmem, hlu, _, hdec, hcall⟩ :=
    compileDev_sound_mem prog name args (withTable prog defaultMem) fuel v hok
      (withTable_WF prog defaultMem defaultMem_WF) hargs heval
  have hmod_eq : mod = compileDev prog := by
    have h1 := (compileDev_total_layout MemoryLayout.defaultMicro defaultMicro_valid false prog hok.2.1 hok.2.2.2.1).2.1
    change decodeAuditWasm (encodeWasm (compileDevLayout MemoryLayout.defaultMicro false prog)) = some mod at hdec
    rw [h1] at hdec; injection hdec with hm; exact hm.symm
  subst hmod_eq
  refine ⟨compileDev prog, f, wfuel, wmem, hlu, hdec, ?_⟩
  rw [evalWasmCall_eq_evalWasmCallMem _ _ _ _ _ (initialMem_compileDev prog)]
  exact hcall

/-- **Universal Step Soundness Theorem over Parameterized `MemoryLayout L` and
    Optional Certified `i32` Lowering (`compileDev_sound_step_mem_layout`)**:
    For ANY valid `MemoryLayout L`, ANY `optI32 : Bool`, ANY program `prog`
    satisfying `RuntimeProgOkLayout L prog`, ANY well-formed initial memory
    `mem` (`mem.WFLayout L`), ANY function `name` in `prog`, and ANY defined
    terminating `evalStep` execution producing `(m2, cov, v)`:
    1. `compileDevLayoutBytes L optI32 prog` passes `wellFormedAudit`,
       `passesBinaryAudit`, and decodes cleanly through `decodeAuditWasm`.
    2. Evaluating the exported Wasm function from `wasmMemOfLayout L mem`
       returns `[wasmValOfTy f.retTy v]` AND the exact byte-for-byte linear
       memory `wasmMemOfLayout L m2`.
    3. `m2.WFLayout L` holds AND the canonical FNV-1a64 state hash matches:
       `stateHashBytes (ofBytesList ((wasmMemOfLayout L m2).take L.stateBytes)) = stateHash m2`. -/
theorem compileDev_sound_step_mem_layout (L : MemoryLayout) (hL : L.valid = true) (optI32 : Bool)
    (prog : CoreProg) (name : String)
    (mem : Mem) (fuel : Nat) (m2 : Mem) (cov : CovMask) (v : Val)
    (hok : RuntimeProgOkLayout L prog) (hwf0 : mem.WFLayout L)
    (heval : evalStep prog name mem fuel = some (m2, cov, v)) :
    ∃ (mod : AuditModule) (f : CoreFn) (wfuel : Nat),
      lookupFn prog name = some f ∧
      wellFormedAudit mod = true ∧
      decodeAuditWasm (compileDevLayoutBytes L optI32 prog) = some mod ∧
      evalWasmCallMem mod (sanitizeExportName name)
        (f.params.map (fun p => WVal.zeroOf (tyToWTy p.2)))
        (wasmMemOfLayout L mem) wfuel =
        some ([wasmValOfTy f.retTy v], wasmMemOfLayout L m2) ∧
      m2.WFLayout L ∧
      stateHashBytes (ofBytesList ((wasmMemOfLayout L m2).take L.stateBytes)) = stateHash m2 := by
  have hmaxAst : L.maxAstNodes ≤ 16384 := maxAstNodes_le_of_valid L hL
  unfold evalStep at heval
  cases hlu : lookupFn prog name with
  | none => simp [hlu] at heval
  | some f =>
      rw [hlu] at heval; dsimp only at heval
      obtain ⟨fIdx, hfIdx_lt, hfn_eq, _⟩ := lookupFn_getElem_nodup prog hok.2.2.1 name f hlu
      have hfMem : f ∈ prog.fns := hfn_eq ▸ List.getElem_mem hfIdx_lt
      obtain ⟨hnd, hval, _, hretF, hokB⟩ := hok.2.2.2.2 f hfMem
      have hsz := progSize_fn_bound_layout L.maxAstNodes prog hok.2.1 f hfMem
      have htotC := compileDev_total_layout L hL optI32 prog hok.2.1 hok.2.2.2.1
      have hwfMod : wellFormedAudit (compileDevLayout L optI32 prog) = true := htotC.1
      have hdec : decodeAuditWasm (compileDevLayoutBytes L optI32 prog) = some (compileDevLayout L optI32 prog) := htotC.2.1
      let mod := compileDevLayout L optI32 prog
      let wargs := f.params.map (fun p => WVal.zeroOf (tyToWTy p.2))
      let initLocs := wargs ++ (f.locals.map (fun p => tyToWTy p.2) ++ scratchLocalTys).map WVal.zeroOf
      let st0 : WState := ⟨fIdx, 0, initLocs, [], [], [], wasmMemOfLayout L mem, mod.globals⟩
      have hlm0 := localsMatch_envInit_nil f hnd hval
      have hwargs_ty : wargs.map WVal.ty = f.params.map (fun p => tyToWTy p.2) := by
        apply List.ext_getElem (by simp [wargs])
        intro i hi1 hi2
        have hi : i < f.params.length := by simpa [wargs] using hi1
        simp only [List.getElem_map, wargs]; cases tyToWTy (f.params[i]'hi).2 <;> rfl
      have hexp := export_find_compileDevLayout L optI32 prog hok.2.2.2.1.1 fIdx hfIdx_lt
      have hfn_name : (prog.fns[fIdx]).name = name := by
        unfold lookupFn at hlu; obtain ⟨_, hb⟩ := find?_eq_some_mem_pred _ hlu
        rw [hfn_eq]; exact beq_iff_eq.mp hb
      rw [hfn_name] at hexp
      let vb0 := if optI32 then initFnBounds f else []
      have hvb0 : optI32 = true → BoundsHold (f.params ++ f.locals) (envInit f []) vb0 := fun hopt => by
        simp only [vb0, hopt, ↓reduceIte]; exact boundsHold_initFnBounds f [] hnd
      cases hevS : evalStmt prog fuel f.kind f.slices (envInit f []) mem f.body with
      | none => simp [hevS] at heval
      | some rS =>
          rcases rS with ⟨e1, m2', c1, fl⟩; rw [hevS] at heval
          have hout := (stepN_evalStmt_while L hL optI32 prog hok fuel).1 f.kind f.slices (f.params ++ f.locals) f.retTy
            vb0 false none f.body (envInit f []) e1 mem m2' c1 fl
            [] [zeroConstOfWTy (tyToWTy f.retTy)] st0
            hnd hval (by simp only [List.length_append]; omega) hwf0 hvb0 hokB
            (Nat.lt_of_le_of_lt (stmtNestDepth_le_size2 f.body) (by omega)) rfl preOk_nil hlm0 rfl
            (by change mod.funcBodies.getD fIdx [] = _; rw [compileDevLayout_funcBody_getD L optI32 prog fIdx hfIdx_lt, hfn_eq]; rfl)
            rfl rfl hevS
          have hrun : m2' = m2 ∧ ∃ wfuel, evalWasmFuel mod wfuel st0 = some ([wasmValOfTy f.retTy v], wasmMemOfLayout L m2) := by
            cases fl with
            | breakF => cases heval
            | returnF rv =>
                simp only [Option.some.injEq, Prod.mk.injEq] at heval
                obtain ⟨rfl, rfl, rfl⟩ := heval
                obtain ⟨_, _, kB, stRet, hrf, hrc, _, hrm, hrs, hri, hsB⟩ := hout
                have hdone : wasmStep mod stRet = .done [wasmValOfTy f.retTy rv] := by
                  unfold wasmStep; dsimp only; rw [hrf]
                  rw [hri, compileDevLayout_funcSig L optI32 prog fIdx hfIdx_lt, hfn_eq]
                  unfold doReturn; rw [hrs, hrc]; simp [st0, popN]
                exact ⟨rfl, kB + 1, by simpa [hrm] using evalWasmFuel_of_stepN_done mod kB st0 stRet _ hsB hdone⟩
            | normal =>
                simp only [Option.some.injEq, Prod.mk.injEq] at heval
                obtain ⟨rfl, rfl, rfl⟩ := heval
                have hvoid : f.retTy = .void := by
                  simp only [Bool.or_eq_true, beq_iff_eq] at hretF
                  rcases hretF with hv | hdr
                  · exact hv
                  · obtain ⟨_, hc⟩ := definitelyReturns_returns prog fuel f.kind f.slices
                      (f.params ++ f.locals) f.retTy (envInit f []) e1 mem m2' f.body c1 .normal
                      hokB hdr hevS
                    cases hc
                obtain ⟨_, _, kB, lB, _, hsB⟩ := hout
                let bBody := compileStmtCoreLayout L optI32 (compileDevFnTab prog) (f.params ++ f.locals) (f.params ++ f.locals).length vb0 none f.body
                let stZero : WState := { st0 with pc := bBody.length, locals := lB, stack := [], mem := wasmMemOfLayout L m2' }
                have hsZero := (fe_i32Const (v := 0) (s := []) fe_nil) mod bBody [] stZero
                  (by change mod.funcBodies.getD fIdx [] = _; rw [compileDevLayout_funcBody_getD L optI32 prog fIdx hfIdx_lt, hfn_eq]; simp [compileFnBodyLayout, bBody, vb0, compileDevFnTab, hvoid, tyToWTy, zeroConstOfWTy])
                  rfl rfl rfl
                let stEnd : WState := { stZero with pc := bBody.length + 1, stack := [.i32 0] }
                have hdone : wasmStep mod stEnd = .done [.i32 0] := by
                  unfold wasmStep; dsimp only
                  have hnone : (mod.funcBodies.getD fIdx [])[bBody.length + 1]? = none := by
                    rw [compileDevLayout_funcBody_getD L optI32 prog fIdx hfIdx_lt, hfn_eq]
                    apply List.getElem?_eq_none; simp [compileFnBodyLayout, bBody, vb0, compileDevFnTab, hvoid, tyToWTy, zeroConstOfWTy]
                  rw [show stEnd.func = fIdx from rfl, show stEnd.pc = bBody.length + 1 from rfl, hnone,
                    compileDevLayout_funcSig L optI32 prog fIdx hfIdx_lt, hfn_eq]
                  unfold doReturn; simp [stEnd, stZero, st0, popN]
                refine ⟨rfl, kB + 1 + 1, ?_⟩
                rw [hvoid]
                exact evalWasmFuel_of_stepN_done mod (kB + 1) st0 stEnd [.i32 0]
                  (stepN_trans (by simpa [stZero, bBody] using hsB) hsZero) hdone
          obtain ⟨rfl, wfuel, hwfuel⟩ := hrun
          refine ⟨mod, f, wfuel, rfl, hwfMod, hdec, ?_, hout.1, stateHash_wasmMemOfLayout L m2' hout.1⟩
          unfold evalWasmCallMem
          rw [hexp]; dsimp only
          rw [compileDevLayout_funcSig L optI32 prog fIdx hfIdx_lt, compileDevLayout_funcBody L optI32 prog fIdx hfIdx_lt, hfn_eq]
          simp only [wargs] at hwargs_ty
          rw [hwargs_ty]
          simp only [↓reduceIte, mod, compileDevLayout_funcLocals_getD L optI32 prog fIdx hfIdx_lt, hfn_eq]
          exact hwfuel

theorem compileDev_sound_step_mem (prog : CoreProg) (name : String)
    (mem : Mem) (fuel : Nat) (m2 : Mem) (cov : CovMask) (v : Val)
    (hok : RuntimeProgOk prog) (hwf0 : mem.WF)
    (heval : evalStep prog name mem fuel = some (m2, cov, v)) :
    ∃ (mod : AuditModule) (f : CoreFn) (wfuel : Nat),
      lookupFn prog name = some f ∧
      wellFormedAudit mod = true ∧
      decodeAuditWasm (compileDevBytes prog) = some mod ∧
      evalWasmCallMem mod (sanitizeExportName name)
        (f.params.map (fun p => WVal.zeroOf (tyToWTy p.2)))
        (wasmMemOf mem) wfuel =
        some ([wasmValOfTy f.retTy v], wasmMemOf m2) ∧
      m2.WF ∧
      stateHashBytes (ofBytesList ((wasmMemOf m2).take 1024)) = stateHash m2 := by
  have h := compileDev_sound_step_mem_layout MemoryLayout.defaultMicro defaultMicro_valid false prog name mem fuel m2 cov v hok
    ((mem_WFLayout_defaultMicro_iff mem).mpr hwf0) heval
  have hst1024 : MemoryLayout.defaultMicro.stateBytes = 1024 := rfl
  rw [hst1024] at h
  simpa [compileDevBytes, compileDevLayoutBytes, compileDev, wasmMemOfLayout_defaultMicro, mem_WFLayout_defaultMicro_iff] using h

/-- **Universal Step Soundness Theorem (`compileDev_sound_step`)** instantiated on
    the module's canonical initial memory (`withTable prog defaultMem`), using
    `evalWasmCall`. -/
theorem compileDev_sound_step (prog : CoreProg) (name : String)
    (fuel : Nat) (m2 : Mem) (cov : CovMask) (v : Val)
    (hok : RuntimeProgOk prog)
    (heval : evalStep prog name (withTable prog defaultMem) fuel = some (m2, cov, v)) :
    ∃ (mod : AuditModule) (f : CoreFn) (wfuel : Nat),
      lookupFn prog name = some f ∧
      decodeAuditWasm (compileDevBytes prog) = some mod ∧
      evalWasmCall mod (sanitizeExportName name)
        (f.params.map (fun p => WVal.zeroOf (tyToWTy p.2))) wfuel =
        some ([wasmValOfTy f.retTy v], wasmMemOf m2) ∧
      m2.WF ∧
      stateHashBytes (ofBytesList ((wasmMemOf m2).take 1024)) = stateHash m2 := by
  obtain ⟨mod, f, wfuel, hlu, _, hdec, hcall, hwf2, hhash⟩ :=
    compileDev_sound_step_mem prog name (withTable prog defaultMem) fuel m2 cov v hok
      (withTable_WF prog defaultMem defaultMem_WF) heval
  have hmod_eq : mod = compileDev prog := by
    have h1 := (compileDev_total_layout MemoryLayout.defaultMicro defaultMicro_valid false prog hok.2.1 hok.2.2.2.1).2.1
    change decodeAuditWasm (encodeWasm (compileDevLayout MemoryLayout.defaultMicro false prog)) = some mod at hdec
    rw [h1] at hdec; injection hdec with hm; exact hm.symm
  subst hmod_eq
  refine ⟨compileDev prog, f, wfuel, hlu, hdec, ?_, hwf2, hhash⟩
  rw [evalWasmCall_eq_evalWasmCallMem _ _ _ _ _ (initialMem_compileDev prog)]
  exact hcall

/-! ## 9. Constructive in-repo non-vacuity witness for `RuntimeProgOk` -/

/-- Concrete multi-function post-comptime `.Wrela` program exercising:
    helper function + `callStmt`, `whileStmt` + `breakStmt`, `ifStmt`,
    `matchStmt` on `enumTy`, `catchBreak`, `loadE` from `input`, `store` to
    `state` and `output`, `v128` SIMD `satAdd8` + `extract8`, and `fix16`
    saturating `add`. -/
def runtimeWitnessHelper : CoreFn :=
  { name := "helper"
    kind := .pure
    params := [("x", .i32)]
    locals := [("v", .v128), ("s", .i8), ("f", .fix16)]
    slices := []
    retTy := .i32
    isComptime := false
    body :=
      .seq (.assign "v" (.laneE .satAdd8 (.laneE .splat8 (.var "x") (.lit .i32 0))
                                         (.laneE .splat8 (.lit .i32 10) (.lit .i32 0))))
      (.seq (.assign "s" (.laneE (.extract8 0) (.var "v") (.lit .i32 0)))
      (.seq (.assign "f" (.binop .fix16 .add (.castE .fix16 (.var "s")) (.lit .fix16 5)))
            (.returnStmt (.castE .i32 (.var "f"))))) }

def runtimeWitnessStep : CoreFn :=
  let slIn : SliceRef := ⟨.input, 0, 4, false⟩
  let slSt : SliceRef := ⟨.state, 0, 4, true⟩
  let slOut : SliceRef := ⟨.output, 0, 4, true⟩
  let tagTy : Ty := .enumTy 2 (.cons .void (.cons .void .nil))
  { name := "step"
    kind := .step
    params := []
    locals := [("acc", .i32), ("i", .i32), ("tmp", .i32), ("tag", tagTy)]
    slices := [slIn, slSt, slOut]
    retTy := .i32
    isComptime := false
    body :=
      .seq (.assign "acc" (.loadE .input (.lit .i32 0) .i32))
      (.seq (.callStmt "helper" (.cons (.var "acc") .nil) "tmp")
      (.seq (.assign "acc" (.binop .i32 .add (.var "acc") (.var "tmp")))
      (.seq (.whileStmt (.binop .i32 .lt (.var "i") (.lit .i32 3))
              (.seq (.assign "i" (.binop .i32 .add (.var "i") (.lit .i32 1)))
                    (.ifStmt (.binop .i32 .eq (.var "i") (.lit .i32 2)) .breakStmt .skip)))
      (.seq (.catchBreak .breakStmt (.assign "acc" (.binop .i32 .add (.var "acc") (.var "i"))))
      (.seq (.assign "tag" (.enumMk tagTy 1 (.lit .void 0)))
      (.seq (.matchStmt (.var "tag")
              (.cons 0 (.assign "acc" (.lit .i32 0))
                (.cons 1 (.assign "acc" (.binop .i32 .add (.var "acc") (.lit .i32 1))) .nil))
              .skip)
      (.seq (.store slSt (.lit .i32 0) .i32 (.var "acc"))
      (.seq (.store slOut (.lit .i32 0) .i32 (.var "acc"))
            (.returnStmt (.var "acc")))))))))) }

def runtimeWitnessProg : CoreProg :=
  { fns := [runtimeWitnessHelper, runtimeWitnessStep], tableBytes := ByteArray.empty }

/-- Machine-checked zero-hypothesis proof that `RuntimeProgOk` is inhabited by
    a nontrivial multi-function `.Wrela` program exercising loops, calls,
    `match`, `catchBreak`, `v128` SIMD, `fix16`, and `input`/`state`/`output`
    memory segments. -/
theorem runtimeProgOk_witness : RuntimeProgOk runtimeWitnessProg := by
  refine ⟨by decide, by decide, by decide, ⟨by decide, ?_⟩, ?_⟩
  · intro f hf
    simp only [runtimeWitnessProg, List.mem_cons, List.not_mem_nil, or_false] at hf
    rcases hf with rfl | rfl <;> decide
  · intro f hf
    simp only [runtimeWitnessProg, List.mem_cons, List.not_mem_nil, or_false] at hf
    rcases hf with rfl | rfl <;>
      refine ⟨by decide, ?_, by decide, by decide, by decide⟩
    · intro p hp
      have hmem : p ∈ [("x", Ty.i32), ("v", Ty.v128), ("s", Ty.i8), ("f", Ty.fix16)] := hp
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
      rcases hmem with rfl | rfl | rfl | rfl <;> decide
    · intro p hp
      have hmem : p ∈ [("acc", Ty.i32), ("i", Ty.i32), ("tmp", Ty.i32),
          ("tag", Ty.enumTy 2 (.cons .void (.cons .void .nil)))] := hp
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
      rcases hmem with rfl | rfl | rfl | rfl <;> decide

/-- Constructive non-zero input memory (`input[0..3] = 7` little-endian) and
    verified execution through `compileDev_sound_mem`, proving that `helper`
    and `step` compile to valid audited Wasm bytes and produce exact non-zero
    results. -/
def runtimeWitnessMem : Mem :=
  writeSegBytes defaultMem ⟨.input, 0, 4, true⟩ [7, 0, 0, 0]

theorem runtimeWitnessMem_WF : runtimeWitnessMem.WF := by
  intro s
  unfold runtimeWitnessMem writeSegBytes
  cases s with
  | input =>
      simp only [getSeg, setSeg, byteList_ofBytesList, List.length_append,
        List.length_take, List.length_drop, List.length_cons, List.length_nil]
      have h := defaultMem_WF .input
      simp only [getSeg, segSize] at h ⊢; omega
  | state => simpa [getSeg, setSeg] using defaultMem_WF .state
  | table => simpa [getSeg, setSeg] using defaultMem_WF .table
  | output => simpa [getSeg, setSeg] using defaultMem_WF .output
  | evalSeg => simpa [getSeg, setSeg] using defaultMem_WF .evalSeg
  | scratch => simpa [getSeg, setSeg] using defaultMem_WF .scratch

theorem runtimeWitness_helper_eval :
    evalPure runtimeWitnessProg "helper" [.scalar 7] runtimeWitnessMem 20 = some (.scalar 22) := by
  decide

theorem runtimeWitness_helper_compiled :
    ∃ (mod : AuditModule) (f : CoreFn) (wfuel : Nat) (wmem : List UInt8),
      lookupFn runtimeWitnessProg "helper" = some f ∧
      wellFormedAudit mod = true ∧
      decodeAuditWasm (compileDevBytes runtimeWitnessProg) = some mod ∧
      evalWasmCallMem mod "helper" [.i32 7] (wasmMemOf runtimeWitnessMem) wfuel =
        some ([.i32 22], wmem) := by
  have h0 := compileDev_sound_mem runtimeWitnessProg "helper" [.scalar 7] runtimeWitnessMem 20 (.scalar 22)
    runtimeProgOk_witness runtimeWitnessMem_WF
    (fun f hf => by
      have : f = runtimeWitnessHelper := by
        simp [lookupFn, runtimeWitnessProg, runtimeWitnessHelper] at hf; exact hf.symm
      subst this
      refine ⟨rfl, fun i hi => ?_⟩
      cases i with
      | zero => simp [runtimeWitnessHelper]; decide
      | succ _ => simp [runtimeWitnessHelper] at hi)
    runtimeWitness_helper_eval
  obtain ⟨mod, f, wfuel, wmem, hlu, hwf, hdec, hcall⟩ := h0
  have hf : f = runtimeWitnessHelper := by
    simp [lookupFn, runtimeWitnessProg, runtimeWitnessHelper] at hlu; exact hlu.symm
  subst hf
  exact ⟨mod, runtimeWitnessHelper, wfuel, wmem, hlu, hwf, hdec, by
    simpa [runtimeWitnessHelper, sanitizeExportName, wasmValOfTy] using hcall⟩

end WrelaSpec
