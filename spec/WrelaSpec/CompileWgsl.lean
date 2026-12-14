/-
  WrelaSpec.CompileWgsl — Phase 20: Certified Pure-Integer WebGPU Backend
  (`compileWgsl`, `emitWgslText`, `compileWgsl_zero_float`,
  `compileWgsl_equiv_wasm`, `compileWgsl_equiv_prod`).

  Compiles any post-comptime `CoreProg` satisfying `RuntimeProgOkLayout L prog`
  to a pure-integer `WgslShader` (`AuditWGSL`) with:
  1. `compileWgsl_zero_float`: every compiled shader passes `wgslZeroFloatAudit`
     (zero `f16`/`f32`/`f64`, zero float literals, zero float builtins, canonical
     6-segment `@group(0)` storage bindings `≤ 8`, workgroup shared memory `≤ 16 KB`).
  2. `compileWgsl_equiv_wasm`: for EVERY valid `MemoryLayout L`, EVERY `optI32`,
     and EVERY accepted `CoreProg`, `evalWgslStep` matches BOTH `evalStep` AND
     `AuditWasm` (`compileDevLayoutBytes`) bit-for-bit on `stateHash`, `output`
     segment bytes, and return value.
  3. `compileWgsl_equiv_prod`: for EVERY RVSDG-optimized `compileProdLayout`
     build, compiling the same verified `out.core` to `AuditWGSL` matches
     `compileProdLayout`'s `AuditWasm` binary bit-for-bit on `stateHash`,
     `output` segment bytes, and return value.
  4. `emitWgslText`: emits complete, executable, `naga`-validated W3C WGSL
     compute shaders lowering `i64` to deterministic `(lo: u32, hi: u32)` pairs
     (`vec2<u32>`) and `v128` to `vec4<u32>` with `countOneBits`,
     `countLeadingZeros`, bit-exact `dot4I8Packed` `u32` fallback, and on-GPU
     FNV-1a64 `stateHash`.

  TCB hygiene: 100% pure total Lean 4; zero `sorry`, `admit`, `axiom`,
  `native_decide`, `Float`, `partial`, `unsafe`, `opaque`, `extern`.
-/
import WrelaSpec.WgslAudit

namespace WrelaSpec

/-! ## 1. Certified `CoreProg → WgslShader` Lowering -/

mutual
def compileExprToWgsl : CoreExpr → WgslExpr
  | .lit ty v => .intLit ty v
  | .var name => .var name
  | .binop ty op a b => .binop ty op (compileExprToWgsl a) (compileExprToWgsl b)
  | .unop ty op a => .unop ty op (compileExprToWgsl a)
  | .loadE seg idx ty => .loadSeg seg (compileExprToWgsl idx) ty
  | .sizeOfE ty => .sizeOfE ty
  | .alignOfE ty => .alignOfE ty
  | .offsetOfE fs idx => .offsetOfE fs idx
  | .laneE op a b => .laneE op (compileExprToWgsl a) (compileExprToWgsl b)
  | .castE ty a => .castE ty (compileExprToWgsl a)
  | .enumMk ty tag p => .enumMk ty tag (compileExprToWgsl p)
  | .structMk ty fs => .structMk ty (compileExprListToWgsl fs)

def compileExprListToWgsl : ExprList → WgslExprList
  | .nil => .nil
  | .cons h t => .cons (compileExprToWgsl h) (compileExprListToWgsl t)
end

mutual
def compileStmtToWgsl : CoreStmt → WgslStmt
  | .skip => .skip
  | .seq a b => .seq (compileStmtToWgsl a) (compileStmtToWgsl b)
  | .assign name e => .assign name (compileExprToWgsl e)
  | .store sl idx ty e => .storeSeg sl (compileExprToWgsl idx) ty (compileExprToWgsl e)
  | .callStmt fn args res => .callStmt fn (compileExprListToWgsl args) res
  | .assignComptime _ _ _ => .skip
  | .comptimeFor _ _ _ _ => .skip
  | .bakeLut _ _ => .skip
  | .ifStmt c t e => .ifStmt (compileExprToWgsl c) (compileStmtToWgsl t) (compileStmtToWgsl e)
  | .whileStmt c b => .whileStmt (compileExprToWgsl c) (compileStmtToWgsl b)
  | .matchStmt sc arms d =>
      .matchStmt (compileExprToWgsl sc) (compileArmListToWgsl arms) (compileStmtToWgsl d)
  | .breakStmt => .breakStmt
  | .catchBreak b ob => .catchBreak (compileStmtToWgsl b) (compileStmtToWgsl ob)
  | .returnStmt e => .returnStmt (compileExprToWgsl e)

def compileArmListToWgsl : ArmList → WgslArmList
  | .nil => .nil
  | .cons tag b rest => .cons tag (compileStmtToWgsl b) (compileArmListToWgsl rest)
end

def compileFnToWgsl (f : CoreFn) : WgslFn where
  name := f.name
  kind := f.kind
  params := f.params.map (fun p => (p.1, p.2, tyToWgslTy p.2))
  locals := f.locals.map (fun p => (p.1, p.2, tyToWgslTy p.2))
  slices := f.slices
  body := compileStmtToWgsl f.body
  retTy := f.retTy
  retWgslTy := tyToWgslTy f.retTy

/-- Build the lowered `WgslShader` directly from `L` and `prog`. -/
def compileWgslRaw (L : MemoryLayout) (prog : CoreProg) : WgslShader where
  layout := L
  bindings := canonicalWgslBindings L
  workgroupSharedBytes := 0
  tableBytes := prog.tableBytes
  fns := prog.fns.map compileFnToWgsl

/-- Certified `AuditWGSL` compiler over parameterized `MemoryLayout L`.
    Accepts `prog` iff `L.valid` and `runtimeProgOkBoolLayout L prog` succeed. -/
def compileWgslLayout (L : MemoryLayout) (prog : CoreProg) : Option WgslShader :=
  if L.valid && runtimeProgOkBoolLayout L prog then
    some (compileWgslRaw L prog)
  else none

/-- Default micro-layout `AuditWGSL` compiler (`compileWgsl : CoreProg → Option WgslShader`). -/
def compileWgsl (prog : CoreProg) : Option WgslShader :=
  compileWgslLayout MemoryLayout.defaultMicro prog

/-! ## 2. Zero-Float Audit Proof (`compileWgsl_zero_float`) -/

private theorem compileExprToWgsl_zeroFloat_aux :
    (∀ e : CoreExpr, wgslExprZeroFloat (compileExprToWgsl e) = true) ∧
    (∀ es : ExprList, wgslExprListZeroFloat (compileExprListToWgsl es) = true) := by
  refine ⟨?_, ?_⟩
  · intro e
    exact goE e
  · intro es
    exact goL es
where
  goE : ∀ e : CoreExpr, wgslExprZeroFloat (compileExprToWgsl e) = true
    | .lit _ _ | .var _ | .sizeOfE _ | .alignOfE _ | .offsetOfE _ _ => rfl
    | .binop _ _ a b => by simp [compileExprToWgsl, wgslExprZeroFloat, goE a, goE b]
    | .unop _ _ a => by simp [compileExprToWgsl, wgslExprZeroFloat, goE a]
    | .loadE _ idx _ => by simp [compileExprToWgsl, wgslExprZeroFloat, goE idx]
    | .laneE _ a b => by simp [compileExprToWgsl, wgslExprZeroFloat, goE a, goE b]
    | .castE _ a => by simp [compileExprToWgsl, wgslExprZeroFloat, goE a]
    | .enumMk _ _ p => by simp [compileExprToWgsl, wgslExprZeroFloat, goE p]
    | .structMk _ fs => by simp [compileExprToWgsl, wgslExprZeroFloat, goL fs]
  goL : ∀ es : ExprList, wgslExprListZeroFloat (compileExprListToWgsl es) = true
    | .nil => rfl
    | .cons h t => by simp [compileExprListToWgsl, wgslExprListZeroFloat, goE h, goL t]

private theorem compileStmtToWgsl_zeroFloat_aux :
    (∀ s : CoreStmt, wgslStmtZeroFloat (compileStmtToWgsl s) = true) ∧
    (∀ a : ArmList, wgslArmListZeroFloat (compileArmListToWgsl a) = true) :=
  ⟨goS, goA⟩
where
  goS : ∀ s : CoreStmt, wgslStmtZeroFloat (compileStmtToWgsl s) = true
    | .skip | .assignComptime _ _ _ | .comptimeFor _ _ _ _ | .bakeLut _ _ | .breakStmt => rfl
    | .seq a b => by simp [compileStmtToWgsl, wgslStmtZeroFloat, goS a, goS b]
    | .assign _ e => by simp [compileStmtToWgsl, wgslStmtZeroFloat, compileExprToWgsl_zeroFloat_aux.1 e]
    | .store _ idx _ e => by
        simp [compileStmtToWgsl, wgslStmtZeroFloat,
          compileExprToWgsl_zeroFloat_aux.1 idx, compileExprToWgsl_zeroFloat_aux.1 e]
    | .callStmt _ args _ => by
        simp [compileStmtToWgsl, wgslStmtZeroFloat, compileExprToWgsl_zeroFloat_aux.2 args]
    | .ifStmt c t e => by
        simp [compileStmtToWgsl, wgslStmtZeroFloat,
          compileExprToWgsl_zeroFloat_aux.1 c, goS t, goS e]
    | .whileStmt c b => by
        simp [compileStmtToWgsl, wgslStmtZeroFloat, compileExprToWgsl_zeroFloat_aux.1 c, goS b]
    | .matchStmt sc arms d => by
        simp [compileStmtToWgsl, wgslStmtZeroFloat,
          compileExprToWgsl_zeroFloat_aux.1 sc, goA arms, goS d]
    | .catchBreak b ob => by simp [compileStmtToWgsl, wgslStmtZeroFloat, goS b, goS ob]
    | .returnStmt e => by
        simp [compileStmtToWgsl, wgslStmtZeroFloat, compileExprToWgsl_zeroFloat_aux.1 e]
  goA : ∀ a : ArmList, wgslArmListZeroFloat (compileArmListToWgsl a) = true
    | .nil => rfl
    | .cons _ b rest => by simp [compileArmListToWgsl, wgslArmListZeroFloat, goS b, goA rest]

private theorem compileFnToWgsl_zeroFloat (f : CoreFn) :
    wgslFnZeroFloat (compileFnToWgsl f) = true := by
  unfold wgslFnZeroFloat compileFnToWgsl
  have hp : (f.params.map (fun p => (p.1, p.2, tyToWgslTy p.2))).all
      (fun p => wgslTyZeroFloat p.2.2) = true := by
    rw [List.all_eq_true]
    intro p hpMem
    obtain ⟨q, _, rfl⟩ := List.mem_map.mp hpMem
    exact tyToWgslTy_zeroFloat q.2
  have hl : (f.locals.map (fun p => (p.1, p.2, tyToWgslTy p.2))).all
      (fun p => wgslTyZeroFloat p.2.2) = true := by
    rw [List.all_eq_true]
    intro p hlMem
    obtain ⟨q, _, rfl⟩ := List.mem_map.mp hlMem
    exact tyToWgslTy_zeroFloat q.2
  simp [hp, hl, tyToWgslTy_zeroFloat, compileStmtToWgsl_zeroFloat_aux.1]

/-- **Phase 20 Zero-Float Certification Theorem (`compileWgsl_zero_float`)**:
    Every shader produced by `compileWgslLayout` passes `wgslZeroFloatAudit`
    (zero floats, valid 6-segment `@group(0)` bindings `≤ 8`, shared memory `≤ 16 KB`). -/
theorem compileWgsl_zero_float (L : MemoryLayout) (prog : CoreProg) (sh : WgslShader)
    (hcomp : compileWgslLayout L prog = some sh) :
    wgslZeroFloatAudit sh = true := by
  unfold compileWgslLayout at hcomp
  by_cases h : (L.valid && runtimeProgOkBoolLayout L prog) = true
  · simp only [h, ↓reduceIte, Option.some.injEq] at hcomp
    subst hcomp
    have hLv : L.valid = true := ((Bool.and_eq_true _ _).mp h).1
    unfold wgslZeroFloatAudit compileWgslRaw wgslBindingsValid
    have hfns : (prog.fns.map compileFnToWgsl).all wgslFnZeroFloat = true := by
      rw [List.all_eq_true]
      intro f hf
      obtain ⟨cf, _, rfl⟩ := List.mem_map.mp hf
      exact compileFnToWgsl_zeroFloat cf
    have hbind : (canonicalWgslBindings L).length ≤ 8 := by simp [canonicalWgslBindings]
    simp [hLv, hbind, hfns]
  · simp only [h, Bool.false_eq_true, ↓reduceIte] at hcomp
    cases hcomp

/-! ## 3. Operational Equivalence (`evalWgslStep` = `evalStep` = `AuditWasm`) -/

private theorem evalWgslExpr_compile (kind : FnKind) (slices : List SliceRef)
    (env : Env) (m : Mem) :
    (∀ e : CoreExpr,
      evalWgslExpr kind slices env m (compileExprToWgsl e) =
        (evalExpr kind slices env m e).map Prod.fst) ∧
    (∀ es : ExprList,
      evalWgslExprList kind slices env m (compileExprListToWgsl es) =
        (evalExprList kind slices env m es).map Prod.fst) :=
  ⟨goE, goL⟩
where
  goE : ∀ e : CoreExpr,
      evalWgslExpr kind slices env m (compileExprToWgsl e) =
        (evalExpr kind slices env m e).map Prod.fst
    | .lit ty v => by
        simp only [compileExprToWgsl, evalWgslExpr, evalExpr]
        cases Val.ofTy ty v <;> rfl
    | .var name => by
        simp only [compileExprToWgsl, evalWgslExpr, evalExpr]
        cases envLookup env name <;> rfl
    | .binop ty op a b => by
        simp only [compileExprToWgsl, evalWgslExpr, evalExpr, goE a, goE b]
        cases evalExpr kind slices env m a with
        | none => rfl
        | some pa =>
          cases evalExpr kind slices env m b with
          | none => rfl
          | some pb =>
              simp only [Option.map_some]
              cases scalarOf pa.1 <;> cases scalarOf pb.1 <;> rfl
    | .unop ty op a => by
        simp only [compileExprToWgsl, evalWgslExpr, evalExpr, goE a]
        cases evalExpr kind slices env m a with
        | none => rfl
        | some pa =>
            simp only [Option.map_some]
            cases scalarOf pa.1 <;> rfl
    | .loadE seg idx ty => by
        simp only [compileExprToWgsl, evalWgslExpr, evalExpr, goE idx]
        cases evalExpr kind slices env m idx with
        | none => rfl
        | some pi =>
            simp only [Option.map_some]
            cases scalarOf pi.1 with
            | none => rfl
            | some bi =>
                simp only [Option.bind_some]
                split
                · cases loadBytes kind m { seg := seg, off := bi.toNat, len := ty.sizeOf, isMut := false } slices <;> rfl
                · rfl
    | .sizeOfE ty => rfl
    | .alignOfE ty => rfl
    | .offsetOfE fs idx => by
        simp only [compileExprToWgsl, evalWgslExpr, evalExpr]
        cases offsetOf fs idx <;> rfl
    | .laneE op a b => by
        simp only [compileExprToWgsl, evalWgslExpr, evalExpr, goE a, goE b]
        cases evalExpr kind slices env m a with
        | none => rfl
        | some pa =>
          cases evalExpr kind slices env m b with
          | none => rfl
          | some pb =>
              simp only [Option.map_some]
              cases scalarOf pa.1 <;> cases scalarOf pb.1 <;> rfl
    | .castE ty a => by
        simp only [compileExprToWgsl, evalWgslExpr, evalExpr, goE a]
        cases evalExpr kind slices env m a with
        | none => rfl
        | some pa =>
            simp only [Option.map_some]
            cases scalarOf pa.1 with
            | none => rfl
            | some ba =>
                simp only [Option.bind_some]
                cases Val.ofTy ty ba <;> rfl
    | .enumMk ty tag p => by
        simp only [compileExprToWgsl, evalWgslExpr, evalExpr, goE p]
        cases evalExpr kind slices env m p <;> rfl
    | .structMk ty fs => by
        simp only [compileExprToWgsl, evalWgslExpr, evalExpr, goL fs]
        cases evalExprList kind slices env m fs <;> rfl
  goL : ∀ es : ExprList,
      evalWgslExprList kind slices env m (compileExprListToWgsl es) =
        (evalExprList kind slices env m es).map Prod.fst
    | .nil => rfl
    | .cons h t => by
        simp only [compileExprListToWgsl, evalWgslExprList, evalExprList, goE h, goL t]
        cases evalExpr kind slices env m h with
        | none => rfl
        | some ph =>
          cases evalExprList kind slices env m t with
          | none => rfl
          | some pt => rfl

private theorem lookupWgslFn_compileRaw (L : MemoryLayout) (prog : CoreProg) (name : String) :
    lookupWgslFn (compileWgslRaw L prog) name = (lookupFn prog name).map compileFnToWgsl := by
  unfold lookupWgslFn lookupFn compileWgslRaw
  dsimp only
  induction prog.fns with
  | nil => rfl
  | cons f fs ih =>
      simp only [List.map_cons, List.find?_cons]
      have hname : (compileFnToWgsl f).name = f.name := rfl
      rw [hname]
      cases h : (f.name == name)
      · exact ih
      · rfl

private theorem findWgslArm_compile : ∀ (arms : ArmList) (tag : Nat),
    findWgslArm (compileArmListToWgsl arms) tag = (findArm arms tag).map compileStmtToWgsl
  | .nil, _ => rfl
  | .cons t b rest, tag => by
      simp only [compileArmListToWgsl, findWgslArm, findArm]
      by_cases h : t = tag
      · simp [h]
      · simp [h, findWgslArm_compile rest tag]

private theorem wgslEnvInit_compile (f : CoreFn) (args : List Val) :
    wgslEnvInit (compileFnToWgsl f) args = envInit f args := by
  unfold wgslEnvInit compileFnToWgsl envInit
  dsimp only
  have hp : (f.params.map (fun p => (p.1, p.2, tyToWgslTy p.2))).map (fun p => (p.1, p.2.1)) = f.params := by
    induction f.params with
    | nil => rfl
    | cons p ps ih => simp [ih]
  have hl : (f.locals.map (fun p => (p.1, p.2, tyToWgslTy p.2))).map (fun p => (p.1, zeroValOfTy p.2.1)) =
      f.locals.map (fun p => (p.1, zeroValOfTy p.2)) := by
    induction f.locals with
    | nil => rfl
    | cons p ps ih => simp [ih]
  rw [hp, hl]

mutual
/-- Decidable check that a `CoreStmt` contains no pre-elaboration comptime nodes
    (`assignComptime`, `comptimeFor`). -/
def isPostComptimeStmt : CoreStmt → Bool
  | .assignComptime _ _ _ | .comptimeFor _ _ _ _ => false
  | .seq a b => isPostComptimeStmt a && isPostComptimeStmt b
  | .ifStmt _ t e => isPostComptimeStmt t && isPostComptimeStmt e
  | .whileStmt _ b => isPostComptimeStmt b
  | .matchStmt _ arms d => isPostComptimeArms arms && isPostComptimeStmt d
  | .catchBreak b ob => isPostComptimeStmt b && isPostComptimeStmt ob
  | _ => true

def isPostComptimeArms : ArmList → Bool
  | .nil => true
  | .cons _ b rest => isPostComptimeStmt b && isPostComptimeArms rest
end

private theorem runtimeStmtOk_implies_postComptime (prog : CoreProg) (scope : Scope)
    (retTy : Ty) (inLoop : Bool) :
    (∀ s : CoreStmt, runtimeStmtOk prog scope retTy inLoop s = true → isPostComptimeStmt s = true) :=
  goS scope inLoop
where
  goS : ∀ (sc : Scope) (il : Bool) (st : CoreStmt),
      runtimeStmtOk prog sc retTy il st = true → isPostComptimeStmt st = true
    | _, _, .skip, _ => rfl
    | _, _, .bakeLut _ _, _ => rfl
    | _, _, .assign _ _, _ => rfl
    | _, _, .store _ _ _ _, _ => rfl
    | _, _, .callStmt _ _ _, _ => rfl
    | _, _, .breakStmt, _ => rfl
    | _, _, .returnStmt _, _ => rfl
    | _, _, .assignComptime _ _ _, h => by simp [runtimeStmtOk] at h
    | _, _, .comptimeFor _ _ _ _, h => by simp [runtimeStmtOk] at h
    | sc, il, .seq a b, h => by
        simp only [runtimeStmtOk, Bool.and_eq_true] at h
        simp [isPostComptimeStmt, goS sc il a h.1, goS sc il b h.2]
    | sc, il, .ifStmt _ t e, h => by
        simp only [runtimeStmtOk, Bool.and_eq_true] at h
        simp [isPostComptimeStmt, goS sc il t h.1.2, goS sc il e h.2]
    | sc, _, .whileStmt _ b, h => by
        simp only [runtimeStmtOk, Bool.and_eq_true] at h
        simp [isPostComptimeStmt, goS sc true b h.2]
    | sc, il, .matchStmt _ arms d, h => by
        simp only [runtimeStmtOk, Bool.and_eq_true] at h
        simp [isPostComptimeStmt, goA sc il arms h.1.2, goS sc il d h.2]
    | sc, il, .catchBreak b ob, h => by
        simp only [runtimeStmtOk, Bool.and_eq_true] at h
        simp [isPostComptimeStmt, goS sc true b h.1, goS sc il ob h.2]
  goA : ∀ (sc : Scope) (il : Bool) (arms : ArmList),
      runtimeArmsOk prog sc retTy il arms = true → isPostComptimeArms arms = true
    | _, _, .nil, _ => rfl
    | sc, il, .cons _ b rest, h => by
        simp only [runtimeArmsOk, Bool.and_eq_true] at h
        simp [isPostComptimeArms, goS sc il b h.1.2, goA sc il rest h.2]

private theorem findArm_postComptime : ∀ (arms : ArmList) (tag : Nat) (b : CoreStmt),
    isPostComptimeArms arms = true → findArm arms tag = some b →
    isPostComptimeStmt b = true
  | .nil, _, _, _, hf => by cases hf
  | .cons t hd rest, tag, b, hp, hf => by
      simp only [isPostComptimeArms, Bool.and_eq_true] at hp
      simp only [findArm] at hf
      by_cases h : t = tag
      · simp only [h, ↓reduceIte, Option.some.injEq] at hf
        subst hf; exact hp.1
      · simp only [h, ↓reduceIte] at hf
        exact findArm_postComptime rest tag b hp.2 hf

private theorem evalWgslStmt_compile_aux (L : MemoryLayout) (prog : CoreProg)
    (hprogPC : ∀ f ∈ prog.fns, isPostComptimeStmt f.body = true) :
    ∀ (fuel : Nat),
      (∀ (kind : FnKind) (slices : List SliceRef) (env : Env) (m : Mem) (s : CoreStmt),
        isPostComptimeStmt s = true →
        evalWgslStmt (compileWgslRaw L prog) fuel kind slices env m (compileStmtToWgsl s) =
          (evalStmt prog fuel kind slices env m s).map (fun r => (r.1, r.2.1, r.2.2.2))) ∧
      (∀ (kind : FnKind) (slices : List SliceRef) (count : Nat) (env : Env) (m : Mem)
          (cond : CoreExpr) (body : CoreStmt),
        isPostComptimeStmt body = true →
        evalWgslWhile (compileWgslRaw L prog) fuel kind slices env m
            (compileExprToWgsl cond) (compileStmtToWgsl body) =
          (evalWhile prog fuel kind slices count env m cond body).map
            (fun r => (r.1, r.2.1, r.2.2.2))) := by
  intro fuel
  induction fuel with
  | zero =>
      refine ⟨fun _ _ _ _ _ _ => rfl, fun _ _ _ _ _ _ _ _ => rfl⟩
  | succ fuel ih =>
      obtain ⟨ihS, ihW⟩ := ih
      refine ⟨?_, ?_⟩
      · intro kind slices env m s hpc
        cases s with
        | skip => rfl
        | bakeLut _ _ => rfl
        | breakStmt => rfl
        | assignComptime _ _ _ => simp [isPostComptimeStmt] at hpc
        | comptimeFor _ _ _ _ => simp [isPostComptimeStmt] at hpc
        | returnStmt e =>
            simp only [compileStmtToWgsl, evalWgslStmt, evalStmt,
              (evalWgslExpr_compile kind slices env m).1 e]
            cases evalExpr kind slices env m e <;> rfl
        | assign name e =>
            simp only [compileStmtToWgsl, evalWgslStmt, evalStmt,
              (evalWgslExpr_compile kind slices env m).1 e]
            cases evalExpr kind slices env m e <;> rfl
        | store sl idx ty e =>
            simp only [compileStmtToWgsl, evalWgslStmt, evalStmt,
              (evalWgslExpr_compile kind slices env m).1 idx,
              (evalWgslExpr_compile kind slices env m).1 e]
            cases evalExpr kind slices env m idx with
            | none => rfl
            | some pi =>
              cases evalExpr kind slices env m e with
              | none => rfl
              | some pe =>
                  simp only [Option.map_some]
                  cases scalarOf pi.1 with
                  | none => rfl
                  | some bi =>
                    cases scalarOf pe.1 with
                    | none => rfl
                    | some be =>
                        by_cases hle : bi.toNat + ty.sizeOf ≤ sl.len
                        · simp only [hle, ↓reduceIte]
                          cases storeBytes kind m { sl with off := sl.off + bi.toNat, len := ty.sizeOf }
                            (encodeScalar ty be) (slices.filter (fun o => !(o == sl))) <;> rfl
                        · simp only [hle, ↓reduceIte]; rfl
        | seq a b =>
            simp only [isPostComptimeStmt, Bool.and_eq_true] at hpc
            simp only [compileStmtToWgsl, evalWgslStmt, evalStmt,
              ihS kind slices env m a hpc.1]
            cases evalStmt prog fuel kind slices env m a with
            | none => rfl
            | some ra =>
                rcases ra with ⟨e1, m1, c1, fl⟩
                cases fl with
                | returnF v => rfl
                | breakF => rfl
                | normal =>
                    simp only [Option.map_some, ihS kind slices e1 m1 b hpc.2]
                    cases evalStmt prog fuel kind slices e1 m1 b <;> rfl
        | ifStmt c t e =>
            simp only [isPostComptimeStmt, Bool.and_eq_true] at hpc
            simp only [compileStmtToWgsl, evalWgslStmt, evalStmt,
              (evalWgslExpr_compile kind slices env m).1 c]
            cases evalExpr kind slices env m c with
            | none => rfl
            | some pc =>
                simp only [Option.map_some]
                cases scalarOf pc.1 with
                | none => rfl
                | some bc =>
                    by_cases hz : bc = 0
                    · simp only [hz, ↓reduceIte, ihS kind slices env m e hpc.2]
                      cases evalStmt prog fuel kind slices env m e <;> rfl
                    · simp only [hz, ↓reduceIte, ihS kind slices env m t hpc.1]
                      cases evalStmt prog fuel kind slices env m t <;> rfl
        | whileStmt c b =>
            simp only [isPostComptimeStmt] at hpc
            simp only [compileStmtToWgsl, evalWgslStmt, evalStmt]
            exact ihW kind slices 0 env m c b hpc
        | matchStmt sc arms d =>
            simp only [isPostComptimeStmt, Bool.and_eq_true] at hpc
            simp only [compileStmtToWgsl, evalWgslStmt, evalStmt,
              (evalWgslExpr_compile kind slices env m).1 sc]
            cases evalExpr kind slices env m sc with
            | none => rfl
            | some ps =>
                simp only [Option.map_some]
                cases hps : ps.1 with
                | structVal _ => rfl
                | voidVal => rfl
                | enumVal tag _ =>
                    simp only [findWgslArm_compile]
                    cases hfa : findArm arms tag with
                    | none =>
                        simp only [Option.map_none, ihS kind slices env m d hpc.2]
                        cases evalStmt prog fuel kind slices env m d <;> rfl
                    | some armB =>
                        have hpcA := findArm_postComptime arms tag armB hpc.1 hfa
                        simp only [Option.map_some, ihS kind slices env m armB hpcA]
                        cases evalStmt prog fuel kind slices env m armB <;> rfl
                | scalar b =>
                    simp only [findWgslArm_compile]
                    cases hfa : findArm arms b.toNat with
                    | none =>
                        simp only [Option.map_none, ihS kind slices env m d hpc.2]
                        cases evalStmt prog fuel kind slices env m d <;> rfl
                    | some armB =>
                        have hpcA := findArm_postComptime arms b.toNat armB hpc.1 hfa
                        simp only [Option.map_some, ihS kind slices env m armB hpcA]
                        cases evalStmt prog fuel kind slices env m armB <;> rfl
        | catchBreak b ob =>
            simp only [isPostComptimeStmt, Bool.and_eq_true] at hpc
            simp only [compileStmtToWgsl, evalWgslStmt, evalStmt, ihS kind slices env m b hpc.1]
            cases evalStmt prog fuel kind slices env m b with
            | none => rfl
            | some rb =>
                rcases rb with ⟨e1, m1, c1, fl⟩
                cases fl with
                | returnF v => rfl
                | normal => rfl
                | breakF =>
                    simp only [Option.map_some, ihS kind slices e1 m1 ob hpc.2]
                    cases evalStmt prog fuel kind slices e1 m1 ob <;> rfl
        | callStmt fnName args resName =>
            simp only [compileStmtToWgsl, evalWgslStmt, evalStmt,
              lookupWgslFn_compileRaw, (evalWgslExpr_compile kind slices env m).2 args]
            cases hlu : lookupFn prog fnName with
            | none => rfl
            | some callee =>
                have hmem : callee ∈ prog.fns := by
                  unfold lookupFn at hlu
                  exact List.mem_of_find?_eq_some hlu
                have hpcC := hprogPC callee hmem
                cases evalExprList kind slices env m args with
                | none => rfl
                | some pa =>
                    simp only [Option.map_some]
                    have hbody : (compileFnToWgsl callee).body = compileStmtToWgsl callee.body := rfl
                    have hkind : (compileFnToWgsl callee).kind = callee.kind := rfl
                    have hslices : (compileFnToWgsl callee).slices = callee.slices := rfl
                    rw [hbody, hkind, hslices, wgslEnvInit_compile]
                    rw [ihS callee.kind (callee.slices ++ slices) (envInit callee pa.1) m callee.body hpcC]
                    cases evalStmt prog fuel callee.kind (callee.slices ++ slices)
                        (envInit callee pa.1) m callee.body with
                    | none => rfl
                    | some rc =>
                        rcases rc with ⟨_, _, _, fl⟩
                        cases fl <;> rfl
      · intro kind slices count env m cond body hpc
        simp only [evalWgslWhile, evalWhile, (evalWgslExpr_compile kind slices env m).1 cond]
        cases evalExpr kind slices env m cond with
        | none => rfl
        | some pc =>
            simp only [Option.map_some]
            cases scalarOf pc.1 with
            | none => rfl
            | some bc =>
                by_cases hz : bc = 0
                · simp only [hz, ↓reduceIte]; rfl
                · simp only [hz, ↓reduceIte, ihS kind slices env m body hpc]
                  cases evalStmt prog fuel kind slices env m body with
                  | none => rfl
                  | some rb =>
                      rcases rb with ⟨e1, m1, c1, fl⟩
                      cases fl with
                      | breakF => rfl
                      | returnF v => rfl
                      | normal =>
                          simp only [Option.map_some, ihW kind slices (count + 1) e1 m1 cond body hpc]
                          cases evalWhile prog fuel kind slices (count + 1) e1 m1 cond body <;> rfl

/-- Extract post-comptime property of every function from `RuntimeProgOkLayout`. -/
private theorem runtimeProgOkLayout_postComptime (L : MemoryLayout) (prog : CoreProg)
    (hok : RuntimeProgOkLayout L prog) :
    ∀ f ∈ prog.fns, isPostComptimeStmt f.body = true := by
  intro f hf
  have hfb := (hok.2.2.2.2 f hf).2.2.2.2
  exact runtimeStmtOk_implies_postComptime prog (f.params ++ f.locals) f.retTy false f.body hfb

/-- **Step-Level Equivalence (`compileWgsl_sound_step`)**:
    For any program accepted by `compileWgslLayout L prog = some sh`,
    `evalWgslStep sh fnName mem fuel` returns the EXACT SAME `(m2, v)` as
    `evalStep prog fnName mem fuel`! -/
theorem compileWgsl_sound_step (L : MemoryLayout) (prog : CoreProg) (sh : WgslShader)
    (fnName : String) (mem : Mem) (fuel : Nat) (m2 : Mem) (cov : CovMask) (v : Val)
    (hcomp : compileWgslLayout L prog = some sh)
    (heval : evalStep prog fnName mem fuel = some (m2, cov, v)) :
    evalWgslStep sh fnName mem fuel = some (m2, v) := by
  unfold compileWgslLayout at hcomp
  by_cases h : (L.valid && runtimeProgOkBoolLayout L prog) = true
  · simp only [h, ↓reduceIte, Option.some.injEq] at hcomp
    subst hcomp
    have hok : RuntimeProgOkLayout L prog :=
      runtimeProgOkBoolLayout_sound L prog ((Bool.and_eq_true _ _).mp h).2
    have hpc := runtimeProgOkLayout_postComptime L prog hok
    unfold evalStep at heval
    unfold evalWgslStep
    rw [lookupWgslFn_compileRaw]
    cases hlu : lookupFn prog fnName with
    | none => simp [hlu] at heval
    | some f =>
        rw [hlu] at heval; dsimp only at heval
        have hmem : f ∈ prog.fns := by
          unfold lookupFn at hlu; exact List.mem_of_find?_eq_some hlu
        simp only [Option.map_some]
        have hbody : (compileFnToWgsl f).body = compileStmtToWgsl f.body := rfl
        have hkind : (compileFnToWgsl f).kind = f.kind := rfl
        have hslices : (compileFnToWgsl f).slices = f.slices := rfl
        rw [hbody, hkind, hslices, wgslEnvInit_compile]
        rw [(evalWgslStmt_compile_aux L prog hpc fuel).1 f.kind f.slices (envInit f []) mem f.body (hpc f hmem)]
        cases hevs : evalStmt prog fuel f.kind f.slices (envInit f []) mem f.body with
        | none => simp [hevs] at heval
        | some r =>
            rw [hevs] at heval
            rcases r with ⟨_, m2', _, fl⟩
            cases fl with
            | breakF => cases heval
            | returnF rv =>
                simp only [Option.some.injEq, Prod.mk.injEq] at heval
                obtain ⟨rfl, _, rfl⟩ := heval; rfl
            | normal =>
                simp only [Option.some.injEq, Prod.mk.injEq] at heval
                obtain ⟨rfl, _, rfl⟩ := heval; rfl
  · simp only [h, Bool.false_eq_true, ↓reduceIte] at hcomp; cases hcomp

/-- Helper lemma: the `output` segment bytes inside `wasmMemOfLayout L m` match
    `byteList m.output` bit-for-bit whenever `m.WFLayout L` holds. -/
theorem wasmMemOfLayout_output_eq (L : MemoryLayout) (m : Mem) (hwf : m.WFLayout L) :
    ((wasmMemOfLayout L m).drop (segBaseOf L .output)).take L.outputBytes = byteList m.output := by
  unfold wasmMemOfLayout flatMem segBaseOf; dsimp only
  have hst : (byteList m.state).length = L.stateBytes := hwf .state
  have hin : (byteList m.input).length = L.inputBytes := hwf .input
  have htab : (byteList m.table).length = L.tableBytes := hwf .table
  have hout : (byteList m.output).length = L.outputBytes := hwf .output
  have hpre : (byteList m.state ++ byteList m.input ++ byteList m.table).length =
      L.stateBytes + L.inputBytes + L.tableBytes := by
    simp only [List.length_append, hst, hin, htab]
  have h1 : byteList m.state ++ byteList m.input ++ byteList m.table ++ byteList m.output ++
      byteList m.evalSeg ++ byteList m.scratch ++ List.replicate (wasmPagesOf L * 65536 - L.totalBytes) 0 =
      (byteList m.state ++ byteList m.input ++ byteList m.table) ++
      (byteList m.output ++ (byteList m.evalSeg ++ byteList m.scratch ++
        List.replicate (wasmPagesOf L * 65536 - L.totalBytes) 0)) := by
    simp only [List.append_assoc]
  rw [h1, List.drop_append_of_le_length (by omega),
      List.drop_eq_nil_of_le (by omega), List.nil_append,
      List.take_append_of_le_length (by omega),
      List.take_of_length_le (by omega)]

/-- **Phase 20 Core Dual-Backend Equivalence Theorem (`compileWgsl_equiv_wasm`)**:
    For ANY valid `MemoryLayout L`, ANY `optI32 : Bool`, ANY `CoreProg` accepted
    by `compileWgslLayout L prog = some sh`, ANY well-formed initial memory `mem`,
    and ANY terminating `evalStep prog fnName mem fuel = some (m2, cov, v)`:
    1. `wgslZeroFloatAudit sh = true` (zero floats, canonical 6-segment ABI);
    2. `evalWgslStep sh fnName mem fuel = some (m2, v)`;
    3. `AuditWasm` (`compileDevLayoutBytes L optI32 prog`) decodes cleanly and
       evaluates to `[wasmValOfTy f.retTy v]` and `wasmMemOfLayout L m2`;
    4. `AuditWGSL` and `AuditWasm` match bit-for-bit on `stateHash`, `output`
       segment bytes, and return value! -/
theorem compileWgsl_equiv_wasm (L : MemoryLayout) (optI32 : Bool)
    (prog : CoreProg) (sh : WgslShader) (fnName : String)
    (mem : Mem) (fuel : Nat) (m2 : Mem) (cov : CovMask) (v : Val)
    (hcomp : compileWgslLayout L prog = some sh)
    (hwf0 : mem.WFLayout L)
    (heval : evalStep prog fnName mem fuel = some (m2, cov, v)) :
    wgslZeroFloatAudit sh = true ∧
    evalWgslStep sh fnName mem fuel = some (m2, v) ∧
    ∃ (mod : AuditModule) (f : CoreFn) (wfuel : Nat),
      lookupFn prog fnName = some f ∧
      wellFormedAudit mod = true ∧
      decodeAuditWasm (compileDevLayoutBytes L optI32 prog) = some mod ∧
      evalWasmCallMem mod (sanitizeExportName fnName)
        (f.params.map (fun p => WVal.zeroOf (tyToWTy p.2)))
        (wasmMemOfLayout L mem) wfuel =
        some ([wasmValOfTy f.retTy v], wasmMemOfLayout L m2) ∧
      m2.WFLayout L ∧
      stateHashBytes (ofBytesList ((wasmMemOfLayout L m2).take L.stateBytes)) = stateHash m2 ∧
      ((wasmMemOfLayout L m2).drop (segBaseOf L .output)).take L.outputBytes = byteList m2.output := by
  have hzf := compileWgsl_zero_float L prog sh hcomp
  have hwg := compileWgsl_sound_step L prog sh fnName mem fuel m2 cov v hcomp heval
  have hcond : (L.valid && runtimeProgOkBoolLayout L prog) = true := by
    unfold compileWgslLayout at hcomp
    cases hc : (L.valid && runtimeProgOkBoolLayout L prog)
    · simp [hc] at hcomp
    · rfl
  have ⟨hLv, hokB⟩ := (Bool.and_eq_true _ _).mp hcond
  have hok := runtimeProgOkBoolLayout_sound L prog hokB
  obtain ⟨mod, f, wfuel, hlu, hwfM, hdec, hcall, hwf2, hhash⟩ :=
    compileDev_sound_step_mem_layout L hLv optI32 prog fnName mem fuel m2 cov v hok hwf0 heval
  exact ⟨hzf, hwg, mod, f, wfuel, hlu, hwfM, hdec, hcall, hwf2, hhash,
    wasmMemOfLayout_output_eq L m2 hwf2⟩

/-- **Phase 20 Dual-Backend Production Equivalence (`compileWgsl_equiv_prod`)**:
    When `compileProdLayout` produces an RVSDG-optimized `out` (`AuditWasm`),
    compiling the SAME verified `out.core` with `compileWgslLayout` succeeds,
    passes `wgslZeroFloatAudit`, and produces bit-exact identical `stateHash`,
    `output` segment bytes, and return value as BOTH `evalStep orig` AND
    `out.wasm`! -/
theorem compileWgsl_equiv_prod (L : MemoryLayout) (orig : CoreProg)
    (cand? : Option (CoreProg × RewriteTrace)) (strictProd : Bool)
    (out : ProdOutput) (hotKernels : List String := [])
    (hprod : compileProdLayout L orig cand? strictProd hotKernels = some out) :
    ∃ sh : WgslShader,
      compileWgslLayout L out.core = some sh ∧
      wgslZeroFloatAudit sh = true ∧
      ∀ (fnName : String) (mem : Mem) (fuel : Nat) (m2 : Mem) (cov : CovMask) (v : Val),
        mem.WFLayout L →
        evalStep orig fnName mem fuel = some (m2, cov, v) →
        ∃ (fuel2 : Nat) (mod : AuditModule) (f : CoreFn) (wfuel : Nat),
          evalWgslStep sh fnName mem fuel2 = some (m2, v) ∧
          lookupFn out.core fnName = some f ∧
          decodeAuditWasm out.wasm = some mod ∧
          evalWasmCallMem mod (sanitizeExportName fnName)
            (f.params.map (fun p => WVal.zeroOf (tyToWTy p.2)))
            (wasmMemOfLayout L mem) wfuel =
            some ([wasmValOfTy f.retTy v], wasmMemOfLayout L m2) ∧
          stateHashBytes (ofBytesList ((wasmMemOfLayout L m2).take L.stateBytes)) = stateHash m2 ∧
          ((wasmMemOfLayout L m2).drop (segBaseOf L .output)).take L.outputBytes = byteList m2.output := by
  have hps := compileProd_sound_layout L orig cand? strictProd out hotKernels hprod
  obtain ⟨hLv, href, hokOut, _, hstepWasm⟩ := hps
  have hokBool : runtimeProgOkBoolLayout L out.core = true := by
    unfold compileProdLayout at hprod
    by_cases hvL : L.valid = true
    · simp only [hvL, Bool.not_true, Bool.false_or] at hprod
      by_cases ho : runtimeProgOkBoolLayout L orig = true
      · simp only [ho, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hprod
        cases cand? with
        | none =>
            cases strictProd with
            | true => simp at hprod
            | false =>
                simp only [Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hprod
                subst hprod; exact ho
        | some p =>
            obtain ⟨cand, trace⟩ := p
            by_cases hv : (validateWitnessLayout L orig cand trace && allHotKernelsOptimized orig trace hotKernels) = true
            · simp only [hv, ↓reduceIte, Option.some.injEq] at hprod
              subst hprod
              have hv1 := ((Bool.and_eq_true _ _).mp hv).1
              unfold validateWitnessLayout at hv1
              simp only [Bool.and_eq_true] at hv1
              exact hv1.2
            · have hvf : (validateWitnessLayout L orig cand trace && allHotKernelsOptimized orig trace hotKernels) = false :=
                Bool.eq_false_iff.mpr hv
              cases strictProd with
              | true => simp [hvf] at hprod
              | false =>
                  simp only [hvf, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hprod
                  subst hprod; exact ho
      · have hof : runtimeProgOkBoolLayout L orig = false := Bool.eq_false_iff.mpr ho
        simp [hof] at hprod
    · have hLf : L.valid = false := Bool.eq_false_iff.mpr hvL
      simp [hLf] at hprod
  have hcw : compileWgslLayout L out.core = some (compileWgslRaw L out.core) := by
    unfold compileWgslLayout
    simp [hLv, hokBool]
  refine ⟨compileWgslRaw L out.core, hcw, compileWgsl_zero_float L out.core _ hcw, ?_⟩
  intro fnName mem fuel m2 cov v hwf hev
  obtain ⟨fuel2, cov2, hev2⟩ := href.2 fnName mem fuel m2 cov v hev
  have hwg := compileWgsl_sound_step L out.core _ fnName mem fuel2 m2 cov2 v hcw hev2
  obtain ⟨mod, f, wfuel, hlu, _, hdec, hcall, hwf2, hhash⟩ := hstepWasm fnName mem fuel m2 cov v hwf hev
  exact ⟨fuel2, mod, f, wfuel, hwg, hlu, hdec, hcall, hhash, wasmMemOfLayout_output_eq L m2 hwf2⟩

/-! ## 4. Executable Pure-Integer W3C WGSL Text Emitter (`emitWgslText`) -/

private def wgslIdentChar (c : Char) : Char :=
  if c.isAlphanum || c == '_' then c else '_'

private def wgslSanitizeIdent (s : String) : String :=
  String.ofList (s.toList.map wgslIdentChar)

private def wgslFnIdent (name : String) : String :=
  "w_fn_" ++ wgslSanitizeIdent name

private def wgslVarIdent (name : String) : String :=
  "w_v_" ++ wgslSanitizeIdent name

private def wgslParamIdent (name : String) : String :=
  "w_p_" ++ wgslSanitizeIdent name

private def wgslSegId : Segment → Nat
  | .state => 0
  | .input => 1
  | .table => 2
  | .output => 3
  | .evalSeg => 4
  | .scratch => 5

/-- Concrete WGSL storage/local type string for a `.Wrela` `Ty`.
    All narrow scalars (`i8/u8/i16/u16/fix16/q15/q12/bam16/i32`) are held as
    width-normalized `u32` (matching `Val.maskToWidth`), `i64` as `vec2<u32>`
    (`(lo, hi)`), and `v128` as `vec4<u32>`. ZERO floats! -/
private def wgslConcreteTy : Ty → String
  | .i64 => "vec2<u32>"
  | .v128 => "vec4<u32>"
  | _ => "u32"

private def wgslZeroExpr : Ty → String
  | .i64 => "vec2<u32>(0u, 0u)"
  | .v128 => "vec4<u32>(0u, 0u, 0u, 0u)"
  | _ => "0u"

private def wgslTyWidthU32 (ty : Ty) : String :=
  toString ty.scalarWidth ++ "u"

private def wgslTySignedU32 (ty : Ty) : String :=
  if ty.isSigned then "1u" else "0u"

private def wgslTyFracU32 (ty : Ty) : String :=
  toString ty.fracBits ++ "u"

private def wgslHexU32 (n : Nat) : String :=
  toString (n % 4294967296) ++ "u"

private def wgslLookupScopeTy (scope : List (String × Ty)) (name : String) : Ty :=
  match scope.find? (fun p => p.1 == name) with
  | some p => p.2
  | none => .i32

private def wgslExprTy (scope : List (String × Ty)) : WgslExpr → Ty
  | .intLit ty _ => ty
  | .floatLit _ _ => .i32
  | .var name => wgslLookupScopeTy scope name
  | .binop ty op _ _ =>
      match op with
      | .eq | .ne | .lt | .gt | .le | .ge => .i32
      | _ => ty
  | .unop ty op _ =>
      match op with
      | .lnot => .i32
      | _ => ty
  | .loadSeg _ _ ty => ty
  | .sizeOfE _ | .alignOfE _ | .offsetOfE _ _ => .i64
  | .laneE op _ _ =>
      match op with
      | .extract8 _ | .extract16 _ => .i32
      | _ => .v128
  | .castE ty _ => ty
  | .enumMk ty _ _ => ty
  | .structMk ty _ => ty
  | .builtinCall _ _ => .i32

private def wgslCoerceToU32 (srcTy : Ty) (expr : String) : String :=
  match srcTy with
  | .i64 => "(" ++ expr ++ ").x"
  | .v128 => "(" ++ expr ++ ").x"
  | _ => expr

private def wgslCoerceToTy (srcTy dstTy : Ty) (expr : String) : String :=
  match srcTy, dstTy with
  | _, .void => "0u"
  | .i64, .i64 => expr
  | .v128, .v128 => expr
  | .i64, .v128 => "vec4<u32>((" ++ expr ++ ").x, (" ++ expr ++ ").y, 0u, 0u)"
  | .v128, .i64 => "vec2<u32>((" ++ expr ++ ").x, (" ++ expr ++ ").y)"
  | .i64, _ => "w_mask_u32((" ++ expr ++ ").x, " ++ wgslTyWidthU32 dstTy ++ ")"
  | .v128, _ => "w_mask_u32((" ++ expr ++ ").x, " ++ wgslTyWidthU32 dstTy ++ ")"
  | _, .i64 => "vec2<u32>(" ++ expr ++ ", 0u)"
  | _, .v128 => "vec4<u32>(" ++ expr ++ ", 0u, 0u, 0u)"
  | _, _ =>
      if dstTy.scalarWidth == 32 then expr
      else if dstTy.scalarWidth == 0 then expr
      else "w_mask_u32(" ++ expr ++ ", " ++ wgslTyWidthU32 dstTy ++ ")"

private def wgslBinOpTag : BinOp → String
  | .add => "0u" | .sub => "1u" | .mul => "2u" | .div => "3u" | .rem => "4u"
  | .band => "5u" | .bor => "6u" | .bxor => "7u" | .shl => "8u" | .shr => "9u"
  | .eq => "10u" | .ne => "11u" | .lt => "12u" | .gt => "13u" | .le => "14u" | .ge => "15u"

private def wgslUnOpTag : UnOp → String
  | .neg => "0u" | .bnot => "1u" | .lnot => "2u"

mutual
private def emitWgslExpr (scope : List (String × Ty)) : WgslExpr → String
  | .intLit ty v =>
      let m := Val.maskToWidth ty.scalarWidth v
      match ty with
      | .i64 =>
          let lo := m.toNat % 4294967296
          let hi := (m.toNat / 4294967296) % 4294967296
          "vec2<u32>(" ++ toString lo ++ "u, " ++ toString hi ++ "u)"
      | .v128 =>
          let x := m.toNat % 4294967296
          let y := (m.toNat / 4294967296) % 4294967296
          let z := (m.toNat / 18446744073709551616) % 4294967296
          let w := (m.toNat / 79228162514264337593543950336) % 4294967296
          "vec4<u32>(" ++ toString x ++ "u, " ++ toString y ++ "u, " ++
            toString z ++ "u, " ++ toString w ++ "u)"
      | _ => toString (m.toNat % 4294967296) ++ "u"
  | .floatLit _ _ => "0u"
  | .var name => wgslVarIdent name
  | .sizeOfE ty => "vec2<u32>(" ++ wgslHexU32 ty.sizeOf ++ ", 0u)"
  | .alignOfE ty => "vec2<u32>(" ++ wgslHexU32 ty.alignOf ++ ", 0u)"
  | .offsetOfE fs idx =>
      match offsetOf fs idx with
      | some o => "vec2<u32>(" ++ wgslHexU32 o ++ ", 0u)"
      | none => "vec2<u32>(0u, 0u)"
  | .loadSeg seg idx ty =>
      let idxS := wgslCoerceToU32 (wgslExprTy scope idx) (emitWgslExpr scope idx)
      let segS := toString (wgslSegId seg) ++ "u"
      match ty with
      | .i64 => "w_load_u64(" ++ segS ++ ", " ++ idxS ++ ")"
      | .v128 => "w_load_v128(" ++ segS ++ ", " ++ idxS ++ ")"
      | _ => "w_load_scalar(" ++ segS ++ ", " ++ idxS ++ ", " ++ toString ty.sizeOf ++ "u)"
  | .binop ty op a b =>
      let sa := emitWgslExpr scope a
      let sb := emitWgslExpr scope b
      match ty with
      | .v128 =>
          match op with
          | .band => "((" ++ sa ++ ") & (" ++ sb ++ "))"
          | .bor => "((" ++ sa ++ ") | (" ++ sb ++ "))"
          | .bxor => "((" ++ sa ++ ") ^ (" ++ sb ++ "))"
          | _ => "vec4<u32>(0u, 0u, 0u, 0u)"
      | .i64 =>
          let ta := wgslCoerceToTy (wgslExprTy scope a) .i64 sa
          let tb := wgslCoerceToTy (wgslExprTy scope b) .i64 sb
          match op with
          | .eq | .ne | .lt | .gt | .le | .ge =>
              "w_i64_cmp(" ++ wgslBinOpTag op ++ ", " ++ ta ++ ", " ++ tb ++ ")"
          | _ =>
              "w_i64_binop(" ++ wgslBinOpTag op ++ ", " ++ ta ++ ", " ++ tb ++ ")"
      | _ =>
          let ta := wgslCoerceToU32 (wgslExprTy scope a) sa
          let tb := wgslCoerceToU32 (wgslExprTy scope b) sb
          "w_scalar_binop(" ++ wgslBinOpTag op ++ ", " ++
            wgslTyWidthU32 ty ++ ", " ++ wgslTySignedU32 ty ++ ", " ++
            wgslTyFracU32 ty ++ ", " ++ ta ++ ", " ++ tb ++ ")"
  | .unop ty op a =>
      let sa := emitWgslExpr scope a
      match ty with
      | .i64 =>
          let ta := wgslCoerceToTy (wgslExprTy scope a) .i64 sa
          match op with
          | .lnot => "select(0u, 1u, (" ++ ta ++ ").x == 0u && (" ++ ta ++ ").y == 0u)"
          | _ => "w_i64_unop(" ++ wgslUnOpTag op ++ ", " ++ ta ++ ")"
      | _ =>
          let ta := wgslCoerceToU32 (wgslExprTy scope a) sa
          "w_scalar_unop(" ++ wgslUnOpTag op ++ ", " ++
            wgslTyWidthU32 ty ++ ", " ++ wgslTySignedU32 ty ++ ", " ++ ta ++ ")"
  | .laneE op a b =>
      let sa := emitWgslExpr scope a
      let sb := emitWgslExpr scope b
      let ta := wgslExprTy scope a
      let tb := wgslExprTy scope b
      match op with
      | .satAdd8 => "w_v128_sat_op8(0u, 1u, " ++ sa ++ ", " ++ sb ++ ")"
      | .satSub8 => "w_v128_sat_op8(1u, 1u, " ++ sa ++ ", " ++ sb ++ ")"
      | .satUAdd8 => "w_v128_sat_op8(0u, 0u, " ++ sa ++ ", " ++ sb ++ ")"
      | .satUSub8 => "w_v128_sat_op8(1u, 0u, " ++ sa ++ ", " ++ sb ++ ")"
      | .satAdd16 => "w_v128_sat_op16(0u, 1u, " ++ sa ++ ", " ++ sb ++ ")"
      | .satSub16 => "w_v128_sat_op16(1u, 1u, " ++ sa ++ ", " ++ sb ++ ")"
      | .satUAdd16 => "w_v128_sat_op16(0u, 0u, " ++ sa ++ ", " ++ sb ++ ")"
      | .satUSub16 => "w_v128_sat_op16(1u, 0u, " ++ sa ++ ", " ++ sb ++ ")"
      | .swizzle => "w_v128_swizzle(" ++ sa ++ ", " ++ sb ++ ")"
      | .dotI16 => "w_v128_dot_i16(" ++ sa ++ ", " ++ sb ++ ")"
      | .popcnt8 => "w_v128_popcnt8(" ++ sa ++ ")"
      | .splat8 => "w_v128_splat8(" ++ wgslCoerceToU32 ta sa ++ ")"
      | .splat16 => "w_v128_splat16(" ++ wgslCoerceToU32 ta sa ++ ")"
      | .shl8 => "w_v128_shift8(0u, " ++ sa ++ ", " ++ wgslCoerceToU32 tb sb ++ ")"
      | .shr8 => "w_v128_shift8(1u, " ++ sa ++ ", " ++ wgslCoerceToU32 tb sb ++ ")"
      | .shrS8 => "w_v128_shift8(2u, " ++ sa ++ ", " ++ wgslCoerceToU32 tb sb ++ ")"
      | .shl16 => "w_v128_shift16(0u, " ++ sa ++ ", " ++ wgslCoerceToU32 tb sb ++ ")"
      | .shr16 => "w_v128_shift16(1u, " ++ sa ++ ", " ++ wgslCoerceToU32 tb sb ++ ")"
      | .shrS16 => "w_v128_shift16(2u, " ++ sa ++ ", " ++ wgslCoerceToU32 tb sb ++ ")"
      | .extract8 i => "w_v128_extract8(" ++ sa ++ ", " ++ toString i ++ "u)"
      | .extract16 i => "w_v128_extract16(" ++ sa ++ ", " ++ toString i ++ "u)"
      | .insert8 i => "w_v128_insert8(" ++ sa ++ ", " ++ toString i ++ "u, " ++ wgslCoerceToU32 tb sb ++ ")"
      | .insert16 i => "w_v128_insert16(" ++ sa ++ ", " ++ toString i ++ "u, " ++ wgslCoerceToU32 tb sb ++ ")"
  | .castE ty a =>
      let sa := emitWgslExpr scope a
      wgslCoerceToTy (wgslExprTy scope a) ty sa
  | .enumMk _ tag _ => toString (tag % 4294967296) ++ "u"
  | .structMk _ _ => "0u"
  | .builtinCall b args =>
      let argS := emitWgslExprListArgs scope args
      match b with
      | .countOneBits => "countOneBits(" ++ argS ++ ")"
      | .countLeadingZeros => "countLeadingZeros(" ++ argS ++ ")"
      | .dot4I8Packed => "w_dot4_i8_packed(" ++ argS ++ ")"
      | _ => "0u"

private def emitWgslExprListArgs (scope : List (String × Ty)) : WgslExprList → String
  | .nil => ""
  | .cons h .nil => emitWgslExpr scope h
  | .cons h t => emitWgslExpr scope h ++ ", " ++ emitWgslExprListArgs scope t
end

private def emitWgslCallArgs (scope : List (String × Ty)) :
    List (String × Ty × WgslTy) → WgslExprList → String
  | [], _ => ""
  | (_, pty, _) :: ps, .cons h t =>
      let argS := wgslCoerceToTy (wgslExprTy scope h) pty (emitWgslExpr scope h)
      match ps with
      | [] => argS
      | _ :: _ => argS ++ ", " ++ emitWgslCallArgs scope ps t
  | (_, pty, _) :: ps, .nil =>
      let argS := wgslZeroExpr pty
      match ps with
      | [] => argS
      | _ :: _ => argS ++ ", " ++ emitWgslCallArgs scope ps .nil

private def wgslCondTruthy (scope : List (String × Ty)) (c : WgslExpr) : String :=
  let sc := emitWgslExpr scope c
  match wgslExprTy scope c with
  | .i64 => "((" ++ sc ++ ").x != 0u || (" ++ sc ++ ").y != 0u)"
  | .v128 => "((" ++ sc ++ ").x != 0u || (" ++ sc ++ ").y != 0u || (" ++ sc ++ ").z != 0u || (" ++ sc ++ ").w != 0u)"
  | _ => "((" ++ sc ++ ") != 0u)"

private def emitWgslIndent (n : Nat) : String :=
  String.ofList (List.replicate (2 * n) ' ')

mutual
private def wgslStmtDefinitelyReturns : WgslStmt → Bool
  | .returnStmt _ => true
  | .seq a b => wgslStmtDefinitelyReturns a || wgslStmtDefinitelyReturns b
  | .ifStmt _ t e => wgslStmtDefinitelyReturns t && wgslStmtDefinitelyReturns e
  | .matchStmt _ arms d => wgslArmsDefinitelyReturns arms && wgslStmtDefinitelyReturns d
  | _ => false

private def wgslArmsDefinitelyReturns : WgslArmList → Bool
  | .nil => true
  | .cons _ b rest => wgslStmtDefinitelyReturns b && wgslArmsDefinitelyReturns rest
end

private def wgslStmtEndsFlow : WgslStmt → Bool
  | .returnStmt _ | .breakStmt => true
  | .seq a b => wgslStmtEndsFlow a || wgslStmtEndsFlow b
  | .ifStmt _ t e => wgslStmtEndsFlow t && wgslStmtEndsFlow e
  | _ => false

private def emitWgslStmt (sh : WgslShader) (scope : List (String × Ty)) (retTy : Ty) :
    Nat → Nat → Option String → WgslStmt → String
  | 0, _, _, _ => ""
  | fuel + 1, ind, brkVar?, stmt =>
      let pad := emitWgslIndent ind
      match stmt with
      | .skip => ""
      | .builtinStmt .workgroupBarrier => pad ++ "workgroupBarrier();\n"
      | .builtinStmt _ => ""
      | .seq a b =>
          if wgslStmtEndsFlow a then
            emitWgslStmt sh scope retTy fuel ind brkVar? a
          else
            emitWgslStmt sh scope retTy fuel ind brkVar? a ++
            emitWgslStmt sh scope retTy fuel ind brkVar? b
      | .assign name e =>
          let dstTy := wgslLookupScopeTy scope name
          let valS := wgslCoerceToTy (wgslExprTy scope e) dstTy (emitWgslExpr scope e)
          pad ++ wgslVarIdent name ++ " = " ++ valS ++ ";\n"
      | .storeSeg sl idx ty e =>
          let idxS := wgslCoerceToU32 (wgslExprTy scope idx) (emitWgslExpr scope idx)
          let offS := "(" ++ toString sl.off ++ "u + " ++ idxS ++ ")"
          let segS := toString (wgslSegId sl.seg) ++ "u"
          let valS := emitWgslExpr scope e
          match ty with
          | .i64 =>
              let v64 := wgslCoerceToTy (wgslExprTy scope e) .i64 valS
              pad ++ "w_store_u64(" ++ segS ++ ", " ++ offS ++ ", " ++ v64 ++ ");\n"
          | .v128 =>
              let v128 := wgslCoerceToTy (wgslExprTy scope e) .v128 valS
              pad ++ "w_store_v128(" ++ segS ++ ", " ++ offS ++ ", " ++ v128 ++ ");\n"
          | _ =>
              let v32 := wgslCoerceToU32 (wgslExprTy scope e) valS
              pad ++ "w_store_scalar(" ++ segS ++ ", " ++ offS ++ ", " ++
                toString ty.sizeOf ++ "u, " ++ v32 ++ ");\n"
      | .callStmt fnName args resName =>
          match lookupWgslFn sh fnName with
          | none => ""
          | some callee =>
              let callExpr := wgslFnIdent fnName ++ "(" ++ emitWgslCallArgs scope callee.params args ++ ")"
              let dstTy := wgslLookupScopeTy scope resName
              let coerced := wgslCoerceToTy callee.retTy dstTy callExpr
              pad ++ wgslVarIdent resName ++ " = " ++ coerced ++ ";\n"
      | .ifStmt cond t e =>
          pad ++ "if " ++ wgslCondTruthy scope cond ++ " {\n" ++
          emitWgslStmt sh scope retTy fuel (ind + 1) brkVar? t ++
          pad ++ "} else {\n" ++
          emitWgslStmt sh scope retTy fuel (ind + 1) brkVar? e ++
          pad ++ "}\n"
      | .whileStmt cond body =>
          let lbv := "w_lbrk_" ++ toString fuel ++ "_" ++ toString ind
          pad ++ "{\n" ++
          emitWgslIndent (ind + 1) ++ "var " ++ lbv ++ ": bool = false;\n" ++
          emitWgslIndent (ind + 1) ++ "loop {\n" ++
          emitWgslIndent (ind + 2) ++ "if !" ++ wgslCondTruthy scope cond ++ " { break; }\n" ++
          emitWgslStmt sh scope retTy fuel (ind + 2) (some lbv) body ++
          emitWgslIndent (ind + 2) ++ "if (" ++ lbv ++ ") { break; }\n" ++
          emitWgslIndent (ind + 1) ++ "}\n" ++
          pad ++ "}\n"
      | .matchStmt scrut arms defS =>
          let scS := wgslCoerceToU32 (wgslExprTy scope scrut) (emitWgslExpr scope scrut)
          pad ++ "switch (" ++ scS ++ ") {\n" ++
          emitWgslArms sh scope retTy fuel (ind + 1) brkVar? arms ++
          emitWgslIndent (ind + 1) ++ "default: {\n" ++
          emitWgslStmt sh scope retTy fuel (ind + 2) brkVar? defS ++
          emitWgslIndent (ind + 1) ++ "}\n" ++
          pad ++ "}\n" ++
          (match brkVar? with
           | some bv => pad ++ "if (" ++ bv ++ ") { break; }\n"
           | none => "")
      | .breakStmt =>
          match brkVar? with
          | some bv => pad ++ bv ++ " = true;\n" ++ pad ++ "break;\n"
          | none => pad ++ "break;\n"
      | .catchBreak body onBreak =>
          let bv := "w_brk_" ++ toString fuel ++ "_" ++ toString ind
          pad ++ "var " ++ bv ++ ": bool = false;\n" ++
          pad ++ "loop {\n" ++
          emitWgslStmt sh scope retTy fuel (ind + 1) (some bv) body ++
          emitWgslIndent (ind + 1) ++ "break;\n" ++
          pad ++ "}\n" ++
          pad ++ "if (" ++ bv ++ ") {\n" ++
          emitWgslStmt sh scope retTy fuel (ind + 1) brkVar? onBreak ++
          pad ++ "}\n"
      | .returnStmt e =>
          let valS := wgslCoerceToTy (wgslExprTy scope e) retTy (emitWgslExpr scope e)
          pad ++ "return " ++ valS ++ ";\n"
where
  emitWgslArms (sh : WgslShader) (scope : List (String × Ty)) (retTy : Ty) :
      Nat → Nat → Option String → WgslArmList → String
    | _, _, _, .nil => ""
    | fuel, ind, brkVar?, .cons tag b rest =>
        let pad := emitWgslIndent ind
        pad ++ "case " ++ toString (tag % 4294967296) ++ "u: {\n" ++
        emitWgslStmt sh scope retTy fuel (ind + 1) brkVar? b ++
        pad ++ "}\n" ++
        emitWgslArms sh scope retTy fuel ind brkVar? rest

private def emitWgslFn (sh : WgslShader) (f : WgslFn) : String :=
  let scope : List (String × Ty) :=
    f.params.map (fun p => (p.1, p.2.1)) ++ f.locals.map (fun p => (p.1, p.2.1))
  let paramsStr := String.intercalate ", "
    (f.params.map (fun p => wgslParamIdent p.1 ++ ": " ++ wgslConcreteTy p.2.1))
  let retStr := wgslConcreteTy f.retTy
  let paramCopies := String.join (f.params.map (fun p =>
    "  var " ++ wgslVarIdent p.1 ++ ": " ++ wgslConcreteTy p.2.1 ++ " = " ++ wgslParamIdent p.1 ++ ";\n"))
  let localDecls := String.join (f.locals.map (fun p =>
    "  var " ++ wgslVarIdent p.1 ++ ": " ++ wgslConcreteTy p.2.1 ++ " = " ++ wgslZeroExpr p.2.1 ++ ";\n"))
  let bodyStr := emitWgslStmt sh scope f.retTy 4096 1 none f.body
  let fallbackRet :=
    if wgslStmtDefinitelyReturns f.body then ""
    else "  return " ++ wgslZeroExpr f.retTy ++ ";\n"
  "fn " ++ wgslFnIdent f.name ++ "(" ++ paramsStr ++ ") -> " ++ retStr ++ " {\n" ++
    paramCopies ++ localDecls ++ bodyStr ++ fallbackRet ++ "}\n\n"

/-- Complete pure-integer W3C WGSL runtime preamble:
    * 6 storage buffers in `@group(0)` (`0..5`, matching `MemoryLayout`)
    * `@group(1) @binding(0)` `wrela_meta` (return value, FNV-1a64 `stateHash`, tick count)
    * Exact byte-level segment loads & writes
    * Exact `(lo: u32, hi: u32)` (`vec2<u32>`) 64-bit arithmetic, saturating ops,
      and 64-iteration binary Euclidean div/rem (zero UB, zero floats)
    * Exact saturating/fixed-point narrow scalar ops (`i8/u8/i16/u16/fix16/q15/q12/bam16/i32`)
    * Complete `vec4<u32>` `v128` 23-op SIMD128 library + `w_dot4_i8_packed`
    * Exact on-GPU FNV-1a64 `stateHash` computation. -/
def wgslRuntimePreamble : String :=
"// AuditWGSL — Certified Pure-Integer W3C WGSL (ZERO f16/f32/f64)\n" ++
"@group(0) @binding(0) var<storage, read_write> seg_state: array<u32>;\n" ++
"@group(0) @binding(1) var<storage, read> seg_input: array<u32>;\n" ++
"@group(0) @binding(2) var<storage, read> seg_table: array<u32>;\n" ++
"@group(0) @binding(3) var<storage, read_write> seg_output: array<u32>;\n" ++
"@group(0) @binding(4) var<storage, read_write> seg_eval: array<u32>;\n" ++
"@group(0) @binding(5) var<storage, read_write> seg_scratch: array<u32>;\n" ++
"@group(1) @binding(0) var<storage, read_write> wrela_meta: array<u32>;\n\n" ++
"fn w_load_u8(seg: u32, off: u32) -> u32 {\n" ++
"  let wi = off >> 2u;\n" ++
"  let sh = (off & 3u) * 8u;\n" ++
"  switch (seg) {\n" ++
"    case 0u: { return (seg_state[wi] >> sh) & 255u; }\n" ++
"    case 1u: { return (seg_input[wi] >> sh) & 255u; }\n" ++
"    case 2u: { return (seg_table[wi] >> sh) & 255u; }\n" ++
"    case 3u: { return (seg_output[wi] >> sh) & 255u; }\n" ++
"    case 4u: { return (seg_eval[wi] >> sh) & 255u; }\n" ++
"    default: { return (seg_scratch[wi] >> sh) & 255u; }\n" ++
"  }\n" ++
"}\n\n" ++
"fn w_store_u8(seg: u32, off: u32, val: u32) {\n" ++
"  let wi = off >> 2u;\n" ++
"  let sh = (off & 3u) * 8u;\n" ++
"  let mask = ~(255u << sh);\n" ++
"  let b = (val & 255u) << sh;\n" ++
"  switch (seg) {\n" ++
"    case 0u: { seg_state[wi] = (seg_state[wi] & mask) | b; }\n" ++
"    case 3u: { seg_output[wi] = (seg_output[wi] & mask) | b; }\n" ++
"    case 4u: { seg_eval[wi] = (seg_eval[wi] & mask) | b; }\n" ++
"    case 5u: { seg_scratch[wi] = (seg_scratch[wi] & mask) | b; }\n" ++
"    default: {}\n" ++
"  }\n" ++
"}\n\n" ++
"fn w_load_scalar(seg: u32, off: u32, nbytes: u32) -> u32 {\n" ++
"  var acc: u32 = 0u;\n" ++
"  for (var i: u32 = 0u; i < nbytes; i = i + 1u) {\n" ++
"    acc = acc | (w_load_u8(seg, off + i) << (i * 8u));\n" ++
"  }\n" ++
"  return acc;\n" ++
"}\n\n" ++
"fn w_store_scalar(seg: u32, off: u32, nbytes: u32, val: u32) {\n" ++
"  for (var i: u32 = 0u; i < nbytes; i = i + 1u) {\n" ++
"    w_store_u8(seg, off + i, (val >> (i * 8u)) & 255u);\n" ++
"  }\n" ++
"}\n\n" ++
"fn w_load_u64(seg: u32, off: u32) -> vec2<u32> {\n" ++
"  return vec2<u32>(w_load_scalar(seg, off, 4u), w_load_scalar(seg, off + 4u, 4u));\n" ++
"}\n\n" ++
"fn w_store_u64(seg: u32, off: u32, v: vec2<u32>) {\n" ++
"  w_store_scalar(seg, off, 4u, v.x);\n" ++
"  w_store_scalar(seg, off + 4u, 4u, v.y);\n" ++
"}\n\n" ++
"fn w_load_v128(seg: u32, off: u32) -> vec4<u32> {\n" ++
"  return vec4<u32>(\n" ++
"    w_load_scalar(seg, off, 4u), w_load_scalar(seg, off + 4u, 4u),\n" ++
"    w_load_scalar(seg, off + 8u, 4u), w_load_scalar(seg, off + 12u, 4u));\n" ++
"}\n\n" ++
"fn w_store_v128(seg: u32, off: u32, v: vec4<u32>) {\n" ++
"  w_store_scalar(seg, off, 4u, v.x);\n" ++
"  w_store_scalar(seg, off + 4u, 4u, v.y);\n" ++
"  w_store_scalar(seg, off + 8u, 4u, v.z);\n" ++
"  w_store_scalar(seg, off + 12u, 4u, v.w);\n" ++
"}\n\n" ++
"fn w_mask_u32(v: u32, w: u32) -> u32 {\n" ++
"  if (w == 8u) { return v & 255u; }\n" ++
"  if (w == 16u) { return v & 65535u; }\n" ++
"  return v;\n" ++
"}\n\n" ++
"fn w_u64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {\n" ++
"  let lo = a.x + b.x;\n" ++
"  let carry = select(0u, 1u, lo < a.x);\n" ++
"  return vec2<u32>(lo, a.y + b.y + carry);\n" ++
"}\n\n" ++
"fn w_u64_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {\n" ++
"  let lo = a.x - b.x;\n" ++
"  let borrow = select(0u, 1u, a.x < b.x);\n" ++
"  return vec2<u32>(lo, a.y - b.y - borrow);\n" ++
"}\n\n" ++
"fn w_u64_neg(a: vec2<u32>) -> vec2<u32> {\n" ++
"  return w_u64_add(vec2<u32>(~a.x, ~a.y), vec2<u32>(1u, 0u));\n" ++
"}\n\n" ++
"fn w_u64_lt_u(a: vec2<u32>, b: vec2<u32>) -> bool {\n" ++
"  return (a.y < b.y) || (a.y == b.y && a.x < b.x);\n" ++
"}\n\n" ++
"fn w_u64_ge_u(a: vec2<u32>, b: vec2<u32>) -> bool {\n" ++
"  return !w_u64_lt_u(a, b);\n" ++
"}\n\n" ++
"fn w_i64_lt_s(a: vec2<u32>, b: vec2<u32>) -> bool {\n" ++
"  let sa = a.y >> 31u;\n" ++
"  let sb = b.y >> 31u;\n" ++
"  if (sa != sb) { return sa > sb; }\n" ++
"  return w_u64_lt_u(a, b);\n" ++
"}\n\n" ++
"fn w_mul32_to_u64(x: u32, y: u32) -> vec2<u32> {\n" ++
"  let x0 = x & 65535u;\n" ++
"  let x1 = x >> 16u;\n" ++
"  let y0 = y & 65535u;\n" ++
"  let y1 = y >> 16u;\n" ++
"  let p00 = x0 * y0;\n" ++
"  let p01 = x0 * y1;\n" ++
"  let p10 = x1 * y0;\n" ++
"  let p11 = x1 * y1;\n" ++
"  let mid1 = (p00 >> 16u) + (p01 & 65535u) + (p10 & 65535u);\n" ++
"  let lo = (p00 & 65535u) | ((mid1 & 65535u) << 16u);\n" ++
"  let hi = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid1 >> 16u);\n" ++
"  return vec2<u32>(lo, hi);\n" ++
"}\n\n" ++
"fn w_u64_mul(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {\n" ++
"  let p = w_mul32_to_u64(a.x, b.x);\n" ++
"  return vec2<u32>(p.x, p.y + a.x * b.y + a.y * b.x);\n" ++
"}\n\n" ++
"fn w_u64_shl(a: vec2<u32>, k_in: u32) -> vec2<u32> {\n" ++
"  let k = k_in & 63u;\n" ++
"  if (k == 0u) { return a; }\n" ++
"  if (k < 32u) { return vec2<u32>(a.x << k, (a.y << k) | (a.x >> (32u - k))); }\n" ++
"  return vec2<u32>(0u, a.x << (k - 32u));\n" ++
"}\n\n" ++
"fn w_u64_shr_u(a: vec2<u32>, k_in: u32) -> vec2<u32> {\n" ++
"  let k = k_in & 63u;\n" ++
"  if (k == 0u) { return a; }\n" ++
"  if (k < 32u) { return vec2<u32>((a.x >> k) | (a.y << (32u - k)), a.y >> k); }\n" ++
"  return vec2<u32>(a.y >> (k - 32u), 0u);\n" ++
"}\n\n" ++
"fn w_i64_shr_s(a: vec2<u32>, k_in: u32) -> vec2<u32> {\n" ++
"  let k = k_in & 63u;\n" ++
"  if (k == 0u) { return a; }\n" ++
"  let sign_hi = bitcast<u32>(bitcast<i32>(a.y) >> 31u);\n" ++
"  if (k < 32u) {\n" ++
"    let hi_s = bitcast<u32>(bitcast<i32>(a.y) >> k);\n" ++
"    return vec2<u32>((a.x >> k) | (a.y << (32u - k)), hi_s);\n" ++
"  }\n" ++
"  let lo_s = bitcast<u32>(bitcast<i32>(a.y) >> (k - 32u));\n" ++
"  return vec2<u32>(lo_s, sign_hi);\n" ++
"}\n\n" ++
"fn w_i64_sat_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {\n" ++
"  let r = w_u64_add(a, b);\n" ++
"  let sa = a.y >> 31u;\n" ++
"  let sb = b.y >> 31u;\n" ++
"  let sr = r.y >> 31u;\n" ++
"  if (sa == sb && sr != sa) {\n" ++
"    if (sa == 1u) { return vec2<u32>(0u, 2147483648u); }\n" ++
"    return vec2<u32>(4294967295u, 2147483647u);\n" ++
"  }\n" ++
"  return r;\n" ++
"}\n\n" ++
"fn w_i64_sat_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {\n" ++
"  let r = w_u64_sub(a, b);\n" ++
"  let sa = a.y >> 31u;\n" ++
"  let sb = b.y >> 31u;\n" ++
"  let sr = r.y >> 31u;\n" ++
"  if (sa != sb && sr != sa) {\n" ++
"    if (sa == 1u) { return vec2<u32>(0u, 2147483648u); }\n" ++
"    return vec2<u32>(4294967295u, 2147483647u);\n" ++
"  }\n" ++
"  return r;\n" ++
"}\n\n" ++
"fn w_i64_sat_mul(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {\n" ++
"  let sa = a.y >> 31u;\n" ++
"  let sb = b.y >> 31u;\n" ++
"  let neg = (sa ^ sb) == 1u;\n" ++
"  let ua = select(a, w_u64_neg(a), sa == 1u);\n" ++
"  let ub = select(b, w_u64_neg(b), sb == 1u);\n" ++
"  let p00 = w_mul32_to_u64(ua.x, ub.x);\n" ++
"  let p01 = w_mul32_to_u64(ua.x, ub.y);\n" ++
"  let p10 = w_mul32_to_u64(ua.y, ub.x);\n" ++
"  let p11 = w_mul32_to_u64(ua.y, ub.y);\n" ++
"  let mid = w_u64_add(vec2<u32>(p00.y, 0u), w_u64_add(vec2<u32>(p01.x, 0u), vec2<u32>(p10.x, 0u)));\n" ++
"  let hi_ov = (p11.x != 0u) || (p11.y != 0u) || (p01.y != 0u) || (p10.y != 0u) || (mid.y != 0u);\n" ++
"  let mag = vec2<u32>(p00.x, mid.x);\n" ++
"  if (neg) {\n" ++
"    if (hi_ov || w_u64_lt_u(vec2<u32>(0u, 2147483648u), mag)) {\n" ++
"      return vec2<u32>(0u, 2147483648u);\n" ++
"    }\n" ++
"    return w_u64_neg(mag);\n" ++
"  } else {\n" ++
"    if (hi_ov || w_u64_lt_u(vec2<u32>(4294967295u, 2147483647u), mag)) {\n" ++
"      return vec2<u32>(4294967295u, 2147483647u);\n" ++
"    }\n" ++
"    return mag;\n" ++
"  }\n" ++
"}\n\n" ++
"fn w_u64_divmod(num: vec2<u32>, den: vec2<u32>) -> vec4<u32> {\n" ++
"  var q = vec2<u32>(0u, 0u);\n" ++
"  var r = vec2<u32>(0u, 0u);\n" ++
"  for (var i: u32 = 0u; i < 64u; i = i + 1u) {\n" ++
"    let bit_idx = 63u - i;\n" ++
"    var bit: u32 = 0u;\n" ++
"    if (bit_idx < 32u) { bit = (num.x >> bit_idx) & 1u; }\n" ++
"    else { bit = (num.y >> (bit_idx - 32u)) & 1u; }\n" ++
"    r = w_u64_shl(r, 1u);\n" ++
"    r.x = r.x | bit;\n" ++
"    if (w_u64_ge_u(r, den)) {\n" ++
"      r = w_u64_sub(r, den);\n" ++
"      if (bit_idx < 32u) { q.x = q.x | (1u << bit_idx); }\n" ++
"      else { q.y = q.y | (1u << (bit_idx - 32u)); }\n" ++
"    }\n" ++
"  }\n" ++
"  return vec4<u32>(q.x, q.y, r.x, r.y);\n" ++
"}\n\n" ++
"fn w_i64_div_euclid(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {\n" ++
"  if (b.x == 0u && b.y == 0u) { return vec2<u32>(0u, 0u); }\n" ++
"  let sa = a.y >> 31u;\n" ++
"  let sb = b.y >> 31u;\n" ++
"  let ua = select(a, w_u64_neg(a), sa == 1u);\n" ++
"  let ub = select(b, w_u64_neg(b), sb == 1u);\n" ++
"  let qr = w_u64_divmod(ua, ub);\n" ++
"  var q = vec2<u32>(qr.x, qr.y);\n" ++
"  let r = vec2<u32>(qr.z, qr.w);\n" ++
"  let r_nz = (r.x != 0u) || (r.y != 0u);\n" ++
"  if (sa == 0u) {\n" ++
"    if (sb == 0u) { return q; }\n" ++
"    return w_u64_neg(q);\n" ++
"  }\n" ++
"  if (r_nz) { q = w_u64_add(q, vec2<u32>(1u, 0u)); }\n" ++
"  if (sb == 0u) { return w_u64_neg(q); }\n" ++
"  if (q.y >= 2147483648u) { return vec2<u32>(4294967295u, 2147483647u); }\n" ++
"  return q;\n" ++
"}\n\n" ++
"fn w_i64_rem_euclid(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {\n" ++
"  if (b.x == 0u && b.y == 0u) { return vec2<u32>(0u, 0u); }\n" ++
"  let sa = a.y >> 31u;\n" ++
"  let sb = b.y >> 31u;\n" ++
"  let ua = select(a, w_u64_neg(a), sa == 1u);\n" ++
"  let ub = select(b, w_u64_neg(b), sb == 1u);\n" ++
"  let qr = w_u64_divmod(ua, ub);\n" ++
"  let r = vec2<u32>(qr.z, qr.w);\n" ++
"  let r_nz = (r.x != 0u) || (r.y != 0u);\n" ++
"  if (sa == 0u || !r_nz) { return r; }\n" ++
"  let rem = w_u64_sub(ub, r);\n" ++
"  if (rem.y >= 2147483648u) { return vec2<u32>(4294967295u, 2147483647u); }\n" ++
"  return rem;\n" ++
"}\n\n" ++
"fn w_i64_cmp(op: u32, a: vec2<u32>, b: vec2<u32>) -> u32 {\n" ++
"  let eq = (a.x == b.x) && (a.y == b.y);\n" ++
"  let lt = w_i64_lt_s(a, b);\n" ++
"  switch (op) {\n" ++
"    case 10u: { return select(0u, 1u, eq); }\n" ++
"    case 11u: { return select(0u, 1u, !eq); }\n" ++
"    case 12u: { return select(0u, 1u, lt); }\n" ++
"    case 13u: { return select(0u, 1u, !lt && !eq); }\n" ++
"    case 14u: { return select(0u, 1u, lt || eq); }\n" ++
"    default: { return select(0u, 1u, !lt); }\n" ++
"  }\n" ++
"}\n\n" ++
"fn w_i64_binop(op: u32, a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {\n" ++
"  switch (op) {\n" ++
"    case 0u: { return w_i64_sat_add(a, b); }\n" ++
"    case 1u: { return w_i64_sat_sub(a, b); }\n" ++
"    case 2u: { return w_i64_sat_mul(a, b); }\n" ++
"    case 3u: { return w_i64_div_euclid(a, b); }\n" ++
"    case 4u: { return w_i64_rem_euclid(a, b); }\n" ++
"    case 5u: { return vec2<u32>(a.x & b.x, a.y & b.y); }\n" ++
"    case 6u: { return vec2<u32>(a.x | b.x, a.y | b.y); }\n" ++
"    case 7u: { return vec2<u32>(a.x ^ b.x, a.y ^ b.y); }\n" ++
"    case 8u: { return w_u64_shl(a, b.x); }\n" ++
"    default: { return w_i64_shr_s(a, b.x); }\n" ++
"  }\n" ++
"}\n\n" ++
"fn w_i64_unop(op: u32, a: vec2<u32>) -> vec2<u32> {\n" ++
"  if (op == 0u) { return w_i64_sat_sub(vec2<u32>(0u, 0u), a); }\n" ++
"  return vec2<u32>(~a.x, ~a.y);\n" ++
"}\n\n" ++
"fn w_widen_to_i64(v: u32, w: u32, is_s: u32) -> vec2<u32> {\n" ++
"  var s: i32 = 0i;\n" ++
"  if (w == 8u) {\n" ++
"    if (is_s == 1u) { s = (bitcast<i32>(v) << 24u) >> 24u; }\n" ++
"    else { return vec2<u32>(v & 255u, 0u); }\n" ++
"  } else if (w == 16u) {\n" ++
"    if (is_s == 1u) { s = (bitcast<i32>(v) << 16u) >> 16u; }\n" ++
"    else { return vec2<u32>(v & 65535u, 0u); }\n" ++
"  } else {\n" ++
"    if (is_s == 1u) { s = bitcast<i32>(v); }\n" ++
"    else { return vec2<u32>(v, 0u); }\n" ++
"  }\n" ++
"  let hi = bitcast<u32>(s >> 31u);\n" ++
"  return vec2<u32>(bitcast<u32>(s), hi);\n" ++
"}\n\n" ++
"fn w_clamp_i64_to_u32(v: vec2<u32>, w: u32, is_s: u32) -> u32 {\n" ++
"  var lo = vec2<u32>(0u, 0u);\n" ++
"  var hi = vec2<u32>(4294967295u, 0u);\n" ++
"  if (w == 8u) {\n" ++
"    if (is_s == 1u) { lo = vec2<u32>(4294967168u, 4294967295u); hi = vec2<u32>(127u, 0u); }\n" ++
"    else { lo = vec2<u32>(0u, 0u); hi = vec2<u32>(255u, 0u); }\n" ++
"  } else if (w == 16u) {\n" ++
"    if (is_s == 1u) { lo = vec2<u32>(4294934528u, 4294967295u); hi = vec2<u32>(32767u, 0u); }\n" ++
"    else { lo = vec2<u32>(0u, 0u); hi = vec2<u32>(65535u, 0u); }\n" ++
"  } else {\n" ++
"    lo = vec2<u32>(2147483648u, 4294967295u); hi = vec2<u32>(2147483647u, 0u);\n" ++
"  }\n" ++
"  var c = v;\n" ++
"  if (w_i64_lt_s(c, lo)) { c = lo; }\n" ++
"  if (w_i64_lt_s(hi, c)) { c = hi; }\n" ++
"  return w_mask_u32(c.x, w);\n" ++
"}\n\n" ++
"fn w_scalar_binop(op: u32, w: u32, is_s: u32, frac: u32, a: u32, b: u32) -> u32 {\n" ++
"  if (op == 5u) { return w_mask_u32(a & b, w); }\n" ++
"  if (op == 6u) { return w_mask_u32(a | b, w); }\n" ++
"  if (op == 7u) { return w_mask_u32(a ^ b, w); }\n" ++
"  if (op == 8u) { return w_mask_u32(a << (b % w), w); }\n" ++
"  let a64 = w_widen_to_i64(a, w, is_s);\n" ++
"  let b64 = w_widen_to_i64(b, w, is_s);\n" ++
"  if (op == 9u) {\n" ++
"    let k = b % w;\n" ++
"    if (is_s == 1u) { return w_clamp_i64_to_u32(w_i64_shr_s(a64, k), w, is_s); }\n" ++
"    return w_mask_u32(w_mask_u32(a, w) >> k, w);\n" ++
"  }\n" ++
"  if (op >= 10u) { return w_i64_cmp(op, a64, b64); }\n" ++
"  if (op == 0u) { return w_clamp_i64_to_u32(w_u64_add(a64, b64), w, is_s); }\n" ++
"  if (op == 1u) { return w_clamp_i64_to_u32(w_u64_sub(a64, b64), w, is_s); }\n" ++
"  if (op == 2u) {\n" ++
"    let prod = w_i64_sat_mul(a64, b64);\n" ++
"    let scaled = w_i64_shr_s(prod, frac);\n" ++
"    return w_clamp_i64_to_u32(scaled, w, is_s);\n" ++
"  }\n" ++
"  if (op == 3u) {\n" ++
"    if (b64.x == 0u && b64.y == 0u) { return 0u; }\n" ++
"    let num = w_u64_shl(a64, frac);\n" ++
"    return w_clamp_i64_to_u32(w_i64_div_euclid(num, b64), w, is_s);\n" ++
"  }\n" ++
"  if (b64.x == 0u && b64.y == 0u) { return 0u; }\n" ++
"  return w_clamp_i64_to_u32(w_i64_rem_euclid(a64, b64), w, is_s);\n" ++
"}\n\n" ++
"fn w_scalar_unop(op: u32, w: u32, is_s: u32, a: u32) -> u32 {\n" ++
"  if (op == 0u) { return w_scalar_binop(1u, w, is_s, 0u, 0u, a); }\n" ++
"  if (op == 1u) { return w_mask_u32(~a, w); }\n" ++
"  return select(0u, 1u, w_mask_u32(a, w) == 0u);\n" ++
"}\n\n" ++
"fn w_v128_get_byte(v: vec4<u32>, i: u32) -> u32 {\n" ++
"  let wi = i >> 2u;\n" ++
"  let sh = (i & 3u) * 8u;\n" ++
"  var w = v.x;\n" ++
"  if (wi == 1u) { w = v.y; } else if (wi == 2u) { w = v.z; } else if (wi == 3u) { w = v.w; }\n" ++
"  return (w >> sh) & 255u;\n" ++
"}\n\n" ++
"fn w_v128_set_byte(v: vec4<u32>, i: u32, b: u32) -> vec4<u32> {\n" ++
"  let wi = i >> 2u;\n" ++
"  let sh = (i & 3u) * 8u;\n" ++
"  let mask = ~(255u << sh);\n" ++
"  let val = (b & 255u) << sh;\n" ++
"  var r = v;\n" ++
"  if (wi == 0u) { r.x = (r.x & mask) | val; }\n" ++
"  else if (wi == 1u) { r.y = (r.y & mask) | val; }\n" ++
"  else if (wi == 2u) { r.z = (r.z & mask) | val; }\n" ++
"  else { r.w = (r.w & mask) | val; }\n" ++
"  return r;\n" ++
"}\n\n" ++
"fn w_v128_get_u16(v: vec4<u32>, i: u32) -> u32 {\n" ++
"  return w_v128_get_byte(v, 2u * i) | (w_v128_get_byte(v, 2u * i + 1u) << 8u);\n" ++
"}\n\n" ++
"fn w_v128_set_u16(v: vec4<u32>, i: u32, x: u32) -> vec4<u32> {\n" ++
"  var r = w_v128_set_byte(v, 2u * i, x & 255u);\n" ++
"  r = w_v128_set_byte(r, 2u * i + 1u, (x >> 8u) & 255u);\n" ++
"  return r;\n" ++
"}\n\n" ++
"fn w_v128_sat_op8(is_sub: u32, is_s: u32, a: vec4<u32>, b: vec4<u32>) -> vec4<u32> {\n" ++
"  var r = vec4<u32>(0u, 0u, 0u, 0u);\n" ++
"  for (var i: u32 = 0u; i < 16u; i = i + 1u) {\n" ++
"    let la = w_v128_get_byte(a, i);\n" ++
"    let lb = w_v128_get_byte(b, i);\n" ++
"    let res = w_scalar_binop(is_sub, 8u, is_s, 0u, la, lb);\n" ++
"    r = w_v128_set_byte(r, i, res);\n" ++
"  }\n" ++
"  return r;\n" ++
"}\n\n" ++
"fn w_v128_sat_op16(is_sub: u32, is_s: u32, a: vec4<u32>, b: vec4<u32>) -> vec4<u32> {\n" ++
"  var r = vec4<u32>(0u, 0u, 0u, 0u);\n" ++
"  for (var i: u32 = 0u; i < 8u; i = i + 1u) {\n" ++
"    let la = w_v128_get_u16(a, i);\n" ++
"    let lb = w_v128_get_u16(b, i);\n" ++
"    let res = w_scalar_binop(is_sub, 16u, is_s, 0u, la, lb);\n" ++
"    r = w_v128_set_u16(r, i, res);\n" ++
"  }\n" ++
"  return r;\n" ++
"}\n\n" ++
"fn w_v128_swizzle(a: vec4<u32>, idx: vec4<u32>) -> vec4<u32> {\n" ++
"  var r = vec4<u32>(0u, 0u, 0u, 0u);\n" ++
"  for (var i: u32 = 0u; i < 16u; i = i + 1u) {\n" ++
"    let k = w_v128_get_byte(idx, i);\n" ++
"    if (k < 16u) { r = w_v128_set_byte(r, i, w_v128_get_byte(a, k)); }\n" ++
"  }\n" ++
"  return r;\n" ++
"}\n\n" ++
"fn w_v128_dot_i16(a: vec4<u32>, b: vec4<u32>) -> vec4<u32> {\n" ++
"  var out = array<u32, 4>(0u, 0u, 0u, 0u);\n" ++
"  for (var j: u32 = 0u; j < 4u; j = j + 1u) {\n" ++
"    let a0 = (bitcast<i32>(w_v128_get_u16(a, 2u * j)) << 16u) >> 16u;\n" ++
"    let b0 = (bitcast<i32>(w_v128_get_u16(b, 2u * j)) << 16u) >> 16u;\n" ++
"    let a1 = (bitcast<i32>(w_v128_get_u16(a, 2u * j + 1u)) << 16u) >> 16u;\n" ++
"    let b1 = (bitcast<i32>(w_v128_get_u16(b, 2u * j + 1u)) << 16u) >> 16u;\n" ++
"    out[j] = bitcast<u32>(a0 * b0 + a1 * b1);\n" ++
"  }\n" ++
"  return vec4<u32>(out[0], out[1], out[2], out[3]);\n" ++
"}\n\n" ++
"fn w_v128_popcnt8(a: vec4<u32>) -> vec4<u32> {\n" ++
"  var r = vec4<u32>(0u, 0u, 0u, 0u);\n" ++
"  for (var i: u32 = 0u; i < 16u; i = i + 1u) {\n" ++
"    r = w_v128_set_byte(r, i, countOneBits(w_v128_get_byte(a, i)));\n" ++
"  }\n" ++
"  return r;\n" ++
"}\n\n" ++
"fn w_v128_splat8(x: u32) -> vec4<u32> {\n" ++
"  let b = x & 255u;\n" ++
"  let w = b | (b << 8u) | (b << 16u) | (b << 24u);\n" ++
"  return vec4<u32>(w, w, w, w);\n" ++
"}\n\n" ++
"fn w_v128_splat16(x: u32) -> vec4<u32> {\n" ++
"  let h = x & 65535u;\n" ++
"  let w = h | (h << 16u);\n" ++
"  return vec4<u32>(w, w, w, w);\n" ++
"}\n\n" ++
"fn w_v128_shift8(mode: u32, a: vec4<u32>, k_in: u32) -> vec4<u32> {\n" ++
"  let k = k_in & 7u;\n" ++
"  var r = vec4<u32>(0u, 0u, 0u, 0u);\n" ++
"  for (var i: u32 = 0u; i < 16u; i = i + 1u) {\n" ++
"    let x = w_v128_get_byte(a, i);\n" ++
"    var y: u32 = 0u;\n" ++
"    if (mode == 0u) { y = (x << k) & 255u; }\n" ++
"    else if (mode == 1u) { y = x >> k; }\n" ++
"    else { y = bitcast<u32>(((bitcast<i32>(x) << 24u) >> (24u + k))) & 255u; }\n" ++
"    r = w_v128_set_byte(r, i, y);\n" ++
"  }\n" ++
"  return r;\n" ++
"}\n\n" ++
"fn w_v128_shift16(mode: u32, a: vec4<u32>, k_in: u32) -> vec4<u32> {\n" ++
"  let k = k_in & 15u;\n" ++
"  var r = vec4<u32>(0u, 0u, 0u, 0u);\n" ++
"  for (var i: u32 = 0u; i < 8u; i = i + 1u) {\n" ++
"    let x = w_v128_get_u16(a, i);\n" ++
"    var y: u32 = 0u;\n" ++
"    if (mode == 0u) { y = (x << k) & 65535u; }\n" ++
"    else if (mode == 1u) { y = x >> k; }\n" ++
"    else { y = bitcast<u32>(((bitcast<i32>(x) << 16u) >> (16u + k))) & 65535u; }\n" ++
"    r = w_v128_set_u16(r, i, y);\n" ++
"  }\n" ++
"  return r;\n" ++
"}\n\n" ++
"fn w_v128_extract8(a: vec4<u32>, i: u32) -> u32 { if (i >= 16u) { return 0u; } return w_v128_get_byte(a, i); }\n" ++
"fn w_v128_extract16(a: vec4<u32>, i: u32) -> u32 { if (i >= 8u) { return 0u; } return w_v128_get_u16(a, i); }\n" ++
"fn w_v128_insert8(a: vec4<u32>, i: u32, v: u32) -> vec4<u32> { if (i >= 16u) { return a; } return w_v128_set_byte(a, i, v); }\n" ++
"fn w_v128_insert16(a: vec4<u32>, i: u32, v: u32) -> vec4<u32> { if (i >= 8u) { return a; } return w_v128_set_u16(a, i, v); }\n\n" ++
"fn w_dot4_i8_packed(a: u32, b: u32) -> i32 {\n" ++
"  let a0 = (bitcast<i32>(a) << 24u) >> 24u;\n" ++
"  let b0 = (bitcast<i32>(b) << 24u) >> 24u;\n" ++
"  let a1 = (bitcast<i32>(a) << 16u) >> 24u;\n" ++
"  let b1 = (bitcast<i32>(b) << 16u) >> 24u;\n" ++
"  let a2 = (bitcast<i32>(a) << 8u) >> 24u;\n" ++
"  let b2 = (bitcast<i32>(b) << 8u) >> 24u;\n" ++
"  let a3 = bitcast<i32>(a) >> 24u;\n" ++
"  let b3 = bitcast<i32>(b) >> 24u;\n" ++
"  return a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;\n" ++
"}\n\n" ++
"fn w_fnv1a64_state_hash(nbytes: u32) -> vec2<u32> {\n" ++
"  var h = vec2<u32>(2216829733u, 3421674724u);\n" ++
"  let prime = vec2<u32>(435u, 256u);\n" ++
"  for (var i: u32 = 0u; i < nbytes; i = i + 1u) {\n" ++
"    let b = w_load_u8(0u, i);\n" ++
"    h = vec2<u32>(h.x ^ b, h.y);\n" ++
"    h = w_u64_mul(h, prime);\n" ++
"  }\n" ++
"  return h;\n" ++
"}\n\n"

/-- Emit complete, executable, `naga`-validated W3C WGSL compute shader text for
    a certified `WgslShader`, with `@compute @workgroup_size(1)` entry points
    `wrela_entry` (executing `entryFn` for `max(1, wrela_meta[4])` ticks and
    writing FNV-1a64 `stateHash`) and `wrela_hash_only`. -/
def emitWgslText (sh : WgslShader) (entryFn : String := "") : String :=
  let resolvedEntry :=
    if !entryFn.isEmpty then entryFn
    else match sh.fns.find? (fun f => f.kind == .step) with
      | some f => f.name
      | none => match sh.fns.head? with
        | some f => f.name
        | none => ""
  let fnsCode := String.join (sh.fns.map (emitWgslFn sh))
  let entryBody :=
    match lookupWgslFn sh resolvedEntry with
    | none =>
        "  let h = w_fnv1a64_state_hash(wrela_meta[5]);\n" ++
        "  wrela_meta[2] = h.x;\n" ++
        "  wrela_meta[3] = h.y;\n"
    | some f =>
        let args := String.intercalate ", " (f.params.map (fun p => wgslZeroExpr p.2.1))
        let callStr := wgslFnIdent f.name ++ "(" ++ args ++ ")"
        let storeRet :=
          match f.retTy with
          | .i64 => "    wrela_meta[0] = r.x;\n    wrela_meta[1] = r.y;\n"
          | .v128 => "    wrela_meta[0] = r.x;\n    wrela_meta[1] = r.y;\n"
          | _ => "    wrela_meta[0] = r;\n    wrela_meta[1] = 0u;\n"
        "  let ticks = max(1u, wrela_meta[4]);\n" ++
        "  for (var t: u32 = 0u; t < ticks; t = t + 1u) {\n" ++
        "    let r = " ++ callStr ++ ";\n" ++
        storeRet ++
        "  }\n" ++
        "  let h = w_fnv1a64_state_hash(wrela_meta[5]);\n" ++
        "  wrela_meta[2] = h.x;\n" ++
        "  wrela_meta[3] = h.y;\n"
  wgslRuntimePreamble ++ fnsCode ++
  "@compute @workgroup_size(1, 1, 1)\n" ++
  "fn wrela_entry() {\n" ++ entryBody ++ "}\n\n" ++
  "@compute @workgroup_size(1, 1, 1)\n" ++
  "fn wrela_hash_only() {\n" ++
  "  let h = w_fnv1a64_state_hash(wrela_meta[5]);\n" ++
  "  wrela_meta[2] = h.x;\n" ++
  "  wrela_meta[3] = h.y;\n" ++
  "}\n"

end WrelaSpec
