/-
  WrelaSpec.CompileDev — the certified Dev compiler (`compileDev`)
  from core programs to audit modules, plus its scoped soundness
  theorem for the straight-line scalar fragment (`DevExpr`).

  `compileDev` is total on all core programs: constructs outside
  the certified fragment compile to trapping/placeholder bodies.
  `compileDev_sound` certifies the fragment consisting of a single
  pure function returning a `DevExpr` (literals, parameter locals,
  and the scalar operators in `DevBinOp`/`DevUnOp` — exactly the
  operators whose core saturating/masked semantics agree with the
  wrapping Wasm audit semantics; `add`/`sub`/`mul`/`div`/`rem`,
  loads, stores, calls and control flow are outside the fragment).
-/
import WrelaSpec.Eval
import WrelaSpec.WasmAudit
import WrelaSpec.WasmEncode

namespace WrelaSpec

/-- Core type to audit value type (non-scalar types default to
    i32; the certified fragment only uses i32/i64/v128). -/
def tyToWTy : Ty → WTy
  | .i32 => .i32
  | .i64 => .i64
  | .v128 => .v128
  | _ => .i32

/-- Audit value type to the corresponding core type. -/
def coreTy : WTy → Ty
  | .i32 => .i32
  | .i64 => .i64
  | .v128 => .v128

theorem tyToWTy_coreTy (t : WTy) : tyToWTy (coreTy t) = t := by
  cases t <;> rfl

/-- Index of a name in a name list (0 when absent). -/
def nameIndex : List String → String → Nat
  | [], _ => 0
  | n :: ns, x => if x == n then 0 else nameIndex ns x + 1

theorem nameIndex_map_fst_getElem :
    ∀ (params : List (String × Ty)) (idx : Nat) (h : idx < params.length),
      (params.map Prod.fst).Nodup →
      nameIndex (params.map Prod.fst) (params[idx]'h).1 = idx := by
  intro params
  induction params with
  | nil => intro idx h; simp at h
  | cons p ps ih =>
      intro idx h hnd
      cases idx with
      | zero =>
          simp [nameIndex]
      | succ idx =>
          have hlen : idx < ps.length := by
            simp only [List.length_cons] at h
            omega
          have hnd' : (ps.map Prod.fst).Nodup :=
            (List.nodup_cons.mp hnd).2
          have hnotin : p.1 ∉ ps.map Prod.fst :=
            (List.nodup_cons.mp hnd).1
          simp only [List.map_cons, List.length_cons] at h ⊢
          have hget : (p :: ps)[idx + 1]'(by omega) = ps[idx]'hlen := rfl
          rw [hget]
          simp only [nameIndex]
          rw [if_neg (by
            simp only [beq_iff_eq]
            intro hcontra
            apply hnotin
            rw [← hcontra]
            exact List.mem_map.mpr ⟨ps[idx]'hlen, List.getElem_mem hlen, rfl⟩)]
          simp [ih idx hlen hnd']

/-- Wasm result of a core value at a given core type. -/
def wasmValOfTy : Ty → Val → WVal
  | .i32, .scalar b => .i32 (BitVec.ofNat 32 b.toNat)
  | .i64, .scalar b => .i64 (BitVec.ofNat 64 b.toNat)
  | .v128, .scalar b => .v128 b
  | .i32, _ => .i32 0
  | .i64, _ => .i64 0
  | .v128, _ => .v128 0
  | _, .scalar b => .i32 (BitVec.ofNat 32 b.toNat)
  | _, _ => .i32 0

theorem wasmValOfTy_ty (ty : Ty) (v : Val) :
    (wasmValOfTy ty v).ty = tyToWTy ty := by
  cases ty <;> cases v <;> rfl

theorem wasmValOfTy_zeroValOfTy (ty : Ty) :
    (wasmValOfTy ty (zeroValOfTy ty)).ty = tyToWTy ty :=
  wasmValOfTy_ty ty _

/-- Map core `Val` arguments to audit arguments, mirroring
    `envOfParams` (missing arguments become typed zeros). -/
def wasmArgsOf : List (String × Ty) → List Val → List WVal
  | [], _ => []
  | (_, t) :: ps, v :: vs => wasmValOfTy t v :: wasmArgsOf ps vs
  | (_, t) :: ps, [] =>
      wasmValOfTy t (zeroValOfTy t) :: wasmArgsOf ps []

theorem wasmArgsOf_map_ty :
    ∀ (params : List (String × Ty)) (args : List Val),
      (wasmArgsOf params args).map WVal.ty =
        params.map (fun p => tyToWTy p.2) := by
  intro params
  induction params with
  | nil => intro args; rfl
  | cons p ps ih =>
      intro args
      cases p with
      | mk n t =>
          cases args with
          | nil =>
              simp only [wasmArgsOf, List.map_cons, ih []]
              rw [wasmValOfTy_ty]
          | cons v vs =>
              simp only [wasmArgsOf, List.map_cons, ih vs]
              rw [wasmValOfTy_ty]

/-! ## The certified Dev expression fragment -/

/-- Binary operators whose core semantics agree with the Wasm
    audit semantics on i32/i64 scalars. -/
inductive DevBinOp where
  | band | bor | bxor | shl | shr | eq | ne | lt | gt | le | ge
  deriving DecidableEq, Repr, Inhabited

/-- Unary operators in the certified fragment. -/
inductive DevUnOp where
  | bnot | lnot
  deriving DecidableEq, Repr, Inhabited

def devBinOpCore : DevBinOp → BinOp
  | .band => .band
  | .bor => .bor
  | .bxor => .bxor
  | .shl => .shl
  | .shr => .shr
  | .eq => .eq
  | .ne => .ne
  | .lt => .lt
  | .gt => .gt
  | .le => .le
  | .ge => .ge

def devUnOpCore : DevUnOp → UnOp
  | .bnot => .bnot
  | .lnot => .lnot

/-- Straight-line Dev expressions: literals, parameter locals,
    and the operators above. -/
inductive DevExpr where
  | lit (ty : WTy) (v : BitVec 128)
  | var (idx : Nat)
  | binop (ty : WTy) (op : DevBinOp) (a b : DevExpr)
  | unop (ty : WTy) (op : DevUnOp) (a : DevExpr)
  deriving Repr

/-- Result type of a Dev binary operation (comparisons yield i32,
    matching both the core 0/1 result and the Wasm i32 result). -/
def devBinResultTy (ty : WTy) (op : DevBinOp) : WTy :=
  match op with
  | .eq | .ne | .lt | .gt | .le | .ge => .i32
  | _ => ty

/-- Result type of a Dev unary operation (`lnot` yields i32). -/
def devUnResultTy (ty : WTy) (op : DevUnOp) : WTy :=
  match ty, op with
  | _, .lnot => .i32
  | _, .bnot => ty

/-- Static result type of a Dev expression. -/
def devTy (params : List (String × Ty)) : DevExpr → WTy
  | .lit ty _ => ty
  | .var idx => tyToWTy (params.getD idx ("", Ty.i32)).2
  | .binop ty op _ _ => devBinResultTy ty op
  | .unop ty op _ => devUnResultTy ty op

/-- Embed a Dev expression into the core IR (parameter `idx`
    becomes a variable reference to the `idx`-th parameter name). -/
def devToCore (params : List (String × Ty)) : DevExpr → CoreExpr
  | .lit ty v => .lit (coreTy ty) v
  | .var idx => .var (params.getD idx ("", Ty.i32)).1
  | .binop ty op a b =>
      .binop (coreTy ty) (devBinOpCore op)
        (devToCore params a) (devToCore params b)
  | .unop ty op a =>
      .unop (coreTy ty) (devUnOpCore op) (devToCore params a)

/-- The single-function core program of the fragment. -/
def devProg (params : List (String × Ty)) (de : DevExpr) : CoreProg where
  fns := [⟨"main", FnKind.pure, false, params, [], [],
    .returnStmt (devToCore params de), coreTy (devTy params de)⟩]
  tableBytes := ofBytesList []

/-! ## Compilation (total, on all core programs) -/

/-- Wasm instruction for a Dev binary operator. -/
def devBinInstr (ty : WTy) (op : DevBinOp) : AuditInstr :=
  match ty, op with
  | .i32, .band => .i32And
  | .i32, .bor => .i32Or
  | .i32, .bxor => .i32Xor
  | .i32, .shl => .i32Shl
  | .i32, .shr => .i32ShrS
  | .i32, .eq => .i32Eq
  | .i32, .ne => .i32Ne
  | .i32, .lt => .i32LtS
  | .i32, .gt => .i32GtS
  | .i32, .le => .i32LeS
  | .i32, .ge => .i32GeS
  | .i64, .band => .i64And
  | .i64, .bor => .i64Or
  | .i64, .bxor => .i64Xor
  | .i64, .shl => .i64Shl
  | .i64, .shr => .i64ShrS
  | .i64, .eq => .i64Eq
  | .i64, .ne => .i64Ne
  | .i64, .lt => .i64LtS
  | .i64, .gt => .i64GtS
  | .i64, .le => .i64LeS
  | .i64, .ge => .i64GeS
  | .v128, _ => .unreachable

/-- Wasm instructions for a Dev unary operator. -/
def devUnInstrs (ty : WTy) (op : DevUnOp) : List AuditInstr :=
  match ty, op with
  | .i32, .bnot => [.i32Const (BitVec.allOnes 32), .i32Xor]
  | .i64, .bnot => [.i64Const (BitVec.allOnes 64), .i64Xor]
  | .v128, .bnot => [.unreachable]
  | .i32, .lnot => [.i32Eqz]
  | .i64, .lnot => [.i64Eqz]
  | .v128, .lnot => [.unreachable]

/-- Compile a Dev expression to audit instructions. -/
def compileDevExpr (params : List (String × Ty)) : DevExpr → List AuditInstr
  | .lit .i32 v => [.i32Const (BitVec.ofNat 32 v.toNat)]
  | .lit .i64 v => [.i64Const (BitVec.ofNat 64 v.toNat)]
  | .lit .v128 v => [.v128Const v]
  | .var idx => [.localGet idx]
  | .binop ty op a b =>
      compileDevExpr params a ++ compileDevExpr params b ++
        [devBinInstr ty op]
  | .unop ty op a =>
      compileDevExpr params a ++ devUnInstrs ty op

/-- Wasm instruction for a general core binary operator
    (total; operators outside the fragment map to wrapping
    instructions or placeholders). -/
def coreBinInstr (ty : Ty) (op : BinOp) : AuditInstr :=
  match tyToWTy ty, op with
  | .i32, .add => .i32Add
  | .i32, .sub => .i32Sub
  | .i32, .mul => .i32Mul
  | .i32, .band => .i32And
  | .i32, .bor => .i32Or
  | .i32, .bxor => .i32Xor
  | .i32, .shl => .i32Shl
  | .i32, .shr => .i32ShrS
  | .i64, .add => .i64Add
  | .i64, .sub => .i64Sub
  | .i64, .mul => .i64Mul
  | .i64, .band => .i64And
  | .i64, .bor => .i64Or
  | .i64, .bxor => .i64Xor
  | .i64, .shl => .i64Shl
  | .i64, .shr => .i64ShrS
  | .i64, .eq => .i64Eq
  | .i64, .ne => .i64Ne
  | .i64, .lt => .i64LtS
  | .i64, .gt => .i64GtS
  | .i64, .le => .i64LeS
  | .i64, .ge => .i64GeS
  | .i32, .eq => .i32Eq
  | .i32, .ne => .i32Ne
  | .i32, .lt => .i32LtS
  | .i32, .gt => .i32GtS
  | .i32, .le => .i32LeS
  | .i32, .ge => .i32GeS
  | _, _ => .unreachable

/-- Wasm instructions for a general core unary operator. -/
def coreUnInstrs (ty : Ty) (op : UnOp) : List AuditInstr :=
  match tyToWTy ty, op with
  | .i32, .bnot => [.i32Const (BitVec.allOnes 32), .i32Xor]
  | .i64, .bnot => [.i64Const (BitVec.allOnes 64), .i64Xor]
  | .v128, .bnot => [.unreachable]
  | .i32, .lnot => [.i32Eqz]
  | .i64, .lnot => [.i64Eqz]
  | _, _ => [.unreachable]

mutual
/-- Compile a general core expression (total; constructs outside
    the Dev fragment compile to placeholder instructions). -/
def compileCoreExpr (names : List String) : CoreExpr → List AuditInstr
  | .lit ty v =>
      match tyToWTy ty with
      | .i32 => [.i32Const (BitVec.ofNat 32 v.toNat)]
      | .i64 => [.i64Const (BitVec.ofNat 64 v.toNat)]
      | .v128 => [.v128Const v]
  | .var name => [.localGet (nameIndex names name % 4294967296)]
  | .binop ty op a b =>
      compileCoreExpr names a ++ compileCoreExpr names b ++
        [coreBinInstr ty op]
  | .unop ty op a =>
      compileCoreExpr names a ++ coreUnInstrs ty op
  | .loadE _ _ _ => [.unreachable]
  | .sizeOfE ty => [.i32Const (BitVec.ofNat 32 ty.sizeOf)]
  | .alignOfE ty => [.i32Const (BitVec.ofNat 32 ty.alignOf)]
  | .offsetOfE fs idx =>
      [.i32Const (BitVec.ofNat 32 ((offsetOf fs idx).getD 0))]
  | .laneE _ a b =>
      compileCoreExpr names a ++ compileCoreExpr names b ++
        [.unreachable]
  | .castE _ a => compileCoreExpr names a ++ [.unreachable]
  | .enumMk _ _ _ => [.unreachable]
  | .structMk _ _ => [.unreachable]

/-- Compile a general core expression list. -/
def compileCoreList (names : List String) : ExprList → List AuditInstr
  | .nil => []
  | .cons e rest => compileCoreExpr names e ++ compileCoreList names rest
end

/-- Compile a general core statement (total; control flow and
    effectful statements compile to traps — outside the certified
    fragment). -/
def compileStmtCore (names : List String) : CoreStmt → List AuditInstr
  | .skip => []
  | .seq a b => compileStmtCore names a ++ compileStmtCore names b
  | .assign name e =>
      compileCoreExpr names e ++
        [.localSet (nameIndex names name % 4294967296)]
  | .returnStmt e => compileCoreExpr names e
  | _ => [.unreachable]

/-- The Dev compiler: core program to audit module. Total by
    construction; canonical section layout via `encodeWasm`. -/
def compileDev (prog : CoreProg) : AuditModule where
  types := prog.fns.map (fun f =>
    (f.params.map (fun p => tyToWTy p.2), [tyToWTy f.retTy]))
  funcTypeIdx := List.range prog.fns.length
  funcLocals := prog.fns.map (fun f => f.locals.map (fun p => tyToWTy p.2))
  funcBodies := prog.fns.map (fun f =>
    compileStmtCore (f.params.map Prod.fst ++ f.locals.map Prod.fst) f.body)
  memPages := 1
  globals := []
  exports := ((List.range prog.fns.length).zip prog.fns).map
    (fun p => (p.2.name, p.1))
  dataSegs := []

/-- `compileDev` is total: it produces an audit module for every
    core program (certification of behaviour is `compileDev_sound`
    on the Dev fragment). -/
theorem compileDev_total (prog : CoreProg) :
    ∃ m : AuditModule, compileDev prog = m :=
  ⟨compileDev prog, rfl⟩


/-- Core evaluation of a Dev expression (scalar fragment). -/
def devCoreVal (params : List (String × Ty)) (args : List Val) :
    DevExpr → Option Val
  | .lit ty v => Val.ofTy (coreTy ty) v
  | .var idx =>
      envLookup (envOfParams params args) (params.getD idx ("", Ty.i32)).1
  | .binop ty op a b =>
      match devCoreVal params args a, devCoreVal params args b with
      | some (.scalar ba), some (.scalar bb) =>
          some (.scalar (evalBinop (coreTy ty) (devBinOpCore op) ba bb).1)
      | _, _ => none
  | .unop ty op a =>
      match devCoreVal params args a with
      | some (.scalar ba) =>
          some (.scalar (evalUnop (coreTy ty) (devUnOpCore op) ba).1)
      | _ => none

theorem evalExpr_devToCore (params : List (String × Ty)) (args : List Val)
    (kind : FnKind) (slices : List SliceRef) (mem : Mem) :
    ∀ (de : DevExpr) (v : Val),
      devCoreVal params args de = some v →
      ∃ c, evalExpr kind slices (envOfParams params args) mem
        (devToCore params de) = some (v, c) := by
  intro de
  induction de with
  | lit ty v =>
      intro w h
      simp only [devCoreVal] at h
      exact ⟨0, by simp [devToCore, evalExpr, h]⟩
  | var idx =>
      intro w h
      simp only [devCoreVal, List.getD_eq_getElem?_getD] at h
      exact ⟨0, by simp [devToCore, evalExpr, h]⟩
  | binop ty op a b iha ihb =>
      intro w h
      cases ha : devCoreVal params args a with
      | none => simp [devCoreVal, ha] at h
      | some va =>
          cases hb : devCoreVal params args b with
          | none => simp [devCoreVal, ha, hb] at h
          | some vb =>
              obtain ⟨ca, hca⟩ := iha va ha
              obtain ⟨cb, hcb⟩ := ihb vb hb
              cases va with
              | scalar ba =>
                  cases vb with
                  | scalar bb =>
                      simp only [devCoreVal, ha, hb, Option.some.injEq] at h
                      refine ⟨ca ||| cb |||
                        (evalBinop (coreTy ty) (devBinOpCore op) ba bb).2, ?_⟩
                      simp only [devToCore, evalExpr, hca, hcb, scalarOf]
                      rw [← h]
                  | structVal fs => simp [devCoreVal, ha, hb] at h
                  | enumVal tg pl => simp [devCoreVal, ha, hb] at h
                  | voidVal => simp [devCoreVal, ha, hb] at h
              | structVal fs => simp [devCoreVal, ha, hb] at h
              | enumVal tg pl => simp [devCoreVal, ha, hb] at h
              | voidVal => simp [devCoreVal, ha, hb] at h
  | unop ty op a ih =>
      intro w h
      cases ha : devCoreVal params args a with
      | none => simp [devCoreVal, ha] at h
      | some va =>
          obtain ⟨ca, hca⟩ := ih va ha
          cases va with
          | scalar ba =>
              simp only [devCoreVal, ha, Option.some.injEq] at h
              refine ⟨ca ||| (evalUnop (coreTy ty) (devUnOpCore op) ba).2, ?_⟩
              simp only [devToCore, evalExpr, hca, scalarOf, Option.map_some]
              rw [← h]
          | structVal fs => simp [devCoreVal, ha] at h
          | enumVal tg pl => simp [devCoreVal, ha] at h
          | voidVal => simp [devCoreVal, ha] at h

theorem envLookup_cons_ne (n : String) (v : Val) (env : Env) (x : String)
    (h : (n == x) = false) :
    envLookup ((n, v) :: env) x = envLookup env x := by
  simp [envLookup, List.find?_cons, h]

/-- Parameter lookup through `envOfParams`. -/
theorem envOfParams_lookup_getD :
    ∀ (params : List (String × Ty)) (args : List Val) (idx : Nat),
      idx < params.length →
      params.length ≤ args.length →
      (params.map Prod.fst).Nodup →
      envLookup (envOfParams params args)
          (params.getD idx ("", Ty.i32)).1 =
        args.getD idx (zeroValOfTy (params.getD idx ("", Ty.i32)).2) := by
  intro params
  induction params with
  | nil =>
      intro args idx hi
      simp at hi
  | cons p ps ih =>
      intro args idx hi hargs hnd
      cases args with
      | nil =>
          simp at hargs
      | cons v vs =>
          have hnd' : (ps.map Prod.fst).Nodup :=
            (List.nodup_cons.mp hnd).2
          have hnotin : p.1 ∉ ps.map Prod.fst :=
            (List.nodup_cons.mp hnd).1
          cases idx with
          | zero =>
              simp [envOfParams, envLookup]
          | succ idx =>
              have hi' : idx < ps.length := by
                simp only [List.length_cons] at hi
                omega
              have hargs' : ps.length ≤ vs.length := by
                simp only [List.length_cons] at hargs
                omega
              have hget : (p :: ps).getD (idx + 1) ("", Ty.i32) =
                  ps.getD idx ("", Ty.i32) := rfl
              have hmem : (ps.getD idx ("", Ty.i32)).1 ∈ ps.map Prod.fst := by
                rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi']
                exact List.mem_map.mpr
                  ⟨ps[idx]'hi', List.getElem_mem hi', rfl⟩
              have hne : (p.1 == (ps.getD idx ("", Ty.i32)).1) = false := by
                simp only [← Bool.not_eq_true, beq_iff_eq]
                intro hcontra
                apply hnotin
                rw [hcontra]
                exact hmem
              rw [hget]
              simp only [envOfParams]
              rw [envLookup_cons_ne _ _ _ _ hne]
              exact ih vs idx hi' hargs' hnd'

/-- All variable indices of a Dev expression are in range. -/
def devVarBound (params : List (String × Ty)) : DevExpr → Bool
  | .lit _ _ => true
  | .var idx => idx < params.length
  | .binop _ _ a b => devVarBound params a && devVarBound params b
  | .unop _ _ a => devVarBound params a

/-- The general core compiler agrees with the Dev compiler on
    embedded Dev expressions. -/
theorem compileCoreExpr_devToCore (params : List (String × Ty))
    (hnd : (params.map Prod.fst).Nodup)
    (hlen : params.length < 4294967296) :
    ∀ (de : DevExpr), devVarBound params de = true →
      compileCoreExpr (params.map Prod.fst) (devToCore params de) =
        compileDevExpr params de := by
  intro de
  induction de with
  | lit ty v =>
      intro _
      cases ty <;> rfl
  | var idx =>
      intro hvb
      have hi : idx < params.length := of_decide_eq_true hvb
      have hget : (params.getD idx ("", Ty.i32)).1 = (params[idx]'hi).1 := by
        rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi]
        rfl
      simp only [devToCore, compileCoreExpr, compileDevExpr, hget,
        nameIndex_map_fst_getElem params idx hi hnd,
        Nat.mod_eq_of_lt (by omega : idx < 4294967296)]
  | binop ty op a b iha ihb =>
      intro hvb
      have h2 : devVarBound params a = true ∧ devVarBound params b = true := by
        simpa [devVarBound] using hvb
      simp only [devToCore, compileCoreExpr, compileDevExpr, iha h2.1, ihb h2.2]
      cases ty <;> cases op <;> rfl
  | unop ty op a ih =>
      intro hvb
      simp only [devToCore, compileCoreExpr, compileDevExpr, ih hvb]
      cases ty <;> cases op <;> rfl



/-! ## Scalar binop/unop correspondences (core ≡ Wasm) -/

theorem ofNat128_toNat_of_lt32 (a : BitVec 32) :
    (BitVec.setWidth 128 a).toNat = a.toNat := by
  simp [BitVec.toNat_setWidth,
    Nat.mod_eq_of_lt (show a.toNat < 2 ^ 128 by have h := a.isLt; omega)]

theorem ofNat128_toNat_of_lt64 (a : BitVec 64) :
    (BitVec.setWidth 128 a).toNat = a.toNat := by
  simp [BitVec.toNat_setWidth,
    Nat.mod_eq_of_lt (show a.toNat < 2 ^ 128 by have h := a.isLt; omega)]

theorem toIntOf_i32_widen (a : BitVec 32) :
    Val.toIntOf Ty.i32 (BitVec.setWidth 128 a) = WVal.s32 a := by
  simp [Val.toIntOf, Val.toSigned, WVal.s32, Val.maskToWidth, Ty.scalarWidth,
    Ty.isSigned, BitVec.toNat_ofNat, ofNat128_toNat_of_lt32 a,
    Nat.mod_eq_of_lt a.isLt,
    Nat.mod_eq_of_lt (show a.toNat < 2 ^ 128 by have h := a.isLt; omega)]

theorem toIntOf_i64_widen (a : BitVec 64) :
    Val.toIntOf Ty.i64 (BitVec.setWidth 128 a) = WVal.s64 a := by
  simp [Val.toIntOf, Val.toSigned, WVal.s64, Val.maskToWidth, Ty.scalarWidth,
    Ty.isSigned, BitVec.toNat_ofNat, ofNat128_toNat_of_lt64 a,
    Nat.mod_eq_of_lt a.isLt,
    Nat.mod_eq_of_lt (show a.toNat < 2 ^ 128 by have h := a.isLt; omega)]

theorem s32_injective (a b : BitVec 32) (h : WVal.s32 a = WVal.s32 b) :
    a = b := by
  apply BitVec.eq_of_toNat_eq
  have ha := a.isLt
  have hb := b.isLt
  by_cases h1 : a.toNat < 2 ^ 31 <;> by_cases h2 : b.toNat < 2 ^ 31 <;>
    simp [WVal.s32, h1, h2] at h <;> omega

theorem s64_injective (a b : BitVec 64) (h : WVal.s64 a = WVal.s64 b) :
    a = b := by
  apply BitVec.eq_of_toNat_eq
  have ha := a.isLt
  have hb := b.isLt
  by_cases h1 : a.toNat < 2 ^ 63 <;> by_cases h2 : b.toNat < 2 ^ 63 <;>
    simp [WVal.s64, h1, h2] at h <;> omega

theorem int_ediv_pow_in_range (B a : Int) (k : Nat)
    (hB : 0 < B) (h1 : -B ≤ a) (h2 : a ≤ B - 1) :
    -B ≤ a / 2 ^ k ∧ a / 2 ^ k ≤ B - 1 := by
  have hP : (1 : Int) ≤ 2 ^ k := by
    have h0 : (0 : Int) < 2 ^ k := Int.pow_pos (by decide)
    omega
  have hP0 : (0 : Int) < 2 ^ k := Int.pow_pos (by decide)
  constructor
  · apply Int.le_ediv_of_mul_le hP0
    calc (-B) * 2 ^ k ≤ (-B) * 1 :=
          Int.mul_le_mul_of_nonpos_left (by omega) hP
      _ ≤ a := by simpa using h1
  · apply Int.ediv_le_of_le_mul hP0
    calc a ≤ B - 1 := h2
      _ = (B - 1) * 1 := by simp
      _ ≤ (B - 1) * 2 ^ k := by
          by_cases hB1 : B - 1 = 0
          · simp [hB1]
          · exact (Int.mul_le_mul_left (by omega)).mpr hP

theorem mod_2_32_128 (x : Nat) :
    x % 4294967296 % 340282366920938463463374607431768211456 = x % 4294967296 :=
  Nat.mod_eq_of_lt (by
    have h := Nat.mod_lt x (show 0 < 2 ^ 32 by decide); omega)

theorem mod_2_64_128 (x : Nat) :
    x % 18446744073709551616 % 340282366920938463463374607431768211456 =
      x % 18446744073709551616 :=
  Nat.mod_eq_of_lt (by
    have h := Nat.mod_lt x (show 0 < 2 ^ 64 by decide); omega)

theorem evalBinop_i32_band (a b : BitVec 32) :
    (evalBinop Ty.i32 BinOp.band (BitVec.setWidth 128 a)
      (BitVec.setWidth 128 b)).1 =
      BitVec.ofNat 128 (a &&& b).toNat := by
  apply BitVec.eq_of_toNat_eq
  have hlt : a.toNat &&& b.toNat < 4294967296 := by
    have h1 := Nat.and_le_left (n := a.toNat) (m := b.toNat)
    have h2 := a.isLt
    omega
  simp [evalBinop, Ty.scalarWidth, Val.maskToWidth, BitVec.toNat_and,
    ofNat128_toNat_of_lt32 a, ofNat128_toNat_of_lt32 b,
    Nat.mod_eq_of_lt (show a.toNat < 2 ^ 128 by have h := a.isLt; omega),
    Nat.mod_eq_of_lt (show b.toNat < 2 ^ 128 by have h := b.isLt; omega),
    Nat.mod_eq_of_lt (by have h1 := Nat.and_le_left (n := a.toNat) (m := b.toNat); have h2 := a.isLt; omega),
    Nat.mod_eq_of_lt (a &&& b).isLt, mod_2_32_128]
  omega

theorem evalBinop_i64_band (a b : BitVec 64) :
    (evalBinop Ty.i64 BinOp.band (BitVec.setWidth 128 a)
      (BitVec.setWidth 128 b)).1 =
      BitVec.ofNat 128 (a &&& b).toNat := by
  apply BitVec.eq_of_toNat_eq
  have hlt : a.toNat &&& b.toNat < 18446744073709551616 := by
    have h1 := Nat.and_le_left (n := a.toNat) (m := b.toNat)
    have h2 := a.isLt
    omega
  simp [evalBinop, Ty.scalarWidth, Val.maskToWidth, BitVec.toNat_and,
    ofNat128_toNat_of_lt64 a, ofNat128_toNat_of_lt64 b,
    Nat.mod_eq_of_lt (show a.toNat < 2 ^ 128 by have h := a.isLt; omega),
    Nat.mod_eq_of_lt (show b.toNat < 2 ^ 128 by have h := b.isLt; omega),
    Nat.mod_eq_of_lt (by have h1 := Nat.and_le_left (n := a.toNat) (m := b.toNat); have h2 := a.isLt; omega),
    Nat.mod_eq_of_lt (a &&& b).isLt, mod_2_64_128]
  omega

theorem evalBinop_i32_bor (a b : BitVec 32) :
    (evalBinop Ty.i32 BinOp.bor (BitVec.setWidth 128 a)
      (BitVec.setWidth 128 b)).1 =
      BitVec.ofNat 128 (a ||| b).toNat := by
  apply BitVec.eq_of_toNat_eq
  simp [evalBinop, Ty.scalarWidth, Val.maskToWidth, BitVec.toNat_or,
    ofNat128_toNat_of_lt32 a, ofNat128_toNat_of_lt32 b,
    Nat.mod_eq_of_lt (show a.toNat < 2 ^ 128 by have h := a.isLt; omega),
    Nat.mod_eq_of_lt (show b.toNat < 2 ^ 128 by have h := b.isLt; omega),
    Nat.mod_eq_of_lt (Nat.or_lt_two_pow a.isLt b.isLt),
    Nat.mod_eq_of_lt (a ||| b).isLt, mod_2_32_128]

theorem evalBinop_i64_bor (a b : BitVec 64) :
    (evalBinop Ty.i64 BinOp.bor (BitVec.setWidth 128 a)
      (BitVec.setWidth 128 b)).1 =
      BitVec.ofNat 128 (a ||| b).toNat := by
  apply BitVec.eq_of_toNat_eq
  simp [evalBinop, Ty.scalarWidth, Val.maskToWidth, BitVec.toNat_or,
    ofNat128_toNat_of_lt64 a, ofNat128_toNat_of_lt64 b,
    Nat.mod_eq_of_lt (show a.toNat < 2 ^ 128 by have h := a.isLt; omega),
    Nat.mod_eq_of_lt (show b.toNat < 2 ^ 128 by have h := b.isLt; omega),
    Nat.mod_eq_of_lt (Nat.or_lt_two_pow a.isLt b.isLt),
    Nat.mod_eq_of_lt (a ||| b).isLt, mod_2_32_128]

theorem evalBinop_i32_bxor (a b : BitVec 32) :
    (evalBinop Ty.i32 BinOp.bxor (BitVec.setWidth 128 a)
      (BitVec.setWidth 128 b)).1 =
      BitVec.ofNat 128 (a ^^^ b).toNat := by
  apply BitVec.eq_of_toNat_eq
  simp [evalBinop, Ty.scalarWidth, Val.maskToWidth, BitVec.toNat_xor,
    ofNat128_toNat_of_lt32 a, ofNat128_toNat_of_lt32 b,
    Nat.mod_eq_of_lt (show a.toNat < 2 ^ 128 by have h := a.isLt; omega),
    Nat.mod_eq_of_lt (show b.toNat < 2 ^ 128 by have h := b.isLt; omega),
    Nat.mod_eq_of_lt (Nat.xor_lt_two_pow a.isLt b.isLt),
    Nat.mod_eq_of_lt (a ^^^ b).isLt, mod_2_32_128]

theorem evalBinop_i64_bxor (a b : BitVec 64) :
    (evalBinop Ty.i64 BinOp.bxor (BitVec.setWidth 128 a)
      (BitVec.setWidth 128 b)).1 =
      BitVec.ofNat 128 (a ^^^ b).toNat := by
  apply BitVec.eq_of_toNat_eq
  simp [evalBinop, Ty.scalarWidth, Val.maskToWidth, BitVec.toNat_xor,
    ofNat128_toNat_of_lt64 a, ofNat128_toNat_of_lt64 b,
    Nat.mod_eq_of_lt (show a.toNat < 2 ^ 128 by have h := a.isLt; omega),
    Nat.mod_eq_of_lt (show b.toNat < 2 ^ 128 by have h := b.isLt; omega),
    Nat.mod_eq_of_lt (Nat.xor_lt_two_pow a.isLt b.isLt),
    Nat.mod_eq_of_lt (a ^^^ b).isLt, mod_2_32_128]

theorem evalBinop_i32_shl (a b : BitVec 32) :
    (evalBinop Ty.i32 BinOp.shl (BitVec.setWidth 128 a)
      (BitVec.setWidth 128 b)).1 =
      BitVec.ofNat 128 (a <<< (b.toNat % 32)).toNat := by
  apply BitVec.eq_of_toNat_eq
  have h128 : ∀ x : Nat, x % 2 ^ 32 % 2 ^ 128 = x % 2 ^ 32 :=
    fun x => Nat.mod_eq_of_lt (by
      have h := Nat.mod_lt x (show 0 < 2 ^ 32 by decide); omega)
  have hmod : ∀ x : Nat, x % 2 ^ 128 % 2 ^ 32 = x % 2 ^ 32 :=
    fun x => Nat.mod_mod_of_dvd x ⟨2 ^ 96, by rw [← Nat.pow_add]⟩
  have hlt : (a.toNat * 2 ^ (b.toNat % 32)) % 2 ^ 32 < 2 ^ 128 := by
    have h := Nat.mod_lt (a.toNat * 2 ^ (b.toNat % 32)) (show 0 < 2 ^ 32 by decide)
    omega
  simp [evalBinop, Ty.scalarWidth, Val.maskToWidth, BitVec.toNat_shiftLeft,
    Nat.shiftLeft_eq, ofNat128_toNat_of_lt32 a, ofNat128_toNat_of_lt32 b,
    Nat.mod_eq_of_lt (show a.toNat < 2 ^ 128 by have h := a.isLt; omega),
    Nat.mod_eq_of_lt (show b.toNat < 2 ^ 128 by have h := b.isLt; omega),
    hmod, Nat.mod_eq_of_lt hlt, show max 32 1 = 32 from rfl]

theorem evalBinop_i64_shl (a b : BitVec 64) :
    (evalBinop Ty.i64 BinOp.shl (BitVec.setWidth 128 a)
      (BitVec.setWidth 128 b)).1 =
      BitVec.ofNat 128 (a <<< (b.toNat % 64)).toNat := by
  apply BitVec.eq_of_toNat_eq
  have h128 : ∀ x : Nat, x % 2 ^ 64 % 2 ^ 128 = x % 2 ^ 64 :=
    fun x => Nat.mod_eq_of_lt (by
      have h := Nat.mod_lt x (show 0 < 2 ^ 64 by decide); omega)
  have hmod : ∀ x : Nat, x % 2 ^ 128 % 2 ^ 64 = x % 2 ^ 64 :=
    fun x => Nat.mod_mod_of_dvd x ⟨2 ^ 64, by rw [← Nat.pow_add]⟩
  have hlt : (a.toNat * 2 ^ (b.toNat % 64)) % 2 ^ 64 < 2 ^ 128 := by
    have h := Nat.mod_lt (a.toNat * 2 ^ (b.toNat % 64)) (show 0 < 2 ^ 64 by decide)
    omega
  simp [evalBinop, Ty.scalarWidth, Val.maskToWidth, BitVec.toNat_shiftLeft,
    Nat.shiftLeft_eq, ofNat128_toNat_of_lt64 a, ofNat128_toNat_of_lt64 b,
    Nat.mod_eq_of_lt (show a.toNat < 2 ^ 128 by have h := a.isLt; omega),
    Nat.mod_eq_of_lt (show b.toNat < 2 ^ 128 by have h := b.isLt; omega),
    hmod, Nat.mod_eq_of_lt hlt, show max 64 1 = 64 from rfl]

theorem evalBinop_i32_shr (a b : BitVec 32) :
    (evalBinop Ty.i32 BinOp.shr (BitVec.setWidth 128 a)
      (BitVec.setWidth 128 b)).1 =
      BitVec.ofNat 128
        (BitVec.ofInt 32 (WVal.s32 a / 2 ^ (b.toNat % 32))).toNat := by
  have hrange := int_ediv_pow_in_range (2 ^ 31) (WVal.s32 a) (b.toNat % 32)
    (by decide) (s32_range a).1 (by have h2 := (s32_range a).2; omega)
  have hclamp : clampPack 32 true (WVal.s32 a / 2 ^ (b.toNat % 32)) =
      BitVec.ofInt 32 (WVal.s32 a / 2 ^ (b.toNat % 32)) := by
    have hmax : max (-(2 ^ 31 : Int))
        (min (2 ^ 31 - 1) (WVal.s32 a / 2 ^ (b.toNat % 32))) =
        WVal.s32 a / 2 ^ (b.toNat % 32) := by omega
    show BitVec.ofInt 32 (max (-(2 ^ 31 : Int))
        (min (2 ^ 31 - 1) (WVal.s32 a / 2 ^ (b.toNat % 32)))) =
      BitVec.ofInt 32 (WVal.s32 a / 2 ^ (b.toNat % 32))
    rw [hmax]
  simp [evalBinop, Ty.scalarWidth, Ty.isSigned, toIntOf_i32_widen,
    Int.shiftRight_eq_div_pow, ofNat128_toNat_of_lt32 b, hclamp,
    show max 32 1 = 32 from rfl]

theorem evalBinop_i64_shr (a b : BitVec 64) :
    (evalBinop Ty.i64 BinOp.shr (BitVec.setWidth 128 a)
      (BitVec.setWidth 128 b)).1 =
      BitVec.ofNat 128
        (BitVec.ofInt 64 (WVal.s64 a / 2 ^ (b.toNat % 64))).toNat := by
  have hrange := int_ediv_pow_in_range (2 ^ 63) (WVal.s64 a) (b.toNat % 64)
    (by decide) (s64_range a).1 (by have h2 := (s64_range a).2; omega)
  have hclamp : clampPack 64 true (WVal.s64 a / 2 ^ (b.toNat % 64)) =
      BitVec.ofInt 64 (WVal.s64 a / 2 ^ (b.toNat % 64)) := by
    have hmax : max (-(2 ^ 63 : Int))
        (min (2 ^ 63 - 1) (WVal.s64 a / 2 ^ (b.toNat % 64))) =
        WVal.s64 a / 2 ^ (b.toNat % 64) := by omega
    show BitVec.ofInt 64 (max (-(2 ^ 63 : Int))
        (min (2 ^ 63 - 1) (WVal.s64 a / 2 ^ (b.toNat % 64)))) =
      BitVec.ofInt 64 (WVal.s64 a / 2 ^ (b.toNat % 64))
    rw [hmax]
  simp [evalBinop, Ty.scalarWidth, Ty.isSigned, toIntOf_i64_widen,
    Int.shiftRight_eq_div_pow, ofNat128_toNat_of_lt64 b, hclamp,
    show max 64 1 = 64 from rfl]

theorem evalBinop_i32_eq (a b : BitVec 32) :
    (evalBinop Ty.i32 BinOp.eq (BitVec.setWidth 128 a)
      (BitVec.setWidth 128 b)).1 =
      BitVec.ofNat 128 (if a = b then 1 else 0 : BitVec 32).toNat := by
  by_cases h : a = b
  · simp [evalBinop, toIntOf_i32_widen, h]
  · simp [evalBinop, toIntOf_i32_widen, h,
      show ¬ (WVal.s32 a = WVal.s32 b) from
        fun heq => h (s32_injective a b heq)]

theorem evalBinop_i64_eq (a b : BitVec 64) :
    (evalBinop Ty.i64 BinOp.eq (BitVec.setWidth 128 a)
      (BitVec.setWidth 128 b)).1 =
      BitVec.ofNat 128 (if a = b then 1 else 0 : BitVec 32).toNat := by
  by_cases h : a = b
  · simp [evalBinop, toIntOf_i64_widen, h]
  · simp [evalBinop, toIntOf_i64_widen, h,
      show ¬ (WVal.s64 a = WVal.s64 b) from
        fun heq => h (s64_injective a b heq)]

theorem evalBinop_i32_ne (a b : BitVec 32) :
    (evalBinop Ty.i32 BinOp.ne (BitVec.setWidth 128 a)
      (BitVec.setWidth 128 b)).1 =
      BitVec.ofNat 128 (if a ≠ b then 1 else 0 : BitVec 32).toNat := by
  by_cases h : a = b
  · simp [evalBinop, toIntOf_i32_widen, h]
  · simp [evalBinop, toIntOf_i32_widen, h,
      show ¬ (WVal.s32 a = WVal.s32 b) from
        fun heq => h (s32_injective a b heq)]

theorem evalBinop_i64_ne (a b : BitVec 64) :
    (evalBinop Ty.i64 BinOp.ne (BitVec.setWidth 128 a)
      (BitVec.setWidth 128 b)).1 =
      BitVec.ofNat 128 (if a ≠ b then 1 else 0 : BitVec 32).toNat := by
  by_cases h : a = b
  · simp [evalBinop, toIntOf_i64_widen, h]
  · simp [evalBinop, toIntOf_i64_widen, h,
      show ¬ (WVal.s64 a = WVal.s64 b) from
        fun heq => h (s64_injective a b heq)]

theorem evalBinop_i32_lt (a b : BitVec 32) :
    (evalBinop Ty.i32 BinOp.lt (BitVec.setWidth 128 a)
      (BitVec.setWidth 128 b)).1 =
      BitVec.ofNat 128 (if WVal.s32 a < WVal.s32 b then 1 else 0 : BitVec 32).toNat := by
  by_cases h : WVal.s32 a < WVal.s32 b <;>
    simp [evalBinop, toIntOf_i32_widen, h]

theorem evalBinop_i64_lt (a b : BitVec 64) :
    (evalBinop Ty.i64 BinOp.lt (BitVec.setWidth 128 a)
      (BitVec.setWidth 128 b)).1 =
      BitVec.ofNat 128 (if WVal.s64 a < WVal.s64 b then 1 else 0 : BitVec 32).toNat := by
  by_cases h : WVal.s64 a < WVal.s64 b <;>
    simp [evalBinop, toIntOf_i64_widen, h]

theorem evalBinop_i32_gt (a b : BitVec 32) :
    (evalBinop Ty.i32 BinOp.gt (BitVec.setWidth 128 a)
      (BitVec.setWidth 128 b)).1 =
      BitVec.ofNat 128 (if WVal.s32 a > WVal.s32 b then 1 else 0 : BitVec 32).toNat := by
  by_cases h : WVal.s32 a > WVal.s32 b <;>
    simp [evalBinop, toIntOf_i32_widen, h]

theorem evalBinop_i64_gt (a b : BitVec 64) :
    (evalBinop Ty.i64 BinOp.gt (BitVec.setWidth 128 a)
      (BitVec.setWidth 128 b)).1 =
      BitVec.ofNat 128 (if WVal.s64 a > WVal.s64 b then 1 else 0 : BitVec 32).toNat := by
  by_cases h : WVal.s64 a > WVal.s64 b <;>
    simp [evalBinop, toIntOf_i64_widen, h]

theorem evalBinop_i32_le (a b : BitVec 32) :
    (evalBinop Ty.i32 BinOp.le (BitVec.setWidth 128 a)
      (BitVec.setWidth 128 b)).1 =
      BitVec.ofNat 128 (if WVal.s32 a ≤ WVal.s32 b then 1 else 0 : BitVec 32).toNat := by
  by_cases h : WVal.s32 a ≤ WVal.s32 b <;>
    simp [evalBinop, toIntOf_i32_widen, h]

theorem evalBinop_i64_le (a b : BitVec 64) :
    (evalBinop Ty.i64 BinOp.le (BitVec.setWidth 128 a)
      (BitVec.setWidth 128 b)).1 =
      BitVec.ofNat 128 (if WVal.s64 a ≤ WVal.s64 b then 1 else 0 : BitVec 32).toNat := by
  by_cases h : WVal.s64 a ≤ WVal.s64 b <;>
    simp [evalBinop, toIntOf_i64_widen, h]

theorem evalBinop_i32_ge (a b : BitVec 32) :
    (evalBinop Ty.i32 BinOp.ge (BitVec.setWidth 128 a)
      (BitVec.setWidth 128 b)).1 =
      BitVec.ofNat 128 (if WVal.s32 a ≥ WVal.s32 b then 1 else 0 : BitVec 32).toNat := by
  by_cases h : WVal.s32 a ≥ WVal.s32 b <;>
    simp [evalBinop, toIntOf_i32_widen, h]

theorem evalBinop_i64_ge (a b : BitVec 64) :
    (evalBinop Ty.i64 BinOp.ge (BitVec.setWidth 128 a)
      (BitVec.setWidth 128 b)).1 =
      BitVec.ofNat 128 (if WVal.s64 a ≥ WVal.s64 b then 1 else 0 : BitVec 32).toNat := by
  by_cases h : WVal.s64 a ≥ WVal.s64 b <;>
    simp [evalBinop, toIntOf_i64_widen, h]

theorem evalUnop_i32_bnot (a : BitVec 32) :
    (evalUnop Ty.i32 UnOp.bnot (BitVec.setWidth 128 a)).1 =
      BitVec.ofNat 128 (a ^^^ BitVec.allOnes 32).toNat := by
  apply BitVec.eq_of_toNat_eq
  have hx : a.toNat < 4294967296 := a.isLt
  simp only [evalUnop, Ty.scalarWidth, Val.maskToWidth, BitVec.toNat_not,
    BitVec.xor_allOnes, BitVec.toNat_ofNat, ofNat128_toNat_of_lt32 a]
  omega

theorem evalUnop_i64_bnot (a : BitVec 64) :
    (evalUnop Ty.i64 UnOp.bnot (BitVec.setWidth 128 a)).1 =
      BitVec.ofNat 128 (a ^^^ BitVec.allOnes 64).toNat := by
  apply BitVec.eq_of_toNat_eq
  have hx : a.toNat < 18446744073709551616 := a.isLt
  simp only [evalUnop, Ty.scalarWidth, Val.maskToWidth, BitVec.toNat_not,
    BitVec.xor_allOnes, BitVec.toNat_ofNat, ofNat128_toNat_of_lt64 a]
  omega

theorem evalUnop_i32_lnot (a : BitVec 32) :
    (evalUnop Ty.i32 UnOp.lnot (BitVec.setWidth 128 a)).1 =
      BitVec.ofNat 128 (if a = 0 then 1 else 0 : BitVec 32).toNat := by
  have hmask : (Val.maskToWidth 32 (BitVec.setWidth 128 a) = 0) ↔ a = 0 := by
    constructor
    · intro hc
      have h2 := congrArg BitVec.toNat hc
      simp [Val.maskToWidth, ofNat128_toNat_of_lt32 a,
        Nat.mod_eq_of_lt a.isLt,
        Nat.mod_eq_of_lt (show a.toNat < 2 ^ 128 by
          have h := a.isLt; omega)] at h2
      apply BitVec.eq_of_toNat_eq
      simp [h2]
    · intro hc
      rw [hc]
      rfl
  by_cases h : a = 0
  · subst h
    have hm : Val.maskToWidth 32 (BitVec.setWidth 128 0) = 0 := hmask.mpr rfl
    simp [evalUnop, Ty.scalarWidth, Val.maskToWidth, hm]
  · have hm : ¬ (Val.maskToWidth 32 (BitVec.setWidth 128 a) = 0) :=
      fun hm => h (hmask.mp hm)
    simp only [evalUnop, Ty.scalarWidth, hm, h, if_false]
    decide

theorem evalUnop_i64_lnot (a : BitVec 64) :
    (evalUnop Ty.i64 UnOp.lnot (BitVec.setWidth 128 a)).1 =
      BitVec.ofNat 128 (if a = 0 then 1 else 0 : BitVec 32).toNat := by
  have hmask : (Val.maskToWidth 64 (BitVec.setWidth 128 a) = 0) ↔ a = 0 := by
    constructor
    · intro hc
      have h2 := congrArg BitVec.toNat hc
      simp [Val.maskToWidth, ofNat128_toNat_of_lt64 a,
        Nat.mod_eq_of_lt a.isLt,
        Nat.mod_eq_of_lt (show a.toNat < 2 ^ 128 by
          have h := a.isLt; omega)] at h2
      apply BitVec.eq_of_toNat_eq
      simp [h2]
    · intro hc
      rw [hc]
      rfl
  by_cases h : a = 0
  · subst h
    have hm : Val.maskToWidth 64 (BitVec.setWidth 128 0) = 0 := hmask.mpr rfl
    simp [evalUnop, Ty.scalarWidth, Val.maskToWidth, hm]
  · have hm : ¬ (Val.maskToWidth 64 (BitVec.setWidth 128 a) = 0) :=
      fun hm => h (hmask.mp hm)
    simp only [evalUnop, Ty.scalarWidth, hm, h, if_false]
    decide


def execInstrs (mod : AuditModule) : WState → List AuditInstr → Option WState
  | st, [] => some st
  | st, i :: is =>
      match wasmStep mod st with
      | .cont st' => execInstrs mod st' is
      | _ => none

theorem execInstrs_append_eq (mod : AuditModule) :
    ∀ (xs ys : List AuditInstr) (st : WState),
      execInstrs mod st (xs ++ ys) =
        (execInstrs mod st xs).bind (fun st1 => execInstrs mod st1 ys) := by
  intro xs
  induction xs with
  | nil =>
      intro ys st
      rfl
  | cons i is ih =>
      intro ys st
      cases hs : wasmStep mod st with
      | cont st1 =>
          simp only [List.cons_append, execInstrs, hs, ih]
      | done vals => simp [execInstrs, hs]
      | trap => simp [execInstrs, hs]

theorem evalWasmFuel_execInstrs (mod : AuditModule) :
    ∀ (instrs : List AuditInstr) (st st' : WState) (m : Nat),
      execInstrs mod st instrs = some st' →
      evalWasmFuel mod (instrs.length + m) st = evalWasmFuel mod m st' := by
  intro instrs
  induction instrs with
  | nil =>
      intro st st' m h
      simp only [execInstrs, Option.some.injEq] at h
      subst h
      simp
  | cons i is ih =>
      intro st st' m h
      simp only [execInstrs] at h
      cases hs : wasmStep mod st with
      | cont st1 =>
          simp only [hs] at h
          have hlen : (i :: is).length + m = (is.length + m) + 1 := by
            simp only [List.length_cons]; omega
          rw [hlen]
          simp only [evalWasmFuel, hs]
          exact ih st1 st' m h
      | done vals => simp [hs] at h
      | trap => simp [hs] at h


theorem wasmStep_i32Const (mod : AuditModule) (st : WState) (v : BitVec 32)
    (hpc : ((mod.funcBodies[st.func]?).getD [])[st.pc]? =
      some (AuditInstr.i32Const v)) :
    wasmStep mod st =
      .cont { st with stack := st.stack ++ [.i32 v], pc := st.pc + 1 } := by
  simp [wasmStep, hpc]

theorem wasmStep_i64Const (mod : AuditModule) (st : WState) (v : BitVec 64)
    (hpc : ((mod.funcBodies[st.func]?).getD [])[st.pc]? =
      some (AuditInstr.i64Const v)) :
    wasmStep mod st =
      .cont { st with stack := st.stack ++ [.i64 v], pc := st.pc + 1 } := by
  simp [wasmStep, hpc]

theorem wasmStep_v128Const (mod : AuditModule) (st : WState) (v : BitVec 128)
    (hpc : ((mod.funcBodies[st.func]?).getD [])[st.pc]? =
      some (AuditInstr.v128Const v)) :
    wasmStep mod st =
      .cont { st with stack := st.stack ++ [.v128 v], pc := st.pc + 1 } := by
  simp [wasmStep, hpc]

theorem wasmStep_localGet (mod : AuditModule) (st : WState) (i : Nat)
    (v : WVal)
    (hpc : ((mod.funcBodies[st.func]?).getD [])[st.pc]? =
      some (AuditInstr.localGet i))
    (hloc : st.locals[i]? = some v) :
    wasmStep mod st =
      .cont { st with stack := st.stack ++ [v], pc := st.pc + 1 } := by
  simp [wasmStep, hpc, hloc]

theorem wasmStep_i32And (mod : AuditModule) (st : WState)
    (S : List WVal) (a b : BitVec 32)
    (hpc : ((mod.funcBodies[st.func]?).getD [])[st.pc]? =
      some (AuditInstr.i32And))
    (hstack : st.stack = S ++ [.i32 a, .i32 b]) :
    wasmStep mod st =
      .cont { st with stack := S ++ [.i32 (a &&& b)], pc := st.pc + 1 } := by
  simp [wasmStep, hpc, hstack, i32Bin, popN, List.length_append,
    List.drop_left, List.take_left]

theorem wasmStep_i32Or (mod : AuditModule) (st : WState)
    (S : List WVal) (a b : BitVec 32)
    (hpc : ((mod.funcBodies[st.func]?).getD [])[st.pc]? =
      some (AuditInstr.i32Or))
    (hstack : st.stack = S ++ [.i32 a, .i32 b]) :
    wasmStep mod st =
      .cont { st with stack := S ++ [.i32 (a ||| b)], pc := st.pc + 1 } := by
  simp [wasmStep, hpc, hstack, i32Bin, popN, List.length_append,
    List.drop_left, List.take_left]

theorem wasmStep_i32Xor (mod : AuditModule) (st : WState)
    (S : List WVal) (a b : BitVec 32)
    (hpc : ((mod.funcBodies[st.func]?).getD [])[st.pc]? =
      some (AuditInstr.i32Xor))
    (hstack : st.stack = S ++ [.i32 a, .i32 b]) :
    wasmStep mod st =
      .cont { st with stack := S ++ [.i32 (a ^^^ b)], pc := st.pc + 1 } := by
  simp [wasmStep, hpc, hstack, i32Bin, popN, List.length_append,
    List.drop_left, List.take_left]

theorem wasmStep_i32Shl (mod : AuditModule) (st : WState)
    (S : List WVal) (a b : BitVec 32)
    (hpc : ((mod.funcBodies[st.func]?).getD [])[st.pc]? =
      some (AuditInstr.i32Shl))
    (hstack : st.stack = S ++ [.i32 a, .i32 b]) :
    wasmStep mod st =
      .cont { st with stack := S ++ [.i32 (a <<< (b.toNat % 32))], pc := st.pc + 1 } := by
  simp [wasmStep, hpc, hstack, i32Bin, popN, List.length_append,
    List.drop_left, List.take_left]

theorem wasmStep_i32ShrS (mod : AuditModule) (st : WState)
    (S : List WVal) (a b : BitVec 32)
    (hpc : ((mod.funcBodies[st.func]?).getD [])[st.pc]? =
      some (AuditInstr.i32ShrS))
    (hstack : st.stack = S ++ [.i32 a, .i32 b]) :
    wasmStep mod st =
      .cont { st with stack := S ++ [.i32 (BitVec.ofInt 32 (WVal.s32 a / 2 ^ (b.toNat % 32)))], pc := st.pc + 1 } := by
  simp [wasmStep, hpc, hstack, i32Bin, popN, List.length_append,
    List.drop_left, List.take_left]

theorem wasmStep_i32Eq (mod : AuditModule) (st : WState)
    (S : List WVal) (a b : BitVec 32)
    (hpc : ((mod.funcBodies[st.func]?).getD [])[st.pc]? =
      some (AuditInstr.i32Eq))
    (hstack : st.stack = S ++ [.i32 a, .i32 b]) :
    wasmStep mod st =
      .cont { st with stack := S ++ [.i32 (if a = b then 1 else 0)], pc := st.pc + 1 } := by
  simp [wasmStep, hpc, hstack, i32Cmp, i32Bin, popN, List.length_append,
    List.drop_left, List.take_left]

theorem wasmStep_i32Ne (mod : AuditModule) (st : WState)
    (S : List WVal) (a b : BitVec 32)
    (hpc : ((mod.funcBodies[st.func]?).getD [])[st.pc]? =
      some (AuditInstr.i32Ne))
    (hstack : st.stack = S ++ [.i32 a, .i32 b]) :
    wasmStep mod st =
      .cont { st with stack := S ++ [.i32 (if a ≠ b then 1 else 0)], pc := st.pc + 1 } := by
  simp [wasmStep, hpc, hstack, i32Cmp, i32Bin, popN, List.length_append,
    List.drop_left, List.take_left]

theorem wasmStep_i32LtS (mod : AuditModule) (st : WState)
    (S : List WVal) (a b : BitVec 32)
    (hpc : ((mod.funcBodies[st.func]?).getD [])[st.pc]? =
      some (AuditInstr.i32LtS))
    (hstack : st.stack = S ++ [.i32 a, .i32 b]) :
    wasmStep mod st =
      .cont { st with stack := S ++ [.i32 (if WVal.s32 a < WVal.s32 b then 1 else 0)], pc := st.pc + 1 } := by
  simp [wasmStep, hpc, hstack, i32Cmp, i32Bin, popN, List.length_append,
    List.drop_left, List.take_left]

theorem wasmStep_i32GtS (mod : AuditModule) (st : WState)
    (S : List WVal) (a b : BitVec 32)
    (hpc : ((mod.funcBodies[st.func]?).getD [])[st.pc]? =
      some (AuditInstr.i32GtS))
    (hstack : st.stack = S ++ [.i32 a, .i32 b]) :
    wasmStep mod st =
      .cont { st with stack := S ++ [.i32 (if WVal.s32 a > WVal.s32 b then 1 else 0)], pc := st.pc + 1 } := by
  simp [wasmStep, hpc, hstack, i32Cmp, i32Bin, popN, List.length_append,
    List.drop_left, List.take_left]

theorem wasmStep_i32LeS (mod : AuditModule) (st : WState)
    (S : List WVal) (a b : BitVec 32)
    (hpc : ((mod.funcBodies[st.func]?).getD [])[st.pc]? =
      some (AuditInstr.i32LeS))
    (hstack : st.stack = S ++ [.i32 a, .i32 b]) :
    wasmStep mod st =
      .cont { st with stack := S ++ [.i32 (if WVal.s32 a ≤ WVal.s32 b then 1 else 0)], pc := st.pc + 1 } := by
  simp [wasmStep, hpc, hstack, i32Cmp, i32Bin, popN, List.length_append,
    List.drop_left, List.take_left]

theorem wasmStep_i32GeS (mod : AuditModule) (st : WState)
    (S : List WVal) (a b : BitVec 32)
    (hpc : ((mod.funcBodies[st.func]?).getD [])[st.pc]? =
      some (AuditInstr.i32GeS))
    (hstack : st.stack = S ++ [.i32 a, .i32 b]) :
    wasmStep mod st =
      .cont { st with stack := S ++ [.i32 (if WVal.s32 a ≥ WVal.s32 b then 1 else 0)], pc := st.pc + 1 } := by
  simp [wasmStep, hpc, hstack, i32Cmp, i32Bin, popN, List.length_append,
    List.drop_left, List.take_left]

theorem wasmStep_i64And (mod : AuditModule) (st : WState)
    (S : List WVal) (a b : BitVec 64)
    (hpc : ((mod.funcBodies[st.func]?).getD [])[st.pc]? =
      some (AuditInstr.i64And))
    (hstack : st.stack = S ++ [.i64 a, .i64 b]) :
    wasmStep mod st =
      .cont { st with stack := S ++ [.i64 (a &&& b)], pc := st.pc + 1 } := by
  simp [wasmStep, hpc, hstack, i64Bin, popN, List.length_append,
    List.drop_left, List.take_left]

theorem wasmStep_i64Or (mod : AuditModule) (st : WState)
    (S : List WVal) (a b : BitVec 64)
    (hpc : ((mod.funcBodies[st.func]?).getD [])[st.pc]? =
      some (AuditInstr.i64Or))
    (hstack : st.stack = S ++ [.i64 a, .i64 b]) :
    wasmStep mod st =
      .cont { st with stack := S ++ [.i64 (a ||| b)], pc := st.pc + 1 } := by
  simp [wasmStep, hpc, hstack, i64Bin, popN, List.length_append,
    List.drop_left, List.take_left]

theorem wasmStep_i64Xor (mod : AuditModule) (st : WState)
    (S : List WVal) (a b : BitVec 64)
    (hpc : ((mod.funcBodies[st.func]?).getD [])[st.pc]? =
      some (AuditInstr.i64Xor))
    (hstack : st.stack = S ++ [.i64 a, .i64 b]) :
    wasmStep mod st =
      .cont { st with stack := S ++ [.i64 (a ^^^ b)], pc := st.pc + 1 } := by
  simp [wasmStep, hpc, hstack, i64Bin, popN, List.length_append,
    List.drop_left, List.take_left]

theorem wasmStep_i64Shl (mod : AuditModule) (st : WState)
    (S : List WVal) (a b : BitVec 64)
    (hpc : ((mod.funcBodies[st.func]?).getD [])[st.pc]? =
      some (AuditInstr.i64Shl))
    (hstack : st.stack = S ++ [.i64 a, .i64 b]) :
    wasmStep mod st =
      .cont { st with stack := S ++ [.i64 (a <<< (b.toNat % 64))], pc := st.pc + 1 } := by
  simp [wasmStep, hpc, hstack, i64Bin, popN, List.length_append,
    List.drop_left, List.take_left]

theorem wasmStep_i64ShrS (mod : AuditModule) (st : WState)
    (S : List WVal) (a b : BitVec 64)
    (hpc : ((mod.funcBodies[st.func]?).getD [])[st.pc]? =
      some (AuditInstr.i64ShrS))
    (hstack : st.stack = S ++ [.i64 a, .i64 b]) :
    wasmStep mod st =
      .cont { st with stack := S ++ [.i64 (BitVec.ofInt 64 (WVal.s64 a / 2 ^ (b.toNat % 64)))], pc := st.pc + 1 } := by
  simp [wasmStep, hpc, hstack, i64Bin, popN, List.length_append,
    List.drop_left, List.take_left]

theorem wasmStep_i64Eq (mod : AuditModule) (st : WState)
    (S : List WVal) (a b : BitVec 64)
    (hpc : ((mod.funcBodies[st.func]?).getD [])[st.pc]? =
      some (AuditInstr.i64Eq))
    (hstack : st.stack = S ++ [.i64 a, .i64 b]) :
    wasmStep mod st =
      .cont { st with stack := S ++ [.i32 (if a = b then 1 else 0)], pc := st.pc + 1 } := by
  simp [wasmStep, hpc, hstack, i64Cmp, i64Bin, popN, List.length_append,
    List.drop_left, List.take_left]

theorem wasmStep_i64Ne (mod : AuditModule) (st : WState)
    (S : List WVal) (a b : BitVec 64)
    (hpc : ((mod.funcBodies[st.func]?).getD [])[st.pc]? =
      some (AuditInstr.i64Ne))
    (hstack : st.stack = S ++ [.i64 a, .i64 b]) :
    wasmStep mod st =
      .cont { st with stack := S ++ [.i32 (if a ≠ b then 1 else 0)], pc := st.pc + 1 } := by
  simp [wasmStep, hpc, hstack, i64Cmp, i64Bin, popN, List.length_append,
    List.drop_left, List.take_left]

theorem wasmStep_i64LtS (mod : AuditModule) (st : WState)
    (S : List WVal) (a b : BitVec 64)
    (hpc : ((mod.funcBodies[st.func]?).getD [])[st.pc]? =
      some (AuditInstr.i64LtS))
    (hstack : st.stack = S ++ [.i64 a, .i64 b]) :
    wasmStep mod st =
      .cont { st with stack := S ++ [.i32 (if WVal.s64 a < WVal.s64 b then 1 else 0)], pc := st.pc + 1 } := by
  simp [wasmStep, hpc, hstack, i64Cmp, i64Bin, popN, List.length_append,
    List.drop_left, List.take_left]

theorem wasmStep_i64GtS (mod : AuditModule) (st : WState)
    (S : List WVal) (a b : BitVec 64)
    (hpc : ((mod.funcBodies[st.func]?).getD [])[st.pc]? =
      some (AuditInstr.i64GtS))
    (hstack : st.stack = S ++ [.i64 a, .i64 b]) :
    wasmStep mod st =
      .cont { st with stack := S ++ [.i32 (if WVal.s64 a > WVal.s64 b then 1 else 0)], pc := st.pc + 1 } := by
  simp [wasmStep, hpc, hstack, i64Cmp, i64Bin, popN, List.length_append,
    List.drop_left, List.take_left]

theorem wasmStep_i64LeS (mod : AuditModule) (st : WState)
    (S : List WVal) (a b : BitVec 64)
    (hpc : ((mod.funcBodies[st.func]?).getD [])[st.pc]? =
      some (AuditInstr.i64LeS))
    (hstack : st.stack = S ++ [.i64 a, .i64 b]) :
    wasmStep mod st =
      .cont { st with stack := S ++ [.i32 (if WVal.s64 a ≤ WVal.s64 b then 1 else 0)], pc := st.pc + 1 } := by
  simp [wasmStep, hpc, hstack, i64Cmp, i64Bin, popN, List.length_append,
    List.drop_left, List.take_left]

theorem wasmStep_i64GeS (mod : AuditModule) (st : WState)
    (S : List WVal) (a b : BitVec 64)
    (hpc : ((mod.funcBodies[st.func]?).getD [])[st.pc]? =
      some (AuditInstr.i64GeS))
    (hstack : st.stack = S ++ [.i64 a, .i64 b]) :
    wasmStep mod st =
      .cont { st with stack := S ++ [.i32 (if WVal.s64 a ≥ WVal.s64 b then 1 else 0)], pc := st.pc + 1 } := by
  simp [wasmStep, hpc, hstack, i64Cmp, i64Bin, popN, List.length_append,
    List.drop_left, List.take_left]

theorem wasmStep_i32Eqz (mod : AuditModule) (st : WState)
    (S : List WVal) (a : BitVec 32)
    (hpc : ((mod.funcBodies[st.func]?).getD [])[st.pc]? =
      some (AuditInstr.i32Eqz))
    (hstack : st.stack = S ++ [.i32 a]) :
    wasmStep mod st =
      .cont { st with stack := S ++ [.i32 (if a = 0 then 1 else 0)], pc := st.pc + 1 } := by
  simp [wasmStep, hpc, hstack, i32Un, popN, List.length_append,
    List.drop_left, List.take_left]

theorem wasmStep_i64Eqz (mod : AuditModule) (st : WState)
    (S : List WVal) (a : BitVec 64)
    (hpc : ((mod.funcBodies[st.func]?).getD [])[st.pc]? =
      some (AuditInstr.i64Eqz))
    (hstack : st.stack = S ++ [.i64 a]) :
    wasmStep mod st =
      .cont { st with stack := S ++ [.i32 (if a = 0 then 1 else 0)], pc := st.pc + 1 } := by
  simp [wasmStep, hpc, hstack, i64Test, popN, List.length_append,
    List.drop_left, List.take_left]


theorem wasmValOfTy_coreTy_ty (t : Ty) (x : Val) :
    wasmValOfTy (coreTy (tyToWTy t)) x = wasmValOfTy t x := by
  cases t <;> cases x <;> rfl

theorem widen128_ofNat32_of_lt32 (b : BitVec 128) (h : b.toNat < 2 ^ 32) :
    BitVec.setWidth 128 (BitVec.ofNat 32 b.toNat) = b := by
  apply BitVec.eq_of_toNat_eq
  simp [BitVec.toNat_setWidth, BitVec.toNat_ofNat,
    Nat.mod_eq_of_lt h,
    Nat.mod_eq_of_lt (show b.toNat < 2 ^ 128 by omega)]

theorem widen128_ofNat64_of_lt64 (b : BitVec 128) (h : b.toNat < 2 ^ 64) :
    BitVec.setWidth 128 (BitVec.ofNat 64 b.toNat) = b := by
  apply BitVec.eq_of_toNat_eq
  simp [BitVec.toNat_setWidth, BitVec.toNat_ofNat,
    Nat.mod_eq_of_lt h,
    Nat.mod_eq_of_lt (show b.toNat < 2 ^ 128 by omega)]

theorem ofNat32_toNat_self (x : BitVec 32) :
    BitVec.ofNat 32 x.toNat = x := by simp

theorem ofNat64_toNat_self (x : BitVec 64) :
    BitVec.ofNat 64 x.toNat = x := by simp

theorem mod128_of_lt32 (x : BitVec 32) :
    x.toNat % 340282366920938463463374607431768211456 = x.toNat :=
  Nat.mod_eq_of_lt (by have h := x.isLt; omega)

theorem mod128_of_lt64 (x : BitVec 64) :
    x.toNat % 340282366920938463463374607431768211456 = x.toNat :=
  Nat.mod_eq_of_lt (by have h := x.isLt; omega)

theorem wasmArgsOf_getD :
    ∀ (params : List (String × Ty)) (args : List Val) (idx : Nat)
      (hi : idx < params.length),
      (wasmArgsOf params args)[idx]? =
        some (wasmValOfTy (params.getD idx ("", Ty.i32)).2
          (args.getD idx (zeroValOfTy (params.getD idx ("", Ty.i32)).2))) := by
  intro params
  induction params with
  | nil =>
      intro args idx hi
      simp at hi
  | cons p ps ih =>
      intro args idx hi
      cases args with
      | nil =>
          cases idx with
          | zero =>
              simp [wasmArgsOf, List.getD_eq_getElem?_getD]
          | succ idx =>
              have hi' : idx < ps.length := by
                simp only [List.length_cons] at hi
                omega
              simp only [wasmArgsOf, List.getElem?_cons_succ]
              exact ih [] idx hi'
      | cons v vs =>
          cases idx with
          | zero =>
              simp [wasmArgsOf, List.getD_eq_getElem?_getD]
          | succ idx =>
              have hi' : idx < ps.length := by
                simp only [List.length_cons] at hi
                omega
              simp only [wasmArgsOf, List.getElem?_cons_succ]
              exact ih vs idx hi'

def devWidth : WTy → Nat
  | .i32 => 32
  | .i64 => 64
  | .v128 => 128

/-- Well-typedness for the certified fragment: binary/unary
    operands must have the operator's scalar type, and v128
    operators are excluded (only i32/i64 scalar ops certified). -/
def devWellTyped (params : List (String × Ty)) : DevExpr → Bool
  | .lit _ _ => true
  | .var _ => true
  | .binop ty _ a b =>
      (match ty with | .v128 => false | _ => true) &&
      devWellTyped params a && devWellTyped params b &&
      decide (devTy params a = ty) && decide (devTy params b = ty)
  | .unop ty _ a =>
      (match ty with | .v128 => false | _ => true) &&
      devWellTyped params a && decide (devTy params a = ty)

theorem devCoreVal_scalar_bound (params : List (String × Ty))
    (args : List Val) (hlen : params.length ≤ args.length)
    (hnd : (params.map Prod.fst).Nodup) :
    ∀ (de : DevExpr) (v : Val),
      devWellTyped params de = true →
      devVarBound params de = true →
      (∀ idx (hi : idx < params.length), ∃ b,
        args.getD idx (zeroValOfTy (params.getD idx ("", Ty.i32)).2) =
          .scalar b ∧
        b.toNat < 2 ^ devWidth (tyToWTy (params.getD idx ("", Ty.i32)).2)) →
      devCoreVal params args de = some v →
      ∃ b, v = .scalar b ∧ b.toNat < 2 ^ devWidth (devTy params de) := by
  intro de
  induction de with
  | lit ty v =>
      intro w hwt hvb hargs h
      cases ty with
      | i32 =>
          refine ⟨Val.maskToWidth 32 v, ?_, ?_⟩
          · simp [devCoreVal, Val.ofTy, coreTy, Ty.scalarWidth] at h
            exact h.symm
          · simp [Val.maskToWidth, devTy, devWidth]
            have h1 := Nat.mod_lt (v.toNat % 2 ^ 32) (show 0 < 2 ^ 128 by decide)
            have h2 := Nat.mod_lt v.toNat (show 0 < 2 ^ 32 by decide)
            omega
      | i64 =>
          refine ⟨Val.maskToWidth 64 v, ?_, ?_⟩
          · simp [devCoreVal, Val.ofTy, coreTy, Ty.scalarWidth] at h
            exact h.symm
          · simp [Val.maskToWidth, devTy, devWidth]
            have h1 := Nat.mod_lt (v.toNat % 2 ^ 64) (show 0 < 2 ^ 128 by decide)
            have h2 := Nat.mod_lt v.toNat (show 0 < 2 ^ 64 by decide)
            omega
      | v128 =>
          refine ⟨Val.maskToWidth 128 v, ?_, ?_⟩
          · simp [devCoreVal, Val.ofTy, coreTy, Ty.scalarWidth] at h
            exact h.symm
          · simp [Val.maskToWidth, devTy, devWidth]
            have h1 := Nat.mod_lt (v.toNat % 2 ^ 128) (show 0 < 2 ^ 128 by decide)
            omega
  | var idx =>
      intro w hwt hvb hargs h
      have hi : idx < params.length := of_decide_eq_true hvb
      obtain ⟨b, hb, hbound⟩ := hargs idx hi
      simp only [devCoreVal] at h
      rw [envOfParams_lookup_getD params args idx hi hlen hnd] at h
      have h2 : args.getD idx (zeroValOfTy (params.getD idx ("", Ty.i32)).2) =
          w := Option.some.inj h
      exact ⟨b, h2.symm.trans hb, hbound⟩
  | binop ty op a b iha ihb =>
      intro w hwt hvb hargs h
      simp only [devWellTyped, Bool.and_eq_true, decide_eq_true_eq, and_assoc]
        at hwt
      obtain ⟨hty, hta, htb, htya, htyb⟩ := hwt
      simp only [devVarBound, Bool.and_eq_true, decide_eq_true_eq, and_assoc]
        at hvb
      obtain ⟨hva, hvb2⟩ := hvb
      cases ha : devCoreVal params args a with
      | none => simp [devCoreVal, ha] at h
      | some va =>
          cases hb : devCoreVal params args b with
          | none => simp [devCoreVal, ha, hb] at h
          | some vb =>
              obtain ⟨ba, rfl, hba⟩ :=
                iha va hta hva hargs ha
              obtain ⟨bb, rfl, hbb⟩ :=
                ihb vb htb hvb2 hargs hb
              simp only [devCoreVal, ha, hb, Option.some.injEq] at h
              refine ⟨(evalBinop (coreTy ty) (devBinOpCore op) ba bb).1,
                h.symm, ?_⟩
              cases ty with
              | v128 => simp at hty
              | i32 =>
                  cases op with
                  | band | bor | bxor | shl =>
                      simp [evalBinop, devBinOpCore, coreTy, Ty.scalarWidth,
                        Val.maskToWidth, devTy, devBinResultTy, devWidth]
                      omega
                  | shr =>
                      simp [evalBinop, devBinOpCore, coreTy, Ty.scalarWidth,
                        Ty.isSigned, devTy, devBinResultTy, devWidth]
                      have h1 := (clampPack 32 true
                        (Val.toIntOf Ty.i32 ba >>> (bb.toNat % 32))).isLt
                      omega
                  | eq =>
                      by_cases hc : Val.toIntOf Ty.i32 ba = Val.toIntOf Ty.i32 bb <;>
                        simp [evalBinop, devBinOpCore, coreTy, Ty.scalarWidth,
                          hc, devTy, devBinResultTy, devWidth]
                  | ne =>
                      by_cases hc : Val.toIntOf Ty.i32 ba ≠ Val.toIntOf Ty.i32 bb <;>
                        simp [evalBinop, devBinOpCore, coreTy, Ty.scalarWidth,
                          hc, devTy, devBinResultTy, devWidth]
                  | lt =>
                      by_cases hc : Val.toIntOf Ty.i32 ba < Val.toIntOf Ty.i32 bb <;>
                        simp [evalBinop, devBinOpCore, coreTy, Ty.scalarWidth,
                          hc, devTy, devBinResultTy, devWidth]
                  | gt =>
                      by_cases hc : Val.toIntOf Ty.i32 ba > Val.toIntOf Ty.i32 bb <;>
                        simp [evalBinop, devBinOpCore, coreTy, Ty.scalarWidth,
                          hc, devTy, devBinResultTy, devWidth]
                  | le =>
                      by_cases hc : Val.toIntOf Ty.i32 ba ≤ Val.toIntOf Ty.i32 bb <;>
                        simp [evalBinop, devBinOpCore, coreTy, Ty.scalarWidth,
                          hc, devTy, devBinResultTy, devWidth]
                  | ge =>
                      by_cases hc : Val.toIntOf Ty.i32 ba ≥ Val.toIntOf Ty.i32 bb <;>
                        simp [evalBinop, devBinOpCore, coreTy, Ty.scalarWidth,
                          hc, devTy, devBinResultTy, devWidth]
              | i64 =>
                  cases op with
                  | band | bor | bxor | shl =>
                      simp [evalBinop, devBinOpCore, coreTy, Ty.scalarWidth,
                        Val.maskToWidth, devTy, devBinResultTy, devWidth]
                      omega
                  | shr =>
                      simp [evalBinop, devBinOpCore, coreTy, Ty.scalarWidth,
                        Ty.isSigned, devTy, devBinResultTy, devWidth]
                      have h1 := (clampPack 64 true
                        (Val.toIntOf Ty.i64 ba >>> (bb.toNat % 64))).isLt
                      omega
                  | eq =>
                      by_cases hc : Val.toIntOf Ty.i64 ba = Val.toIntOf Ty.i64 bb <;>
                        simp [evalBinop, devBinOpCore, coreTy, Ty.scalarWidth,
                          hc, devTy, devBinResultTy, devWidth]
                  | ne =>
                      by_cases hc : Val.toIntOf Ty.i64 ba ≠ Val.toIntOf Ty.i64 bb <;>
                        simp [evalBinop, devBinOpCore, coreTy, Ty.scalarWidth,
                          hc, devTy, devBinResultTy, devWidth]
                  | lt =>
                      by_cases hc : Val.toIntOf Ty.i64 ba < Val.toIntOf Ty.i64 bb <;>
                        simp [evalBinop, devBinOpCore, coreTy, Ty.scalarWidth,
                          hc, devTy, devBinResultTy, devWidth]
                  | gt =>
                      by_cases hc : Val.toIntOf Ty.i64 ba > Val.toIntOf Ty.i64 bb <;>
                        simp [evalBinop, devBinOpCore, coreTy, Ty.scalarWidth,
                          hc, devTy, devBinResultTy, devWidth]
                  | le =>
                      by_cases hc : Val.toIntOf Ty.i64 ba ≤ Val.toIntOf Ty.i64 bb <;>
                        simp [evalBinop, devBinOpCore, coreTy, Ty.scalarWidth,
                          hc, devTy, devBinResultTy, devWidth]
                  | ge =>
                      by_cases hc : Val.toIntOf Ty.i64 ba ≥ Val.toIntOf Ty.i64 bb <;>
                        simp [evalBinop, devBinOpCore, coreTy, Ty.scalarWidth,
                          hc, devTy, devBinResultTy, devWidth]
  | unop ty op a ih =>
      intro w hwt hvb hargs h
      simp only [devWellTyped, Bool.and_eq_true, decide_eq_true_eq, and_assoc]
        at hwt
      obtain ⟨hty, hta, htya⟩ := hwt
      cases ha : devCoreVal params args a with
      | none => simp [devCoreVal, ha] at h
      | some va =>
          obtain ⟨ba, rfl, hba⟩ := ih va hta hvb hargs ha
          simp only [devCoreVal, ha, Option.some.injEq] at h
          refine ⟨(evalUnop (coreTy ty) (devUnOpCore op) ba).1, h.symm, ?_⟩
          cases ty with
          | v128 => simp at hty
          | i32 =>
              cases op with
              | bnot =>
                  simp [evalUnop, devUnOpCore, coreTy, Ty.scalarWidth,
                    Val.maskToWidth, devTy, devUnResultTy, devWidth]
                  omega
              | lnot =>
                  by_cases hc : Val.maskToWidth 32 ba = 0
                  · simp only [evalUnop, devUnOpCore, coreTy, Ty.scalarWidth]
                    show (if Val.maskToWidth 32 ba = 0 then (1 : BitVec 128)
                        else 0).toNat <
                      2 ^ devWidth (devTy params
                        (DevExpr.unop WTy.i32 DevUnOp.lnot a))
                    rw [if_pos hc]
                    simp [devTy, devUnResultTy, devWidth]
                  · simp only [evalUnop, devUnOpCore, coreTy, Ty.scalarWidth]
                    show (if Val.maskToWidth 32 ba = 0 then (1 : BitVec 128)
                        else 0).toNat <
                      2 ^ devWidth (devTy params
                        (DevExpr.unop WTy.i32 DevUnOp.lnot a))
                    rw [if_neg hc]
                    simp [devTy, devUnResultTy, devWidth]
          | i64 =>
              cases op with
              | bnot =>
                  simp [evalUnop, devUnOpCore, coreTy, Ty.scalarWidth,
                    Val.maskToWidth, devTy, devUnResultTy, devWidth]
                  omega
              | lnot =>
                  by_cases hc : Val.maskToWidth 64 ba = 0
                  · simp only [evalUnop, devUnOpCore, coreTy, Ty.scalarWidth]
                    show (if Val.maskToWidth 64 ba = 0 then (1 : BitVec 128)
                        else 0).toNat <
                      2 ^ devWidth (devTy params
                        (DevExpr.unop WTy.i64 DevUnOp.lnot a))
                    rw [if_pos hc]
                    simp [devTy, devUnResultTy, devWidth]
                  · simp only [evalUnop, devUnOpCore, coreTy, Ty.scalarWidth]
                    show (if Val.maskToWidth 64 ba = 0 then (1 : BitVec 128)
                        else 0).toNat <
                      2 ^ devWidth (devTy params
                        (DevExpr.unop WTy.i64 DevUnOp.lnot a))
                    rw [if_neg hc]
                    simp [devTy, devUnResultTy, devWidth]

theorem devCoreVal_of_evalExpr (params : List (String × Ty))
    (args : List Val) (kind : FnKind) (slices : List SliceRef) (mem : Mem) :
    ∀ (de : DevExpr) (v : Val) (c : CovMask),
      evalExpr kind slices (envOfParams params args) mem (devToCore params de) =
        some (v, c) →
      devCoreVal params args de = some v := by
  intro de
  induction de with
  | lit ty v =>
      intro w c h
      cases hof : Val.ofTy (coreTy ty) v with
      | none => simp [devToCore, evalExpr, hof] at h
      | some val =>
          simp only [devToCore, evalExpr, hof, Option.some.injEq,
            Prod.mk.injEq] at h
          obtain ⟨rfl, -⟩ := h
          simp [devCoreVal, hof]
  | var idx =>
      intro w c h
      simp only [devToCore, evalExpr] at h
      obtain ⟨a, ha⟩ : ∃ a, envLookup (envOfParams params args)
          (params.getD idx ("", Ty.i32)).1 = some a := by
        cases henv : envLookup (envOfParams params args)
            (params.getD idx ("", Ty.i32)).1 with
        | none => rw [henv] at h; simp at h
        | some a => exact ⟨a, rfl⟩
      rw [ha] at h
      simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, -⟩ := h
      simp only [List.getD_eq_getElem?_getD] at ha
      simp only [devCoreVal, List.getD_eq_getElem?_getD]
      exact ha
  | binop ty op a b iha ihb =>
      intro w c h
      cases ha : evalExpr kind slices (envOfParams params args) mem
          (devToCore params a) with
      | none => simp [devToCore, evalExpr, ha, scalarOf] at h
      | some pa =>
          obtain ⟨va, ca⟩ := pa
          cases hb : evalExpr kind slices (envOfParams params args) mem
              (devToCore params b) with
          | none => simp [devToCore, evalExpr, ha, hb, scalarOf] at h
          | some pb =>
              obtain ⟨vb, cb⟩ := pb
              have hva := iha va ca ha
              have hvb := ihb vb cb hb
              cases va with
              | scalar ba =>
                  cases vb with
                  | scalar bb =>
                      simp only [devToCore, evalExpr, ha, hb, scalarOf,
                        Option.some.injEq, Prod.mk.injEq] at h
                      simp [devCoreVal, hva, hvb, h]
                  | structVal fs => simp [devToCore, evalExpr, ha, hb, scalarOf] at h
                  | enumVal tg pl => simp [devToCore, evalExpr, ha, hb, scalarOf] at h
                  | voidVal => simp [devToCore, evalExpr, ha, hb, scalarOf] at h
              | structVal fs => simp [devToCore, evalExpr, ha, hb, scalarOf] at h
              | enumVal tg pl => simp [devToCore, evalExpr, ha, hb, scalarOf] at h
              | voidVal => simp [devToCore, evalExpr, ha, hb, scalarOf] at h
  | unop ty op a ih =>
      intro w c h
      cases ha : evalExpr kind slices (envOfParams params args) mem
          (devToCore params a) with
      | none => simp [devToCore, evalExpr, ha, scalarOf] at h
      | some pa =>
          obtain ⟨va, ca⟩ := pa
          have hva := ih va ca ha
          cases va with
          | scalar ba =>
              simp only [devToCore, evalExpr, ha, scalarOf,
                Option.some.injEq, Prod.mk.injEq] at h
              obtain ⟨h1, -⟩ := h
              simp only [devCoreVal, hva, Option.some.injEq]
          | structVal fs => simp [devToCore, evalExpr, ha, scalarOf] at h
          | enumVal tg pl => simp [devToCore, evalExpr, ha, scalarOf] at h
          | voidVal => simp [devToCore, evalExpr, ha, scalarOf] at h



theorem wasmValOfTy_evalBinop_i32_band (ba bb : BitVec 128)
    (hba : ba.toNat < 2 ^ 32) (hbb : bb.toNat < 2 ^ 32) :
    wasmValOfTy Ty.i32 (.scalar (evalBinop Ty.i32 BinOp.band ba bb).1) =
      .i32 (BitVec.ofNat 32 ba.toNat &&& BitVec.ofNat 32 bb.toNat) := by
  rw [← widen128_ofNat32_of_lt32 ba hba, ← widen128_ofNat32_of_lt32 bb hbb]
  simp [wasmValOfTy, evalBinop_i32_band, ofNat32_toNat_self, mod128_of_lt32,
    BitVec.toNat_setWidth, ofNat128_toNat_of_lt32, Nat.mod_eq_of_lt hba,
    Nat.mod_eq_of_lt hbb,
    Nat.mod_eq_of_lt (show ba.toNat < 2 ^ 128 by omega),
    Nat.mod_eq_of_lt (show bb.toNat < 2 ^ 128 by omega)]

theorem wasmValOfTy_evalBinop_i32_bor (ba bb : BitVec 128)
    (hba : ba.toNat < 2 ^ 32) (hbb : bb.toNat < 2 ^ 32) :
    wasmValOfTy Ty.i32 (.scalar (evalBinop Ty.i32 BinOp.bor ba bb).1) =
      .i32 (BitVec.ofNat 32 ba.toNat ||| BitVec.ofNat 32 bb.toNat) := by
  rw [← widen128_ofNat32_of_lt32 ba hba, ← widen128_ofNat32_of_lt32 bb hbb]
  simp [wasmValOfTy, evalBinop_i32_bor, ofNat32_toNat_self, mod128_of_lt32,
    BitVec.toNat_setWidth, ofNat128_toNat_of_lt32, Nat.mod_eq_of_lt hba,
    Nat.mod_eq_of_lt hbb,
    Nat.mod_eq_of_lt (show ba.toNat < 2 ^ 128 by omega),
    Nat.mod_eq_of_lt (show bb.toNat < 2 ^ 128 by omega)]

theorem wasmValOfTy_evalBinop_i32_bxor (ba bb : BitVec 128)
    (hba : ba.toNat < 2 ^ 32) (hbb : bb.toNat < 2 ^ 32) :
    wasmValOfTy Ty.i32 (.scalar (evalBinop Ty.i32 BinOp.bxor ba bb).1) =
      .i32 (BitVec.ofNat 32 ba.toNat ^^^ BitVec.ofNat 32 bb.toNat) := by
  rw [← widen128_ofNat32_of_lt32 ba hba, ← widen128_ofNat32_of_lt32 bb hbb]
  simp [wasmValOfTy, evalBinop_i32_bxor, ofNat32_toNat_self, mod128_of_lt32,
    BitVec.toNat_setWidth, ofNat128_toNat_of_lt32, Nat.mod_eq_of_lt hba,
    Nat.mod_eq_of_lt hbb,
    Nat.mod_eq_of_lt (show ba.toNat < 2 ^ 128 by omega),
    Nat.mod_eq_of_lt (show bb.toNat < 2 ^ 128 by omega)]

theorem wasmValOfTy_evalBinop_i32_shl (ba bb : BitVec 128)
    (hba : ba.toNat < 2 ^ 32) (hbb : bb.toNat < 2 ^ 32) :
    wasmValOfTy Ty.i32 (.scalar (evalBinop Ty.i32 BinOp.shl ba bb).1) =
      .i32 (BitVec.ofNat 32 ba.toNat <<< ((BitVec.ofNat 32 bb.toNat).toNat % 32)) := by
  rw [← widen128_ofNat32_of_lt32 ba hba, ← widen128_ofNat32_of_lt32 bb hbb]
  simp [wasmValOfTy, evalBinop_i32_shl, ofNat32_toNat_self, mod128_of_lt32,
    BitVec.toNat_setWidth, ofNat128_toNat_of_lt32, Nat.mod_eq_of_lt hba,
    Nat.mod_eq_of_lt hbb,
    Nat.mod_eq_of_lt (show ba.toNat < 2 ^ 128 by omega),
    Nat.mod_eq_of_lt (show bb.toNat < 2 ^ 128 by omega)]
  apply BitVec.eq_of_toNat_eq
  simp [BitVec.toNat_ofNat, BitVec.toNat_shiftLeft, BitVec.toNat_setWidth,
    Nat.shiftLeft_eq, Nat.mul_mod, Nat.mod_eq_of_lt hba,
    Nat.mod_eq_of_lt (show ba.toNat < 2 ^ 128 by omega)]

theorem wasmValOfTy_evalBinop_i32_shr (ba bb : BitVec 128)
    (hba : ba.toNat < 2 ^ 32) (hbb : bb.toNat < 2 ^ 32) :
    wasmValOfTy Ty.i32 (.scalar (evalBinop Ty.i32 BinOp.shr ba bb).1) =
      .i32 (BitVec.ofInt 32 (WVal.s32 (BitVec.ofNat 32 ba.toNat) / 2 ^ ((BitVec.ofNat 32 bb.toNat).toNat % 32))) := by
  rw [← widen128_ofNat32_of_lt32 ba hba, ← widen128_ofNat32_of_lt32 bb hbb]
  simp [wasmValOfTy, evalBinop_i32_shr, ofNat32_toNat_self, mod128_of_lt32,
    BitVec.toNat_setWidth, ofNat128_toNat_of_lt32, Nat.mod_eq_of_lt hba,
    Nat.mod_eq_of_lt hbb,
    Nat.mod_eq_of_lt (show ba.toNat < 2 ^ 128 by omega),
    Nat.mod_eq_of_lt (show bb.toNat < 2 ^ 128 by omega)]
  apply BitVec.eq_of_toNat_eq
  simp [BitVec.toNat_ofNat, BitVec.toNat_ofInt]
  omega

theorem wasmValOfTy_evalBinop_i32_eq (ba bb : BitVec 128)
    (hba : ba.toNat < 2 ^ 32) (hbb : bb.toNat < 2 ^ 32) :
    wasmValOfTy Ty.i32 (.scalar (evalBinop Ty.i32 BinOp.eq ba bb).1) =
      .i32 (if BitVec.ofNat 32 ba.toNat = BitVec.ofNat 32 bb.toNat then 1 else 0) := by
  rw [← widen128_ofNat32_of_lt32 ba hba, ← widen128_ofNat32_of_lt32 bb hbb]
  simp [wasmValOfTy, evalBinop_i32_eq, ofNat32_toNat_self, mod128_of_lt32,
    BitVec.toNat_setWidth, ofNat128_toNat_of_lt32, Nat.mod_eq_of_lt hba,
    Nat.mod_eq_of_lt hbb,
    Nat.mod_eq_of_lt (show ba.toNat < 2 ^ 128 by omega),
    Nat.mod_eq_of_lt (show bb.toNat < 2 ^ 128 by omega)]

theorem wasmValOfTy_evalBinop_i32_ne (ba bb : BitVec 128)
    (hba : ba.toNat < 2 ^ 32) (hbb : bb.toNat < 2 ^ 32) :
    wasmValOfTy Ty.i32 (.scalar (evalBinop Ty.i32 BinOp.ne ba bb).1) =
      .i32 (if BitVec.ofNat 32 ba.toNat ≠ BitVec.ofNat 32 bb.toNat then 1 else 0) := by
  rw [← widen128_ofNat32_of_lt32 ba hba, ← widen128_ofNat32_of_lt32 bb hbb]
  simp [wasmValOfTy, evalBinop_i32_ne, ofNat32_toNat_self, mod128_of_lt32,
    BitVec.toNat_setWidth, ofNat128_toNat_of_lt32, Nat.mod_eq_of_lt hba,
    Nat.mod_eq_of_lt hbb,
    Nat.mod_eq_of_lt (show ba.toNat < 2 ^ 128 by omega),
    Nat.mod_eq_of_lt (show bb.toNat < 2 ^ 128 by omega)]

theorem wasmValOfTy_evalBinop_i32_lt (ba bb : BitVec 128)
    (hba : ba.toNat < 2 ^ 32) (hbb : bb.toNat < 2 ^ 32) :
    wasmValOfTy Ty.i32 (.scalar (evalBinop Ty.i32 BinOp.lt ba bb).1) =
      .i32 (if WVal.s32 (BitVec.ofNat 32 ba.toNat) < WVal.s32 (BitVec.ofNat 32 bb.toNat) then 1 else 0) := by
  rw [← widen128_ofNat32_of_lt32 ba hba, ← widen128_ofNat32_of_lt32 bb hbb]
  simp [wasmValOfTy, evalBinop_i32_lt, ofNat32_toNat_self, mod128_of_lt32,
    BitVec.toNat_setWidth, ofNat128_toNat_of_lt32, Nat.mod_eq_of_lt hba,
    Nat.mod_eq_of_lt hbb,
    Nat.mod_eq_of_lt (show ba.toNat < 2 ^ 128 by omega),
    Nat.mod_eq_of_lt (show bb.toNat < 2 ^ 128 by omega)]

theorem wasmValOfTy_evalBinop_i32_gt (ba bb : BitVec 128)
    (hba : ba.toNat < 2 ^ 32) (hbb : bb.toNat < 2 ^ 32) :
    wasmValOfTy Ty.i32 (.scalar (evalBinop Ty.i32 BinOp.gt ba bb).1) =
      .i32 (if WVal.s32 (BitVec.ofNat 32 ba.toNat) > WVal.s32 (BitVec.ofNat 32 bb.toNat) then 1 else 0) := by
  rw [← widen128_ofNat32_of_lt32 ba hba, ← widen128_ofNat32_of_lt32 bb hbb]
  simp [wasmValOfTy, evalBinop_i32_gt, ofNat32_toNat_self, mod128_of_lt32,
    BitVec.toNat_setWidth, ofNat128_toNat_of_lt32, Nat.mod_eq_of_lt hba,
    Nat.mod_eq_of_lt hbb,
    Nat.mod_eq_of_lt (show ba.toNat < 2 ^ 128 by omega),
    Nat.mod_eq_of_lt (show bb.toNat < 2 ^ 128 by omega)]

theorem wasmValOfTy_evalBinop_i32_le (ba bb : BitVec 128)
    (hba : ba.toNat < 2 ^ 32) (hbb : bb.toNat < 2 ^ 32) :
    wasmValOfTy Ty.i32 (.scalar (evalBinop Ty.i32 BinOp.le ba bb).1) =
      .i32 (if WVal.s32 (BitVec.ofNat 32 ba.toNat) ≤ WVal.s32 (BitVec.ofNat 32 bb.toNat) then 1 else 0) := by
  rw [← widen128_ofNat32_of_lt32 ba hba, ← widen128_ofNat32_of_lt32 bb hbb]
  simp [wasmValOfTy, evalBinop_i32_le, ofNat32_toNat_self, mod128_of_lt32,
    BitVec.toNat_setWidth, ofNat128_toNat_of_lt32, Nat.mod_eq_of_lt hba,
    Nat.mod_eq_of_lt hbb,
    Nat.mod_eq_of_lt (show ba.toNat < 2 ^ 128 by omega),
    Nat.mod_eq_of_lt (show bb.toNat < 2 ^ 128 by omega)]

theorem wasmValOfTy_evalBinop_i32_ge (ba bb : BitVec 128)
    (hba : ba.toNat < 2 ^ 32) (hbb : bb.toNat < 2 ^ 32) :
    wasmValOfTy Ty.i32 (.scalar (evalBinop Ty.i32 BinOp.ge ba bb).1) =
      .i32 (if WVal.s32 (BitVec.ofNat 32 ba.toNat) ≥ WVal.s32 (BitVec.ofNat 32 bb.toNat) then 1 else 0) := by
  rw [← widen128_ofNat32_of_lt32 ba hba, ← widen128_ofNat32_of_lt32 bb hbb]
  simp [wasmValOfTy, evalBinop_i32_ge, ofNat32_toNat_self, mod128_of_lt32,
    BitVec.toNat_setWidth, ofNat128_toNat_of_lt32, Nat.mod_eq_of_lt hba,
    Nat.mod_eq_of_lt hbb,
    Nat.mod_eq_of_lt (show ba.toNat < 2 ^ 128 by omega),
    Nat.mod_eq_of_lt (show bb.toNat < 2 ^ 128 by omega)]

theorem wasmValOfTy_evalUnop_i32_bnot (ba : BitVec 128)
    (hba : ba.toNat < 2 ^ 32) :
    wasmValOfTy Ty.i32 (.scalar (evalUnop Ty.i32 UnOp.bnot ba).1) =
      .i32 (BitVec.ofNat 32 ba.toNat ^^^ BitVec.allOnes 32) := by
  rw [← widen128_ofNat32_of_lt32 ba hba]
  simp [wasmValOfTy, evalUnop_i32_bnot, ofNat32_toNat_self, mod128_of_lt32,
    BitVec.toNat_setWidth, ofNat128_toNat_of_lt32, Nat.mod_eq_of_lt hba,
    Nat.mod_eq_of_lt (show ba.toNat < 2 ^ 128 by omega)]

theorem wasmValOfTy_evalUnop_i32_lnot (ba : BitVec 128)
    (hba : ba.toNat < 2 ^ 32) :
    wasmValOfTy Ty.i32 (.scalar (evalUnop Ty.i32 UnOp.lnot ba).1) =
      .i32 (if BitVec.ofNat 32 ba.toNat = 0 then 1 else 0) := by
  rw [← widen128_ofNat32_of_lt32 ba hba]
  simp [wasmValOfTy, evalUnop_i32_lnot, ofNat32_toNat_self, mod128_of_lt32,
    BitVec.toNat_setWidth, ofNat128_toNat_of_lt32, Nat.mod_eq_of_lt hba,
    Nat.mod_eq_of_lt (show ba.toNat < 2 ^ 128 by omega)]

theorem wasmValOfTy_evalBinop_i64_band (ba bb : BitVec 128)
    (hba : ba.toNat < 2 ^ 64) (hbb : bb.toNat < 2 ^ 64) :
    wasmValOfTy Ty.i64 (.scalar (evalBinop Ty.i64 BinOp.band ba bb).1) =
      .i64 (BitVec.ofNat 64 ba.toNat &&& BitVec.ofNat 64 bb.toNat) := by
  rw [← widen128_ofNat64_of_lt64 ba hba, ← widen128_ofNat64_of_lt64 bb hbb]
  simp [wasmValOfTy, evalBinop_i64_band, ofNat64_toNat_self, mod128_of_lt64,
    BitVec.toNat_setWidth, ofNat128_toNat_of_lt64, Nat.mod_eq_of_lt hba,
    Nat.mod_eq_of_lt hbb,
    Nat.mod_eq_of_lt (show ba.toNat < 2 ^ 128 by omega),
    Nat.mod_eq_of_lt (show bb.toNat < 2 ^ 128 by omega)]

theorem wasmValOfTy_evalBinop_i64_bor (ba bb : BitVec 128)
    (hba : ba.toNat < 2 ^ 64) (hbb : bb.toNat < 2 ^ 64) :
    wasmValOfTy Ty.i64 (.scalar (evalBinop Ty.i64 BinOp.bor ba bb).1) =
      .i64 (BitVec.ofNat 64 ba.toNat ||| BitVec.ofNat 64 bb.toNat) := by
  rw [← widen128_ofNat64_of_lt64 ba hba, ← widen128_ofNat64_of_lt64 bb hbb]
  simp [wasmValOfTy, evalBinop_i64_bor, ofNat64_toNat_self, mod128_of_lt64,
    BitVec.toNat_setWidth, ofNat128_toNat_of_lt64, Nat.mod_eq_of_lt hba,
    Nat.mod_eq_of_lt hbb,
    Nat.mod_eq_of_lt (show ba.toNat < 2 ^ 128 by omega),
    Nat.mod_eq_of_lt (show bb.toNat < 2 ^ 128 by omega)]

theorem wasmValOfTy_evalBinop_i64_bxor (ba bb : BitVec 128)
    (hba : ba.toNat < 2 ^ 64) (hbb : bb.toNat < 2 ^ 64) :
    wasmValOfTy Ty.i64 (.scalar (evalBinop Ty.i64 BinOp.bxor ba bb).1) =
      .i64 (BitVec.ofNat 64 ba.toNat ^^^ BitVec.ofNat 64 bb.toNat) := by
  rw [← widen128_ofNat64_of_lt64 ba hba, ← widen128_ofNat64_of_lt64 bb hbb]
  simp [wasmValOfTy, evalBinop_i64_bxor, ofNat64_toNat_self, mod128_of_lt64,
    BitVec.toNat_setWidth, ofNat128_toNat_of_lt64, Nat.mod_eq_of_lt hba,
    Nat.mod_eq_of_lt hbb,
    Nat.mod_eq_of_lt (show ba.toNat < 2 ^ 128 by omega),
    Nat.mod_eq_of_lt (show bb.toNat < 2 ^ 128 by omega)]

theorem wasmValOfTy_evalBinop_i64_shl (ba bb : BitVec 128)
    (hba : ba.toNat < 2 ^ 64) (hbb : bb.toNat < 2 ^ 64) :
    wasmValOfTy Ty.i64 (.scalar (evalBinop Ty.i64 BinOp.shl ba bb).1) =
      .i64 (BitVec.ofNat 64 ba.toNat <<< ((BitVec.ofNat 64 bb.toNat).toNat % 64)) := by
  rw [← widen128_ofNat64_of_lt64 ba hba, ← widen128_ofNat64_of_lt64 bb hbb]
  simp [wasmValOfTy, evalBinop_i64_shl, ofNat64_toNat_self, mod128_of_lt64,
    BitVec.toNat_setWidth, ofNat128_toNat_of_lt64, Nat.mod_eq_of_lt hba,
    Nat.mod_eq_of_lt hbb,
    Nat.mod_eq_of_lt (show ba.toNat < 2 ^ 128 by omega),
    Nat.mod_eq_of_lt (show bb.toNat < 2 ^ 128 by omega)]
  apply BitVec.eq_of_toNat_eq
  simp [BitVec.toNat_ofNat, BitVec.toNat_shiftLeft, BitVec.toNat_setWidth,
    Nat.shiftLeft_eq, Nat.mul_mod, Nat.mod_eq_of_lt hba,
    Nat.mod_eq_of_lt (show ba.toNat < 2 ^ 128 by omega)]

theorem wasmValOfTy_evalBinop_i64_shr (ba bb : BitVec 128)
    (hba : ba.toNat < 2 ^ 64) (hbb : bb.toNat < 2 ^ 64) :
    wasmValOfTy Ty.i64 (.scalar (evalBinop Ty.i64 BinOp.shr ba bb).1) =
      .i64 (BitVec.ofInt 64 (WVal.s64 (BitVec.ofNat 64 ba.toNat) / 2 ^ ((BitVec.ofNat 64 bb.toNat).toNat % 64))) := by
  rw [← widen128_ofNat64_of_lt64 ba hba, ← widen128_ofNat64_of_lt64 bb hbb]
  simp [wasmValOfTy, evalBinop_i64_shr, ofNat64_toNat_self, mod128_of_lt64,
    BitVec.toNat_setWidth, ofNat128_toNat_of_lt64, Nat.mod_eq_of_lt hba,
    Nat.mod_eq_of_lt hbb,
    Nat.mod_eq_of_lt (show ba.toNat < 2 ^ 128 by omega),
    Nat.mod_eq_of_lt (show bb.toNat < 2 ^ 128 by omega)]
  apply BitVec.eq_of_toNat_eq
  simp [BitVec.toNat_ofNat, BitVec.toNat_ofInt]
  omega

theorem wasmValOfTy_evalBinop_i64_eq (ba bb : BitVec 128)
    (hba : ba.toNat < 2 ^ 64) (hbb : bb.toNat < 2 ^ 64) :
    wasmValOfTy Ty.i32 (.scalar (evalBinop Ty.i64 BinOp.eq ba bb).1) =
      .i32 (if BitVec.ofNat 64 ba.toNat = BitVec.ofNat 64 bb.toNat then 1 else 0) := by
  rw [← widen128_ofNat64_of_lt64 ba hba, ← widen128_ofNat64_of_lt64 bb hbb]
  simp [wasmValOfTy, evalBinop_i64_eq, ofNat32_toNat_self, mod128_of_lt32,
    BitVec.toNat_setWidth, ofNat128_toNat_of_lt64, Nat.mod_eq_of_lt hba,
    Nat.mod_eq_of_lt hbb,
    Nat.mod_eq_of_lt (show ba.toNat < 2 ^ 128 by omega),
    Nat.mod_eq_of_lt (show bb.toNat < 2 ^ 128 by omega)]

theorem wasmValOfTy_evalBinop_i64_ne (ba bb : BitVec 128)
    (hba : ba.toNat < 2 ^ 64) (hbb : bb.toNat < 2 ^ 64) :
    wasmValOfTy Ty.i32 (.scalar (evalBinop Ty.i64 BinOp.ne ba bb).1) =
      .i32 (if BitVec.ofNat 64 ba.toNat ≠ BitVec.ofNat 64 bb.toNat then 1 else 0) := by
  rw [← widen128_ofNat64_of_lt64 ba hba, ← widen128_ofNat64_of_lt64 bb hbb]
  simp [wasmValOfTy, evalBinop_i64_ne, ofNat32_toNat_self, mod128_of_lt32,
    BitVec.toNat_setWidth, ofNat128_toNat_of_lt64, Nat.mod_eq_of_lt hba,
    Nat.mod_eq_of_lt hbb,
    Nat.mod_eq_of_lt (show ba.toNat < 2 ^ 128 by omega),
    Nat.mod_eq_of_lt (show bb.toNat < 2 ^ 128 by omega)]

theorem wasmValOfTy_evalBinop_i64_lt (ba bb : BitVec 128)
    (hba : ba.toNat < 2 ^ 64) (hbb : bb.toNat < 2 ^ 64) :
    wasmValOfTy Ty.i32 (.scalar (evalBinop Ty.i64 BinOp.lt ba bb).1) =
      .i32 (if WVal.s64 (BitVec.ofNat 64 ba.toNat) < WVal.s64 (BitVec.ofNat 64 bb.toNat) then 1 else 0) := by
  rw [← widen128_ofNat64_of_lt64 ba hba, ← widen128_ofNat64_of_lt64 bb hbb]
  simp [wasmValOfTy, evalBinop_i64_lt, ofNat32_toNat_self, mod128_of_lt32,
    BitVec.toNat_setWidth, ofNat128_toNat_of_lt64, Nat.mod_eq_of_lt hba,
    Nat.mod_eq_of_lt hbb,
    Nat.mod_eq_of_lt (show ba.toNat < 2 ^ 128 by omega),
    Nat.mod_eq_of_lt (show bb.toNat < 2 ^ 128 by omega)]

theorem wasmValOfTy_evalBinop_i64_gt (ba bb : BitVec 128)
    (hba : ba.toNat < 2 ^ 64) (hbb : bb.toNat < 2 ^ 64) :
    wasmValOfTy Ty.i32 (.scalar (evalBinop Ty.i64 BinOp.gt ba bb).1) =
      .i32 (if WVal.s64 (BitVec.ofNat 64 ba.toNat) > WVal.s64 (BitVec.ofNat 64 bb.toNat) then 1 else 0) := by
  rw [← widen128_ofNat64_of_lt64 ba hba, ← widen128_ofNat64_of_lt64 bb hbb]
  simp [wasmValOfTy, evalBinop_i64_gt, ofNat32_toNat_self, mod128_of_lt32,
    BitVec.toNat_setWidth, ofNat128_toNat_of_lt64, Nat.mod_eq_of_lt hba,
    Nat.mod_eq_of_lt hbb,
    Nat.mod_eq_of_lt (show ba.toNat < 2 ^ 128 by omega),
    Nat.mod_eq_of_lt (show bb.toNat < 2 ^ 128 by omega)]

theorem wasmValOfTy_evalBinop_i64_le (ba bb : BitVec 128)
    (hba : ba.toNat < 2 ^ 64) (hbb : bb.toNat < 2 ^ 64) :
    wasmValOfTy Ty.i32 (.scalar (evalBinop Ty.i64 BinOp.le ba bb).1) =
      .i32 (if WVal.s64 (BitVec.ofNat 64 ba.toNat) ≤ WVal.s64 (BitVec.ofNat 64 bb.toNat) then 1 else 0) := by
  rw [← widen128_ofNat64_of_lt64 ba hba, ← widen128_ofNat64_of_lt64 bb hbb]
  simp [wasmValOfTy, evalBinop_i64_le, ofNat32_toNat_self, mod128_of_lt32,
    BitVec.toNat_setWidth, ofNat128_toNat_of_lt64, Nat.mod_eq_of_lt hba,
    Nat.mod_eq_of_lt hbb,
    Nat.mod_eq_of_lt (show ba.toNat < 2 ^ 128 by omega),
    Nat.mod_eq_of_lt (show bb.toNat < 2 ^ 128 by omega)]

theorem wasmValOfTy_evalBinop_i64_ge (ba bb : BitVec 128)
    (hba : ba.toNat < 2 ^ 64) (hbb : bb.toNat < 2 ^ 64) :
    wasmValOfTy Ty.i32 (.scalar (evalBinop Ty.i64 BinOp.ge ba bb).1) =
      .i32 (if WVal.s64 (BitVec.ofNat 64 ba.toNat) ≥ WVal.s64 (BitVec.ofNat 64 bb.toNat) then 1 else 0) := by
  rw [← widen128_ofNat64_of_lt64 ba hba, ← widen128_ofNat64_of_lt64 bb hbb]
  simp [wasmValOfTy, evalBinop_i64_ge, ofNat32_toNat_self, mod128_of_lt32,
    BitVec.toNat_setWidth, ofNat128_toNat_of_lt64, Nat.mod_eq_of_lt hba,
    Nat.mod_eq_of_lt hbb,
    Nat.mod_eq_of_lt (show ba.toNat < 2 ^ 128 by omega),
    Nat.mod_eq_of_lt (show bb.toNat < 2 ^ 128 by omega)]

theorem wasmValOfTy_evalUnop_i64_bnot (ba : BitVec 128)
    (hba : ba.toNat < 2 ^ 64) :
    wasmValOfTy Ty.i64 (.scalar (evalUnop Ty.i64 UnOp.bnot ba).1) =
      .i64 (BitVec.ofNat 64 ba.toNat ^^^ BitVec.allOnes 64) := by
  rw [← widen128_ofNat64_of_lt64 ba hba]
  simp [wasmValOfTy, evalUnop_i64_bnot, ofNat32_toNat_self, mod128_of_lt32,
    BitVec.toNat_setWidth, ofNat128_toNat_of_lt64, Nat.mod_eq_of_lt hba,
    Nat.mod_eq_of_lt (show ba.toNat < 2 ^ 128 by omega)]

theorem wasmValOfTy_evalUnop_i64_lnot (ba : BitVec 128)
    (hba : ba.toNat < 2 ^ 64) :
    wasmValOfTy Ty.i32 (.scalar (evalUnop Ty.i64 UnOp.lnot ba).1) =
      .i32 (if BitVec.ofNat 64 ba.toNat = 0 then 1 else 0) := by
  rw [← widen128_ofNat64_of_lt64 ba hba]
  simp [wasmValOfTy, evalUnop_i64_lnot, ofNat32_toNat_self, mod128_of_lt32,
    BitVec.toNat_setWidth, ofNat128_toNat_of_lt64, Nat.mod_eq_of_lt hba,
    Nat.mod_eq_of_lt (show ba.toNat < 2 ^ 128 by omega)]


theorem getElem?_middle (pre mid post : List AuditInstr) (k : Nat) :
    (pre ++ (mid ++ post))[pre.length + k]? = (mid ++ post)[k]? := by
  rw [List.getElem?_append_right (Nat.le_add_right _ _),
    Nat.add_sub_cancel_left]

theorem execInstrs_devExpr (mod : AuditModule) (params : List (String × Ty))
    (args : List Val) (hnd : (params.map Prod.fst).Nodup)
    (hlen : params.length ≤ args.length) :
    ∀ (de : DevExpr) (pre post : List AuditInstr) (st : WState),
      mod.funcBodies.getD st.func [] = pre ++ compileDevExpr params de ++ post →
      st.pc = pre.length →
      devWellTyped params de = true →
      devVarBound params de = true →
      (∀ idx (hi : idx < params.length), ∃ b,
        args.getD idx (zeroValOfTy (params.getD idx ("", Ty.i32)).2) =
          .scalar b ∧
        b.toNat < 2 ^ devWidth (tyToWTy (params.getD idx ("", Ty.i32)).2) ∧
        st.locals[idx]? =
          some (wasmValOfTy (params.getD idx ("", Ty.i32)).2 (.scalar b))) →
      ∀ (v : Val), devCoreVal params args de = some v →
      execInstrs mod st (compileDevExpr params de) =
        some { st with pc := pre.length + (compileDevExpr params de).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params de)) v] } := by
  intro de
  induction de with
  | lit ty v =>
      intro pre post st hbody hpcEq hwt hvb hlocals w hcore
      have hbody' : (mod.funcBodies[st.func]?).getD [] =
          pre ++ compileDevExpr params (.lit ty v) ++ post := hbody
      cases ty with
      | i32 =>
          have hpc1 : ((mod.funcBodies[st.func]?).getD [])[st.pc]? =
              some (AuditInstr.i32Const (BitVec.ofNat 32 v.toNat)) := by
            rw [hbody', hpcEq]
            simp [compileDevExpr, List.append_assoc,
              List.getElem?_append_right (Nat.le_refl _)]
          have hw : w = .scalar (Val.maskToWidth 32 v) := by
            simpa [devCoreVal, Val.ofTy, coreTy, Ty.scalarWidth] using hcore.symm
          simp only [compileDevExpr, execInstrs,
            wasmStep_i32Const mod st _ hpc1]
          cases st
          simp only [WState.mk.injEq, Option.some.injEq]
          refine ⟨trivial, by dsimp only at hpcEq; simp [hpcEq], trivial, ?_, trivial, trivial, trivial, trivial⟩
          rw [hw]
          simp [wasmValOfTy, coreTy, devTy, Val.maskToWidth,
            BitVec.toNat_ofNat, Nat.mod_mod, mod_2_32_128]
          try (apply BitVec.eq_of_toNat_eq; simp [BitVec.toNat_setWidth, BitVec.toNat_ofNat, Nat.mod_mod, Nat.mod_eq_of_lt v.isLt])
      | i64 =>
          have hpc1 : ((mod.funcBodies[st.func]?).getD [])[st.pc]? =
              some (AuditInstr.i64Const (BitVec.ofNat 64 v.toNat)) := by
            rw [hbody', hpcEq]
            simp [compileDevExpr, List.append_assoc,
              List.getElem?_append_right (Nat.le_refl _)]
          have hw : w = .scalar (Val.maskToWidth 64 v) := by
            simpa [devCoreVal, Val.ofTy, coreTy, Ty.scalarWidth] using hcore.symm
          simp only [compileDevExpr, execInstrs,
            wasmStep_i64Const mod st _ hpc1]
          cases st
          simp only [WState.mk.injEq, Option.some.injEq]
          refine ⟨trivial, by dsimp only at hpcEq; simp [hpcEq], trivial, ?_, trivial, trivial, trivial, trivial⟩
          rw [hw]
          simp [wasmValOfTy, coreTy, devTy, Val.maskToWidth,
            BitVec.toNat_ofNat, Nat.mod_mod, mod_2_64_128]
          try (apply BitVec.eq_of_toNat_eq; simp [BitVec.toNat_setWidth, BitVec.toNat_ofNat, Nat.mod_mod, Nat.mod_eq_of_lt v.isLt])
      | v128 =>
          have hpc1 : ((mod.funcBodies[st.func]?).getD [])[st.pc]? =
              some (AuditInstr.v128Const v) := by
            rw [hbody', hpcEq]
            simp [compileDevExpr, List.append_assoc,
              List.getElem?_append_right (Nat.le_refl _)]
          have hw : w = .scalar (Val.maskToWidth 128 v) := by
            simpa [devCoreVal, Val.ofTy, coreTy, Ty.scalarWidth] using hcore.symm
          simp only [compileDevExpr, execInstrs,
            wasmStep_v128Const mod st _ hpc1]
          cases st
          simp only [WState.mk.injEq, Option.some.injEq]
          refine ⟨trivial, by dsimp only at hpcEq; simp [hpcEq], trivial, ?_, trivial, trivial, trivial, trivial⟩
          rw [hw]
          simp [wasmValOfTy, coreTy, devTy, Val.maskToWidth,
            BitVec.toNat_ofNat, Nat.mod_mod]
          try (apply BitVec.eq_of_toNat_eq; simp [BitVec.toNat_setWidth, BitVec.toNat_ofNat, Nat.mod_mod, Nat.mod_eq_of_lt v.isLt])
  | var idx =>
      intro pre post st hbody hpcEq hwt hvb hlocals w hcore
      have hi : idx < params.length := of_decide_eq_true hvb
      obtain ⟨b, hbget, hbbound, hbloc⟩ := hlocals idx hi
      have hw : w = .scalar b := by
        simp only [devCoreVal] at hcore
        rw [envOfParams_lookup_getD params args idx hi hlen hnd] at hcore
        have h2 : args.getD idx (zeroValOfTy (params.getD idx ("", Ty.i32)).2) =
            w := Option.some.inj hcore
        exact h2.symm.trans hbget
      have hbody' : (mod.funcBodies[st.func]?).getD [] =
          pre ++ compileDevExpr params (.var idx) ++ post := hbody
      have hpc1 : ((mod.funcBodies[st.func]?).getD [])[st.pc]? =
          some (AuditInstr.localGet idx) := by
        rw [hbody', hpcEq]
        simp [compileDevExpr, List.append_assoc,
          List.getElem?_append_right (Nat.le_refl _)]
      simp only [compileDevExpr, execInstrs,
        wasmStep_localGet mod st _ _ hpc1 hbloc]
      cases st
      simp only [WState.mk.injEq, Option.some.injEq]
      refine ⟨trivial, by dsimp only at hpcEq; simp [hpcEq], trivial, ?_, trivial, trivial, trivial, trivial⟩
      rw [hw]; simp only [devTy]; rw [wasmValOfTy_coreTy_ty]
  | binop ty op a b iha ihb =>
      intro pre post st hbody hpcEq hwt hvb hlocals w hcore
      simp only [devWellTyped, Bool.and_eq_true, decide_eq_true_eq, and_assoc]
        at hwt
      obtain ⟨hty, hta, htb, htya, htyb⟩ := hwt
      simp only [devVarBound, Bool.and_eq_true, decide_eq_true_eq, and_assoc]
        at hvb
      obtain ⟨hva, hvb2⟩ := hvb
      have hargsN : ∀ idx (hi : idx < params.length), ∃ b,
          args.getD idx (zeroValOfTy (params.getD idx ("", Ty.i32)).2) =
            .scalar b ∧
          b.toNat < 2 ^ devWidth (tyToWTy (params.getD idx ("", Ty.i32)).2) :=
        fun idx hi => match hlocals idx hi with | ⟨b, hb1, hb2, _⟩ => ⟨b, hb1, hb2⟩
      cases ha : devCoreVal params args a with
      | none => simp [devCoreVal, ha] at hcore
      | some va =>
          cases hb : devCoreVal params args b with
          | none => simp [devCoreVal, ha, hb] at hcore
          | some vb =>
              obtain ⟨ba, rfl, hba⟩ :=
                devCoreVal_scalar_bound params args hlen hnd a va hta hva hargsN ha
              obtain ⟨bb, rfl, hbb⟩ :=
                devCoreVal_scalar_bound params args hlen hnd b vb htb hvb2 hargsN hb
              simp only [devCoreVal, ha, hb, Option.some.injEq] at hcore
              have hbodyA : mod.funcBodies.getD st.func [] =
                  pre ++ compileDevExpr params a ++
                    (compileDevExpr params b ++ [devBinInstr ty op] ++ post) := by
                rw [hbody]
                simp only [compileDevExpr, List.append_assoc]
              have hexecA := iha pre
                (compileDevExpr params b ++ [devBinInstr ty op] ++ post)
                st hbodyA hpcEq hta hva hlocals (.scalar ba) ha
              have hbodyB : mod.funcBodies.getD st.func [] =
                  (pre ++ compileDevExpr params a) ++
                    compileDevExpr params b ++
                    ([devBinInstr ty op] ++ post) := by
                rw [hbodyA]
                simp only [List.append_assoc]
              have hexecB := ihb (pre ++ compileDevExpr params a)
                ([devBinInstr ty op] ++ post)
                { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }
                hbodyB (by simp [hpcEq, List.length_append]) htb hvb2 hlocals
                (.scalar bb) hb
              have hpc2 : ((mod.funcBodies[st.func]?).getD [])[(pre ++ compileDevExpr params a).length + (compileDevExpr params b).length]? =
                  some (devBinInstr ty op) := by
                have hbodyB' : (mod.funcBodies[st.func]?).getD [] =
                    (pre ++ compileDevExpr params a) ++
                      compileDevExpr params b ++
                      ([devBinInstr ty op] ++ post) := hbodyB
                rw [hbodyB']
                simp only [List.append_assoc]
                rw [show (pre ++ compileDevExpr params a).length +
                    (compileDevExpr params b).length =
                  pre.length + ((compileDevExpr params a).length +
                    (compileDevExpr params b).length) by
                  simp [List.length_append, Nat.add_assoc],
                  getElem?_middle, getElem?_middle,
                  List.getElem?_append_right (Nat.le_refl _), Nat.sub_self]
                rfl
              have hpc2' : ((mod.funcBodies[{ { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] }.func]?).getD [])[{ { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] }.pc]? =
                  some (devBinInstr ty op) := hpc2
              have hstack2 : (st.stack ++
                    [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)]) ++
                    [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] =
                  st.stack ++ [wasmValOfTy (coreTy ty) (.scalar ba),
                    wasmValOfTy (coreTy ty) (.scalar bb)] := by
                rw [htya, htyb]
                simp [List.append_assoc]
              simp only [compileDevExpr, execInstrs_append_eq, hexecA, hexecB,
                Option.bind_some, execInstrs]
              cases ty with
              | i32 =>
                  have hstack2' : (st.stack ++
                        [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)]) ++
                        [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] =
                      st.stack ++ [.i32 (BitVec.ofNat 32 ba.toNat),
                        .i32 (BitVec.ofNat 32 bb.toNat)] := hstack2
                  have hba32 : ba.toNat < 2 ^ 32 := by
                    rw [htya] at hba
                    exact hba
                  have hbb32 : bb.toNat < 2 ^ 32 := by
                    rw [htyb] at hbb
                    exact hbb
                  cases op <;>
                    first
                      | simp only [wasmStep_i32And mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i32Or mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i32Xor mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i32Shl mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i32ShrS mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i32Eq mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i32Ne mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i32LtS mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i32GtS mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i32LeS mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i32GeS mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i64And mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i64Or mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i64Xor mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i64Shl mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i64ShrS mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i64Eq mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i64Ne mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i64LtS mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i64GtS mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i64LeS mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i64GeS mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                  all_goals
                    cases st
                    dsimp only
                    simp only [WState.mk.injEq, Option.some.injEq]
                    refine ⟨trivial, by simp [List.length_append, Nat.add_assoc],
                      trivial, ?_, trivial, trivial, trivial, trivial⟩
                    rw [← hcore]
                    apply congrArg
                    simp only [devTy, devBinResultTy, coreTy, devBinOpCore]
                    first
                      | exact (wasmValOfTy_evalBinop_i32_band ba bb hba32 hbb32).symm

                      | exact congrArg (fun v => [v]) (wasmValOfTy_evalBinop_i32_band ba bb hba32 hbb32).symm
                      | exact (wasmValOfTy_evalBinop_i32_bor ba bb hba32 hbb32).symm

                      | exact congrArg (fun v => [v]) (wasmValOfTy_evalBinop_i32_bor ba bb hba32 hbb32).symm
                      | exact (wasmValOfTy_evalBinop_i32_bxor ba bb hba32 hbb32).symm

                      | exact congrArg (fun v => [v]) (wasmValOfTy_evalBinop_i32_bxor ba bb hba32 hbb32).symm
                      | exact (wasmValOfTy_evalBinop_i32_shl ba bb hba32 hbb32).symm

                      | exact congrArg (fun v => [v]) (wasmValOfTy_evalBinop_i32_shl ba bb hba32 hbb32).symm
                      | exact (wasmValOfTy_evalBinop_i32_shr ba bb hba32 hbb32).symm

                      | exact congrArg (fun v => [v]) (wasmValOfTy_evalBinop_i32_shr ba bb hba32 hbb32).symm
                      | exact (wasmValOfTy_evalBinop_i32_eq ba bb hba32 hbb32).symm

                      | exact congrArg (fun v => [v]) (wasmValOfTy_evalBinop_i32_eq ba bb hba32 hbb32).symm
                      | exact (wasmValOfTy_evalBinop_i32_ne ba bb hba32 hbb32).symm

                      | exact congrArg (fun v => [v]) (wasmValOfTy_evalBinop_i32_ne ba bb hba32 hbb32).symm
                      | exact (wasmValOfTy_evalBinop_i32_lt ba bb hba32 hbb32).symm

                      | exact congrArg (fun v => [v]) (wasmValOfTy_evalBinop_i32_lt ba bb hba32 hbb32).symm
                      | exact (wasmValOfTy_evalBinop_i32_gt ba bb hba32 hbb32).symm

                      | exact congrArg (fun v => [v]) (wasmValOfTy_evalBinop_i32_gt ba bb hba32 hbb32).symm
                      | exact (wasmValOfTy_evalBinop_i32_le ba bb hba32 hbb32).symm

                      | exact congrArg (fun v => [v]) (wasmValOfTy_evalBinop_i32_le ba bb hba32 hbb32).symm
                      | exact (wasmValOfTy_evalBinop_i32_ge ba bb hba32 hbb32).symm

                      | exact congrArg (fun v => [v]) (wasmValOfTy_evalBinop_i32_ge ba bb hba32 hbb32).symm
              | i64 =>
                  have hstack2' : (st.stack ++
                        [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)]) ++
                        [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] =
                      st.stack ++ [.i64 (BitVec.ofNat 64 ba.toNat),
                        .i64 (BitVec.ofNat 64 bb.toNat)] := hstack2
                  have hba64 : ba.toNat < 2 ^ 64 := by
                    rw [htya] at hba
                    exact hba
                  have hbb64 : bb.toNat < 2 ^ 64 := by
                    rw [htyb] at hbb
                    exact hbb
                  cases op <;>
                    first
                      | simp only [wasmStep_i32And mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i32Or mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i32Xor mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i32Shl mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i32ShrS mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i32Eq mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i32Ne mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i32LtS mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i32GtS mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i32LeS mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i32GeS mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i64And mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i64Or mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i64Xor mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i64Shl mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i64ShrS mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i64Eq mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i64Ne mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i64LtS mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i64GtS mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i64LeS mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                      | simp only [wasmStep_i64GeS mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with pc := (pre ++ compileDevExpr params a).length + (compileDevExpr params b).length, stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [wasmValOfTy (coreTy (devTy params b)) (.scalar bb)] } _ _ _ hpc2' hstack2', execInstrs]
                  all_goals
                    cases st
                    dsimp only
                    simp only [WState.mk.injEq, Option.some.injEq]
                    refine ⟨trivial, by simp [List.length_append, Nat.add_assoc],
                      trivial, ?_, trivial, trivial, trivial, trivial⟩
                    rw [← hcore]
                    apply congrArg
                    simp only [devTy, devBinResultTy, coreTy, devBinOpCore]
                    first
                      | exact (wasmValOfTy_evalBinop_i64_band ba bb hba64 hbb64).symm

                      | exact congrArg (fun v => [v]) (wasmValOfTy_evalBinop_i64_band ba bb hba64 hbb64).symm
                      | exact (wasmValOfTy_evalBinop_i64_bor ba bb hba64 hbb64).symm

                      | exact congrArg (fun v => [v]) (wasmValOfTy_evalBinop_i64_bor ba bb hba64 hbb64).symm
                      | exact (wasmValOfTy_evalBinop_i64_bxor ba bb hba64 hbb64).symm

                      | exact congrArg (fun v => [v]) (wasmValOfTy_evalBinop_i64_bxor ba bb hba64 hbb64).symm
                      | exact (wasmValOfTy_evalBinop_i64_shl ba bb hba64 hbb64).symm

                      | exact congrArg (fun v => [v]) (wasmValOfTy_evalBinop_i64_shl ba bb hba64 hbb64).symm
                      | exact (wasmValOfTy_evalBinop_i64_shr ba bb hba64 hbb64).symm

                      | exact congrArg (fun v => [v]) (wasmValOfTy_evalBinop_i64_shr ba bb hba64 hbb64).symm
                      | exact (wasmValOfTy_evalBinop_i64_eq ba bb hba64 hbb64).symm

                      | exact congrArg (fun v => [v]) (wasmValOfTy_evalBinop_i64_eq ba bb hba64 hbb64).symm
                      | exact (wasmValOfTy_evalBinop_i64_ne ba bb hba64 hbb64).symm

                      | exact congrArg (fun v => [v]) (wasmValOfTy_evalBinop_i64_ne ba bb hba64 hbb64).symm
                      | exact (wasmValOfTy_evalBinop_i64_lt ba bb hba64 hbb64).symm

                      | exact congrArg (fun v => [v]) (wasmValOfTy_evalBinop_i64_lt ba bb hba64 hbb64).symm
                      | exact (wasmValOfTy_evalBinop_i64_gt ba bb hba64 hbb64).symm

                      | exact congrArg (fun v => [v]) (wasmValOfTy_evalBinop_i64_gt ba bb hba64 hbb64).symm
                      | exact (wasmValOfTy_evalBinop_i64_le ba bb hba64 hbb64).symm

                      | exact congrArg (fun v => [v]) (wasmValOfTy_evalBinop_i64_le ba bb hba64 hbb64).symm
                      | exact (wasmValOfTy_evalBinop_i64_ge ba bb hba64 hbb64).symm

                      | exact congrArg (fun v => [v]) (wasmValOfTy_evalBinop_i64_ge ba bb hba64 hbb64).symm
              | v128 => simp at hty
  | unop ty op a ih =>
      intro pre post st hbody hpcEq hwt hvb hlocals w hcore
      simp only [devWellTyped, Bool.and_eq_true, decide_eq_true_eq, and_assoc]
        at hwt
      obtain ⟨hty, hta, htya⟩ := hwt
      have hargsN : ∀ idx (hi : idx < params.length), ∃ b,
          args.getD idx (zeroValOfTy (params.getD idx ("", Ty.i32)).2) =
            .scalar b ∧
          b.toNat < 2 ^ devWidth (tyToWTy (params.getD idx ("", Ty.i32)).2) :=
        fun idx hi => match hlocals idx hi with | ⟨b, hb1, hb2, _⟩ => ⟨b, hb1, hb2⟩
      cases ha : devCoreVal params args a with
      | none => simp [devCoreVal, ha] at hcore
      | some va =>
          obtain ⟨ba, rfl, hba⟩ :=
            devCoreVal_scalar_bound params args hlen hnd a va hta hvb hargsN ha
          simp only [devCoreVal, ha, Option.some.injEq] at hcore
          have hbodyA : mod.funcBodies.getD st.func [] =
              pre ++ compileDevExpr params a ++ (devUnInstrs ty op ++ post) := by
            rw [hbody]
            simp only [compileDevExpr, List.append_assoc]
          have hexecA := ih pre (devUnInstrs ty op ++ post) st hbodyA hpcEq
            hta hvb hlocals (.scalar ba) ha
          have hbodyB' : (mod.funcBodies[st.func]?).getD [] =
              (pre ++ compileDevExpr params a) ++ (devUnInstrs ty op ++ post) := by
            have h1 : mod.funcBodies.getD st.func [] =
                (pre ++ compileDevExpr params a) ++
                  (devUnInstrs ty op ++ post) := by
              rw [hbodyA]
            exact h1
          simp only [compileDevExpr, execInstrs_append_eq, hexecA,
            Option.bind_some, execInstrs]
          cases ty with
          | v128 => simp at hty
          | i32 =>
              have hba32 : ba.toNat < 2 ^ 32 := by
                rw [htya] at hba
                exact hba
              cases op with
              | bnot =>
                  have hpcC : ((mod.funcBodies[st.func]?).getD [])[pre.length + (compileDevExpr params a).length]? =
                      some (AuditInstr.i32Const (BitVec.allOnes 32)) := by
                    rw [show pre.length + (compileDevExpr params a).length =
                      (pre ++ compileDevExpr params a).length by
                      simp [List.length_append],
                      hbodyB', List.getElem?_append_right (Nat.le_refl _),
                      Nat.sub_self]
                    simp [devUnInstrs]
                  have hpcX : ((mod.funcBodies[st.func]?).getD [])[pre.length + (compileDevExpr params a).length + 1]? =
                      some (AuditInstr.i32Xor) := by
                    rw [show pre.length + (compileDevExpr params a).length + 1 =
                      (pre ++ compileDevExpr params a).length + 1 by
                      simp [List.length_append, Nat.add_assoc],
                      hbodyB', getElem?_middle]
                    simp [devUnInstrs]
                  have hstackC : (st.stack ++
                        [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)]) ++
                        [.i32 (BitVec.allOnes 32)] =
                      st.stack ++ [.i32 (BitVec.ofNat 32 ba.toNat),
                        .i32 (BitVec.allOnes 32)] := by
                    rw [htya]
                    simp [wasmValOfTy, coreTy, List.append_assoc]
                  simp only [devUnInstrs, wasmStep_i32Const mod { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } _ hpcC,
                    wasmStep_i32Xor mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [.i32 (BitVec.allOnes 32)], pc := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.pc + 1 } _ _ _ hpcX hstackC, execInstrs]
                  cases st
                  simp only [WState.mk.injEq, Option.some.injEq]
                  refine ⟨trivial, by simp [List.length_append, Nat.add_assoc],
                    trivial, ?_, trivial, trivial, trivial, trivial⟩
                  rw [← hcore]
                  apply congrArg
                  exact congrArg (fun v => [v]) (wasmValOfTy_evalUnop_i32_bnot ba hba32).symm
              | lnot =>
                  have hpcE : ((mod.funcBodies[st.func]?).getD [])[pre.length + (compileDevExpr params a).length]? =
                      some (AuditInstr.i32Eqz) := by
                    rw [show pre.length + (compileDevExpr params a).length =
                      (pre ++ compileDevExpr params a).length by
                      simp [List.length_append],
                      hbodyB', List.getElem?_append_right (Nat.le_refl _),
                      Nat.sub_self]
                    simp [devUnInstrs]
                  have hstackE : ({ st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }).stack =
                      st.stack ++ [.i32 (BitVec.ofNat 32 ba.toNat)] := by
                    show st.stack ++
                        [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] = _
                    rw [htya]
                    simp [wasmValOfTy, coreTy]
                  simp only [devUnInstrs, wasmStep_i32Eqz mod { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } _ _ hpcE hstackE, execInstrs]
                  cases st
                  simp only [WState.mk.injEq, Option.some.injEq]
                  refine ⟨trivial, by simp [List.length_append, Nat.add_assoc],
                    trivial, ?_, trivial, trivial, trivial, trivial⟩
                  rw [← hcore]
                  apply congrArg
                  exact congrArg (fun v => [v]) (wasmValOfTy_evalUnop_i32_lnot ba hba32).symm
          | i64 =>
              have hba64 : ba.toNat < 2 ^ 64 := by
                rw [htya] at hba
                exact hba
              cases op with
              | bnot =>
                  have hpcC : ((mod.funcBodies[st.func]?).getD [])[pre.length + (compileDevExpr params a).length]? =
                      some (AuditInstr.i64Const (BitVec.allOnes 64)) := by
                    rw [show pre.length + (compileDevExpr params a).length =
                      (pre ++ compileDevExpr params a).length by
                      simp [List.length_append],
                      hbodyB', List.getElem?_append_right (Nat.le_refl _),
                      Nat.sub_self]
                    simp [devUnInstrs]
                  have hpcX : ((mod.funcBodies[st.func]?).getD [])[pre.length + (compileDevExpr params a).length + 1]? =
                      some (AuditInstr.i64Xor) := by
                    rw [show pre.length + (compileDevExpr params a).length + 1 =
                      (pre ++ compileDevExpr params a).length + 1 by
                      simp [List.length_append, Nat.add_assoc],
                      hbodyB', getElem?_middle]
                    simp [devUnInstrs]
                  have hstackC : (st.stack ++
                        [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)]) ++
                        [.i64 (BitVec.allOnes 64)] =
                      st.stack ++ [.i64 (BitVec.ofNat 64 ba.toNat),
                        .i64 (BitVec.allOnes 64)] := by
                    rw [htya]
                    simp [wasmValOfTy, coreTy, List.append_assoc]
                  simp only [devUnInstrs, wasmStep_i64Const mod { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } _ hpcC,
                    wasmStep_i64Xor mod { { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } with stack := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.stack ++ [.i64 (BitVec.allOnes 64)], pc := { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }.pc + 1 } _ _ _ hpcX hstackC, execInstrs]
                  cases st
                  simp only [WState.mk.injEq, Option.some.injEq]
                  refine ⟨trivial, by simp [List.length_append, Nat.add_assoc],
                    trivial, ?_, trivial, trivial, trivial, trivial⟩
                  rw [← hcore]
                  apply congrArg
                  exact congrArg (fun v => [v]) (wasmValOfTy_evalUnop_i64_bnot ba hba64).symm
              | lnot =>
                  have hpcE : ((mod.funcBodies[st.func]?).getD [])[pre.length + (compileDevExpr params a).length]? =
                      some (AuditInstr.i64Eqz) := by
                    rw [show pre.length + (compileDevExpr params a).length =
                      (pre ++ compileDevExpr params a).length by
                      simp [List.length_append],
                      hbodyB', List.getElem?_append_right (Nat.le_refl _),
                      Nat.sub_self]
                    simp [devUnInstrs]
                  have hstackE : ({ st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] }).stack =
                      st.stack ++ [.i64 (BitVec.ofNat 64 ba.toNat)] := by
                    show st.stack ++
                        [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] = _
                    rw [htya]
                    simp [wasmValOfTy, coreTy]
                  simp only [devUnInstrs, wasmStep_i64Eqz mod { st with pc := pre.length + (compileDevExpr params a).length, stack := st.stack ++ [wasmValOfTy (coreTy (devTy params a)) (.scalar ba)] } _ _ hpcE hstackE, execInstrs]
                  cases st
                  simp only [WState.mk.injEq, Option.some.injEq]
                  refine ⟨trivial, by simp [List.length_append, Nat.add_assoc],
                    trivial, ?_, trivial, trivial, trivial, trivial⟩
                  rw [← hcore]
                  apply congrArg
                  exact congrArg (fun v => [v]) (wasmValOfTy_evalUnop_i64_lnot ba hba64).symm


set_option maxRecDepth 8192 in
theorem compileDev_sound (params : List (String × Ty)) (args : List Val)
    (hnd : (params.map Prod.fst).Nodup) (hlen : params.length ≤ args.length)
    (hlen32 : params.length < 4294967296)
    (hargs : ∀ idx (hi : idx < params.length), ∃ b,
      args.getD idx (zeroValOfTy (params.getD idx ("", Ty.i32)).2) = .scalar b ∧
      b.toNat < 2 ^ devWidth (tyToWTy (params.getD idx ("", Ty.i32)).2))
    (de : DevExpr) (hwt : devWellTyped params de = true)
    (hvb : devVarBound params de = true)
    (mem : Mem) (fuelC : Nat) (v : Val)
    (hcore : evalPure (devProg params de) "main" args mem fuelC = some v) :
    evalWasmCallIdx (compileDev (devProg params de)) 0 (wasmArgsOf params args)
        ((compileDevExpr params de).length + 1) =
      some ([wasmValOfTy (coreTy (devTy params de)) v],
        List.replicate 65536 0) := by
  have hdev : devCoreVal params args de = some v := by
    cases fuelC with
    | zero =>
        simp [evalPure, devProg, lookupFn, evalStmt] at hcore
    | succ fuelC =>
        obtain ⟨c, hc⟩ : ∃ c, evalExpr FnKind.pure [] (envOfParams params args)
            mem (devToCore params de) = some (v, c) := by
          cases hev : evalExpr FnKind.pure [] (envOfParams params args) mem
              (devToCore params de) with
          | none =>
              simp [evalPure, devProg, lookupFn, envInit, evalStmt, hev] at hcore
          | some p =>
              obtain ⟨v', c⟩ := p
              simp [evalPure, devProg, lookupFn, envInit, evalStmt, hev] at hcore
              obtain rfl := hcore
              exact ⟨c, rfl⟩
        exact devCoreVal_of_evalExpr params args FnKind.pure [] mem de v c hc
  have hbody : (compileDev (devProg params de)).funcBodies.getD 0 [] =
      [] ++ compileDevExpr params de ++ [] := by
    simp [compileDev, devProg, compileStmtCore,
      compileCoreExpr_devToCore params hnd hlen32 de hvb]
  have hlocals : ∀ idx (hi : idx < params.length), ∃ b,
      args.getD idx (zeroValOfTy (params.getD idx ("", Ty.i32)).2) = .scalar b ∧
      b.toNat < 2 ^ devWidth (tyToWTy (params.getD idx ("", Ty.i32)).2) ∧
      (wasmArgsOf params args)[idx]? =
        some (wasmValOfTy (params.getD idx ("", Ty.i32)).2 (.scalar b)) := by
    intro idx hi
    obtain ⟨b, hb1, hb2⟩ := hargs idx hi
    refine ⟨b, hb1, hb2, ?_⟩
    rw [wasmArgsOf_getD params args idx hi, hb1]
  have hexec := execInstrs_devExpr (compileDev (devProg params de)) params args
    hnd hlen de [] []
    ⟨0, 0, wasmArgsOf params args, [], [], [], List.replicate 65536 0, []⟩
    hbody rfl hwt hvb hlocals v hdev
  have hcall : evalWasmCallIdx (compileDev (devProg params de)) 0
        (wasmArgsOf params args) ((compileDevExpr params de).length + 1) =
      evalWasmFuel (compileDev (devProg params de))
        ((compileDevExpr params de).length + 1)
        ⟨0, 0, wasmArgsOf params args, [], [], [], List.replicate 65536 0, []⟩ := by
    simp only [evalWasmCallIdx, compileDev, devProg, funcSig, initialMem,
      wasmArgsOf_map_ty, tyToWTy_coreTy, List.range_succ, List.length_cons,
      List.length_nil, List.map_cons, List.map_nil, List.getElem?_cons_zero,
      List.foldl_nil, Nat.one_mul, List.getD_eq_getElem?_getD, List.range_zero,
      List.nil_append, List.append_nil, if_true, Option.getD_some, List.map_nil]
  rw [hcall, evalWasmFuel_execInstrs _ _ _ _ _ hexec]
  have hpcNone : (compileDevExpr params de)[(compileDevExpr params de).length]? =
      none := by
    simp [List.getElem?_eq_none_iff]
  simp only [evalWasmFuel, wasmStep, hpcNone, funcSig, compileDev, devProg,
    compileStmtCore, doReturn, popN,
    compileCoreExpr_devToCore params hnd hlen32 de hvb,
    List.length_cons, List.length_nil, List.map_cons, List.map_nil,
    List.getElem?_cons_zero, List.getD_eq_getElem?_getD, List.range_succ,
    List.range_zero, List.append_nil, List.nil_append, Nat.one_mul,
    List.length_singleton, List.drop_zero, List.take_zero, Nat.zero_add,
    Nat.sub_self, Option.getD_some, if_pos (Nat.le_refl 1)]



/-! ## Segment-to-flat-memory correspondence -/

/-- Base offsets of the six segments in the flat memory layout
    (cumulative `segSize`s: 1024 + 1024 + 4096 + 1024 + 256). -/
def segBase : Segment → Nat
  | .state => 0
  | .input => 1024
  | .table => 2048
  | .output => 6144
  | .evalSeg => 7168
  | .scratch => 7424

/-- The segment bytes of a whole-program memory. -/
def segOf (m : Mem) : Segment → ByteArray
  | .state => m.state
  | .input => m.input
  | .table => m.table
  | .output => m.output
  | .evalSeg => m.evalSeg
  | .scratch => m.scratch

/-- Flatten a segmented memory at the canonical bases. -/
def flatMem (m : Mem) : List UInt8 :=
  byteList m.state ++ byteList m.input ++ byteList m.table ++
    byteList m.output ++ byteList m.evalSeg ++ byteList m.scratch

theorem flatMem_length (m : Mem)
    (h : ∀ s, (byteList (segOf m s)).length = segSize s) :
    (flatMem m).length = 7680 := by
  have h1 := h .state
  have h2 := h .input
  have h3 := h .table
  have h4 := h .output
  have h5 := h .evalSeg
  have h6 := h .scratch
  simp [flatMem, segOf, segSize] at h1 h2 h3 h4 h5 h6 ⊢
  omega

theorem flatMem_seg_slice (m : Mem)
    (h : ∀ s, (byteList (segOf m s)).length = segSize s) (s : Segment) :
    ((flatMem m).drop (segBase s)).take (segSize s) =
      byteList (segOf m s) := by
  have h1' : (byteList m.state).length = 1024 := h .state
  have h2' : (byteList m.input).length = 1024 := h .input
  have h3' : (byteList m.table).length = 4096 := h .table
  have h4' : (byteList m.output).length = 1024 := h .output
  have h5' : (byteList m.evalSeg).length = 256 := h .evalSeg
  have h6' : (byteList m.scratch).length = 256 := h .scratch
  cases s with
  | state =>
      have e2 : segSize Segment.state = (byteList m.state).length :=
        h1'.symm
      rw [e2]
      simp only [flatMem, segBase, segSize, segOf, List.append_assoc,
        List.drop_zero, List.take_left]
  | input =>
      have e1 : segBase Segment.input = (byteList m.state).length :=
        h1'.symm
      have e2 : segSize Segment.input = (byteList m.input).length :=
        h2'.symm
      rw [e1, e2]
      simp only [flatMem, segOf, List.append_assoc, List.drop_left,
        List.take_left]
  | table =>
      have e1 : segBase Segment.table =
          (byteList m.state).length + (byteList m.input).length := by
        show (2048 : Nat) = (byteList m.state).length + (byteList m.input).length
        rw [h1', h2']
      have e2 : segSize Segment.table = (byteList m.table).length :=
        h3'.symm
      rw [e1, e2]
      simp only [flatMem, segOf, List.append_assoc, List.drop_append,
        List.length_append, h1', h2', Nat.add_sub_cancel_left, Nat.sub_self, Nat.zero_sub,
        List.drop_of_length_le, List.drop_left, List.drop_zero,
        List.nil_append, List.take_left, Nat.le_refl,
        show ∀ (a b : Nat), a ≤ a + b from fun a b => Nat.le_add_right a b]
  | output =>
      have e1 : segBase Segment.output = (byteList m.state).length +
          (byteList m.input).length + (byteList m.table).length := by
        show (6144 : Nat) = (byteList m.state).length +
          (byteList m.input).length + (byteList m.table).length
        rw [h1', h2', h3']
      have e2 : segSize Segment.output = (byteList m.output).length :=
        h4'.symm
      rw [e1, e2]
      simp only [flatMem, segOf, List.append_assoc, List.drop_append,
        List.length_append, h1', h2', h3', Nat.add_sub_cancel_left, Nat.sub_self, Nat.zero_sub,
        List.drop_of_length_le, List.drop_left, List.drop_zero,
        List.nil_append, List.take_left, Nat.le_refl, Nat.add_assoc,
        show ∀ (a b : Nat), a ≤ a + b from fun a b => Nat.le_add_right a b]
  | evalSeg =>
      have e1 : segBase Segment.evalSeg = (byteList m.state).length +
          (byteList m.input).length + (byteList m.table).length +
          (byteList m.output).length := by
        show (7168 : Nat) = (byteList m.state).length +
          (byteList m.input).length + (byteList m.table).length +
          (byteList m.output).length
        rw [h1', h2', h3', h4']
      have e2 : segSize Segment.evalSeg = (byteList m.evalSeg).length :=
        h5'.symm
      rw [e1, e2]
      simp only [flatMem, segOf, List.append_assoc, List.drop_append,
        List.length_append, h1', h2', h3', h4', Nat.add_sub_cancel_left, Nat.sub_self, Nat.zero_sub,
        List.drop_of_length_le, List.drop_left, List.drop_zero,
        List.nil_append, List.take_left, Nat.le_refl, Nat.add_assoc,
        show ∀ (a b : Nat), a ≤ a + b from fun a b => Nat.le_add_right a b]
  | scratch =>
      have e1 : segBase Segment.scratch = (byteList m.state).length +
          (byteList m.input).length + (byteList m.table).length +
          (byteList m.output).length + (byteList m.evalSeg).length := by
        show (7424 : Nat) = (byteList m.state).length +
          (byteList m.input).length + (byteList m.table).length +
          (byteList m.output).length + (byteList m.evalSeg).length
        rw [h1', h2', h3', h4', h5']
      have e2 : segSize Segment.scratch = (byteList m.scratch).length :=
        h6'.symm
      rw [e1, e2]
      simp only [flatMem, segOf, List.append_assoc, List.drop_append,
        List.length_append, h1', h2', h3', h4', h5', Nat.add_sub_cancel_left, Nat.sub_self, Nat.zero_sub,
        List.drop_of_length_le, List.drop_left, List.drop_zero,
        List.nil_append, List.take_left, List.take_length, Nat.le_refl, Nat.add_assoc,
        show ∀ (a b : Nat), a ≤ a + b from fun a b => Nat.le_add_right a b]

theorem byteList_zeroBytes (n : Nat) :
    byteList (zeroBytes n) = List.replicate n 0 := by
  simp [zeroBytes, byteList, ofBytesList]

theorem replicate_add_aux : ∀ (m n : Nat) (a : UInt8),
    List.replicate (m + n) a = List.replicate m a ++ List.replicate n a := by
  intro m
  induction m with
  | zero => intro n a; simp
  | succ m ih =>
      intro n a
      simp only [Nat.succ_add, List.replicate_succ, List.cons_append, ih]

theorem flatMem_defaultMem : flatMem defaultMem = List.replicate 7680 0 := by
  simp only [flatMem, segOf, defaultMem, byteList_zeroBytes, segSize,
    ← replicate_add_aux]
  try rfl

theorem initialMem_compileDev (prog : CoreProg) :
    initialMem (compileDev prog) = some (List.replicate 65536 0) := by
  simp only [initialMem, compileDev, List.foldl_nil, Nat.one_mul]

/-- `evalPure` on a Dev program is exactly `devCoreVal` (the
    fragment is load-free, so the result is independent of the
    segmented memory and of fuel beyond the first step). -/
theorem evalPure_devProg (params : List (String × Ty)) (de : DevExpr)
    (args : List Val) (mem : Mem) (fuel : Nat) (hfuel : 1 ≤ fuel) :
    evalPure (devProg params de) "main" args mem fuel =
      devCoreVal params args de := by
  cases fuel with
  | zero => omega
  | succ fuel =>
      cases hev : evalExpr FnKind.pure [] (envOfParams params args) mem
          (devToCore params de) with
      | none =>
          have hd : devCoreVal params args de = none := by
            cases hd : devCoreVal params args de with
            | none => rfl
            | some v =>
                obtain ⟨c, hc⟩ := evalExpr_devToCore params args
                  FnKind.pure [] mem de v hd
                rw [hc] at hev
                exact absurd hev (by simp)
          simp [evalPure, devProg, lookupFn, envInit, evalStmt, hev, hd]
      | some p =>
          obtain ⟨v, c⟩ := p
          have hd := devCoreVal_of_evalExpr params args FnKind.pure [] mem
            de v c hev
          simp [evalPure, devProg, lookupFn, envInit, evalStmt, hev, hd]

end WrelaSpec
