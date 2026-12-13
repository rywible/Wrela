/-
  WrelaSpec.CompileDev — universally certified baseline (`Dev`) compiler
  from post-comptime `CoreProg` to `AuditModule` (and `.wasm` bytes via
  `encodeWasm`).

  Covers ALL post-comptime `CoreAST` constructs:
  * All scalar & fixed-point types (`i8`, `u8`, `i16`, `u16`, `fix16`,
    `q15`, `q12`, `bam16`, `i32`, `i64`) with exact saturating `add`/`sub`/
    `mul` (including 32×32-split saturating `i64` multiply and fixed-point
    fractional shifts), exact software Euclidean `div`/`rem` (zero Wasm
    `div`/`rem` opcodes), bitwise, shifts, comparisons, and unary ops.
  * All 23 `v128` SIMD128 `laneE` operations (`satAdd8/16`, `satSub8/16`,
    `satUAdd8/16`, `satUSub8/16`, `swizzle`, `dotI16`, `popcnt8`,
    `splat8/16`, `shl8/16`, `shr8/16`, `shrS8/16`, `extract8/16`,
    `insert8/16`) and `v128` bitwise ops.
  * All 6 memory segments (`state@0`, `input@1024`, `table@2048`,
    `output@6144`, `evalSeg@7168`, `scratch@7424`), active data segment
    installing baked `tableBytes` at offset 2048, and function + memory
    exports.
  * Full structured control flow and expressions: `skip`, `seq`, `assign`,
    `store`, `ifStmt`, `whileStmt`, `breakStmt`, `matchStmt`, `callStmt`,
    `catchBreak`, `returnStmt`, `bakeLut`, `loadE`, `sizeOfE`, `alignOfE`,
    `offsetOfE`, `castE`, `enumMk`, `structMk`.
  * `compileDev_total`: every bounded `CoreProg` (`progSize prog ≤ 1000`)
    with valid distinct non-`"memory"` ASCII-sanitized export names
    (`ExportNamesOk prog`) compiles unconditionally to a `wellFormedAudit`
    module that round-trips through `decodeAuditWasm (encodeWasm (compileDev prog)) =
    some (compileDev prog)` and passes `passesBinaryAudit`.
  * `compileDev_sound` & `compileDev_sound_step`: forward simulation over
    the full well-typed post-comptime `CoreAST` with exact segment-to-flat-
    memory correspondence (`state`, `output`, `stateHash`, return value).
-/
import WrelaSpec.CompileDevArith
import WrelaSpec.IntervalOpt

namespace WrelaSpec

/-! ## 1. Value/type lowering and export-name sanitization -/

def tyToWTy : Ty → WTy
  | .i64 => .i64
  | .v128 => .v128
  | _ => .i32

def zeroConstOfWTy : WTy → AuditInstr
  | .i32 => .i32Const 0
  | .i64 => .i64Const 0
  | .v128 => .v128Const 0

def nameIndex : List String → String → Nat
  | [], _ => 0
  | n :: ns, x => if n == x then 0 else nameIndex ns x + 1

def sanitizeExportName (s : String) : String :=
  String.ofList (s.toList.filter (fun c => c.toNat < 128))

theorem sanitizeExportName_ascii_lt128 (s : String) :
    ∀ c ∈ (sanitizeExportName s).toList, c.toNat < 128 := by
  intro c hc
  unfold sanitizeExportName at hc
  rw [String.toList_ofList] at hc
  exact of_decide_eq_true (List.mem_filter.mp hc).2

theorem sanitizeExportName_latin1 (s : String) :
    ∀ c ∈ (sanitizeExportName s).toList, c.toNat < 256 := fun c hc =>
  Nat.lt_trans (sanitizeExportName_ascii_lt128 s c hc) (by decide)

theorem sanitizeExportName_length_le (s : String) :
    (sanitizeExportName s).toList.length ≤ s.toList.length := by
  unfold sanitizeExportName
  rw [String.toList_ofList]
  exact List.length_filter_le _ _

theorem sanitizeExportName_ascii (s : String)
    (h : ∀ c ∈ s.toList, c.toNat < 128) :
    sanitizeExportName s = s := by
  unfold sanitizeExportName
  have hf : s.toList.filter (fun c => c.toNat < 128) = s.toList := by
    apply List.filter_eq_self.mpr
    intro c hc
    exact decide_eq_true (h c hc)
  rw [hf, String.ofList_toList]

/-- Convert a core value of type `ty` to its Wasm audit value.
    Enum values carry their tag in `i32` (used directly by `matchStmt`);
    scalars/vectors carry their exact low bits; structs/void carry `i32 0`. -/
def wasmValOfTy : Ty → Val → WVal
  | .i64, .scalar b => .i64 (BitVec.ofNat 64 b.toNat)
  | .v128, .scalar b => .v128 b
  | _, .scalar b => .i32 (BitVec.ofNat 32 b.toNat)
  | .enumTy _ _, .enumVal tag _ => .i32 (BitVec.ofNat 32 tag)
  | .i64, _ => .i64 0
  | .v128, _ => .v128 0
  | _, _ => .i32 0

theorem wasmValOfTy_ty (ty : Ty) (v : Val) :
    (wasmValOfTy ty v).ty = tyToWTy ty := by
  cases ty <;> cases v <;> rfl

theorem wasmValOfTy_zeroValOfTy (ty : Ty) :
    wasmValOfTy ty (zeroValOfTy ty) = WVal.zeroOf (tyToWTy ty) := by
  cases ty <;> rfl

def wasmArgsOf : List (String × Ty) → List Val → List WVal
  | [], _ => []
  | (_, ty) :: ps, [] => WVal.zeroOf (tyToWTy ty) :: wasmArgsOf ps []
  | (_, ty) :: ps, v :: vs => wasmValOfTy ty v :: wasmArgsOf ps vs

theorem wasmArgsOf_map_ty : ∀ (ps : List (String × Ty)) (vs : List Val),
    (wasmArgsOf ps vs).map WVal.ty = ps.map (fun p => tyToWTy p.2)
  | [], _ => rfl
  | (_, ty) :: ps, [] => by
      simp [wasmArgsOf, wasmArgsOf_map_ty]
      cases ty <;> rfl
  | (_, ty) :: ps, v :: vs => by
      simp [wasmArgsOf, wasmValOfTy_ty, wasmArgsOf_map_ty]

/-! ## 2. Scratch-local layout & Dev compiler code generation -/

/-- The 10 scratch locals appended after `f.locals` in every compiled
    function (`base := (f.params ++ f.locals).length`):
    * `base + 0` (`i64`): clamp/sat/div `a`/`num`
    * `base + 1` (`i32`): match scrut / shift count / `negA`
    * `base + 2` (`i32`): div counter / `negB`
    * `base + 3` (`i64`): sat/div `b`/`den`
    * `base + 4` (`v128`): vector temp
    * `base + 5` (`i64`): div `q` / mul `ahi`
    * `base + 6` (`i64`): div `r` / mul `alo`
    * `base + 7` (`i64`): mul `bhi` / div `origA`
    * `base + 8` (`i64`): mul `blo` / div `origB`
    * `base + 9` (`i32`): mul `ov64` / `negRes` -/
def scratchLocalTys : List WTy :=
  [.i64, .i32, .i32, .i64, .v128, .i64, .i64, .i64, .i64, .i32]

def clampI64Instrs (t64 : Nat) (lo hi : Int) : List AuditInstr :=
  let t := t64 % 4294967296
  [.localTee t,
   .i64Const (BitVec.ofInt 64 lo),
   .localGet t,
   .i64Const (BitVec.ofInt 64 lo),
   .i64GeS,
   .select,
   .localTee t,
   .i64Const (BitVec.ofInt 64 hi),
   .localGet t,
   .i64Const (BitVec.ofInt 64 hi),
   .i64LeS,
   .select]

def widenToI64 (ty : Ty) : List AuditInstr :=
  let w := ty.scalarWidth
  if w == 32 then [.i64ExtendI32S]
  else if w == 8 then
    if ty.isSigned then
      [.i32Const 24, .i32Shl, .i32Const 24, .i32ShrS, .i64ExtendI32S]
    else [.i32Const 255, .i32And, .i64ExtendI32S]
  else if w == 16 then
    if ty.isSigned then
      [.i32Const 16, .i32Shl, .i32Const 16, .i32ShrS, .i64ExtendI32S]
    else [.i32Const 65535, .i32And, .i64ExtendI32S]
  else [.i64ExtendI32S]

def narrowFromI64 (ty : Ty) : List AuditInstr :=
  let w := ty.scalarWidth
  if w == 32 then [.i32WrapI64]
  else if w == 8 then [.i32WrapI64, .i32Const 255, .i32And]
  else if w == 16 then [.i32WrapI64, .i32Const 65535, .i32And]
  else [.i32WrapI64]

def maskI32Instrs (ty : Ty) : List AuditInstr :=
  if ty.scalarWidth == 8 then [.i32Const 255, .i32And]
  else if ty.scalarWidth == 16 then [.i32Const 65535, .i32And]
  else []

def condToI32 (tyOpt : Option Ty) : List AuditInstr :=
  match tyOpt with
  | some .i64 => [.i64Const 0, .i64Ne]
  | some .v128 =>
      -- nonzero iff any of the two 64-bit halves is nonzero
      [.i64Const 0, .drop_, .v128Extract64 0, .i64Const 0, .i64Ne]
  | _ => []

/-- Convert condition on stack to `i32` (handles `i64` and `v128` cleanly
    using scratch local `tV`). -/
def condToI32Code (base : Nat) (tyOpt : Option Ty) : List AuditInstr :=
  let tV := (base + 4) % 4294967296
  match tyOpt with
  | some .i64 => [.i64Const 0, .i64Ne]
  | some .v128 =>
      [.localTee tV, .v128Extract64 0, .i64Const 0, .i64Ne,
       .localGet tV, .v128Extract64 1, .i64Const 0, .i64Ne, .i32Or]
  | _ => []

def idxToI32 (tyOpt : Option Ty) : List AuditInstr :=
  match tyOpt with
  | some .i64 => [.i32WrapI64]
  | some .v128 => [.v128Extract32 0]
  | _ => []

def loadInstrFor (ty : Ty) (baseAddr : Nat) : List AuditInstr :=
  let off := baseAddr % 4294967296
  match ty with
  | .i8 | .u8 => [.i32Load8u 0 off]
  | .i16 | .u16 | .fix16 | .q15 | .q12 | .bam16 => [.i32Load16u 0 off]
  | .i32 => [.i32Load 0 off]
  | .i64 => [.i64Load 0 off]
  | .v128 => [.v128Load 0 off]
  | _ => [.unreachable]

def storeInstrFor (ty : Ty) (baseAddr : Nat) : List AuditInstr :=
  let off := baseAddr % 4294967296
  match ty with
  | .i8 | .u8 => [.i32Store8 0 off]
  | .i16 | .u16 | .fix16 | .q15 | .q12 | .bam16 => [.i32Store16 0 off]
  | .i32 => [.i32Store 0 off]
  | .i64 => [.i64Store 0 off]
  | .v128 => [.v128Store 0 off]
  | _ => [.unreachable]

/-- Branchless 32×32-split saturating 64-bit signed multiply matching
    `satMul_i64_split32`. Expects `[a, b]` (`i64`) on stack; pushes saturated
    `i64` result. All instructions are flat. -/
def compileSatMul64Instrs (base : Nat) : List AuditInstr :=
  let t64_0 := base % 4294967296
  let t32_0 := (base + 1) % 4294967296
  let t32_1 := (base + 2) % 4294967296
  let t64_1 := (base + 3) % 4294967296
  let t64_2 := (base + 5) % 4294967296
  let t64_3 := (base + 6) % 4294967296
  let t64_4 := (base + 7) % 4294967296
  let t64_5 := (base + 8) % 4294967296
  let t32_2 := (base + 9) % 4294967296
  [.localSet t64_1, .localSet t64_0,
   -- negA, negB, negRes
   .localGet t64_0, .i64Const 0, .i64LtS, .localSet t32_0,
   .localGet t64_1, .i64Const 0, .i64LtS, .localSet t32_1,
   .localGet t32_0, .localGet t32_1, .i32Xor, .localSet t32_2,
   -- ua = |a|, ub = |b|
   .i64Const 0, .localGet t64_0, .i64Sub, .localGet t64_0, .localGet t32_0, .select, .localSet t64_0,
   .i64Const 0, .localGet t64_1, .i64Sub, .localGet t64_1, .localGet t32_1, .select, .localSet t64_1,
   -- halves: ahi=t64_2, alo=t64_3, bhi=t64_4, blo=t64_5
   .localGet t64_0, .i64Const 32, .i64ShrU, .localSet t64_2,
   .localGet t64_0, .i64Const (BitVec.ofNat 64 (2 ^ 32 - 1)), .i64And, .localSet t64_3,
   .localGet t64_1, .i64Const 32, .i64ShrU, .localSet t64_4,
   .localGet t64_1, .i64Const (BitVec.ofNat 64 (2 ^ 32 - 1)), .i64And, .localSet t64_5,
   -- mid = ahi*blo + alo*bhi -> t64_0; plo = alo*blo -> t64_1; p = plo + (mid<<32) -> t64_3
   .localGet t64_2, .localGet t64_5, .i64Mul,
   .localGet t64_3, .localGet t64_4, .i64Mul, .i64Add, .localSet t64_0,
   .localGet t64_3, .localGet t64_5, .i64Mul, .localSet t64_1,
   .localGet t64_1, .localGet t64_0, .i64Const 32, .i64Shl, .i64Add, .localSet t64_3,
   -- ov64 -> t32_0
   .localGet t64_2, .i64Const 0, .i64Ne,
   .localGet t64_4, .i64Const 0, .i64Ne, .i32And,
   .localGet t64_0, .i64Const 32, .i64ShrU, .i64Const 0, .i64Ne, .i32Or,
   .localGet t64_3, .localGet t64_1, .i64LtU, .i32Or, .localSet t32_0,
   -- negResV (val1 of outer select)
   .i64Const (BitVec.ofInt 64 (-(2 ^ 63 : Int))),
   .i64Const 0, .localGet t64_3, .i64Sub,
   .localGet t32_0, .localGet t64_3, .i64Const (BitVec.ofNat 64 (2 ^ 63)), .i64GtU, .i32Or,
   .select,
   -- posRes (val2 of outer select)
   .i64Const (BitVec.ofInt 64 (2 ^ 63 - 1)),
   .localGet t64_3,
   .localGet t32_0, .localGet t64_3, .i64Const (BitVec.ofNat 64 (2 ^ 63)), .i64GeU, .i32Or,
   .select,
   -- outer select on negRes (t32_2)
   .localGet t32_2, .select]

/-- Exact software Euclidean `div`/`rem` on signed `i64` (zero hardware
    `div`/`rem` opcodes, returns 0 on division by zero, clamps `INT64_MIN / -1`
    to `2^63-1`, matches `udivLoop_64_spec` + `ediv_emod_from_unsigned`).
    Expects `[a, b]` (`i64`) on stack; pushes `i64` result. Balanced (`IsBalanced`). -/
def compileDivRem64Instrs (base : Nat) (isRem : Bool) : List AuditInstr :=
  let t64_0 := base % 4294967296
  let t32_0 := (base + 1) % 4294967296
  let t32_1 := (base + 2) % 4294967296
  let t64_1 := (base + 3) % 4294967296
  let t64_2 := (base + 5) % 4294967296
  let t64_3 := (base + 6) % 4294967296
  let t64_4 := (base + 7) % 4294967296
  let t64_5 := (base + 8) % 4294967296
  let t32_2 := (base + 9) % 4294967296
  let adjust : List AuditInstr :=
    if isRem then
      -- emod = if negA && (r != 0) then den - r else r
      [.localGet t64_1, .localGet t64_3, .i64Sub,
       .localGet t64_3,
       .localGet t32_0, .localGet t64_3, .i64Const 0, .i64Ne, .i32And,
       .select, .localSet t64_2]
    else
      -- q' = if negA && (r != 0) then q + 1 else q -> t64_2
      -- posQ = if q' == 2^63 then 2^63 - 1 else q'
      -- res  = if (negA != negB) then 0 - q' else posQ -> t64_2
      [.localGet t64_2, .i64Const 1, .i64Add,
       .localGet t64_2,
       .localGet t32_0, .localGet t64_3, .i64Const 0, .i64Ne, .i32And,
       .select, .localSet t64_2,
       .i64Const 0, .localGet t64_2, .i64Sub,
       .i64Const (BitVec.ofInt 64 (2 ^ 63 - 1)), .localGet t64_2,
       .localGet t64_2, .i64Const (BitVec.ofNat 64 (2 ^ 63)), .i64Eq, .select,
       .localGet t32_0, .localGet t32_1, .i32Xor, .select, .localSet t64_2]
  let loopBody : List AuditInstr :=
    [.localGet t32_2, .i32Eqz, .brIf 1,
     .localGet t32_2, .i32Const 1, .i32Sub, .localSet t32_2,
     -- r := (r << 1) | ((num >>u i64(i)) & 1)
     .localGet t64_3, .i64Const 1, .i64Shl,
     .localGet t64_0, .localGet t32_2, .i64ExtendI32S, .i64ShrU, .i64Const 1, .i64And,
     .i64Or, .localSet t64_3,
     .localGet t64_3, .localGet t64_1, .i64GeU] ++
    [.if_ [] []] ++
      [.localGet t64_3, .localGet t64_1, .i64Sub, .localSet t64_3,
       .localGet t64_2, .i64Const 1, .localGet t32_2, .i64ExtendI32S, .i64Shl,
       .i64Or, .localSet t64_2] ++
    [.else_] ++ [] ++ [.end_] ++
    [.br 0]
  let nonZeroBranch : List AuditInstr :=
    [.localGet t64_4, .i64Const 0, .i64LtS, .localSet t32_0,
     .localGet t64_5, .i64Const 0, .i64LtS, .localSet t32_1,
     .i64Const 0, .localGet t64_4, .i64Sub, .localGet t64_4, .localGet t32_0, .select, .localSet t64_0,
     .i64Const 0, .localGet t64_5, .i64Sub, .localGet t64_5, .localGet t32_1, .select, .localSet t64_1,
     .i64Const 0, .localSet t64_2,
     .i64Const 0, .localSet t64_3,
     .i32Const 64, .localSet t32_2] ++
    ([.block [] []] ++ ([.loop [] []] ++ loopBody ++ [.end_]) ++ [.end_]) ++
    adjust
  [.localSet t64_5, .localSet t64_4, .localGet t64_5, .i64Eqz] ++
    ([.if_ [] []] ++ [.i64Const 0, .localSet t64_2] ++ [.else_] ++ nonZeroBranch ++ [.end_]) ++
    [.localGet t64_2]

/-- Compile a binary operator on already-compiled operand code. -/
def compileBinopCode (base : Nat) (ty : Ty) (op : BinOp)
    (codeA codeB : List AuditInstr) : List AuditInstr :=
  let t64 := base % 4294967296
  let t64b := (base + 3) % 4294967296
  match ty, op with
  | .v128, .band => codeA ++ codeB ++ [.v128And]
  | .v128, .bor => codeA ++ codeB ++ [.v128Or]
  | .v128, .bxor => codeA ++ codeB ++ [.v128Xor]
  | .i64, .band => codeA ++ codeB ++ [.i64And]
  | .i64, .bor => codeA ++ codeB ++ [.i64Or]
  | .i64, .bxor => codeA ++ codeB ++ [.i64Xor]
  | .i64, .shl => codeA ++ codeB ++ [.i64Shl]
  | .i64, .shr => codeA ++ codeB ++ [.i64ShrS]
  | .i64, .eq => codeA ++ codeB ++ [.i64Eq, .i64ExtendI32S]
  | .i64, .ne => codeA ++ codeB ++ [.i64Ne, .i64ExtendI32S]
  | .i64, .lt => codeA ++ codeB ++ [.i64LtS, .i64ExtendI32S]
  | .i64, .gt => codeA ++ codeB ++ [.i64GtS, .i64ExtendI32S]
  | .i64, .le => codeA ++ codeB ++ [.i64LeS, .i64ExtendI32S]
  | .i64, .ge => codeA ++ codeB ++ [.i64GeS, .i64ExtendI32S]
  | .i64, .add =>
      codeA ++ codeB ++ [.localSet t64b, .localSet t64,
        .localGet t64, .localGet t64b, .i64Add,
        .i64Const (BitVec.ofInt 64 (2 ^ 63 - 1)),
        .localGet t64b, .i64Const 0, .i64GtS,
        .localGet t64, .i64Const (BitVec.ofInt 64 (2 ^ 63 - 1)), .localGet t64b, .i64Sub, .i64GtS,
        .i32And, .i32Eqz, .select,
        .i64Const (BitVec.ofInt 64 (-(2 ^ 63 : Int))),
        .localGet t64b, .i64Const 0, .i64LtS,
        .localGet t64, .i64Const (BitVec.ofInt 64 (-(2 ^ 63 : Int))), .localGet t64b, .i64Sub, .i64LtS,
        .i32And, .i32Eqz, .select]
  | .i64, .sub =>
      codeA ++ codeB ++ [.localSet t64b, .localSet t64,
        .localGet t64, .localGet t64b, .i64Sub,
        .i64Const (BitVec.ofInt 64 (2 ^ 63 - 1)),
        .localGet t64b, .i64Const 0, .i64LtS,
        .localGet t64, .i64Const (BitVec.ofInt 64 (2 ^ 63 - 1)), .localGet t64b, .i64Add, .i64GtS,
        .i32And, .i32Eqz, .select,
        .i64Const (BitVec.ofInt 64 (-(2 ^ 63 : Int))),
        .localGet t64b, .i64Const 0, .i64GtS,
        .localGet t64, .i64Const (BitVec.ofInt 64 (-(2 ^ 63 : Int))), .localGet t64b, .i64Add, .i64LtS,
        .i32And, .i32Eqz, .select]
  | .i64, .mul => codeA ++ codeB ++ compileSatMul64Instrs base
  | .i64, .div => codeA ++ codeB ++ compileDivRem64Instrs base false
  | .i64, .rem => codeA ++ codeB ++ compileDivRem64Instrs base true
  | ty, .add =>
      if ty.isScalar && ty.scalarWidth ≤ 32 then
        codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty ++
          [.i64Add] ++ clampI64Instrs t64 (scalarLoInt ty) (scalarHiInt ty) ++
          narrowFromI64 ty
      else [.unreachable]
  | ty, .sub =>
      if ty.isScalar && ty.scalarWidth ≤ 32 then
        codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty ++
          [.i64Sub] ++ clampI64Instrs t64 (scalarLoInt ty) (scalarHiInt ty) ++
          narrowFromI64 ty
      else [.unreachable]
  | ty, .mul =>
      if ty.isScalar && ty.scalarWidth ≤ 32 then
        let shiftCode :=
          if ty.fracBits > 0 then [.i64Const (BitVec.ofNat 64 ty.fracBits), .i64ShrS]
          else []
        codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty ++
          [.i64Mul] ++ shiftCode ++
          clampI64Instrs t64 (scalarLoInt ty) (scalarHiInt ty) ++
          narrowFromI64 ty
      else [.unreachable]
  | ty, .div =>
      if ty.isScalar && ty.scalarWidth ≤ 32 then
        let scaleCode :=
          if ty.fracBits > 0 then [.i64Const (BitVec.ofNat 64 ty.fracBits), .i64Shl]
          else []
        codeA ++ widenToI64 ty ++ scaleCode ++ codeB ++ widenToI64 ty ++
          compileDivRem64Instrs base false ++
          clampI64Instrs t64 (scalarLoInt ty) (scalarHiInt ty) ++
          narrowFromI64 ty
      else [.unreachable]
  | ty, .rem =>
      if ty.isScalar && ty.scalarWidth ≤ 32 then
        codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty ++
          compileDivRem64Instrs base true ++
          clampI64Instrs t64 (scalarLoInt ty) (scalarHiInt ty) ++
          narrowFromI64 ty
      else [.unreachable]
  | ty, .band =>
      if ty.isScalar && ty.scalarWidth ≤ 32 then
        codeA ++ codeB ++ [.i32And] ++ maskI32Instrs ty
      else [.unreachable]
  | ty, .bor =>
      if ty.isScalar && ty.scalarWidth ≤ 32 then
        codeA ++ codeB ++ [.i32Or] ++ maskI32Instrs ty
      else [.unreachable]
  | ty, .bxor =>
      if ty.isScalar && ty.scalarWidth ≤ 32 then
        codeA ++ codeB ++ [.i32Xor] ++ maskI32Instrs ty
      else [.unreachable]
  | ty, .shl =>
      if ty.isScalar && ty.scalarWidth ≤ 32 then
        if ty.scalarWidth == 32 then codeA ++ codeB ++ [.i32Shl]
        else
          codeA ++ codeB ++
            [.i32Const (BitVec.ofNat 32 (ty.scalarWidth - 1)), .i32And, .i32Shl] ++
            maskI32Instrs ty
      else [.unreachable]
  | ty, .shr =>
      if ty.isScalar && ty.scalarWidth ≤ 32 then
        if ty.scalarWidth == 32 then
          if ty.isSigned then codeA ++ codeB ++ [.i32ShrS]
          else codeA ++ codeB ++ [.i32ShrU]
        else if ty.isSigned then
          codeA ++ [.i32Const (BitVec.ofNat 32 (32 - ty.scalarWidth)), .i32Shl,
                    .i32Const (BitVec.ofNat 32 (32 - ty.scalarWidth)), .i32ShrS] ++
            codeB ++ [.i32Const (BitVec.ofNat 32 (ty.scalarWidth - 1)), .i32And,
                      .i32ShrS] ++ maskI32Instrs ty
        else
          codeA ++ maskI32Instrs ty ++ codeB ++
            [.i32Const (BitVec.ofNat 32 (ty.scalarWidth - 1)), .i32And, .i32ShrU]
      else [.unreachable]
  | ty, .eq =>
      if ty.isScalar && ty.scalarWidth ≤ 32 then
        if ty.scalarWidth == 32 then codeA ++ codeB ++ [.i32Eq]
        else codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty ++ [.i64Eq]
      else [.unreachable]
  | ty, .ne =>
      if ty.isScalar && ty.scalarWidth ≤ 32 then
        if ty.scalarWidth == 32 then codeA ++ codeB ++ [.i32Ne]
        else codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty ++ [.i64Ne]
      else [.unreachable]
  | ty, .lt =>
      if ty.isScalar && ty.scalarWidth ≤ 32 then
        if ty.scalarWidth == 32 then codeA ++ codeB ++ [.i32LtS]
        else codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty ++ [.i64LtS]
      else [.unreachable]
  | ty, .gt =>
      if ty.isScalar && ty.scalarWidth ≤ 32 then
        if ty.scalarWidth == 32 then codeA ++ codeB ++ [.i32GtS]
        else codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty ++ [.i64GtS]
      else [.unreachable]
  | ty, .le =>
      if ty.isScalar && ty.scalarWidth ≤ 32 then
        if ty.scalarWidth == 32 then codeA ++ codeB ++ [.i32LeS]
        else codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty ++ [.i64LeS]
      else [.unreachable]
  | ty, .ge =>
      if ty.isScalar && ty.scalarWidth ≤ 32 then
        if ty.scalarWidth == 32 then codeA ++ codeB ++ [.i32GeS]
        else codeA ++ widenToI64 ty ++ codeB ++ widenToI64 ty ++ [.i64GeS]
      else [.unreachable]

def compileUnopCode (base : Nat) (ty : Ty) (op : UnOp)
    (codeA : List AuditInstr) : List AuditInstr :=
  match ty, op with
  | .i64, .bnot => codeA ++ [.i64Const (BitVec.allOnes 64), .i64Xor]
  | .i64, .lnot => codeA ++ [.i64Eqz, .i64ExtendI32S]
  | .i64, .neg => compileBinopCode base .i64 .sub [.i64Const 0] codeA
  | ty, .neg =>
      if ty.isScalar && ty.scalarWidth ≤ 32 then
        compileBinopCode base ty .sub [.i32Const 0] codeA
      else [.unreachable]
  | ty, .bnot =>
      if ty.isScalar && ty.scalarWidth ≤ 32 then
        codeA ++ [.i32Const (BitVec.ofNat 32 (2 ^ ty.scalarWidth - 1)), .i32Xor]
      else [.unreachable]
  | ty, .lnot =>
      if ty.isScalar && ty.scalarWidth ≤ 32 then
        codeA ++ maskI32Instrs ty ++ [.i32Eqz]
      else [.unreachable]

def compileLaneCode (base : Nat) (op : LaneOp)
    (codeA codeB : List AuditInstr) (tyA tyB : Option Ty) : List AuditInstr :=
  let t32 := (base + 1) % 4294967296
  let tV := (base + 4) % 4294967296
  match op with
  | .satAdd8 => codeA ++ codeB ++ [.v128AddSat8s]
  | .satSub8 => codeA ++ codeB ++ [.v128SubSat8s]
  | .satAdd16 => codeA ++ codeB ++ [.v128AddSat16s]
  | .satSub16 => codeA ++ codeB ++ [.v128SubSat16s]
  | .satUAdd8 => codeA ++ codeB ++ [.v128AddSat8u]
  | .satUSub8 => codeA ++ codeB ++ [.v128SubSat8u]
  | .satUAdd16 => codeA ++ codeB ++ [.v128AddSat16u]
  | .satUSub16 => codeA ++ codeB ++ [.v128SubSat16u]
  | .swizzle => codeA ++ codeB ++ [.v128Swizzle]
  | .dotI16 => codeA ++ codeB ++ [.v128Dot16]
  | .splat8 => codeA ++ idxToI32 tyA ++ [.v128Splat8]
  | .splat16 => codeA ++ idxToI32 tyA ++ [.v128Splat16]
  | .extract8 i =>
      if i < 16 then codeA ++ [.v128Extract8u i] else codeA ++ [.drop_, .i32Const 0]
  | .extract16 i =>
      if i < 8 then codeA ++ [.v128Extract16u i] else codeA ++ [.drop_, .i32Const 0]
  | .insert8 i =>
      if i < 16 then codeA ++ codeB ++ idxToI32 tyB ++ [.v128Replace8 i]
      else codeA ++ codeB ++ [.drop_]
  | .insert16 i =>
      if i < 8 then codeA ++ codeB ++ idxToI32 tyB ++ [.v128Replace16 i]
      else codeA ++ codeB ++ [.drop_]
  | .popcnt8 =>
      codeA ++ [.localSet tV, .v128Const 0] ++
        (List.range 16).flatMap (fun i =>
          [.localGet tV, .v128Extract8u i, .i32Popcnt, .v128Replace8 i])
  | .shl8 =>
      codeA ++ codeB ++ idxToI32 tyB ++
        [.i32Const 7, .i32And, .localSet t32, .localSet tV, .v128Const 0] ++
        (List.range 16).flatMap (fun i =>
          [.localGet tV, .v128Extract8u i, .localGet t32, .i32Shl,
           .i32Const 255, .i32And, .v128Replace8 i])
  | .shr8 =>
      codeA ++ codeB ++ idxToI32 tyB ++
        [.i32Const 7, .i32And, .localSet t32, .localSet tV, .v128Const 0] ++
        (List.range 16).flatMap (fun i =>
          [.localGet tV, .v128Extract8u i, .localGet t32, .i32ShrU,
           .v128Replace8 i])
  | .shrS8 =>
      codeA ++ codeB ++ idxToI32 tyB ++
        [.i32Const 7, .i32And, .localSet t32, .localSet tV, .v128Const 0] ++
        (List.range 16).flatMap (fun i =>
          [.localGet tV, .v128Extract8s i, .localGet t32, .i32ShrS,
           .i32Const 255, .i32And, .v128Replace8 i])
  | .shl16 =>
      codeA ++ codeB ++ idxToI32 tyB ++
        [.i32Const 15, .i32And, .localSet t32, .localSet tV, .v128Const 0] ++
        (List.range 8).flatMap (fun i =>
          [.localGet tV, .v128Extract16u i, .localGet t32, .i32Shl,
           .i32Const 65535, .i32And, .v128Replace16 i])
  | .shr16 =>
      codeA ++ codeB ++ idxToI32 tyB ++
        [.i32Const 15, .i32And, .localSet t32, .localSet tV, .v128Const 0] ++
        (List.range 8).flatMap (fun i =>
          [.localGet tV, .v128Extract16u i, .localGet t32, .i32ShrU,
           .v128Replace16 i])
  | .shrS16 =>
      codeA ++ codeB ++ idxToI32 tyB ++
        [.i32Const 15, .i32And, .localSet t32, .localSet tV, .v128Const 0] ++
        (List.range 8).flatMap (fun i =>
          [.localGet tV, .v128Extract16s i, .localGet t32, .i32ShrS,
           .i32Const 65535, .i32And, .v128Replace16 i])

/-- 64-bit SWAR parallel 8-lane byte popcount sequence (21 flat instructions). -/
def swarPopcnt64Instrs (t64 : Nat) : List AuditInstr :=
  let t := t64 % 4294967296
  [.localTee t,
   .localGet t, .i64Const 1, .i64ShrU,
   .i64Const (BitVec.ofNat 64 0x5555555555555555), .i64And,
   .i64Sub,
   .localTee t,
   .i64Const (BitVec.ofNat 64 0x3333333333333333), .i64And,
   .localGet t, .i64Const 2, .i64ShrU,
   .i64Const (BitVec.ofNat 64 0x3333333333333333), .i64And,
   .i64Add,
   .localTee t,
   .localGet t, .i64Const 4, .i64ShrU,
   .i64Add,
   .i64Const (BitVec.ofNat 64 0x0f0f0f0f0f0f0f0f), .i64And]

/-- Optional fast `v128` lane lowering (`optI32 = true`): replaces the 66-instr
    per-byte `.popcnt8` loop with 48-instr 64-bit SWAR parallel byte popcount. -/
def compileLaneOpt (optI32 : Bool) (base : Nat) (op : LaneOp)
    (codeA codeB : List AuditInstr) (tyA tyB : Option Ty) : List AuditInstr :=
  if optI32 then
    match op with
    | .popcnt8 =>
        let t64 := base % 4294967296
        let tV := (base + 4) % 4294967296
        codeA ++ [.localSet tV, .v128Const 0, .localGet tV, .v128Extract64 0] ++
          swarPopcnt64Instrs t64 ++
          [.v128Replace64 0, .localGet tV, .v128Extract64 1] ++
          swarPopcnt64Instrs t64 ++
          [.v128Replace64 1]
    | _ => compileLaneCode base op codeA codeB tyA tyB
  else
    compileLaneCode base op codeA codeB tyA tyB

def cmp32InstrOf : BinOp → AuditInstr
  | .eq => .i32Eq
  | .ne => .i32Ne
  | .lt => .i32LtS
  | .gt => .i32GtS
  | .le => .i32LeS
  | .ge => .i32GeS
  | _ => .unreachable

def shiftNarrowCmpArg (ty : Ty) (e : CoreExpr) (code : List AuditInstr) : List AuditInstr :=
  match e with
  | .lit ty' v =>
      if ty' == ty then
        let m := Val.maskToWidth ty.scalarWidth v
        [.i32Const (BitVec.ofNat 32 m.toNat <<< (32 - ty.scalarWidth))]
      else
        code ++ [.i32Const (BitVec.ofNat 32 (32 - ty.scalarWidth)), .i32Shl]
  | _ => code ++ [.i32Const (BitVec.ofNat 32 (32 - ty.scalarWidth)), .i32Shl]

/-- Optional fast lowering when `optI32 = true`:
    1. Overflow-free `i32` `.add`/`.sub`/`.mul` → single native `.i32Add`/`.i32Sub`/`.i32Mul`.
    2. One-sided `i32` `.add`/`.sub` (literal RHS or proved non-negative/non-positive RHS
       interval) → 8-instr (literal) or 11-instr (general) branchless 32-bit saturation.
    3. Narrow scalar comparisons (`w < 32`) → 32-bit comparisons without `i64` widening. -/
def compileBinopOpt (optI32 : Bool) (scope : Scope) (vb : VarBounds) (base : Nat)
    (ty : Ty) (op : BinOp) (a b : CoreExpr) (codeA codeB : List AuditInstr) :
    List AuditInstr :=
  if !optI32 then
    compileBinopCode base ty op codeA codeB
  else if ty == .i32 && binopFitsI32 scope vb op a b then
    match op with
    | .add => codeA ++ codeB ++ [.i32Add]
    | .sub => codeA ++ codeB ++ [.i32Sub]
    | .mul => codeA ++ codeB ++ [.i32Mul]
    | _ => compileBinopCode base ty op codeA codeB
  else if ty == .i32 && (op == .add || op == .sub) then
    let t32a := (base + 1) % 4294967296
    let t32b := (base + 2) % 4294967296
    match op, b with
    | .add, .lit .i32 cv =>
        let c := Val.toIntOf .i32 (Val.maskToWidth 32 cv)
        if c == 0 then codeA
        else if 0 < c then
          codeA ++ [.localTee t32a, .i32Const (BitVec.ofInt 32 c), .i32Add,
            .i32Const (BitVec.ofInt 32 i32Hi), .localGet t32a,
            .i32Const (BitVec.ofInt 32 (i32Hi - c)), .i32LeS, .select]
        else if i32Lo < c then
          codeA ++ [.localTee t32a, .i32Const (BitVec.ofInt 32 c), .i32Add,
            .i32Const (BitVec.ofInt 32 i32Lo), .localGet t32a,
            .i32Const (BitVec.ofInt 32 (i32Lo - c)), .i32GeS, .select]
        else compileBinopCode base ty op codeA codeB
    | .sub, .lit .i32 cv =>
        let c := Val.toIntOf .i32 (Val.maskToWidth 32 cv)
        if c == 0 then codeA
        else if 0 < c then
          codeA ++ [.localTee t32a, .i32Const (BitVec.ofInt 32 c), .i32Sub,
            .i32Const (BitVec.ofInt 32 i32Lo), .localGet t32a,
            .i32Const (BitVec.ofInt 32 (i32Lo + c)), .i32GeS, .select]
        else if i32Lo < c then
          codeA ++ [.localTee t32a, .i32Const (BitVec.ofInt 32 c), .i32Sub,
            .i32Const (BitVec.ofInt 32 i32Hi), .localGet t32a,
            .i32Const (BitVec.ofInt 32 (i32Hi + c)), .i32LeS, .select]
        else compileBinopCode base ty op codeA codeB
    | .add, _ =>
        match exprInterval scope vb b with
        | some (loB, hiB) =>
            if 0 ≤ loB then
              codeA ++ codeB ++ [.localSet t32b, .localTee t32a, .localGet t32b, .i32Add,
                .i32Const (BitVec.ofInt 32 i32Hi), .localGet t32a,
                .i32Const (BitVec.ofInt 32 i32Hi), .localGet t32b, .i32Sub, .i32LeS, .select]
            else if i32Lo < loB && hiB ≤ 0 then
              codeA ++ codeB ++ [.localSet t32b, .localTee t32a, .localGet t32b, .i32Add,
                .i32Const (BitVec.ofInt 32 i32Lo), .localGet t32a,
                .i32Const (BitVec.ofInt 32 i32Lo), .localGet t32b, .i32Sub, .i32GeS, .select]
            else compileBinopCode base ty op codeA codeB
        | none => compileBinopCode base ty op codeA codeB
    | .sub, _ =>
        match exprInterval scope vb b with
        | some (loB, hiB) =>
            if 0 ≤ loB then
              codeA ++ codeB ++ [.localSet t32b, .localTee t32a, .localGet t32b, .i32Sub,
                .i32Const (BitVec.ofInt 32 i32Lo), .localGet t32a,
                .i32Const (BitVec.ofInt 32 i32Lo), .localGet t32b, .i32Add, .i32GeS, .select]
            else if i32Lo < loB && hiB ≤ 0 then
              codeA ++ codeB ++ [.localSet t32b, .localTee t32a, .localGet t32b, .i32Sub,
                .i32Const (BitVec.ofInt 32 i32Hi), .localGet t32a,
                .i32Const (BitVec.ofInt 32 i32Hi), .localGet t32b, .i32Add, .i32LeS, .select]
            else compileBinopCode base ty op codeA codeB
        | none => compileBinopCode base ty op codeA codeB
    | _, _ => compileBinopCode base ty op codeA codeB
  else if ty.isScalar && ty.scalarWidth < 32 &&
      (op == .eq || op == .ne || op == .lt || op == .gt || op == .le || op == .ge) then
    if op == .eq || op == .ne || !ty.isSigned then
      codeA ++ codeB ++ [cmp32InstrOf op]
    else
      shiftNarrowCmpArg ty a codeA ++ shiftNarrowCmpArg ty b codeB ++ [cmp32InstrOf op]
  else
    compileBinopCode base ty op codeA codeB

mutual
/-- Compile any core expression under parameterized `MemoryLayout L` and
    optional certified overflow-free `i32` lowering (`optI32`). -/
def compileCoreExprLayout (L : MemoryLayout) (optI32 : Bool) (vb : VarBounds)
    (scope : Scope) (base : Nat) : CoreExpr → List AuditInstr
  | .lit ty v =>
      let m := Val.maskToWidth ty.scalarWidth v
      match tyToWTy ty with
      | .i32 => [.i32Const (BitVec.ofNat 32 m.toNat)]
      | .i64 => [.i64Const (BitVec.ofNat 64 m.toNat)]
      | .v128 => [.v128Const v]
  | .var name => [.localGet (nameIndex (scope.map Prod.fst) name % 4294967296)]
  | .binop ty op a b =>
      compileBinopOpt optI32 scope vb base ty op a b
        (compileCoreExprLayout L optI32 vb scope base a)
        (compileCoreExprLayout L optI32 vb scope base b)
  | .unop ty op a =>
      compileUnopCode base ty op (compileCoreExprLayout L optI32 vb scope base a)
  | .loadE seg idx ty =>
      compileCoreExprLayout L optI32 vb scope base idx ++
        idxToI32 (typeOfExpr scope idx) ++
        loadInstrFor ty (segBaseOf L seg)
  | .sizeOfE ty => [.i64Const (BitVec.ofNat 64 ty.sizeOf)]
  | .alignOfE ty => [.i64Const (BitVec.ofNat 64 ty.alignOf)]
  | .offsetOfE fs idx =>
      [.i64Const (BitVec.ofNat 64 ((offsetOf fs idx).getD 0))]
  | .laneE op a b =>
      compileLaneOpt optI32 base op
        (compileCoreExprLayout L optI32 vb scope base a)
        (compileCoreExprLayout L optI32 vb scope base b)
        (typeOfExpr scope a) (typeOfExpr scope b)
  | .castE ty a =>
      let t64 := base % 4294967296
      let t32 := (base + 1) % 4294967296
      let src := typeOfExpr scope a
      let codeA := compileCoreExprLayout L optI32 vb scope base a
      if ty == .void then codeA ++ [.drop_, .i32Const 0]
      else
        match src, tyToWTy ty with
        | some .i64, .i32 => codeA ++ [.i32WrapI64] ++ maskI32Instrs ty
        | some .i64, .i64 => codeA
        | some .i64, .v128 => codeA ++ [.localSet t64, .v128Const 0, .localGet t64, .v128Replace64 0]
        | some .v128, .i32 => codeA ++ [.v128Extract32 0] ++ maskI32Instrs ty
        | some .v128, .i64 => codeA ++ [.v128Extract64 0]
        | some .v128, .v128 => codeA
        | some _, .i32 => codeA ++ maskI32Instrs ty
        | some _, .i64 =>
            -- Exact zero-extension from i32 (since Eval.castE masks unsigned bits)
            codeA ++ [.i64ExtendI32S, .i64Const (BitVec.ofNat 64 (2 ^ 32 - 1)), .i64And]
        | some _, .v128 => codeA ++ [.localSet t32, .v128Const 0, .localGet t32, .v128Replace32 0]
        | none, _ => [.unreachable]
  | .enumMk _ tag payload =>
      compileCoreExprLayout L optI32 vb scope base payload ++ [.drop_, .i32Const (BitVec.ofNat 32 tag)]
  | .structMk _ fields =>
      compileCoreDropListLayout L optI32 vb scope base fields ++ [.i32Const 0]

def compileCoreListLayout (L : MemoryLayout) (optI32 : Bool) (vb : VarBounds)
    (scope : Scope) (base : Nat) : ExprList → List AuditInstr
  | .nil => []
  | .cons e rest =>
      compileCoreExprLayout L optI32 vb scope base e ++
        compileCoreListLayout L optI32 vb scope base rest

def compileCoreDropListLayout (L : MemoryLayout) (optI32 : Bool) (vb : VarBounds)
    (scope : Scope) (base : Nat) : ExprList → List AuditInstr
  | .nil => []
  | .cons e rest =>
      compileCoreExprLayout L optI32 vb scope base e ++ [.drop_] ++
        compileCoreDropListLayout L optI32 vb scope base rest
end

abbrev compileCoreExpr (scope : Scope) (base : Nat) : CoreExpr → List AuditInstr :=
  compileCoreExprLayout MemoryLayout.defaultMicro false [] scope base

abbrev compileCoreList (scope : Scope) (base : Nat) : ExprList → List AuditInstr :=
  compileCoreListLayout MemoryLayout.defaultMicro false [] scope base

abbrev compileCoreDropList (scope : Scope) (base : Nat) : ExprList → List AuditInstr :=
  compileCoreDropListLayout MemoryLayout.defaultMicro false [] scope base

def fnIdxOf : List (String × Nat) → String → Option Nat
  | [], _ => none
  | (n, i) :: rest, name => if n == name then some i else fnIdxOf rest name

mutual
/-- Compile any post-comptime `CoreStmt` under parameterized `MemoryLayout L`
    and optional certified overflow-free `i32` lowering (`optI32`). -/
def compileStmtCoreLayout (L : MemoryLayout) (optI32 : Bool)
    (fnTab : List (String × Nat)) (scope : Scope) (base : Nat)
    (vb : VarBounds) (breakDepth : Option Nat) : CoreStmt → List AuditInstr
  | .skip => []
  | .seq a b =>
      let vb1 := if optI32 then stepBoundsStmt scope vb a else []
      compileStmtCoreLayout L optI32 fnTab scope base vb breakDepth a ++
        compileStmtCoreLayout L optI32 fnTab scope base vb1 breakDepth b
  | .assign name e =>
      compileCoreExprLayout L optI32 vb scope base e ++
        [.localSet (nameIndex (scope.map Prod.fst) name % 4294967296)]
  | .store slice idx ty e =>
      let idxCode := compileCoreExprLayout L optI32 vb scope base idx ++
        idxToI32 (typeOfExpr scope idx)
      let addrCode :=
        if slice.off == 0 then idxCode
        else idxCode ++ [.i32Const (BitVec.ofNat 32 slice.off), .i32Add]
      addrCode ++
        compileCoreExprLayout L optI32 vb scope base e ++
        storeInstrFor ty (segBaseOf L slice.seg)
  | .ifStmt cond t e =>
      let bd' := breakDepth.map (· + 1)
      let vbt := if optI32 then refineCond scope vb cond else []
      compileCoreExprLayout L optI32 vb scope base cond ++
        condToI32Code base (typeOfExpr scope cond) ++
        [.if_ [] []] ++
        compileStmtCoreLayout L optI32 fnTab scope base vbt bd' t ++
        [.else_] ++
        compileStmtCoreLayout L optI32 fnTab scope base vb bd' e ++
        [.end_]
  | .whileStmt cond body =>
      let vbInv := if optI32 then loopInvFor scope vb cond body else []
      let vbBody := if optI32 then refineCond scope vbInv cond else []
      [.block [] []] ++
        ([.loop [] []] ++
          compileCoreExprLayout L optI32 vbInv scope base cond ++
          condToI32Code base (typeOfExpr scope cond) ++
          [.i32Eqz, .brIf 1] ++
          compileStmtCoreLayout L optI32 fnTab scope base vbBody (some 1) body ++
          [.br 0, .end_]) ++
        [.end_]
  | .breakStmt =>
      match breakDepth with
      | some d => [.br (d % 4294967296)]
      | none => [.unreachable]
  | .matchStmt scrut arms defaultS =>
      match typeOfExpr scope scrut with
      | some .i64 =>
          let t64 := base % 4294967296
          compileCoreExprLayout L optI32 vb scope base scrut ++
            [.localSet t64] ++
            compileArmsCoreLayout L optI32 fnTab scope base vb breakDepth true t64 arms defaultS
      | _ =>
          let t32 := (base + 1) % 4294967296
          compileCoreExprLayout L optI32 vb scope base scrut ++
            idxToI32 (typeOfExpr scope scrut) ++
            [.localSet t32] ++
            compileArmsCoreLayout L optI32 fnTab scope base vb breakDepth false t32 arms defaultS
  | .callStmt fn args result =>
      match fnIdxOf fnTab fn with
      | some idx =>
          compileCoreListLayout L optI32 vb scope base args ++
            [.call (idx % 4294967296),
             .localSet (nameIndex (scope.map Prod.fst) result % 4294967296)]
      | none => [.unreachable]
  | .returnStmt e =>
      compileCoreExprLayout L optI32 vb scope base e ++ [.return_]
  | .bakeLut _ _ => []
  | .catchBreak body onBreak =>
      let bd' := breakDepth.map (· + 1)
      [.block [] []] ++
        ([.block [] []] ++
          compileStmtCoreLayout L optI32 fnTab scope base vb (some 0) body ++
          [.br 1, .end_]) ++
        compileStmtCoreLayout L optI32 fnTab scope base [] bd' onBreak ++
        [.end_]
  | .assignComptime _ _ _ => [.unreachable]
  | .comptimeFor _ _ _ _ => [.unreachable]
termination_by s => stmtSize s
decreasing_by all_goals (simp [stmtSize, armsSize]; try omega)

def compileArmsCoreLayout (L : MemoryLayout) (optI32 : Bool)
    (fnTab : List (String × Nat)) (scope : Scope)
    (base : Nat) (vb : VarBounds) (breakDepth : Option Nat) (is64 : Bool) (scrutLoc : Nat) :
    ArmList → CoreStmt → List AuditInstr
  | .nil, defaultS =>
      compileStmtCoreLayout L optI32 fnTab scope base vb breakDepth defaultS
  | .cons tag body rest, defaultS =>
      let bd' := breakDepth.map (· + 1)
      let cmpCode : List AuditInstr :=
        if is64 then [.localGet scrutLoc, .i64Const (BitVec.ofNat 64 tag), .i64Eq]
        else [.localGet scrutLoc, .i32Const (BitVec.ofNat 32 tag), .i32Eq]
      cmpCode ++ [.if_ [] []] ++
        compileStmtCoreLayout L optI32 fnTab scope base vb bd' body ++
        [.else_] ++
        compileArmsCoreLayout L optI32 fnTab scope base vb bd' is64 scrutLoc rest defaultS ++
        [.end_]
termination_by arms defaultS => armsSize arms + stmtSize defaultS
decreasing_by all_goals (simp [stmtSize, armsSize]; try omega)
end

abbrev compileStmtCore (fnTab : List (String × Nat)) (scope : Scope)
    (base : Nat) (breakDepth : Option Nat) : CoreStmt → List AuditInstr :=
  compileStmtCoreLayout MemoryLayout.defaultMicro false fnTab scope base [] breakDepth

abbrev compileArmsCore (fnTab : List (String × Nat)) (scope : Scope)
    (base : Nat) (breakDepth : Option Nat) (is64 : Bool) (scrutLoc : Nat) :
    ArmList → CoreStmt → List AuditInstr :=
  compileArmsCoreLayout MemoryLayout.defaultMicro false fnTab scope base [] breakDepth is64 scrutLoc

def compileFnBodyLayout (L : MemoryLayout) (optI32 : Bool)
    (fnTab : List (String × Nat)) (f : CoreFn) : List AuditInstr :=
  let scope := f.params ++ f.locals
  let vb0 := if optI32 then initFnBounds f else []
  compileStmtCoreLayout L optI32 fnTab scope scope.length vb0 none f.body ++
    [zeroConstOfWTy (tyToWTy f.retTy)]

def compileFnBody (fnTab : List (String × Nat)) (f : CoreFn) : List AuditInstr :=
  compileFnBodyLayout MemoryLayout.defaultMicro false fnTab f

def compileDevLayout (L : MemoryLayout) (optI32 : Bool) (prog : CoreProg) : AuditModule :=
  let fnTab : List (String × Nat) :=
    (List.range prog.fns.length).map (fun i => ((prog.fns.getD i default).name, i))
  { types := prog.fns.map (fun f =>
      (f.params.map (fun p => tyToWTy p.2), [tyToWTy f.retTy]))
    funcTypeIdx := List.range prog.fns.length
    funcLocals := prog.fns.map (fun f =>
      f.locals.map (fun p => tyToWTy p.2) ++ scratchLocalTys)
    funcBodies := prog.fns.map (compileFnBodyLayout L optI32 fnTab)
    memPages := wasmPagesOf L
    globals := []
    exports := (List.range prog.fns.length).map (fun i =>
      (sanitizeExportName (prog.fns.getD i default).name, i))
    dataSegs := if prog.tableBytes.size == 0 then []
      else [(segBaseOf L .table, byteList (paddedTableLayout L prog.tableBytes))] }

def compileDevLayoutBytes (L : MemoryLayout) (optI32 : Bool) (prog : CoreProg) : ByteArray :=
  encodeWasm (compileDevLayout L optI32 prog)

def compileDev (prog : CoreProg) : AuditModule :=
  compileDevLayout MemoryLayout.defaultMicro false prog

def compileDevWithTable (prog : CoreProg) (tableBytes : ByteArray) : AuditModule :=
  compileDev { prog with tableBytes := tableBytes }

def compileDevBytes (prog : CoreProg) : ByteArray :=
  encodeWasm (compileDev prog)

theorem initialMem_compileDevLayout (L : MemoryLayout) (optI32 : Bool) (prog : CoreProg) :
    initialMem (compileDevLayout L optI32 prog) =
      some (wasmMemOfLayout L (withTableLayout L prog (defaultMemLayout L))) := by
  unfold compileDevLayout initialMem
  dsimp only
  by_cases h0 : prog.tableBytes.size == 0
  · simp only [h0, ↓reduceIte, List.foldl_nil]
    have hbl : byteList prog.tableBytes = [] := by
      have hs : prog.tableBytes.size = 0 := beq_iff_eq.mp h0
      cases h : prog.tableBytes with
      | mk arr =>
          rw [h] at hs
          simp only [ByteArray.size, Array.size] at hs
          exact List.eq_nil_of_length_eq_zero hs
    have hpt : paddedTableLayout L prog.tableBytes = zeroBytes L.tableBytes := by
      unfold paddedTableLayout zeroBytes
      rw [hbl]
      simp only [List.length_nil, Nat.zero_le, ↓reduceIte, List.nil_append, Nat.sub_zero]
    have hwt : withTableLayout L prog (defaultMemLayout L) = defaultMemLayout L := by
      unfold withTableLayout setSeg
      rw [hpt]
      rfl
    rw [hwt, wasmMemOfLayout_defaultMemLayout L]
  · have hbound : segBaseOf L .table + L.tableBytes ≤ wasmPagesOf L * 65536 :=
      Nat.le_trans (segBaseOf_add_segSizeOf_le L .table) (totalBytes_le_wasmPages L)
    simp only [h0, Bool.false_eq_true, ↓reduceIte, List.foldl_cons, List.foldl_nil,
      paddedTableLayout_length, List.length_replicate, hbound, ↓reduceIte]
    exact congrArg some (initialMem_withTableLayout_dataSeg L prog.tableBytes)

theorem initialMem_compileDev (prog : CoreProg) :
    initialMem (compileDev prog) = some (wasmMemOf (withTable prog defaultMem)) := by
  have h := initialMem_compileDevLayout MemoryLayout.defaultMicro false prog
  have hdm : defaultMemLayout MemoryLayout.defaultMicro = defaultMem := rfl
  have hpt : paddedTableLayout MemoryLayout.defaultMicro prog.tableBytes = paddedTable prog.tableBytes := rfl
  have hwt : withTableLayout MemoryLayout.defaultMicro prog (defaultMemLayout MemoryLayout.defaultMicro) =
      withTable prog defaultMem := by
    unfold withTableLayout withTable
    rw [hdm, hpt]
  rw [hwt, wasmMemOfLayout_defaultMicro] at h
  exact h

/-! ## 3. Totality & wire-format certificate (`compileDev_total`) -/

mutual
def exprSize2 : CoreExpr → Nat
  | .binop _ _ a b => 1 + exprSize2 a + exprSize2 b
  | .unop _ _ a => 1 + exprSize2 a
  | .loadE _ idx _ => 1 + exprSize2 idx
  | .laneE _ a b => 1 + exprSize2 a + exprSize2 b
  | .castE _ a => 1 + exprSize2 a
  | .enumMk _ _ p => 1 + exprSize2 p
  | .structMk _ fs => 1 + exprListSize2 fs
  | _ => 1

def exprListSize2 : ExprList → Nat
  | .nil => 1
  | .cons e rest => 1 + exprSize2 e + exprListSize2 rest
end

mutual
def stmtSize2 : CoreStmt → Nat
  | .seq a b => 1 + stmtSize2 a + stmtSize2 b
  | .assign _ e => 1 + exprSize2 e
  | .store _ idx _ e => 1 + exprSize2 idx + exprSize2 e
  | .callStmt _ args _ => 1 + exprListSize2 args
  | .assignComptime _ _ args => 1 + exprListSize2 args
  | .comptimeFor _ _ _ b => 1 + stmtSize2 b
  | .bakeLut _ vals => 1 + exprListSize2 vals
  | .ifStmt c t e => 1 + exprSize2 c + stmtSize2 t + stmtSize2 e
  | .whileStmt c b => 1 + exprSize2 c + stmtSize2 b
  | .matchStmt s arms d => 1 + exprSize2 s + armsSize2 arms + stmtSize2 d
  | .catchBreak b ob => 1 + stmtSize2 b + stmtSize2 ob
  | .returnStmt e => 1 + exprSize2 e
  | _ => 1

def armsSize2 : ArmList → Nat
  | .nil => 1
  | .cons _ b rest => 1 + stmtSize2 b + armsSize2 rest
end

def progSize (p : CoreProg) : Nat :=
  (p.fns.map (fun f =>
    1 + f.params.length + f.locals.length + f.name.toList.length +
    stmtSize2 f.body)).sum

theorem exprSize2_pos : ∀ e : CoreExpr, 1 ≤ exprSize2 e
  | .lit _ _ | .var _ | .sizeOfE _ | .alignOfE _ | .offsetOfE _ _ => by simp [exprSize2]
  | .binop _ _ _ _ | .unop _ _ _ | .loadE _ _ _ | .laneE _ _ _
  | .castE _ _ | .enumMk _ _ _ | .structMk _ _ => by simp [exprSize2]; try omega

theorem stmtSize2_pos : ∀ s : CoreStmt, 1 ≤ stmtSize2 s
  | .skip | .breakStmt => by simp [stmtSize2]
  | .seq _ _ | .assign _ _ | .store _ _ _ _ | .callStmt _ _ _
  | .assignComptime _ _ _ | .comptimeFor _ _ _ _ | .bakeLut _ _
  | .ifStmt _ _ _ | .whileStmt _ _ | .matchStmt _ _ _
  | .catchBreak _ _ | .returnStmt _ => by simp [stmtSize2]; try omega

def FlatOk (types : List (List WTy × List WTy)) (i : AuditInstr) : Prop :=
  isFlatInstr i ∧ instrOk types i = true ∧ (encInstr types i).length ≤ 20 ∧
  labelOkInstr 0 i = true

theorem flatOk_mono_label (d : Nat) (i : AuditInstr) (h : labelOkInstr 0 i = true) :
    labelOkInstr d i = true := by
  cases i <;> simp [labelOkInstr] at h ⊢

theorem encSleb5_len (v : Int) : (encSleb5 v).length = 5 := rfl
theorem encSleb10_len (v : Int) : (encSleb10 v).length = 10 := rfl

theorem encInstr_le_20 (types : List (List WTy × List WTy)) :
    ∀ i : AuditInstr,
      (match i with
       | .block [] [] | .loop [] [] | .if_ [] [] => True
       | .block _ _ | .loop _ _ | .if_ _ _ | .brTable _ _ | .v128Shuffle _ => False
       | _ => True) →
      (encInstr types i).length ≤ 20 := by
  intro i hi
  cases i with
  | block p r =>
      cases p <;> cases r <;> first | exact False.elim hi | simp [encInstr, encBlocktype]
  | loop p r =>
      cases p <;> cases r <;> first | exact False.elim hi | simp [encInstr, encBlocktype]
  | if_ p r =>
      cases p <;> cases r <;> first | exact False.elim hi | simp [encInstr, encBlocktype]
  | brTable _ _ | v128Shuffle _ => exact False.elim hi
  | br l | brIf l | call l | localGet l | localSet l | localTee l | globalGet l =>
      simp only [encInstr, List.length_cons, List.length_append, List.length_nil]
      have h := encUleb_length_le l; omega
  | i32Const v =>
      simp only [encInstr, List.length_cons, encSleb5_len]; omega
  | i64Const v =>
      simp only [encInstr, List.length_cons, encSleb10_len]; omega
  | v128Const v =>
      simp only [encInstr, leBytes16, List.length_cons, List.length_append,
        List.length_map, List.length_range]; decide
  | i32Load a o | i32Load8u a o | i32Load16u a o
  | i64Load a o | i64Load8u a o | i64Load16u a o
  | i32Store a o | i32Store8 a o | i32Store16 a o
  | i64Store a o | i64Store8 a o | i64Store16 a o =>
      simp only [encInstr, List.length_cons, List.length_append]
      have h1 := encUleb_length_le a
      have h2 := encUleb_length_le o
      omega
  | v128Load a o | v128Store a o =>
      simp only [encInstr, List.length_cons, List.length_append]
      have h0 := encUleb_length_le 0
      have h11 := encUleb_length_le 11
      have h1 := encUleb_length_le a
      have h2 := encUleb_length_le o
      omega
  | _ =>
      simp only [encInstr, List.length_cons, List.length_append, List.length_nil]
      first
      | decide
      | (have h := encUleb_length_le _; omega)
      | (simp [encUleb, encUlebAux])

def AllFlatOk (types : List (List WTy × List WTy)) (l : List AuditInstr) : Prop :=
  ∀ i ∈ l, FlatOk types i

theorem allFlatOk_nil (types : List (List WTy × List WTy)) : AllFlatOk types [] := by
  intro i hi; cases hi

theorem allFlatOk_cons {types : List (List WTy × List WTy)} {i : AuditInstr}
    {rest : List AuditInstr} (h1 : FlatOk types i) (h2 : AllFlatOk types rest) :
    AllFlatOk types (i :: rest) := by
  intro x hx
  simp only [List.mem_cons] at hx
  rcases hx with rfl | hx
  · exact h1
  · exact h2 x hx

theorem allFlatOk_append {types : List (List WTy × List WTy)} {a b : List AuditInstr}
    (ha : AllFlatOk types a) (hb : AllFlatOk types b) : AllFlatOk types (a ++ b) := by
  intro i hi
  simp only [List.mem_append] at hi
  rcases hi with hi | hi
  · exact ha i hi
  · exact hb i hi

theorem isBalanced_of_allFlatOk {types : List (List WTy × List WTy)} :
    ∀ {l : List AuditInstr}, AllFlatOk types l → IsBalanced l
  | [], _ => .nil
  | i :: rest, h => by
      have hi := h i (by simp)
      have hrest : AllFlatOk types rest := fun x hx => h x (by simp [hx])
      have heq : i :: rest = [i] ++ rest := rfl
      rw [heq]
      exact .append (.flat i hi.1) (isBalanced_of_allFlatOk hrest)

theorem endDepth_block (d : Nat) (p r : List WTy) (is : List AuditInstr) :
    endDepth d (.block p r :: is) = endDepth (d + 1) is := rfl
theorem endDepth_loop (d : Nat) (p r : List WTy) (is : List AuditInstr) :
    endDepth d (.loop p r :: is) = endDepth (d + 1) is := rfl
theorem endDepth_if (d : Nat) (p r : List WTy) (is : List AuditInstr) :
    endDepth d (.if_ p r :: is) = endDepth (d + 1) is := rfl
theorem endDepth_else (d : Nat) (is : List AuditInstr) :
    endDepth d (.else_ :: is) = endDepth d is := rfl
theorem endDepth_end_succ (d : Nat) (is : List AuditInstr) :
    endDepth (d + 1) (.end_ :: is) = endDepth d is := rfl

theorem endDepth_step_flat (d : Nat) (i : AuditInstr)
    (hf : isFlatInstr i) (hl : labelOkInstr d i = true) :
    endDepth d (i :: rest) = endDepth d rest := by
  cases i <;> first | exact False.elim hf | simp [endDepth, hl]

theorem endDepth_append_allFlatOk {types : List (List WTy × List WTy)} :
    ∀ (d : Nat) (l rest : List AuditInstr), AllFlatOk types l →
      endDepth d (l ++ rest) = endDepth d rest
  | d, [], rest, _ => rfl
  | d, i :: l, rest, h => by
      have hi := h i (by simp)
      have hrest : AllFlatOk types l := fun x hx => h x (by simp [hx])
      rw [List.cons_append, endDepth_step_flat d i hi.1 (flatOk_mono_label d i hi.2.2.2)]
      exact endDepth_append_allFlatOk d l rest hrest

/-- Universal codegen well-formedness predicate (used for BOTH expressions
    and statements, since `compileDivRem64Instrs` uses balanced internal
    `block`/`loop`/`if_` blocks). -/
def CodeOk (types : List (List WTy × List WTy)) (d : Nat)
    (code : List AuditInstr) : Prop :=
  (∀ i ∈ code, instrOk types i = true ∧ (encInstr types i).length ≤ 20) ∧
  IsBalanced code ∧
  (∀ rest, endDepth d (code ++ rest) = endDepth d rest)

theorem codeOk_of_allFlatOk {types : List (List WTy × List WTy)} {d : Nat}
    {l : List AuditInstr} (h : AllFlatOk types l) : CodeOk types d l :=
  ⟨fun i hi => ⟨(h i hi).2.1, (h i hi).2.2.1⟩,
   isBalanced_of_allFlatOk h,
   fun rest => endDepth_append_allFlatOk d l rest h⟩

theorem codeOk_append {types : List (List WTy × List WTy)} {d : Nat}
    {a b : List AuditInstr} (ha : CodeOk types d a) (hb : CodeOk types d b) :
    CodeOk types d (a ++ b) :=
  ⟨fun i hi => by
    simp only [List.mem_append] at hi
    rcases hi with hi | hi
    · exact ha.1 i hi
    · exact hb.1 i hi,
   .append ha.2.1 hb.2.1,
   fun rest => by rw [List.append_assoc, ha.2.2, hb.2.2]⟩

theorem codeOk_block {types : List (List WTy × List WTy)} {d : Nat}
    {body : List AuditInstr} (hb : CodeOk types (d + 1) body) :
    CodeOk types d ([.block [] []] ++ body ++ [.end_]) := by
  refine ⟨?_, .block hb.2.1, ?_⟩
  · intro i hi
    rcases List.mem_append.mp hi with hi | hi
    · rcases List.mem_append.mp hi with hi | hi
      · simp only [List.mem_singleton] at hi; subst hi
        exact ⟨by simp [instrOk, blocktypeOk], encInstr_le_20 types _ trivial⟩
      · exact hb.1 i hi
    · simp only [List.mem_singleton] at hi; subst hi
      exact ⟨rfl, encInstr_le_20 types _ trivial⟩
  · intro rest
    have hform : ([AuditInstr.block [] []] ++ body ++ [AuditInstr.end_]) ++ rest =
        .block [] [] :: (body ++ (.end_ :: rest)) := by simp [List.append_assoc]
    rw [hform, endDepth_block, hb.2.2, endDepth_end_succ]

theorem codeOk_loop {types : List (List WTy × List WTy)} {d : Nat}
    {body : List AuditInstr} (hb : CodeOk types (d + 1) body) :
    CodeOk types d ([.loop [] []] ++ body ++ [.end_]) := by
  refine ⟨?_, .loop hb.2.1, ?_⟩
  · intro i hi
    rcases List.mem_append.mp hi with hi | hi
    · rcases List.mem_append.mp hi with hi | hi
      · simp only [List.mem_singleton] at hi; subst hi
        exact ⟨by simp [instrOk, blocktypeOk], encInstr_le_20 types _ trivial⟩
      · exact hb.1 i hi
    · simp only [List.mem_singleton] at hi; subst hi
      exact ⟨rfl, encInstr_le_20 types _ trivial⟩
  · intro rest
    have hform : ([AuditInstr.loop [] []] ++ body ++ [AuditInstr.end_]) ++ rest =
        .loop [] [] :: (body ++ (.end_ :: rest)) := by simp [List.append_assoc]
    rw [hform, endDepth_loop, hb.2.2, endDepth_end_succ]

theorem codeOk_ifElse {types : List (List WTy × List WTy)} {d : Nat}
    {t e : List AuditInstr} (ht : CodeOk types (d + 1) t) (he : CodeOk types (d + 1) e) :
    CodeOk types d ([.if_ [] []] ++ t ++ [.else_] ++ e ++ [.end_]) := by
  refine ⟨?_, .ifElse ht.2.1 he.2.1, ?_⟩
  · intro i hi
    rcases List.mem_append.mp hi with hi | hi
    · rcases List.mem_append.mp hi with hi | hi
      · rcases List.mem_append.mp hi with hi | hi
        · rcases List.mem_append.mp hi with hi | hi
          · simp only [List.mem_singleton] at hi; subst hi
            exact ⟨by simp [instrOk, blocktypeOk], encInstr_le_20 types _ trivial⟩
          · exact ht.1 i hi
        · simp only [List.mem_singleton] at hi; subst hi
          exact ⟨rfl, encInstr_le_20 types _ trivial⟩
      · exact he.1 i hi
    · simp only [List.mem_singleton] at hi; subst hi
      exact ⟨rfl, encInstr_le_20 types _ trivial⟩
  · intro rest
    have hform : ([AuditInstr.if_ [] []] ++ t ++ [AuditInstr.else_] ++ e ++ [AuditInstr.end_]) ++ rest =
        .if_ [] [] :: (t ++ (.else_ :: (e ++ (.end_ :: rest)))) := by simp [List.append_assoc]
    rw [hform, endDepth_if, ht.2.2, endDepth_else, he.2.2, endDepth_end_succ]

theorem codeOk_br {types : List (List WTy × List WTy)} {d l : Nat} (hl : l < d) :
    CodeOk types d [.br (l % 4294967296)] := by
  have hmod : l % 4294967296 < d := Nat.lt_of_le_of_lt (Nat.mod_le l _) hl
  refine ⟨fun i hi => by
    simp only [List.mem_singleton] at hi; subst hi
    exact ⟨by simp [instrOk, Nat.mod_lt _ (by decide : 0 < 4294967296)], encInstr_le_20 types _ trivial⟩,
    .flat _ trivial,
    fun rest => by rw [List.singleton_append, endDepth.eq_def]; simp [labelOkInstr, hmod]⟩

theorem codeOk_brIf {types : List (List WTy × List WTy)} {d l : Nat} (hl : l < d) :
    CodeOk types d [.brIf (l % 4294967296)] := by
  have hmod : l % 4294967296 < d := Nat.lt_of_le_of_lt (Nat.mod_le l _) hl
  refine ⟨fun i hi => by
    simp only [List.mem_singleton] at hi; subst hi
    exact ⟨by simp [instrOk, Nat.mod_lt _ (by decide : 0 < 4294967296)], encInstr_le_20 types _ trivial⟩,
    .flat _ trivial,
    fun rest => by rw [List.singleton_append, endDepth.eq_def]; simp [labelOkInstr, hmod]⟩

theorem flatOk_clampI64 (types : List (List WTy × List WTy)) (t : Nat) (lo hi : Int) :
    AllFlatOk types (clampI64Instrs t lo hi) ∧ (clampI64Instrs t lo hi).length = 12 := by
  refine ⟨?_, rfl⟩
  unfold clampI64Instrs; dsimp only
  repeat (first
    | exact allFlatOk_nil _
    | (apply allFlatOk_cons;
       exact ⟨trivial, by simp [instrOk, Nat.mod_lt _ (by decide : 0 < 4294967296)],
         encInstr_le_20 types _ trivial, rfl⟩))

theorem flatOk_widenToI64 (types : List (List WTy × List WTy)) (ty : Ty) :
    AllFlatOk types (widenToI64 ty) ∧ (widenToI64 ty).length ≤ 5 := by
  cases ty
  all_goals
    simp only [widenToI64, Ty.scalarWidth, Ty.isSigned]
    refine ⟨?_, by simp⟩
    repeat (first
      | exact allFlatOk_nil _
      | (apply allFlatOk_cons; exact ⟨trivial, rfl, encInstr_le_20 types _ trivial, rfl⟩))

theorem flatOk_narrowFromI64 (types : List (List WTy × List WTy)) (ty : Ty) :
    AllFlatOk types (narrowFromI64 ty) ∧ (narrowFromI64 ty).length ≤ 3 := by
  cases ty
  all_goals
    simp only [narrowFromI64, Ty.scalarWidth]
    refine ⟨?_, by simp⟩
    repeat (first
      | exact allFlatOk_nil _
      | (apply allFlatOk_cons; exact ⟨trivial, rfl, encInstr_le_20 types _ trivial, rfl⟩))

theorem flatOk_maskI32 (types : List (List WTy × List WTy)) (ty : Ty) :
    AllFlatOk types (maskI32Instrs ty) ∧ (maskI32Instrs ty).length ≤ 2 := by
  cases ty
  all_goals
    simp only [maskI32Instrs, Ty.scalarWidth]
    refine ⟨?_, by simp⟩
    repeat (first
      | exact allFlatOk_nil _
      | (apply allFlatOk_cons; exact ⟨trivial, rfl, encInstr_le_20 types _ trivial, rfl⟩))

theorem flatOk_condToI32Code (types : List (List WTy × List WTy)) (base : Nat) (ty : Option Ty) :
    AllFlatOk types (condToI32Code base ty) ∧ (condToI32Code base ty).length ≤ 9 := by
  unfold condToI32Code; dsimp only
  cases ty with
  | none => exact ⟨allFlatOk_nil _, by simp⟩
  | some t =>
      cases t
      all_goals
        refine ⟨?_, by simp⟩
        repeat (first
          | exact allFlatOk_nil _
          | (apply allFlatOk_cons;
             exact ⟨trivial, by simp [instrOk, Nat.mod_lt _ (by decide : 0 < 4294967296)],
               encInstr_le_20 types _ trivial, rfl⟩))

theorem flatOk_idxToI32 (types : List (List WTy × List WTy)) (ty : Option Ty) :
    AllFlatOk types (idxToI32 ty) ∧ (idxToI32 ty).length ≤ 2 := by
  unfold idxToI32
  cases ty with
  | none => exact ⟨allFlatOk_nil _, by simp⟩
  | some t =>
      cases t
      all_goals
        refine ⟨?_, by simp⟩
        repeat (first
          | exact allFlatOk_nil _
          | (apply allFlatOk_cons; exact ⟨trivial, by simp [instrOk], encInstr_le_20 types _ trivial, rfl⟩))

theorem flatOk_loadInstrFor (types : List (List WTy × List WTy)) (ty : Ty) (baseAddr : Nat) :
    AllFlatOk types (loadInstrFor ty baseAddr) ∧ (loadInstrFor ty baseAddr).length = 1 := by
  unfold loadInstrFor
  cases ty
  all_goals
    refine ⟨?_, rfl⟩
    apply allFlatOk_cons
    · exact ⟨trivial, by simp [instrOk, Nat.mod_lt _ (by decide : 0 < 4294967296)],
        encInstr_le_20 types _ trivial, rfl⟩
    · exact allFlatOk_nil _

theorem flatOk_storeInstrFor (types : List (List WTy × List WTy)) (ty : Ty) (baseAddr : Nat) :
    AllFlatOk types (storeInstrFor ty baseAddr) ∧ (storeInstrFor ty baseAddr).length = 1 := by
  unfold storeInstrFor
  cases ty
  all_goals
    refine ⟨?_, rfl⟩
    apply allFlatOk_cons
    · exact ⟨trivial, by simp [instrOk, Nat.mod_lt _ (by decide : 0 < 4294967296)],
        encInstr_le_20 types _ trivial, rfl⟩
    · exact allFlatOk_nil _

theorem flatOk_satMul64 (types : List (List WTy × List WTy)) (base : Nat) :
    AllFlatOk types (compileSatMul64Instrs base) ∧ (compileSatMul64Instrs base).length ≤ 100 := by
  have hm0 : base % 4294967296 < 4294967296 := Nat.mod_lt _ (by decide)
  have hm1 : (base + 1) % 4294967296 < 4294967296 := Nat.mod_lt _ (by decide)
  have hm2 : (base + 2) % 4294967296 < 4294967296 := Nat.mod_lt _ (by decide)
  have hm3 : (base + 3) % 4294967296 < 4294967296 := Nat.mod_lt _ (by decide)
  have hm5 : (base + 5) % 4294967296 < 4294967296 := Nat.mod_lt _ (by decide)
  have hm6 : (base + 6) % 4294967296 < 4294967296 := Nat.mod_lt _ (by decide)
  have hm7 : (base + 7) % 4294967296 < 4294967296 := Nat.mod_lt _ (by decide)
  have hm8 : (base + 8) % 4294967296 < 4294967296 := Nat.mod_lt _ (by decide)
  have hm9 : (base + 9) % 4294967296 < 4294967296 := Nat.mod_lt _ (by decide)
  refine ⟨?_, by simp [compileSatMul64Instrs]⟩
  unfold compileSatMul64Instrs; dsimp only
  repeat (first
    | exact allFlatOk_nil _
    | (refine allFlatOk_cons
        ⟨trivial, by simp [instrOk, hm0, hm1, hm2, hm3, hm5, hm6, hm7, hm8, hm9],
          encInstr_le_20 types _ trivial, rfl⟩ ?_))

theorem codeOk_divRem64 (types : List (List WTy × List WTy)) (d base : Nat) (isRem : Bool) :
    CodeOk types d (compileDivRem64Instrs base isRem) ∧
      (compileDivRem64Instrs base isRem).length ≤ 140 := by
  unfold compileDivRem64Instrs; dsimp only
  have hinnerIf : CodeOk types (d + 3)
      ([AuditInstr.if_ [] []] ++
        [.localGet ((base + 6) % 4294967296), .localGet ((base + 3) % 4294967296), .i64Sub,
         .localSet ((base + 6) % 4294967296),
         .localGet ((base + 5) % 4294967296), .i64Const 1,
         .localGet ((base + 9) % 4294967296), .i64ExtendI32S, .i64Shl,
         .i64Or, .localSet ((base + 5) % 4294967296)] ++
       [AuditInstr.else_] ++ [] ++ [AuditInstr.end_]) := by
    apply codeOk_ifElse
    · apply codeOk_of_allFlatOk
      repeat (first
        | exact allFlatOk_nil _
        | refine allFlatOk_cons
            ⟨trivial, by simp [instrOk, Nat.mod_lt _ (by decide : 0 < 4294967296)],
              encInstr_le_20 types _ trivial, rfl⟩ ?_)
    · exact codeOk_of_allFlatOk (allFlatOk_nil _)
  have hloopBody : CodeOk types (d + 3)
      ([.localGet ((base + 9) % 4294967296), .i32Eqz, .brIf 1,
        .localGet ((base + 9) % 4294967296), .i32Const 1, .i32Sub, .localSet ((base + 9) % 4294967296),
        .localGet ((base + 6) % 4294967296), .i64Const 1, .i64Shl,
        .localGet (base % 4294967296), .localGet ((base + 9) % 4294967296), .i64ExtendI32S, .i64ShrU,
        .i64Const 1, .i64And, .i64Or, .localSet ((base + 6) % 4294967296),
        .localGet ((base + 6) % 4294967296), .localGet ((base + 3) % 4294967296), .i64GeU] ++
       [AuditInstr.if_ [] []] ++
        [.localGet ((base + 6) % 4294967296), .localGet ((base + 3) % 4294967296), .i64Sub,
         .localSet ((base + 6) % 4294967296),
         .localGet ((base + 5) % 4294967296), .i64Const 1,
         .localGet ((base + 9) % 4294967296), .i64ExtendI32S, .i64Shl,
         .i64Or, .localSet ((base + 5) % 4294967296)] ++
       [AuditInstr.else_] ++ [] ++ [AuditInstr.end_] ++
       [.br 0]) := by
    have hpre1 : CodeOk types (d + 3) [.localGet ((base + 9) % 4294967296), .i32Eqz] := by
      apply codeOk_of_allFlatOk
      repeat (first
        | exact allFlatOk_nil _
        | refine allFlatOk_cons
            ⟨trivial, by simp [instrOk, Nat.mod_lt _ (by decide : 0 < 4294967296)],
              encInstr_le_20 types _ trivial, rfl⟩ ?_)
    have hbr1 : CodeOk types (d + 3) [.brIf 1] := by
      simpa using codeOk_brIf (types := types) (d := d + 3) (l := 1) (by omega)
    have hpre2 : CodeOk types (d + 3)
        [.localGet ((base + 9) % 4294967296), .i32Const 1, .i32Sub, .localSet ((base + 9) % 4294967296),
         .localGet ((base + 6) % 4294967296), .i64Const 1, .i64Shl,
         .localGet (base % 4294967296), .localGet ((base + 9) % 4294967296), .i64ExtendI32S, .i64ShrU,
         .i64Const 1, .i64And, .i64Or, .localSet ((base + 6) % 4294967296),
         .localGet ((base + 6) % 4294967296), .localGet ((base + 3) % 4294967296), .i64GeU] := by
      apply codeOk_of_allFlatOk
      repeat (first
        | exact allFlatOk_nil _
        | refine allFlatOk_cons
            ⟨trivial, by simp [instrOk, Nat.mod_lt _ (by decide : 0 < 4294967296)],
              encInstr_le_20 types _ trivial, rfl⟩ ?_)
    have hbr0 : CodeOk types (d + 3) [.br 0] := by
      simpa using codeOk_br (types := types) (d := d + 3) (l := 0) (by omega)
    have hcomb := codeOk_append (codeOk_append (codeOk_append (codeOk_append hpre1 hbr1) hpre2) hinnerIf) hbr0
    simpa [List.append_assoc] using hcomb
  have hblk := codeOk_block (codeOk_loop hloopBody)
  have hadj : ∀ b : Bool, CodeOk types (d + 1)
      (if b then
        [.localGet ((base + 3) % 4294967296), .localGet ((base + 6) % 4294967296), .i64Sub,
         .localGet ((base + 6) % 4294967296),
         .localGet ((base + 1) % 4294967296), .localGet ((base + 6) % 4294967296), .i64Const 0, .i64Ne, .i32And,
         .select, .localSet ((base + 5) % 4294967296)]
       else
        [.localGet ((base + 5) % 4294967296), .i64Const 1, .i64Add,
         .localGet ((base + 5) % 4294967296),
         .localGet ((base + 1) % 4294967296), .localGet ((base + 6) % 4294967296), .i64Const 0, .i64Ne, .i32And,
         .select, .localSet ((base + 5) % 4294967296),
         .i64Const 0, .localGet ((base + 5) % 4294967296), .i64Sub,
         .i64Const (BitVec.ofInt 64 (2 ^ 63 - 1)), .localGet ((base + 5) % 4294967296),
         .localGet ((base + 5) % 4294967296), .i64Const (BitVec.ofNat 64 (2 ^ 63)), .i64Eq, .select,
         .localGet ((base + 1) % 4294967296), .localGet ((base + 2) % 4294967296), .i32Xor, .select,
         .localSet ((base + 5) % 4294967296)]) := by
    intro b; cases b <;>
    · apply codeOk_of_allFlatOk
      repeat (first
        | exact allFlatOk_nil _
        | refine allFlatOk_cons
            ⟨trivial, by simp [instrOk, Nat.mod_lt _ (by decide : 0 < 4294967296)],
              encInstr_le_20 types _ trivial, rfl⟩ ?_)
  have hsetup : CodeOk types (d + 1)
      [.localGet ((base + 7) % 4294967296), .i64Const 0, .i64LtS, .localSet ((base + 1) % 4294967296),
       .localGet ((base + 8) % 4294967296), .i64Const 0, .i64LtS, .localSet ((base + 2) % 4294967296),
       .i64Const 0, .localGet ((base + 7) % 4294967296), .i64Sub, .localGet ((base + 7) % 4294967296),
       .localGet ((base + 1) % 4294967296), .select, .localSet (base % 4294967296),
       .i64Const 0, .localGet ((base + 8) % 4294967296), .i64Sub, .localGet ((base + 8) % 4294967296),
       .localGet ((base + 2) % 4294967296), .select, .localSet ((base + 3) % 4294967296),
       .i64Const 0, .localSet ((base + 5) % 4294967296),
       .i64Const 0, .localSet ((base + 6) % 4294967296),
       .i32Const 64, .localSet ((base + 9) % 4294967296)] := by
    apply codeOk_of_allFlatOk
    repeat (first
      | exact allFlatOk_nil _
      | refine allFlatOk_cons
          ⟨trivial, by simp [instrOk, Nat.mod_lt _ (by decide : 0 < 4294967296)],
            encInstr_le_20 types _ trivial, rfl⟩ ?_)
  have hzero : CodeOk types (d + 1) [.i64Const 0, .localSet ((base + 5) % 4294967296)] := by
    apply codeOk_of_allFlatOk
    repeat (first
      | exact allFlatOk_nil _
      | refine allFlatOk_cons
          ⟨trivial, by simp [instrOk, Nat.mod_lt _ (by decide : 0 < 4294967296)],
            encInstr_le_20 types _ trivial, rfl⟩ ?_)
  have hpre : CodeOk types d
      [.localSet ((base + 8) % 4294967296), .localSet ((base + 7) % 4294967296),
       .localGet ((base + 8) % 4294967296), .i64Eqz] := by
    apply codeOk_of_allFlatOk
    repeat (first
      | exact allFlatOk_nil _
      | refine allFlatOk_cons
          ⟨trivial, by simp [instrOk, Nat.mod_lt _ (by decide : 0 < 4294967296)],
            encInstr_le_20 types _ trivial, rfl⟩ ?_)
  have hpost : CodeOk types d [.localGet ((base + 5) % 4294967296)] := by
    apply codeOk_of_allFlatOk
    refine allFlatOk_cons
      ⟨trivial, by simp [instrOk, Nat.mod_lt _ (by decide : 0 < 4294967296)],
        encInstr_le_20 types _ trivial, rfl⟩ (allFlatOk_nil _)
  have hnz := codeOk_append (codeOk_append hsetup hblk) (hadj isRem)
  have hif := codeOk_ifElse hzero hnz
  refine ⟨codeOk_append (codeOk_append hpre hif) hpost, ?_⟩
  cases isRem <;> simp

set_option maxHeartbeats 800000 in
theorem codeOk_compileBinopCode (types : List (List WTy × List WTy))
    (d base : Nat) (ty : Ty) (op : BinOp) (ca cb : List AuditInstr)
    (ha : CodeOk types d ca) (hb : CodeOk types d cb) :
    CodeOk types d (compileBinopCode base ty op ca cb) ∧
      (compileBinopCode base ty op ca cb).length ≤ ca.length + cb.length + 180 := by
  have hm0 : base % 4294967296 < 4294967296 := Nat.mod_lt _ (by decide)
  have hm3 : (base + 3) % 4294967296 < 4294967296 := Nat.mod_lt _ (by decide)
  have hcl := flatOk_clampI64 types (base % 4294967296) (scalarLoInt ty) (scalarHiInt ty)
  have hwi := flatOk_widenToI64 types ty
  have hna := flatOk_narrowFromI64 types ty
  have hma := flatOk_maskI32 types ty
  have hsm := flatOk_satMul64 types base
  have hdrF := codeOk_divRem64 types d base false
  have hdrT := codeOk_divRem64 types d base true
  have hclC : CodeOk types d (clampI64Instrs (base % 4294967296) (scalarLoInt ty) (scalarHiInt ty)) :=
    codeOk_of_allFlatOk hcl.1
  have hwiC : CodeOk types d (widenToI64 ty) := codeOk_of_allFlatOk hwi.1
  have hnaC : CodeOk types d (narrowFromI64 ty) := codeOk_of_allFlatOk hna.1
  have hmaC : CodeOk types d (maskI32Instrs ty) := codeOk_of_allFlatOk hma.1
  have hsmC : CodeOk types d (compileSatMul64Instrs base) := codeOk_of_allFlatOk hsm.1
  unfold compileBinopCode
  dsimp only
  split <;> (try dsimp only) <;> try split <;> (try dsimp only) <;>
    try split <;> (try dsimp only) <;> try split
  all_goals
    refine ⟨?_, ?_⟩
    · repeat (first
        | exact ha
        | exact hb
        | exact hclC
        | exact hwiC
        | exact hnaC
        | exact hmaC
        | exact hsmC
        | exact hdrF.1
        | exact hdrT.1
        | apply codeOk_append
        | (apply codeOk_of_allFlatOk;
           repeat (first
             | exact allFlatOk_nil _
             | (refine allFlatOk_cons
                 ⟨trivial, by simp [instrOk, hm0, hm3],
                   encInstr_le_20 types _ trivial, rfl⟩ ?_))))
    · try simp only [List.length_append, List.length_cons, List.length_nil]
      have _ := hcl.2; have _ := hwi.2; have _ := hna.2; have _ := hma.2
      have _ := hsm.2; have _ := hdrF.2; have _ := hdrT.2
      omega

theorem codeOk_compileUnopCode (types : List (List WTy × List WTy))
    (d base : Nat) (ty : Ty) (op : UnOp) (ca : List AuditInstr)
    (ha : CodeOk types d ca) :
    CodeOk types d (compileUnopCode base ty op ca) ∧
      (compileUnopCode base ty op ca).length ≤ ca.length + 181 := by
  have hma := flatOk_maskI32 types ty
  have h0_32 : CodeOk types d [.i32Const 0] :=
    codeOk_of_allFlatOk (allFlatOk_cons ⟨trivial, rfl, encInstr_le_20 types _ trivial, rfl⟩ (allFlatOk_nil _))
  have h0_64 : CodeOk types d [.i64Const 0] :=
    codeOk_of_allFlatOk (allFlatOk_cons ⟨trivial, rfl, encInstr_le_20 types _ trivial, rfl⟩ (allFlatOk_nil _))
  unfold compileUnopCode
  split <;> (try dsimp only) <;> try split
  all_goals
    first
    | (have hb := codeOk_compileBinopCode types d base .i64 .sub [.i64Const 0] ca h0_64 ha
       exact ⟨hb.1, by simp only [List.length_singleton] at hb; omega⟩)
    | (have hb := codeOk_compileBinopCode types d base ty .sub [.i32Const 0] ca h0_32 ha
       exact ⟨hb.1, by simp only [List.length_singleton] at hb; omega⟩)
    | (refine ⟨?_, ?_⟩
       · repeat (first
           | exact ha
           | exact codeOk_of_allFlatOk hma.1
           | apply codeOk_append
           | (apply codeOk_of_allFlatOk;
              repeat (first
                | exact allFlatOk_nil _
                | refine allFlatOk_cons
                    ⟨trivial, rfl, encInstr_le_20 types _ trivial, rfl⟩ ?_)))
       · try simp only [List.length_append, List.length_cons, List.length_nil]
         have _ := hma.2; omega)

theorem flatOk_flatMap_range (types : List (List WTy × List WTy)) (n k : Nat)
    (f : Nat → List AuditInstr)
    (hf : ∀ i < n, AllFlatOk types (f i) ∧ (f i).length ≤ k) :
    AllFlatOk types ((List.range n).flatMap f) ∧
      ((List.range n).flatMap f).length ≤ n * k := by
  constructor
  · intro x hx
    rw [List.mem_flatMap] at hx
    obtain ⟨i, hi, hxi⟩ := hx
    rw [List.mem_range] at hi
    exact (hf i hi).1 x hxi
  · induction n with
    | zero => simp
    | succ m ih =>
        rw [List.range_succ, List.flatMap_append, List.flatMap_cons,
          List.flatMap_nil, List.append_nil, List.length_append]
        have h1 := ih (fun i hi => hf i (by omega))
        have h2 := (hf m (by omega)).2
        have hmul : (m + 1) * k = m * k + k := Nat.succ_mul m k
        omega

theorem codeOk_compileLaneCode (types : List (List WTy × List WTy))
    (d base : Nat) (op : LaneOp) (ca cb : List AuditInstr)
    (tyA tyB : Option Ty) (ha : CodeOk types d ca) (hb : CodeOk types d cb) :
    CodeOk types d (compileLaneCode base op ca cb tyA tyB) ∧
      (compileLaneCode base op ca cb tyA tyB).length ≤ ca.length + cb.length + 120 := by
  have hiA := flatOk_idxToI32 types tyA
  have hiB := flatOk_idxToI32 types tyB
  have hiAC : CodeOk types d (idxToI32 tyA) := codeOk_of_allFlatOk hiA.1
  have hiBC : CodeOk types d (idxToI32 tyB) := codeOk_of_allFlatOk hiB.1
  unfold compileLaneCode; dsimp only
  cases op with
  | popcnt8 =>
      have hm4 : (base + 4) % 4294967296 < 4294967296 := Nat.mod_lt _ (by decide)
      have hfm := flatOk_flatMap_range types 16 4
        (fun i => [.localGet ((base + 4) % 4294967296), .v128Extract8u i, .i32Popcnt, .v128Replace8 i])
        (fun i hi => ⟨by
          repeat (first
            | exact allFlatOk_nil _
            | (refine allFlatOk_cons
                ⟨trivial, by simp [instrOk, hi, hm4],
                  encInstr_le_20 types _ trivial, rfl⟩ ?_)), by simp⟩)
      refine ⟨codeOk_append (codeOk_append ha (codeOk_of_allFlatOk (by
        repeat (first
          | exact allFlatOk_nil _
          | (refine allFlatOk_cons
              ⟨trivial, by simp [instrOk, hm4],
                encInstr_le_20 types _ trivial, rfl⟩ ?_))))) (codeOk_of_allFlatOk hfm.1), ?_⟩
      simp only [List.length_append, List.length_cons, List.length_nil]
      have _ := hfm.2; omega
  | shl8 | shr8 | shrS8 | shl16 | shr16 | shrS16 =>
      have hm1 : (base + 1) % 4294967296 < 4294967296 := Nat.mod_lt _ (by decide)
      have hm4 : (base + 4) % 4294967296 < 4294967296 := Nat.mod_lt _ (by decide)
      have hfm : ∀ (n : Nat) (f : Nat → List AuditInstr), n ≤ 16 →
          (∀ i < n, AllFlatOk types (f i) ∧ (f i).length ≤ 7) →
          AllFlatOk types ((List.range n).flatMap f) ∧ ((List.range n).flatMap f).length ≤ 112 := by
        intro n f hn hf
        have h := flatOk_flatMap_range types n 7 f hf
        exact ⟨h.1, Nat.le_trans h.2 (by omega)⟩
      refine ⟨?_, ?_⟩
      · apply codeOk_append
        · apply codeOk_append
          · apply codeOk_append
            · exact codeOk_append ha hb
            · exact hiBC
          · apply codeOk_of_allFlatOk
            repeat (first
              | exact allFlatOk_nil _
              | (refine allFlatOk_cons
                  ⟨trivial, by simp [instrOk, hm1, hm4], encInstr_le_20 types _ trivial, rfl⟩ ?_))
        · apply codeOk_of_allFlatOk
          exact (flatOk_flatMap_range types _ 7 _ (fun i hi => ⟨by
            repeat (first
              | exact allFlatOk_nil _
              | (refine allFlatOk_cons
                  ⟨trivial, by simp [instrOk, hi, hm1, hm4],
                    encInstr_le_20 types _ trivial, rfl⟩ ?_)), by simp⟩)).1
      · simp only [List.length_append, List.length_cons, List.length_nil]
        have hfl_le : ∀ (n : Nat) (f : Nat → List AuditInstr),
            (∀ i < n, (f i).length ≤ 7) → ((List.range n).flatMap f).length ≤ n * 7 := by
          intro n f hf
          induction n with
          | zero => simp
          | succ m ih =>
              rw [List.range_succ, List.flatMap_append, List.flatMap_cons,
                List.flatMap_nil, List.append_nil, List.length_append]
              have h1 := ih (fun i hi => hf i (by omega))
              have h2 := hf m (by omega)
              rw [Nat.succ_mul]; omega
        have _ := hiB.2
        have hfl_n : ∀ {n : Nat} (f : Nat → List AuditInstr),
            (∀ i < n, (f i).length ≤ 7) → ((List.range n).flatMap f).length ≤ n * 7 :=
          fun f hf => hfl_le _ f hf
        apply Nat.le_trans (Nat.add_le_add_left (hfl_n _ (fun _ _ => by simp)) _)
        omega
  | extract8 lane | extract16 lane | insert8 lane | insert16 lane =>
      dsimp only
      split
      all_goals
        refine ⟨?_, ?_⟩
        · repeat (first
            | exact ha
            | exact hb
            | exact hiAC
            | exact hiBC
            | apply codeOk_append
            | (apply codeOk_of_allFlatOk;
               repeat (first
                 | exact allFlatOk_nil _
                 | (refine allFlatOk_cons
                     ⟨trivial, by simp [instrOk, *], encInstr_le_20 types _ trivial, rfl⟩ ?_))))
        · simp only [List.length_append, List.length_cons, List.length_nil]
          have _ := hiA.2; have _ := hiB.2; omega
  | _ =>
      refine ⟨?_, ?_⟩
      · repeat (first
          | exact ha
          | exact hb
          | exact hiAC
          | exact hiBC
          | apply codeOk_append
          | (apply codeOk_of_allFlatOk;
             repeat (first
               | exact allFlatOk_nil _
               | (refine allFlatOk_cons
                   ⟨trivial, by simp [instrOk], encInstr_le_20 types _ trivial, rfl⟩ ?_))))
      · simp only [List.length_append, List.length_cons, List.length_nil]
        have _ := hiA.2; have _ := hiB.2; omega

theorem codeOk_compileLaneOpt (types : List (List WTy × List WTy)) (d : Nat)
    (optI32 : Bool) (base : Nat) (op : LaneOp)
    (ca cb : List AuditInstr) (tyA tyB : Option Ty)
    (ha : CodeOk types d ca) (hb : CodeOk types d cb) :
    CodeOk types d (compileLaneOpt optI32 base op ca cb tyA tyB) ∧
      (compileLaneOpt optI32 base op ca cb tyA tyB).length ≤ ca.length + cb.length + 120 := by
  unfold compileLaneOpt
  cases optI32 with
  | false => exact codeOk_compileLaneCode types d base op ca cb tyA tyB ha hb
  | true =>
      simp only [↓reduceIte]
      cases op with
      | popcnt8 =>
          have hm0 : base % 4294967296 < 4294967296 := Nat.mod_lt _ (by decide)
          have hm4 : (base + 4) % 4294967296 < 4294967296 := Nat.mod_lt _ (by decide)
          have hswar : AllFlatOk types (swarPopcnt64Instrs (base % 4294967296)) ∧
              (swarPopcnt64Instrs (base % 4294967296)).length ≤ 25 := by
            refine ⟨?_, by simp [swarPopcnt64Instrs]⟩
            unfold swarPopcnt64Instrs
            repeat (first
              | exact allFlatOk_nil _
              | (refine allFlatOk_cons
                  ⟨trivial, by simp [instrOk, hm0], encInstr_le_20 types _ trivial, rfl⟩ ?_))
          have hpre : AllFlatOk types
              [.localSet ((base + 4) % 4294967296), .v128Const 0,
               .localGet ((base + 4) % 4294967296), .v128Extract64 0] := by
            repeat (first
              | exact allFlatOk_nil _
              | (refine allFlatOk_cons
                  ⟨trivial, by simp [instrOk, hm4], encInstr_le_20 types _ trivial, rfl⟩ ?_))
          have hmid : AllFlatOk types
              [.v128Replace64 0, .localGet ((base + 4) % 4294967296), .v128Extract64 1] := by
            repeat (first
              | exact allFlatOk_nil _
              | (refine allFlatOk_cons
                  ⟨trivial, by simp [instrOk, hm4], encInstr_le_20 types _ trivial, rfl⟩ ?_))
          have hend : AllFlatOk types [.v128Replace64 1] :=
            allFlatOk_cons ⟨trivial, by simp [instrOk], encInstr_le_20 types _ trivial, rfl⟩ (allFlatOk_nil _)
          refine ⟨codeOk_append (codeOk_append (codeOk_append (codeOk_append
            (codeOk_append ha (codeOk_of_allFlatOk hpre))
            (codeOk_of_allFlatOk hswar.1))
            (codeOk_of_allFlatOk hmid))
            (codeOk_of_allFlatOk hswar.1))
            (codeOk_of_allFlatOk hend), ?_⟩
          simp only [List.length_append, List.length_cons, List.length_nil]
          have _ := hswar.2; omega
      | _ => exact codeOk_compileLaneCode types d base _ ca cb tyA tyB ha hb

private theorem codeOk_shiftNarrowCmpArg (types : List (List WTy × List WTy)) (d : Nat)
    (ty : Ty) (e : CoreExpr) (code : List AuditInstr) (hC : CodeOk types d code) :
    CodeOk types d (shiftNarrowCmpArg ty e code) ∧
    (shiftNarrowCmpArg ty e code).length ≤ code.length + 2 := by
  unfold shiftNarrowCmpArg
  cases e with
  | lit ty' v =>
      dsimp only
      split
      · exact ⟨codeOk_of_allFlatOk (allFlatOk_cons
          ⟨trivial, rfl, encInstr_le_20 types _ trivial, rfl⟩ (allFlatOk_nil _)), by simp⟩
      · refine ⟨codeOk_append hC (codeOk_of_allFlatOk (by
          repeat (first
            | exact allFlatOk_nil _
            | (refine allFlatOk_cons
                ⟨trivial, rfl, encInstr_le_20 types _ trivial, rfl⟩ ?_)))), by simp⟩
  | _ =>
      refine ⟨codeOk_append hC (codeOk_of_allFlatOk (by
        repeat (first
          | exact allFlatOk_nil _
          | (refine allFlatOk_cons
              ⟨trivial, rfl, encInstr_le_20 types _ trivial, rfl⟩ ?_)))), by simp⟩

theorem codeOk_compileBinopOpt (types : List (List WTy × List WTy)) (d : Nat)
    (optI32 : Bool) (scope : Scope) (vb : VarBounds) (base : Nat)
    (ty : Ty) (op : BinOp) (a b : CoreExpr) (codeA codeB : List AuditInstr)
    (hA : CodeOk types d codeA) (hB : CodeOk types d codeB) :
    CodeOk types d (compileBinopOpt optI32 scope vb base ty op a b codeA codeB) ∧
    (compileBinopOpt optI32 scope vb base ty op a b codeA codeB).length ≤
      codeA.length + codeB.length + 180 := by
  have hm1 : (base + 1) % 4294967296 < 4294967296 := Nat.mod_lt _ (by decide)
  have hm2 : (base + 2) % 4294967296 < 4294967296 := Nat.mod_lt _ (by decide)
  have hflat8 : ∀ (tail : List AuditInstr), AllFlatOk types tail → tail.length ≤ 12 →
      CodeOk types d (codeA ++ tail) ∧ (codeA ++ tail).length ≤ codeA.length + codeB.length + 180 :=
    fun tail hf hlen => ⟨codeOk_append hA (codeOk_of_allFlatOk hf), by simp [List.length_append]; omega⟩
  have hflat11 : ∀ (tail : List AuditInstr), AllFlatOk types tail → tail.length ≤ 12 →
      CodeOk types d (codeA ++ codeB ++ tail) ∧ (codeA ++ codeB ++ tail).length ≤ codeA.length + codeB.length + 180 :=
    fun tail hf hlen => ⟨codeOk_append (codeOk_append hA hB) (codeOk_of_allFlatOk hf), by simp [List.length_append]; omega⟩
  unfold compileBinopOpt
  cases optI32 with
  | false =>
      simp only [Bool.not_false, ↓reduceIte]
      exact codeOk_compileBinopCode types d base ty op codeA codeB hA hB
  | true =>
      simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      by_cases h1 : (ty == .i32 && binopFitsI32 scope vb op a b) = true
      · simp only [h1, ↓reduceIte]
        cases op with
        | add | sub | mul =>
            exact hflat11 _ (allFlatOk_cons ⟨trivial, rfl, encInstr_le_20 types _ trivial, rfl⟩ (allFlatOk_nil _)) (by simp)
        | _ => exact codeOk_compileBinopCode types d base ty _ codeA codeB hA hB
      · simp only [h1, Bool.false_eq_true, ↓reduceIte]
        by_cases h2 : (ty == .i32 && (op == .add || op == .sub)) = true
        · simp only [h2, ↓reduceIte]
          cases op with
          | add | sub =>
              cases b with
              | lit tyB cv =>
                  cases tyB with
                  | i32 =>
                      dsimp only
                      by_cases h0 : (Val.toIntOf .i32 (Val.maskToWidth 32 cv) == 0) = true
                      · simp only [h0, ↓reduceIte]; exact ⟨hA, by omega⟩
                      · simp only [h0, Bool.false_eq_true, ↓reduceIte]
                        by_cases hp : 0 < Val.toIntOf .i32 (Val.maskToWidth 32 cv)
                        · simp only [hp, ↓reduceIte]
                          exact hflat8 _ (by repeat (first | exact allFlatOk_nil _ |
                            (refine allFlatOk_cons ⟨trivial, by simp [instrOk, hm1, hm2], encInstr_le_20 types _ trivial, rfl⟩ ?_))) (by simp)
                        · simp only [hp, ↓reduceIte]
                          by_cases hn : i32Lo < Val.toIntOf .i32 (Val.maskToWidth 32 cv)
                          · simp only [hn, ↓reduceIte]
                            exact hflat8 _ (by repeat (first | exact allFlatOk_nil _ |
                              (refine allFlatOk_cons ⟨trivial, by simp [instrOk, hm1, hm2], encInstr_le_20 types _ trivial, rfl⟩ ?_))) (by simp)
                          · simp only [hn, ↓reduceIte]
                            exact codeOk_compileBinopCode types d base ty _ codeA codeB hA hB
                  | _ =>
                      dsimp only
                      cases exprInterval scope vb (.lit _ cv) with
                      | none => exact codeOk_compileBinopCode types d base ty _ codeA codeB hA hB
                      | some iv =>
                          rcases iv with ⟨loB, hiB⟩
                          by_cases hp : 0 ≤ loB
                          · simp only [hp, ↓reduceIte]
                            exact hflat11 _ (by repeat (first | exact allFlatOk_nil _ |
                              (refine allFlatOk_cons ⟨trivial, by simp [instrOk, hm1, hm2], encInstr_le_20 types _ trivial, rfl⟩ ?_))) (by simp)
                          · simp only [hp, ↓reduceIte]
                            by_cases hn : (decide (i32Lo < loB) && decide (hiB ≤ 0)) = true
                            · simp only [hn, ↓reduceIte]
                              exact hflat11 _ (by repeat (first | exact allFlatOk_nil _ |
                                (refine allFlatOk_cons ⟨trivial, by simp [instrOk, hm1, hm2], encInstr_le_20 types _ trivial, rfl⟩ ?_))) (by simp)
                            · simp only [hn, Bool.false_eq_true, ↓reduceIte]
                              exact codeOk_compileBinopCode types d base ty _ codeA codeB hA hB
              | _ =>
                  dsimp only
                  cases exprInterval scope vb _ with
                  | none => exact codeOk_compileBinopCode types d base ty _ codeA codeB hA hB
                  | some iv =>
                      rcases iv with ⟨loB, hiB⟩
                      by_cases hp : 0 ≤ loB
                      · simp only [hp, ↓reduceIte]
                        exact hflat11 _ (by repeat (first | exact allFlatOk_nil _ |
                          (refine allFlatOk_cons ⟨trivial, by simp [instrOk, hm1, hm2], encInstr_le_20 types _ trivial, rfl⟩ ?_))) (by simp)
                      · simp only [hp, ↓reduceIte]
                        by_cases hn : (decide (i32Lo < loB) && decide (hiB ≤ 0)) = true
                        · simp only [hn, ↓reduceIte]
                          exact hflat11 _ (by repeat (first | exact allFlatOk_nil _ |
                            (refine allFlatOk_cons ⟨trivial, by simp [instrOk, hm1, hm2], encInstr_le_20 types _ trivial, rfl⟩ ?_))) (by simp)
                        · simp only [hn, Bool.false_eq_true, ↓reduceIte]
                          exact codeOk_compileBinopCode types d base ty _ codeA codeB hA hB
          | _ => exact codeOk_compileBinopCode types d base ty _ codeA codeB hA hB
        · simp only [h2, Bool.false_eq_true, ↓reduceIte]
          by_cases h3 : (ty.isScalar && decide (ty.scalarWidth < 32) &&
              (op == .eq || op == .ne || op == .lt || op == .gt || op == .le || op == .ge)) = true
          · simp only [h3, ↓reduceIte]
            have hcmp : CodeOk types d [cmp32InstrOf op] := by
              cases op <;> exact codeOk_of_allFlatOk (allFlatOk_cons
                ⟨trivial, rfl, encInstr_le_20 types _ trivial, rfl⟩ (allFlatOk_nil _))
            by_cases h4 : (op == .eq || op == .ne || !ty.isSigned) = true
            · simp only [h4, ↓reduceIte]
              exact ⟨codeOk_append (codeOk_append hA hB) hcmp, by simp [List.length_append]; omega⟩
            · simp only [h4, Bool.false_eq_true, ↓reduceIte]
              have hsA := codeOk_shiftNarrowCmpArg types d ty a codeA hA
              have hsB := codeOk_shiftNarrowCmpArg types d ty b codeB hB
              refine ⟨codeOk_append (codeOk_append hsA.1 hsB.1) hcmp, ?_⟩
              simp only [List.length_append, List.length_singleton]
              have _ := hsA.2; have _ := hsB.2; omega
          · simp only [h3, Bool.false_eq_true, ↓reduceIte]
            exact codeOk_compileBinopCode types d base ty op codeA codeB hA hB

theorem compileCoreExprLayout_props (L : MemoryLayout) (optI32 : Bool) (vb : VarBounds)
    (types : List (List WTy × List WTy)) (scope : Scope) (base : Nat) :
    ∀ (k : Nat) (d : Nat),
      (∀ e : CoreExpr, exprSize2 e ≤ k →
        CodeOk types d (compileCoreExprLayout L optI32 vb scope base e) ∧
        (compileCoreExprLayout L optI32 vb scope base e).length ≤ 200 * exprSize2 e) ∧
      (∀ es : ExprList, exprListSize2 es ≤ k →
        CodeOk types d (compileCoreListLayout L optI32 vb scope base es) ∧
        (compileCoreListLayout L optI32 vb scope base es).length ≤ 200 * exprListSize2 es) ∧
      (∀ es : ExprList, exprListSize2 es ≤ k →
        CodeOk types d (compileCoreDropListLayout L optI32 vb scope base es) ∧
        (compileCoreDropListLayout L optI32 vb scope base es).length ≤ 200 * exprListSize2 es) := by
  intro k d
  induction k with
  | zero =>
      refine ⟨fun e he => by have := exprSize2_pos e; omega,
              fun es hes => by cases es <;> simp [exprListSize2] at hes,
              fun es hes => by cases es <;> simp [exprListSize2] at hes⟩
  | succ k ih =>
      refine ⟨?_, ?_, ?_⟩
      · intro e he
        cases e with
        | lit ty v =>
            simp only [compileCoreExprLayout, exprSize2]
            cases tyToWTy ty <;>
              exact ⟨codeOk_of_allFlatOk (allFlatOk_cons
                ⟨trivial, rfl, encInstr_le_20 types _ trivial, rfl⟩ (allFlatOk_nil _)), by simp⟩
        | var name =>
            simp only [compileCoreExprLayout, exprSize2]
            exact ⟨codeOk_of_allFlatOk (allFlatOk_cons
              ⟨trivial, by simp [instrOk, Nat.mod_lt _ (by decide : 0 < 4294967296)],
                encInstr_le_20 types _ trivial, rfl⟩ (allFlatOk_nil _)), by simp⟩
        | sizeOfE _ | alignOfE _ | offsetOfE _ _ =>
            simp only [compileCoreExprLayout, exprSize2]
            exact ⟨codeOk_of_allFlatOk (allFlatOk_cons
              ⟨trivial, rfl, encInstr_le_20 types _ trivial, rfl⟩ (allFlatOk_nil _)), by simp⟩
        | binop ty op a b =>
            simp only [exprSize2] at he ⊢
            have ha := ih.1 a (by omega)
            have hb := ih.1 b (by omega)
            have hbin := codeOk_compileBinopOpt types d optI32 scope vb base ty op a b _ _ ha.1 hb.1
            exact ⟨hbin.1, by simp only [compileCoreExprLayout]; omega⟩
        | unop ty op a =>
            simp only [exprSize2] at he ⊢
            have ha := ih.1 a (by omega)
            have hun := codeOk_compileUnopCode types d base ty op _ ha.1
            exact ⟨hun.1, by simp only [compileCoreExprLayout]; omega⟩
        | loadE seg idx ty =>
            simp only [exprSize2] at he ⊢
            have hi := ih.1 idx (by omega)
            have hix := flatOk_idxToI32 types (typeOfExpr scope idx)
            have hld := flatOk_loadInstrFor types ty (segBaseOf L seg)
            refine ⟨codeOk_append (codeOk_append hi.1 (codeOk_of_allFlatOk hix.1))
              (codeOk_of_allFlatOk hld.1), ?_⟩
            simp only [compileCoreExprLayout, List.length_append]
            have _ := hix.2; have _ := hld.2; omega
        | laneE op a b =>
            simp only [exprSize2] at he ⊢
            have ha := ih.1 a (by omega)
            have hb := ih.1 b (by omega)
            have hln := codeOk_compileLaneOpt types d optI32 base op _ _
              (typeOfExpr scope a) (typeOfExpr scope b) ha.1 hb.1
            exact ⟨hln.1, by simp only [compileCoreExprLayout]; omega⟩
        | castE ty a =>
            simp only [exprSize2] at he ⊢
            have ha := ih.1 a (by omega)
            have hma := flatOk_maskI32 types ty
            simp only [compileCoreExprLayout]
            split
            · refine ⟨codeOk_append ha.1 (codeOk_of_allFlatOk (by
                repeat (first
                  | exact allFlatOk_nil _
                  | (refine allFlatOk_cons
                      ⟨trivial, rfl, encInstr_le_20 types _ trivial, rfl⟩ ?_)))), ?_⟩
              simp only [List.length_append, List.length_cons, List.length_nil]; omega
            · have hm0 : base % 4294967296 < 4294967296 := Nat.mod_lt _ (by decide)
              have hm1 : (base + 1) % 4294967296 < 4294967296 := Nat.mod_lt _ (by decide)
              cases typeOfExpr scope a with
              | none =>
                  exact ⟨codeOk_of_allFlatOk (allFlatOk_cons
                    ⟨trivial, rfl, encInstr_le_20 types _ trivial, rfl⟩ (allFlatOk_nil _)), by simp; omega⟩
              | some sTy =>
                  cases sTy <;> cases tyToWTy ty
                  all_goals
                    refine ⟨?_, ?_⟩
                    · repeat (first
                        | exact ha.1
                        | exact codeOk_of_allFlatOk hma.1
                        | apply codeOk_append
                        | (apply codeOk_of_allFlatOk;
                           repeat (first
                             | exact allFlatOk_nil _
                             | (refine allFlatOk_cons
                                 ⟨trivial, by simp [instrOk, hm0, hm1],
                                   encInstr_le_20 types _ trivial, rfl⟩ ?_))))
                    · simp only [List.length_append, List.length_cons, List.length_nil]
                      have _ := hma.2; omega
        | enumMk _ tag p =>
            simp only [exprSize2] at he ⊢
            have hp := ih.1 p (by omega)
            refine ⟨codeOk_append hp.1 (codeOk_of_allFlatOk (by
              repeat (first
                | exact allFlatOk_nil _
                | (refine allFlatOk_cons
                    ⟨trivial, rfl, encInstr_le_20 types _ trivial, rfl⟩ ?_)))), ?_⟩
            simp only [compileCoreExprLayout, List.length_append, List.length_cons, List.length_nil]; omega
        | structMk _ fs =>
            simp only [exprSize2] at he ⊢
            have hfs := ih.2.2 fs (by omega)
            refine ⟨codeOk_append hfs.1 (codeOk_of_allFlatOk (allFlatOk_cons
              ⟨trivial, rfl, encInstr_le_20 types _ trivial, rfl⟩ (allFlatOk_nil _))), ?_⟩
            simp only [compileCoreExprLayout, List.length_append, List.length_singleton]; omega
      · intro es hes
        cases es with
        | nil => exact ⟨codeOk_of_allFlatOk (allFlatOk_nil _), by simp [compileCoreListLayout]⟩
        | cons e rest =>
            simp only [exprListSize2] at hes ⊢
            have he := ih.1 e (by omega)
            have hr := ih.2.1 rest (by omega)
            refine ⟨codeOk_append he.1 hr.1, ?_⟩
            simp only [compileCoreListLayout, List.length_append]; omega
      · intro es hes
        cases es with
        | nil => exact ⟨codeOk_of_allFlatOk (allFlatOk_nil _), by simp [compileCoreDropListLayout]⟩
        | cons e rest =>
            simp only [exprListSize2] at hes ⊢
            have he := ih.1 e (by omega)
            have hr := ih.2.2 rest (by omega)
            have hd : CodeOk types d [.drop_] :=
              codeOk_of_allFlatOk (allFlatOk_cons ⟨trivial, rfl, encInstr_le_20 types _ trivial, rfl⟩ (allFlatOk_nil _))
            refine ⟨codeOk_append (codeOk_append he.1 hd) hr.1, ?_⟩
            simp only [compileCoreDropListLayout, List.length_append, List.length_singleton]; omega

theorem compileStmtCoreLayout_props (L : MemoryLayout) (optI32 : Bool)
    (types : List (List WTy × List WTy))
    (fnTab : List (String × Nat)) (scope : Scope) (base : Nat) :
    ∀ (k : Nat),
      (∀ (s : CoreStmt) (vb : VarBounds) (d : Nat) (bd : Option Nat),
        stmtSize2 s ≤ k → (∀ b, bd = some b → b < d) →
        CodeOk types d (compileStmtCoreLayout L optI32 fnTab scope base vb bd s) ∧
        (compileStmtCoreLayout L optI32 fnTab scope base vb bd s).length ≤ 220 * stmtSize2 s) ∧
      (∀ (arms : ArmList) (defS : CoreStmt) (vb : VarBounds) (d : Nat) (bd : Option Nat)
         (is64 : Bool) (scrutLoc : Nat),
        armsSize2 arms + stmtSize2 defS ≤ k → (∀ b, bd = some b → b < d) →
        scrutLoc < 4294967296 →
        CodeOk types d (compileArmsCoreLayout L optI32 fnTab scope base vb bd is64 scrutLoc arms defS) ∧
        (compileArmsCoreLayout L optI32 fnTab scope base vb bd is64 scrutLoc arms defS).length ≤
          220 * (armsSize2 arms + stmtSize2 defS)) := by
  intro k
  induction k with
  | zero =>
      constructor
      · intro s _ _ _ hs _; have := stmtSize2_pos s; omega
      · intro arms defS _ _ _ _ _ hs _ _; have := stmtSize2_pos defS; omega
  | succ k ih =>
      constructor
      · intro s vb d bd hs hbd
        cases s with
        | skip | bakeLut _ _ =>
            simp only [compileStmtCoreLayout]
            exact ⟨codeOk_of_allFlatOk (allFlatOk_nil _), by simp⟩
        | assignComptime _ _ _ | comptimeFor _ _ _ _ =>
            simp only [compileStmtCoreLayout]
            exact ⟨codeOk_of_allFlatOk (allFlatOk_cons
              ⟨trivial, rfl, encInstr_le_20 types _ trivial, rfl⟩ (allFlatOk_nil _)),
              by simp [stmtSize2]; omega⟩
        | seq a b =>
            simp only [stmtSize2] at hs ⊢
            simp only [compileStmtCoreLayout]
            have ha := ih.1 a vb d bd (by omega) hbd
            have hb := ih.1 b (if optI32 then stepBoundsStmt scope vb a else []) d bd (by omega) hbd
            exact ⟨codeOk_append ha.1 hb.1, by simp only [List.length_append]; omega⟩
        | assign name e =>
            simp only [stmtSize2] at hs ⊢
            simp only [compileStmtCoreLayout]
            have he := (compileCoreExprLayout_props L optI32 vb types scope base (exprSize2 e) d).1 e (Nat.le_refl _)
            have hset : CodeOk types d [.localSet (nameIndex (scope.map Prod.fst) name % 4294967296)] :=
              codeOk_of_allFlatOk (allFlatOk_cons
                ⟨trivial, by simp [instrOk, Nat.mod_lt _ (by decide : 0 < 4294967296)],
                  encInstr_le_20 types _ trivial, rfl⟩ (allFlatOk_nil _))
            exact ⟨codeOk_append he.1 hset, by simp only [List.length_append, List.length_singleton]; omega⟩
        | store slice idx ty e =>
            simp only [stmtSize2] at hs ⊢
            have hi := (compileCoreExprLayout_props L optI32 vb types scope base (exprSize2 idx) d).1 idx (Nat.le_refl _)
            have hix := flatOk_idxToI32 types (typeOfExpr scope idx)
            have he := (compileCoreExprLayout_props L optI32 vb types scope base (exprSize2 e) d).1 e (Nat.le_refl _)
            have hst := flatOk_storeInstrFor types ty (segBaseOf L slice.seg)
            have hadd : CodeOk types d [.i32Const (BitVec.ofNat 32 slice.off), .i32Add] :=
              codeOk_of_allFlatOk (allFlatOk_cons ⟨trivial, rfl, encInstr_le_20 types _ trivial, rfl⟩
                (allFlatOk_cons ⟨trivial, rfl, encInstr_le_20 types _ trivial, rfl⟩ (allFlatOk_nil _)))
            simp only [compileStmtCoreLayout]
            by_cases h0 : slice.off == 0
            · simp only [h0, ↓reduceIte]
              refine ⟨codeOk_append (codeOk_append (codeOk_append hi.1 (codeOk_of_allFlatOk hix.1)) he.1)
                (codeOk_of_allFlatOk hst.1), ?_⟩
              simp only [List.length_append]; have _ := hix.2; have _ := hst.2; omega
            · simp only [h0, Bool.false_eq_true, ↓reduceIte]
              refine ⟨codeOk_append (codeOk_append (codeOk_append
                (codeOk_append hi.1 (codeOk_of_allFlatOk hix.1)) hadd) he.1)
                (codeOk_of_allFlatOk hst.1), ?_⟩
              simp only [List.length_append, List.length_cons, List.length_nil]
              have _ := hix.2; have _ := hst.2; omega
        | returnStmt e =>
            simp only [stmtSize2] at hs ⊢
            simp only [compileStmtCoreLayout]
            have he := (compileCoreExprLayout_props L optI32 vb types scope base (exprSize2 e) d).1 e (Nat.le_refl _)
            have hr : CodeOk types d [.return_] :=
              codeOk_of_allFlatOk (allFlatOk_cons ⟨trivial, rfl, encInstr_le_20 types _ trivial, rfl⟩ (allFlatOk_nil _))
            exact ⟨codeOk_append he.1 hr, by simp only [List.length_append, List.length_singleton]; omega⟩
        | callStmt fn args result =>
            simp only [stmtSize2] at hs ⊢
            simp only [compileStmtCoreLayout]
            cases hfn : fnIdxOf fnTab fn with
            | none =>
                exact ⟨codeOk_of_allFlatOk (allFlatOk_cons
                  ⟨trivial, rfl, encInstr_le_20 types _ trivial, rfl⟩ (allFlatOk_nil _)), by simp; omega⟩
            | some idx =>
                have ha := (compileCoreExprLayout_props L optI32 vb types scope base (exprListSize2 args) d).2.1 args (Nat.le_refl _)
                have hcs : CodeOk types d [.call (idx % 4294967296),
                    .localSet (nameIndex (scope.map Prod.fst) result % 4294967296)] :=
                  codeOk_of_allFlatOk (allFlatOk_cons
                    ⟨trivial, by simp [instrOk, Nat.mod_lt _ (by decide : 0 < 4294967296)],
                      encInstr_le_20 types _ trivial, rfl⟩
                    (allFlatOk_cons
                      ⟨trivial, by simp [instrOk, Nat.mod_lt _ (by decide : 0 < 4294967296)],
                        encInstr_le_20 types _ trivial, rfl⟩ (allFlatOk_nil _)))
                exact ⟨codeOk_append ha.1 hcs, by simp only [List.length_append, List.length_cons, List.length_nil]; omega⟩
        | breakStmt =>
            cases hbdEq : bd with
            | none =>
                simp only [compileStmtCoreLayout, stmtSize2]
                exact ⟨codeOk_of_allFlatOk (allFlatOk_cons
                  ⟨trivial, rfl, encInstr_le_20 types _ trivial, rfl⟩ (allFlatOk_nil _)), by simp⟩
            | some b =>
                simp only [compileStmtCoreLayout, stmtSize2]
                exact ⟨codeOk_br (hbd b hbdEq), by simp⟩
        | ifStmt cond t e =>
            simp only [stmtSize2] at hs ⊢
            have hc := (compileCoreExprLayout_props L optI32 vb types scope base (exprSize2 cond) d).1 cond (Nat.le_refl _)
            have hci := flatOk_condToI32Code types base (typeOfExpr scope cond)
            have hbd' : ∀ b, bd.map (· + 1) = some b → b < d + 1 := by
              intro b hb; cases hbe : bd with
              | none => simp [hbe] at hb
              | some b0 => simp [hbe] at hb; subst hb; have := hbd b0 hbe; omega
            have ht := ih.1 t (if optI32 then refineCond scope vb cond else []) (d + 1) (bd.map (· + 1)) (by omega) hbd'
            have he := ih.1 e vb (d + 1) (bd.map (· + 1)) (by omega) hbd'
            have htot := codeOk_append (codeOk_append hc.1 (codeOk_of_allFlatOk hci.1))
              (codeOk_ifElse ht.1 he.1)
            refine ⟨by simpa [compileStmtCoreLayout, List.append_assoc] using htot, ?_⟩
            simp only [compileStmtCoreLayout, List.length_append, List.length_singleton]
            have _ := hci.2; omega
        | whileStmt cond body =>
            simp only [stmtSize2] at hs ⊢
            let vbInv := if optI32 then loopInvFor scope vb cond body else []
            let vbBody := if optI32 then refineCond scope vbInv cond else []
            have hc := (compileCoreExprLayout_props L optI32 vbInv types scope base (exprSize2 cond) (d + 2)).1 cond (Nat.le_refl _)
            have hci := flatOk_condToI32Code types base (typeOfExpr scope cond)
            have hb := ih.1 body vbBody (d + 2) (some 1) (by omega) (by intro b hb; injection hb with h; omega)
            have heqz : CodeOk types (d + 2) [.i32Eqz] :=
              codeOk_of_allFlatOk (allFlatOk_cons ⟨trivial, rfl, encInstr_le_20 types _ trivial, rfl⟩ (allFlatOk_nil _))
            have hbrIf : CodeOk types (d + 2) [.brIf 1] := by
              simpa using codeOk_brIf (types := types) (d := d + 2) (l := 1) (by omega)
            have hbr0 : CodeOk types (d + 2) [.br 0] := by
              simpa using codeOk_br (types := types) (d := d + 2) (l := 0) (by omega)
            have hinner := codeOk_append (codeOk_append (codeOk_append
              (codeOk_append (codeOk_append hc.1 (codeOk_of_allFlatOk hci.1)) heqz) hbrIf) hb.1) hbr0
            have htot := codeOk_block (codeOk_loop hinner)
            refine ⟨by simpa [compileStmtCoreLayout, vbInv, vbBody, List.append_assoc] using htot, ?_⟩
            simp only [compileStmtCoreLayout, List.length_append, List.length_cons, List.length_nil]
            have hc2 := hc.2
            have hb2 := hb.2
            have hci2 := hci.2
            dsimp only [vbInv, vbBody] at hc2 hb2
            omega
        | matchStmt scrut arms defS =>
            simp only [stmtSize2] at hs ⊢
            have he := (compileCoreExprLayout_props L optI32 vb types scope base (exprSize2 scrut) d).1 scrut (Nat.le_refl _)
            have hix := flatOk_idxToI32 types (typeOfExpr scope scrut)
            simp only [compileStmtCoreLayout]
            cases htyS : typeOfExpr scope scrut with
            | none =>
                have hset : CodeOk types d [.localSet ((base + 1) % 4294967296)] :=
                  codeOk_of_allFlatOk (allFlatOk_cons
                    ⟨trivial, by simp [instrOk, Nat.mod_lt _ (by decide : 0 < 4294967296)],
                      encInstr_le_20 types _ trivial, rfl⟩ (allFlatOk_nil _))
                have har := ih.2 arms defS vb d bd false ((base + 1) % 4294967296)
                  (by omega) hbd (Nat.mod_lt _ (by decide))
                refine ⟨by simpa [List.append_assoc, htyS, idxToI32] using
                  codeOk_append (codeOk_append he.1 hset) har.1, ?_⟩
                simp only [htyS, idxToI32, List.length_append, List.length_nil, List.length_singleton]
                omega
            | some tS =>
                cases tS with
                | i64 =>
                    have hset : CodeOk types d [.localSet (base % 4294967296)] :=
                      codeOk_of_allFlatOk (allFlatOk_cons
                        ⟨trivial, by simp [instrOk, Nat.mod_lt _ (by decide : 0 < 4294967296)],
                          encInstr_le_20 types _ trivial, rfl⟩ (allFlatOk_nil _))
                    have har := ih.2 arms defS vb d bd true (base % 4294967296)
                      (by omega) hbd (Nat.mod_lt _ (by decide))
                    refine ⟨by simpa [List.append_assoc] using
                      codeOk_append (codeOk_append he.1 hset) har.1, ?_⟩
                    simp only [List.length_append, List.length_singleton]; omega
                | _ =>
                    have hset : CodeOk types d [.localSet ((base + 1) % 4294967296)] :=
                      codeOk_of_allFlatOk (allFlatOk_cons
                        ⟨trivial, by simp [instrOk, Nat.mod_lt _ (by decide : 0 < 4294967296)],
                          encInstr_le_20 types _ trivial, rfl⟩ (allFlatOk_nil _))
                    have har := ih.2 arms defS vb d bd false ((base + 1) % 4294967296)
                      (by omega) hbd (Nat.mod_lt _ (by decide))
                    have hix' := flatOk_idxToI32 types (typeOfExpr scope scrut)
                    rw [htyS] at hix'
                    refine ⟨by simpa [htyS, List.append_assoc] using
                      codeOk_append (codeOk_append (codeOk_append he.1 (codeOk_of_allFlatOk hix'.1)) hset) har.1, ?_⟩
                    simp only [htyS, List.length_append, List.length_singleton]
                    have _ := hix'.2; omega
        | catchBreak body onBreak =>
            simp only [stmtSize2] at hs ⊢
            have hbd' : ∀ b, bd.map (· + 1) = some b → b < d + 1 := by
              intro b hb; cases hbe : bd with
              | none => simp [hbe] at hb
              | some b0 => simp [hbe] at hb; subst hb; have := hbd b0 hbe; omega
            have hb := ih.1 body vb (d + 2) (some 0) (by omega) (by intro b hb; injection hb with h; omega)
            have hob := ih.1 onBreak [] (d + 1) (bd.map (· + 1)) (by omega) hbd'
            have hbr1 : CodeOk types (d + 2) [.br 1] := by
              simpa using codeOk_br (types := types) (d := d + 2) (l := 1) (by omega)
            have htot := codeOk_block (codeOk_append (codeOk_block (codeOk_append hb.1 hbr1)) hob.1)
            refine ⟨by simpa [compileStmtCoreLayout, List.append_assoc] using htot, ?_⟩
            simp only [compileStmtCoreLayout, List.length_append, List.length_cons, List.length_nil]; omega
      · intro arms defS vb d bd is64 scrutLoc hs hbd hloc
        cases arms with
        | nil =>
            simp only [armsSize2] at hs ⊢
            simp only [compileArmsCoreLayout]
            have hd := ih.1 defS vb d bd (by omega) hbd
            exact ⟨hd.1, by omega⟩
        | cons tag body rest =>
            simp only [armsSize2] at hs ⊢
            have hbd' : ∀ b, bd.map (· + 1) = some b → b < d + 1 := by
              intro b hb; cases hbe : bd with
              | none => simp [hbe] at hb
              | some b0 => simp [hbe] at hb; subst hb; have := hbd b0 hbe; omega
            have hb := ih.1 body vb (d + 1) (bd.map (· + 1)) (by omega) hbd'
            have hr := ih.2 rest defS vb (d + 1) (bd.map (· + 1)) is64 scrutLoc (by omega) hbd' hloc
            have hcmp : CodeOk types d
                (if is64 then [.localGet scrutLoc, .i64Const (BitVec.ofNat 64 tag), .i64Eq]
                 else [.localGet scrutLoc, .i32Const (BitVec.ofNat 32 tag), .i32Eq]) := by
              cases is64 <;>
              · apply codeOk_of_allFlatOk
                repeat (first
                  | exact allFlatOk_nil _
                  | (refine allFlatOk_cons
                      ⟨trivial, by simp [instrOk, hloc], encInstr_le_20 types _ trivial, rfl⟩ ?_))
            have htot := codeOk_append hcmp (codeOk_ifElse hb.1 hr.1)
            refine ⟨by simpa [compileArmsCoreLayout, List.append_assoc] using htot, ?_⟩
            simp only [compileArmsCoreLayout, List.length_append, List.length_cons, List.length_nil]
            cases is64 <;> simp <;> omega

theorem encVec_length_le (l : List (List UInt8)) :
    (encVec l).length ≤ 5 + (l.map List.length).sum := by
  unfold encVec
  rw [List.length_append, List.length_flatten]
  have h1 := encUleb_length_le l.length
  omega

theorem sum_le_sum_aux {α : Type} (f g : α → Nat) :
    ∀ l : List α, (∀ x ∈ l, f x ≤ g x) → (l.map f).sum ≤ (l.map g).sum
  | [], _ => Nat.le_refl 0
  | x :: xs, h => by
      simp only [List.map_cons, List.sum_cons]
      have hx := h x (by simp)
      have hxs := sum_le_sum_aux f g xs (fun y hy => h y (by simp [hy]))
      omega

theorem sum_mul_const {α : Type} (c : Nat) (f : α → Nat) :
    ∀ l : List α, (l.map (fun x => c * f x)).sum = c * (l.map f).sum
  | [] => by simp
  | x :: xs => by
      simp only [List.map_cons, List.sum_cons, sum_mul_const c f xs, Nat.mul_add]

theorem mem_le_sum {α : Type} (f : α → Nat) :
    ∀ (l : List α) (x : α), x ∈ l → f x ≤ (l.map f).sum
  | [], _, hx => by cases hx
  | y :: ys, x, hx => by
      simp only [List.mem_cons, List.map_cons, List.sum_cons] at hx ⊢
      rcases hx with rfl | hx
      · omega
      · have := mem_le_sum f ys x hx; omega

theorem length_le_sum_pos {α : Type} (f : α → Nat) (hpos : ∀ x, 1 ≤ f x) :
    ∀ l : List α, l.length ≤ (l.map f).sum
  | [] => Nat.le_refl 0
  | x :: xs => by
      simp only [List.length_cons, List.map_cons, List.sum_cons]
      have h1 := hpos x
      have h2 := length_le_sum_pos f hpos xs
      omega

theorem encTypes_length_le (ts : List (List WTy × List WTy)) :
    (encTypes ts).length ≤
      5 + (ts.map (fun t => 12 + t.1.length + t.2.length)).sum := by
  have h1 := encVec_length_le (ts.map (fun t =>
    0x60 :: encUleb t.1.length ++ t.1.map valtyByte ++
      encUleb t.2.length ++ t.2.map valtyByte))
  simp only [encTypes, List.map_map, Function.comp_def] at h1 ⊢
  have h2 := sum_le_sum_aux
    (fun t : List WTy × List WTy =>
      (0x60 :: encUleb t.1.length ++ t.1.map valtyByte ++
        encUleb t.2.length ++ t.2.map valtyByte).length)
    (fun t : List WTy × List WTy => 12 + t.1.length + t.2.length) ts
    (fun t _ => by
      simp only [List.length_cons, List.length_append, List.length_map]
      have ha := encUleb_length_le t.1.length
      have hb := encUleb_length_le t.2.length
      omega)
  omega

theorem encFuncs_length_le (idxs : List Nat) :
    (encFuncs idxs).length ≤ 5 + 5 * idxs.length := by
  have h1 := encVec_length_le (idxs.map encUleb)
  have h1' : (encFuncs idxs).length ≤ 5 + (idxs.map (fun i => (encUleb i).length)).sum := by
    simpa [encFuncs, List.map_map, Function.comp_def] using h1
  have h2 := sum_le_sum_aux (fun i => (encUleb i).length) (fun _ => 5) idxs
    (fun i _ => encUleb_length_le i)
  have h3 : (idxs.map (fun _ => 5)).sum = 5 * idxs.length := by
    clear h1 h1' h2
    induction idxs with
    | nil => simp
    | cons _ tl ih =>
        simp only [List.map_cons, List.sum_cons, List.length_cons, ih]
        omega
  omega

theorem encBody_length_le (types : List (List WTy × List WTy))
    (locals : List WTy) (body : List AuditInstr)
    (h20 : ∀ i ∈ body, (encInstr types i).length ≤ 20) :
    (encBody types locals body).length ≤ 11 + 2 * locals.length + 20 * body.length := by
  unfold encBody
  dsimp only
  simp only [List.length_append, List.length_singleton]
  have hu1 := encUleb_length_le
    ((encLocals locals).length + (body.flatMap (encInstr types)).length + 1)
  have hloc : (encLocals locals).length ≤ 5 + 2 * locals.length := by
    unfold encLocals
    rw [List.length_append]
    have hu := encUleb_length_le locals.length
    have hfm : ∀ ls : List WTy, (ls.flatMap (fun t => ([1, valtyByte t] : List UInt8))).length =
        2 * ls.length := by
      intro ls
      induction ls with
      | nil => rfl
      | cons _ tl ih =>
          simp only [List.flatMap_cons, List.length_append, List.length_cons,
            List.length_nil, ih]
          omega
    have hfm' := hfm locals
    omega
  have hbody : (body.flatMap (encInstr types)).length ≤ 20 * body.length := by
    clear hu1 hloc
    induction body with
    | nil => simp
    | cons x xs ih =>
        rw [List.flatMap_cons, List.length_append]
        have hx := h20 x (by simp)
        have hxs := ih (fun y hy => h20 y (by simp [hy]))
        simp only [List.length_cons]
        omega
  omega

theorem zip_map_map_aux {α β γ : Type} (f : α → β) (g : α → γ) :
    ∀ l : List α, (l.map f).zip (l.map g) = l.map (fun x => (f x, g x))
  | [] => rfl
  | x :: xs => by simp [zip_map_map_aux f g xs]

theorem nameIndex_le : ∀ (xs : List String) (x : String), nameIndex xs x ≤ xs.length
  | [], _ => Nat.le_refl _
  | y :: ys, x => by
      simp only [nameIndex, List.length_cons]
      split
      · omega
      · have := nameIndex_le ys x; omega

theorem fnIdxOf_mem : ∀ {tab : List (String × Nat)} {nm : String} {i : Nat},
    fnIdxOf tab nm = some i → (nm, i) ∈ tab
  | [], _, _, h => by cases h
  | (n, k) :: rest, nm, i, h => by
      simp only [fnIdxOf] at h
      split at h
      · rename_i heq
        have hn := beq_iff_eq.mp heq
        injection h with hi; subst hn hi
        exact List.mem_cons_self
      · exact List.mem_cons_of_mem _ (fnIdxOf_mem h)

/-- Export-name well-formedness required for Wasmtime / WebAssembly 1.0 module
    validity: sanitized function export names are pairwise distinct and do not
    collide with the reserved `"memory"` export emitted when `memPages > 0`. -/
def ExportNamesOk (prog : CoreProg) : Prop :=
  (prog.fns.map (fun f => sanitizeExportName f.name)).Nodup ∧
  ∀ f ∈ prog.fns, sanitizeExportName f.name ≠ "memory"

private theorem refsOk_append {nf ng nl : Nat} {hm : Bool} {xs ys : List AuditInstr}
    (hx : ∀ i ∈ xs, instrRefsOk nf ng nl hm i = true)
    (hy : ∀ i ∈ ys, instrRefsOk nf ng nl hm i = true) :
    ∀ i ∈ xs ++ ys, instrRefsOk nf ng nl hm i = true := by
  intro i hi
  rcases List.mem_append.mp hi with h | h
  · exact hx i h
  · exact hy i h

private theorem refsOk_flatMap {α : Type} {nf ng nl : Nat} {hm : Bool}
    {xs : List α} {f : α → List AuditInstr}
    (hf : ∀ x ∈ xs, ∀ i ∈ f x, instrRefsOk nf ng nl hm i = true) :
    ∀ i ∈ xs.flatMap f, instrRefsOk nf ng nl hm i = true := by
  intro i hi
  obtain ⟨x, hx, hix⟩ := List.mem_flatMap.mp hi
  exact hf x hx i hix

private theorem refsOk_scratch {nf ng base : Nat} (hb : base + 10 < 4294967296)
    (k : Nat) (hk : k < 10) :
    ((base + k) % 4294967296) < base + 10 := by
  rw [Nat.mod_eq_of_lt (by omega)]; omega

private theorem refsOk_clampI64 (nf ng base : Nat) (hb : base + 10 < 4294967296)
    (t : Nat) (ht : t < base + 10) (lo hi : Int) :
    ∀ i ∈ clampI64Instrs t lo hi, instrRefsOk nf ng (base + 10) true i = true := by
  have hm : t % 4294967296 < base + 10 := by rw [Nat.mod_eq_of_lt (by omega)]; exact ht
  exact List.all_eq_true.mp (by simp [clampI64Instrs, instrRefsOk, hm])

private theorem refsOk_widen (nf ng nl : Nat) (ty : Ty) :
    ∀ i ∈ widenToI64 ty, instrRefsOk nf ng nl true i = true :=
  List.all_eq_true.mp (by cases ty <;> simp [widenToI64, Ty.isSigned, Ty.scalarWidth, instrRefsOk])

private theorem refsOk_narrow (nf ng nl : Nat) (ty : Ty) :
    ∀ i ∈ narrowFromI64 ty, instrRefsOk nf ng nl true i = true :=
  List.all_eq_true.mp (by cases ty <;> simp [narrowFromI64, Ty.scalarWidth, instrRefsOk])

private theorem refsOk_maskI32 (nf ng nl : Nat) (ty : Ty) :
    ∀ i ∈ maskI32Instrs ty, instrRefsOk nf ng nl true i = true :=
  List.all_eq_true.mp (by cases ty <;> simp [maskI32Instrs, Ty.scalarWidth, instrRefsOk])

private theorem refsOk_idxToI32 (nf ng nl : Nat) (ty : Option Ty) :
    ∀ i ∈ idxToI32 ty, instrRefsOk nf ng nl true i = true :=
  List.all_eq_true.mp (by cases ty with | none => rfl | some t => cases t <;> simp [idxToI32, instrRefsOk])

private theorem refsOk_condToI32 (nf ng base : Nat) (hb : base + 10 < 4294967296) (ty : Option Ty) :
    ∀ i ∈ condToI32Code base ty, instrRefsOk nf ng (base + 10) true i = true := by
  have h4 := refsOk_scratch (nf := nf) (ng := ng) hb 4 (by decide)
  exact List.all_eq_true.mp (by cases ty with | none => rfl | some t => cases t <;> simp [condToI32Code, instrRefsOk, h4])

private theorem refsOk_load (nf ng nl : Nat) (ty : Ty) (segOff : Nat) :
    ∀ i ∈ loadInstrFor ty segOff, instrRefsOk nf ng nl true i = true :=
  List.all_eq_true.mp (by cases ty <;> simp [loadInstrFor, instrRefsOk])

private theorem refsOk_store (nf ng nl : Nat) (ty : Ty) (segOff : Nat) :
    ∀ i ∈ storeInstrFor ty segOff, instrRefsOk nf ng nl true i = true :=
  List.all_eq_true.mp (by cases ty <;> simp [storeInstrFor, instrRefsOk])

private theorem refsOk_satMul64 (nf ng base : Nat) (hb : base + 10 < 4294967296) :
    ∀ i ∈ compileSatMul64Instrs base, instrRefsOk nf ng (base + 10) true i = true := by
  have h0 : base % 4294967296 < base + 10 := by simpa using refsOk_scratch (nf := nf) (ng := ng) hb 0 (by decide)
  have h1 := refsOk_scratch (nf := nf) (ng := ng) hb 1 (by decide)
  have h2 := refsOk_scratch (nf := nf) (ng := ng) hb 2 (by decide)
  have h3 := refsOk_scratch (nf := nf) (ng := ng) hb 3 (by decide)
  have h4 := refsOk_scratch (nf := nf) (ng := ng) hb 4 (by decide)
  have h5 := refsOk_scratch (nf := nf) (ng := ng) hb 5 (by decide)
  have h6 := refsOk_scratch (nf := nf) (ng := ng) hb 6 (by decide)
  have h7 := refsOk_scratch (nf := nf) (ng := ng) hb 7 (by decide)
  have h8 := refsOk_scratch (nf := nf) (ng := ng) hb 8 (by decide)
  have h9 := refsOk_scratch (nf := nf) (ng := ng) hb 9 (by decide)
  exact List.all_eq_true.mp (by simp [compileSatMul64Instrs, instrRefsOk, h0, h1, h2, h3, h4, h5, h6, h7, h8, h9])

private theorem refsOk_divRem64 (nf ng base : Nat) (hb : base + 10 < 4294967296) (isRem : Bool) :
    ∀ i ∈ compileDivRem64Instrs base isRem, instrRefsOk nf ng (base + 10) true i = true := by
  have h0 : base % 4294967296 < base + 10 := by simpa using refsOk_scratch (nf := nf) (ng := ng) hb 0 (by decide)
  have h1 := refsOk_scratch (nf := nf) (ng := ng) hb 1 (by decide)
  have h2 := refsOk_scratch (nf := nf) (ng := ng) hb 2 (by decide)
  have h3 := refsOk_scratch (nf := nf) (ng := ng) hb 3 (by decide)
  have h5 := refsOk_scratch (nf := nf) (ng := ng) hb 5 (by decide)
  have h6 := refsOk_scratch (nf := nf) (ng := ng) hb 6 (by decide)
  have h7 := refsOk_scratch (nf := nf) (ng := ng) hb 7 (by decide)
  have h8 := refsOk_scratch (nf := nf) (ng := ng) hb 8 (by decide)
  have h9 := refsOk_scratch (nf := nf) (ng := ng) hb 9 (by decide)
  exact List.all_eq_true.mp (by cases isRem <;> simp [compileDivRem64Instrs, instrRefsOk, h0, h1, h2, h3, h5, h6, h7, h8, h9])

private theorem refsOk_binop (nf ng base : Nat) (hb : base + 10 < 4294967296)
    (ty : Ty) (op : BinOp) (cA cB : List AuditInstr)
    (hA : ∀ i ∈ cA, instrRefsOk nf ng (base + 10) true i = true)
    (hB : ∀ i ∈ cB, instrRefsOk nf ng (base + 10) true i = true) :
    ∀ i ∈ compileBinopCode base ty op cA cB, instrRefsOk nf ng (base + 10) true i = true := by
  have h0 : base % 4294967296 < base + 10 := by simpa using refsOk_scratch (nf := nf) (ng := ng) hb 0 (by decide)
  have h1 := refsOk_scratch (nf := nf) (ng := ng) hb 1 (by decide)
  have h2 := refsOk_scratch (nf := nf) (ng := ng) hb 2 (by decide)
  have h3 := refsOk_scratch (nf := nf) (ng := ng) hb 3 (by decide)
  have h5 := refsOk_scratch (nf := nf) (ng := ng) hb 5 (by decide)
  have hA' : cA.all (instrRefsOk nf ng (base + 10) true) = true := List.all_eq_true.mpr hA
  have hB' : cB.all (instrRefsOk nf ng (base + 10) true) = true := List.all_eq_true.mpr hB
  have hSM := List.all_eq_true.mpr (refsOk_satMul64 nf ng base hb)
  have hDR0 := List.all_eq_true.mpr (refsOk_divRem64 nf ng base hb false)
  have hDR1 := List.all_eq_true.mpr (refsOk_divRem64 nf ng base hb true)
  have hW : ∀ t, (widenToI64 t).all (instrRefsOk nf ng (base + 10) true) = true :=
    fun t => List.all_eq_true.mpr (refsOk_widen nf ng (base + 10) t)
  have hN : ∀ t, (narrowFromI64 t).all (instrRefsOk nf ng (base + 10) true) = true :=
    fun t => List.all_eq_true.mpr (refsOk_narrow nf ng (base + 10) t)
  have hC : ∀ lo hi, (clampI64Instrs (base % 4294967296) lo hi).all (instrRefsOk nf ng (base + 10) true) = true :=
    fun lo hi => List.all_eq_true.mpr (refsOk_clampI64 nf ng base hb _ h0 lo hi)
  have hC0 : ∀ lo hi, (clampI64Instrs base lo hi).all (instrRefsOk nf ng (base + 10) true) = true :=
    fun lo hi => List.all_eq_true.mpr (refsOk_clampI64 nf ng base hb base (by omega) lo hi)
  have hM : ∀ t, (maskI32Instrs t).all (instrRefsOk nf ng (base + 10) true) = true :=
    fun t => List.all_eq_true.mpr (refsOk_maskI32 nf ng (base + 10) t)
  apply List.all_eq_true.mp
  cases ty <;> cases op <;>
    simp [compileBinopCode, Ty.isScalar, Ty.isSigned, Ty.scalarWidth, Ty.fracBits, tyToWTy,
      instrRefsOk, hA', hB', hSM, hDR0, hDR1, hW, hN, hC, hC0, hM, h0, h1, h2, h3, h5]

private theorem refsOk_unop (nf ng base : Nat) (hb : base + 10 < 4294967296)
    (ty : Ty) (op : UnOp) (cA : List AuditInstr)
    (hA : ∀ i ∈ cA, instrRefsOk nf ng (base + 10) true i = true) :
    ∀ i ∈ compileUnopCode base ty op cA, instrRefsOk nf ng (base + 10) true i = true := by
  have hA' : cA.all (instrRefsOk nf ng (base + 10) true) = true := List.all_eq_true.mpr hA
  have hM : ∀ t, (maskI32Instrs t).all (instrRefsOk nf ng (base + 10) true) = true :=
    fun t => List.all_eq_true.mpr (refsOk_maskI32 nf ng (base + 10) t)
  cases op
  · cases ty <;>
      first
      | (simp only [compileUnopCode, Ty.isScalar, Ty.scalarWidth];
         try simp only [show (8 ≤ 32) = True by decide, show (16 ≤ 32) = True by decide,
           show (32 ≤ 32) = True by decide, decide_true, Bool.and_true, ↓reduceIte];
         exact refsOk_binop nf ng base hb _ .sub _ cA (List.all_eq_true.mp (by simp [instrRefsOk])) hA)
      | exact List.all_eq_true.mp (by simp [compileUnopCode, Ty.isScalar, instrRefsOk])
  · exact List.all_eq_true.mp (by cases ty <;> simp [compileUnopCode, Ty.isScalar, Ty.scalarWidth, instrRefsOk, hA'])
  · exact List.all_eq_true.mp (by cases ty <;> simp [compileUnopCode, Ty.isScalar, Ty.scalarWidth, instrRefsOk, hA', hM])

private theorem refsOk_lane (nf ng base : Nat) (hb : base + 10 < 4294967296)
    (op : LaneOp) (cA cB : List AuditInstr) (tyA tyB : Option Ty)
    (hA : ∀ i ∈ cA, instrRefsOk nf ng (base + 10) true i = true)
    (hB : ∀ i ∈ cB, instrRefsOk nf ng (base + 10) true i = true) :
    ∀ i ∈ compileLaneCode base op cA cB tyA tyB, instrRefsOk nf ng (base + 10) true i = true := by
  have h1 := refsOk_scratch (nf := nf) (ng := ng) hb 1 (by decide)
  have h4 := refsOk_scratch (nf := nf) (ng := ng) hb 4 (by decide)
  have hA' : cA.all (instrRefsOk nf ng (base + 10) true) = true := List.all_eq_true.mpr hA
  have hB' : cB.all (instrRefsOk nf ng (base + 10) true) = true := List.all_eq_true.mpr hB
  have hI : ∀ t, (idxToI32 t).all (instrRefsOk nf ng (base + 10) true) = true :=
    fun t => List.all_eq_true.mpr (refsOk_idxToI32 nf ng (base + 10) t)
  apply List.all_eq_true.mp
  cases op <;>
    (simp only [compileLaneCode]; try split) <;>
    simp [instrRefsOk, hA', hB', hI, h1, h4, List.all_eq_true]

theorem refsOk_laneOpt (nf ng base : Nat) (hb : base + 10 < 4294967296)
    (optI32 : Bool) (op : LaneOp) (cA cB : List AuditInstr) (tA tB : Option Ty)
    (hA : ∀ i ∈ cA, instrRefsOk nf ng (base + 10) true i = true)
    (hB : ∀ i ∈ cB, instrRefsOk nf ng (base + 10) true i = true) :
    ∀ i ∈ compileLaneOpt optI32 base op cA cB tA tB,
      instrRefsOk nf ng (base + 10) true i = true := by
  unfold compileLaneOpt
  cases optI32 with
  | false => exact refsOk_lane nf ng base hb op cA cB tA tB hA hB
  | true =>
      simp only [↓reduceIte]
      cases op with
      | popcnt8 =>
          have h0 : base % 4294967296 < base + 10 := by
            have := refsOk_scratch (nf := nf) (ng := ng) hb 0 (by decide)
            simpa using this
          have h4 := refsOk_scratch (nf := nf) (ng := ng) hb 4 (by decide)
          have hA' : cA.all (instrRefsOk nf ng (base + 10) true) = true := List.all_eq_true.mpr hA
          apply List.all_eq_true.mp
          simp [swarPopcnt64Instrs, instrRefsOk, hA', h0, h4]
      | _ => exact refsOk_lane nf ng base hb _ cA cB tA tB hA hB

private theorem refsOk_shiftNarrowCmpArg (nf ng nLocs : Nat)
    (ty : Ty) (e : CoreExpr) (c : List AuditInstr)
    (hC : ∀ i ∈ c, instrRefsOk nf ng nLocs true i = true) :
    ∀ i ∈ shiftNarrowCmpArg ty e c, instrRefsOk nf ng nLocs true i = true := by
  have hC' : c.all (instrRefsOk nf ng nLocs true) = true := List.all_eq_true.mpr hC
  apply List.all_eq_true.mp
  unfold shiftNarrowCmpArg
  cases e with
  | lit _ _ => dsimp only; split <;> simp [instrRefsOk, hC']
  | _ => simp [instrRefsOk, hC']

theorem refsOk_binopOpt (nf ng base : Nat) (hb : base + 10 < 4294967296)
    (optI32 : Bool) (scope : Scope) (vb : VarBounds) (ty : Ty) (op : BinOp)
    (a b : CoreExpr) (cA cB : List AuditInstr)
    (hA : ∀ i ∈ cA, instrRefsOk nf ng (base + 10) true i = true)
    (hB : ∀ i ∈ cB, instrRefsOk nf ng (base + 10) true i = true) :
    ∀ i ∈ compileBinopOpt optI32 scope vb base ty op a b cA cB,
      instrRefsOk nf ng (base + 10) true i = true := by
  have h1 := refsOk_scratch (nf := nf) (ng := ng) hb 1 (by decide)
  have h2 := refsOk_scratch (nf := nf) (ng := ng) hb 2 (by decide)
  have hA' : cA.all (instrRefsOk nf ng (base + 10) true) = true := List.all_eq_true.mpr hA
  have hB' : cB.all (instrRefsOk nf ng (base + 10) true) = true := List.all_eq_true.mpr hB
  have hFB : ∀ op', (compileBinopCode base ty op' cA cB).all (instrRefsOk nf ng (base + 10) true) = true :=
    fun op' => List.all_eq_true.mpr (refsOk_binop nf ng base hb ty op' cA cB hA hB)
  have hSA' : (shiftNarrowCmpArg ty a cA).all (instrRefsOk nf ng (base + 10) true) = true :=
    List.all_eq_true.mpr (refsOk_shiftNarrowCmpArg nf ng (base + 10) ty a cA hA)
  have hSB' : (shiftNarrowCmpArg ty b cB).all (instrRefsOk nf ng (base + 10) true) = true :=
    List.all_eq_true.mpr (refsOk_shiftNarrowCmpArg nf ng (base + 10) ty b cB hB)
  have hCmp' : (cmp32InstrOf op |> fun x => instrRefsOk nf ng (base + 10) true x) = true := by
    cases op <;> rfl
  apply List.all_eq_true.mp
  unfold compileBinopOpt
  cases optI32 with
  | false => exact hFB op
  | true =>
      simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      by_cases hc1 : (ty == .i32 && binopFitsI32 scope vb op a b) = true
      · simp only [hc1, ↓reduceIte]
        cases op <;> simp [instrRefsOk, hA', hB', hFB]
      · simp only [hc1, Bool.false_eq_true, ↓reduceIte]
        by_cases hc2 : (ty == .i32 && (op == .add || op == .sub)) = true
        · simp only [hc2, ↓reduceIte]
          cases op with
          | add | sub =>
              cases b with
              | lit tyB cv =>
                  cases tyB with
                  | i32 =>
                      dsimp only
                      by_cases h0 : (Val.toIntOf .i32 (Val.maskToWidth 32 cv) == 0) = true
                      · simp only [h0, ↓reduceIte]; exact hA'
                      · simp only [h0, Bool.false_eq_true, ↓reduceIte]
                        by_cases hp : 0 < Val.toIntOf .i32 (Val.maskToWidth 32 cv)
                        · simp only [hp, ↓reduceIte]; simp [instrRefsOk, hA', h1]
                        · simp only [hp, ↓reduceIte]
                          by_cases hn : i32Lo < Val.toIntOf .i32 (Val.maskToWidth 32 cv)
                          · simp only [hn, ↓reduceIte]; simp [instrRefsOk, hA', h1]
                          · simp only [hn, ↓reduceIte]; exact hFB _
                  | _ =>
                      dsimp only
                      cases exprInterval scope vb (.lit _ cv) with
                      | none => exact hFB _
                      | some iv =>
                          rcases iv with ⟨loB, hiB⟩
                          by_cases hp : 0 ≤ loB
                          · simp only [hp, ↓reduceIte]; simp [instrRefsOk, hA', hB', h1, h2]
                          · simp only [hp, ↓reduceIte]
                            by_cases hn : (decide (i32Lo < loB) && decide (hiB ≤ 0)) = true
                            · simp only [hn, ↓reduceIte]; simp [instrRefsOk, hA', hB', h1, h2]
                            · simp only [hn, Bool.false_eq_true, ↓reduceIte]; exact hFB _
              | _ =>
                  dsimp only
                  cases exprInterval scope vb _ with
                  | none => exact hFB _
                  | some iv =>
                      rcases iv with ⟨loB, hiB⟩
                      by_cases hp : 0 ≤ loB
                      · simp only [hp, ↓reduceIte]; simp [instrRefsOk, hA', hB', h1, h2]
                      · simp only [hp, ↓reduceIte]
                        by_cases hn : (decide (i32Lo < loB) && decide (hiB ≤ 0)) = true
                        · simp only [hn, ↓reduceIte]; simp [instrRefsOk, hA', hB', h1, h2]
                        · simp only [hn, Bool.false_eq_true, ↓reduceIte]; exact hFB _
          | _ => exact hFB _
        · simp only [hc2, Bool.false_eq_true, ↓reduceIte]
          by_cases hc3 : (ty.isScalar && decide (ty.scalarWidth < 32) &&
              (op == .eq || op == .ne || op == .lt || op == .gt || op == .le || op == .ge)) = true
          · simp only [hc3, ↓reduceIte]
            by_cases hc4 : (op == .eq || op == .ne || !ty.isSigned) = true
            · simp only [hc4, ↓reduceIte]; simp [hA', hB', hCmp']
            · simp only [hc4, Bool.false_eq_true, ↓reduceIte]; simp [hSA', hSB', hCmp']
          · simp only [hc3, Bool.false_eq_true, ↓reduceIte]; exact hFB op

mutual
theorem compileCoreExprLayout_refsOk (L : MemoryLayout) (optI32 : Bool) (vb : VarBounds)
    (nf ng : Nat) (scope : Scope) (hb : scope.length + 10 < 4294967296) :
    ∀ (e : CoreExpr), ∀ i ∈ compileCoreExprLayout L optI32 vb scope scope.length e,
      instrRefsOk nf ng (scope.length + 10) true i = true
  | .lit ty v =>
      List.all_eq_true.mp (by unfold compileCoreExprLayout; cases tyToWTy ty <;> simp [instrRefsOk])
  | .var name => by
      have hle : nameIndex (scope.map Prod.fst) name ≤ scope.length := by
        simpa using nameIndex_le (scope.map Prod.fst) name
      have hlt : nameIndex (scope.map Prod.fst) name % 4294967296 < scope.length + 10 := by
        rw [Nat.mod_eq_of_lt (by omega)]; omega
      exact List.all_eq_true.mp (by simp [compileCoreExprLayout, instrRefsOk, hlt])
  | .sizeOfE _ | .alignOfE _ | .offsetOfE _ _ =>
      List.all_eq_true.mp (by simp [compileCoreExprLayout, instrRefsOk])
  | .loadE seg idx ty =>
      refsOk_append (refsOk_append (compileCoreExprLayout_refsOk L optI32 vb nf ng scope hb idx)
        (refsOk_idxToI32 nf ng (scope.length + 10) _)) (refsOk_load nf ng (scope.length + 10) ty (segBaseOf L seg))
  | .binop ty op a b =>
      refsOk_binopOpt nf ng scope.length hb optI32 scope vb ty op a b _ _
        (compileCoreExprLayout_refsOk L optI32 vb nf ng scope hb a)
        (compileCoreExprLayout_refsOk L optI32 vb nf ng scope hb b)
  | .unop ty op a =>
      refsOk_unop nf ng scope.length hb ty op _ (compileCoreExprLayout_refsOk L optI32 vb nf ng scope hb a)
  | .laneE op a b =>
      refsOk_laneOpt nf ng scope.length hb optI32 op _ _ _ _
        (compileCoreExprLayout_refsOk L optI32 vb nf ng scope hb a)
        (compileCoreExprLayout_refsOk L optI32 vb nf ng scope hb b)
  | .castE ty a => by
      have h0 : scope.length % 4294967296 < scope.length + 10 := by
        simpa using refsOk_scratch (nf := nf) (ng := ng) hb 0 (by decide)
      have h1 := refsOk_scratch (nf := nf) (ng := ng) hb 1 (by decide)
      have hA' := List.all_eq_true.mpr (compileCoreExprLayout_refsOk L optI32 vb nf ng scope hb a)
      have hM := List.all_eq_true.mpr (refsOk_maskI32 nf ng (scope.length + 10) ty)
      apply List.all_eq_true.mp
      unfold compileCoreExprLayout; dsimp only
      by_cases hv : (ty == .void) = true
      · simp [hv, hA', instrRefsOk]
      · simp only [hv, Bool.false_eq_true, ↓reduceIte]
        cases typeOfExpr scope a with
        | none => simp [hA', instrRefsOk]
        | some st => cases st <;> cases tyToWTy ty <;> simp [hA', hM, instrRefsOk, h0, h1]
  | .enumMk _ _ p =>
      List.all_eq_true.mp (by
        have hP := List.all_eq_true.mpr (compileCoreExprLayout_refsOk L optI32 vb nf ng scope hb p)
        simp [compileCoreExprLayout, hP, instrRefsOk])
  | .structMk _ fs =>
      List.all_eq_true.mp (by
        have hF := List.all_eq_true.mpr (compileCoreDropListLayout_refsOk L optI32 vb nf ng scope hb fs)
        simp [compileCoreExprLayout, hF, instrRefsOk])

theorem compileCoreListLayout_refsOk (L : MemoryLayout) (optI32 : Bool) (vb : VarBounds)
    (nf ng : Nat) (scope : Scope) (hb : scope.length + 10 < 4294967296) :
    ∀ (es : ExprList), ∀ i ∈ compileCoreListLayout L optI32 vb scope scope.length es,
      instrRefsOk nf ng (scope.length + 10) true i = true
  | .nil => fun _ hi => by cases hi
  | .cons e rest =>
      refsOk_append (compileCoreExprLayout_refsOk L optI32 vb nf ng scope hb e)
        (compileCoreListLayout_refsOk L optI32 vb nf ng scope hb rest)

theorem compileCoreDropListLayout_refsOk (L : MemoryLayout) (optI32 : Bool) (vb : VarBounds)
    (nf ng : Nat) (scope : Scope) (hb : scope.length + 10 < 4294967296) :
    ∀ (es : ExprList), ∀ i ∈ compileCoreDropListLayout L optI32 vb scope scope.length es,
      instrRefsOk nf ng (scope.length + 10) true i = true
  | .nil => fun _ hi => by cases hi
  | .cons e rest =>
      refsOk_append
        (refsOk_append (compileCoreExprLayout_refsOk L optI32 vb nf ng scope hb e) (fun _ hi => by simp at hi; subst hi; rfl))
        (compileCoreDropListLayout_refsOk L optI32 vb nf ng scope hb rest)
end

mutual
theorem compileStmtCoreLayout_refsOk (L : MemoryLayout) (optI32 : Bool)
    (nf ng : Nat) (fnTab : List (String × Nat))
    (hfn : ∀ p ∈ fnTab, p.2 < nf) (hnf32 : nf < 4294967296)
    (scope : Scope) (hb : scope.length + 10 < 4294967296) :
    ∀ (vb : VarBounds) (bd : Option Nat) (s : CoreStmt),
      ∀ i ∈ compileStmtCoreLayout L optI32 fnTab scope scope.length vb bd s,
        instrRefsOk nf ng (scope.length + 10) true i = true
  | _, _, .skip => fun _ hi => by simp [compileStmtCoreLayout] at hi
  | _, _, .bakeLut _ _ => fun _ hi => by simp [compileStmtCoreLayout] at hi
  | _, _, .assignComptime _ _ _ => List.all_eq_true.mp (by simp [compileStmtCoreLayout, instrRefsOk])
  | _, _, .comptimeFor _ _ _ _ => List.all_eq_true.mp (by simp [compileStmtCoreLayout, instrRefsOk])
  | vb, bd, .seq a b => by
      simpa [compileStmtCoreLayout] using refsOk_append
        (compileStmtCoreLayout_refsOk L optI32 nf ng fnTab hfn hnf32 scope hb vb bd a)
        (compileStmtCoreLayout_refsOk L optI32 nf ng fnTab hfn hnf32 scope hb
          (if optI32 then stepBoundsStmt scope vb a else []) bd b)
  | vb, _, .assign name e => by
      have hE := List.all_eq_true.mpr (compileCoreExprLayout_refsOk L optI32 vb nf ng scope hb e)
      have hle : nameIndex (scope.map Prod.fst) name ≤ scope.length := by
        simpa using nameIndex_le (scope.map Prod.fst) name
      have hlt : nameIndex (scope.map Prod.fst) name % 4294967296 < scope.length + 10 := by
        rw [Nat.mod_eq_of_lt (by omega)]; omega
      exact List.all_eq_true.mp (by simp [compileStmtCoreLayout, hE, instrRefsOk, hlt])
  | vb, _, .store sl idx ty e => by
      have hI := List.all_eq_true.mpr (compileCoreExprLayout_refsOk L optI32 vb nf ng scope hb idx)
      have hIdx := List.all_eq_true.mpr (refsOk_idxToI32 nf ng (scope.length + 10) (typeOfExpr scope idx))
      have hE := List.all_eq_true.mpr (compileCoreExprLayout_refsOk L optI32 vb nf ng scope hb e)
      have hS := List.all_eq_true.mpr (refsOk_store nf ng (scope.length + 10) ty (segBaseOf L sl.seg))
      apply List.all_eq_true.mp
      unfold compileStmtCoreLayout; dsimp only
      by_cases h0 : (sl.off == 0) = true <;> simp [h0, hI, hIdx, hE, hS, instrRefsOk]
  | vb, bd, .ifStmt cond t e => by
      have hC := List.all_eq_true.mpr (compileCoreExprLayout_refsOk L optI32 vb nf ng scope hb cond)
      have hC2 := List.all_eq_true.mpr (refsOk_condToI32 nf ng scope.length hb (typeOfExpr scope cond))
      have hT := List.all_eq_true.mpr (compileStmtCoreLayout_refsOk L optI32 nf ng fnTab hfn hnf32 scope hb
        (if optI32 then refineCond scope vb cond else []) (bd.map (· + 1)) t)
      have hE := List.all_eq_true.mpr (compileStmtCoreLayout_refsOk L optI32 nf ng fnTab hfn hnf32 scope hb
        vb (bd.map (· + 1)) e)
      exact List.all_eq_true.mp (by simp [compileStmtCoreLayout, hC, hC2, hT, hE, instrRefsOk])
  | vb, _, .whileStmt cond body => by
      let vbInv := if optI32 then loopInvFor scope vb cond body else []
      let vbBody := if optI32 then refineCond scope vbInv cond else []
      have hC := List.all_eq_true.mpr (compileCoreExprLayout_refsOk L optI32 vbInv nf ng scope hb cond)
      have hC2 := List.all_eq_true.mpr (refsOk_condToI32 nf ng scope.length hb (typeOfExpr scope cond))
      have hB := List.all_eq_true.mpr (compileStmtCoreLayout_refsOk L optI32 nf ng fnTab hfn hnf32 scope hb vbBody (some 1) body)
      exact List.all_eq_true.mp (by simp [compileStmtCoreLayout, vbInv, vbBody, hC, hC2, hB, instrRefsOk])
  | _, bd, .breakStmt =>
      List.all_eq_true.mp (by cases bd <;> simp [compileStmtCoreLayout, instrRefsOk])
  | vb, bd, .matchStmt scrut arms defS => by
      have h0 : scope.length % 4294967296 < scope.length + 10 := by
        simpa using refsOk_scratch (nf := nf) (ng := ng) hb 0 (by decide)
      have h1 := refsOk_scratch (nf := nf) (ng := ng) hb 1 (by decide)
      have hS := List.all_eq_true.mpr (compileCoreExprLayout_refsOk L optI32 vb nf ng scope hb scrut)
      have hI := List.all_eq_true.mpr (refsOk_idxToI32 nf ng (scope.length + 10) (typeOfExpr scope scrut))
      have hA64 := List.all_eq_true.mpr (compileArmsCoreLayout_refsOk L optI32 nf ng fnTab hfn hnf32 scope hb vb bd true _ h0 arms defS)
      have hA32 := List.all_eq_true.mpr (compileArmsCoreLayout_refsOk L optI32 nf ng fnTab hfn hnf32 scope hb vb bd false _ h1 arms defS)
      apply List.all_eq_true.mp
      unfold compileStmtCoreLayout; dsimp only
      cases ht : typeOfExpr scope scrut with
      | none => rw [ht] at hI; simp [hS, hI, hA32, instrRefsOk, h1]
      | some t =>
          cases t with
          | i64 => simp [hS, hA64, instrRefsOk, h0]
          | _ => rw [ht] at hI; simp [hS, hI, hA32, instrRefsOk, h1]
  | vb, _, .callStmt fn args result => by
      have hA := List.all_eq_true.mpr (compileCoreListLayout_refsOk L optI32 vb nf ng scope hb args)
      have hle : nameIndex (scope.map Prod.fst) result ≤ scope.length := by
        simpa using nameIndex_le (scope.map Prod.fst) result
      have hlt : nameIndex (scope.map Prod.fst) result % 4294967296 < scope.length + 10 := by
        rw [Nat.mod_eq_of_lt (by omega)]; omega
      apply List.all_eq_true.mp
      unfold compileStmtCoreLayout
      cases hlu : fnIdxOf fnTab fn with
      | none => simp [instrRefsOk]
      | some idx =>
          have hidx := hfn (fn, idx) (fnIdxOf_mem hlu)
          have hmod : idx % 4294967296 < nf := by rw [Nat.mod_eq_of_lt (by omega)]; exact hidx
          simp [hA, instrRefsOk, hmod, hlt]
  | vb, _, .returnStmt e => by
      have hE := List.all_eq_true.mpr (compileCoreExprLayout_refsOk L optI32 vb nf ng scope hb e)
      exact List.all_eq_true.mp (by simp [compileStmtCoreLayout, hE, instrRefsOk])
  | vb, bd, .catchBreak body onBreak => by
      have hB := List.all_eq_true.mpr (compileStmtCoreLayout_refsOk L optI32 nf ng fnTab hfn hnf32 scope hb vb (some 0) body)
      have hOB := List.all_eq_true.mpr (compileStmtCoreLayout_refsOk L optI32 nf ng fnTab hfn hnf32 scope hb [] (bd.map (· + 1)) onBreak)
      exact List.all_eq_true.mp (by simp [compileStmtCoreLayout, hB, hOB, instrRefsOk])
termination_by _ _ s => stmtSize s
decreasing_by all_goals (simp [stmtSize, armsSize]; try omega)

theorem compileArmsCoreLayout_refsOk (L : MemoryLayout) (optI32 : Bool)
    (nf ng : Nat) (fnTab : List (String × Nat))
    (hfn : ∀ p ∈ fnTab, p.2 < nf) (hnf32 : nf < 4294967296)
    (scope : Scope) (hb : scope.length + 10 < 4294967296) :
    ∀ (vb : VarBounds) (bd : Option Nat) (is64 : Bool) (scrutLoc : Nat) (_ : scrutLoc < scope.length + 10)
      (arms : ArmList) (defS : CoreStmt),
      ∀ i ∈ compileArmsCoreLayout L optI32 fnTab scope scope.length vb bd is64 scrutLoc arms defS,
        instrRefsOk nf ng (scope.length + 10) true i = true
  | vb, bd, _, _, _, .nil, defS => by
      simpa [compileArmsCoreLayout] using compileStmtCoreLayout_refsOk L optI32 nf ng fnTab hfn hnf32 scope hb vb bd defS
  | vb, bd, is64, scrutLoc, hscr, .cons tag body rest, defS => by
      have hB := List.all_eq_true.mpr (compileStmtCoreLayout_refsOk L optI32 nf ng fnTab hfn hnf32 scope hb vb (bd.map (· + 1)) body)
      have hR := List.all_eq_true.mpr (compileArmsCoreLayout_refsOk L optI32 nf ng fnTab hfn hnf32 scope hb vb (bd.map (· + 1)) is64 scrutLoc hscr rest defS)
      exact List.all_eq_true.mp (by cases is64 <;> simp [compileArmsCoreLayout, hB, hR, instrRefsOk, hscr])
termination_by _ _ _ _ _ arms defS => armsSize arms + stmtSize defS
decreasing_by all_goals (simp [stmtSize, armsSize]; try omega)
end

theorem elseOkAux_balanced {is : List AuditInstr} (hb : IsBalanced is) :
    ∀ (st : List Bool) (rest : List AuditInstr),
      elseOkAux st (is ++ rest) = elseOkAux st rest := by
  induction hb with
  | nil => intro st rest; rfl
  | flat i h =>
      intro st rest
      cases i <;> first | exact False.elim h | rfl
  | append _ _ iha ihb =>
      intro st rest; rw [List.append_assoc, iha, ihb]
  | block _ ihi =>
      intro st rest
      rw [List.append_assoc, List.append_assoc, List.singleton_append]
      change elseOkAux (false :: st) (_ ++ (.end_ :: rest)) = _
      rw [ihi]; rfl
  | loop _ ihi =>
      intro st rest
      rw [List.append_assoc, List.append_assoc, List.singleton_append]
      change elseOkAux (false :: st) (_ ++ (.end_ :: rest)) = _
      rw [ihi]; rfl
  | ifElse _ _ iht ihe =>
      intro st rest
      simp only [List.append_assoc, List.singleton_append]
      change elseOkAux (true :: st) (_ ++ (.else_ :: (_ ++ (.end_ :: rest)))) = _
      rw [iht]
      change elseOkAux (false :: st) (_ ++ (.end_ :: rest)) = _
      rw [ihe]; rfl

/-- **Theorem (`compileDev_total_layout`)**:
    For EVERY valid `MemoryLayout L` (`L.maxAstNodes ≤ 16_384`, `wasmPagesOf L ≤ 65_536`),
    EVERY optimization mode `optI32 : Bool`, and EVERY bounded `CoreProg`
    (`progSize prog ≤ L.maxAstNodes`) with valid distinct non-`"memory"` ASCII-sanitized
    export names (`ExportNamesOk prog`), `compileDevLayout L optI32 prog` produces a
    `wellFormedAudit` Wasm module that round-trips identically through `decodeAuditWasm`
    and passes `passesBinaryAudit`. -/
theorem compileDev_total_layout (L : MemoryLayout) (hL : L.valid = true) (optI32 : Bool)
    (prog : CoreProg) (hsize : progSize prog ≤ L.maxAstNodes)
    (hexp : ExportNamesOk prog) :
    wellFormedAudit (compileDevLayout L optI32 prog) = true ∧
    decodeAuditWasm (encodeWasm (compileDevLayout L optI32 prog)) = some (compileDevLayout L optI32 prog) ∧
    passesBinaryAudit (encodeWasm (compileDevLayout L optI32 prog)) = true := by
  have hmax : L.maxAstNodes ≤ 16384 := maxAstNodes_le_of_valid L hL
  have hpg_pos : 0 < wasmPagesOf L := wasmPagesOf_pos_of_valid L hL
  have hpg_le : wasmPagesOf L ≤ 65536 := wasmPagesOf_le_65536_of_valid L hL
  have htab_le : L.tableBytes ≤ 268435456 := tableBytes_le_of_valid L hL
  have htab_base_lt : segBaseOf L .table < 4294967296 := segBaseOf_lt_2p32_of_valid L hL .table
  have htab_in_pages : segBaseOf L .table + L.tableBytes ≤ wasmPagesOf L * 65536 :=
    Nat.le_trans (segBaseOf_add_segSizeOf_le L .table) (totalBytes_le_wasmPages L)
  have hterm : ∀ f ∈ prog.fns,
      1 + f.params.length + f.locals.length + f.name.toList.length +
        stmtSize2 f.body ≤ progSize prog :=
    fun f hf => mem_le_sum (fun f : CoreFn =>
      1 + f.params.length + f.locals.length + f.name.toList.length +
        stmtSize2 f.body) prog.fns f hf
  have hfnslen : prog.fns.length ≤ progSize prog :=
    length_le_sum_pos _ (fun f => by omega) prog.fns
  have hexpMap : ((List.range prog.fns.length).map
      (fun i => (sanitizeExportName (prog.fns.getD i default).name, i))).map Prod.fst =
      prog.fns.map (fun f => sanitizeExportName f.name) := by
    apply List.ext_getElem (by simp)
    intro i hi1 hi2
    have hi : i < prog.fns.length := by simpa using hi2
    simp only [List.getElem_map, List.getElem_range, List.getD_eq_getElem?_getD,
      List.getElem?_eq_getElem hi, Option.getD_some]
  have hwf : wellFormedAudit (compileDevLayout L optI32 prog) = true := by
    simp only [wellFormedAudit, Bool.and_eq_true, Bool.or_eq_true, List.all_eq_true,
      decide_eq_true_eq, beq_iff_eq, and_assoc]
    simp only [compileDevLayout, List.length_map, List.length_range]
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
      ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · omega
    · intro t ht
      obtain ⟨f, hf, rfl⟩ := List.mem_map.mp ht
      have h := hterm f hf
      simp only [List.length_map, List.length_singleton]; omega
    · trivial
    · trivial
    · intro i hi; exact List.mem_range.mp hi
    · intro ls hls
      obtain ⟨f, hf, rfl⟩ := List.mem_map.mp hls
      have h := hterm f hf
      simp only [List.length_append, List.length_map, scratchLocalTys,
        List.length_cons, List.length_nil]
      omega
    · omega
    · intro b hb
      obtain ⟨f, hf, rfl⟩ := List.mem_map.mp hb
      have h := hterm f hf
      have hsp := (compileStmtCoreLayout_props L optI32 (compileDevLayout L optI32 prog).types
        ((List.range prog.fns.length).map (fun i => ((prog.fns.getD i default).name, i)))
        (f.params ++ f.locals) (f.params ++ f.locals).length (stmtSize2 f.body)).1
        f.body (if optI32 then initFnBounds f else []) 0 none (Nat.le_refl _) (by intro _ h0; cases h0)
      unfold compileFnBodyLayout; dsimp only
      rw [List.length_append, List.length_singleton]
      have hsp2 := hsp.2; omega
    · exact hpg_le
    · decide
    · omega
    · by_cases h0 : prog.tableBytes.size == 0 <;> simp [h0]
    · intro e he
      obtain ⟨i, hi, rfl⟩ := List.mem_map.mp he
      exact List.mem_range.mp hi
    · intro e he c hc
      obtain ⟨i, hi, rfl⟩ := List.mem_map.mp he
      exact sanitizeExportName_ascii_lt128 _ c hc
    · rw [hexpMap, listNoDup_iff_nodup]; exact hexp.1
    · right; intro e he
      obtain ⟨i, hi, rfl⟩ := List.mem_map.mp he
      have hilt : i < prog.fns.length := List.mem_range.mp hi
      have hgd : prog.fns.getD i default = prog.fns[i] := by
        rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hilt]; rfl
      rw [hgd]
      simp [beq_eq_false_iff_ne, hexp.2 _ (List.getElem_mem hilt)]
    · intro body hb instr hinstr
      obtain ⟨f, hf, rfl⟩ := List.mem_map.mp hb
      have hsp := (compileStmtCoreLayout_props L optI32
        (prog.fns.map (fun f => (f.params.map (fun p => tyToWTy p.2), [tyToWTy f.retTy])))
        ((List.range prog.fns.length).map (fun i => ((prog.fns.getD i default).name, i)))
        (f.params ++ f.locals) (f.params ++ f.locals).length (stmtSize2 f.body)).1
        f.body (if optI32 then initFnBounds f else []) 0 none (Nat.le_refl _) (by intro _ h0; cases h0)
      simp only [compileFnBodyLayout, List.mem_append, List.mem_singleton] at hinstr
      rcases hinstr with hinstr | rfl
      · exact (hsp.1.1 instr hinstr).1
      · cases tyToWTy f.retTy <;> rfl
    · intro body hb
      obtain ⟨f, hf, rfl⟩ := List.mem_map.mp hb
      have hsp := (compileStmtCoreLayout_props L optI32
        (prog.fns.map (fun f => (f.params.map (fun p => tyToWTy p.2), [tyToWTy f.retTy])))
        ((List.range prog.fns.length).map (fun i => ((prog.fns.getD i default).name, i)))
        (f.params ++ f.locals) (f.params ++ f.locals).length (stmtSize2 f.body)).1
        f.body (if optI32 then initFnBounds f else []) 0 none (Nat.le_refl _) (by intro _ h0; cases h0)
      rw [bodyLabelOk_iff]
      simp only [compileFnBodyLayout]
      rw [hsp.1.2.2]
      cases tyToWTy f.retTy <;> rfl
    · intro body hb
      obtain ⟨f, hf, rfl⟩ := List.mem_map.mp hb
      have hsp := (compileStmtCoreLayout_props L optI32
        (prog.fns.map (fun f => (f.params.map (fun p => tyToWTy p.2), [tyToWTy f.retTy])))
        ((List.range prog.fns.length).map (fun i => ((prog.fns.getD i default).name, i)))
        (f.params ++ f.locals) (f.params ++ f.locals).length (stmtSize2 f.body)).1
        f.body (if optI32 then initFnBounds f else []) 0 none (Nat.le_refl _) (by intro _ h0; cases h0)
      unfold bodyElseOk compileFnBodyLayout
      rw [elseOkAux_balanced hsp.1.2.1]
      cases tyToWTy f.retTy <;> rfl
    · intro i hi
      have hilt : i < prog.fns.length := List.mem_range.mp hi
      have hf := List.getElem_mem hilt
      have hbound := hterm (prog.fns[i]) hf
      have hpg_gt : wasmPagesOf L > 0 := hpg_pos
      simp only [List.getElem?_range hilt, List.getElem?_map, List.getElem?_eq_getElem hilt,
        Option.map_some, List.all_eq_true]
      intro instr hinstr
      have hlen_eq : (prog.fns[i].params.map (fun p => tyToWTy p.2)).length +
          (prog.fns[i].locals.map (fun p => tyToWTy p.2) ++ scratchLocalTys).length =
          (prog.fns[i].params ++ prog.fns[i].locals).length + 10 := by
        simp [scratchLocalTys]; omega
      rw [hlen_eq]
      simp only [compileFnBodyLayout, List.mem_append, List.mem_singleton] at hinstr
      rcases hinstr with hinstr | rfl
      · simpa [List.length_nil, hpg_pos] using compileStmtCoreLayout_refsOk L optI32 prog.fns.length 0
          ((List.range prog.fns.length).map (fun j => ((prog.fns.getD j default).name, j)))
          (fun p hp => by obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hp; exact List.mem_range.mp hj)
          (by omega) (prog.fns[i].params ++ prog.fns[i].locals)
          (by simp; omega) (if optI32 then initFnBounds prog.fns[i] else []) none prog.fns[i].body instr hinstr
      · cases tyToWTy prog.fns[i].retTy <;> rfl
    · left; exact hpg_pos
    · intro s hs
      by_cases h0 : prog.tableBytes.size == 0
      · simp [h0] at hs
      · simp only [h0, Bool.false_eq_true, ↓reduceIte, List.mem_singleton] at hs
        subst hs
        refine ⟨htab_base_lt, ?_, ?_⟩
        · rw [paddedTableLayout_length]; exact htab_le
        · rw [paddedTableLayout_length]; exact htab_in_pages
    · have h1 := encTypes_length_le (compileDevLayout L optI32 prog).types
      have h2 : ((compileDevLayout L optI32 prog).types.map
          (fun t => 12 + t.1.length + t.2.length)).sum ≤ 14 * progSize prog := by
        have h2a := sum_le_sum_aux
          (fun f : CoreFn => 12 + (f.params.map (fun p => tyToWTy p.2)).length +
            ([tyToWTy f.retTy]).length)
          (fun f : CoreFn => 14 * (1 + f.params.length + f.locals.length +
            f.name.toList.length + stmtSize2 f.body)) prog.fns (by
          intro f hf
          simp only [List.length_map, List.length_singleton]; omega)
        rw [sum_mul_const] at h2a
        simpa [compileDevLayout, progSize, List.map_map, Function.comp_def] using h2a
      simp only [compileDevLayout] at h1 h2; omega
    · have h1 := encFuncs_length_le (compileDevLayout L optI32 prog).funcTypeIdx
      simp only [compileDevLayout, List.length_range] at h1 ⊢; omega
    · have h1 := encUleb_length_le 0
      simp only [encGlobals, encVec, List.map_nil, List.flatten_nil,
        List.length_append, List.length_nil]; omega
    · have hpg_ne : (wasmPagesOf L == 0) = false := beq_false_of_ne (by omega)
      simp only [encExportsFor, encMemExport, hpg_ne, Bool.false_eq_true, ↓reduceIte,
        List.length_append, List.length_cons, List.length_nil, List.length_map,
        List.length_range, List.length_flatten, List.map_map, Function.comp_def]
      have hu := encUleb_length_le (prog.fns.length + 1)
      have hsum : ((List.range prog.fns.length).map
          (fun i => (encUleb (sanitizeExportName (prog.fns.getD i default).name).toList.length ++
            (sanitizeExportName (prog.fns.getD i default).name).toList.map
              (fun c : Char => UInt8.ofNat c.toNat) ++
            [0x00] ++ encUleb i).length)).sum ≤ 16396 * prog.fns.length := by
        have hle := sum_le_sum_aux
          (fun i => (encUleb (sanitizeExportName (prog.fns.getD i default).name).toList.length ++
            (sanitizeExportName (prog.fns.getD i default).name).toList.map
              (fun c : Char => UInt8.ofNat c.toNat) ++
            [0x00] ++ encUleb i).length)
          (fun _ => 16396) (List.range prog.fns.length) (by
            intro i hi
            rw [List.mem_range] at hi
            have hfmem : prog.fns.getD i default ∈ prog.fns := by
              rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi, Option.getD_some]
              exact List.getElem_mem hi
            have ht := hterm _ hfmem
            have hsan := sanitizeExportName_length_le (prog.fns.getD i default).name
            simp only [List.length_append, List.length_map, List.length_cons, List.length_nil]
            have hu1 := encUleb_length_le (sanitizeExportName (prog.fns.getD i default).name).toList.length
            have hu2 := encUleb_length_le i
            omega)
        have hconst : ((List.range prog.fns.length).map (fun _ => 16396)).sum =
            16396 * prog.fns.length := by
          have h := sum_mul_const 16396 (fun _ => 1) (List.range prog.fns.length)
          have h1s : ((List.range prog.fns.length).map (fun _ => 1)).sum = prog.fns.length := by
            have : ∀ l : List Nat, (l.map (fun _ => 1)).sum = l.length := by
              intro l; induction l with | nil => rfl | cons _ tl ih => simp [ih]; omega
            rw [this, List.length_range]
          simpa [h1s] using h
        omega
      have hlenE : (encUleb (prog.fns.length + 1)).length + 9 +
          (List.map
            (fun x => (encUleb (sanitizeExportName (prog.fns.getD x default).name).toList.length ++
              List.map (fun c : Char => UInt8.ofNat c.toNat)
                (sanitizeExportName (prog.fns.getD x default).name).toList ++
              [0] ++ encUleb x).length) (List.range prog.fns.length)).sum < 2 ^ 32 := by
        omega
      simpa only [List.length_append, List.length_cons, List.length_nil,
        List.length_map] using hlenE
    · have hzip : (compileDevLayout L optI32 prog).funcBodies.zip (compileDevLayout L optI32 prog).funcLocals =
          prog.fns.map (fun f =>
            (compileFnBodyLayout L optI32
              ((List.range prog.fns.length).map (fun i => ((prog.fns.getD i default).name, i))) f,
             f.locals.map (fun p => tyToWTy p.2) ++ scratchLocalTys)) := by
        simp [compileDevLayout, zip_map_map_aux]
      have h1 := encVec_length_le (((compileDevLayout L optI32 prog).funcBodies.zip
        (compileDevLayout L optI32 prog).funcLocals).map (fun p => encBody (compileDevLayout L optI32 prog).types p.2 p.1))
      rw [hzip, List.map_map, List.map_map] at h1
      simp only [Function.comp_def] at h1
      have hsum := sum_le_sum_aux
        (fun f : CoreFn =>
          (encBody (compileDevLayout L optI32 prog).types
            (f.locals.map (fun p => tyToWTy p.2) ++ scratchLocalTys)
            (compileFnBodyLayout L optI32
              ((List.range prog.fns.length).map (fun i => ((prog.fns.getD i default).name, i))) f)).length)
        (fun f : CoreFn => 4600 * (1 + f.params.length + f.locals.length +
          f.name.toList.length + stmtSize2 f.body)) prog.fns (by
        intro f hf
        have hsp := (compileStmtCoreLayout_props L optI32 (compileDevLayout L optI32 prog).types
          ((List.range prog.fns.length).map (fun i => ((prog.fns.getD i default).name, i)))
          (f.params ++ f.locals) (f.params ++ f.locals).length (stmtSize2 f.body)).1
          f.body (if optI32 then initFnBounds f else []) 0 none (Nat.le_refl _) (by intro _ h0; cases h0)
        have h20 : ∀ i ∈ compileFnBodyLayout L optI32
            ((List.range prog.fns.length).map (fun i => ((prog.fns.getD i default).name, i))) f,
            (encInstr (compileDevLayout L optI32 prog).types i).length ≤ 20 := by
          intro i hi
          simp only [compileFnBodyLayout, List.mem_append, List.mem_singleton] at hi
          rcases hi with hi | rfl
          · exact (hsp.1.1 i hi).2
          · cases tyToWTy f.retTy <;> exact encInstr_le_20 _ _ trivial
        have hb := encBody_length_le (compileDevLayout L optI32 prog).types
          (f.locals.map (fun p => tyToWTy p.2) ++ scratchLocalTys)
          (compileFnBodyLayout L optI32
            ((List.range prog.fns.length).map (fun i => ((prog.fns.getD i default).name, i))) f)
          h20
        have hlenB : (compileFnBodyLayout L optI32
            ((List.range prog.fns.length).map (fun i => ((prog.fns.getD i default).name, i))) f).length ≤
            220 * stmtSize2 f.body + 1 := by
          unfold compileFnBodyLayout; dsimp only
          rw [List.length_append, List.length_singleton]
          have hsp2 := hsp.2; omega
        have hsc : scratchLocalTys.length = 10 := rfl
        simp only [List.length_append, List.length_map, hsc] at hb
        have _ := stmtSize2_pos f.body
        omega)
      rw [sum_mul_const] at hsum
      have hcode : (encCode (compileDevLayout L optI32 prog).types (compileDevLayout L optI32 prog).funcLocals
          (compileDevLayout L optI32 prog).funcBodies).length ≤
          5 + (prog.fns.map (fun f =>
            (encBody (compileDevLayout L optI32 prog).types
              (f.locals.map (fun p => tyToWTy p.2) ++ scratchLocalTys)
              (compileFnBodyLayout L optI32
                ((List.range prog.fns.length).map (fun i => ((prog.fns.getD i default).name, i))) f)).length)).sum := by
        simpa [encCode, hzip, List.map_map, Function.comp_def] using h1
      simp only [compileDevLayout, progSize] at hcode hsum hsize
      omega
    · by_cases h0 : prog.tableBytes.size == 0
      · simp only [h0, ↓reduceIte, encData, encVec, List.map_nil, List.flatten_nil,
          List.length_append, List.length_nil]
        have hu := encUleb_length_le 0; omega
      · simp only [h0, Bool.false_eq_true, ↓reduceIte, encData, encVec,
          List.map_cons, List.map_nil, List.flatten_cons, List.flatten_nil,
          List.append_nil, List.length_append, List.length_cons, List.length_nil,
          Nat.zero_add, encSleb5_len, paddedTableLayout_length]
        have hu1 := encUleb_length_le 1
        have hu3 := encUleb_length_le L.tableBytes
        omega
  have hdec := decode_encode_audit (compileDevLayout L optI32 prog) hwf
  exact ⟨hwf, hdec.1, hdec.2⟩

/-- `compileDev` is total and wire-format certified: every bounded `CoreProg`
    (`progSize prog ≤ 1000`) with valid distinct non-`"memory"` sanitized export
    names (`ExportNamesOk prog`) compiles unconditionally to a `wellFormedAudit`
    module that round-trips identically through `decodeAuditWasm` and passes
    `passesBinaryAudit`. -/
theorem compileDev_total (prog : CoreProg) (hsize : progSize prog ≤ 1000)
    (hexp : ExportNamesOk prog) :
    wellFormedAudit (compileDev prog) = true ∧
    decodeAuditWasm (encodeWasm (compileDev prog)) = some (compileDev prog) ∧
    passesBinaryAudit (encodeWasm (compileDev prog)) = true :=
  compileDev_total_layout MemoryLayout.defaultMicro defaultMicro_valid false prog
    (Nat.le_trans hsize (by decide)) hexp

end WrelaSpec
