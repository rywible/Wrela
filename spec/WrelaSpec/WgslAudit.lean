/-
  WrelaSpec.WgslAudit — Phase 20: Certified Pure-Integer WebGPU (`AuditWGSL`).

  Defines the pure-integer WGSL IR (`WgslTy`, `WgslBuiltin`, `WgslBinding`,
  `WgslExpr`, `WgslStmt`, `WgslFn`, `WgslShader`), the non-vacuous zero-float
  audit gate (`wgslZeroFloatAudit`), deterministic `(lo: u32, hi: u32)` 64-bit
  emulation (`U64Pair`), `vec4<u32>` 128-bit SIMD lowering (`Vec4U` +
  `dot4I8Packed` bit-exact `u32` fallback), flat-memory WGSL execution
  (`evalWgslExpr`, `evalWgslStmt`, `evalWgslStep`), arbitrary workgroup
  schedule permutation invariance (`wgsl_order_independent`), and `DefectM`
  workgroup/subgroup ballot soundness (`wgsl_defect_ballot_sound`).

  TCB hygiene: 100% pure total Lean 4; zero `sorry`, `admit`, `axiom`,
  `native_decide`, `Float`, `partial`, `unsafe`, `opaque`, `extern`.
-/
import WrelaSpec.DefectCore
import WrelaSpec.CompileProd

namespace WrelaSpec

/-! ## 1. WGSL Pure-Integer Types, Builtins, and 6-Segment Binding ABI -/

/-- WGSL scalar, vector, and 64-bit emulated types. Includes explicit float
    variants (`f16`, `f32`, `f64`) so `wgslZeroFloatAudit` non-vacuously
    rejects floating-point contamination. -/
inductive WgslTy where
  | u32
  | i32
  | bool
  | vec4u
  | u64Pair
  | void
  | f16
  | f32
  | f64
  deriving DecidableEq, Repr, Inhabited

/-- Pure-integer audit predicate on `WgslTy`: rejects `f16`, `f32`, `f64`. -/
def wgslTyZeroFloat : WgslTy → Bool
  | .f16 | .f32 | .f64 => false
  | _ => true

/-- Lowering from `.Wrela` `Ty` to pure-integer `WgslTy`. -/
def tyToWgslTy : Ty → WgslTy
  | .i64 => .u64Pair
  | .v128 => .vec4u
  | .void => .void
  | .u8 | .u16 => .u32
  | _ => .i32

theorem tyToWgslTy_zeroFloat (ty : Ty) : wgslTyZeroFloat (tyToWgslTy ty) = true := by
  cases ty <;> rfl

/-- WGSL builtins (audited integer/sync/atomic builtins plus explicit forbidden
    float builtins so `wgslZeroFloatAudit` non-vacuously rejects them). -/
inductive WgslBuiltin where
  | countOneBits
  | countLeadingZeros
  | dot4I8Packed
  | workgroupBarrier
  | subgroupAny
  | atomicAdd
  | atomicXor
  | atomicOr
  | sinF32
  | cosF32
  | sqrtF32
  | fmaF32
  deriving DecidableEq, Repr, Inhabited

/-- Audited builtin gate: permits only deterministic integer, sync, and atomic
    WGSL builtins; rejects all float transcendental/FMA builtins. -/
def wgslBuiltinAudited : WgslBuiltin → Bool
  | .countOneBits | .countLeadingZeros | .dot4I8Packed
  | .workgroupBarrier | .subgroupAny
  | .atomicAdd | .atomicXor | .atomicOr => true
  | .sinF32 | .cosF32 | .sqrtF32 | .fmaF32 => false

/-- Storage buffer access mode in WGSL `@group(0) @binding(i) var<storage, ...>`. -/
inductive WgslAccess where
  | read
  | readWrite
  deriving DecidableEq, Repr, Inhabited

/-- Storage buffer binding descriptor matching one `.Wrela` segment. -/
structure WgslBinding where
  group : Nat
  binding : Nat
  seg : Segment
  access : WgslAccess
  byteSize : Nat
  deriving DecidableEq, Repr, Inhabited

/-- Canonical 6-segment `@group(0)` storage buffer bindings for `MemoryLayout L`
    (`6 ≤ 8`, within WebGPU default `maxStorageBuffersPerShaderStage`). -/
def canonicalWgslBindings (L : MemoryLayout) : List WgslBinding :=
  [ { group := 0, binding := 0, seg := .state,   access := .readWrite, byteSize := L.stateBytes }
  , { group := 0, binding := 1, seg := .input,   access := .read,      byteSize := L.inputBytes }
  , { group := 0, binding := 2, seg := .table,   access := .read,      byteSize := L.tableBytes }
  , { group := 0, binding := 3, seg := .output,  access := .readWrite, byteSize := L.outputBytes }
  , { group := 0, binding := 4, seg := .evalSeg, access := .readWrite, byteSize := L.evalBytes }
  , { group := 0, binding := 5, seg := .scratch, access := .readWrite, byteSize := L.scratchBytes } ]

/-- Verify that a shader's storage buffer bindings match the 6-segment
    `@group(0)` ABI and stay within WebGPU's `≤ 8` limit. -/
def wgslBindingsValid (L : MemoryLayout) (bs : List WgslBinding) : Bool :=
  decide (bs.length ≤ 8) && (bs == canonicalWgslBindings L)

/-! ## 2. Deterministic `(lo: u32, hi: u32)` 64-Bit Emulation (`U64Pair`) -/

/-- Deterministic 64-bit unsigned integer represented as `(lo: u32, hi: u32)`
    for WGSL shaders (which have no native `u64`/`i64` type). -/
structure U64Pair where
  lo : BitVec 32
  hi : BitVec 32
  deriving DecidableEq, Repr, Inhabited

def u64ToPair (x : BitVec 64) : U64Pair :=
  { lo := BitVec.ofNat 32 (x.toNat % 4294967296)
    hi := BitVec.ofNat 32 (x.toNat / 4294967296) }

def pairToU64 (p : U64Pair) : BitVec 64 :=
  BitVec.ofNat 64 (p.lo.toNat + p.hi.toNat * 4294967296)

theorem pairToU64_u64ToPair (x : BitVec 64) : pairToU64 (u64ToPair x) = x := by
  apply BitVec.eq_of_toNat_eq
  have hx : x.toNat < 2 ^ 64 := x.isLt
  have hlo : x.toNat % 4294967296 < 4294967296 := Nat.mod_lt _ (by decide)
  have hhi : x.toNat / 4294967296 < 4294967296 := by omega
  simp only [pairToU64, u64ToPair, BitVec.toNat_ofNat]
  rw [Nat.mod_eq_of_lt hlo, Nat.mod_eq_of_lt hhi]
  have heq : x.toNat % 4294967296 + (x.toNat / 4294967296) * 4294967296 = x.toNat := by omega
  rw [heq, Nat.mod_eq_of_lt hx]

theorem u64ToPair_pairToU64 (p : U64Pair) : u64ToPair (pairToU64 p) = p := by
  cases p with
  | mk lo hi =>
      have hlo : lo.toNat < 4294967296 := lo.isLt
      have hhi : hi.toNat < 4294967296 := hi.isLt
      have htot : lo.toNat + hi.toNat * 4294967296 < 2 ^ 64 := by omega
      simp only [u64ToPair, pairToU64, BitVec.toNat_ofNat]
      rw [Nat.mod_eq_of_lt htot]
      have h1 : (lo.toNat + hi.toNat * 4294967296) % 4294967296 = lo.toNat := by omega
      have h2 : (lo.toNat + hi.toNat * 4294967296) / 4294967296 = hi.toNat := by omega
      rw [h1, h2]
      congr 1
      · exact BitVec.eq_of_toNat_eq (by simp)
      · exact BitVec.eq_of_toNat_eq (by simp)

/-- Pure `u32` 64-bit addition: `lo = a.lo + b.lo`, `carry = (lo < a.lo) ? 1 : 0`,
    `hi = a.hi + b.hi + carry`. -/
def u64PairAdd (a b : U64Pair) : U64Pair :=
  let lo := a.lo + b.lo
  let carry : BitVec 32 := if lo.toNat < a.lo.toNat then 1#32 else 0#32
  { lo := lo, hi := a.hi + b.hi + carry }

theorem u64PairAdd_exact (a b : BitVec 64) :
    pairToU64 (u64PairAdd (u64ToPair a) (u64ToPair b)) = a + b := by
  apply BitVec.eq_of_toNat_eq
  have ha : a.toNat < 2 ^ 64 := a.isLt
  have hb : b.toNat < 2 ^ 64 := b.isLt
  simp only [pairToU64, u64PairAdd, u64ToPair, BitVec.toNat_add, BitVec.toNat_ofNat]
  have halo : a.toNat % 4294967296 < 4294967296 := Nat.mod_lt _ (by decide)
  have hblo : b.toNat % 4294967296 < 4294967296 := Nat.mod_lt _ (by decide)
  have hahi : a.toNat / 4294967296 < 4294967296 := by omega
  have hbhi : b.toNat / 4294967296 < 4294967296 := by omega
  rw [Nat.mod_eq_of_lt halo, Nat.mod_eq_of_lt hblo, Nat.mod_eq_of_lt hahi, Nat.mod_eq_of_lt hbhi]
  split <;> simp only [BitVec.toNat_ofNat] <;> omega

/-- Pure `u32` 64-bit subtraction with borrow. -/
def u64PairSub (a b : U64Pair) : U64Pair :=
  let lo := a.lo - b.lo
  let borrow : BitVec 32 := if a.lo.toNat < b.lo.toNat then 1#32 else 0#32
  { lo := lo, hi := a.hi - b.hi - borrow }

theorem u64PairSub_exact (a b : BitVec 64) :
    pairToU64 (u64PairSub (u64ToPair a) (u64ToPair b)) = a - b := by
  apply BitVec.eq_of_toNat_eq
  have ha : a.toNat < 2 ^ 64 := a.isLt
  have hb : b.toNat < 2 ^ 64 := b.isLt
  simp only [pairToU64, u64PairSub, u64ToPair, BitVec.toNat_sub, BitVec.toNat_ofNat]
  have halo : a.toNat % 4294967296 < 4294967296 := Nat.mod_lt _ (by decide)
  have hblo : b.toNat % 4294967296 < 4294967296 := Nat.mod_lt _ (by decide)
  have hahi : a.toNat / 4294967296 < 4294967296 := by omega
  have hbhi : b.toNat / 4294967296 < 4294967296 := by omega
  rw [Nat.mod_eq_of_lt halo, Nat.mod_eq_of_lt hblo, Nat.mod_eq_of_lt hahi, Nat.mod_eq_of_lt hbhi]
  split <;> simp only [BitVec.toNat_ofNat] <;> omega

/-- Pure `u32` 64-bit bitwise XOR. -/
def u64PairXor (a b : U64Pair) : U64Pair :=
  { lo := a.lo ^^^ b.lo, hi := a.hi ^^^ b.hi }

private theorem testBit_add_mul_two_pow (lo hi k j : Nat) (hlo : lo < 2 ^ k) :
    (lo + hi * 2 ^ k).testBit j = if j < k then lo.testBit j else hi.testBit (j - k) := by
  have hpos : 0 < 2 ^ k := Nat.two_pow_pos k
  have hdiv : (lo + hi * 2 ^ k) / 2 ^ k = hi := by
    rw [Nat.add_mul_div_right _ _ hpos, Nat.div_eq_of_lt hlo, Nat.zero_add]
  have hmod : (lo + hi * 2 ^ k) % 2 ^ k = lo := by
    rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hlo]
  by_cases hlt : j < k
  · simp only [hlt, ↓reduceIte]
    have hm := Nat.testBit_mod_two_pow (lo + hi * 2 ^ k) k j
    rw [hmod] at hm
    simpa [hlt] using hm.symm
  · simp only [hlt, ↓reduceIte]
    have hd := Nat.testBit_div_two_pow (x := lo + hi * 2 ^ k) (n := k) (i := j - k)
    rw [hdiv, show j - k + k = j from by omega] at hd
    exact hd.symm

theorem u64PairXor_exact (a b : BitVec 64) :
    pairToU64 (u64PairXor (u64ToPair a) (u64ToPair b)) = a ^^^ b := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  have hlo32 : ∀ (x : BitVec 64) (j : Nat), j < 32 → (u64ToPair x).lo.getLsbD j = x.getLsbD j := by
    intro x j hj
    have hlt : x.toNat % 4294967296 < 4294967296 := Nat.mod_lt _ (by decide)
    simp only [u64ToPair, BitVec.getLsbD, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt]
    rw [show (4294967296 : Nat) = 2 ^ 32 from rfl, Nat.testBit_mod_two_pow]
    simp [hj]
  have hhi32 : ∀ (x : BitVec 64) (j : Nat), j < 32 → (u64ToPair x).hi.getLsbD j = x.getLsbD (j + 32) := by
    intro x j hj
    have hlt : x.toNat / 4294967296 < 4294967296 := by have := x.isLt; omega
    simp only [u64ToPair, BitVec.getLsbD, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt]
    rw [show (4294967296 : Nat) = 2 ^ 32 from rfl, Nat.testBit_div_two_pow, Nat.add_comm]
  have hpair : ∀ (p : U64Pair) (j : Nat), j < 64 →
      (pairToU64 p).getLsbD j = if j < 32 then p.lo.getLsbD j else p.hi.getLsbD (j - 32) := by
    intro p j hj
    have hlt : p.lo.toNat + p.hi.toNat * 4294967296 < 2 ^ 64 := by
      have := p.lo.isLt; have := p.hi.isLt; omega
    simp only [pairToU64, BitVec.getLsbD, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt,
      show (4294967296 : Nat) = 2 ^ 32 from rfl]
    exact testBit_add_mul_two_pow p.lo.toNat p.hi.toNat 32 j p.lo.isLt
  rw [hpair _ i hi]
  simp only [u64PairXor, BitVec.getLsbD_xor]
  by_cases hlt : i < 32
  · simp only [hlt, ↓reduceIte, hlo32 a i hlt, hlo32 b i hlt]
  · have hsub : i - 32 < 32 := by omega
    have hadd : i - 32 + 32 = i := by omega
    simp only [hlt, ↓reduceIte, hhi32 a (i - 32) hsub, hhi32 b (i - 32) hsub, hadd]

/-- 16×16-split exact `u32 × u32 → U64Pair` full 64-bit product using strictly
    `u32` arithmetic (used in WGSL for FNV-1a64, SplitMix64, PCG64). -/
def mul32ToU64Pair (x y : BitVec 32) : U64Pair :=
  let x0 : BitVec 32 := BitVec.ofNat 32 (x.toNat % 65536)
  let x1 : BitVec 32 := BitVec.ofNat 32 (x.toNat / 65536)
  let y0 : BitVec 32 := BitVec.ofNat 32 (y.toNat % 65536)
  let y1 : BitVec 32 := BitVec.ofNat 32 (y.toNat / 65536)
  let p00 := x0 * y0
  let p01 := x0 * y1
  let p10 := x1 * y0
  let p11 := x1 * y1
  let mid1 := BitVec.ofNat 32 (p00.toNat / 65536) + BitVec.ofNat 32 (p01.toNat % 65536) +
              BitVec.ofNat 32 (p10.toNat % 65536)
  let lo := BitVec.ofNat 32 (p00.toNat % 65536 + (mid1.toNat % 65536) * 65536)
  let hi := p11 + BitVec.ofNat 32 (p01.toNat / 65536) + BitVec.ofNat 32 (p10.toNat / 65536) +
            BitVec.ofNat 32 (mid1.toNat / 65536)
  { lo := lo, hi := hi }

/-- Exact 64-bit wrapping multiply `(a * b) mod 2^64` on `U64Pair` using only `u32` ops. -/
def u64PairMul (a b : U64Pair) : U64Pair :=
  let p := mul32ToU64Pair a.lo b.lo
  { lo := p.lo, hi := p.hi + a.lo * b.hi + a.hi * b.lo }

private theorem nat_mul_lt_of_le_65535 {a b : Nat} (ha : a < 65536) (hb : b < 65536) :
    a * b < 4294967296 :=
  Nat.lt_of_le_of_lt (Nat.mul_le_mul (Nat.le_sub_one_of_lt ha) (Nat.le_sub_one_of_lt hb)) (by decide)

private theorem nat_div_65536_le_65535 {a b : Nat} (ha : a < 65536) (hb : b < 65536) :
    a * b / 65536 < 65536 := by
  have h := nat_mul_lt_of_le_65535 ha hb; omega

private theorem mul32_poly_id (x0 x1 y0 y1 : Nat) :
    (x0 + x1 * 65536) * (y0 + y1 * 65536) =
      x0 * y0 + (x0 * y1 + x1 * y0) * 65536 + x1 * y1 * 4294967296 := by
  have h1 : (x0 + x1 * 65536) * (y0 + y1 * 65536) =
      x0 * y0 + x0 * (y1 * 65536) + (x1 * 65536) * y0 + (x1 * 65536) * (y1 * 65536) := by
    rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]; omega
  rw [h1]
  have h2 : x0 * (y1 * 65536) = (x0 * y1) * 65536 := (Nat.mul_assoc ..).symm
  have h3 : (x1 * 65536) * y0 = (x1 * y0) * 65536 := by
    rw [Nat.mul_assoc, Nat.mul_comm 65536 y0, ← Nat.mul_assoc]
  have h4 : (x1 * 65536) * (y1 * 65536) = x1 * y1 * 4294967296 := by
    calc (x1 * 65536) * (y1 * 65536)
        = x1 * (65536 * y1) * 65536 := by rw [Nat.mul_assoc, Nat.mul_assoc, ← Nat.mul_assoc 65536 y1 65536]
      _ = x1 * (y1 * 65536) * 65536 := by rw [Nat.mul_comm 65536 y1]
      _ = (x1 * y1) * (65536 * 65536) := by rw [Nat.mul_assoc, Nat.mul_assoc, ← Nat.mul_assoc x1 y1]
      _ = x1 * y1 * 4294967296 := rfl
  rw [h2, h3, h4, Nat.add_mul]
  omega

theorem mul32ToU64Pair_exact (x y : BitVec 32) :
    (pairToU64 (mul32ToU64Pair x y)).toNat = x.toNat * y.toNat := by
  have hx : x.toNat < 4294967296 := x.isLt
  have hy : y.toNat < 4294967296 := y.isLt
  have hx0 : x.toNat % 65536 < 65536 := Nat.mod_lt _ (by decide)
  have hy0 : y.toNat % 65536 < 65536 := Nat.mod_lt _ (by decide)
  have hx1 : x.toNat / 65536 < 65536 := by omega
  have hy1 : y.toNat / 65536 < 65536 := by omega
  have hp00 := nat_mul_lt_of_le_65535 hx0 hy0
  have hp01 := nat_mul_lt_of_le_65535 hx0 hy1
  have hp10 := nat_mul_lt_of_le_65535 hx1 hy0
  have hp11 := nat_mul_lt_of_le_65535 hx1 hy1
  have hprod_lt : x.toNat * y.toNat < 2 ^ 64 :=
    Nat.lt_of_le_of_lt (Nat.mul_le_mul (Nat.le_sub_one_of_lt hx) (Nat.le_sub_one_of_lt hy)) (by decide)
  have hxy : x.toNat * y.toNat =
      (x.toNat % 65536 + (x.toNat / 65536) * 65536) *
      (y.toNat % 65536 + (y.toNat / 65536) * 65536) := by
    have h1 : x.toNat = x.toNat % 65536 + (x.toNat / 65536) * 65536 := by omega
    have h2 : y.toNat = y.toNat % 65536 + (y.toNat / 65536) * 65536 := by omega
    conv => lhs; rw [h1, h2]
  simp only [pairToU64, mul32ToU64Pair, BitVec.toNat_mul, BitVec.toNat_add, BitVec.toNat_ofNat]
  rw [Nat.mod_eq_of_lt (Nat.lt_trans hx0 (by decide)),
      Nat.mod_eq_of_lt (Nat.lt_trans hx1 (by decide)),
      Nat.mod_eq_of_lt (Nat.lt_trans hy0 (by decide)),
      Nat.mod_eq_of_lt (Nat.lt_trans hy1 (by decide)),
      Nat.mod_eq_of_lt hp00, Nat.mod_eq_of_lt hp01, Nat.mod_eq_of_lt hp10, Nat.mod_eq_of_lt hp11]
  have hd00 := nat_div_65536_le_65535 hx0 hy0
  have hd01 := nat_div_65536_le_65535 hx0 hy1
  have hd10 := nat_div_65536_le_65535 hx1 hy0
  have hmod1 : (x.toNat % 65536 * (y.toNat % 65536) / 65536) % 4294967296 =
      x.toNat % 65536 * (y.toNat % 65536) / 65536 := Nat.mod_eq_of_lt (by omega)
  have hmod2 : (x.toNat % 65536 * (y.toNat / 65536) % 65536) % 4294967296 =
      x.toNat % 65536 * (y.toNat / 65536) % 65536 := Nat.mod_eq_of_lt (by omega)
  have hmod3 : (x.toNat / 65536 * (y.toNat % 65536) % 65536) % 4294967296 =
      x.toNat / 65536 * (y.toNat % 65536) % 65536 := Nat.mod_eq_of_lt (by omega)
  have hmod4 : (x.toNat % 65536 * (y.toNat / 65536) / 65536) % 4294967296 =
      x.toNat % 65536 * (y.toNat / 65536) / 65536 := Nat.mod_eq_of_lt (by omega)
  have hmod5 : (x.toNat / 65536 * (y.toNat % 65536) / 65536) % 4294967296 =
      x.toNat / 65536 * (y.toNat % 65536) / 65536 := Nat.mod_eq_of_lt (by omega)
  rw [hmod1, hmod2, hmod3, hmod4, hmod5]
  have hmA : (x.toNat % 65536 * (y.toNat % 65536) / 65536 +
      x.toNat % 65536 * (y.toNat / 65536) % 65536) % 4294967296 =
      x.toNat % 65536 * (y.toNat % 65536) / 65536 +
      x.toNat % 65536 * (y.toNat / 65536) % 65536 := Nat.mod_eq_of_lt (by omega)
  rw [hmA]
  have hmB : (x.toNat % 65536 * (y.toNat % 65536) / 65536 +
      x.toNat % 65536 * (y.toNat / 65536) % 65536 +
      x.toNat / 65536 * (y.toNat % 65536) % 65536) % 4294967296 =
      x.toNat % 65536 * (y.toNat % 65536) / 65536 +
      x.toNat % 65536 * (y.toNat / 65536) % 65536 +
      x.toNat / 65536 * (y.toNat % 65536) % 65536 := Nat.mod_eq_of_lt (by omega)
  rw [hmB]
  have hp11_le : x.toNat / 65536 * (y.toNat / 65536) ≤ 65535 * 65535 :=
    Nat.mul_le_mul (by omega) (by omega)
  have hmC : ((x.toNat % 65536 * (y.toNat % 65536) / 65536 +
      x.toNat % 65536 * (y.toNat / 65536) % 65536 +
      x.toNat / 65536 * (y.toNat % 65536) % 65536) / 65536) % 4294967296 =
      (x.toNat % 65536 * (y.toNat % 65536) / 65536 +
      x.toNat % 65536 * (y.toNat / 65536) % 65536 +
      x.toNat / 65536 * (y.toNat % 65536) % 65536) / 65536 := Nat.mod_eq_of_lt (by omega)
  rw [hmC]
  have hh1 : (x.toNat / 65536 * (y.toNat / 65536) +
      x.toNat % 65536 * (y.toNat / 65536) / 65536) % 4294967296 =
      x.toNat / 65536 * (y.toNat / 65536) +
      x.toNat % 65536 * (y.toNat / 65536) / 65536 := Nat.mod_eq_of_lt (by omega)
  rw [hh1]
  have hh2 : (x.toNat / 65536 * (y.toNat / 65536) +
      x.toNat % 65536 * (y.toNat / 65536) / 65536 +
      x.toNat / 65536 * (y.toNat % 65536) / 65536) % 4294967296 =
      x.toNat / 65536 * (y.toNat / 65536) +
      x.toNat % 65536 * (y.toNat / 65536) / 65536 +
      x.toNat / 65536 * (y.toNat % 65536) / 65536 := Nat.mod_eq_of_lt (by omega)
  rw [hh2]
  have heq : x.toNat % 65536 * (y.toNat % 65536) % 65536 +
      (x.toNat % 65536 * (y.toNat % 65536) / 65536 +
       x.toNat % 65536 * (y.toNat / 65536) % 65536 +
       x.toNat / 65536 * (y.toNat % 65536) % 65536) % 65536 * 65536 +
      (x.toNat / 65536 * (y.toNat / 65536) +
       x.toNat % 65536 * (y.toNat / 65536) / 65536 +
       x.toNat / 65536 * (y.toNat % 65536) / 65536 +
       (x.toNat % 65536 * (y.toNat % 65536) / 65536 +
        x.toNat % 65536 * (y.toNat / 65536) % 65536 +
        x.toNat / 65536 * (y.toNat % 65536) % 65536) / 65536) * 4294967296 =
      x.toNat * y.toNat := by
    rw [hxy, mul32_poly_id]
    omega
  have hhi_lt : x.toNat / 65536 * (y.toNat / 65536) +
      x.toNat % 65536 * (y.toNat / 65536) / 65536 +
      x.toNat / 65536 * (y.toNat % 65536) / 65536 +
      (x.toNat % 65536 * (y.toNat % 65536) / 65536 +
       x.toNat % 65536 * (y.toNat / 65536) % 65536 +
       x.toNat / 65536 * (y.toNat % 65536) % 65536) / 65536 < 4294967296 := by omega
  have hh3 : (x.toNat / 65536 * (y.toNat / 65536) +
      x.toNat % 65536 * (y.toNat / 65536) / 65536 +
      x.toNat / 65536 * (y.toNat % 65536) / 65536 +
      (x.toNat % 65536 * (y.toNat % 65536) / 65536 +
       x.toNat % 65536 * (y.toNat / 65536) % 65536 +
       x.toNat / 65536 * (y.toNat % 65536) % 65536) / 65536) % 4294967296 =
      x.toNat / 65536 * (y.toNat / 65536) +
      x.toNat % 65536 * (y.toNat / 65536) / 65536 +
      x.toNat / 65536 * (y.toNat % 65536) / 65536 +
      (x.toNat % 65536 * (y.toNat % 65536) / 65536 +
       x.toNat % 65536 * (y.toNat / 65536) % 65536 +
       x.toNat / 65536 * (y.toNat % 65536) % 65536) / 65536 := Nat.mod_eq_of_lt hhi_lt
  rw [hh3]
  have hloN : (x.toNat % 65536 * (y.toNat % 65536) % 65536 +
      (x.toNat % 65536 * (y.toNat % 65536) / 65536 +
       x.toNat % 65536 * (y.toNat / 65536) % 65536 +
       x.toNat / 65536 * (y.toNat % 65536) % 65536) % 65536 * 65536) % 4294967296 =
      x.toNat % 65536 * (y.toNat % 65536) % 65536 +
      (x.toNat % 65536 * (y.toNat % 65536) / 65536 +
       x.toNat % 65536 * (y.toNat / 65536) % 65536 +
       x.toNat / 65536 * (y.toNat % 65536) % 65536) % 65536 * 65536 := Nat.mod_eq_of_lt (by omega)
  rw [hloN, heq, Nat.mod_eq_of_lt hprod_lt]

private theorem u64_mul_poly_id (alo ahi blo bhi plo phi : Nat)
    (hp : plo + phi * 4294967296 = alo * blo) :
    (alo + ahi * 4294967296) * (blo + bhi * 4294967296) =
      (plo + (phi + alo * bhi + ahi * blo) * 4294967296) +
      (ahi * bhi) * 2 ^ 64 := by
  have h1 : (alo + ahi * 4294967296) * (blo + bhi * 4294967296) =
      alo * blo + alo * (bhi * 4294967296) + (ahi * 4294967296) * blo +
      (ahi * 4294967296) * (bhi * 4294967296) := by
    rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]; omega
  have h2 : alo * (bhi * 4294967296) = (alo * bhi) * 4294967296 := (Nat.mul_assoc ..).symm
  have h3 : (ahi * 4294967296) * blo = (ahi * blo) * 4294967296 := by
    rw [Nat.mul_assoc, Nat.mul_comm 4294967296 blo, ← Nat.mul_assoc]
  have h4 : (ahi * 4294967296) * (bhi * 4294967296) = (ahi * bhi) * 2 ^ 64 := by
    calc (ahi * 4294967296) * (bhi * 4294967296)
        = ahi * (4294967296 * bhi) * 4294967296 := by
            rw [Nat.mul_assoc, Nat.mul_assoc, ← Nat.mul_assoc 4294967296 bhi 4294967296]
      _ = ahi * (bhi * 4294967296) * 4294967296 := by rw [Nat.mul_comm 4294967296 bhi]
      _ = (ahi * bhi) * (4294967296 * 4294967296) := by rw [Nat.mul_assoc, Nat.mul_assoc, ← Nat.mul_assoc ahi bhi]
      _ = (ahi * bhi) * 2 ^ 64 := by
          have hM : (4294967296 : Nat) * 4294967296 = 2 ^ 64 := by
            rw [show (4294967296 : Nat) = 2 ^ 32 from rfl, ← Nat.pow_add]
          rw [hM]
  rw [h1, ← hp, h2, h3, h4, Nat.add_mul, Nat.add_mul]
  omega

theorem u64PairMul_exact (a b : BitVec 64) :
    pairToU64 (u64PairMul (u64ToPair a) (u64ToPair b)) = a * b := by
  apply BitVec.eq_of_toNat_eq
  have haEq : a.toNat = (u64ToPair a).lo.toNat + (u64ToPair a).hi.toNat * 4294967296 := by
    have := congrArg BitVec.toNat (pairToU64_u64ToPair a)
    simp only [pairToU64, BitVec.toNat_ofNat] at this
    have hlt : (u64ToPair a).lo.toNat + (u64ToPair a).hi.toNat * 4294967296 < 2 ^ 64 := by
      have := (u64ToPair a).lo.isLt; have := (u64ToPair a).hi.isLt; omega
    rw [Nat.mod_eq_of_lt hlt] at this
    exact this.symm
  have hbEq : b.toNat = (u64ToPair b).lo.toNat + (u64ToPair b).hi.toNat * 4294967296 := by
    have := congrArg BitVec.toNat (pairToU64_u64ToPair b)
    simp only [pairToU64, BitVec.toNat_ofNat] at this
    have hlt : (u64ToPair b).lo.toNat + (u64ToPair b).hi.toNat * 4294967296 < 2 ^ 64 := by
      have := (u64ToPair b).lo.isLt; have := (u64ToPair b).hi.isLt; omega
    rw [Nat.mod_eq_of_lt hlt] at this
    exact this.symm
  have hp := mul32ToU64Pair_exact (u64ToPair a).lo (u64ToPair b).lo
  have hpEq : (mul32ToU64Pair (u64ToPair a).lo (u64ToPair b).lo).lo.toNat +
      (mul32ToU64Pair (u64ToPair a).lo (u64ToPair b).lo).hi.toNat * 4294967296 =
      (u64ToPair a).lo.toNat * (u64ToPair b).lo.toNat := by
    simp only [pairToU64, BitVec.toNat_ofNat] at hp
    have hlt : (mul32ToU64Pair (u64ToPair a).lo (u64ToPair b).lo).lo.toNat +
        (mul32ToU64Pair (u64ToPair a).lo (u64ToPair b).lo).hi.toNat * 4294967296 < 2 ^ 64 := by
      have := (mul32ToU64Pair (u64ToPair a).lo (u64ToPair b).lo).lo.isLt
      have := (mul32ToU64Pair (u64ToPair a).lo (u64ToPair b).lo).hi.isLt
      omega
    rw [Nat.mod_eq_of_lt hlt] at hp
    exact hp
  simp only [pairToU64, u64PairMul, BitVec.toNat_mul, BitVec.toNat_add, BitVec.toNat_ofNat]
  have hmod_hi : ∀ x : Nat, (x % 4294967296) * 4294967296 % 2 ^ 64 = (x * 4294967296) % 2 ^ 64 := by
    intro x
    have hM : (4294967296 : Nat) * 4294967296 = 2 ^ 64 := by omega
    have hx : x % 4294967296 + (x / 4294967296) * 4294967296 = x := by omega
    calc (x % 4294967296) * 4294967296 % 2 ^ 64
        = ((x % 4294967296) * 4294967296 + (x / 4294967296) * (2 ^ 64)) % 2 ^ 64 := by
            rw [Nat.add_mul_mod_self_right]
      _ = (x * 4294967296) % 2 ^ 64 :=
            congrArg (· % 2 ^ 64) (by rw [← hM, ← Nat.mul_assoc, ← Nat.add_mul, hx])
  have hlhs : ((mul32ToU64Pair (u64ToPair a).lo (u64ToPair b).lo).lo.toNat +
      (((mul32ToU64Pair (u64ToPair a).lo (u64ToPair b).lo).hi.toNat +
        (u64ToPair a).lo.toNat * (u64ToPair b).hi.toNat % 4294967296) % 4294967296 +
        (u64ToPair a).hi.toNat * (u64ToPair b).lo.toNat % 4294967296) % 4294967296 * 4294967296) % 2 ^ 64 =
      ((mul32ToU64Pair (u64ToPair a).lo (u64ToPair b).lo).lo.toNat +
       ((mul32ToU64Pair (u64ToPair a).lo (u64ToPair b).lo).hi.toNat +
        (u64ToPair a).lo.toNat * (u64ToPair b).hi.toNat +
        (u64ToPair a).hi.toNat * (u64ToPair b).lo.toNat) * 4294967296) % 2 ^ 64 := by
    have hinner : (((mul32ToU64Pair (u64ToPair a).lo (u64ToPair b).lo).hi.toNat +
        (u64ToPair a).lo.toNat * (u64ToPair b).hi.toNat % 4294967296) % 4294967296 +
        (u64ToPair a).hi.toNat * (u64ToPair b).lo.toNat % 4294967296) % 4294967296 =
        ((mul32ToU64Pair (u64ToPair a).lo (u64ToPair b).lo).hi.toNat +
         (u64ToPair a).lo.toNat * (u64ToPair b).hi.toNat +
         (u64ToPair a).hi.toNat * (u64ToPair b).lo.toNat) % 4294967296 := by omega
    rw [Nat.add_mod, hinner, hmod_hi, ← Nat.add_mod]
  rw [hlhs]
  have hrhs : a.toNat * b.toNat % 2 ^ 64 =
      ((mul32ToU64Pair (u64ToPair a).lo (u64ToPair b).lo).lo.toNat +
       ((mul32ToU64Pair (u64ToPair a).lo (u64ToPair b).lo).hi.toNat +
        (u64ToPair a).lo.toNat * (u64ToPair b).hi.toNat +
        (u64ToPair a).hi.toNat * (u64ToPair b).lo.toNat) * 4294967296) % 2 ^ 64 := by
    conv => lhs; rw [haEq, hbEq]
    rw [u64_mul_poly_id _ _ _ _ _ _ hpEq, Nat.add_mul_mod_self_right]
  exact hrhs.symm

/-! ## 3. Pure-Integer `vec4<u32>` 128-Bit SIMD & `dot4I8Packed` Fallback -/

/-- `vec4<u32>` representation of a `.Wrela` `v128` register in WGSL. -/
structure Vec4U where
  x : BitVec 32
  y : BitVec 32
  z : BitVec 32
  w : BitVec 32
  deriving DecidableEq, Repr, Inhabited

def v128ToVec4u (v : BitVec 128) : Vec4U :=
  { x := BitVec.ofNat 32 (v.toNat % 2 ^ 32)
    y := BitVec.ofNat 32 ((v.toNat / 2 ^ 32) % 2 ^ 32)
    z := BitVec.ofNat 32 ((v.toNat / 2 ^ 64) % 2 ^ 32)
    w := BitVec.ofNat 32 (v.toNat / 2 ^ 96) }

def vec4uToV128 (v : Vec4U) : BitVec 128 :=
  BitVec.ofNat 128
    (v.x.toNat + v.y.toNat * 2 ^ 32 + v.z.toNat * 2 ^ 64 + v.w.toNat * 2 ^ 96)

theorem vec4uToV128_v128ToVec4u (v : BitVec 128) : vec4uToV128 (v128ToVec4u v) = v := by
  apply BitVec.eq_of_toNat_eq
  have hv : v.toNat < 2 ^ 128 := v.isLt
  simp only [vec4uToV128, v128ToVec4u, BitVec.toNat_ofNat]
  have h0 : v.toNat % 2 ^ 32 < 2 ^ 32 := Nat.mod_lt _ (by decide)
  have h1 : (v.toNat / 2 ^ 32) % 2 ^ 32 < 2 ^ 32 := Nat.mod_lt _ (by decide)
  have h2 : (v.toNat / 2 ^ 64) % 2 ^ 32 < 2 ^ 32 := Nat.mod_lt _ (by decide)
  have h3 : v.toNat / 2 ^ 96 < 2 ^ 32 := by omega
  rw [Nat.mod_eq_of_lt h0, Nat.mod_eq_of_lt h1, Nat.mod_eq_of_lt h2, Nat.mod_eq_of_lt h3]
  have hsum : v.toNat % 2 ^ 32 + (v.toNat / 2 ^ 32) % 2 ^ 32 * 2 ^ 32 +
      (v.toNat / 2 ^ 64) % 2 ^ 32 * 2 ^ 64 + v.toNat / 2 ^ 96 * 2 ^ 96 = v.toNat := by omega
  rw [hsum, Nat.mod_eq_of_lt hv]

/-- WGSL `countOneBits(x: u32)` specification. -/
def wgslCountOneBits32 (x : BitVec 32) : BitVec 32 :=
  BitVec.ofNat 32 (((List.range 32).filter (fun i => x.getLsbD i)).length)

/-- WGSL `countLeadingZeros(x: u32)` specification. -/
def wgslCountLeadingZeros32 (x : BitVec 32) : BitVec 32 :=
  let rec go : Nat → Nat → Nat
    | 0, acc => acc
    | k + 1, acc => if x.getLsbD k then acc else go k (acc + 1)
  BitVec.ofNat 32 (go 32 0)

/-- Signed 8-bit extraction of lane `lane ∈ 0..3` from a packed `u32`. -/
def unpackI8Lane (word : BitVec 32) (lane : Nat) : Int :=
  sNat 8 ((word.toNat / 2 ^ (8 * lane)) % 256)

/-- Reference mathematical `dot4I8Packed(a, b)`: sum of four signed `i8 × i8` products. -/
def refDot4I8Packed (a b : BitVec 32) : Int :=
  unpackI8Lane a 0 * unpackI8Lane b 0 +
  unpackI8Lane a 1 * unpackI8Lane b 1 +
  unpackI8Lane a 2 * unpackI8Lane b 2 +
  unpackI8Lane a 3 * unpackI8Lane b 3

/-- Pure-`u32` fallback for WGSL `dot4I8Packed` (when the optional WGSL
    `packed_4x8_integer_dot_product` extension is unavailable). -/
def wgslDot4I8PackedFallback (a b : BitVec 32) : BitVec 32 :=
  let laneProd (k : Nat) : Int :=
    let ba := (a.toNat >>> (8 * k)) % 256
    let bb := (b.toNat >>> (8 * k)) % 256
    let sa : Int := if ba < 128 then (ba : Int) else (ba : Int) - 256
    let sb : Int := if bb < 128 then (bb : Int) else (bb : Int) - 256
    sa * sb
  BitVec.ofInt 32 (laneProd 0 + laneProd 1 + laneProd 2 + laneProd 3)

theorem wgslDot4I8Packed_exact (a b : BitVec 32) :
    wgslDot4I8PackedFallback a b = BitVec.ofInt 32 (refDot4I8Packed a b) := by
  unfold wgslDot4I8PackedFallback refDot4I8Packed unpackI8Lane sNat
  simp only [Nat.shiftRight_eq_div_pow]
  rfl

/-! ## 4. WGSL Expressions, Statements, Functions, Shaders & Zero-Float Audit -/

mutual
inductive WgslExpr where
  | intLit (ty : Ty) (v : BitVec 128)
  | floatLit (ty : WgslTy) (bits : BitVec 32)
  | var (name : String)
  | binop (ty : Ty) (op : BinOp) (a b : WgslExpr)
  | unop (ty : Ty) (op : UnOp) (a : WgslExpr)
  | loadSeg (seg : Segment) (idx : WgslExpr) (ty : Ty)
  | sizeOfE (ty : Ty)
  | alignOfE (ty : Ty)
  | offsetOfE (fs : TyList) (idx : Nat)
  | laneE (op : LaneOp) (a b : WgslExpr)
  | castE (ty : Ty) (a : WgslExpr)
  | enumMk (ty : Ty) (tag : Nat) (payload : WgslExpr)
  | structMk (ty : Ty) (fields : WgslExprList)
  | builtinCall (b : WgslBuiltin) (args : WgslExprList)
  deriving Repr, Inhabited

inductive WgslExprList where
  | nil
  | cons (hd : WgslExpr) (tl : WgslExprList)
  deriving Repr, Inhabited
end

mutual
inductive WgslStmt where
  | skip
  | seq (a b : WgslStmt)
  | assign (name : String) (e : WgslExpr)
  | storeSeg (slice : SliceRef) (idx : WgslExpr) (ty : Ty) (e : WgslExpr)
  | callStmt (fn : String) (args : WgslExprList) (result : String)
  | ifStmt (cond : WgslExpr) (thenS elseS : WgslStmt)
  | whileStmt (cond : WgslExpr) (body : WgslStmt)
  | matchStmt (scrut : WgslExpr) (arms : WgslArmList) (defaultS : WgslStmt)
  | breakStmt
  | catchBreak (body onBreak : WgslStmt)
  | returnStmt (e : WgslExpr)
  | builtinStmt (b : WgslBuiltin)
  deriving Repr, Inhabited

inductive WgslArmList where
  | nil
  | cons (tag : Nat) (body : WgslStmt) (rest : WgslArmList)
  deriving Repr, Inhabited
end

/-- One WGSL function lowered from a `CoreFn`. -/
structure WgslFn where
  name : String
  kind : FnKind
  params : List (String × Ty × WgslTy)
  locals : List (String × Ty × WgslTy)
  slices : List SliceRef
  body : WgslStmt
  retTy : Ty
  retWgslTy : WgslTy
  deriving Inhabited

/-- Complete certified `AuditWGSL` shader module. -/
structure WgslShader where
  layout : MemoryLayout
  bindings : List WgslBinding
  workgroupSharedBytes : Nat
  tableBytes : ByteArray
  fns : List WgslFn

instance : Inhabited WgslShader where
  default :=
    { layout := MemoryLayout.defaultMicro
      bindings := canonicalWgslBindings MemoryLayout.defaultMicro
      workgroupSharedBytes := 0
      tableBytes := ByteArray.empty
      fns := [] }

def lookupWgslFn (sh : WgslShader) (name : String) : Option WgslFn :=
  sh.fns.find? (fun f => f.name == name)

mutual
/-- Zero-float & audited-builtin check on WGSL expressions. -/
def wgslExprZeroFloat : WgslExpr → Bool
  | .intLit _ _ => true
  | .floatLit _ _ => false
  | .var _ => true
  | .binop _ _ a b => wgslExprZeroFloat a && wgslExprZeroFloat b
  | .unop _ _ a => wgslExprZeroFloat a
  | .loadSeg _ idx _ => wgslExprZeroFloat idx
  | .sizeOfE _ | .alignOfE _ | .offsetOfE _ _ => true
  | .laneE _ a b => wgslExprZeroFloat a && wgslExprZeroFloat b
  | .castE _ a => wgslExprZeroFloat a
  | .enumMk _ _ p => wgslExprZeroFloat p
  | .structMk _ fs => wgslExprListZeroFloat fs
  | .builtinCall b args => wgslBuiltinAudited b && wgslExprListZeroFloat args

def wgslExprListZeroFloat : WgslExprList → Bool
  | .nil => true
  | .cons h t => wgslExprZeroFloat h && wgslExprListZeroFloat t
end

mutual
/-- Zero-float & audited-builtin check on WGSL statements. -/
def wgslStmtZeroFloat : WgslStmt → Bool
  | .skip | .breakStmt => true
  | .seq a b => wgslStmtZeroFloat a && wgslStmtZeroFloat b
  | .assign _ e => wgslExprZeroFloat e
  | .storeSeg _ idx _ e => wgslExprZeroFloat idx && wgslExprZeroFloat e
  | .callStmt _ args _ => wgslExprListZeroFloat args
  | .ifStmt c t e => wgslExprZeroFloat c && wgslStmtZeroFloat t && wgslStmtZeroFloat e
  | .whileStmt c b => wgslExprZeroFloat c && wgslStmtZeroFloat b
  | .matchStmt sc arms d =>
      wgslExprZeroFloat sc && wgslArmListZeroFloat arms && wgslStmtZeroFloat d
  | .catchBreak b ob => wgslStmtZeroFloat b && wgslStmtZeroFloat ob
  | .returnStmt e => wgslExprZeroFloat e
  | .builtinStmt b => wgslBuiltinAudited b

def wgslArmListZeroFloat : WgslArmList → Bool
  | .nil => true
  | .cons _ b rest => wgslStmtZeroFloat b && wgslArmListZeroFloat rest
end

def wgslFnZeroFloat (f : WgslFn) : Bool :=
  f.params.all (fun p => wgslTyZeroFloat p.2.2) &&
  f.locals.all (fun p => wgslTyZeroFloat p.2.2) &&
  wgslTyZeroFloat f.retWgslTy &&
  wgslStmtZeroFloat f.body

/-- **AuditWGSL Zero-Float Gate (`wgslZeroFloatAudit`)**:
    Certifies that a `WgslShader` satisfies all W3C WebGPU & AuditWGSL constraints:
    1. Valid `MemoryLayout` and canonical 6-segment `@group(0)` storage bindings (`≤ 8`),
    2. Workgroup shared-memory LUTs `≤ 16 KB`,
    3. Zero `f16`/`f32`/`f64` types, zero float literals, and zero non-audited/float
       builtins anywhere in any function. -/
def wgslZeroFloatAudit (sh : WgslShader) : Bool :=
  sh.layout.valid &&
  wgslBindingsValid sh.layout sh.bindings &&
  decide (sh.workgroupSharedBytes ≤ 16384) &&
  sh.fns.all wgslFnZeroFloat

/-! ## 5. Operational Semantics of `AuditWGSL` Over Flat 6-Segment Memory -/

def wgslEnvInit (f : WgslFn) (args : List Val) : Env :=
  envOfParams (f.params.map (fun p => (p.1, p.2.1))) args ++
    f.locals.map (fun p => (p.1, zeroValOfTy p.2.1))

def evalWgslBuiltin (b : WgslBuiltin) (vs : List Val) : Option Val :=
  match b, vs with
  | .countOneBits, [.scalar a] =>
      some (.scalar (BitVec.ofNat 128 (wgslCountOneBits32 (BitVec.ofNat 32 a.toNat)).toNat))
  | .countLeadingZeros, [.scalar a] =>
      some (.scalar (BitVec.ofNat 128 (wgslCountLeadingZeros32 (BitVec.ofNat 32 a.toNat)).toNat))
  | .dot4I8Packed, [.scalar a, .scalar b] =>
      some (.scalar (BitVec.ofNat 128
        (wgslDot4I8PackedFallback (BitVec.ofNat 32 a.toNat) (BitVec.ofNat 32 b.toNat)).toNat))
  | .workgroupBarrier, [] => some .voidVal
  | _, _ => none

mutual
/-- Evaluate a WGSL expression against the 6 flat segment byte arrays (`Mem`). -/
def evalWgslExpr (kind : FnKind) (slices : List SliceRef) (env : Env) (m : Mem) :
    WgslExpr → Option Val
  | .intLit ty v => Val.ofTy ty v
  | .floatLit _ _ => none
  | .var name => envLookup env name
  | .binop ty op a b =>
      match evalWgslExpr kind slices env m a, evalWgslExpr kind slices env m b with
      | some va, some vb =>
          match scalarOf va, scalarOf vb with
          | some ba, some bb => some (.scalar (evalBinop ty op ba bb).1)
          | _, _ => none
      | _, _ => none
  | .unop ty op a =>
      match evalWgslExpr kind slices env m a with
      | some va => (scalarOf va).map (fun ba => .scalar (evalUnop ty op ba).1)
      | none => none
  | .loadSeg seg idx ty =>
      match evalWgslExpr kind slices env m idx with
      | none => none
      | some vi =>
          (scalarOf vi).bind (fun bi =>
            let slice : SliceRef := { seg := seg, off := bi.toNat, len := ty.sizeOf, isMut := false }
            if slices.any (fun s => s.containsSlice slice) then
              match loadBytes kind m slice slices with
              | none => none
              | some bs => some (.scalar (decodeScalar ty bs))
            else none)
  | .sizeOfE ty => some (.scalar (BitVec.ofNat 128 ty.sizeOf))
  | .alignOfE ty => some (.scalar (BitVec.ofNat 128 ty.alignOf))
  | .offsetOfE fs idx =>
      (offsetOf fs idx).map (fun o => .scalar (BitVec.ofNat 128 o))
  | .laneE op a b =>
      match evalWgslExpr kind slices env m a, evalWgslExpr kind slices env m b with
      | some va, some vb =>
          match scalarOf va, scalarOf vb with
          | some ba, some bb => some (.scalar (evalLane op ba bb).1)
          | _, _ => none
      | _, _ => none
  | .castE ty a =>
      match evalWgslExpr kind slices env m a with
      | some va => (scalarOf va).bind (fun ba => Val.ofTy ty ba)
      | none => none
  | .enumMk _ tag payload =>
      (evalWgslExpr kind slices env m payload).map (fun pv => .enumVal tag pv)
  | .structMk _ fields =>
      (evalWgslExprList kind slices env m fields).map (fun vs => .structVal (ValList.ofList vs))
  | .builtinCall b args =>
      (evalWgslExprList kind slices env m args).bind (fun vs => evalWgslBuiltin b vs)

def evalWgslExprList (kind : FnKind) (slices : List SliceRef) (env : Env) (m : Mem) :
    WgslExprList → Option (List Val)
  | .nil => some []
  | .cons h t =>
      match evalWgslExpr kind slices env m h, evalWgslExprList kind slices env m t with
      | some hv, some tv => some (hv :: tv)
      | _, _ => none
end

def findWgslArm : WgslArmList → Nat → Option WgslStmt
  | .nil, _ => none
  | .cons t b rest, tag => if t = tag then some b else findWgslArm rest tag

mutual
/-- Fuel-bounded operational semantics of `AuditWGSL` statements over flat
    6-segment `Mem` (matching `evalStmt`). -/
def evalWgslStmt (sh : WgslShader) : Nat → FnKind → List SliceRef → Env → Mem →
    WgslStmt → Option (Env × Mem × Flow)
  | 0, _, _, _, _, _ => none
  | fuel + 1, kind, slices, env, mem, stmt =>
      match stmt with
      | .skip | .builtinStmt .workgroupBarrier => some (env, mem, .normal)
      | .builtinStmt _ => none
      | .breakStmt => some (env, mem, .breakF)
      | .returnStmt e =>
          match evalWgslExpr kind slices env mem e with
          | some v => some (env, mem, .returnF v)
          | none => none
      | .assign name e =>
          match evalWgslExpr kind slices env mem e with
          | some v => some (envSet env name v, mem, .normal)
          | none => none
      | .storeSeg slice idx ty e =>
          match evalWgslExpr kind slices env mem idx, evalWgslExpr kind slices env mem e with
          | some vi, some ve =>
              match scalarOf vi, scalarOf ve with
              | some bi, some be =>
                  let eff : SliceRef := { slice with off := slice.off + bi.toNat, len := ty.sizeOf }
                  let others := slices.filter (fun o => !(o == slice))
                  if bi.toNat + ty.sizeOf ≤ slice.len then
                    match storeBytes kind mem eff (encodeScalar ty be) others with
                    | none => none
                    | some m2 => some (env, m2, .normal)
                  else none
              | _, _ => none
          | _, _ => none
      | .seq a b =>
          match evalWgslStmt sh fuel kind slices env mem a with
          | none => none
          | some (e1, m1, .returnF v) => some (e1, m1, .returnF v)
          | some (e1, m1, .breakF) => some (e1, m1, .breakF)
          | some (e1, m1, .normal) => evalWgslStmt sh fuel kind slices e1 m1 b
      | .ifStmt cond t e =>
          match evalWgslExpr kind slices env mem cond with
          | none => none
          | some vc =>
              match scalarOf vc with
              | none => none
              | some bc =>
                  if bc = 0 then evalWgslStmt sh fuel kind slices env mem e
                  else evalWgslStmt sh fuel kind slices env mem t
      | .whileStmt cond body =>
          evalWgslWhile sh fuel kind slices env mem cond body
      | .matchStmt scrut arms defS =>
          match evalWgslExpr kind slices env mem scrut with
          | none => none
          | some vs =>
              let tagOpt : Option Nat := match vs with
                | .enumVal t _ => some t
                | .scalar b => some b.toNat
                | _ => none
              match tagOpt with
              | none => none
              | some tag =>
                  match findWgslArm arms tag with
                  | some armBody => evalWgslStmt sh fuel kind slices env mem armBody
                  | none => evalWgslStmt sh fuel kind slices env mem defS
      | .catchBreak body onBreak =>
          match evalWgslStmt sh fuel kind slices env mem body with
          | none => none
          | some (e1, m1, .breakF) => evalWgslStmt sh fuel kind slices e1 m1 onBreak
          | some r => some r
      | .callStmt fnName args resName =>
          match lookupWgslFn sh fnName with
          | none => none
          | some callee =>
              match evalWgslExprList kind slices env mem args with
              | none => none
              | some avs =>
                  match evalWgslStmt sh fuel callee.kind (callee.slices ++ slices)
                      (wgslEnvInit callee avs) mem callee.body with
                  | some (_, m2, .returnF rv) => some (envSet env resName rv, m2, .normal)
                  | some (_, m2, .normal) => some (envSet env resName .voidVal, m2, .normal)
                  | _ => none

def evalWgslWhile (sh : WgslShader) : Nat → FnKind → List SliceRef → Env → Mem →
    WgslExpr → WgslStmt → Option (Env × Mem × Flow)
  | 0, _, _, _, _, _, _ => none
  | fuel + 1, kind, slices, env, mem, cond, body =>
      match evalWgslExpr kind slices env mem cond with
      | none => none
      | some vc =>
          match scalarOf vc with
          | none => none
          | some bc =>
              if bc = 0 then some (env, mem, .normal)
              else
                match evalWgslStmt sh fuel kind slices env mem body with
                | none => none
                | some (e1, m1, .normal) =>
                    evalWgslWhile sh fuel kind slices e1 m1 cond body
                | some (e1, m1, .breakF) => some (e1, m1, .normal)
                | some (e1, m1, .returnF v) => some (e1, m1, .returnF v)
end

/-- Entry-point evaluation of an `AuditWGSL` shader function on flat 6-segment
    memory `m` (mirroring `evalStep`). -/
def evalWgslStep (sh : WgslShader) (name : String) (m : Mem) (fuel : Nat) :
    Option (Mem × Val) :=
  match lookupWgslFn sh name with
  | none => none
  | some f =>
      match evalWgslStmt sh fuel f.kind f.slices (wgslEnvInit f []) m f.body with
      | some (_, m2, .returnF v) => some (m2, v)
      | some (_, m2, .normal) => some (m2, .voidVal)
      | _ => none

/-! ## 6. Parallel Workgroup Scheduling & Order Independence (`wgsl_order_independent`) -/

/-- Any arbitrary permutation of workgroup execution order (`wgId` sequence). -/
abbrev WorkgroupSchedule := List Nat

/-- Read a little-endian `u32` word at `wordIdx` (byte offset `4 * wordIdx`) from segment `seg`. -/
def readSegU32 (m : Mem) (seg : Segment) (wordIdx : Nat) : BitVec 32 :=
  let off := 4 * wordIdx
  let bs := ((byteList (getSeg m seg)).drop off).take 4
  BitVec.ofNat 32 (decodeLE (bs.map UInt8.toNat))

/-- Write a little-endian `u32` word at `wordIdx` (byte offset `4 * wordIdx`) in segment `seg`. -/
def writeSegU32 (m : Mem) (seg : Segment) (wordIdx : Nat) (v : BitVec 32) : Mem :=
  let s : SliceRef := ⟨seg, 4 * wordIdx, 4, true⟩
  let bs := (encodeLE 4 v.toNat).map UInt8.ofNat
  writeSegBytes m s bs

/-- An audited cross-workgroup memory update in `AuditWGSL`:
    either a write to a workgroup-owned disjoint byte partition, or a
    commutative-associative `u32` atomic reduction (`atomicAdd` / `atomicXor`). -/
inductive WgslWriteOp where
  | disjointSlice (slice : SliceRef) (bytes : List UInt8)
  | atomicU32Add (seg : Segment) (wordIdx : Nat) (delta : BitVec 32)
  | atomicU32Xor (seg : Segment) (wordIdx : Nat) (mask : BitVec 32)
  deriving DecidableEq, Repr

/-- Target slice footprint of a `WgslWriteOp`. -/
def WgslWriteOp.footprint : WgslWriteOp → SliceRef
  | .disjointSlice sl _ => sl
  | .atomicU32Add seg w _ => ⟨seg, 4 * w, 4, true⟩
  | .atomicU32Xor seg w _ => ⟨seg, 4 * w, 4, true⟩

/-- Execute one `WgslWriteOp` on flat 6-segment memory `m`. -/
def applyWgslWriteOp (m : Mem) : WgslWriteOp → Mem
  | .disjointSlice sl bs =>
      if bs.length == sl.len && sl.inBounds m then writeSegBytes m sl bs else m
  | .atomicU32Add seg w delta =>
      if 4 * w + 4 ≤ (byteList (getSeg m seg)).length then
        let cur := readSegU32 m seg w
        writeSegU32 m seg w (cur + delta)
      else m
  | .atomicU32Xor seg w mask =>
      if 4 * w + 4 ≤ (byteList (getSeg m seg)).length then
        let cur := readSegU32 m seg w
        writeSegU32 m seg w (cur ^^^ mask)
      else m

/-- Pairwise compatibility of two cross-workgroup `WgslWriteOp`s:
    * disjoint byte ranges always commute;
    * two `atomicU32Add`s to the same `(seg, wordIdx)` commute;
    * two `atomicU32Xor`s to the same `(seg, wordIdx)` commute;
    * overlapping non-atomic writes or mixed `atomicAdd`/`atomicXor` on the same
      word are REJECTED! -/
def wgslOpsCompatible (a b : WgslWriteOp) : Bool :=
  if a.footprint.slicesDisjoint b.footprint then true
  else match a, b with
    | .atomicU32Add s1 w1 _, .atomicU32Add s2 w2 _ => (s1 == s2) && (w1 == w2)
    | .atomicU32Xor s1 w1 _, .atomicU32Xor s2 w2 _ => (s1 == s2) && (w1 == w2)
    | _, _ => false

/-- One parallel GPU workgroup invocation (`wgId`) with its audited memory writes. -/
structure WgslWorkgroupTask where
  wgId : Nat
  ops : List WgslWriteOp
  deriving DecidableEq, Repr

/-- Execute all audited writes of one workgroup invocation on flat memory `m`. -/
def evalWgslWorkgroup (task : WgslWorkgroupTask) (m : Mem) : Mem :=
  task.ops.foldl applyWgslWriteOp m

/-- Dispatch a list of workgroup tasks in an arbitrary GPU hardware schedule
    `sched : WorkgroupSchedule`. -/
def evalWgslDispatch (tasks : List WgslWorkgroupTask) (sched : WorkgroupSchedule)
    (m : Mem) : Mem :=
  sched.foldl (fun cur idx =>
    match tasks[idx]? with
    | some t => evalWgslWorkgroup t cur
    | none => cur) m

/-- Two workgroup tasks are compatible if every write in `t1` commutes with every
    write in `t2`. -/
def wgslTasksPairCompatible (t1 t2 : WgslWorkgroupTask) : Bool :=
  t1.ops.all (fun o1 => t2.ops.all (fun o2 => wgslOpsCompatible o1 o2))

/-- Decidable check that all distinct pairs of workgroups in `tasks` are
    pairwise compatible (disjoint slice writes or matching atomic reductions). -/
def wgslAllTasksCompatible (tasks : List WgslWorkgroupTask) : Bool :=
  (List.range tasks.length).all (fun i =>
    (List.range tasks.length).all (fun j =>
      if i == j then true
      else match tasks[i]?, tasks[j]? with
        | some ti, some tj => wgslTasksPairCompatible ti tj
        | _, _ => true))

/-! ### Helper lemmas for byte-slice & u32-word commutativity -/

private theorem encodeLE4_len (n : Nat) : ((encodeLE 4 n).map UInt8.ofNat).length = 4 := rfl

private theorem writeSegBytes_length_eq (m : Mem) (s : SliceRef) (bs : List UInt8)
    (hlen : bs.length = s.len) (hb : s.inBounds m = true) :
    (byteList (getSeg (writeSegBytes m s bs) s.seg)).length =
      (byteList (getSeg m s.seg)).length := by
  have hib : s.off + s.len ≤ (byteList (getSeg m s.seg)).length := by
    unfold SliceRef.inBounds at hb; exact of_decide_eq_true hb
  unfold writeSegBytes
  rw [getSeg_setSeg_self, byteList_ofBytesList]
  simp only [List.length_append, List.length_take, List.length_drop]
  omega

private theorem writeSegBytes_preserves_seg_len (m : Mem) (s : SliceRef) (bs : List UInt8)
    (hlen : bs.length = s.len) (hb : s.inBounds m = true) (t : Segment) :
    (byteList (getSeg (writeSegBytes m s bs) t)).length =
      (byteList (getSeg m t)).length := by
  by_cases hst : s.seg = t
  · subst hst; exact writeSegBytes_length_eq m s bs hlen hb
  · rw [writeSegBytes_other_seg hst]

private theorem applyWgslWriteOp_preserves_len (m : Mem) (op : WgslWriteOp) (t : Segment) :
    (byteList (getSeg (applyWgslWriteOp m op) t)).length =
      (byteList (getSeg m t)).length := by
  cases op with
  | disjointSlice sl bs =>
      simp only [applyWgslWriteOp]
      by_cases h : (bs.length == sl.len && sl.inBounds m) = true
      · simp only [h, ↓reduceIte]
        have ⟨h1, h2⟩ := (Bool.and_eq_true _ _).mp h
        exact writeSegBytes_preserves_seg_len m sl bs (beq_iff_eq.mp h1) h2 t
      · simp only [h, Bool.false_eq_true, ↓reduceIte]
  | atomicU32Add seg w d =>
      simp only [applyWgslWriteOp]
      by_cases h : 4 * w + 4 ≤ (byteList (getSeg m seg)).length
      · simp only [h, ↓reduceIte]
        unfold writeSegU32
        exact writeSegBytes_preserves_seg_len m _ _ (encodeLE4_len _)
          (by unfold SliceRef.inBounds; exact decide_eq_true h) t
      · simp only [h, ↓reduceIte]
  | atomicU32Xor seg w k =>
      simp only [applyWgslWriteOp]
      by_cases h : 4 * w + 4 ≤ (byteList (getSeg m seg)).length
      · simp only [h, ↓reduceIte]
        unfold writeSegU32
        exact writeSegBytes_preserves_seg_len m _ _ (encodeLE4_len _)
          (by unfold SliceRef.inBounds; exact decide_eq_true h) t
      · simp only [h, ↓reduceIte]

private theorem list_splice_getElem {α : Type} (xs ws : List α) (o idx : Nat)
    (ho : o + ws.length ≤ xs.length) (hidx : idx < xs.length) :
    (xs.take o ++ ws ++ xs.drop (o + ws.length))[idx]'(by
      simp only [List.length_append, List.length_take, List.length_drop]; omega) =
    if hlt : idx < o then xs[idx]'(by omega)
    else if hmid : idx < o + ws.length then ws[idx - o]'(by omega)
    else xs[idx]'(by omega) := by
  have htl : (xs.take o).length = o := by simp only [List.length_take]; omega
  have hassoc : (xs.take o ++ ws ++ xs.drop (o + ws.length))[idx]'(by
      simp only [List.length_append, List.length_take, List.length_drop]; omega) =
    (xs.take o ++ (ws ++ xs.drop (o + ws.length)))[idx]'(by
      simp only [List.length_append, List.length_take, List.length_drop]; omega) := by
    congr 1; exact List.append_assoc _ _ _
  rw [hassoc, List.getElem_append]
  by_cases hlt : idx < o
  · have hlt' : idx < (xs.take o).length := by omega
    rw [dite_eq_left hlt', dite_eq_left hlt, List.getElem_take]
  · have hlt' : ¬(idx < (xs.take o).length) := by omega
    rw [dite_eq_right hlt', dite_eq_right hlt, List.getElem_append]
    by_cases hmid : idx < o + ws.length
    · have hmid' : idx - (xs.take o).length < ws.length := by omega
      rw [dite_eq_left hmid', dite_eq_left hmid]
      congr 1; exact congrArg (idx - ·) htl
    · have hmid' : ¬(idx - (xs.take o).length < ws.length) := by omega
      rw [dite_eq_right hmid', dite_eq_right hmid, List.getElem_drop]
      congr 1; omega

private theorem list_write_commute {α : Type} (l bs1 bs2 : List α) (o1 o2 : Nat)
    (h1 : o1 + bs1.length ≤ l.length) (h2 : o2 + bs2.length ≤ l.length)
    (hdisj : o1 + bs1.length ≤ o2 ∨ o2 + bs2.length ≤ o1) :
    let l1 := l.take o1 ++ bs1 ++ l.drop (o1 + bs1.length)
    let l2 := l.take o2 ++ bs2 ++ l.drop (o2 + bs2.length)
    l1.take o2 ++ bs2 ++ l1.drop (o2 + bs2.length) =
      l2.take o1 ++ bs1 ++ l2.drop (o1 + bs1.length) := by
  dsimp only
  have hl1 : (l.take o1 ++ bs1 ++ l.drop (o1 + bs1.length)).length = l.length := by
    simp only [List.length_append, List.length_take, List.length_drop]; omega
  have hl2 : (l.take o2 ++ bs2 ++ l.drop (o2 + bs2.length)).length = l.length := by
    simp only [List.length_append, List.length_take, List.length_drop]; omega
  apply List.ext_getElem
  · simp only [List.length_append, List.length_take, List.length_drop, hl1, hl2]; omega
  · intro i hi1 hi2
    have hi : i < l.length := by
      simp only [List.length_append, List.length_take, List.length_drop, hl1] at hi1; omega
    have hL := list_splice_getElem (l.take o1 ++ bs1 ++ l.drop (o1 + bs1.length)) bs2 o2 i
      (by omega) (by omega)
    have hR := list_splice_getElem (l.take o2 ++ bs2 ++ l.drop (o2 + bs2.length)) bs1 o1 i
      (by omega) (by omega)
    have hA := list_splice_getElem l bs1 o1 i h1 hi
    have hB := list_splice_getElem l bs2 o2 i h2 hi
    rw [hL, hR]
    rcases hdisj with h12 | h21
    · by_cases ci1 : i < o1
      · have ci2 : i < o2 := by omega
        simp only [ci1, ci2, ↓reduceDIte, hA, hB]
      · by_cases ci1e : i < o1 + bs1.length
        · have ci2 : i < o2 := by omega
          simp only [ci1, ci1e, ci2, ↓reduceDIte, hA]
        · by_cases ci2 : i < o2
          · simp only [ci1, ci1e, ci2, ↓reduceDIte, hA, hB]
          · by_cases ci2e : i < o2 + bs2.length
            · simp only [ci1, ci1e, ci2, ci2e, ↓reduceDIte, hB]
            · simp only [ci1, ci1e, ci2, ci2e, ↓reduceDIte, hA, hB]
    · by_cases ci2 : i < o2
      · have ci1 : i < o1 := by omega
        simp only [ci1, ci2, ↓reduceDIte, hA, hB]
      · by_cases ci2e : i < o2 + bs2.length
        · have ci1 : i < o1 := by omega
          simp only [ci1, ci2, ci2e, ↓reduceDIte, hB]
        · by_cases ci1 : i < o1
          · simp only [ci1, ci2, ci2e, ↓reduceDIte, hA, hB]
          · by_cases ci1e : i < o1 + bs1.length
            · simp only [ci1, ci1e, ci2, ci2e, ↓reduceDIte, hA]
            · simp only [ci1, ci1e, ci2, ci2e, ↓reduceDIte, hA, hB]

private theorem writeSegBytes_commute (m : Mem) (s1 s2 : SliceRef) (bs1 bs2 : List UInt8)
    (hl1 : bs1.length = s1.len) (hl2 : bs2.length = s2.len)
    (hb1 : s1.inBounds m = true) (hb2 : s2.inBounds m = true)
    (hdisj : s1.slicesDisjoint s2 = true) :
    writeSegBytes (writeSegBytes m s1 bs1) s2 bs2 =
      writeSegBytes (writeSegBytes m s2 bs2) s1 bs1 := by
  by_cases hseg : s1.seg = s2.seg
  · cases s1 with | mk seg1 o1 len1 mut1 =>
    cases s2 with | mk seg2 o2 len2 mut2 =>
    dsimp only at hseg hl1 hl2 hb1 hb2 hdisj; subst hseg
    unfold writeSegBytes
    simp only [getSeg_setSeg_self, byteList_ofBytesList]
    have hset : ∀ (a b : ByteArray), setSeg (setSeg m seg1 a) seg1 b = setSeg m seg1 b := by
      intro a b; cases seg1 <;> rfl
    rw [hset, hset]
    congr 2
    have hib1 : o1 + bs1.length ≤ (byteList (getSeg m seg1)).length := by
      unfold SliceRef.inBounds at hb1; have := of_decide_eq_true hb1; dsimp only at this; omega
    have hib2 : o2 + bs2.length ≤ (byteList (getSeg m seg1)).length := by
      unfold SliceRef.inBounds at hb2; have := of_decide_eq_true hb2; dsimp only at this; omega
    by_cases hz1 : len1 = 0
    · have hbs1 : bs1 = [] := List.eq_nil_of_length_eq_zero (by omega)
      subst hbs1
      simp only [List.length_nil, Nat.add_zero, List.append_nil, List.take_append_drop]
    · by_cases hz2 : len2 = 0
      · have hbs2 : bs2 = [] := List.eq_nil_of_length_eq_zero (by omega)
        subst hbs2
        simp only [List.length_nil, Nat.add_zero, List.append_nil, List.take_append_drop]
      · unfold SliceRef.slicesDisjoint at hdisj
        simp only [hz1, hz2, Bool.or_self, ↓reduceIte, Bool.or_eq_true, decide_eq_true_eq] at hdisj
        have hdisj' : o1 + bs1.length ≤ o2 ∨ o2 + bs2.length ≤ o1 := by
          rcases hdisj with h | h
          · left; omega
          · right; omega
        exact list_write_commute (byteList (getSeg m seg1)) bs1 bs2 o1 o2 hib1 hib2 hdisj'
  · unfold writeSegBytes
    rw [getSeg_setSeg_ne hseg, getSeg_setSeg_ne (Ne.symm hseg)]
    cases hs1 : s1.seg <;> cases hs2 : s2.seg <;> simp_all [setSeg]

private theorem readSegU32_writeSegBytes_disjoint (m : Mem) (s : SliceRef) (bs : List UInt8)
    (seg : Segment) (w : Nat) (hl : bs.length = s.len) (hb : s.inBounds m = true)
    (hw : 4 * w + 4 ≤ (byteList (getSeg m seg)).length)
    (hdisj : s.slicesDisjoint ⟨seg, 4 * w, 4, true⟩ = true) :
    readSegU32 (writeSegBytes m s bs) seg w = readSegU32 m seg w := by
  unfold readSegU32; dsimp only
  by_cases hseg : s.seg = seg
  · subst hseg
    unfold writeSegBytes; dsimp only
    rw [getSeg_setSeg_self, byteList_ofBytesList]
    have hib : s.off + bs.length ≤ (byteList (getSeg m s.seg)).length := by
      unfold SliceRef.inBounds at hb; have := of_decide_eq_true hb; omega
    have hsliceEq :
        (((byteList (getSeg m s.seg)).take s.off ++ bs ++
          (byteList (getSeg m s.seg)).drop (s.off + bs.length)).drop (4 * w)).take 4 =
        ((byteList (getSeg m s.seg)).drop (4 * w)).take 4 := by
      by_cases hz : s.len = 0
      · have hbs : bs = [] := List.eq_nil_of_length_eq_zero (by omega)
        subst hbs; simp
      · have hdisj' : s.off + s.len ≤ 4 * w ∨ 4 * w + 4 ≤ s.off := by
          unfold SliceRef.slicesDisjoint at hdisj
          have h1 : (decide (s.len = 0) || decide (4 = 0)) = false := by simp [hz]
          simp only [h1, Bool.false_eq_true, ↓reduceIte, Bool.or_eq_true, decide_eq_true_eq] at hdisj
          exact hdisj
        apply List.ext_getElem
        · simp only [List.length_take, List.length_drop, List.length_append]; omega
        · intro i hi1 hi2
          have hi4 : i < 4 := by simp only [List.length_take] at hi2; omega
          simp only [List.getElem_take, List.getElem_drop]
          rw [list_splice_getElem (byteList (getSeg m s.seg)) bs s.off (4 * w + i) hib (by omega)]
          rcases hdisj' with hle | hge
          · have h1 : ¬(4 * w + i < s.off) := by omega
            have h2 : ¬(4 * w + i < s.off + bs.length) := by omega
            simp [h1, h2]
          · have h1 : 4 * w + i < s.off := by omega
            simp [h1]
    rw [hsliceEq]
  · rw [writeSegBytes_other_seg hseg]

private theorem readSegU32_writeSegU32_self (m : Mem) (seg : Segment) (w : Nat) (v : BitVec 32)
    (hw : 4 * w + 4 ≤ (byteList (getSeg m seg)).length) :
    readSegU32 (writeSegU32 m seg w v) seg w = v := by
  unfold readSegU32 writeSegU32 writeSegBytes; dsimp only
  rw [getSeg_setSeg_self, byteList_ofBytesList]
  have henc_len : ((encodeLE 4 v.toNat).map UInt8.ofNat).length = 4 := rfl
  have htake_len : ((byteList (getSeg m seg)).take (4 * w)).length = 4 * w := by
    simp only [List.length_take]; omega
  have hdrop : (((byteList (getSeg m seg)).take (4 * w) ++
      (encodeLE 4 v.toNat).map UInt8.ofNat ++
      (byteList (getSeg m seg)).drop (4 * w + ((encodeLE 4 v.toNat).map UInt8.ofNat).length)).drop (4 * w)).take 4 =
      (encodeLE 4 v.toNat).map UInt8.ofNat := by
    apply List.ext_getElem
    · simp only [List.length_take, List.length_drop, List.length_append, htake_len, henc_len]; omega
    · intro i hi1 hi2
      have hi4 : i < 4 := by omega
      simp only [List.getElem_take, List.getElem_drop]
      rw [list_splice_getElem (byteList (getSeg m seg)) ((encodeLE 4 v.toNat).map UInt8.ofNat)
            (4 * w) (4 * w + i) (by omega) (by omega)]
      have h1 : ¬(4 * w + i < 4 * w) := by omega
      have h2 : 4 * w + i < 4 * w + ((encodeLE 4 v.toNat).map UInt8.ofNat).length := by omega
      simp only [h1, h2, ↓reduceDIte]
      congr 1; omega
  rw [hdrop, List.map_map]
  apply BitVec.eq_of_toNat_eq
  have hv : v.toNat < 2 ^ 32 := v.isLt
  have hbyte : ∀ k : Nat, (UInt8.ofNat (k % 256)).toNat = k % 256 := fun k => by
    have hk : k % 256 < 256 := Nat.mod_lt _ (by decide)
    exact UInt8.toNat_ofNat_of_lt hk
  simp only [encodeLE, decodeLE, List.map, Function.comp_def, BitVec.toNat_ofNat, hbyte]
  omega

private theorem writeSegU32_writeSegU32_self (m : Mem) (seg : Segment) (w : Nat) (v1 v2 : BitVec 32)
    (hw : 4 * w + 4 ≤ (byteList (getSeg m seg)).length) :
    writeSegU32 (writeSegU32 m seg w v1) seg w v2 = writeSegU32 m seg w v2 := by
  unfold writeSegU32 writeSegBytes; dsimp only
  rw [getSeg_setSeg_self, byteList_ofBytesList]
  have hset : ∀ (a b : ByteArray), setSeg (setSeg m seg a) seg b = setSeg m seg b := by
    intro a b; cases seg <;> rfl
  rw [hset]
  congr 2
  have hl1 : ((encodeLE 4 v1.toNat).map UInt8.ofNat).length = 4 := rfl
  have hl2 : ((encodeLE 4 v2.toNat).map UInt8.ofNat).length = 4 := rfl
  apply List.ext_getElem
  · simp only [List.length_append, List.length_take, List.length_drop, hl1, hl2]; omega
  · intro i hi1 hi2
    have hi : i < (byteList (getSeg m seg)).length := by
      simp only [List.length_append, List.length_take, List.length_drop, hl2] at hi2; omega
    have hmidLen : ((byteList (getSeg m seg)).take (4 * w) ++
        (encodeLE 4 v1.toNat).map UInt8.ofNat ++
        (byteList (getSeg m seg)).drop (4 * w + ((encodeLE 4 v1.toNat).map UInt8.ofNat).length)).length =
        (byteList (getSeg m seg)).length := by
      simp only [List.length_append, List.length_take, List.length_drop, hl1]; omega
    rw [list_splice_getElem _ ((encodeLE 4 v2.toNat).map UInt8.ofNat) (4 * w) i (by omega) (by omega),
        list_splice_getElem (byteList (getSeg m seg)) ((encodeLE 4 v2.toNat).map UInt8.ofNat) (4 * w) i (by omega) hi]
    have hC := list_splice_getElem (byteList (getSeg m seg))
      ((encodeLE 4 v1.toNat).map UInt8.ofNat) (4 * w) i (by omega) hi
    by_cases c1 : i < 4 * w
    · simp only [c1, ↓reduceDIte, hC]
    · by_cases c2 : i < 4 * w + ((encodeLE 4 v2.toNat).map UInt8.ofNat).length
      · simp only [c1, c2, ↓reduceDIte]
      · have c2' : ¬(i < 4 * w + ((encodeLE 4 v1.toNat).map UInt8.ofNat).length) := by omega
        simp only [c1, c2, c2', ↓reduceDIte, hC]

private def wgslOpValidOn (m : Mem) : WgslWriteOp → Bool
  | .disjointSlice sl bs => (bs.length == sl.len) && sl.inBounds m
  | .atomicU32Add seg w _ => decide (4 * w + 4 ≤ (byteList (getSeg m seg)).length)
  | .atomicU32Xor seg w _ => decide (4 * w + 4 ≤ (byteList (getSeg m seg)).length)

private def wgslOpPayload (m : Mem) : WgslWriteOp → List UInt8
  | .disjointSlice _ bs => bs
  | .atomicU32Add seg w d => (encodeLE 4 (readSegU32 m seg w + d).toNat).map UInt8.ofNat
  | .atomicU32Xor seg w k => (encodeLE 4 (readSegU32 m seg w ^^^ k).toNat).map UInt8.ofNat

private theorem applyWgslWriteOp_eq (m : Mem) (op : WgslWriteOp) :
    applyWgslWriteOp m op =
      if wgslOpValidOn m op then writeSegBytes m op.footprint (wgslOpPayload m op) else m := by
  cases op with
  | disjointSlice sl bs => rfl
  | atomicU32Add seg w d =>
      simp only [applyWgslWriteOp, wgslOpValidOn, wgslOpPayload, WgslWriteOp.footprint, writeSegU32]
      by_cases h : 4 * w + 4 ≤ (byteList (getSeg m seg)).length <;> simp [h]
  | atomicU32Xor seg w k =>
      simp only [applyWgslWriteOp, wgslOpValidOn, wgslOpPayload, WgslWriteOp.footprint, writeSegU32]
      by_cases h : 4 * w + 4 ≤ (byteList (getSeg m seg)).length <;> simp [h]

private theorem wgslOpValidOn_props (m : Mem) (op : WgslWriteOp) (h : wgslOpValidOn m op = true) :
    (wgslOpPayload m op).length = op.footprint.len ∧ op.footprint.inBounds m = true := by
  cases op with
  | disjointSlice sl bs =>
      simp only [wgslOpValidOn, Bool.and_eq_true, beq_iff_eq] at h
      exact h
  | atomicU32Add seg w d =>
      simp only [wgslOpValidOn, decide_eq_true_eq] at h
      exact ⟨encodeLE4_len _, by unfold WgslWriteOp.footprint SliceRef.inBounds; exact decide_eq_true h⟩
  | atomicU32Xor seg w k =>
      simp only [wgslOpValidOn, decide_eq_true_eq] at h
      exact ⟨encodeLE4_len _, by unfold WgslWriteOp.footprint SliceRef.inBounds; exact decide_eq_true h⟩

private theorem wgslOpValidOn_after_write (m : Mem) (s : SliceRef) (bs : List UInt8)
    (hl : bs.length = s.len) (hb : s.inBounds m = true) (op : WgslWriteOp) :
    wgslOpValidOn (writeSegBytes m s bs) op = wgslOpValidOn m op := by
  cases op with
  | disjointSlice s2 bs2 =>
      simp only [wgslOpValidOn, SliceRef.inBounds]
      rw [writeSegBytes_preserves_seg_len m s bs hl hb]
  | atomicU32Add seg w d =>
      simp only [wgslOpValidOn]
      rw [writeSegBytes_preserves_seg_len m s bs hl hb]
  | atomicU32Xor seg w k =>
      simp only [wgslOpValidOn]
      rw [writeSegBytes_preserves_seg_len m s bs hl hb]

private theorem wgslOpPayload_after_disjoint_write (m : Mem) (s : SliceRef) (bs : List UInt8)
    (hl : bs.length = s.len) (hb : s.inBounds m = true) (op : WgslWriteOp)
    (hv : wgslOpValidOn m op = true) (hdisj : s.slicesDisjoint op.footprint = true) :
    wgslOpPayload (writeSegBytes m s bs) op = wgslOpPayload m op := by
  cases op with
  | disjointSlice _ _ => rfl
  | atomicU32Add seg w d =>
      simp only [wgslOpValidOn, decide_eq_true_eq] at hv
      simp only [wgslOpPayload]
      rw [readSegU32_writeSegBytes_disjoint m s bs seg w hl hb hv hdisj]
  | atomicU32Xor seg w k =>
      simp only [wgslOpValidOn, decide_eq_true_eq] at hv
      simp only [wgslOpPayload]
      rw [readSegU32_writeSegBytes_disjoint m s bs seg w hl hb hv hdisj]

/-- Core commutativity theorem for any two compatible `WgslWriteOp`s. -/
theorem applyWgslWriteOp_commute (m : Mem) (o1 o2 : WgslWriteOp)
    (hcompat : wgslOpsCompatible o1 o2 = true) :
    applyWgslWriteOp (applyWgslWriteOp m o1) o2 =
      applyWgslWriteOp (applyWgslWriteOp m o2) o1 := by
  have hdisj_sym : ∀ a b : SliceRef, a.slicesDisjoint b = b.slicesDisjoint a := by
    intro a b; unfold SliceRef.slicesDisjoint
    by_cases ha : a.len = 0 <;> by_cases hb : b.len = 0 <;> simp [ha, hb]
    by_cases hseg : a.seg = b.seg
    · simp [hseg, Bool.or_comm]
    · have hne : b.seg ≠ a.seg := Ne.symm hseg
      simp [hseg, hne]
  by_cases hdisj : o1.footprint.slicesDisjoint o2.footprint = true
  · rw [applyWgslWriteOp_eq, applyWgslWriteOp_eq, applyWgslWriteOp_eq, applyWgslWriteOp_eq]
    cases hv1 : wgslOpValidOn m o1 <;> cases hv2 : wgslOpValidOn m o2
    · simp [hv1, hv2]
    · obtain ⟨hl2, hb2⟩ := wgslOpValidOn_props m o2 hv2
      have hv1' : wgslOpValidOn (writeSegBytes m o2.footprint (wgslOpPayload m o2)) o1 = false := by
        rw [wgslOpValidOn_after_write m _ _ hl2 hb2 o1]; exact hv1
      simp [hv2, hv1']
    · obtain ⟨hl1, hb1⟩ := wgslOpValidOn_props m o1 hv1
      have hv2' : wgslOpValidOn (writeSegBytes m o1.footprint (wgslOpPayload m o1)) o2 = false := by
        rw [wgslOpValidOn_after_write m _ _ hl1 hb1 o2]; exact hv2
      simp [hv1, hv2']
    · obtain ⟨hl1, hb1⟩ := wgslOpValidOn_props m o1 hv1
      obtain ⟨hl2, hb2⟩ := wgslOpValidOn_props m o2 hv2
      have hv1' : wgslOpValidOn (writeSegBytes m o2.footprint (wgslOpPayload m o2)) o1 = true := by
        rw [wgslOpValidOn_after_write m _ _ hl2 hb2 o1]; exact hv1
      have hv2' : wgslOpValidOn (writeSegBytes m o1.footprint (wgslOpPayload m o1)) o2 = true := by
        rw [wgslOpValidOn_after_write m _ _ hl1 hb1 o2]; exact hv2
      have hp1' := wgslOpPayload_after_disjoint_write m o2.footprint (wgslOpPayload m o2) hl2 hb2 o1 hv1
        (by rw [hdisj_sym]; exact hdisj)
      have hp2' := wgslOpPayload_after_disjoint_write m o1.footprint (wgslOpPayload m o1) hl1 hb1 o2 hv2 hdisj
      simp only [hv1', hv2', ↓reduceIte, hp1', hp2']
      exact writeSegBytes_commute m o1.footprint o2.footprint (wgslOpPayload m o1) (wgslOpPayload m o2)
        hl1 hl2 hb1 hb2 hdisj
  · -- Non-disjoint: must be matching atomicU32Add or matching atomicU32Xor on same (seg, wordIdx)
    unfold wgslOpsCompatible at hcompat
    have hdisjF : o1.footprint.slicesDisjoint o2.footprint = false := Bool.eq_false_iff.mpr hdisj
    simp only [hdisjF, Bool.false_eq_true, ↓reduceIte] at hcompat
    cases o1 <;> cases o2
    all_goals try exact Bool.noConfusion hcompat
    · rename_i s1 w1 d1 s2 w2 d2
      have hpair := (Bool.and_eq_true _ _).mp hcompat
      have hsEq : s1 = s2 := beq_iff_eq.mp hpair.1
      have hwEq : w1 = w2 := beq_iff_eq.mp hpair.2
      subst hsEq; subst hwEq
      simp only [applyWgslWriteOp]
      by_cases h : 4 * w1 + 4 ≤ (byteList (getSeg m s1)).length
      · have h1' : 4 * w1 + 4 ≤ (byteList (getSeg (writeSegU32 m s1 w1 (readSegU32 m s1 w1 + d1)) s1)).length := by
          rw [writeSegU32, writeSegBytes_preserves_seg_len m _ _ (encodeLE4_len _)
            (by unfold SliceRef.inBounds; exact decide_eq_true h)]; exact h
        have h2' : 4 * w1 + 4 ≤ (byteList (getSeg (writeSegU32 m s1 w1 (readSegU32 m s1 w1 + d2)) s1)).length := by
          rw [writeSegU32, writeSegBytes_preserves_seg_len m _ _ (encodeLE4_len _)
            (by unfold SliceRef.inBounds; exact decide_eq_true h)]; exact h
        simp only [h, h1', h2', ↓reduceIte,
            readSegU32_writeSegU32_self m s1 w1 _ h,
            writeSegU32_writeSegU32_self m s1 w1 _ _ h]
        congr 1
        rw [BitVec.add_assoc, BitVec.add_comm d1 d2, ← BitVec.add_assoc]
      · simp only [h, ↓reduceIte]
    · rename_i s1 w1 k1 s2 w2 k2
      have hpair := (Bool.and_eq_true _ _).mp hcompat
      have hsEq : s1 = s2 := beq_iff_eq.mp hpair.1
      have hwEq : w1 = w2 := beq_iff_eq.mp hpair.2
      subst hsEq; subst hwEq
      simp only [applyWgslWriteOp]
      by_cases h : 4 * w1 + 4 ≤ (byteList (getSeg m s1)).length
      · have h1' : 4 * w1 + 4 ≤ (byteList (getSeg (writeSegU32 m s1 w1 (readSegU32 m s1 w1 ^^^ k1)) s1)).length := by
          rw [writeSegU32, writeSegBytes_preserves_seg_len m _ _ (encodeLE4_len _)
            (by unfold SliceRef.inBounds; exact decide_eq_true h)]; exact h
        have h2' : 4 * w1 + 4 ≤ (byteList (getSeg (writeSegU32 m s1 w1 (readSegU32 m s1 w1 ^^^ k2)) s1)).length := by
          rw [writeSegU32, writeSegBytes_preserves_seg_len m _ _ (encodeLE4_len _)
            (by unfold SliceRef.inBounds; exact decide_eq_true h)]; exact h
        simp only [h, h1', h2', ↓reduceIte,
            readSegU32_writeSegU32_self m s1 w1 _ h,
            writeSegU32_writeSegU32_self m s1 w1 _ _ h]
        congr 1
        rw [BitVec.xor_assoc, BitVec.xor_comm k1 k2, ← BitVec.xor_assoc]
      · simp only [h, ↓reduceIte]

private theorem foldl_commute_single (ops : List WgslWriteOp) (o : WgslWriteOp)
    (h : ∀ x ∈ ops, wgslOpsCompatible x o = true) :
    ∀ m : Mem, applyWgslWriteOp (ops.foldl applyWgslWriteOp m) o =
      ops.foldl applyWgslWriteOp (applyWgslWriteOp m o) := by
  induction ops with
  | nil => intro m; rfl
  | cons hd tl ih =>
      intro m
      simp only [List.foldl_cons]
      rw [ih (fun x hx => h x (List.mem_cons_of_mem hd hx))]
      rw [applyWgslWriteOp_commute m hd o (h hd (List.mem_cons_self ..))]

private theorem foldl_commute_lists (ops1 ops2 : List WgslWriteOp)
    (hall : ∀ o1 ∈ ops1, ∀ o2 ∈ ops2, wgslOpsCompatible o1 o2 = true) :
    ∀ m : Mem, ops2.foldl applyWgslWriteOp (ops1.foldl applyWgslWriteOp m) =
      ops1.foldl applyWgslWriteOp (ops2.foldl applyWgslWriteOp m) := by
  induction ops2 with
  | nil => intro m; rfl
  | cons hd tl ih =>
      intro m
      simp only [List.foldl_cons]
      rw [foldl_commute_single ops1 hd (fun x hx => hall x hx hd (List.mem_cons_self ..))]
      exact ih (fun o1 h1 o2 h2 => hall o1 h1 o2 (List.mem_cons_of_mem hd h2)) _

/-- Two compatible workgroup invocations commute on flat memory `Mem`. -/
theorem evalWgslWorkgroup_commute (t1 t2 : WgslWorkgroupTask)
    (hcompat : wgslTasksPairCompatible t1 t2 = true) :
    ∀ m : Mem, evalWgslWorkgroup t2 (evalWgslWorkgroup t1 m) =
      evalWgslWorkgroup t1 (evalWgslWorkgroup t2 m) := by
  unfold evalWgslWorkgroup
  apply foldl_commute_lists
  intro o1 h1 o2 h2
  exact List.all_eq_true.mp (List.all_eq_true.mp hcompat o1 h1) o2 h2

private theorem wgslDispatchStep_commute (tasks : List WgslWorkgroupTask)
    (hcompat : wgslAllTasksCompatible tasks = true) (i j : Nat) (m : Mem) :
    let step (cur : Mem) (idx : Nat) : Mem :=
      match tasks[idx]? with | some t => evalWgslWorkgroup t cur | none => cur
    step (step m i) j = step (step m j) i := by
  dsimp only
  by_cases hij : i = j
  · subst hij; rfl
  · cases hi : tasks[i]? with
    | none => rfl
    | some ti =>
      cases hj : tasks[j]? with
      | none => rfl
      | some tj =>
          have hiLt : i < tasks.length := by
            by_cases h : i < tasks.length
            · exact h
            · rw [List.getElem?_eq_none (by omega)] at hi; cases hi
          have hjLt : j < tasks.length := by
            by_cases h : j < tasks.length
            · exact h
            · rw [List.getElem?_eq_none (by omega)] at hj; cases hj
          have hpair : wgslTasksPairCompatible ti tj = true := by
            have h1 := List.all_eq_true.mp hcompat i (List.mem_range.mpr hiLt)
            have h2 := List.all_eq_true.mp h1 j (List.mem_range.mpr hjLt)
            have hne : (i == j) = false := beq_false_of_ne hij
            simp only [hne, Bool.false_eq_true, ↓reduceIte, hi, hj] at h2
            exact h2
          exact evalWgslWorkgroup_commute ti tj hpair m

/-- **Phase 20 Core Theorem (`wgsl_order_independent`)**:
    For ANY list of pairwise-compatible GPU workgroup tasks (`wgslAllTasksCompatible tasks = true`)
    and ANY two workgroup execution schedules `sched1`, `sched2 : WorkgroupSchedule`
    that are permutations of each other (`List.Perm sched1 sched2`), executing the
    dispatch in schedule `sched1` vs `sched2` produces the EXACT SAME flat memory
    `Mem` AND the EXACT SAME `stateHash`! -/
theorem wgsl_order_independent (tasks : List WgslWorkgroupTask)
    (hcompat : wgslAllTasksCompatible tasks = true)
    (sched1 sched2 : WorkgroupSchedule) (hperm : List.Perm sched1 sched2) (m : Mem) :
    evalWgslDispatch tasks sched1 m = evalWgslDispatch tasks sched2 m ∧
    stateHash (evalWgslDispatch tasks sched1 m) = stateHash (evalWgslDispatch tasks sched2 m) := by
  have hmem : ∀ s1 s2, List.Perm s1 s2 → ∀ cur,
      evalWgslDispatch tasks s1 cur = evalWgslDispatch tasks s2 cur := by
    intro s1 s2 hp
    induction hp with
    | nil => intro cur; rfl
    | cons x _ ih =>
        intro cur
        unfold evalWgslDispatch
        simp only [List.foldl_cons]
        exact ih _
    | swap x y l =>
        intro cur
        unfold evalWgslDispatch
        simp only [List.foldl_cons]
        have hc := wgslDispatchStep_commute tasks hcompat y x cur
        dsimp only at hc
        rw [hc]
    | trans _ _ ih1 ih2 =>
        intro cur
        exact Eq.trans (ih1 cur) (ih2 cur)
  have heq := hmem sched1 sched2 hperm m
  exact ⟨heq, congrArg stateHash heq⟩

/-! ## 7. `DefectM` Parallel Warp / Workgroup Ballot Lowering (`wgsl_defect_ballot_sound`) -/

/-- WGSL `subgroupAny(delta != 0#32)` hardware subgroup ballot lowering over `n` lanes. -/
def wgslSubgroupAnyBallot {X Y : Type} {eps n : Nat}
    (lanes : Fin n → DefectM X Y eps) (xs : Fin n → X) : Bool :=
  (List.finRange n).any (fun i => (lanes i).delta (xs i) != 0#32)

/-- WGSL `var<workgroup> atomicOr(&wg_ballot, delta)` fallback lowering executed in
    an arbitrary lane-arrival schedule `sched : List (Fin n)`. -/
def wgslWorkgroupAtomicOrBallot {X Y : Type} {eps n : Nat}
    (lanes : Fin n → DefectM X Y eps) (xs : Fin n → X) (sched : List (Fin n)) : BitVec 32 :=
  sched.foldl (fun acc i => acc ||| (lanes i).delta (xs i)) 0#32

private theorem foldl_or_init (l : List (BitVec 32)) (a : BitVec 32) :
    l.foldl (· ||| ·) a = a ||| l.foldl (· ||| ·) 0#32 := by
  induction l generalizing a with
  | nil => simp
  | cons d ds ih =>
      simp only [List.foldl_cons, BitVec.zero_or]
      rw [ih (a ||| d), ih d, BitVec.or_assoc]

private theorem foldl_or_eq_reduceOr (l : List (BitVec 32)) :
    l.foldl (· ||| ·) 0#32 = reduceOrBv32 l := by
  induction l with
  | nil => rfl
  | cons d ds ih =>
      simp only [List.foldl_cons, BitVec.zero_or, reduceOrBv32]
      rw [foldl_or_init ds d, ih]

/-- **WGSL `var<workgroup> atomicOr` Schedule-Invariance Theorem**:
    For ANY lane arrival permutation `sched` of `List.finRange n`, the WGSL
    `atomicOr` shared-memory ballot reduction produces the EXACT SAME 32-bit
    syndrome word as `DefectCore.warpBallot`! -/
theorem wgsl_workgroup_atomicOr_order_independent {X Y : Type} {eps n : Nat}
    (lanes : Fin n → DefectM X Y eps) (xs : Fin n → X)
    (sched : List (Fin n)) (hperm : List.Perm sched (List.finRange n)) :
    wgslWorkgroupAtomicOrBallot lanes xs sched = warpBallot lanes xs := by
  have hmap : List.Perm (sched.map (fun i => (lanes i).delta (xs i)))
      ((List.finRange n).map (fun i => (lanes i).delta (xs i))) :=
    hperm.map _
  have hfold_perm : ∀ l1 l2 : List (BitVec 32), List.Perm l1 l2 →
      ∀ acc, l1.foldl (· ||| ·) acc = l2.foldl (· ||| ·) acc := by
    intro l1 l2 hp
    induction hp with
    | nil => intro acc; rfl
    | cons x _ ih => intro acc; simp only [List.foldl_cons]; exact ih _
    | swap x y l =>
        intro acc
        simp only [List.foldl_cons]
        have hc : (acc ||| y) ||| x = (acc ||| x) ||| y := by
          rw [BitVec.or_assoc, BitVec.or_comm y x, ← BitVec.or_assoc]
        rw [hc]
    | trans _ _ ih1 ih2 => intro acc; exact Eq.trans (ih1 acc) (ih2 acc)
  have hfold_map : ∀ (ls : List (Fin n)) (acc : BitVec 32),
      ls.foldl (fun a i => a ||| (lanes i).delta (xs i)) acc =
      (ls.map (fun i => (lanes i).delta (xs i))).foldl (· ||| ·) acc := by
    intro ls
    induction ls with
    | nil => intro acc; rfl
    | cons i rest ih => intro acc; simp only [List.foldl_cons, List.map_cons]; exact ih _
  unfold wgslWorkgroupAtomicOrBallot warpBallot
  rw [hfold_map sched 0#32, hfold_perm _ _ hmap 0#32, foldl_or_eq_reduceOr]

/-- **WGSL `subgroupAny` Ballot Equivalence**:
    `subgroupAny(delta != 0) = false` iff `warpBallot = 0#32`. -/
theorem wgslSubgroupAnyBallot_eq_false_iff {X Y : Type} {eps n : Nat}
    (lanes : Fin n → DefectM X Y eps) (xs : Fin n → X) :
    wgslSubgroupAnyBallot lanes xs = false ↔ warpBallot lanes xs = 0#32 := by
  unfold wgslSubgroupAnyBallot warpBallot
  rw [reduceOrBv32_eq_zero_iff]
  constructor
  · intro h d hd
    obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hd
    have hfalse : ∀ x ∈ List.finRange n, ((lanes x).delta (xs x) != 0#32) = false := by
      intro x hx
      cases hb : ((lanes x).delta (xs x) != 0#32) with
      | false => rfl
      | true =>
          have hany : (List.finRange n).any (fun j => (lanes j).delta (xs j) != 0#32) = true :=
            List.any_eq_true.mpr ⟨x, hx, hb⟩
          rw [hany] at h; cases h
    have hbi := hfalse i hi
    simp only [bne_eq_false_iff_eq] at hbi
    exact hbi
  · intro hall
    cases hany : (List.finRange n).any (fun j => (lanes j).delta (xs j) != 0#32) with
    | false => rfl
    | true =>
        obtain ⟨i, hi, hne⟩ := List.any_eq_true.mp hany
        have hzero := hall ((lanes i).delta (xs i)) (List.mem_map.mpr ⟨i, hi, rfl⟩)
        simp [hzero] at hne

/-- Speculative WGSL `subgroupAny` ballot execution across `n` lanes:
    executes the uniform branchless fast path iff `wgslSubgroupAnyBallot = false`. -/
def wgslDefectBallotRun {X Y : Type} {eps n : Nat}
    (lanes : Fin n → DefectM X Y eps) (xs : Fin n → X) : Fin n → Y :=
  if !wgslSubgroupAnyBallot lanes xs then fun i => (lanes i).fast (xs i)
  else fun i => (lanes i).exact (xs i)

/-- Speculative WGSL `var<workgroup> atomicOr` fallback ballot execution under
    an arbitrary lane schedule `sched : List (Fin n)`. -/
def wgslWorkgroupBallotRun {X Y : Type} {eps n : Nat}
    (lanes : Fin n → DefectM X Y eps) (xs : Fin n → X) (sched : List (Fin n)) : Fin n → Y :=
  if wgslWorkgroupAtomicOrBallot lanes xs sched == 0#32 then fun i => (lanes i).fast (xs i)
  else fun i => (lanes i).exact (xs i)

/-- Lift `n` lane outputs to disjoint flat-memory slice writes so we can certify
    exact `Mem` and `stateHash` invariance directly. -/
def wgslApplyLaneOutputs {Y : Type} {n : Nat} (encode : Y → List UInt8)
    (slices : Fin n → SliceRef) (ys : Fin n → Y) (m : Mem) : Mem :=
  (List.finRange n).foldl (fun cur i =>
    let bs := encode (ys i)
    let sl := slices i
    if bs.length == sl.len && sl.inBounds cur then writeSegBytes cur sl bs else cur) m

/-- **Phase 20 Core Theorem (`wgsl_defect_ballot_sound`)**:
    Lowering `DefectM 0` (`defectWarpPar`) to EITHER WGSL `subgroupAny` OR
    `var<workgroup> atomicOr` (under ANY lane arrival schedule permutation `sched`)
    produces:
    1. Bit-for-bit identical lane outputs (`wgslDefectBallotRun` = `wgslWorkgroupBallotRun` = `exact`),
    2. Bit-for-bit identical final flat memory `Mem`, AND
    3. Identical `stateHash`! -/
theorem wgsl_defect_ballot_sound {X Y : Type} [DecidableEq Y] {n : Nat}
    (lanes : Fin n → DefectM X Y 0)
    (hlanes : ∀ i : Fin n, (lanes i).sound)
    (hdists : ∀ i : Fin n, (lanes i).dist = discreteDist)
    (xs : Fin n → X) (sched : List (Fin n)) (hperm : List.Perm sched (List.finRange n))
    (encode : Y → List UInt8) (slices : Fin n → SliceRef) (mem : Mem) :
    wgslDefectBallotRun lanes xs = (fun i => (lanes i).exact (xs i)) ∧
    wgslWorkgroupBallotRun lanes xs sched = (fun i => (lanes i).exact (xs i)) ∧
    wgslApplyLaneOutputs encode slices (wgslDefectBallotRun lanes xs) mem =
      wgslApplyLaneOutputs encode slices (fun i => (lanes i).exact (xs i)) mem ∧
    stateHash (wgslApplyLaneOutputs encode slices (wgslDefectBallotRun lanes xs) mem) =
      stateHash (wgslApplyLaneOutputs encode slices (fun i => (lanes i).exact (xs i)) mem) := by
  have hwp := (defectWarpPar_sound lanes hlanes).2 xs
  have hsub : wgslDefectBallotRun lanes xs = (fun i => (lanes i).exact (xs i)) := by
    unfold wgslDefectBallotRun
    cases hb : wgslSubgroupAnyBallot lanes xs with
    | true => rfl
    | false =>
        simp only [Bool.not_false, ↓reduceIte]
        funext i
        have hzero : warpBallot lanes xs = 0#32 := (wgslSubgroupAnyBallot_eq_false_iff lanes xs).mp hb
        have hi := (hwp hzero i).2
        rw [hdists i] at hi
        exact (discreteDist_eq_zero_iff _ _).mp (Nat.eq_zero_of_le_zero hi)
  have hwg : wgslWorkgroupBallotRun lanes xs sched = (fun i => (lanes i).exact (xs i)) := by
    unfold wgslWorkgroupBallotRun
    rw [wgsl_workgroup_atomicOr_order_independent lanes xs sched hperm]
    cases hb : (warpBallot lanes xs == 0#32) with
    | false => rfl
    | true =>
        simp only [↓reduceIte]
        funext i
        have hzero : warpBallot lanes xs = 0#32 := beq_iff_eq.mp hb
        have hi := (hwp hzero i).2
        rw [hdists i] at hi
        exact (discreteDist_eq_zero_iff _ _).mp (Nat.eq_zero_of_le_zero hi)
  refine ⟨hsub, hwg, ?_, ?_⟩
  · rw [hsub]
  · rw [hsub]

end WrelaSpec
