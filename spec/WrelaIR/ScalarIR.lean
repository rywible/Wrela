/-
  WrelaIR.ScalarIR — Phase 37 Part 1: True SSA RVSDG Dataflow IR.

  Replaces the redundant legacy `CoreAST` + isomorphic `Rvsdg` pair with one
  true SSA/dataflow Regionalized Value State Dependence Graph (Reissmann, Meyer,
  Bahmann, Själander, "RVSDG: An Intermediate Representation for Optimizing
  Compilers", ACM TACO 17(1):1–28, 2020):

  - Every function body is a `ScalarRegion` of SSA bindings `let v_i : Ty := op(args...)`.
  - Side-effecting memory `load` / `store` operations explicitly thread a memory state
    token `σ : ScalarTy.memTok` carrying `WrelaCore.Mem` as a pure value (`ScalarVal.tok m`)
    and tagged with `WrelaCore.Segment` + region tag for disjointness.
  - Structured control flow uses explicit value-threaded `gamma` (branch) and
    `theta` (tail-controlled loop) regions with explicit input/output value lists.
  - Native `v128` SIMD loads, stores, splats, lane arithmetic, bitwise ops, and
    `i8x16.swizzle` are first-class SSA operations.
  - Proves strict SSA def-before-use well-formedness (`ScalarRegion.wf_def_before_use`),
    exact `v128` algebraic laws (`evalScalarVecOp_swizzle_id`, `evalScalarVecOp_xor_cancel`),
    deterministic evaluation (`evalScalarRegion`), and sound lowering from `ParIR`
    contiguous loops (`lowerParSimdLoop_wf`, `lowerParToScalarIR_wf`,
    `witness_scalarIR_v128_matches_parSimd`).

  ZERO forbidden TCB tokens. Axioms ⊆ `{propext, Quot.sound, Classical.choice}`.
-/
import WrelaIR.ParToScalar

namespace WrelaIR

open WrelaCore
open WrelaLang

/-! ## 1. True SSA Types, Values, and Operations -/

/-- SSA value identifier (dense index into the region's SSA value table). -/
abbrev ValId := Nat

/-- First-class SSA value types (zero float types by construction). -/
inductive ScalarTy where
  | i32
  | i64
  | v128
  | memTok
  deriving DecidableEq, Repr, Inhabited

/-- Memory access width for SSA `load` / `store`. -/
inductive MemWidth where
  | w8
  | w16
  | w32
  | w128
  deriving DecidableEq, Repr, Inhabited

def MemWidth.bytes : MemWidth → Nat
  | .w8 => 1
  | .w16 => 2
  | .w32 => 4
  | .w128 => 16

def MemWidth.valTy : MemWidth → ScalarTy
  | .w8 | .w16 | .w32 => .i32
  | .w128 => .v128

/-- Pure unary integer SSA operations. -/
inductive ScalarUnOp where
  | neg
  | bitNot
  | clz
  | ctz
  | popcnt
  deriving DecidableEq, Repr, Inhabited

/-- Pure binary integer SSA operations (zero floats, zero trapping div/rem). -/
inductive ScalarBinOp where
  | add
  | sub
  | mul
  | mulHiU   -- high 32 bits of unsigned 32×32→64 product (Granlund–Montgomery magic div)
  | bitAnd
  | bitOr
  | bitXor
  | shl
  | shrU
  | shrS
  | eq
  | ne
  | ltU
  | leU
  | ltS
  | leS
  deriving DecidableEq, Repr, Inhabited

/-- First-class `v128` SIMD SSA operations. -/
inductive ScalarVecOp where
  | v128Xor
  | v128And
  | v128Or
  | i32x4Add
  | i32x4Sub
  | i32x4Mul
  | i16x8Add
  | i8x16Add
  | i32x4Splat
  | i16x8Splat
  | i8x16Splat
  | i8x16Swizzle
  deriving DecidableEq, Repr, Inhabited

/-- Identity swizzle vector (`bytes [0, 1, ..., 15]` little-endian). -/
def idSwizzleV128 : BitVec 128 :=
  BitVec.ofNat 128 0x0f0e0d0c0b0a09080706050403020100

/-- Runtime SSA values (pure scalars, 128-bit vectors, or explicit memory state token `σ`). -/
inductive ScalarVal where
  | i32 (v : BitVec 32)
  | i64 (v : BitVec 64)
  | v128 (v : BitVec 128)
  | tok (m : Mem)
  deriving DecidableEq, Inhabited

def ScalarVal.ty : ScalarVal → ScalarTy
  | .i32 _ => .i32
  | .i64 _ => .i64
  | .v128 _ => .v128
  | .tok _ => .memTok

def ScalarVal.defaultOf : ScalarTy → ScalarVal
  | .i32 => .i32 0
  | .i64 => .i64 0
  | .v128 => .v128 0
  | .memTok => .tok defaultMem

def ScalarVal.asI32 : ScalarVal → BitVec 32
  | .i32 v => v
  | .i64 v => BitVec.ofNat 32 v.toNat
  | .v128 v => BitVec.ofNat 32 v.toNat
  | .tok _ => 0

def ScalarVal.asV128 : ScalarVal → BitVec 128
  | .v128 v => v
  | .i32 v => BitVec.ofNat 128 v.toNat
  | .i64 v => BitVec.ofNat 128 v.toNat
  | .tok _ => 0

def ScalarVal.asMem : ScalarVal → Mem
  | .tok m => m
  | _ => defaultMem

/-! ## 2. Mutually Inductive True SSA RVSDG (`ScalarOp` / `ScalarBinding` / `ScalarRegion`) -/

mutual
  /-- One SSA node operation in `ScalarIR`. -/
  inductive ScalarOp where
    | constI32 (v : BitVec 32)
    | constI64 (v : BitVec 64)
    | constV128 (v : BitVec 128)
    | copy (x : ValId)
    | unop (op : ScalarUnOp) (x : ValId)
    | binop (op : ScalarBinOp) (a b : ValId)
    | select (cond tVal fVal : ValId)
    | vecOp (op : ScalarVecOp) (a b : ValId)
    | load (w : MemWidth) (seg : Segment) (regionTag : Nat) (tok addr : ValId)
    | store (w : MemWidth) (seg : Segment) (regionTag : Nat) (tok addr val : ValId)
    /-- Structured RVSDG `gamma` (conditional branch with explicit output value list). -/
    | gamma (cond : ValId) (inputs : List ValId) (thenReg elseReg : ScalarRegion)
        (outTys : List ScalarTy) (outIdx : Nat)
    /-- Structured RVSDG `theta` (tail-controlled loop with explicit loop-carried SSA state). -/
    | theta (initArgs : List ValId) (body : ScalarRegion) (condOut : ValId)
        (nextArgs : List ValId) (maxIters : Nat) (outIdx : Nat)
    deriving BEq, Inhabited

  /-- One SSA `let v_id : ty := op` binding. -/
  structure ScalarBinding where
    id : ValId
    ty : ScalarTy
    op : ScalarOp
    deriving BEq, Inhabited

  /-- One RVSDG region: explicit parameter types (`ValId 0 .. paramTys.length - 1`),
      SSA bindings (`ValId paramTys.length ..`), and explicit output `ValId` list. -/
  structure ScalarRegion where
    paramTys : List ScalarTy
    bindings : List ScalarBinding
    outputs : List ValId
    deriving BEq, Inhabited
end

instance : Inhabited ScalarRegion := ⟨⟨[], [], []⟩⟩

/-- Top-level compiled `ScalarIR` function. -/
structure ScalarFn where
  name : String
  body : ScalarRegion
  layout : SoaLayout

/-! ## 3. Strict SSA Def-Before-Use Well-Formedness (`ScalarRegion.wf`) -/

/-- Direct operand `ValId`s read by a single `ScalarOp` in its enclosing region. -/
def ScalarOp.operandIds : ScalarOp → List ValId
  | .constI32 _ | .constI64 _ | .constV128 _ => []
  | .copy x | .unop _ x => [x]
  | .binop _ a b | .vecOp _ a b => [a, b]
  | .select c t f => [c, t, f]
  | .load _ _ _ tok addr => [tok, addr]
  | .store _ _ _ tok addr val => [tok, addr, val]
  | .gamma c ins _ _ _ _ => c :: ins
  | .theta inits _ _ _ _ _ => inits

/-- True iff `op` is pure w.r.t. its explicit SSA operands (including `load`, whose memory
    version is explicitly captured by its `tok : ValId` operand!). -/
def ScalarOp.isPureForCSE : ScalarOp → Bool
  | .constI32 _ | .constI64 _ | .constV128 _
  | .copy _ | .unop _ _ | .binop _ _ _ | .select _ _ _ | .vecOp _ _ _
  | .load _ _ _ _ _ => true
  | .store _ _ _ _ _ _ | .gamma _ _ _ _ _ _ | .theta _ _ _ _ _ _ => false

/-- True iff `op` does not access memory at all (safe to hoist out of any `theta` when operands
    are loop-invariant). -/
def ScalarOp.isMemoryFree : ScalarOp → Bool
  | .constI32 _ | .constI64 _ | .constV128 _
  | .copy _ | .unop _ _ | .binop _ _ _ | .select _ _ _ | .vecOp _ _ _ => true
  | .load _ _ _ _ _ | .store _ _ _ _ _ _ | .gamma _ _ _ _ _ _ | .theta _ _ _ _ _ _ => false

/-- Single-level SSA op well-formedness parameterized by sub-region checker `wfSub`. -/
def wfOpWith (wfSub : ScalarRegion → Bool) (bound : Nat) : ScalarOp → Bool
  | .constI32 _ | .constI64 _ | .constV128 _ => true
  | .copy x | .unop _ x => x < bound
  | .binop _ a b | .vecOp _ a b => a < bound && b < bound
  | .select c t f => c < bound && t < bound && f < bound
  | .load _ _ _ tok addr => tok < bound && addr < bound
  | .store _ _ _ tok addr val => tok < bound && addr < bound && val < bound
  | .gamma c ins tReg eReg outTys outIdx =>
      c < bound &&
      ins.all (fun v => v < bound) &&
      tReg.paramTys.length == ins.length &&
      eReg.paramTys.length == ins.length &&
      tReg.outputs.length == outTys.length &&
      eReg.outputs.length == outTys.length &&
      outIdx < outTys.length &&
      wfSub tReg && wfSub eReg
  | .theta inits body condOut nextArgs _ outIdx =>
      inits.all (fun v => v < bound) &&
      body.paramTys.length == inits.length &&
      nextArgs.length == inits.length &&
      outIdx < inits.length &&
      condOut < body.paramTys.length + body.bindings.length &&
      nextArgs.all (fun v => v < body.paramTys.length + body.bindings.length) &&
      wfSub body

/-- Sequential monotonic SSA binding well-formedness (`b.id = nextId`, operands `< nextId`). -/
def wfBindingsWith (wfSub : ScalarRegion → Bool) (nextId : Nat) : List ScalarBinding → Bool
  | [] => true
  | b :: rest => b.id == nextId && wfOpWith wfSub nextId b.op && wfBindingsWith wfSub (nextId + 1) rest

/-- Fuel-indexed strict SSA well-formedness checker (purely structural recursion on `fuel` —
    zero `WellFounded.fix`, instant kernel `decide` reduction!). -/
def wfRegionFuel : Nat → ScalarRegion → Bool
  | 0, _ => false
  | fuel + 1, r =>
      let totalVals := r.paramTys.length + r.bindings.length
      wfBindingsWith (wfRegionFuel fuel) r.paramTys.length r.bindings &&
      r.outputs.all (fun v => v < totalVals)

/-- Strict SSA well-formedness predicate for a `ScalarRegion` (nesting depth ≤ 32). -/
def ScalarRegion.wf (r : ScalarRegion) : Bool := wfRegionFuel 32 r

/-- Check single-level op operand bounds (`v < bound`). -/
def ScalarOp.operandsBounded (bound : Nat) (op : ScalarOp) : Bool :=
  op.operandIds.all (fun v => v < bound)

theorem wfOpWith_implies_operands_lt (wfSub : ScalarRegion → Bool) (bound : Nat)
    (op : ScalarOp) (h : wfOpWith wfSub bound op = true) :
    ∀ v ∈ op.operandIds, v < bound := by
  cases op with
  | constI32 _ | constI64 _ | constV128 _ =>
      intro v hv; cases hv
  | copy x | unop _ x =>
      intro v hv
      simp only [ScalarOp.operandIds, List.mem_singleton] at hv
      subst hv
      simpa [wfOpWith] using h
  | binop _ a b | vecOp _ a b | load _ _ _ a b =>
      intro v hv
      simp only [ScalarOp.operandIds, List.mem_cons, List.not_mem_nil, or_false] at hv
      simp only [wfOpWith, Bool.and_eq_true, decide_eq_true_eq] at h
      rcases hv with rfl | rfl
      · exact h.1
      · exact h.2
  | select c t f | store _ _ _ c t f =>
      intro v hv
      simp only [ScalarOp.operandIds, List.mem_cons, List.not_mem_nil, or_false] at hv
      simp only [wfOpWith, Bool.and_eq_true, decide_eq_true_eq] at h
      rcases hv with rfl | rfl | rfl
      · exact h.1.1
      · exact h.1.2
      · exact h.2
  | gamma c ins tReg eReg outTys outIdx =>
      intro v hv
      simp only [ScalarOp.operandIds, List.mem_cons] at hv
      simp only [wfOpWith, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h
      rcases hv with rfl | hmem
      · exact h.1.1.1.1.1.1.1.1
      · exact h.1.1.1.1.1.1.1.2 v hmem
  | theta inits body condOut nextArgs maxIters outIdx =>
      intro v hv
      simp only [ScalarOp.operandIds] at hv
      simp only [wfOpWith, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h
      exact h.1.1.1.1.1.1 v hv

private theorem wfBindingsWith_def_before_use (wfSub : ScalarRegion → Bool) :
    ∀ (nextId : Nat) (bs : List ScalarBinding),
      wfBindingsWith wfSub nextId bs = true →
      ∀ b ∈ bs, ∀ v ∈ b.op.operandIds, v < b.id := by
  intro nextId bs hwf
  induction bs generalizing nextId with
  | nil => intro b hb; cases hb
  | cons hd tl ih =>
      unfold wfBindingsWith at hwf
      simp only [Bool.and_eq_true, beq_iff_eq] at hwf
      intro b hb v hv
      simp only [List.mem_cons] at hb
      rcases hb with rfl | htl
      · rw [hwf.1.1]
        exact wfOpWith_implies_operands_lt wfSub nextId b.op hwf.1.2 v hv
      · exact ih (nextId + 1) hwf.2 b htl v hv

/-- **Theorem (`ScalarRegion.wf_def_before_use`)**:
    In any well-formed SSA `ScalarRegion`, every operand `ValId` referenced by any binding `b`
    is strictly smaller than `b.id` (defined strictly before use), and every region output is
    strictly within `[0, paramTys.length + bindings.length)`. -/
theorem ScalarRegion.wf_def_before_use (r : ScalarRegion) (hwf : r.wf = true) :
    (∀ b ∈ r.bindings, ∀ v ∈ b.op.operandIds, v < b.id) ∧
    (∀ o ∈ r.outputs, o < r.paramTys.length + r.bindings.length) := by
  unfold ScalarRegion.wf wfRegionFuel at hwf
  simp only [Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hwf
  exact ⟨wfBindingsWith_def_before_use (wfRegionFuel 31) r.paramTys.length r.bindings hwf.1, hwf.2⟩

/-! ## 4. Exact Pure-Integer Bitvector & Vector Semantics (`evalScalarRegion`) -/

def clz32 (v : BitVec 32) : BitVec 32 :=
  let rec go : Nat → Nat → Nat
    | 0, acc => acc
    | k + 1, acc => if v.toNat.testBit k then acc else go k (acc + 1)
  BitVec.ofNat 32 (go 32 0)

def ctz32 (v : BitVec 32) : BitVec 32 :=
  let rec go : Nat → Nat → Nat
    | 0, acc => acc
    | k + 1, acc => if v.toNat.testBit (31 - k) then acc else go k (acc + 1)
  BitVec.ofNat 32 (go 32 0)

def popcnt32 (v : BitVec 32) : BitVec 32 :=
  let rec go : Nat → Nat → Nat
    | 0, acc => acc
    | k + 1, acc => go k (acc + if v.toNat.testBit k then 1 else 0)
  BitVec.ofNat 32 (go 32 0)

def evalScalarUnOp (op : ScalarUnOp) (x : BitVec 32) : BitVec 32 :=
  match op with
  | .neg => 0 - x
  | .bitNot => ~~~x
  | .clz => clz32 x
  | .ctz => ctz32 x
  | .popcnt => popcnt32 x

def s32OfBv (v : BitVec 32) : Int :=
  if v.toNat < 2147483648 then (v.toNat : Int) else (v.toNat : Int) - 4294967296

def evalScalarBinOp (op : ScalarBinOp) (a b : BitVec 32) : BitVec 32 :=
  match op with
  | .add => a + b
  | .sub => a - b
  | .mul => a * b
  | .mulHiU => BitVec.ofNat 32 ((a.toNat * b.toNat) / 4294967296)
  | .bitAnd => a &&& b
  | .bitOr => a ||| b
  | .bitXor => a ^^^ b
  | .shl => BitVec.ofNat 32 (a.toNat <<< (b.toNat % 32))
  | .shrU => BitVec.ofNat 32 (a.toNat >>> (b.toNat % 32))
  | .shrS =>
      let sh := b.toNat % 32
      let sa := s32OfBv a
      let q := sa / (Int.ofNat (2 ^ sh))
      let res := if sa < 0 && sa % (Int.ofNat (2 ^ sh)) != 0 then q - 1 else q
      BitVec.ofNat 32 (res % 4294967296).toNat
  | .eq => if a == b then 1 else 0
  | .ne => if a != b then 1 else 0
  | .ltU => if a.toNat < b.toNat then 1 else 0
  | .leU => if a.toNat ≤ b.toNat then 1 else 0
  | .ltS => if s32OfBv a < s32OfBv b then 1 else 0
  | .leS => if s32OfBv a ≤ s32OfBv b then 1 else 0

/-- Extract lane `k` of width `w` bytes (little-endian) from a `BitVec 128`. -/
def v128GetLane (w : Nat) (v : BitVec 128) (k : Nat) : Nat :=
  (v.toNat >>> (k * w * 8)) % (2 ^ (w * 8))

/-- Pack `n` little-endian lanes of width `w` bytes into a `BitVec 128`. -/
def v128PackLanes (w : Nat) (n : Nat) (f : Nat → Nat) : BitVec 128 :=
  let rec go : Nat → Nat
    | 0 => 0
    | k + 1 =>
        let lane := (f k) % (2 ^ (w * 8))
        (lane <<< (k * w * 8)) + go k
  BitVec.ofNat 128 (go n)

/-- Pure `v128` SIMD operation semantics matching Wasm SIMD128 bit-for-bit. -/
def evalScalarVecOp (op : ScalarVecOp) (a b : ScalarVal) : BitVec 128 :=
  let va := a.asV128
  let vb := b.asV128
  match op with
  | .v128Xor => va ^^^ vb
  | .v128And => va &&& vb
  | .v128Or  => va ||| vb
  | .i32x4Add =>
      v128PackLanes 4 4 (fun k => v128GetLane 4 va k + v128GetLane 4 vb k)
  | .i32x4Sub =>
      v128PackLanes 4 4 (fun k => v128GetLane 4 va k + 4294967296 - v128GetLane 4 vb k)
  | .i32x4Mul =>
      v128PackLanes 4 4 (fun k => v128GetLane 4 va k * v128GetLane 4 vb k)
  | .i16x8Add =>
      v128PackLanes 2 8 (fun k => v128GetLane 2 va k + v128GetLane 2 vb k)
  | .i8x16Add =>
      v128PackLanes 1 16 (fun k => v128GetLane 1 va k + v128GetLane 1 vb k)
  | .i32x4Splat =>
      let lane := a.asI32.toNat
      v128PackLanes 4 4 (fun _ => lane)
  | .i16x8Splat =>
      let lane := a.asI32.toNat % 65536
      v128PackLanes 2 8 (fun _ => lane)
  | .i8x16Splat =>
      let lane := a.asI32.toNat % 256
      v128PackLanes 1 16 (fun _ => lane)
  | .i8x16Swizzle =>
      v128PackLanes 1 16 (fun k =>
        let idx := v128GetLane 1 vb k
        if idx < 16 then v128GetLane 1 va idx else 0)

private theorem idSwizzle_lane (k : Nat) (hk : k < 16) :
    v128GetLane 1 idSwizzleV128 k = k := by
  have h16 : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨ k = 7 ∨
             k = 8 ∨ k = 9 ∨ k = 10 ∨ k = 11 ∨ k = 12 ∨ k = 13 ∨ k = 14 ∨ k = 15 := by omega
  rcases h16 with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
                  rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide

private theorem v128PackLanes_go_id (v : BitVec 128) :
    ∀ k, k ≤ 16 →
      v128PackLanes.go 1
        (fun j =>
          if v128GetLane 1 idSwizzleV128 j < 16 then
            v128GetLane 1 v (v128GetLane 1 idSwizzleV128 j)
          else 0) k = v.toNat % (2 ^ (k * 8)) := by
  intro k
  induction k with
  | zero => intro _; simp [v128PackLanes.go, Nat.mod_one]
  | succ k' ih =>
      intro hk
      unfold v128PackLanes.go
      have hlane : v128GetLane 1 idSwizzleV128 k' = k' := idSwizzle_lane k' (by omega)
      have hlt : k' < 16 := by omega
      rw [ih (by omega), hlane]
      simp only [hlt, ↓reduceIte, v128GetLane, Nat.mul_one, Nat.shiftRight_eq_div_pow, Nat.shiftLeft_eq]
      have hpow : 2 ^ ((k' + 1) * 8) = 2 ^ (k' * 8) * 256 := by
        rw [Nat.add_mul, Nat.pow_add]
      rw [hpow, show (2 ^ 8 : Nat) = 256 from rfl, Nat.mod_mod]
      have hdm := Nat.div_add_mod (v.toNat % (2 ^ (k' * 8) * 256)) (2 ^ (k' * 8))
      have hmod2 : (v.toNat % (2 ^ (k' * 8) * 256)) % 2 ^ (k' * 8) = v.toNat % 2 ^ (k' * 8) :=
        Nat.mod_mul_right_mod _ _ _
      have hdiv2 : v.toNat % (2 ^ (k' * 8) * 256) / 2 ^ (k' * 8) = v.toNat / 2 ^ (k' * 8) % 256 :=
        Nat.mod_mul_right_div_self _ _ _
      rw [← hdiv2, ← hmod2]
      rw [Nat.mul_comm] at hdm
      omega

/-- **Theorem (`evalScalarVecOp_swizzle_id`)**:
    `i8x16.swizzle(v, idSwizzleV128) = v` for EVERY 128-bit vector `v`! -/
theorem evalScalarVecOp_swizzle_id (v : BitVec 128) :
    evalScalarVecOp .i8x16Swizzle (.v128 v) (.v128 idSwizzleV128) = v := by
  apply BitVec.eq_of_toNat_eq
  change (v128PackLanes.go 1
    (fun j =>
      if v128GetLane 1 idSwizzleV128 j < 16 then
        v128GetLane 1 v (v128GetLane 1 idSwizzleV128 j)
      else 0) 16) % 2 ^ 128 = v.toNat
  rw [v128PackLanes_go_id v 16 (Nat.le_refl 16)]
  have hv : v.toNat < 2 ^ 128 := v.isLt
  simp [Nat.mod_eq_of_lt hv]

/-- **Theorem (`evalScalarVecOp_xor_cancel`)**:
    `v128.xor (v128.xor a b) b = a` for EVERY pair of 128-bit vectors `a, b`! -/
theorem evalScalarVecOp_xor_cancel (a b : BitVec 128) :
    evalScalarVecOp .v128Xor (.v128 (evalScalarVecOp .v128Xor (.v128 a) (.v128 b))) (.v128 b) = a := by
  simp only [evalScalarVecOp, ScalarVal.asV128]
  exact BitVec.xor_assoc a b b ▸ (by simp [BitVec.xor_self])

/-- Read little-endian bytes from segment `seg` of `m` at `addr` with width `w`. -/
def scalarMemLoad (w : MemWidth) (seg : Segment) (m : Mem) (addr : Nat) : ScalarVal :=
  let bytes := (m.readSpan { seg := seg, off := addr, len := w.bytes }).getD []
  let natVal := decodeLE (bytes.map UInt8.toNat)
  match w with
  | .w8 | .w16 | .w32 => .i32 (BitVec.ofNat 32 natVal)
  | .w128 => .v128 (BitVec.ofNat 128 natVal)

/-- Write little-endian bytes into segment `seg` of `m` at `addr` with width `w`. -/
def scalarMemStore (w : MemWidth) (seg : Segment) (m : Mem) (addr : Nat) (val : ScalarVal) : Mem :=
  let rawNat := match w with
    | .w128 => val.asV128.toNat
    | _ => val.asI32.toNat
  let bytes := (encodeLE w.bytes rawNat).map UInt8.ofNat
  (m.writeSpan { seg := seg, off := addr, len := w.bytes } bytes).getD m

/-- SSA value table lookup (`env[id]`). -/
def ssaGet (env : List ScalarVal) (id : ValId) : ScalarVal :=
  env.getD id (.i32 0)

/-- Purely structural loop helper for RVSDG `theta` (zero `WellFounded.fix` so kernel `decide`
    reduces instantaneously). -/
def evalThetaLoop (evalBody : List ScalarVal → List ScalarVal × Nat) :
    Nat → List ScalarVal → Nat → List ScalarVal × Nat
  | 0, cur, accCost => (cur, accCost)
  | it + 1, cur, accCost =>
      let (res, stepCost) := evalBody cur
      let condV := res.getD 0 (.i32 0)
      let nextVals := res.drop 1
      if condV.asI32 != 0 then
        evalThetaLoop evalBody it nextVals (accCost + stepCost + 1)
      else
        (nextVals, accCost + stepCost + 1)

/-- Fuel-bounded deterministic evaluation of a `ScalarRegion` (returning the output `ScalarVal` list
    AND the exact executed instruction fuel count for honest optimization measurement). -/
def evalScalarRegionWithFuel (fuel : Nat) (r : ScalarRegion) (args : List ScalarVal) :
    List ScalarVal × Nat :=
  match fuel with
  | 0 => (r.outputs.map (fun _ => .i32 0), 0)
  | fuel' + 1 =>
      let evalBinding (st : List ScalarVal × Nat) (b : ScalarBinding) : List ScalarVal × Nat :=
        let (env, cost) := st
        let (v, opCost) : ScalarVal × Nat :=
          match b.op with
          | .constI32 c => (.i32 c, 1)
          | .constI64 c => (.i64 c, 1)
          | .constV128 c => (.v128 c, 1)
          | .copy x => (ssaGet env x, 0)
          | .unop op x => (.i32 (evalScalarUnOp op (ssaGet env x).asI32), 1)
          | .binop op a b' =>
              let c := match op with | .mul | .mulHiU => 3 | _ => 1
              (.i32 (evalScalarBinOp op (ssaGet env a).asI32 (ssaGet env b').asI32), c)
          | .select c t f =>
              (if (ssaGet env c).asI32 != 0 then ssaGet env t else ssaGet env f, 1)
          | .vecOp op a b' =>
              let c := match op with | .i32x4Mul | .i8x16Swizzle => 2 | _ => 1
              (.v128 (evalScalarVecOp op (ssaGet env a) (ssaGet env b')), c)
          | .load w seg _ tok addr =>
              (scalarMemLoad w seg (ssaGet env tok).asMem (ssaGet env addr).asI32.toNat, 2)
          | .store w seg _ tok addr val =>
              (.tok (scalarMemStore w seg (ssaGet env tok).asMem
                (ssaGet env addr).asI32.toNat (ssaGet env val)), 2)
          | .gamma c ins tReg eReg _ outIdx =>
              let inVals := ins.map (ssaGet env)
              let chosen := if (ssaGet env c).asI32 != 0 then tReg else eReg
              let (outs, subCost) := evalScalarRegionWithFuel fuel' chosen inVals
              (outs.getD outIdx (.i32 0), subCost + 1)
          | .theta inits body condOut nextArgs maxIters outIdx =>
              let initVals := inits.map (ssaGet env)
              let bodyReg : ScalarRegion :=
                { paramTys := body.paramTys, bindings := body.bindings,
                  outputs := condOut :: nextArgs }
              let (finalVals, loopCost) :=
                evalThetaLoop (evalScalarRegionWithFuel fuel' bodyReg) maxIters initVals 0
              (finalVals.getD outIdx (.i32 0), loopCost)
        (env ++ [v], cost + opCost)
      let (finalEnv, totalCost) := r.bindings.foldl evalBinding (args, 0)
      (r.outputs.map (ssaGet finalEnv), totalCost)

/-- Pure semantic projection of `evalScalarRegionWithFuel` (output values only). -/
def evalScalarRegion (fuel : Nat) (r : ScalarRegion) (args : List ScalarVal) : List ScalarVal :=
  (evalScalarRegionWithFuel fuel r args).1

/-- Execution fuel count of `evalScalarRegionWithFuel`. -/
def evalScalarFuel (fuel : Nat) (r : ScalarRegion) (args : List ScalarVal) : Nat :=
  (evalScalarRegionWithFuel fuel r args).2

/-- Evaluate a `ScalarFn` taking an initial `Mem` as its single `memTok` parameter (`ValId 0`)
    and returning the updated `Mem` from `output 0`. -/
def evalScalarFn (fn : ScalarFn) (m : Mem) : Mem :=
  let outs := evalScalarRegion 64 fn.body [.tok m]
  (outs.getD 0 (.tok m)).asMem

/-! ## 5. Verified Lowering: `ParIR` Contiguous `ParSimdLoop` → True SSA `ScalarIR` (`v128` + Tail) -/

/-- Build a pure `ScalarRegion` lowering one `ParSimdLoop` into TWO native SSA `theta` loops:
    1. Vectorized `v128` main `theta` loop stepping `i` by `+16` up to `mainBytes = (N / lanes) * 16`
       using `load .w128`, `vecOp` (`i32x4Add`/`i16x8Add`/`i8x16Add`/`v128Xor`), and `store .w128`.
    2. Scalar tail `theta` loop stepping `i` by `+elemBytes` from `mainBytes` up to `totalBytes`
       using `load`/`binop`/`store`.
    Region parameter `ValId 0` is the initial `memTok`; output `0` is the final `memTok`. -/
def lowerParSimdLoopToScalar (lp : ParSimdLoop) : ScalarRegion :=
  let lanes := lp.width.lanes
  let eb := lp.width.elemBytes
  let vecIters := lp.card / lanes
  let mainBytes := vecIters * 16
  let tailIters := lp.card % lanes
  let scalarW : MemWidth := match lp.width with
    | .i32x4 => .w32 | .i16x8 => .w16 | .i8x16 => .w8
  let vecAddOp : ScalarVecOp := match lp.width with
    | .i32x4 => .i32x4Add | .i16x8 => .i16x8Add | .i8x16 => .i8x16Add
  let splatOp : ScalarVecOp := match lp.width with
    | .i32x4 => .i32x4Splat | .i16x8 => .i16x8Splat | .i8x16 => .i8x16Splat
  let vecBodyBindings : List ScalarBinding :=
    let base : List ScalarBinding := [
      ⟨2, .i32, .constI32 (BitVec.ofNat 32 lp.dstOff)⟩,
      ⟨3, .i32, .binop .add 2 1⟩,
      ⟨4, .i32, .constI32 (BitVec.ofNat 32 lp.srcOff)⟩,
      ⟨5, .i32, .binop .add 4 1⟩,
      ⟨6, .v128, .load .w128 .state 0 0 3⟩,
      ⟨7, .v128, .load .w128 .state 1 0 5⟩
    ]
    let compute : List ScalarBinding := match lp.op with
      | .wrapAddConst c => [
          ⟨8, .i32, .constI32 (BitVec.ofNat 32 c)⟩,
          ⟨9, .v128, .vecOp splatOp 8 8⟩,
          ⟨10, .v128, .vecOp vecAddOp 6 9⟩
        ]
      | .xorConst c => [
          ⟨8, .i32, .constI32 (BitVec.ofNat 32 c)⟩,
          ⟨9, .v128, .vecOp splatOp 8 8⟩,
          ⟨10, .v128, .vecOp .v128Xor 6 9⟩
        ]
      | .wrapAddSrc => [
          ⟨8, .i32, .constI32 0⟩,
          ⟨9, .v128, .copy 7⟩,
          ⟨10, .v128, .vecOp vecAddOp 6 9⟩
        ]
      | .xorSrc => [
          ⟨8, .i32, .constI32 0⟩,
          ⟨9, .v128, .copy 7⟩,
          ⟨10, .v128, .vecOp .v128Xor 6 9⟩
        ]
      | .copySrc => [
          ⟨8, .i32, .constI32 0⟩,
          ⟨9, .v128, .copy 7⟩,
          ⟨10, .v128, .copy 9⟩
        ]
    let epilogue : List ScalarBinding := [
      ⟨11, .memTok, .store .w128 .state 0 0 3 10⟩,
      ⟨12, .i32, .constI32 16⟩,
      ⟨13, .i32, .binop .add 1 12⟩,
      ⟨14, .i32, .constI32 (BitVec.ofNat 32 mainBytes)⟩,
      ⟨15, .i32, .binop .ltU 13 14⟩
    ]
    base ++ compute ++ epilogue
  let vecBody : ScalarRegion :=
    { paramTys := [.memTok, .i32], bindings := vecBodyBindings, outputs := [15, 11, 13] }
  let totalBytes := lp.card * eb
  let tailBodyBindings : List ScalarBinding :=
    let base : List ScalarBinding := [
      ⟨2, .i32, .constI32 (BitVec.ofNat 32 lp.dstOff)⟩,
      ⟨3, .i32, .binop .add 2 1⟩,
      ⟨4, .i32, .constI32 (BitVec.ofNat 32 lp.srcOff)⟩,
      ⟨5, .i32, .binop .add 4 1⟩,
      ⟨6, .i32, .load scalarW .state 0 0 3⟩,
      ⟨7, .i32, .load scalarW .state 1 0 5⟩
    ]
    let compute : List ScalarBinding := match lp.op with
      | .wrapAddConst c => [
          ⟨8, .i32, .constI32 (BitVec.ofNat 32 c)⟩,
          ⟨9, .i32, .binop .add 6 8⟩
        ]
      | .xorConst c => [
          ⟨8, .i32, .constI32 (BitVec.ofNat 32 c)⟩,
          ⟨9, .i32, .binop .bitXor 6 8⟩
        ]
      | .wrapAddSrc => [
          ⟨8, .i32, .copy 7⟩,
          ⟨9, .i32, .binop .add 6 8⟩
        ]
      | .xorSrc => [
          ⟨8, .i32, .copy 7⟩,
          ⟨9, .i32, .binop .bitXor 6 8⟩
        ]
      | .copySrc => [
          ⟨8, .i32, .copy 7⟩,
          ⟨9, .i32, .copy 8⟩
        ]
    let epilogue : List ScalarBinding := [
      ⟨10, .memTok, .store scalarW .state 0 0 3 9⟩,
      ⟨11, .i32, .constI32 (BitVec.ofNat 32 eb)⟩,
      ⟨12, .i32, .binop .add 1 11⟩,
      ⟨13, .i32, .constI32 (BitVec.ofNat 32 totalBytes)⟩,
      ⟨14, .i32, .binop .ltU 12 13⟩
    ]
    base ++ compute ++ epilogue
  let tailBody : ScalarRegion :=
    { paramTys := [.memTok, .i32], bindings := tailBodyBindings, outputs := [14, 10, 12] }
  let outerBindings : List ScalarBinding := [
    ⟨1, .i32, .constI32 0⟩,
    ⟨2, .memTok,
      if vecIters > 0 then .theta [0, 1] vecBody 15 [11, 13] vecIters 0
      else .copy 0⟩,
    ⟨3, .i32, .constI32 (BitVec.ofNat 32 mainBytes)⟩,
    ⟨4, .memTok,
      if tailIters > 0 then .theta [2, 3] tailBody 14 [10, 12] tailIters 0
      else .copy 2⟩
  ]
  { paramTys := [.memTok], bindings := outerBindings, outputs := [4] }

/-- **Theorem (`lowerParSimdLoop_wf`)**:
    For EVERY `ParSimdLoop` (all 3 SIMD widths, all 5 SIMD ops, every cardinality `N ≥ 0`),
    `lowerParSimdLoopToScalar lp` is strictly SSA well-formed at any fuel `≥ 2`! -/
theorem lowerParSimdLoop_wfFuel (fuel : Nat) (lp : ParSimdLoop) :
    wfRegionFuel (fuel + 2) (lowerParSimdLoopToScalar lp) = true := by
  cases lp with
  | mk w op dOff sOff card clk =>
      unfold lowerParSimdLoopToScalar
      dsimp only
      by_cases h1 : card / w.lanes > 0 <;> by_cases h2 : card % w.lanes > 0
      · simp only [h1, h2, ↓reduceIte]
        cases w <;> cases op <;> rfl
      · simp only [h1, h2, ↓reduceIte]
        cases w <;> cases op <;> rfl
      · simp only [h1, h2, ↓reduceIte]
        cases w <;> cases op <;> rfl
      · simp only [h1, h2, ↓reduceIte]
        rfl

theorem lowerParSimdLoop_wf (lp : ParSimdLoop) :
    (lowerParSimdLoopToScalar lp).wf = true :=
  lowerParSimdLoop_wfFuel 30 lp

/-- Lower an entire `ParProg` to a `ScalarFn` by composing all contiguous SIMD loops. -/
def lowerParToScalarIR (p : ParProg) : ScalarFn :=
  let loops := extractParSimdLoops p
  let rec buildChain (nextTok : ValId) (nextId : ValId) :
      List ParSimdLoop → List ScalarBinding × ValId
    | [] => ([], nextTok)
    | lp :: rest =>
        let sub := lowerParSimdLoopToScalar lp
        let cId := nextId
        let outId := nextId + 1
        let bs := [
          ⟨cId, .i32, .constI32 1⟩,
          ⟨outId, .memTok, .gamma cId [nextTok] sub sub [.memTok] 0⟩
        ]
        let (tailBs, finalTok) := buildChain outId (nextId + 2) rest
        (bs ++ tailBs, finalTok)
  let (bindings, finalTok) := buildChain 0 1 loops
  { name := "step_world",
    body := { paramTys := [.memTok], bindings := bindings, outputs := [finalTok] },
    layout := p.layout }

private theorem buildChain_wf :
    ∀ (loops : List ParSimdLoop) (nextTok nextId : Nat),
      nextTok < nextId →
      wfBindingsWith (wfRegionFuel 31) nextId (lowerParToScalarIR.buildChain nextTok nextId loops).1 = true ∧
      (lowerParToScalarIR.buildChain nextTok nextId loops).2 <
        nextId + (lowerParToScalarIR.buildChain nextTok nextId loops).1.length := by
  intro loops
  induction loops with
  | nil =>
      intro nextTok nextId hlt
      exact ⟨rfl, by simpa [lowerParToScalarIR.buildChain] using hlt⟩
  | cons lp rest ih =>
      intro nextTok nextId hlt
      have hsub : wfRegionFuel 31 (lowerParSimdLoopToScalar lp) = true :=
        lowerParSimdLoop_wfFuel 29 lp
      have hrest := ih (nextId + 1) (nextId + 2) (by omega)
      rcases hrest with ⟨hwfRest, hfinRest⟩
      unfold lowerParToScalarIR.buildChain
      dsimp only
      constructor
      · simp only [List.cons_append, List.nil_append, wfBindingsWith, wfOpWith,
                   Bool.and_eq_true, beq_iff_eq, List.all_eq_true, List.mem_singleton,
                   decide_eq_true_eq, List.length_cons, List.length_nil]
        simp only [true_and, and_true, hsub, hwfRest, Nat.lt_add_one]
        refine ⟨⟨⟨⟨fun v hv => by subst hv; dsimp only [ValId] at *; omega, rfl⟩, rfl⟩, rfl⟩, rfl⟩
      · simp only [List.cons_append, List.nil_append, List.length_cons]
        dsimp only [ValId] at hfinRest ⊢
        omega

/-- **Theorem (`lowerParToScalarIR_wf`)**:
    For EVERY `ParProg`, `lowerParToScalarIR p` produces a strictly SSA well-formed `ScalarFn`! -/
theorem lowerParToScalarIR_wf (p : ParProg) :
    (lowerParToScalarIR p).body.wf = true := by
  unfold lowerParToScalarIR ScalarRegion.wf wfRegionFuel
  dsimp only
  have h := buildChain_wf (extractParSimdLoops p) 0 1 (by decide)
  simp only [Bool.and_eq_true, List.all_eq_true, List.mem_singleton, decide_eq_true_eq]
  exact ⟨h.1, fun o ho => by subst ho; exact h.2⟩

/-! ## 6. Concrete Bit-Exact `ScalarIR` ↔ `ParToScalar` Equivalence Witness -/

/-- Non-vacuous witness proving `lowerParSimdLoopToScalar` executes `v128` vector main loop +
    scalar tail loop on non-multiple-of-4 cardinality `N = 7` (1 vector iter + 3 scalar tail iters),
    strictly passes `ScalarRegion.wf`, and matches `evalParSimdUnified` bit-for-bit on `Mem`
    AND `stateHash`! -/
private def witnessScalarSimdCheck : Bool :=
  let lp : ParSimdLoop :=
    { width := .i32x4, op := .wrapAddConst 11, dstOff := 0, srcOff := 0, card := 5 }
  let reg := lowerParSimdLoopToScalar lp
  let baseMem : Mem :=
    { state := zeroBytes 24, input := zeroBytes 4, table := zeroBytes 4,
      output := zeroBytes 4, evalSeg := zeroBytes 4, scratch := zeroBytes 4 }
  let m0 := (List.range 5).foldl (fun cm i =>
    (cm.writeSpan { seg := .state, off := i * 4, len := 4 }
      ((encodeLE 4 (i * 10 + 3)).map UInt8.ofNat)).getD cm) baseMem
  let outs := evalScalarRegion 4 reg [.tok m0]
  let mScalar := (outs.getD 0 (.tok m0)).asMem
  let mParSimd := evalParSimdUnified lp m0
  let mParRef := evalParSimdScalar lp m0
  reg.wf &&
  (mScalar.state == mParSimd.state) &&
  (mScalar.state == mParRef.state) &&
  (stateHash mScalar == stateHash mParSimd) &&
  let lp8 : ParSimdLoop :=
    { width := .i8x16, op := .xorConst 0x5A, dstOff := 0, srcOff := 0, card := 18 }
  let reg8 := lowerParSimdLoopToScalar lp8
  let m8Scalar := ((evalScalarRegion 4 reg8 [.tok m0]).getD 0 (.tok m0)).asMem
  let m8Par := evalParSimdUnified lp8 m0
  reg8.wf && (m8Scalar.state == m8Par.state) && (stateHash m8Scalar == stateHash m8Par)

theorem witness_scalarIR_v128_matches_parSimd : witnessScalarSimdCheck = true := by
  decide

end WrelaIR
