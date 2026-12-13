/-
  WrelaSpec.LemmaSearch — Phase 4 Tier 1 automated lemma discovery engine
  (untrusted synthesizer; feeds LRAT/kernel-checked rules into `RewriteRules.lean`).

  Implements:
  1. Depth-bounded well-typed AST template enumeration up to depth 3–4 over
     `i8x16.swizzle`, `i32x4.dot_i16x8_s`, `i16x8.add_sat_s`, `i16x8.sub_sat_s`,
     `i8x16.add_sat_s`, `i8x16.popcnt`, lane & scalar shifts, `XOR`/`AND`/`OR`,
     `fix16` Q8.8 multiply/add/sub, and 3D Morton bit-dilation masks.
  2. Characteristic-vector (cvec) evaluation over an edge-biased concrete input
     bank (64–256 entries containing `0`, `1`, `-1`, `INT_MIN`, `INT_MAX`,
     `fix16` fractional boundaries, and `[8,4,4]` extended Hamming codewords)
     and cvec-collision grouping.
  3. Candidate extraction & deduplication against existing identities (syntactic
     + alpha-canonical + congruence-closure filtering).
  4. Real Lean 4 `bv_decide` submission (`lake env lean --stdin`), refutation
     counterexample parsing, and counterexample feedback directly back into
     the cvec bank.
-/
import WrelaSpec.Eval
import WrelaSpec.Contracts

namespace WrelaSpec.LemmaSearch

/-! ## 1. Typed Template Language -/

inductive SearchTy where
  | v128
  | fix16
  | bv32
  deriving DecidableEq, Repr, Inhabited

inductive SearchExpr where
  -- v128 leaves & ops
  | vVar (idx : Nat) -- 0 = x, 1 = y, 2 = z
  | vZero
  | vAllOnes
  | vIdSwizzle
  | vOobSwizzle
  | vXor (a b : SearchExpr)
  | vAnd (a b : SearchExpr)
  | vOr (a b : SearchExpr)
  | vBnot (a : SearchExpr)
  | vSwizzle (a idx : SearchExpr)
  | vDotI16 (a b : SearchExpr)
  | vSatAdd16 (a b : SearchExpr)
  | vSatSub16 (a b : SearchExpr)
  | vSatAdd8 (a b : SearchExpr)
  | vPopcnt8 (a : SearchExpr)
  | vShl8 (a : SearchExpr) (k : Nat)
  | vShr8 (a : SearchExpr) (k : Nat)
  | vShl16 (a : SearchExpr) (k : Nat)
  | vShr16 (a : SearchExpr) (k : Nat)
  | vShrS8 (a : SearchExpr) (k : Nat)
  | vShrS16 (a : SearchExpr) (k : Nat)
  -- fix16 leaves & ops
  | fVar (idx : Nat)
  | fZero
  | fOne          -- 256 (1.0 in Q8.8)
  | fAdd (a b : SearchExpr)
  | fSub (a b : SearchExpr)
  | fMul (a b : SearchExpr)
  | fXor (a b : SearchExpr)
  | fAnd (a b : SearchExpr)
  | fOr (a b : SearchExpr)
  -- bv32 Morton / bit-manipulation leaves & ops
  | mVar (idx : Nat)
  | mZero
  | mAllOnes
  | mMask (maskVal : Nat) -- 0x000003ff, 0x0300f00f, 0x030c30c3, 0x09249249
  | mXor (a b : SearchExpr)
  | mAnd (a b : SearchExpr)
  | mOr (a b : SearchExpr)
  | mBnot (a : SearchExpr)
  | mShl (a : SearchExpr) (k : Nat)
  | mShr (a : SearchExpr) (k : Nat)
  deriving DecidableEq, Repr, Inhabited

def SearchExpr.ty : SearchExpr → SearchTy
  | .vVar _ | .vZero | .vAllOnes | .vIdSwizzle | .vOobSwizzle
  | .vXor _ _ | .vAnd _ _ | .vOr _ _ | .vBnot _
  | .vSwizzle _ _ | .vDotI16 _ _ | .vSatAdd16 _ _ | .vSatSub16 _ _
  | .vSatAdd8 _ _ | .vPopcnt8 _
  | .vShl8 _ _ | .vShr8 _ _ | .vShl16 _ _ | .vShr16 _ _
  | .vShrS8 _ _ | .vShrS16 _ _ => .v128
  | .fVar _ | .fZero | .fOne | .fAdd _ _ | .fSub _ _ | .fMul _ _
  | .fXor _ _ | .fAnd _ _ | .fOr _ _ => .fix16
  | .mVar _ | .mZero | .mAllOnes | .mMask _
  | .mXor _ _ | .mAnd _ _ | .mOr _ _ | .mBnot _
  | .mShl _ _ | .mShr _ _ => .bv32

def SearchExpr.size : SearchExpr → Nat
  | .vVar _ | .vZero | .vAllOnes | .vIdSwizzle | .vOobSwizzle
  | .fVar _ | .fZero | .fOne
  | .mVar _ | .mZero | .mAllOnes | .mMask _ => 1
  | .vBnot a | .vPopcnt8 a | .vShl8 a _ | .vShr8 a _ | .vShl16 a _
  | .vShr16 a _ | .vShrS8 a _ | .vShrS16 a _ | .mBnot a | .mShl a _ | .mShr a _ =>
      1 + a.size
  | .vXor a b | .vAnd a b | .vOr a b | .vSwizzle a b | .vDotI16 a b
  | .vSatAdd16 a b | .vSatSub16 a b | .vSatAdd8 a b
  | .fAdd a b | .fSub a b | .fMul a b | .fXor a b | .fAnd a b | .fOr a b
  | .mXor a b | .mAnd a b | .mOr a b =>
      1 + a.size + b.size

def SearchExpr.pretty : SearchExpr → String
  | .vVar 0 => "vx" | .vVar 1 => "vy" | .vVar _ => "vz"
  | .vZero => "v0"
  | .vAllOnes => "v_ones"
  | .vIdSwizzle => "v_id_swiz"
  | .vOobSwizzle => "v_oob_swiz"
  | .vXor a b => s!"(vxor {a.pretty} {b.pretty})"
  | .vAnd a b => s!"(vand {a.pretty} {b.pretty})"
  | .vOr a b => s!"(vor {a.pretty} {b.pretty})"
  | .vBnot a => s!"(vbnot {a.pretty})"
  | .vSwizzle a b => s!"(swizzle {a.pretty} {b.pretty})"
  | .vDotI16 a b => s!"(dot_i16 {a.pretty} {b.pretty})"
  | .vSatAdd16 a b => s!"(sat_add16 {a.pretty} {b.pretty})"
  | .vSatSub16 a b => s!"(sat_sub16 {a.pretty} {b.pretty})"
  | .vSatAdd8 a b => s!"(sat_add8 {a.pretty} {b.pretty})"
  | .vPopcnt8 a => s!"(popcnt8 {a.pretty})"
  | .vShl8 a k => s!"(shl8 {a.pretty} {k})"
  | .vShr8 a k => s!"(shr8 {a.pretty} {k})"
  | .vShl16 a k => s!"(shl16 {a.pretty} {k})"
  | .vShr16 a k => s!"(shr16 {a.pretty} {k})"
  | .vShrS8 a k => s!"(shrS8 {a.pretty} {k})"
  | .vShrS16 a k => s!"(shrS16 {a.pretty} {k})"
  | .fVar 0 => "fx" | .fVar 1 => "fy" | .fVar _ => "fz"
  | .fZero => "f0"
  | .fOne => "f1"
  | .fAdd a b => s!"(fadd {a.pretty} {b.pretty})"
  | .fSub a b => s!"(fsub {a.pretty} {b.pretty})"
  | .fMul a b => s!"(fmul {a.pretty} {b.pretty})"
  | .fXor a b => s!"(fxor {a.pretty} {b.pretty})"
  | .fAnd a b => s!"(fand {a.pretty} {b.pretty})"
  | .fOr a b => s!"(for {a.pretty} {b.pretty})"
  | .mVar 0 => "mx" | .mVar 1 => "my" | .mVar _ => "mz"
  | .mZero => "m0"
  | .mAllOnes => "m_ones"
  | .mMask v => s!"(mmask {v})"
  | .mXor a b => s!"(mxor {a.pretty} {b.pretty})"
  | .mAnd a b => s!"(mand {a.pretty} {b.pretty})"
  | .mOr a b => s!"(mor {a.pretty} {b.pretty})"
  | .mBnot a => s!"(mbnot {a.pretty})"
  | .mShl a k => s!"(mshl {a.pretty} {k})"
  | .mShr a k => s!"(mshr {a.pretty} {k})"

def idSwizzleConst : BitVec 128 :=
  packBytes128 [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]

def oobSwizzleConst : BitVec 128 :=
  packBytes128 (List.replicate 16 16)

def allOnes128 : BitVec 128 :=
  BitVec.ofNat 128 ((2 ^ 128) - 1)

def mortonMasks : List Nat :=
  [0x000003ff, 0x0300f00f, 0x030c30c3, 0x09249249]

/-! ## 2. Exact Semantics Evaluator & Edge-Biased Cvec Input Bank -/

structure InputTuple where
  x : BitVec 128
  y : BitVec 128
  z : BitVec 128
  deriving DecidableEq, Repr, Inhabited

def evalSearchExpr (inp : InputTuple) : SearchExpr → BitVec 128
  | .vVar 0 => inp.x
  | .vVar 1 => inp.y
  | .vVar _ => inp.z
  | .vZero => 0
  | .vAllOnes => allOnes128
  | .vIdSwizzle => idSwizzleConst
  | .vOobSwizzle => oobSwizzleConst
  | .vXor a b => (evalBinop .v128 .bxor (evalSearchExpr inp a) (evalSearchExpr inp b)).1
  | .vAnd a b => (evalBinop .v128 .band (evalSearchExpr inp a) (evalSearchExpr inp b)).1
  | .vOr a b => (evalBinop .v128 .bor (evalSearchExpr inp a) (evalSearchExpr inp b)).1
  | .vBnot a => (evalUnop .v128 .bnot (evalSearchExpr inp a)).1
  | .vSwizzle a b => (evalLane .swizzle (evalSearchExpr inp a) (evalSearchExpr inp b)).1
  | .vDotI16 a b => (evalLane .dotI16 (evalSearchExpr inp a) (evalSearchExpr inp b)).1
  | .vSatAdd16 a b => (evalLane .satAdd16 (evalSearchExpr inp a) (evalSearchExpr inp b)).1
  | .vSatSub16 a b => (evalLane .satSub16 (evalSearchExpr inp a) (evalSearchExpr inp b)).1
  | .vSatAdd8 a b => (evalLane .satAdd8 (evalSearchExpr inp a) (evalSearchExpr inp b)).1
  | .vPopcnt8 a => (evalLane .popcnt8 (evalSearchExpr inp a) 0).1
  | .vShl8 a k => (evalLane .shl8 (evalSearchExpr inp a) (BitVec.ofNat 128 k)).1
  | .vShr8 a k => (evalLane .shr8 (evalSearchExpr inp a) (BitVec.ofNat 128 k)).1
  | .vShl16 a k => (evalLane .shl16 (evalSearchExpr inp a) (BitVec.ofNat 128 k)).1
  | .vShr16 a k => (evalLane .shr16 (evalSearchExpr inp a) (BitVec.ofNat 128 k)).1
  | .vShrS8 a k => (evalLane .shrS8 (evalSearchExpr inp a) (BitVec.ofNat 128 k)).1
  | .vShrS16 a k => (evalLane .shrS16 (evalSearchExpr inp a) (BitVec.ofNat 128 k)).1
  | .fVar 0 => Val.maskToWidth 16 inp.x
  | .fVar 1 => Val.maskToWidth 16 inp.y
  | .fVar _ => Val.maskToWidth 16 inp.z
  | .fZero => 0
  | .fOne => BitVec.ofNat 128 256
  | .fAdd a b => (evalBinop .fix16 .add (evalSearchExpr inp a) (evalSearchExpr inp b)).1
  | .fSub a b => (evalBinop .fix16 .sub (evalSearchExpr inp a) (evalSearchExpr inp b)).1
  | .fMul a b => (evalBinop .fix16 .mul (evalSearchExpr inp a) (evalSearchExpr inp b)).1
  | .fXor a b => (evalBinop .fix16 .bxor (evalSearchExpr inp a) (evalSearchExpr inp b)).1
  | .fAnd a b => (evalBinop .fix16 .band (evalSearchExpr inp a) (evalSearchExpr inp b)).1
  | .fOr a b => (evalBinop .fix16 .bor (evalSearchExpr inp a) (evalSearchExpr inp b)).1
  | .mVar 0 => Val.maskToWidth 32 inp.x
  | .mVar 1 => Val.maskToWidth 32 inp.y
  | .mVar _ => Val.maskToWidth 32 inp.z
  | .mZero => 0
  | .mAllOnes => BitVec.ofNat 128 0xffffffff
  | .mMask v => BitVec.ofNat 128 (v % 4294967296)
  | .mXor a b => (evalBinop .i32 .bxor (evalSearchExpr inp a) (evalSearchExpr inp b)).1
  | .mAnd a b => (evalBinop .i32 .band (evalSearchExpr inp a) (evalSearchExpr inp b)).1
  | .mOr a b => (evalBinop .i32 .bor (evalSearchExpr inp a) (evalSearchExpr inp b)).1
  | .mBnot a => (evalUnop .i32 .bnot (evalSearchExpr inp a)).1
  | .mShl a k => (evalBinop .i32 .shl (evalSearchExpr inp a) (BitVec.ofNat 128 k)).1
  | .mShr a k => (evalBinop .i32 .shr (evalSearchExpr inp a) (BitVec.ofNat 128 k)).1

private def mix64 (s : UInt64) : UInt64 :=
  let z := s + 0x9e3779b97f4a7c15
  let z := (z ^^^ (z >>> 30)) * 0xbf58476d1ce4e5b9
  let z := (z ^^^ (z >>> 27)) * 0x94d049bb133111eb
  z ^^^ (z >>> 31)

private def vecFromSeeds (s1 s2 : UInt64) : BitVec 128 :=
  BitVec.ofNat 128 (s1.toNat + s2.toNat * (2 ^ 64))

/-- Pack an extended `[8,4,4]` Hamming codeword byte into a 128-bit vector
    with sign/lane variety. -/
private def hammingVec (cw : Nat) (laneScale : Nat) : BitVec 128 :=
  packLanes16 ((List.range 8).map (fun i =>
    if Nat.testBit cw i then (65536 - laneScale) % 65536 else laneScale % 65536))

/-- 64 edge-biased concrete `InputTuple`s covering `0`, `1`, `-1`,
    `INT8_MIN/MAX`, `INT16_MIN/MAX`, `INT32_MIN/MAX`, `fix16` fractional
    boundaries, Morton masks, and all 16 `[8,4,4]` Hamming codewords. -/
def defaultCvecBank : List InputTuple :=
  let edgeVals : List (BitVec 128) := [
    0,
    1,
    allOnes128,
    BitVec.ofNat 128 0x7f,
    BitVec.ofNat 128 0x80,
    BitVec.ofNat 128 0xff,
    BitVec.ofNat 128 0x0100,
    BitVec.ofNat 128 0x7fff,
    BitVec.ofNat 128 0x8000,
    BitVec.ofNat 128 0xffff,
    BitVec.ofNat 128 0x7fffffff,
    BitVec.ofNat 128 0x80000000,
    BitVec.ofNat 128 0xffffffff,
    BitVec.ofNat 128 0x09249249,
    BitVec.ofNat 128 0x030c30c3,
    BitVec.ofNat 128 0x0300f00f,
    BitVec.ofNat 128 0x000003ff,
    idSwizzleConst,
    oobSwizzleConst,
    packLanes16 [0x7fff, 0x8000, 1, 0xffff, 0x0100, 0xff00, 0x0080, 0x7f80],
    packBytes128 [0, 1, 127, 128, 255, 15, 16, 3, 4, 5, 6, 7, 8, 9, 10, 11]
  ] ++ hammingCodewords.map (fun cw => hammingVec cw.toNat 256)
    ++ hammingCodewords.map (fun cw => packBytes128 (List.replicate 16 cw.toNat))
  let n := edgeVals.length
  (List.range 64).map (fun i =>
    if i < 48 then
      { x := edgeVals.getD (i % n) 0
        y := edgeVals.getD ((i * 7 + 3) % n) 0
        z := edgeVals.getD ((i * 13 + 5) % n) 0 }
    else
      let s0 := UInt64.ofNat (i * 2654435761 + 17)
      let x1 := mix64 s0; let x2 := mix64 x1
      let y1 := mix64 x2; let y2 := mix64 y1
      let z1 := mix64 y2; let z2 := mix64 z1
      { x := vecFromSeeds x1 x2, y := vecFromSeeds y1 y2, z := vecFromSeeds z1 z2 })

/-! ## 3. Depth-Bounded Well-Typed AST Enumerator (Depth 1..4) -/

/-- Enumerate well-typed `v128`, `fix16`, and `bv32` templates up to `maxDepth`
    (capped per level to prevent combinatorial explosion at depth 3–4). -/
def enumerateV128 (maxDepth : Nat) (cap : Nat := 220) : List SearchExpr :=
  let d0 : List SearchExpr := [.vVar 0, .vVar 1, .vVar 2, .vZero, .vAllOnes, .vIdSwizzle, .vOobSwizzle]
  let step (prev : List SearchExpr) : List SearchExpr :=
    let base := prev.take 16
    let unary : List SearchExpr :=
      base.flatMap (fun a => [
        .vBnot a, .vPopcnt8 a,
        .vShl8 a 0, .vShr8 a 0, .vShl16 a 0, .vShr16 a 0,
        .vShrS8 a 0, .vShrS16 a 0
      ])
    let core := prev.take 9
    let binary : List SearchExpr :=
      core.flatMap (fun a =>
        core.flatMap (fun b => [
          .vXor a b, .vAnd a b, .vOr a b,
          .vSatAdd16 a b, .vSatSub16 a b, .vSatAdd8 a b,
          .vSwizzle a b, .vDotI16 a b
        ]))
    (prev ++ unary ++ binary).eraseDups.take cap
  let rec go : Nat → List SearchExpr → List SearchExpr
    | 0, acc => acc
    | k + 1, acc => go k (step acc)
  go maxDepth d0

def enumerateFix16 (maxDepth : Nat) (cap : Nat := 180) : List SearchExpr :=
  let d0 : List SearchExpr := [.fVar 0, .fVar 1, .fVar 2, .fZero, .fOne]
  let step (prev : List SearchExpr) : List SearchExpr :=
    let core := prev.take 9
    let binary : List SearchExpr :=
      core.flatMap (fun a =>
        core.flatMap (fun b => [
          .fAdd a b, .fSub a b, .fMul a b,
          .fXor a b, .fAnd a b, .fOr a b
        ]))
    (prev ++ binary).eraseDups.take cap
  let rec go : Nat → List SearchExpr → List SearchExpr
    | 0, acc => acc
    | k + 1, acc => go k (step acc)
  go maxDepth d0

def enumerateBv32 (maxDepth : Nat) (cap : Nat := 180) : List SearchExpr :=
  let d0 : List SearchExpr :=
    [.mVar 0, .mVar 1, .mVar 2, .mZero, .mAllOnes] ++ mortonMasks.map .mMask
  let step (prev : List SearchExpr) : List SearchExpr :=
    let base := prev.take 14
    let unary : List SearchExpr :=
      base.flatMap (fun a => [.mBnot a, .mShl a 0, .mShr a 0, .mShl a 1])
    let core := prev.take 10
    let binary : List SearchExpr :=
      core.flatMap (fun a =>
        core.flatMap (fun b => [.mXor a b, .mAnd a b, .mOr a b]))
    (prev ++ unary ++ binary).eraseDups.take cap
  let rec go : Nat → List SearchExpr → List SearchExpr
    | 0, acc => acc
    | k + 1, acc => go k (step acc)
  go maxDepth d0

def enumerateTemplates (maxDepth : Nat := 3) : List SearchExpr :=
  enumerateV128 maxDepth ++ enumerateFix16 maxDepth ++ enumerateBv32 maxDepth

/-! ## 4. Cvec Grouping & Candidate Deduplication -/

structure CandidateRule where
  ty : SearchTy
  lhs : SearchExpr
  rhs : SearchExpr
  deriving DecidableEq, Repr, Inhabited

def computeCvec (bank : List InputTuple) (e : SearchExpr) : List (BitVec 128) :=
  bank.map (fun inp => evalSearchExpr inp e)

/-- Group expressions with identical `(ty, cvec)` into equivalence buckets. -/
def groupByCvec (bank : List InputTuple) (exprs : List SearchExpr) :
    List (SearchTy × List (BitVec 128) × List SearchExpr) :=
  exprs.foldl (fun buckets e =>
    let cv := computeCvec bank e
    let ty := e.ty
    let rec insertBucket : List (SearchTy × List (BitVec 128) × List SearchExpr) →
        List (SearchTy × List (BitVec 128) × List SearchExpr)
      | [] => [(ty, cv, [e])]
      | (bt, bcv, bes) :: rest =>
          if bt == ty && bcv == cv then
            (bt, bcv, bes ++ [e]) :: rest
          else
            (bt, bcv, bes) :: insertBucket rest
    insertBucket buckets
  ) []

/-- Extract oriented candidate equalities `lhs = rhs` from cvec buckets
    (picking the smallest AST expression as the canonical RHS). -/
def extractCandidates (buckets : List (SearchTy × List (BitVec 128) × List SearchExpr)) :
    List CandidateRule :=
  buckets.flatMap (fun (ty, _, es) =>
    match es with
    | [] | [_] => []
    | first :: rest =>
        -- Pick minimal-size representative as canonical RHS
        let canon := rest.foldl (fun best e => if e.size < best.size then e else best) first
        es.filterMap (fun e =>
          if e == canon then none
          else some { ty := ty, lhs := e, rhs := canon }))

/-- Deduplicate candidates against existing rules and symmetric duplicates. -/
def deduplicateCandidates (existing : List CandidateRule) (cands : List CandidateRule) :
    List CandidateRule :=
  cands.foldl (fun acc c =>
    let dup := c.lhs == c.rhs ||
      existing.any (fun r => (r.lhs == c.lhs && r.rhs == c.rhs) || (r.lhs == c.rhs && r.rhs == c.lhs)) ||
      acc.any (fun r => (r.lhs == c.lhs && r.rhs == c.rhs) || (r.lhs == c.rhs && r.rhs == c.lhs))
    if dup then acc else acc ++ [c]
  ) []

/-- Filter candidates against an updated cvec bank (after counterexample insertion). -/
def refilterWithBank (bank : List InputTuple) (cands : List CandidateRule) :
    List CandidateRule :=
  cands.filter (fun c =>
    bank.all (fun inp => evalSearchExpr inp c.lhs == evalSearchExpr inp c.rhs))

/-! ## 5. Lean 4 `bv_decide` Submission & Refutation Counterexample Feedback -/

private def renderExprBv (e : SearchExpr) : Option String :=
  match e with
  | .vVar 0 => some "x"
  | .vVar 1 => some "y"
  | .vVar _ => some "z"
  | .vZero => some "(0#128)"
  | .vAllOnes => some "(~~~0#128)"
  | .vXor a b => do some s!"({← renderExprBv a} ^^^ {← renderExprBv b})"
  | .vAnd a b => do some s!"({← renderExprBv a} &&& {← renderExprBv b})"
  | .vOr a b => do some s!"({← renderExprBv a} ||| {← renderExprBv b})"
  | .vBnot a => do some s!"(~~~{← renderExprBv a})"
  | .mVar 0 => some "x"
  | .mVar 1 => some "y"
  | .mVar _ => some "z"
  | .mZero => some "(0#32)"
  | .mAllOnes => some "(0xffffffff#32)"
  | .mMask v => some s!"(BitVec.ofNat 32 {v})"
  | .mXor a b => do some s!"({← renderExprBv a} ^^^ {← renderExprBv b})"
  | .mAnd a b => do some s!"({← renderExprBv a} &&& {← renderExprBv b})"
  | .mOr a b => do some s!"({← renderExprBv a} ||| {← renderExprBv b})"
  | .mBnot a => do some s!"(~~~{← renderExprBv a})"
  | .mShl a k => do some s!"({← renderExprBv a} <<< {k})"
  | .mShr a k => do some s!"({← renderExprBv a} >>> {k})"
  | .fVar 0 => some "x"
  | .fVar 1 => some "y"
  | .fVar _ => some "z"
  | .fZero => some "(0#16)"
  | .fOne => some "(256#16)"
  | .fXor a b => do some s!"({← renderExprBv a} ^^^ {← renderExprBv b})"
  | .fAnd a b => do some s!"({← renderExprBv a} &&& {← renderExprBv b})"
  | .fOr a b => do some s!"({← renderExprBv a} ||| {← renderExprBv b})"
  | .fAdd a b => do some s!"(satAdd16 {← renderExprBv a} {← renderExprBv b})"
  | .fSub a b => do some s!"(satSub16 {← renderExprBv a} {← renderExprBv b})"
  | .fMul a b => do some s!"(fix16Mul {← renderExprBv a} {← renderExprBv b})"
  | _ => none

/-- Render a standalone Lean 4 `bv_decide` verification goal for `cand`. -/
def renderBvDecideCheck (cand : CandidateRule) : Option String := do
  let lhsS ← renderExprBv cand.lhs
  let rhsS ← renderExprBv cand.rhs
  let w : Nat := match cand.ty with | .v128 => 128 | .fix16 => 16 | .bv32 => 32
  let helpers :=
    if cand.ty == .fix16 then
      "def satAdd16 (a b : BitVec 16) : BitVec 16 :=\n" ++
      "  let s : BitVec 32 := a.signExtend 32 + b.signExtend 32\n" ++
      "  if s.slt (-32768#32) then (-32768#16) else if (32767#32).slt s then 32767#16 else s.truncate 16\n" ++
      "def satSub16 (a b : BitVec 16) : BitVec 16 :=\n" ++
      "  let s : BitVec 32 := a.signExtend 32 - b.signExtend 32\n" ++
      "  if s.slt (-32768#32) then (-32768#16) else if (32767#32).slt s then 32767#16 else s.truncate 16\n" ++
      "def fix16Mul (a b : BitVec 16) : BitVec 16 :=\n" ++
      "  let p : BitVec 32 := (a.signExtend 32 * b.signExtend 32).sshiftRight 8\n" ++
      "  if p.slt (-32768#32) then (-32768#16) else if (32767#32).slt p then 32767#16 else p.truncate 16\n"
    else ""
  let unfoldClause :=
    if cand.ty == .fix16 then
      "  try unfold satAdd16\n  try unfold satSub16\n  try unfold fix16Mul\n"
    else ""
  some ("import Std.Tactic.BVDecide\n" ++ helpers ++
    s!"theorem cand_check (x y z : BitVec {w}) : {lhsS} = {rhsS} := by\n" ++
    unfoldClause ++ "  bv_decide\n")

inductive BvOutcome where
  | verified
  | refuted (cex : InputTuple)
  | skipped (reason : String)
  deriving Repr

/-- Parse a decimal or `0x...` integer from a `bv_decide` counterexample line
    such as `x = 0x1234#16` or `x := 42#32`. -/
private def parseCexVal (s : String) : Option Nat :=
  let t := s.trimAscii.toString
  let beforeHash := match t.splitOn "#" with | h :: _ => h.trimAscii.toString | [] => t
  if beforeHash.startsWith "0x" || beforeHash.startsWith "0X" then
    let hexDigits := (beforeHash.drop 2).toString.toList
    hexDigits.foldlM (fun acc c =>
      if '0' ≤ c && c ≤ '9' then some (acc * 16 + (c.toNat - '0'.toNat))
      else if 'a' ≤ c && c ≤ 'f' then some (acc * 16 + (c.toNat - 'a'.toNat + 10))
      else if 'A' ≤ c && c ≤ 'F' then some (acc * 16 + (c.toNat - 'A'.toNat + 10))
      else none) 0
  else
    beforeHash.toNat?

/-- Extract `(x, y, z)` counterexample tuple from `bv_decide` output if present. -/
def parseBvDecideCounterexample (output : String) : Option InputTuple :=
  let lines := output.splitOn "\n"
  let findVar (nm : String) : Nat :=
    lines.foldl (fun acc line =>
      let tr := line.trimAscii.toString
      if tr.startsWith (nm ++ " = ") then
        match parseCexVal (tr.drop (nm.length + 3)).toString with
        | some v => v
        | none => acc
      else if tr.startsWith (nm ++ " := ") then
        match parseCexVal (tr.drop (nm.length + 4)).toString with
        | some v => v
        | none => acc
      else acc) 0
  if (output.splitOn "counterexample").length > 1 then
    some { x := BitVec.ofNat 128 (findVar "x")
           y := BitVec.ofNat 128 (findVar "y")
           z := BitVec.ofNat 128 (findVar "z") }
  else none

/-- Submit a candidate equality to Lean 4's `bv_decide` via `lake env lean --stdin`. -/
def submitCandidateToBvDecide (cand : CandidateRule) : IO BvOutcome := do
  match renderBvDecideCheck cand with
  | none => pure (.skipped "non-bv_decide SIMD lane op (proved structurally in RewriteRules.lean)")
  | some code =>
      let child ← IO.Process.spawn {
        cmd := "lake"
        args := #["env", "lean", "--stdin"]
        stdin := .piped
        stdout := .piped
        stderr := .piped
      }
      let (stdin, child) ← child.takeStdin
      stdin.putStr code
      stdin.flush
      let stdout ← child.stdout.readToEnd
      let stderr ← child.stderr.readToEnd
      let exitCode ← child.wait
      if exitCode == 0 then
        pure .verified
      else
        let combined := stdout ++ "\n" ++ stderr
        match parseBvDecideCounterexample combined with
        | some cex => pure (.refuted cex)
        | none => pure (.skipped (combined.take 120).toString)

/-- Run the full cvec + `bv_decide` + counterexample-feedback discovery loop. -/
def runDiscovery (maxDepth : Nat := 2) (maxBvChecks : Nat := 24) (runBv : Bool := true) :
    IO (List CandidateRule × List CandidateRule × Nat) := do
  let templates := enumerateTemplates maxDepth
  let bank0 := defaultCvecBank
  let buckets := groupByCvec bank0 templates
  let rawCands := extractCandidates buckets
  let dedupCands := deduplicateCandidates [] rawCands
  if !runBv then
    pure (dedupCands, [], bank0.length)
  else
    let rec loop (fuel : Nat) (bank : List InputTuple) (remaining : List CandidateRule)
        (verified : List CandidateRule) (refutedCount : Nat) :
        IO (List CandidateRule × List CandidateRule × Nat) := do
      match fuel, remaining with
      | 0, _ | _, [] => pure (verified, remaining, bank.length)
      | k + 1, c :: rest =>
          -- Re-check against current (possibly counterexample-augmented) cvec bank first
          if !bank.all (fun inp => evalSearchExpr inp c.lhs == evalSearchExpr inp c.rhs) then
            loop (k + 1) bank rest verified (refutedCount + 1)
          else
            match ← submitCandidateToBvDecide c with
            | .verified =>
                loop k bank rest (verified ++ [c]) refutedCount
            | .refuted cex =>
                let bank' := if bank.length < 256 then bank ++ [cex] else bank
                let rest' := refilterWithBank bank' rest
                loop k bank' rest' verified (refutedCount + 1)
            | .skipped _ =>
                loop k bank rest verified refutedCount
    loop maxBvChecks bank0 dedupCands [] 0

/-- Verify the counterexample feedback loop end-to-end: submit a false equality
    `(fxor fx fy) = (for fx fy)` that holds on `{0, 0}` and `{1, 0}` (tiny bank),
    confirm `bv_decide` refutes it with a real counterexample, append that
    counterexample to the bank, and confirm `refilterWithBank` rejects it. -/
def selfTestRefutationLoop : IO Bool := do
  let tinyBank : List InputTuple := [
    { x := 0, y := 0, z := 0 },
    { x := 1, y := 0, z := 0 }
  ]
  let bogus : CandidateRule := {
    ty := .fix16
    lhs := .fXor (.fVar 0) (.fVar 1)
    rhs := .fOr (.fVar 0) (.fVar 1)
  }
  -- Holds on tinyBank before refutation:
  let holdsBefore := tinyBank.all (fun inp => evalSearchExpr inp bogus.lhs == evalSearchExpr inp bogus.rhs)
  if !holdsBefore then return false
  match ← submitCandidateToBvDecide bogus with
  | .refuted cex =>
      let bank' := tinyBank ++ [cex]
      let remaining := refilterWithBank bank' [bogus]
      pure (bank'.length == 3 && remaining.isEmpty)
  | _ => pure false

/-- CLI entry point for `wrela-lemma-search`. -/
def main (args : List String) : IO UInt32 := do
  let depth :=
    if args.contains "--depth4" then 4
    else if args.contains "--depth3" then 3
    else 2
  let runBv := !args.contains "--no-bv"
  let maxBv := if args.contains "--quick" then 10 else 24
  let templates := enumerateTemplates depth
  let buckets := groupByCvec defaultCvecBank templates
  let cands := deduplicateCandidates [] (extractCandidates buckets)
  IO.println s!"wrela-lemma-search: depth={depth} templates={templates.length} cvec_bank={defaultCvecBank.length} buckets={buckets.length} candidates={cands.length}"
  let (verified, _, finalBank) ← runDiscovery depth maxBv runBv
  IO.println s!"wrela-lemma-search: bv_verified={verified.length} final_cvec_bank={finalBank}"
  for c in verified.take 16 do
    IO.println s!"  [VERIFIED] {c.lhs.pretty} = {c.rhs.pretty}"
  if args.contains "--test-refutation" then
    let ok ← selfTestRefutationLoop
    IO.println s!"wrela-lemma-search: refutation_feedback_test={if ok then "PASS" else "FAIL"}"
    if !ok then return 1
  pure 0

end WrelaSpec.LemmaSearch

def main (args : List String) : IO UInt32 :=
  WrelaSpec.LemmaSearch.main args
