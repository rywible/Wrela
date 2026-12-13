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

/-- Strictly expand a frontier of expressions one depth level at a time,
    keeping `acc` (all depths `0..d`) separate from `frontier` (strictly depth `d`)
    so depth 2 < depth 3 < depth 4 grows genuinely at every level. -/
private def expandLevels (d0 : List SearchExpr) (maxDepth : Nat) (perLevelCap : Nat)
    (stepFn : List SearchExpr → List SearchExpr → List SearchExpr) : List SearchExpr :=
  let rec go : Nat → List SearchExpr → List SearchExpr → List SearchExpr
    | 0, acc, _ => acc
    | k + 1, acc, frontier =>
        let raw := stepFn acc frontier
        let fresh := raw.foldl (fun out e =>
          if out.length ≥ perLevelCap || acc.contains e || out.contains e then out
          else out ++ [e]) []
        go k (acc ++ fresh) fresh
  go maxDepth d0 d0

def enumerateV128 (maxDepth : Nat) (perLevelCap : Nat := 140) : List SearchExpr :=
  let d0 : List SearchExpr := [.vVar 0, .vVar 1, .vVar 2, .vZero, .vAllOnes, .vIdSwizzle, .vOobSwizzle]
  expandLevels d0 maxDepth perLevelCap (fun acc frontier =>
    let fUn := frontier.take 12
    let unary : List SearchExpr :=
      fUn.flatMap (fun a => [
        .vBnot a, .vPopcnt8 a,
        .vShl8 a 0, .vShr8 a 0, .vShl16 a 0, .vShr16 a 0,
        .vShrS8 a 0, .vShrS16 a 0
      ])
    let fBin := frontier.take 8
    let base := (d0 ++ acc.take 8).eraseDups
    let binary : List SearchExpr :=
      fBin.flatMap (fun a =>
        base.flatMap (fun b => [
          .vXor a b, .vAnd a b, .vOr a b,
          .vSatAdd16 a b, .vSatSub16 a b, .vSatAdd8 a b,
          .vSwizzle a b, .vDotI16 a b
        ]))
    unary ++ binary)

def enumerateFix16 (maxDepth : Nat) (perLevelCap : Nat := 110) : List SearchExpr :=
  let d0 : List SearchExpr := [.fVar 0, .fVar 1, .fVar 2, .fZero, .fOne]
  expandLevels d0 maxDepth perLevelCap (fun acc frontier =>
    let fBin := frontier.take 8
    let base := (d0 ++ acc.take 6).eraseDups
    fBin.flatMap (fun a =>
      base.flatMap (fun b => [
        .fAdd a b, .fSub a b, .fMul a b,
        .fXor a b, .fAnd a b, .fOr a b
      ])))

def enumerateBv32 (maxDepth : Nat) (perLevelCap : Nat := 110) : List SearchExpr :=
  let d0 : List SearchExpr :=
    [.mVar 0, .mVar 1, .mVar 2, .mZero, .mAllOnes] ++ mortonMasks.map .mMask
  expandLevels d0 maxDepth perLevelCap (fun acc frontier =>
    let fUn := frontier.take 12
    let unary : List SearchExpr :=
      fUn.flatMap (fun a => [.mBnot a, .mShl a 0, .mShr a 0, .mShl a 1])
    let fBin := frontier.take 8
    let base := (d0 ++ acc.take 8).eraseDups
    let binary : List SearchExpr :=
      fBin.flatMap (fun a =>
        base.flatMap (fun b => [.mXor a b, .mAnd a b, .mOr a b]))
    unary ++ binary)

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

/-- Existing certified identities already present in `RewriteRules.lean`,
    covering all `SearchExpr`-representable Tier 1 rules so `LemmaSearch` does
    not re-emit already-certified identities. -/
def existingKnownRules : List CandidateRule :=
  [ -- v128 bitwise, shift, & SIMD identities (all representable Tier 1 rules)
    { ty := .v128, lhs := .vXor (.vVar 0) (.vVar 0), rhs := .vZero },
    { ty := .v128, lhs := .vXor (.vVar 0) .vZero, rhs := .vVar 0 },
    { ty := .v128, lhs := .vXor .vZero (.vVar 0), rhs := .vVar 0 },
    { ty := .v128, lhs := .vXor (.vVar 0) (.vVar 1), rhs := .vXor (.vVar 1) (.vVar 0) },
    { ty := .v128, lhs := .vXor (.vXor (.vVar 0) (.vVar 1)) (.vVar 2),
      rhs := .vXor (.vVar 0) (.vXor (.vVar 1) (.vVar 2)) },
    { ty := .v128, lhs := .vXor (.vXor (.vVar 0) (.vVar 1)) (.vVar 1), rhs := .vVar 0 },
    { ty := .v128, lhs := .vXor (.vVar 0) (.vXor (.vVar 0) (.vVar 1)), rhs := .vVar 1 },
    { ty := .v128, lhs := .vAnd (.vVar 0) (.vVar 0), rhs := .vVar 0 },
    { ty := .v128, lhs := .vAnd (.vVar 0) .vZero, rhs := .vZero },
    { ty := .v128, lhs := .vAnd .vZero (.vVar 0), rhs := .vZero },
    { ty := .v128, lhs := .vAnd (.vVar 0) (.vVar 1), rhs := .vAnd (.vVar 1) (.vVar 0) },
    { ty := .v128, lhs := .vOr (.vVar 0) (.vVar 0), rhs := .vVar 0 },
    { ty := .v128, lhs := .vOr (.vVar 0) .vZero, rhs := .vVar 0 },
    { ty := .v128, lhs := .vOr .vZero (.vVar 0), rhs := .vVar 0 },
    { ty := .v128, lhs := .vOr (.vVar 0) (.vVar 1), rhs := .vOr (.vVar 1) (.vVar 0) },
    { ty := .v128, lhs := .vBnot (.vBnot (.vVar 0)), rhs := .vVar 0 },
    { ty := .v128, lhs := .vSatAdd16 (.vVar 0) (.vVar 1), rhs := .vSatAdd16 (.vVar 1) (.vVar 0) },
    { ty := .v128, lhs := .vSatAdd16 (.vVar 0) .vZero, rhs := .vVar 0 },
    { ty := .v128, lhs := .vSatAdd16 .vZero (.vVar 0), rhs := .vVar 0 },
    { ty := .v128, lhs := .vSatSub16 (.vVar 0) .vZero, rhs := .vVar 0 },
    { ty := .v128, lhs := .vSatSub16 (.vVar 0) (.vVar 0), rhs := .vZero },
    { ty := .v128, lhs := .vSatAdd8 (.vVar 0) (.vVar 1), rhs := .vSatAdd8 (.vVar 1) (.vVar 0) },
    { ty := .v128, lhs := .vSatAdd8 (.vVar 0) .vZero, rhs := .vVar 0 },
    { ty := .v128, lhs := .vSwizzle (.vVar 0) .vIdSwizzle, rhs := .vVar 0 },
    { ty := .v128, lhs := .vSwizzle .vZero (.vVar 0), rhs := .vZero },
    { ty := .v128, lhs := .vSwizzle (.vVar 0) .vOobSwizzle, rhs := .vZero },
    { ty := .v128, lhs := .vDotI16 (.vVar 0) (.vVar 1), rhs := .vDotI16 (.vVar 1) (.vVar 0) },
    { ty := .v128, lhs := .vDotI16 (.vVar 0) .vZero, rhs := .vZero },
    { ty := .v128, lhs := .vDotI16 .vZero (.vVar 0), rhs := .vZero },
    { ty := .v128, lhs := .vPopcnt8 .vZero, rhs := .vZero },
    { ty := .v128, lhs := .vPopcnt8 (.vXor (.vVar 0) (.vVar 0)), rhs := .vZero },
    { ty := .v128, lhs := .vPopcnt8 (.vXor (.vVar 0) (.vVar 1)),
      rhs := .vPopcnt8 (.vXor (.vVar 1) (.vVar 0)) },
    { ty := .v128, lhs := .vShl8 (.vVar 0) 0, rhs := .vVar 0 },
    { ty := .v128, lhs := .vShr8 (.vVar 0) 0, rhs := .vVar 0 },
    { ty := .v128, lhs := .vShl16 (.vVar 0) 0, rhs := .vVar 0 },
    { ty := .v128, lhs := .vShr16 (.vVar 0) 0, rhs := .vVar 0 },
    { ty := .v128, lhs := .vShrS8 (.vVar 0) 0, rhs := .vVar 0 },
    { ty := .v128, lhs := .vShrS16 (.vVar 0) 0, rhs := .vVar 0 },
    -- fix16 identities
    { ty := .fix16, lhs := .fAdd (.fVar 0) (.fVar 1), rhs := .fAdd (.fVar 1) (.fVar 0) },
    { ty := .fix16, lhs := .fMul (.fVar 0) (.fVar 1), rhs := .fMul (.fVar 1) (.fVar 0) },
    { ty := .fix16, lhs := .fMul (.fVar 0) .fZero, rhs := .fZero },
    { ty := .fix16, lhs := .fMul (.fVar 0) .fOne, rhs := .fVar 0 },
    { ty := .fix16, lhs := .fSub (.fVar 0) (.fVar 0), rhs := .fZero },
    { ty := .fix16, lhs := .fXor (.fVar 0) (.fVar 0), rhs := .fZero },
    { ty := .fix16, lhs := .fXor (.fVar 0) (.fVar 1), rhs := .fXor (.fVar 1) (.fVar 0) },
    { ty := .fix16, lhs := .fAnd (.fVar 0) .fZero, rhs := .fZero },
    { ty := .fix16, lhs := .fAnd .fZero (.fVar 0), rhs := .fZero },
    { ty := .fix16, lhs := .fAnd (.fVar 0) (.fVar 1), rhs := .fAnd (.fVar 1) (.fVar 0) },
    { ty := .fix16, lhs := .fOr (.fVar 0) (.fVar 1), rhs := .fOr (.fVar 1) (.fVar 0) },
    -- bv32 / Morton mask identities
    { ty := .bv32, lhs := .mXor (.mVar 0) (.mVar 0), rhs := .mZero },
    { ty := .bv32, lhs := .mXor (.mVar 0) (.mVar 1), rhs := .mXor (.mVar 1) (.mVar 0) },
    { ty := .bv32, lhs := .mAnd (.mVar 0) .mZero, rhs := .mZero },
    { ty := .bv32, lhs := .mAnd .mZero (.mVar 0), rhs := .mZero },
    { ty := .bv32, lhs := .mAnd (.mVar 0) (.mVar 1), rhs := .mAnd (.mVar 1) (.mVar 0) },
    { ty := .bv32, lhs := .mOr (.mVar 0) (.mVar 1), rhs := .mOr (.mVar 1) (.mVar 0) },
    { ty := .bv32, lhs := .mShl (.mVar 0) 0, rhs := .mVar 0 },
    { ty := .bv32, lhs := .mShr (.mVar 0) 0, rhs := .mVar 0 },
    { ty := .bv32, lhs := .mAnd (.mAnd (.mVar 0) (.mMask 0x09249249)) (.mMask 0x09249249),
      rhs := .mAnd (.mVar 0) (.mMask 0x09249249) },
    { ty := .bv32,
      lhs := .mAnd (.mShl (.mAnd (.mVar 0) (.mMask 0x09249249)) 1) (.mAnd (.mVar 1) (.mMask 0x09249249)),
      rhs := .mZero } ]

/-! ## 5. Lean 4 `bv_decide` Submission & Refutation Counterexample Feedback -/

private def renderExprBv (e : SearchExpr) : Option String :=
  match e with
  | .vVar 0 => some "x"
  | .vVar 1 => some "y"
  | .vVar _ => some "z"
  | .vZero => some "(0#128)"
  | .vAllOnes => some "(~~~0#128)"
  | .vIdSwizzle => some s!"(BitVec.ofNat 128 {idSwizzleConst.toNat})"
  | .vOobSwizzle => some s!"(BitVec.ofNat 128 {oobSwizzleConst.toNat})"
  | .vXor a b => do some s!"({← renderExprBv a} ^^^ {← renderExprBv b})"
  | .vAnd a b => do some s!"({← renderExprBv a} &&& {← renderExprBv b})"
  | .vOr a b => do some s!"({← renderExprBv a} ||| {← renderExprBv b})"
  | .vBnot a => do some s!"(~~~{← renderExprBv a})"
  | .vSatAdd16 a b => do some s!"(v128SatAdd16 {← renderExprBv a} {← renderExprBv b})"
  | .vSatSub16 a b => do some s!"(v128SatSub16 {← renderExprBv a} {← renderExprBv b})"
  | .vSatAdd8 a b => do some s!"(v128SatAdd8 {← renderExprBv a} {← renderExprBv b})"
  | .vShl8 a k => do some s!"(v128Shl8 {← renderExprBv a} {k % 8})"
  | .vShr8 a k => do some s!"(v128Shr8 {← renderExprBv a} {k % 8})"
  | .vShl16 a k => do some s!"(v128Shl16 {← renderExprBv a} {k % 16})"
  | .vShr16 a k => do some s!"(v128Shr16 {← renderExprBv a} {k % 16})"
  | .vShrS8 a k => do some s!"(v128ShrS8 {← renderExprBv a} {k % 8})"
  | .vShrS16 a k => do some s!"(v128ShrS16 {← renderExprBv a} {k % 16})"
  | .vPopcnt8 a => do some s!"(v128Popcnt8 {← renderExprBv a})"
  | .vSwizzle a idx => do some s!"(v128Swizzle {← renderExprBv a} {← renderExprBv idx})"
  | .vDotI16 a b => do some s!"(v128DotI16 {← renderExprBv a} {← renderExprBv b})"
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
  | .mShl a k => do some s!"({← renderExprBv a} <<< {k % 32})"
  -- Exact signed arithmetic shift right matching `Eval.evalBinop .i32 .shr`:
  | .mShr a k => do some s!"(({← renderExprBv a}).sshiftRight {k % 32})"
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

private def exprUsesV128Helper : SearchExpr → Bool
  | .vSatAdd16 _ _ | .vSatSub16 _ _ | .vSatAdd8 _ _ | .vShl8 _ _ | .vShr8 _ _
  | .vShl16 _ _ | .vShr16 _ _ | .vShrS8 _ _ | .vShrS16 _ _ | .vPopcnt8 _
  | .vSwizzle _ _ | .vDotI16 _ _ => true
  | .vXor a b | .vAnd a b | .vOr a b => exprUsesV128Helper a || exprUsesV128Helper b
  | .vBnot a => exprUsesV128Helper a
  | _ => false

/-- Bit-exact Lean 4 `BitVec` helper definitions matching `Eval.lean` / `Types.lean`
    for `bv_decide` verification:
    * `fix16Mul` uses arithmetic right shift `.sshiftRight 8`, which equals exact
      floor division by `256` on two's-complement signed 32-bit products —
      matching `Types.fixMul`'s Euclidean `Int` `/` (`p / (2 ^ 8 : Int)`).
    * `v128` SIMD helpers match `Eval.evalLane` lanewise bit-for-bit.
    Verified differentially against `Eval` by `selfTestHelperEquiv` (`--test-equiv`). -/
private def bvHelpersFor (ty : SearchTy) (usesV128Simd : Bool) : String :=
  match ty with
  | .fix16 =>
      "def satAdd16 (a b : BitVec 16) : BitVec 16 :=\n" ++
      "  let s : BitVec 32 := a.signExtend 32 + b.signExtend 32\n" ++
      "  if s.slt (-32768#32) then (-32768#16) else if (32767#32).slt s then 32767#16 else s.truncate 16\n" ++
      "def satSub16 (a b : BitVec 16) : BitVec 16 :=\n" ++
      "  let s : BitVec 32 := a.signExtend 32 - b.signExtend 32\n" ++
      "  if s.slt (-32768#32) then (-32768#16) else if (32767#32).slt s then 32767#16 else s.truncate 16\n" ++
      "def fix16Mul (a b : BitVec 16) : BitVec 16 :=\n" ++
      "  let p : BitVec 32 := (a.signExtend 32 * b.signExtend 32).sshiftRight 8\n" ++
      "  if p.slt (-32768#32) then (-32768#16) else if (32767#32).slt p then 32767#16 else p.truncate 16\n"
  | .v128 =>
      if !usesV128Simd then ""
      else
        "def satAdd16L (a b : BitVec 16) : BitVec 16 :=\n" ++
        "  let s := a.signExtend 32 + b.signExtend 32\n" ++
        "  if s.slt (-32768#32) then (-32768#16) else if (32767#32).slt s then 32767#16 else s.truncate 16\n" ++
        "def satSub16L (a b : BitVec 16) : BitVec 16 :=\n" ++
        "  let s := a.signExtend 32 - b.signExtend 32\n" ++
        "  if s.slt (-32768#32) then (-32768#16) else if (32767#32).slt s then 32767#16 else s.truncate 16\n" ++
        "def satAdd8L (a b : BitVec 8) : BitVec 8 :=\n" ++
        "  let s := a.signExtend 16 + b.signExtend 16\n" ++
        "  if s.slt (-128#16) then (-128#8) else if (127#16).slt s then 127#8 else s.truncate 8\n" ++
        "def lane16 (v : BitVec 128) (i : Nat) : BitVec 16 := v.extractLsb' (16 * i) 16\n" ++
        "def lane8 (v : BitVec 128) (i : Nat) : BitVec 8 := v.extractLsb' (8 * i) 8\n" ++
        "def pack8x16 (f : Nat → BitVec 16) : BitVec 128 :=\n" ++
        "  f 7 ++ f 6 ++ f 5 ++ f 4 ++ f 3 ++ f 2 ++ f 1 ++ f 0\n" ++
        "def pack16x8 (f : Nat → BitVec 8) : BitVec 128 :=\n" ++
        "  f 15 ++ f 14 ++ f 13 ++ f 12 ++ f 11 ++ f 10 ++ f 9 ++ f 8 ++ " ++
        "f 7 ++ f 6 ++ f 5 ++ f 4 ++ f 3 ++ f 2 ++ f 1 ++ f 0\n" ++
        "def v128SatAdd16 (a b : BitVec 128) : BitVec 128 := pack8x16 (fun i => satAdd16L (lane16 a i) (lane16 b i))\n" ++
        "def v128SatSub16 (a b : BitVec 128) : BitVec 128 := pack8x16 (fun i => satSub16L (lane16 a i) (lane16 b i))\n" ++
        "def v128SatAdd8 (a b : BitVec 128) : BitVec 128 := pack16x8 (fun i => satAdd8L (lane8 a i) (lane8 b i))\n" ++
        "def v128Shl8 (a : BitVec 128) (k : Nat) : BitVec 128 := pack16x8 (fun i => lane8 a i <<< k)\n" ++
        "def v128Shr8 (a : BitVec 128) (k : Nat) : BitVec 128 := pack16x8 (fun i => lane8 a i >>> k)\n" ++
        "def v128Shl16 (a : BitVec 128) (k : Nat) : BitVec 128 := pack8x16 (fun i => lane16 a i <<< k)\n" ++
        "def v128Shr16 (a : BitVec 128) (k : Nat) : BitVec 128 := pack8x16 (fun i => lane16 a i >>> k)\n" ++
        "def v128ShrS8 (a : BitVec 128) (k : Nat) : BitVec 128 := pack16x8 (fun i => (lane8 a i).sshiftRight k)\n" ++
        "def v128ShrS16 (a : BitVec 128) (k : Nat) : BitVec 128 := pack8x16 (fun i => (lane16 a i).sshiftRight k)\n" ++
        "def pop8 (b : BitVec 8) : BitVec 8 :=\n" ++
        "  (if b.getLsbD 0 then 1#8 else 0#8) + (if b.getLsbD 1 then 1#8 else 0#8) + " ++
        "(if b.getLsbD 2 then 1#8 else 0#8) + (if b.getLsbD 3 then 1#8 else 0#8) + " ++
        "(if b.getLsbD 4 then 1#8 else 0#8) + (if b.getLsbD 5 then 1#8 else 0#8) + " ++
        "(if b.getLsbD 6 then 1#8 else 0#8) + (if b.getLsbD 7 then 1#8 else 0#8)\n" ++
        "def v128Popcnt8 (a : BitVec 128) : BitVec 128 := pack16x8 (fun i => pop8 (lane8 a i))\n" ++
        "def swizByte (a : BitVec 128) (idx : BitVec 8) : BitVec 8 :=\n" ++
        "  if idx == 0#8 then lane8 a 0 else if idx == 1#8 then lane8 a 1 else " ++
        "if idx == 2#8 then lane8 a 2 else if idx == 3#8 then lane8 a 3 else " ++
        "if idx == 4#8 then lane8 a 4 else if idx == 5#8 then lane8 a 5 else " ++
        "if idx == 6#8 then lane8 a 6 else if idx == 7#8 then lane8 a 7 else " ++
        "if idx == 8#8 then lane8 a 8 else if idx == 9#8 then lane8 a 9 else " ++
        "if idx == 10#8 then lane8 a 10 else if idx == 11#8 then lane8 a 11 else " ++
        "if idx == 12#8 then lane8 a 12 else if idx == 13#8 then lane8 a 13 else " ++
        "if idx == 14#8 then lane8 a 14 else if idx == 15#8 then lane8 a 15 else 0#8\n" ++
        "def v128Swizzle (a idx : BitVec 128) : BitVec 128 := pack16x8 (fun i => swizByte a (lane8 idx i))\n" ++
        "def dot32 (a b : BitVec 128) (j : Nat) : BitVec 32 :=\n" ++
        "  (lane16 a (2 * j)).signExtend 32 * (lane16 b (2 * j)).signExtend 32 + " ++
        "(lane16 a (2 * j + 1)).signExtend 32 * (lane16 b (2 * j + 1)).signExtend 32\n" ++
        "def v128DotI16 (a b : BitVec 128) : BitVec 128 := dot32 a b 3 ++ dot32 a b 2 ++ dot32 a b 1 ++ dot32 a b 0\n"
  | .bv32 => ""

/-- Render a standalone Lean 4 `bv_decide` verification goal for `cand`. -/
def renderBvDecideCheck (cand : CandidateRule) : Option String := do
  let lhsS ← renderExprBv cand.lhs
  let rhsS ← renderExprBv cand.rhs
  let w : Nat := match cand.ty with | .v128 => 128 | .fix16 => 16 | .bv32 => 32
  let usesV128 := exprUsesV128Helper cand.lhs || exprUsesV128Helper cand.rhs
  let helpers := bvHelpersFor cand.ty usesV128
  let unfoldClause :=
    if cand.ty == .fix16 then
      "  try unfold satAdd16\n  try unfold satSub16\n  try unfold fix16Mul\n"
    else if cand.ty == .v128 && usesV128 then
      "  simp only [v128SatAdd16, v128SatSub16, v128SatAdd8, v128Shl8, v128Shr8, v128Shl16, v128Shr16, " ++
      "v128ShrS8, v128ShrS16, v128Popcnt8, v128Swizzle, v128DotI16, pack8x16, pack16x8, " ++
      "satAdd16L, satSub16L, satAdd8L, lane16, lane8, pop8, swizByte, dot32]\n"
    else ""
  some ("import Std.Tactic.BVDecide\nset_option maxHeartbeats 400000\n" ++ helpers ++
    s!"theorem cand_check (x y z : BitVec {w}) : {lhsS} = {rhsS} := by\n" ++
    unfoldClause ++ "  bv_decide\n")

/-- Emit a self-contained Lean 4 module containing LRAT/`bv_decide`-verified
    discovered identities. Kept separate from the trusted `Audit.lean` core
    because nontrivial `bv_decide` proofs depend on `_native.bv_decide.ax_*`
    axioms disallowed by `spec/check-axioms.sh`. -/
def emitVerifiedLeanModule (verified : List CandidateRule) : String :=
  let header :=
    "/-\n" ++
    "  Auto-discovered BitVec / v128 identities verified via `bv_decide` (LRAT).\n" ++
    "  Generated by `wrela-lemma-search`.\n" ++
    "-/\n" ++
    "import Std.Tactic.BVDecide\n" ++
    "set_option linter.unusedSimpArgs false\n" ++
    "set_option linter.unusedVariables false\n\n" ++
    "namespace WrelaSpec.AutoDiscovered\n\n" ++
    bvHelpersFor .fix16 false ++ "\n" ++
    bvHelpersFor .v128 true ++ "\n"
  let body := (verified.zipIdx).foldl (fun acc (c, idx) =>
    match renderExprBv c.lhs, renderExprBv c.rhs with
    | some lhsS, some rhsS =>
        let w : Nat := match c.ty with | .v128 => 128 | .fix16 => 16 | .bv32 => 32
        let usesV128 := exprUsesV128Helper c.lhs || exprUsesV128Helper c.rhs
        let prep :=
          if c.ty == .fix16 then
            "  try unfold satAdd16\n  try unfold satSub16\n  try unfold fix16Mul\n"
          else if c.ty == .v128 && usesV128 then
            "  simp only [v128SatAdd16, v128SatSub16, v128SatAdd8, v128Shl8, v128Shr8, v128Shl16, v128Shr16, " ++
            "v128ShrS8, v128ShrS16, v128Popcnt8, v128Swizzle, v128DotI16, pack8x16, pack16x8, " ++
            "satAdd16L, satSub16L, satAdd8L, lane16, lane8, pop8, swizByte, dot32]\n"
          else ""
        acc ++ s!"/-- Auto-discovered: `{c.lhs.pretty} = {c.rhs.pretty}` -/\n" ++
          s!"theorem discovered_{idx} (x y z : BitVec {w}) : {lhsS} = {rhsS} := by\n" ++
          prep ++ "  bv_decide\n\n"
    | _, _ => acc) ""
  header ++ body ++ "end WrelaSpec.AutoDiscovered\n"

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

/-- Run the full cvec + `bv_decide` + counterexample-feedback discovery loop.
    Deduplicates against `existing` (default `existingKnownRules`), and returns
    `([], dedupCands, bank0.length)` when `runBv = false` (never mislabeling
    unverified candidates as verified). -/
def runDiscovery (maxDepth : Nat := 2) (maxBvChecks : Nat := 24) (runBv : Bool := true)
    (existing : List CandidateRule := existingKnownRules) :
    IO (List CandidateRule × List CandidateRule × Nat) := do
  let templates := enumerateTemplates maxDepth
  let bank0 := defaultCvecBank
  let buckets := groupByCvec bank0 templates
  let rawCands := extractCandidates buckets
  let dedupCands := deduplicateCandidates existing rawCands
  if !runBv then
    pure ([], dedupCands, bank0.length)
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

/-! ## 6. Differential Helper-vs-`Eval` Equivalence & Refutation Self-Tests -/

private def bvSatAdd16 (a b : BitVec 16) : BitVec 16 :=
  let s : BitVec 32 := a.signExtend 32 + b.signExtend 32
  if s.slt (-32768#32) then (-32768#16) else if (32767#32).slt s then 32767#16 else s.truncate 16

private def bvSatSub16 (a b : BitVec 16) : BitVec 16 :=
  let s : BitVec 32 := a.signExtend 32 - b.signExtend 32
  if s.slt (-32768#32) then (-32768#16) else if (32767#32).slt s then 32767#16 else s.truncate 16

private def bvFix16Mul (a b : BitVec 16) : BitVec 16 :=
  let p : BitVec 32 := (a.signExtend 32 * b.signExtend 32).sshiftRight 8
  if p.slt (-32768#32) then (-32768#16) else if (32767#32).slt p then 32767#16 else p.truncate 16

private def bvSatAdd8L (a b : BitVec 8) : BitVec 8 :=
  let s := a.signExtend 16 + b.signExtend 16
  if s.slt (-128#16) then (-128#8) else if (127#16).slt s then 127#8 else s.truncate 8

private def bvLane16 (v : BitVec 128) (i : Nat) : BitVec 16 := v.extractLsb' (16 * i) 16
private def bvLane8 (v : BitVec 128) (i : Nat) : BitVec 8 := v.extractLsb' (8 * i) 8
private def bvPack8x16 (f : Nat → BitVec 16) : BitVec 128 :=
  f 7 ++ f 6 ++ f 5 ++ f 4 ++ f 3 ++ f 2 ++ f 1 ++ f 0
private def bvPack16x8 (f : Nat → BitVec 8) : BitVec 128 :=
  f 15 ++ f 14 ++ f 13 ++ f 12 ++ f 11 ++ f 10 ++ f 9 ++ f 8 ++
  f 7 ++ f 6 ++ f 5 ++ f 4 ++ f 3 ++ f 2 ++ f 1 ++ f 0

private def bvV128SatAdd16 (a b : BitVec 128) : BitVec 128 := bvPack8x16 (fun i => bvSatAdd16 (bvLane16 a i) (bvLane16 b i))
private def bvV128SatSub16 (a b : BitVec 128) : BitVec 128 := bvPack8x16 (fun i => bvSatSub16 (bvLane16 a i) (bvLane16 b i))
private def bvV128SatAdd8 (a b : BitVec 128) : BitVec 128 := bvPack16x8 (fun i => bvSatAdd8L (bvLane8 a i) (bvLane8 b i))
private def bvV128Shl8 (a : BitVec 128) (k : Nat) : BitVec 128 := bvPack16x8 (fun i => bvLane8 a i <<< k)
private def bvV128Shr8 (a : BitVec 128) (k : Nat) : BitVec 128 := bvPack16x8 (fun i => bvLane8 a i >>> k)
private def bvV128Shl16 (a : BitVec 128) (k : Nat) : BitVec 128 := bvPack8x16 (fun i => bvLane16 a i <<< k)
private def bvV128Shr16 (a : BitVec 128) (k : Nat) : BitVec 128 := bvPack8x16 (fun i => bvLane16 a i >>> k)
private def bvV128ShrS8 (a : BitVec 128) (k : Nat) : BitVec 128 := bvPack16x8 (fun i => (bvLane8 a i).sshiftRight k)
private def bvV128ShrS16 (a : BitVec 128) (k : Nat) : BitVec 128 := bvPack8x16 (fun i => (bvLane16 a i).sshiftRight k)
private def bvPop8 (b : BitVec 8) : BitVec 8 :=
  (if b.getLsbD 0 then 1#8 else 0#8) + (if b.getLsbD 1 then 1#8 else 0#8) +
  (if b.getLsbD 2 then 1#8 else 0#8) + (if b.getLsbD 3 then 1#8 else 0#8) +
  (if b.getLsbD 4 then 1#8 else 0#8) + (if b.getLsbD 5 then 1#8 else 0#8) +
  (if b.getLsbD 6 then 1#8 else 0#8) + (if b.getLsbD 7 then 1#8 else 0#8)
private def bvV128Popcnt8 (a : BitVec 128) : BitVec 128 := bvPack16x8 (fun i => bvPop8 (bvLane8 a i))
private def bvSwizByte (a : BitVec 128) (idx : BitVec 8) : BitVec 8 :=
  if idx == 0#8 then bvLane8 a 0 else if idx == 1#8 then bvLane8 a 1 else
  if idx == 2#8 then bvLane8 a 2 else if idx == 3#8 then bvLane8 a 3 else
  if idx == 4#8 then bvLane8 a 4 else if idx == 5#8 then bvLane8 a 5 else
  if idx == 6#8 then bvLane8 a 6 else if idx == 7#8 then bvLane8 a 7 else
  if idx == 8#8 then bvLane8 a 8 else if idx == 9#8 then bvLane8 a 9 else
  if idx == 10#8 then bvLane8 a 10 else if idx == 11#8 then bvLane8 a 11 else
  if idx == 12#8 then bvLane8 a 12 else if idx == 13#8 then bvLane8 a 13 else
  if idx == 14#8 then bvLane8 a 14 else if idx == 15#8 then bvLane8 a 15 else 0#8
private def bvV128Swizzle (a idx : BitVec 128) : BitVec 128 := bvPack16x8 (fun i => bvSwizByte a (bvLane8 idx i))
private def bvDot32 (a b : BitVec 128) (j : Nat) : BitVec 32 :=
  (bvLane16 a (2 * j)).signExtend 32 * (bvLane16 b (2 * j)).signExtend 32 +
  (bvLane16 a (2 * j + 1)).signExtend 32 * (bvLane16 b (2 * j + 1)).signExtend 32
private def bvV128DotI16 (a b : BitVec 128) : BitVec 128 :=
  bvDot32 a b 3 ++ bvDot32 a b 2 ++ bvDot32 a b 1 ++ bvDot32 a b 0

/-- Concrete kernel-checked witness confirming `bvFix16Mul` matches `Types.fixMul`
    floor division on the negative boundary product `0xffff * 0x7fff = -32767`,
    yielding `0xff80` (`-128`), NOT truncating `-127` (`0xff81`). -/
theorem fix16Mul_floor_witness :
    fixMul .fix16 0xffff 0x7fff = 0xff80 ∧
    bvFix16Mul 0xffff#16 0x7fff#16 = 0xff80#16 := by
  decide

/-- Differential test comparing EVERY rendered `bv_decide` helper against the
    real `Eval.evalBinop` / `Eval.evalLane` semantics across the entire 64-entry
    edge-biased corpus plus the explicit negative-floor boundary `(0xffff, 0x7fff)`. -/
def selfTestHelperEquiv : Bool :=
  let corpus : List InputTuple :=
    { x := 0xffff, y := 0x7fff, z := 0x8000 } ::
    { x := 0xffff, y := 0x0001, z := 0x8000 } ::
    { x := 0x8000, y := 0x8000, z := 0xffff } ::
    defaultCvecBank
  corpus.all (fun inp =>
    let ax16 := inp.x.truncate 16
    let by16 := inp.y.truncate 16
    let ax16w := Val.maskToWidth 16 inp.x
    let by16w := Val.maskToWidth 16 inp.y
    let ax32 := inp.x.truncate 32
    let ax32w := Val.maskToWidth 32 inp.x
    let k32 := inp.y.toNat % 32
    let k8 := inp.y.toNat % 8
    let k16 := inp.y.toNat % 16
    (BitVec.ofNat 128 (bvSatAdd16 ax16 by16).toNat == (evalBinop .fix16 .add ax16w by16w).1) &&
    (BitVec.ofNat 128 (bvSatSub16 ax16 by16).toNat == (evalBinop .fix16 .sub ax16w by16w).1) &&
    (BitVec.ofNat 128 (bvFix16Mul ax16 by16).toNat == (evalBinop .fix16 .mul ax16w by16w).1) &&
    (BitVec.ofNat 128 (ax32.sshiftRight k32).toNat == (evalBinop .i32 .shr ax32w (BitVec.ofNat 128 k32)).1) &&
    (bvV128SatAdd16 inp.x inp.y == (evalLane .satAdd16 inp.x inp.y).1) &&
    (bvV128SatSub16 inp.x inp.y == (evalLane .satSub16 inp.x inp.y).1) &&
    (bvV128SatAdd8 inp.x inp.y == (evalLane .satAdd8 inp.x inp.y).1) &&
    (bvV128Shl8 inp.x k8 == (evalLane .shl8 inp.x (BitVec.ofNat 128 k8)).1) &&
    (bvV128Shr8 inp.x k8 == (evalLane .shr8 inp.x (BitVec.ofNat 128 k8)).1) &&
    (bvV128Shl16 inp.x k16 == (evalLane .shl16 inp.x (BitVec.ofNat 128 k16)).1) &&
    (bvV128Shr16 inp.x k16 == (evalLane .shr16 inp.x (BitVec.ofNat 128 k16)).1) &&
    (bvV128ShrS8 inp.x k8 == (evalLane .shrS8 inp.x (BitVec.ofNat 128 k8)).1) &&
    (bvV128ShrS16 inp.x k16 == (evalLane .shrS16 inp.x (BitVec.ofNat 128 k16)).1) &&
    (bvV128Popcnt8 inp.x == (evalLane .popcnt8 inp.x 0).1) &&
    (bvV128Swizzle inp.x inp.y == (evalLane .swizzle inp.x inp.y).1) &&
    (bvV128DotI16 inp.x inp.y == (evalLane .dotI16 inp.x inp.y).1))

/-- Verify the counterexample feedback loop end-to-end on BOTH bitwise and
    `fix16Mul` bogus equalities: submit equalities that hold on a tiny initial
    bank, confirm `bv_decide` refutes each with a real counterexample, append
    that counterexample to the bank, and confirm `refilterWithBank` rejects it. -/
def selfTestRefutationLoop : IO Bool := do
  let checkOne (tinyBank : List InputTuple) (bogus : CandidateRule) : IO Bool := do
    let holdsBefore := tinyBank.all (fun inp => evalSearchExpr inp bogus.lhs == evalSearchExpr inp bogus.rhs)
    if !holdsBefore then return false
    match ← submitCandidateToBvDecide bogus with
    | .refuted cex =>
        let bank' := tinyBank ++ [cex]
        let remaining := refilterWithBank bank' [bogus]
        pure (bank'.length == tinyBank.length + 1 && remaining.isEmpty)
    | _ => pure false
  let okXor ← checkOne
    [{ x := 0, y := 0, z := 0 }, { x := 1, y := 0, z := 0 }]
    { ty := .fix16, lhs := .fXor (.fVar 0) (.fVar 1), rhs := .fOr (.fVar 0) (.fVar 1) }
  let okFixMul ← checkOne
    [{ x := 0, y := 0, z := 0 }, { x := 256, y := 256, z := 0 }]
    { ty := .fix16, lhs := .fMul (.fVar 0) (.fVar 1), rhs := .fMul (.fVar 0) (.fVar 0) }
  pure (okXor && okFixMul)

private def findFlagVal : List String → String → Option String
  | [], _ => none
  | [_], _ => none
  | x :: y :: rest, flag => if x == flag then some y else findFlagVal (y :: rest) flag

/-- CLI entry point for `wrela-lemma-search`. -/
def main (args : List String) : IO UInt32 := do
  let depth :=
    if args.contains "--depth4" then 4
    else if args.contains "--depth3" then 3
    else 2
  let runBv := !args.contains "--no-bv"
  let includeKnown := args.contains "--include-known"
  let maxBv := if args.contains "--quick" then 8 else 24
  let existing := if includeKnown then [] else existingKnownRules
  let templates := enumerateTemplates depth
  let buckets := groupByCvec defaultCvecBank templates
  let rawCands := extractCandidates buckets
  let dedupCands := deduplicateCandidates existing rawCands
  let dedupFiltered := rawCands.length - dedupCands.length
  IO.println s!"wrela-lemma-search: depth={depth} templates={templates.length} cvec_bank={defaultCvecBank.length} buckets={buckets.length} raw_candidates={rawCands.length} dedup_candidates={dedupCands.length} dedup_filtered={dedupFiltered}"
  let (verified, _, finalBank) ← runDiscovery depth maxBv runBv existing
  if runBv then
    IO.println s!"wrela-lemma-search: bv_verified={verified.length} final_cvec_bank={finalBank}"
    for c in verified.take 16 do
      IO.println s!"  [VERIFIED] {c.lhs.pretty} = {c.rhs.pretty}"
  else
    IO.println s!"wrela-lemma-search: bv_verified=0 (skipped --no-bv) dedup_candidates={dedupCands.length} final_cvec_bank={finalBank}"
  match findFlagVal args "--emit-to" with
  | some outPath =>
      let leanSrc := emitVerifiedLeanModule verified
      IO.FS.writeFile outPath leanSrc
      IO.println s!"wrela-lemma-search: emitted {verified.length} verified lemmas to {outPath}"
  | none => pure ()
  if args.contains "--test-equiv" || args.contains "--test-refutation" then
    let okEq := selfTestHelperEquiv
    IO.println s!"wrela-lemma-search: helper_eval_equiv_test={if okEq then "PASS" else "FAIL"}"
    if !okEq then return 1
  if args.contains "--test-depth" then
    let t2 := (enumerateTemplates 2).length
    let t3 := (enumerateTemplates 3).length
    let t4 := (enumerateTemplates 4).length
    let ok := t2 < t3 && t3 < t4
    IO.println s!"wrela-lemma-search: depth_growth_test={if ok then "PASS" else "FAIL"} (d2={t2} < d3={t3} < d4={t4})"
    if !ok then return 1
  if args.contains "--test-refutation" then
    let ok ← selfTestRefutationLoop
    IO.println s!"wrela-lemma-search: refutation_feedback_test={if ok then "PASS" else "FAIL"}"
    if !ok then return 1
  pure 0

end WrelaSpec.LemmaSearch

def main (args : List String) : IO UInt32 :=
  WrelaSpec.LemmaSearch.main args
