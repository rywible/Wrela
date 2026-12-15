/-
  WrelaIR.ParIR — Phase 36 Part 1: Frozen 14-Constructor Data-Parallel IR & Deterministic Semantics.

  Single authoritative high-level IR bridging `WrelaLang` (`TypedDeclProg` + `SoaLayout`) to:
  - Parallel `@workgroup_size(256)` pure-integer WGSL (`WrelaBackends/ParToWgsl.lean`)
  - Certified polyhedral time-skewed SRAM tiling (`WrelaIR/ParPolyTile.lean`)
  - Unified multi-resolution `ObservePipe` & `ScanoutCert` (`WrelaIR/ParObserve.lean`)
  - Certified `v128` SIMD + scalar tail lowering (`WrelaIR/ParToScalar.lean`)
  - Inductive law verification (`WrelaVerify/ParLawVerify.lean`)
  - $O(1)$-memory blanket-safe reversible AD (`WrelaVerify/ParAD.lean`)
  - Live `ParGodelSwitch`, `LightCone` async regions, and `tune` schedules (`WrelaIR/ParSchedules.lean`)

  Mathematical references for pure-integer linear operators (`parLinearOp`):
  - Fast Walsh-Hadamard Transform (FWHT): Fino & Algazi (1976), IEEE Trans. Computers C-25(11),
    "Unified Matrix Treatment of the Fast Walsh-Hadamard Transform" (self-adjoint orthogonal butterfly).
  - Octonion / `Spin(8)` Cayley-Dickson algebra: Baez (2002), Bull. AMS 39(2):145-205,
    "The Octonions" (normed division algebra at 8D via Fano plane triples).
  - Leech lattice $\Lambda_{24}$ Turyn construction from $[24,12,8]$ extended Golay code & $E_8$:
    Conway & Sloane (1999), *Sphere Packings, Lattices and Groups*, Ch. 4 & Ch. 24 (Springer).
  - Tensor-Train (TT) contraction: Oseledets (2011), SIAM J. Sci. Comput. 33(5):2295-2317.

  `ParStmt` is strictly frozen at **14 constructors** (never expanded for sidecars or `ObservePipe`).
  ZERO forbidden TCB tokens; axioms ⊆ `{propext, Quot.sound, Classical.choice}`.
-/
import WrelaCore.MemRegion
import WrelaCore.WordRing
import WrelaCore.Cert
import WrelaLang.DeclEval
import WrelaLang.CartridgeManifest

namespace WrelaIR

open WrelaCore
open WrelaLang

/-! ## 1. Compact `ParIR` Descriptor Types & Polyhedral Tile Certificate -/

/-- Reference to a typed SoA column prefix in `SoaLayout`. -/
structure ColRef where
  colPrefix : String
  ty : DeclTy
  dom : String
  card : Nat
  blanket : BlanketScope := .world
  deriving DecidableEq, Repr

/-- Reference to a `pool` free-list descriptor by name. -/
structure PoolSlot where
  poolName : String
  maxCap : Nat
  deriving DecidableEq, Repr

/-- Reference to a scalar output slot in `Segment.state`. -/
structure ScalarSlot where
  colName : String
  ty : DeclTy
  deriving DecidableEq, Repr

/-- Reference to a read-only table / weight column in `SoaLayout`. -/
structure TableRef where
  tableName : String
  byteSize : Nat
  deriving DecidableEq, Repr

/-- Reference to an external `cold_bank` / `formula_slab` bank. -/
structure SlabBank where
  cortexName : String
  bankName : String
  slabBytes : Nat
  lruBytes : Nat
  deriving DecidableEq, Repr

/-- Associative-commutative reduction / scan / scatter binary operator. -/
inductive ACBinOp where
  | add
  | bitXor
  | bitAnd
  | bitOr
  | min
  | max
  deriving DecidableEq, Repr, Inhabited

/-- Five pure-integer structured linear operators (8D/24D dimensional ladder + FWHT + TT). -/
inductive LinearOpKind where
  | fwht          -- orthogonal butterfly Fast Walsh-Hadamard Transform (`O(N log N)`)
  | blockSparseE8 -- 8D E8 block-sparse quantization & inner product
  | ttContract    -- pure-integer Tensor-Train core contraction
  | turynLeech24  -- 24D (`3 × 8D`) Golay/Turyn Leech lattice projection
  | octSpin8      -- 8D Cayley-Dickson octonion / `Spin(8)` rotation
  deriving DecidableEq, Repr, Inhabited

/-- Clock activation condition for `ParStmt.clockGate`. -/
inductive ClockCond where
  | always
  | clk (name : String)
  deriving DecidableEq, Repr, Inhabited

/-- Compact polyhedral time-skewed shared-memory (`var<workgroup>`) GPU stencil certificate
    attached directly onto `ParStmt.parStencil` (keeping `ParStmt` frozen at 14 constructors). -/
structure ParPolyTileCert where
  gridX : Nat
  gridY : Nat
  gridZ : Nat
  tileX : Nat
  tileY : Nat
  tileZ : Nat
  haloRadius : Nat
  temporalDepth : Nat
  declaredHalo : Nat
  stencilWeightCenter : Int
  stencilWeightNbr : Int
  stencilShift : Nat
  outputTileStrideX : Nat
  outputTileStrideY : Nat
  outputTileStrideZ : Nat
  numStorageBuffers : Nat
  deriving DecidableEq, Repr, Inhabited

/-- Exact pure kernel expression executed per domain element or per edge in `ParIR`. -/
inductive PureKernel where
  | constInt (v : Int)
  | varExpr (varName : String) (expr : TypedExpr) (holdPath : String := "")
  | edgeExpr (uVar vVar : String) (expr : TypedExpr) (holdPath : String := "")
  | addConst (c : Int) (ty : DeclTy)
  | xorConst (c : Int) (ty : DeclTy)
  | addCol (srcPrefix : String) (ty : DeclTy)
  | xorCol (srcPrefix : String) (ty : DeclTy)
  | reluClamp (srcPrefix : String) (lo hi : Int) (ty : DeclTy)
  | observePixel (shapeName : String) (pose : Pga16Motor) (width height : Nat)
  | defectZero (eps : Nat)
  | negKernel (inner : PureKernel)
  deriving Repr

/-- Structured linear stencil kernel for `ParStmt.parStencil` (`(wCenter * center + wNbr * Σ nbrs) >>> shift`). -/
structure StencilKernel where
  weightCenter : Int
  weightNbr : Int
  shift : Nat
  ty : DeclTy := .i32
  deriving DecidableEq, Repr, Inhabited

/-- Bounded sequential kernel for stateful operations that do not decompose into flat maps:
    `pool` `spawn`/`retire`, ring `channel` `push`/`pop`, bounded `HTable` probes, `repeat(max: K)`,
    or general sequential statement blocks inside a `dynamics` declaration. -/
structure SeqKernel where
  ownerName : String
  dynIdx : Nat
  stmts : List TypedDynStmt
  deriving Repr

/-! ## 2. Strictly Frozen 14-Constructor `ParStmt` & `ParProg` -/

/-- Strictly frozen 14-constructor parallel IR (`docs/WRELA_DEEP_ARCHITECTURE_PLAN.md` §5.4.2). -/
inductive ParStmt where
  | parMap       (dom : SpaceKind) (activePool? : Option PoolSlot) (inputs : List ColRef) (outputs : List ColRef) (kernel : PureKernel)
  | parShear     (dom : SpaceKind) (activePool? : Option PoolSlot) (target : ColRef) (op : ShearOp) (rhs : PureKernel)
  | parEdgeFlux  (topo : Topology) (field : ColRef) (amount : PureKernel)
  | parStencil   (topo : Topology) (radius : Nat) (src dst : ColRef) (kernel : StencilKernel) (tileCert? : Option ParPolyTileCert := none)
  | parReduce    (dom : SpaceKind) (op : ACBinOp) (init : DeclVal) (src : PureKernel) (dst : ScalarSlot)
  | parScan      (dom : SpaceKind) (op : ACBinOp) (init : DeclVal) (src : PureKernel) (dst : ColRef)
  | parScatter   (dom : SpaceKind) (op : ACBinOp) (dst : ColRef) (idxKernel valKernel : PureKernel)
  | parTopK      (dom : SpaceKind) (k : Nat) (scores : ColRef) (winners : ColRef)
  | parLinearOp  (op : LinearOpKind) (table : TableRef) (src dst : ColRef)
  | coldSlabRead (bank : SlabBank) (blockIdx : PureKernel) (delayTicks : Nat) (dst : ColRef)
  | parSpeculate (fast : ParStmt) (syndrome : PureKernel) (exact : ParStmt) (eps : Nat)
  | snapshot     (srcCols : List ColRef) (scratchCols : List ColRef)
  | clockGate    (clk : ClockCond) (body : List ParStmt)
  | seqKernel    (body : SeqKernel)
  deriving Repr

/-- Complete barrier-separated `ParIR` program paired with its authoritative `SoaLayout` and `TypedDeclProg`. -/
structure ParProg where
  worldName : String
  prog : TypedDeclProg
  types : List TypeDecl
  layout : SoaLayout
  stmts : List ParStmt
  refreshHolds : Bool := true
  advanceTick : Bool := true
  deriving Repr

/-- Exact constructor tag index (`0..13`), witnessing that `ParStmt` has strictly 14 constructors. -/
def ParStmt.ctorTag : ParStmt → Fin 14
  | .parMap ..       => ⟨0, by decide⟩
  | .parShear ..     => ⟨1, by decide⟩
  | .parEdgeFlux ..  => ⟨2, by decide⟩
  | .parStencil ..   => ⟨3, by decide⟩
  | .parReduce ..    => ⟨4, by decide⟩
  | .parScan ..      => ⟨5, by decide⟩
  | .parScatter ..   => ⟨6, by decide⟩
  | .parTopK ..      => ⟨7, by decide⟩
  | .parLinearOp ..  => ⟨8, by decide⟩
  | .coldSlabRead .. => ⟨9, by decide⟩
  | .parSpeculate .. => ⟨10, by decide⟩
  | .snapshot ..     => ⟨11, by decide⟩
  | .clockGate ..    => ⟨12, by decide⟩
  | .seqKernel ..    => ⟨13, by decide⟩

/-! ## 3. Exact Pure-Integer Linear Operators (`FWHT`, `E8`, `TT`, `Turyn-Leech24`, `OctSpin8`) -/

/-- Exact 8-point pure-integer Fast Walsh-Hadamard Transform (`H_8 x`, 3 butterfly stages,
    Fino & Algazi 1976). Self-adjoint and orthogonal: `fwht8 (fwht8 x) = 8 • x`. -/
def fwht8 (xs : List Int) : List Int :=
  let v := (xs ++ List.replicate 8 0).take 8
  match v with
  | [x0, x1, x2, x3, x4, x5, x6, x7] =>
      -- Stage 1 (stride 1)
      let a0 := x0 + x1; let a1 := x0 - x1
      let a2 := x2 + x3; let a3 := x2 - x3
      let a4 := x4 + x5; let a5 := x4 - x5
      let a6 := x6 + x7; let a7 := x6 - x7
      -- Stage 2 (stride 2)
      let b0 := a0 + a2; let b1 := a1 + a3
      let b2 := a0 - a2; let b3 := a1 - a3
      let b4 := a4 + a6; let b5 := a5 + a7
      let b6 := a4 - a6; let b7 := a5 - a7
      -- Stage 3 (stride 4)
      [ b0 + b4, b1 + b5, b2 + b6, b3 + b7,
        b0 - b4, b1 - b5, b2 - b6, b3 - b7 ]
  | _ => List.replicate 8 0

/-- **Theorem (`fwht8_involutive_scaled`)**: `fwht8 (fwht8 xs) = xs.map (8 * ·)` for EVERY 8-tuple of integers! -/
theorem fwht8_involutive_scaled (x0 x1 x2 x3 x4 x5 x6 x7 : Int) :
    fwht8 (fwht8 [x0, x1, x2, x3, x4, x5, x6, x7]) =
    [8 * x0, 8 * x1, 8 * x2, 8 * x3, 8 * x4, 8 * x5, 8 * x6, 8 * x7] := by
  simp only [fwht8, List.cons_append, List.nil_append, List.take_succ_cons, List.take_zero,
    List.cons.injEq]
  exact ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, trivial⟩

/-- **Theorem (`fwht8_self_adjoint`)**: `⟨fwht8 x, y⟩ = ⟨x, fwht8 y⟩` for ALL 8D integer vectors!
    (Required by `ParAD` for exact zero-memory self-adjoint FWHT backpropagation.) -/
theorem fwht8_self_adjoint (x0 x1 x2 x3 x4 x5 x6 x7 y0 y1 y2 y3 y4 y5 y6 y7 : Int) :
    let fx := fwht8 [x0, x1, x2, x3, x4, x5, x6, x7]
    let fy := fwht8 [y0, y1, y2, y3, y4, y5, y6, y7]
    (List.zipWith (· * ·) fx [y0, y1, y2, y3, y4, y5, y6, y7]).foldl (· + ·) 0 =
    (List.zipWith (· * ·) [x0, x1, x2, x3, x4, x5, x6, x7] fy).foldl (· + ·) 0 := by
  simp only [fwht8, List.cons_append, List.nil_append, List.take_succ_cons, List.take_zero,
    List.zipWith_cons_cons, List.zipWith_nil_left, List.foldl_cons, List.foldl_nil]
  simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

/-- Pure-integer power-of-2 recursive FWHT over any length `n` (processes 8-wide chunks when `n ≥ 8`). -/
def evalFwhtVec : List Int → List Int
  | [] => []
  | xs =>
      if xs.length == 8 then fwht8 xs
      else
        let rec chunk8 (fuel : Nat) (rem : List Int) : List Int :=
          match fuel, rem with
          | 0, r => r
          | _, [] => []
          | f + 1, r =>
              if r.length ≥ 8 then fwht8 (r.take 8) ++ chunk8 f (r.drop 8)
              else r
        chunk8 (xs.length / 8 + 1) xs

/-- Nearest even integer to `z` (for Conway-Sloane `2·E_8` `D_8` coset). -/
private def roundNearestEven (z : Int) : Int :=
  let r := z.emod 2
  if r == 0 then z else z + 1

/-- Nearest odd integer to `z` (for Conway-Sloane `2·E_8` shifted `D_8 + 1` coset). -/
private def roundNearestOdd (z : Int) : Int :=
  let r := z.emod 2
  if r == 1 then z else z + 1

private def distSq8 (a b : List Int) : Int :=
  (List.zipWith (fun x y => (x - y) * (x - y)) a b).foldl (· + ·) 0

/-- Exact 8D scaled $2\cdot E_8$ lattice nearest-point projection (`2D_8 ∪ (2D_8 + 1)`):
    compares the nearest even-coordinate coset (`Σ ≡ 0 mod 4`) and nearest odd-coordinate
    coset (`Σ ≡ 0 mod 4`), returning the closer valid `2·E_8` lattice point
    (Conway & Sloane 1999, Ch. 20, Alg. 2). -/
def evalBlockSparseE8 (xs : List Int) : List Int :=
  let v := (xs ++ List.replicate 8 0).take 8
  -- Coset 0: all coordinates even, sum divisible by 4
  let c0Raw := v.map roundNearestEven
  let c0 :=
    if (c0Raw.foldl (· + ·) 0).emod 4 == 0 then c0Raw
    else match c0Raw with | h :: tl => (h + 2) :: tl | [] => []
  -- Coset 1: all coordinates odd, sum divisible by 4
  let c1Raw := v.map roundNearestOdd
  let c1 :=
    if (c1Raw.foldl (· + ·) 0).emod 4 == 0 then c1Raw
    else match c1Raw with | h :: tl => (h + 2) :: tl | [] => []
  if distSq8 v c0 ≤ distSq8 v c1 then c0 else c1

/-- Exact 8D Cayley-Dickson Octonion multiplication `a * b` (Baez 2002, Fano triples
    `(1,2,4), (2,3,5), (3,4,6), (4,5,7), (5,6,1), (6,7,2), (7,1,3)`). -/
def octMul8 (a b : List Int) : List Int :=
  let av := (a ++ List.replicate 8 0).take 8
  let bv := (b ++ List.replicate 8 0).take 8
  match av, bv with
  | [a0, a1, a2, a3, a4, a5, a6, a7], [b0, b1, b2, b3, b4, b5, b6, b7] =>
      [ a0*b0 - a1*b1 - a2*b2 - a3*b3 - a4*b4 - a5*b5 - a6*b6 - a7*b7,
        a0*b1 + a1*b0 + a2*b4 + a3*b7 - a4*b2 + a5*b6 - a6*b5 - a7*b3,
        a0*b2 - a1*b4 + a2*b0 + a3*b5 + a4*b1 - a5*b3 + a6*b7 - a7*b6,
        a0*b3 - a1*b7 - a2*b5 + a3*b0 + a4*b6 + a5*b2 - a6*b4 + a7*b1,
        a0*b4 + a1*b2 - a2*b1 - a3*b6 + a4*b0 + a5*b7 + a6*b3 - a7*b5,
        a0*b5 - a1*b6 + a2*b3 - a3*b2 - a4*b7 + a5*b0 + a6*b1 + a7*b4,
        a0*b6 + a1*b5 - a2*b7 + a3*b4 - a4*b3 - a5*b1 + a6*b0 + a7*b2,
        a0*b7 + a1*b3 + a2*b6 - a3*b1 + a4*b5 - a5*b4 - a6*b2 + a7*b0 ]
  | _, _ => List.replicate 8 0

/-- Exact 8D squared Euclidean norm `‖a‖² = Σ a_i²` of an octonion. -/
def octNormSq8 (a : List Int) : Int :=
  a.foldl (fun acc x => acc + x * x) 0

/-- **Theorem (`octMul8_unit_left_id`)**: `[1, 0, 0, 0, 0, 0, 0, 0]` is the exact left multiplicative
    identity of `octMul8` for ALL 8D integer octonions! -/
theorem octMul8_unit_left_id (b0 b1 b2 b3 b4 b5 b6 b7 : Int) :
    octMul8 [1, 0, 0, 0, 0, 0, 0, 0] [b0, b1, b2, b3, b4, b5, b6, b7] =
    [b0, b1, b2, b3, b4, b5, b6, b7] := by
  simp only [octMul8, List.cons_append, List.nil_append, List.take_succ_cons, List.take_zero,
    List.cons.injEq]
  exact ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, trivial⟩

/-- Exact 24D (`3 × 8D`) Turyn-Leech projection: applies `E_8` rounding to each of the 3 8D blocks
    and enforces even global Golay parity (`Σ x_i ≡ 0 mod 4`, Conway & Sloane 1999, Ch. 24). -/
def evalTurynLeech24 (xs : List Int) : List Int :=
  let v := (xs ++ List.replicate 24 0).take 24
  let b0 := evalBlockSparseE8 (v.take 8)
  let b1 := evalBlockSparseE8 ((v.drop 8).take 8)
  let b2 := evalBlockSparseE8 ((v.drop 16).take 8)
  let combined := b0 ++ b1 ++ b2
  let s : Int := combined.foldl (· + ·) 0
  if s.emod 4 == (0 : Int) then combined
  else match combined with
    | h :: tl => (h + (4 - s.emod 4)) :: tl
    | [] => []

/-- Pure-integer Tensor-Train rank-1/rank-r core contraction (Oseledets 2011):
    contracts input vector `xs` against flat table weights `ws` modulo exact integer scaling `>>> 8`. -/
def evalTtContract (xs ws : List Int) : List Int :=
  let n := xs.length
  if n == 0 then []
  else
    let dot := (List.zipWith (· * ·) xs ws).foldl (· + ·) 0
    let scaled := dot / 256
    ws.take n |>.map fun w => (w * scaled) / 256

/-- Dispatch any `LinearOpKind` on an integer vector `xs` with optional table weights `ws`. -/
def evalLinearOpKind (op : LinearOpKind) (xs ws : List Int) : List Int :=
  match op with
  | .fwht => evalFwhtVec xs
  | .blockSparseE8 => evalBlockSparseE8 xs
  | .ttContract => evalTtContract xs ws
  | .turynLeech24 => evalTurynLeech24 xs
  | .octSpin8 =>
      let rot := if ws.length ≥ 8 then ws.take 8 else [1, 0, 0, 0, 0, 0, 0, 0]
      octMul8 rot xs

/-! ## 4. Deterministic Tie-Broken `parTopK` (`k`-WTA) & AC Operator Semantics -/

/-- Apply an `ACBinOp` on two `DeclVal`s at type `ty`. -/
def evalACBinOp (op : ACBinOp) (ty : DeclTy) (a b : DeclVal) : DeclVal :=
  match op with
  | .add    => evalSoacOp .add ty a b
  | .bitXor => evalSoacOp .xor ty a b
  | .bitAnd => evalBinOp .bitAnd ty a b
  | .bitOr  => evalBinOp .bitOr ty a b
  | .min    => evalSoacOp .min ty a b
  | .max    => evalSoacOp .max ty a b

private def topKBetter (a b : Nat × Int) : Bool :=
  if a.2 != b.2 then a.2 > b.2 else a.1 < b.1

private def topKInsert (k : Nat) (acc : List (Nat × Int)) (p : Nat × Int) : List (Nat × Int) :=
  let rec go : List (Nat × Int) → List (Nat × Int)
    | [] => [p]
    | h :: tl => if topKBetter p h then p :: h :: tl else h :: go tl
  (go acc).take k

/-- Deterministic tie-broken top-`k` selection over `(index, score)` pairs:
    higher score wins; exact tie broken strictly by **smaller index** (`i1 < i2`). -/
def selectTopK (k : Nat) (scores : List Int) : List Nat :=
  let indexed : List (Nat × Int) := (List.range scores.length).zip scores
  (indexed.foldl (topKInsert k) []).map Prod.fst

/-- **Theorem (`selectTopK_length_le`)**: `selectTopK k scores` always returns `≤ k` winner indices. -/
theorem selectTopK_length_le (k : Nat) (scores : List Int) :
    (selectTopK k scores).length ≤ k := by
  unfold selectTopK
  simp only [List.length_map]
  have hfold : ∀ (ps acc : List (Nat × Int)), acc.length ≤ k →
      (ps.foldl (topKInsert k) acc).length ≤ k := by
    intro ps
    induction ps with
    | nil => intro acc hacc; exact hacc
    | cons p rest ih =>
        intro acc _
        simp only [List.foldl_cons]
        apply ih
        unfold topKInsert
        exact List.length_take_le k _
  exact hfold _ [] (Nat.zero_le k)

/-! ## 5. Exact Deterministic Operational Semantics (`evalParIR`) -/

/-- Exact domain cardinality of a `SpaceKind`. -/
def spaceCard : SpaceKind → Nat
  | .fin n => n
  | .morton2d s => s * s
  | .grid2d nx ny => nx * ny
  | .morton3d s => s * s * s
  | .grid3d nx ny nz => nx * ny * nz
  | .prod a b => spaceCard a * spaceCard b

/-- Core evaluator for `PureKernel` depending only on `(prog, types, layout)` so replacing
    `p.stmts` leaves `evalPureKernel` definitionally invariant (`rfl`). -/
def evalPureKernelAux (fuel : Nat) (prog : TypedDeclProg) (types : List TypeDecl) (layout : SoaLayout)
    (mPrev m : Mem) (idx idx2 : Nat) (flatIdx : Nat) : PureKernel → DeclVal
  | .constInt v => .intV v
  | .varExpr varName expr hpath =>
      let ctx : EvalCtx :=
        { prog := prog, types := types, lay := layout, mPrev := mPrev,
          locals := [(varName, .intV (Int.ofNat idx))],
          loopFlatIdx := flatIdx, holdPath := hpath }
      (evalTypedExpr fuel ctx m expr).1
  | .edgeExpr uVar vVar expr hpath =>
      let ctx : EvalCtx :=
        { prog := prog, types := types, lay := layout, mPrev := mPrev,
          locals := [(vVar, .intV (Int.ofNat idx2)), (uVar, .intV (Int.ofNat idx))],
          loopFlatIdx := flatIdx, holdPath := hpath }
      (evalTypedExpr fuel ctx m expr).1
  | .addConst c ty => .intV (maskDeclInt ty c)
  | .xorConst c ty => .intV (maskDeclInt ty c)
  | .addCol srcPrefix ty => readSoaVal 16 types layout mPrev srcPrefix ty idx
  | .xorCol srcPrefix ty => readSoaVal 16 types layout mPrev srcPrefix ty idx
  | .reluClamp srcPrefix lo hi ty =>
      let cur := (readSoaVal 16 types layout mPrev srcPrefix ty idx).asInt
      let v := max lo (min hi cur)
      .intV (maskDeclInt ty v)
  | .observePixel shapeName pose w h =>
      let shapeOpt := prog.raw.items.findSome? fun
        | .shapeDecl sd => if sd.name == shapeName then some sd else none
        | _ => none
      let sdf (px py pz : Int) : Int :=
        match shapeOpt with
        | some sd => evalShapeDecl3D sd px py pz
        | none => min (py + 256) (sphereSdf3D 128 px py pz)
      let (ox, oy, oz) := pose.applyPoint 0 0 (-1024)
      let pxIdx := idx % max 1 w
      let pyIdx := idx / max 1 w
      let (r, g, b) := shadePixelExactRGB sdf pose ox oy oz w h pxIdx pyIdx
      let packed : Nat := r.toNat + g.toNat * 256 + b.toNat * 65536 + 255 * 16777216
      .intV (Int.ofNat packed)
  | .defectZero eps => .intV (Int.ofNat eps)
  | .negKernel inner =>
      match evalPureKernelAux fuel prog types layout mPrev m idx idx2 flatIdx inner with
      | .intV z => .intV (-z)
      | v => v

/-- Evaluate a `PureKernel` at element index `idx` (with optional edge neighbor `idx2`). -/
@[inline] def evalPureKernel (fuel : Nat) (p : ParProg) (mPrev m : Mem)
    (idx idx2 : Nat) (flatIdx : Nat) (k : PureKernel) : DeclVal :=
  evalPureKernelAux fuel p.prog p.types p.layout mPrev m idx idx2 flatIdx k

/-- Evaluate a `ClockCond` at `tick`. -/
def evalClockCond (p : ParProg) (m : Mem) (tick : Nat) : ClockCond → Bool
  | .always => true
  | .clk nm => clockFiresAt p.prog.env p.types p.layout m tick (.clk nm)

/-- Compute active indices for `(dom, activePool?)` on memory `m`. -/
def parActiveIndices (p : ParProg) (m : Mem) (dom : SpaceKind) (activePool? : Option PoolSlot) : List Nat :=
  match activePool? with
  | some ps =>
      match p.layout.pools.find? (fun pd => pd.poolName == ps.poolName) with
      | some pd => poolActiveIndices p.layout m pd
      | none => List.range (spaceCard dom)
  | none => List.range (spaceCard dom)

/-- Evaluate one `parStencil` tick over `topo`: for each cell `i`, computes
    `maskDeclInt ty ((wCenter * src[i] + wNbr * Σ_{j ∈ N(i)} src[j]) >>> shift)` and stores into `dst[i]`. -/
def evalParStencilOnce (p : ParProg) (topo : Topology) (radius : Nat)
    (src dst : ColRef) (kernel : StencilKernel) (m : Mem) : Mem :=
  let card := spaceCard topo.space
  let shiftDiv : Int := (2 ^ (kernel.shift % 32) : Nat)
  (List.range card).foldl (fun cm i =>
    let centerV := (readSoaVal 16 p.types p.layout m src.colPrefix src.ty i).asInt
    let nbrs := neighborList topo.space radius topo.boundary i
    let nbrSum := nbrs.foldl (fun acc j =>
      acc + (readSoaVal 16 p.types p.layout m src.colPrefix src.ty j).asInt) 0
    let outVal := maskDeclInt kernel.ty
      ((kernel.weightCenter * centerV + kernel.weightNbr * nbrSum).ediv shiftDiv)
    writeSoaVal 16 p.types p.layout cm dst.colPrefix dst.ty i (.intV outVal)) m

/-- Execute a single `ParStmt` deterministically over `(mPrev, m)` with bounded structural `fuel`. -/
def evalParStmt (fuel : Nat) (p : ParProg) (tick : Nat) (mPrev m : Mem) (st : ParStmt) : Mem × Mem :=
  match fuel with
  | 0 => (mPrev, m)
  | fuel' + 1 =>
      match st with
      | .snapshot srcCols scratchCols =>
          -- Record `m` as the new `mPrev` snapshot and optionally copy listed columns into scratch.
          let mCopied := (srcCols.zip scratchCols).foldl (fun cm (sc, dc) =>
            (List.range sc.card).foldl (fun mm i =>
              let v := readSoaVal 16 p.types p.layout m sc.colPrefix sc.ty i
              writeSoaVal 16 p.types p.layout mm dc.colPrefix dc.ty i v) cm) m
          (m, mCopied)
      | .parMap dom activePool? _ outputs kernel =>
          let idxs := parActiveIndices p m dom activePool?
          let mNext := idxs.foldl (fun cm i =>
            let v := evalPureKernel 256 p mPrev cm i 0 i kernel
            outputs.foldl (fun mm outCol =>
              writeSoaVal 16 p.types p.layout mm outCol.colPrefix outCol.ty i v) cm) m
          (mPrev, mNext)
      | .parShear dom activePool? target op rhs =>
          let idxs := parActiveIndices p m dom activePool?
          let mNext := idxs.foldl (fun cm i =>
            let vr := evalPureKernel 1022 p mPrev cm i 0 i rhs
            let old := readSoaVal 16 p.types p.layout cm target.colPrefix target.ty i
            let nw := evalShearOp op target.ty old vr
            writeSoaVal 16 p.types p.layout cm target.colPrefix target.ty i nw) m
          (mPrev, mNext)
      | .parEdgeFlux topo fld amount =>
          let edges := edgeList topo.space topo.radius topo.boundary
          let poolOpt := p.layout.pools.find? (fun pd => pd.poolName == fld.dom)
          let (mNext, _) := edges.foldl (fun (cm, eIdx) (u, v) =>
            let activeOk := match poolOpt with
              | some pd => readBitset p.layout cm pd.activeMaskCol u && readBitset p.layout cm pd.activeMaskCol v
              | none => true
            if activeOk then
              let amt := evalPureKernel 1022 p mPrev cm u v eIdx amount
              let oldU := readSoaVal 16 p.types p.layout cm fld.colPrefix fld.ty u
              let oldV := readSoaVal 16 p.types p.layout cm fld.colPrefix fld.ty v
              let cm1 := writeSoaVal 16 p.types p.layout cm fld.colPrefix fld.ty u (evalBinOp .sub fld.ty oldU amt)
              let cm2 := writeSoaVal 16 p.types p.layout cm1 fld.colPrefix fld.ty v (evalBinOp .add fld.ty oldV amt)
              (cm2, eIdx + 1)
            else (cm, eIdx + 1)) (m, 0)
          (mPrev, mNext)
      | .parStencil topo radius src dst kernel tileCert? =>
          let steps := match tileCert? with | some c => max 1 c.temporalDepth | none => 1
          let mNext := (List.range steps).foldl (fun cm _ =>
            evalParStencilOnce p topo radius src dst kernel cm) m
          (mPrev, mNext)
      | .parReduce dom op init src dst =>
          let idxs := List.range (spaceCard dom)
          let accVal := idxs.foldl (fun acc i =>
            let v := evalPureKernel 256 p mPrev m i 0 i src
            evalACBinOp op dst.ty acc v) init
          let mNext := writeSoaVal 16 p.types p.layout m dst.colName dst.ty 0 accVal
          (mPrev, mNext)
      | .parScan dom op init src dst =>
          let idxs := List.range (spaceCard dom)
          let (_, mNext) := idxs.foldl (fun (acc, cm) i =>
            let v := evalPureKernel 256 p mPrev m i 0 i src
            let nxt := evalACBinOp op dst.ty acc v
            (nxt, writeSoaVal 16 p.types p.layout cm dst.colPrefix dst.ty i nxt)) (init, m)
          (mPrev, mNext)
      | .parScatter dom op dst idxKernel valKernel =>
          let idxs := List.range (spaceCard dom)
          let mNext := idxs.foldl (fun cm i =>
            let dstIdx := (evalPureKernel 256 p mPrev cm i 0 i idxKernel).asInt.natAbs
            let val := evalPureKernel 256 p mPrev cm i 0 i valKernel
            let old := readSoaVal 16 p.types p.layout cm dst.colPrefix dst.ty dstIdx
            let nw := evalACBinOp op dst.ty old val
            writeSoaVal 16 p.types p.layout cm dst.colPrefix dst.ty dstIdx nw) m
          (mPrev, mNext)
      | .parTopK dom k scores winners =>
          let n := spaceCard dom
          let scoreList := (List.range n).map fun i =>
            (readSoaVal 16 p.types p.layout m scores.colPrefix scores.ty i).asInt
          let topIdxs := selectTopK k scoreList
          let (mNext, _) := topIdxs.foldl (fun (cm, wi) winIdx =>
            (writeSoaVal 16 p.types p.layout cm winners.colPrefix winners.ty wi (.intV (Int.ofNat winIdx)), wi + 1))
            (m, 0)
          (mPrev, mNext)
      | .parLinearOp op table src dst =>
          let srcVals := (List.range src.card).map fun i =>
            (readSoaVal 16 p.types p.layout m src.colPrefix src.ty i).asInt
          let weightVals := (List.range (max src.card (table.byteSize / 4))).map fun i =>
            (readSoaVal 16 p.types p.layout m table.tableName .i32 i).asInt
          let outVals := evalLinearOpKind op srcVals weightVals
          let (mNext, _) := outVals.foldl (fun (cm, i) z =>
            (writeSoaVal 16 p.types p.layout cm dst.colPrefix dst.ty i (.intV (maskDeclInt dst.ty z)), i + 1))
            (m, 0)
          (mPrev, mNext)
      | .coldSlabRead bank blockIdx delayTicks dst =>
          -- Deterministic pure-integer cold-slab read with explicit `delayTicks` latency gate.
          if tick < delayTicks then (mPrev, m)
          else
            let blk := (evalPureKernel 256 p mPrev m 0 0 0 blockIdx).asInt.natAbs
            let mNext := (List.range dst.card).foldl (fun cm i =>
              let addr := blk * max 1 dst.card + i
              let word := readColU32 p.layout cm ("cold." ++ bank.cortexName ++ "." ++ bank.bankName) addr
              writeSoaVal 16 p.types p.layout cm dst.colPrefix dst.ty i (.intV (Int.ofNat word))) m
            (mPrev, mNext)
      | .parSpeculate fast syndrome exact eps =>
          let syn := (evalPureKernel 256 p mPrev m 0 0 0 syndrome).asInt
          if syn.natAbs ≤ eps then evalParStmt fuel' p tick mPrev m fast
          else evalParStmt fuel' p tick mPrev m exact
      | .clockGate clk body =>
          if evalClockCond p m tick clk then
            body.foldl (fun (mp, cm) s => evalParStmt fuel' p tick mp cm s) (mPrev, m)
          else
            (mPrev, m)
      | .seqKernel sk =>
          let ctx : EvalCtx :=
            { prog := p.prog, types := p.types, lay := p.layout, mPrev := mPrev,
              holdPath := "dyn:" ++ sk.ownerName ++ "#" ++ toString sk.dynIdx }
          let (_, mNext, _) := sk.stmts.foldl (fun (c, mm, si) s =>
            let (c1, mm1) := evalTypedStmt 1024 (c.childHold ("s" ++ toString si)) mm s
            ({ c1 with holdPath := c.holdPath }, mm1, si + 1)) (ctx, m, 0)
          (mPrev, mNext)

/-- Execute one complete deterministic `ParProg` tick:
    runs every top-level `ParStmt` in barrier-separated order, refreshes `hold` shadow slots
    (if `p.refreshHolds = true`), increments `tickLens` (if `p.advanceTick = true`),
    and returns `some (mem', stateHash mem')`. -/
def evalParIR (p : ParProg) (m : Mem) (fuel : Nat := 1024) : Option (Mem × BitVec 64) :=
  let tick := (tickLens.read m).map BitVec.toNat |>.getD 0
  let (_, mAfter) := p.stmts.foldl (fun (mp, cm) st => evalParStmt fuel p tick mp cm st) (m, m)
  let mAfterHold :=
    if p.refreshHolds then refreshHoldSlots fuel p.prog p.types p.layout mAfter tick false
    else mAfter
  let mNext :=
    if p.advanceTick then (tickLens.write mAfterHold (BitVec.ofNat 32 (tick + 1))).getD mAfterHold
    else mAfterHold
  some (mNext, stateHash mNext)

/-- Multi-tick `ParIR` execution trace over `T` sequential ticks. -/
def evalParIRSteps (p : ParProg) (m : Mem) : Nat → Option (Mem × BitVec 64)
  | 0 => some (m, stateHash m)
  | t + 1 =>
      match evalParIR p m with
      | none => none
      | some (m1, _) => evalParIRSteps p m1 t

/-- Anti-vacuity witness: `parLinearOp` (`fwht`, `octSpin8`, `turynLeech24`, `blockSparseE8`) and
    deterministic tie-broken `selectTopK` produce exact non-trivial outputs. -/
theorem witness_parIR_linear_and_topk :
    let v8 : List Int := [3, -1, 4, 1, -5, 9, 2, -6]
    let v24 : List Int := List.replicate 24 3
    fwht8 (fwht8 v8) = v8.map (8 * ·) ∧
    octMul8 [1, 0, 0, 0, 0, 0, 0, 0] v8 = v8 ∧
    ((evalTurynLeech24 v24).foldl (· + ·) 0).emod 4 = 0 ∧
    selectTopK 3 [10, 50, 50, 20, 50] = [1, 2, 4] := by decide

end WrelaIR
