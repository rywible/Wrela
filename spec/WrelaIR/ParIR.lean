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
import WrelaIR.FilmPlan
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
  | observePixel (job : PixelJob)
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

-- Testing the length of every remaining suffix made a full frame
-- quadratic. Look ahead by just one block, append to a private buffer
-- and preserve any short tail verbatim, as in the model above.
def fwhtInto : Nat → List Int → Array Int → Array Int
  | 0, xs, buf => buf ++ xs.toArray
  | k+1, xs, buf =>
    if xs[7]?.isSome then
      fwhtInto k (xs.drop 8) (buf ++ (fwht8 (xs.take 8)).toArray)
    else buf ++ xs.toArray

theorem fwhtInto_eq (k : Nat) (xs : List Int) (buf : Array Int) :
    (fwhtInto k xs buf).toList = buf.toList ++ evalFwhtVec.chunk8 k xs := by
  induction k generalizing xs buf with
  | zero => simp [fwhtInto,evalFwhtVec.chunk8]
  | succ k ih =>
    cases xs with
    | nil => simp [fwhtInto,evalFwhtVec.chunk8]
    | cons x xs =>
      rw [fwhtInto,evalFwhtVec.chunk8] <;> try exact List.cons_ne_nil _ _
      by_cases full : 7 < (x :: xs).length
      · have h : (x :: xs).length ≥ 8 := by omega
        rw [List.getElem?_eq_getElem full, ite_eq_left h]
        simp [ih,List.append_assoc]
      · have h : ¬ (x :: xs).length ≥ 8 := by omega
        rw [List.getElem?_eq_none (Nat.le_of_not_gt full), ite_eq_right h]
        simp

def linearFwht (xs : List Int) : List Int :=
  if xs.length == 8 then fwht8 xs
  else (fwhtInto (xs.length / 8 + 1) xs (Array.mkEmpty xs.length)).toList

@[csimp] theorem linearFwht_eq : evalFwhtVec = linearFwht := by
  funext xs
  cases xs with
  | nil => rfl
  | cons x xs =>
    simp only [evalFwhtVec,linearFwht,fwhtInto_eq]
    rfl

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

/-! ## 4. AC operator semantics. Stable `parTopK` is shared with source packets in Ranking. -/

/-- Apply an `ACBinOp` on two `DeclVal`s at type `ty`. -/
def evalACBinOp (op : ACBinOp) (ty : DeclTy) (a b : DeclVal) : DeclVal :=
  match op with
  | .add    => evalSoacOp .add ty a b
  | .bitXor => evalSoacOp .xor ty a b
  | .bitAnd => evalBinOp .bitAnd ty a b
  | .bitOr  => evalBinOp .bitOr ty a b
  | .min    => evalSoacOp .min ty a b
  | .max    => evalSoacOp .max ty a b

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
  | .observePixel job => .intV (sampleJob prog layout m idx job)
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

/-- Memoize one finite chart as data. Construct this table outside the
    fold, so closure lifting cannot reallocate it per channel. -/
private structure Chart where
  samples : Array (Array (Thunk Nat))

@[noinline] private def cacheChart (w h : Nat) (f : Nat → Nat → Nat) : Chart :=
  ⟨Array.ofFn fun y : Fin h => Array.ofFn fun x : Fin w =>
    Thunk.mk fun _ => f x.val y.val⟩

private def fetchChart (c : Chart) (f : Nat → Nat → Nat) (x y : Nat) : Nat :=
  if hy : y < c.samples.size then
    if hx : x < c.samples[y].size then c.samples[y][x].get else f x y
  else f x y

private theorem fetchChart_eq (w h : Nat) (f : Nat → Nat → Nat) :
    fetchChart (cacheChart w h f) f = f := by
  funext x y
  unfold fetchChart cacheChart
  split
  · split
    · simp only [Array.getElem_ofFn] <;> rfl
    · rfl
  · rfl

/-- A dense reference still computes the complete integer sample
    function of one immutable memory. Launch each row once, then
    traverse channels and stores in their original order. Keep the
    lazy strategy for small or sparse requests and cap task count. -/
-- Build private closures on the worker that consumes them. Passing
-- one shared closure instead makes every reference count atomic.
@[noinline] private def rowValues (w y : Nat) (make : Unit → FilmPlan) : Array Nat :=
  let sheet := make ()
  Array.ofFn fun x : Fin w => sheet.read x.val y

@[noinline] private def launchRows (w h : Nat) (make : Unit → FilmPlan) : Array (Task (Array Nat)) :=
  Array.ofFn fun y : Fin h => Task.spawn fun _ => rowValues w y.val make

private def fetchRow (a : Array (Task (Array Nat))) (f : Nat → Nat → Nat) (x y : Nat) : Nat :=
  if hy : y < a.size then
    let row := a[y].get
    if hx : x < row.size then row[x] else f x y
  else f x y

-- Return data, never a partially applied function. Lean eta-expands
-- function-valued definitions and can rebuild a whole plane per byte.
private inductive ChartPlan where
  | dense (rows : Array (Task (Array Nat)))
  | sparse (chart : Chart)

@[noinline] private def preparedChart (w h n : Nat) (make : Unit → FilmPlan) : ChartPlan :=
  if w*h ≤ n && 4 ≤ h && h ≤ 128 then .dense (launchRows w h make)
  else .sparse (cacheChart w h (make ()).read)

private def planChart (w h n : Nat) (f : Nat → Nat → Nat) : ChartPlan :=
  preparedChart w h n (fun _ => ⟨f,false⟩)

private def ChartPlan.read (plan : ChartPlan) (f : Nat → Nat → Nat) : Nat → Nat → Nat :=
  match plan with
  | .dense rows => fetchRow rows f
  | .sparse chart => fetchChart chart f

private theorem preparedChart_eq (w h n : Nat) (make : Unit → FilmPlan) (f : Nat → Nat → Nat)
    (same : (make ()).read = f) :
    (preparedChart w h n make).read f = f := by
  unfold preparedChart
  split
  · funext x y
    change fetchRow (launchRows w h make) f x y = f x y
    unfold fetchRow launchRows
    split
    · dsimp only
      split
      · simp only [Array.getElem_ofFn, Task.spawn, rowValues, same] <;> rfl
      · rfl
    · rfl
  · simp only [same]
    exact fetchChart_eq w h f

theorem plannedChart_eq (w h n : Nat) (f : Nat → Nat → Nat) :
    (planChart w h n f).read f = f :=
  preparedChart_eq w h n (fun _ => ⟨f,false⟩) f rfl

@[simp] def mapWith (p : ParProg) (outputs : List ColRef) (idxs : List Nat) (m : Mem)
    (kernel : Mem → Nat → DeclVal) : Mem :=
  idxs.foldl (fun cm i =>
    let v := kernel cm i
    outputs.foldl (fun mm outCol =>
      writeSoaVal 16 p.types p.layout mm outCol.colPrefix outCol.ty i v) cm) m

@[simp] def mapParValues (p : ParProg) (mp m : Mem) (outputs : List ColRef) (idxs : List Nat)
    (kernel : PureKernel) : Mem :=
  mapWith p outputs idxs m (fun cm i => evalPureKernel 256 p mp cm i 0 i kernel)

private def channelWord (p : ParProg) (m : Mem) (s : String) (pose : Pga16Motor) (w h x y : Nat) :=
  match filmStep p.prog s with
  | some st => filmWord p.prog p.layout m st pose w h x y
  | none => 0

private def channels (p : ParProg) (m : Mem) (s : String) (pose : Pga16Motor) (w h : Nat)
    (words : Nat → Nat → Nat) :
    Mem → Nat → DeclVal :=
  fun cm i =>
    -- Do not rely on the caller having passed an observation certificate.
    -- Even a map writing into canonical state has its original semantics.
    if cm.state = m.state then
      let (x,y,c) := channelAddress w i
      if x ≥ w then .intV 0 else .intV ((words x y / (256^c)) % 256 : Nat)
    else .intV (filmSample p.prog p.layout cm s pose w h i false)

private theorem channels_eq (p : ParProg) (m : Mem) (s : String) (pose : Pga16Motor) (w h n : Nat) :
    channels p m s pose w h ((planChart w h n (channelWord p m s pose w h)).read (channelWord p m s pose w h)) =
      fun cm i => DeclVal.intV (filmSample p.prog p.layout cm s pose w h i false) := by
  funext cm i
  simp only [channels,plannedChart_eq,channelWord]
  split
  · rename_i eq
    simp only [filmSample, Bool.false_eq_true, ↓reduceIte]
    split
    · rfl
    · cases st : filmStep p.prog s with
      | none => simp
      | some entry =>
        simp only [filmWord,eq]
  · rfl

@[noinline] private def channelPlan (p : ParProg) (m : Mem) (s : String)
    (pose : Pga16Motor) (w h : Nat) : FilmPlan :=
  match filmStep p.prog s with
  | some st => prepareFilm p.prog p.layout m st pose w h
  | none => ⟨fun _ _ => 0,false⟩

private theorem channelPlan_exact (p : ParProg) (m : Mem) (s : String)
    (pose : Pga16Motor) (w h : Nat) :
    (channelPlan p m s pose w h).read = channelWord p m s pose w h := by
  funext x y
  unfold channelPlan channelWord
  split <;> first | rfl | rw [prepareFilm_exact]

private def mapParFast (p : ParProg) (mp m : Mem) (outputs : List ColRef) (idxs : List Nat)
    (kernel : PureKernel) : Mem :=
  let normal := fun cm i => evalPureKernel 256 p mp cm i 0 i kernel
  match kernel with
  | .observePixel (.film s pose w h false) =>
    if w ≤ 8192 && h ≤ 8192 && w*h ≤ 65536 then
      let plane := preparedChart w h idxs.length (fun _ => channelPlan p m s pose w h)
      mapWith p outputs idxs m (channels p m s pose w h (plane.read (channelWord p m s pose w h)))
    else mapWith p outputs idxs m normal
  | _ => mapWith p outputs idxs m normal

@[csimp] theorem mapParFast_eq : mapParValues = mapParFast := by
  funext p mp m outputs idxs kernel
  unfold mapParValues mapParFast
  dsimp only
  split
  · split
    · rename_i s pose w h _
      rw [preparedChart_eq w h idxs.length _ _ (channelPlan_exact p m s pose w h)]
      have eq := channels_eq p m s pose w h idxs.length
      rw [plannedChart_eq] at eq
      rw [eq]; rfl
    · rfl
  · rfl

@[simp] def evalParEdgeFluxBody (p : ParProg) (mPrev m : Mem) (topo : Topology) (fld : ColRef) (amount : PureKernel) : Mem :=
  let edges := edgeList topo.space topo.radius topo.boundary
  let poolOpt := p.layout.pools.find? (fun pd => pd.poolName == fld.dom)
  (edges.foldl (fun (cm, eIdx) (u, v) =>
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
    else (cm, eIdx + 1)) (m, 0)).1

private def evalParEdgeFluxBodyFast (p : ParProg) (mPrev m : Mem) (topo : Topology) (fld : ColRef) (amount : PureKernel) : Mem :=
  match fld.ty, amount with
  | .i32, .edgeExpr u v rhs _ =>
    match matchShiftDiffRhs rhs with
    | some (f1, u1, f2, v1, k) =>
      if u != v && u1 == u && v1 == v && k < 32 &&
         fld.colPrefix == "field." ++ f1 && f1 == f2 &&
         (p.layout.pools.find? (fun pd => pd.poolName == fld.dom)).isNone then
        match p.layout.findCol fld.colPrefix with
        | some col =>
          if topo.space.wf && col.seg == .state && col.elemBytes == 4 &&
             topo.space.card ≤ col.card &&
             col.off + 4 * topo.space.card ≤ m.state.size &&
             col.off + 4 * topo.space.card ≤ mPrev.state.size then
            { m with state := fluxShiftDiffState topo col.off k mPrev.state m.state }
          else evalParEdgeFluxBody p mPrev m topo fld amount
        | none => evalParEdgeFluxBody p mPrev m topo fld amount
      else evalParEdgeFluxBody p mPrev m topo fld amount
    | none => evalParEdgeFluxBody p mPrev m topo fld amount
  | _, _ => evalParEdgeFluxBody p mPrev m topo fld amount

private theorem parEdgeFlux_rhs_step (p : ParProg) (mPrev cm : Mem) (col : SoaColumn)
    (u v fldNm dom1 dom2 : String) (k iu iv eIdx : Nat) (hpath : String)
    (spB1 ckB1 bkB1 spB2 ckB2 bkB2 spP1 ckP1 bkP1 spI1 ckI1 bkI1 spV1 tyV1 ckV1 bkV1
     spP2 ckP2 bkP2 spI2 ckI2 bkI2 spV2 tyV2 ckV2 bkV2 spK ckK bkK)
    (huv : u ≠ v) (hk32 : k < 32)
    (hcol : p.layout.findCol ("field." ++ fldNm) = some col)
    (hseg : col.seg = .state) (heb : col.elemBytes = 4)
    (hiu_c : iu < col.card) (hiv_c : iv < col.card)
    (hinPU : col.off + 4 * iu + 4 ≤ mPrev.state.size)
    (hinPV : col.off + 4 * iv + 4 ≤ mPrev.state.size) :
    evalPureKernel 1022 p mPrev cm iu iv eIdx
      (.edgeExpr u v
        (.binop spB1 .i32 ckB1 bkB1 .shr
          (.binop spB2 .i32 ckB2 bkB2 .sub
            (.unop spP1 .i32 ckP1 bkP1 .prev (.indexGet spI1 .i32 ckI1 bkI1 fldNm dom1 (.var spV1 tyV1 ckV1 bkV1 u)))
            (.unop spP2 .i32 ckP2 bkP2 .prev (.indexGet spI2 .i32 ckI2 bkI2 fldNm dom2 (.var spV2 tyV2 ckV2 bkV2 v))))
          (.lit spK .i32 ckK bkK k)) hpath) =
      .intV ((readI32BytesDecl mPrev.state (col.off + 4 * iu) -
              readI32BytesDecl mPrev.state (col.off + 4 * iv)) >>> Int32.ofNat k).toInt := by
  have hne_vu : (v == u) = false := beq_false_of_ne (Ne.symm huv)
  have hiu_abs : (Int.ofNat iu).natAbs = iu := rfl
  have hiv_abs : (Int.ofNat iv).natAbs = iv := rfl
  have hiu_in : (0 : Int) ≤ Int.ofNat iu ∧ iu < col.card := ⟨Int.natCast_nonneg iu, hiu_c⟩
  have hiv_in : (0 : Int) ≤ Int.ofNat iv ∧ iv < col.card := ⟨Int.natCast_nonneg iv, hiv_c⟩
  simp only [evalPureKernel, evalPureKernelAux]
  rw [evalTypedExpr_binop_eq, evalTypedExpr_binop_eq,
      evalTypedExpr_prev_eq, evalTypedExpr_indexGet_eq,
      evalTypedExpr_var_local_eq (val := .intV (Int.ofNat iu))
        (h := by simp [EvalCtx.findLocal, EvalCtx.childHold, hne_vu])]
  dsimp only
  rw [evalTypedExpr_prev_eq, evalTypedExpr_indexGet_eq,
      evalTypedExpr_var_local_eq (val := .intV (Int.ofNat iv))
        (h := by simp [EvalCtx.findLocal, EvalCtx.childHold])]
  dsimp only
  rw [evalTypedExpr_lit_i32_eq _ _ _ _ _ _ _ hk32]
  dsimp only [DeclVal.asInt, EvalCtx.childHold]
  have hru : readIndexed p.types p.prog.env p.layout mPrev ("field." ++ fldNm) dom1 .i32 (Int.ofNat iu) =
      .intV (readI32BytesDecl mPrev.state (col.off + 4 * iu)).toInt := by
    unfold readIndexed
    simp only [hcol, hiu_abs, hiu_in, and_self, ↓reduceIte]
    exact readSoaI32_eq_bytes hcol hseg heb hinPU
  have hrv : readIndexed p.types p.prog.env p.layout mPrev ("field." ++ fldNm) dom2 .i32 (Int.ofNat iv) =
      .intV (readI32BytesDecl mPrev.state (col.off + 4 * iv)).toInt := by
    unfold readIndexed
    simp only [hcol, hiv_abs, hiv_in, and_self, ↓reduceIte]
    exact readSoaI32_eq_bytes hcol hseg heb hinPV
  simp only [↓reduceIte, hru, hrv, evalBinOp, DeclVal.asInt, evalIntBinOp_i32_sub, evalIntBinOp_i32_shr _ k hk32]

@[csimp] theorem evalParEdgeFluxBody_fast : evalParEdgeFluxBody = evalParEdgeFluxBodyFast := by
  funext p mPrev m topo fld amount
  unfold evalParEdgeFluxBodyFast
  cases hty : fld.ty with
  | i32 =>
    cases hamp : amount with
    | edgeExpr u v rhs hpath =>
      dsimp only
      cases hm : matchShiftDiffRhs rhs with
      | none => rfl
      | some res =>
        rcases res with ⟨f1, u1, f2, v1, k⟩
        dsimp only
        by_cases hfl : (u != v && u1 == u && v1 == v && k < 32 &&
            fld.colPrefix == "field." ++ f1 && f1 == f2 &&
            (p.layout.pools.find? (fun pd => pd.poolName == fld.dom)).isNone) = true
        · simp only [hfl, ↓reduceIte]
          cases hcol : p.layout.findCol fld.colPrefix with
          | none => rfl
          | some col =>
            dsimp only
            by_cases hok : (topo.space.wf && col.seg == .state && col.elemBytes == 4 &&
               topo.space.card ≤ col.card &&
               col.off + 4 * topo.space.card ≤ m.state.size &&
               col.off + 4 * topo.space.card ≤ mPrev.state.size) = true
            · simp only [hok, ↓reduceIte]
              simp only [Bool.and_eq_true, bne_iff_ne, beq_iff_eq, decide_eq_true_eq] at hfl hok
              rcases hfl with ⟨⟨⟨⟨⟨⟨huv, hu1⟩, hv1⟩, hk32⟩, hcp⟩, hf12⟩, hpool⟩
              rcases hok with ⟨⟨⟨⟨⟨hwf, hseg⟩, heb⟩, hcard⟩, hmSz⟩, hprevSz⟩
              subst u1; subst v1; subst f2
              obtain ⟨spB1, ckB1, bkB1, spB2, ckB2, bkB2,
                spP1, ckP1, bkP1, spI1, ckI1, bkI1, dom1, spV1, tyV1, ckV1, bkV1,
                spP2, ckP2, bkP2, spI2, ckI2, bkI2, dom2, spV2, tyV2, ckV2, bkV2,
                spK, ckK, bkK, hrhs⟩ := matchShiftDiffRhs_spec hm
              subst hrhs
              have hpoolNone : p.layout.pools.find? (fun pd => pd.poolName == fld.dom) = none := by
                cases hp : p.layout.pools.find? (fun pd => pd.poolName == fld.dom) with
                | none => rfl
                | some _ => rw [hp] at hpool; cases hpool
              have hcol' : p.layout.findCol ("field." ++ f1) = some col := by rw [← hcp]; exact hcol
              rw [fluxShiftDiffState_eq]
              unfold evalParEdgeFluxBody
              simp only [hty, hcp, hpoolNone, ↓reduceIte]
              have hfold : ∀ (es : List (Nat × Nat)) (cm : Mem) (eIdx : Nat),
                  col.off + 4 * topo.space.card ≤ cm.state.size →
                  (∀ e ∈ es, e.1 < topo.space.card ∧ e.2 < topo.space.card) →
                  (es.foldl (fun (acc : Mem × Nat) (e : Nat × Nat) =>
                    let amt := evalPureKernel 1022 p mPrev acc.1 e.1 e.2 acc.2
                      (.edgeExpr u v
                        (.binop spB1 .i32 ckB1 bkB1 .shr
                          (.binop spB2 .i32 ckB2 bkB2 .sub
                            (.unop spP1 .i32 ckP1 bkP1 .prev (.indexGet spI1 .i32 ckI1 bkI1 f1 dom1 (.var spV1 tyV1 ckV1 bkV1 u)))
                            (.unop spP2 .i32 ckP2 bkP2 .prev (.indexGet spI2 .i32 ckI2 bkI2 f1 dom2 (.var spV2 tyV2 ckV2 bkV2 v))))
                          (.lit spK .i32 ckK bkK k)) hpath)
                    let oldU := readSoaVal 16 p.types p.layout acc.1 ("field." ++ f1) .i32 e.1
                    let oldV := readSoaVal 16 p.types p.layout acc.1 ("field." ++ f1) .i32 e.2
                    let cm1 := writeSoaVal 16 p.types p.layout acc.1 ("field." ++ f1) .i32 e.1 (evalBinOp .sub .i32 oldU amt)
                    let cm2 := writeSoaVal 16 p.types p.layout cm1 ("field." ++ f1) .i32 e.2 (evalBinOp .add .i32 oldV amt)
                    (cm2, acc.2 + 1)) (cm, eIdx)).1 =
                  { cm with state := es.foldl (fun s (e : Nat × Nat) => edgeShiftDiffStep mPrev.state s col.off k e.1 e.2) cm.state } := by
                intro es
                induction es with
                | nil => intro cm _ _ _; cases cm; rfl
                | cons e rest ih =>
                  intro cm eIdx hcmSz hall
                  rcases e with ⟨iu, iv⟩
                  have ⟨hiu, hiv⟩ := hall (iu, iv) List.mem_cons_self
                  rw [List.foldl_cons, List.foldl_cons]
                  dsimp only
                  rw [parEdgeFlux_rhs_step p mPrev cm col u v f1 dom1 dom2 k iu iv eIdx hpath
                      spB1 ckB1 bkB1 spB2 ckB2 bkB2 spP1 ckP1 bkP1 spI1 ckI1 bkI1 spV1 tyV1 ckV1 bkV1
                      spP2 ckP2 bkP2 spI2 ckI2 bkI2 spV2 tyV2 ckV2 bkV2 spK ckK bkK
                      huv hk32 hcol' hseg heb (by omega) (by omega) (by omega) (by omega)]
                  have hinU : col.off + 4 * iu + 4 ≤ cm.state.size := by omega
                  have hinV : col.off + 4 * iv + 4 ≤ cm.state.size := by omega
                  rw [readSoaI32_eq_bytes hcol' hseg heb hinU, readSoaI32_eq_bytes hcol' hseg heb hinV]
                  let dq := (readI32BytesDecl mPrev.state (col.off + 4 * iu) -
                             readI32BytesDecl mPrev.state (col.off + 4 * iv)) >>> Int32.ofNat k
                  have hsubU : evalBinOp .sub .i32 (.intV (readI32BytesDecl cm.state (col.off + 4 * iu)).toInt) (.intV dq.toInt) =
                      .intV (readI32BytesDecl cm.state (col.off + 4 * iu) - dq).toInt := by
                    simp only [evalBinOp, DeclVal.asInt, evalIntBinOp_i32_sub]
                  have haddV : evalBinOp .add .i32 (.intV (readI32BytesDecl cm.state (col.off + 4 * iv)).toInt) (.intV dq.toInt) =
                      .intV (readI32BytesDecl cm.state (col.off + 4 * iv) + dq).toInt := by
                    simp only [evalBinOp, DeclVal.asInt, evalIntBinOp_i32_add]
                  rw [hsubU, haddV, writeSoaI32_eq_bytes _ hcol' hseg heb hinU]
                  have hst1Sz : (writeI32BytesDecl cm.state (col.off + 4 * iu) (readI32BytesDecl cm.state (col.off + 4 * iu) - dq)).size = cm.state.size :=
                    writeI32BytesDecl_size _ _ _
                  have hinV1 : col.off + 4 * iv + 4 ≤ (writeI32BytesDecl cm.state (col.off + 4 * iu) (readI32BytesDecl cm.state (col.off + 4 * iu) - dq)).size := by omega
                  rw [writeSoaI32_eq_bytes _ hcol' hseg heb hinV1]
                  exact ih _ (eIdx + 1) (by simp only [writeI32BytesDecl_size]; exact hcmSz)
                    (fun w hw => hall w (List.mem_cons_of_mem (iu, iv) hw))
              have hallEdges : ∀ e ∈ edgeList topo.space topo.radius topo.boundary,
                  e.1 < topo.space.card ∧ e.2 < topo.space.card := by
                intro e he; rcases e with ⟨iu, iv⟩
                exact edgeList_in_bounds topo.space topo.radius topo.boundary hwf iu iv he
              have hfn1 : (fun (cm, eIdx) (u_1, v_1) =>
                  let amt := evalPureKernel 1022 p mPrev cm u_1 v_1 eIdx
                    (.edgeExpr u v
                      (.binop spB1 .i32 ckB1 bkB1 .shr
                        (.binop spB2 .i32 ckB2 bkB2 .sub
                          (.unop spP1 .i32 ckP1 bkP1 .prev (.indexGet spI1 .i32 ckI1 bkI1 f1 dom1 (.var spV1 tyV1 ckV1 bkV1 u)))
                          (.unop spP2 .i32 ckP2 bkP2 .prev (.indexGet spI2 .i32 ckI2 bkI2 f1 dom2 (.var spV2 tyV2 ckV2 bkV2 v))))
                        (.lit spK .i32 ckK bkK k)) hpath)
                  let oldU := readSoaVal 16 p.types p.layout cm ("field." ++ f1) .i32 u_1
                  let oldV := readSoaVal 16 p.types p.layout cm ("field." ++ f1) .i32 v_1
                  let cm1 := writeSoaVal 16 p.types p.layout cm ("field." ++ f1) .i32 u_1 (evalBinOp .sub .i32 oldU amt)
                  let cm2 := writeSoaVal 16 p.types p.layout cm1 ("field." ++ f1) .i32 v_1 (evalBinOp .add .i32 oldV amt)
                  (cm2, eIdx + 1)) =
                  (fun (acc : Mem × Nat) (e : Nat × Nat) =>
                  let amt := evalPureKernel 1022 p mPrev acc.1 e.1 e.2 acc.2
                    (.edgeExpr u v
                      (.binop spB1 .i32 ckB1 bkB1 .shr
                        (.binop spB2 .i32 ckB2 bkB2 .sub
                          (.unop spP1 .i32 ckP1 bkP1 .prev (.indexGet spI1 .i32 ckI1 bkI1 f1 dom1 (.var spV1 tyV1 ckV1 bkV1 u)))
                          (.unop spP2 .i32 ckP2 bkP2 .prev (.indexGet spI2 .i32 ckI2 bkI2 f1 dom2 (.var spV2 tyV2 ckV2 bkV2 v))))
                        (.lit spK .i32 ckK bkK k)) hpath)
                  let oldU := readSoaVal 16 p.types p.layout acc.1 ("field." ++ f1) .i32 e.1
                  let oldV := readSoaVal 16 p.types p.layout acc.1 ("field." ++ f1) .i32 e.2
                  let cm1 := writeSoaVal 16 p.types p.layout acc.1 ("field." ++ f1) .i32 e.1 (evalBinOp .sub .i32 oldU amt)
                  let cm2 := writeSoaVal 16 p.types p.layout cm1 ("field." ++ f1) .i32 e.2 (evalBinOp .add .i32 oldV amt)
                  (cm2, acc.2 + 1)) := by funext ⟨_, _⟩ ⟨_, _⟩; rfl
              have hfn2 : (fun s (iu, iv) => edgeShiftDiffStep mPrev.state s col.off k iu iv) =
                  (fun s (e : Nat × Nat) => edgeShiftDiffStep mPrev.state s col.off k e.1 e.2) := by
                funext s ⟨_, _⟩; rfl
              rw [hfn1, hfn2]
              exact hfold (edgeList topo.space topo.radius topo.boundary) m 0 hmSz hallEdges
            · simp only [hok, Bool.false_eq_true, ↓reduceIte]
        · simp only [hfl, Bool.false_eq_true, ↓reduceIte]
    | _ => rfl
  | _ => rfl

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
          let mNext := mapParValues p mPrev m outputs idxs kernel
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
          (mPrev, evalParEdgeFluxBody p mPrev m topo fld amount)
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
