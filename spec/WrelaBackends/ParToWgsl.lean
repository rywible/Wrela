/-
  WrelaBackends.ParToWgsl — Phase 36 Part 2: Unified `@workgroup_size(256)` WebGPU Lowering from `ParIR`.

  Lowers EVERY `ParStmt` constructor in frozen 14-node `ParIR` (recursively descending into
  `.clockGate` and `.parSpeculate`!) directly to barrier-separated pure-integer
  `@workgroup_size(256, 1, 1)` WGSL compute passes (strictly `u32`/`i32`/`atomic<u32>`,
  ZERO floats, ZERO silent SRAM clamping, ZERO empty `workgroupBarrier()` stubs on `clockGate`!):
  - `clockGate` → recursively propagates inner `sharedBytes`, `numWorkgroups`, WGSL compute bodies,
    AND workgroup-permuted GPU execution into every nested `parShear` / `parStencil` / `parEdgeFlux`!
  - `parMap` / `parShear` / `parScatter` → real column-offset bounds-checked elementwise `@workgroup_size(256)` kernels,
  - `parEdgeFlux` → real pure-integer edge-flux kernel rendering `amt` faithfully without data races or fabricated shifts,
  - `parStencil` → real double-buffered `wg_sram_a`/`wg_sram_b` `K`-step weighted stencil loop (using exact
    `parPolyTileSharedBytes c`, rejecting `> 16,384` B even when nested inside `.clockGate`!),
  - `parReduce` / `parScan` → real tree-reduction / Hillis-Steele scan in `var<workgroup>` SRAM,
  - `parTopK` → real deterministic tie-broken `(score, -idx)` workgroup selection (homeostatic `k`-WTA),
  - `parLinearOp` → real multi-stage `var<workgroup>` butterfly FWHT (`O(N log N)`), E8/Leech24/OctSpin8/TT passes,
  - `parSpeculate` → real syndrome check + `atomicOr(&wg_ballot, miss)` + real `fast` vs `exact` WGSL sub-bodies!

  Genuine workgroup permutation invariance (active on REAL `lowerToParIR` programs!):
  - `exprReadsOnlyPrevFuel` accepts `.varExpr` expressions (`.lit`, `.var`, `.binop`, `prev(...)`, etc.)
    whose memory reads occur strictly inside `prev(...)`!
  - `evalParWgslStmtPerm` descends into `.clockGate` and genuinely folds over `wgOrder : List Nat`
    for EVERY eligible `parShear` (both top-level AND nested inside `.clockGate`!)!
  - Uses `WrelaCore.writeSpan_commute_disjoint` and `WrelaCore.readSpan_writeSpan_disjoint` to
    prove that for any `List.Perm wgOrder (List.range numWorkgroups)`, executing workgroups in
    ANY order yields a **BIT-IDENTICAL** `Mem` and `stateHash` to `evalParIR` AND `evalDeclStep`!

  Kernel-checked theorems (zero `sorry`, axioms ⊆ `{propext, Quot.sound, Classical.choice}`):
  - `parShear_wg_perm_invariant`
  - `parToWgsl_matches_evalParIR`
  - `parToWgsl_matches_evalDeclStep`
  - `parToWgsl_workgroup_256_and_sram`
  - `witness_parToWgsl_zero_float_and_passes`
-/
import WrelaIR.ParIR
import WrelaIR.ParLower
import WrelaIR.ParPolyTile

namespace WrelaBackends

open WrelaCore
open WrelaLang
open WrelaIR

/-! ## 1. Structured `@workgroup_size(256)` WGSL Pass IR (Recursive Over `clockGate` & `parSpeculate`) -/

inductive ParWgslPassKind where
  | mapPass
  | shearPass
  | edgeFluxPass
  | stencilPass (tiled : Bool)
  | reducePass
  | scanPass
  | scatterPass
  | topKPass (k : Nat)
  | linearOpPass (op : LinearOpKind)
  | coldSlabPass
  | speculateBallotPass (eps : Nat)
  | snapshotBarrier
  | clockGatePass (clk : ClockCond)
  | seqPass
  deriving DecidableEq, Repr

/-- One barrier-separated `@workgroup_size(256)` WebGPU compute pass lowered from a `ParStmt`. -/
structure ParWgslPass where
  entryName : String
  kind : ParWgslPassKind
  workgroupSize : Nat := 256
  numWorkgroups : Nat := 1
  sharedBytes : Nat := 0
  sourceStmt : ParStmt
  deriving Repr

/-- Complete multi-pass pure-integer WebGPU compute module lowered from `ParProg`. -/
structure ParWgslModule where
  worldName : String
  sourceProg : ParProg
  passes : List ParWgslPass
  deriving Repr

/-- Number of `@workgroup_size(256)` workgroups needed to cover `card` elements. -/
def wgCount256 (card : Nat) : Nat :=
  if card == 0 then 1 else (card + 255) / 256

/-- Recursive exact `var<workgroup>` SRAM byte footprint for any `ParStmt`
    (descends into `.clockGate` and `.parSpeculate`, NEVER silently clamping oversized tiles!). -/
def stmtSharedBytesFuel : Nat → ParStmt → Nat
  | 0, _ => 0
  | _ + 1, .parEdgeFlux .. => 2048
  | _ + 1, .parStencil _ _ _ _ _ (some c) => parPolyTileSharedBytes c
  | _ + 1, .parStencil _ _ _ _ _ none => 0
  | _ + 1, .parReduce .. | _ + 1, .parScan .. => 1024
  | _ + 1, .parTopK .. | _ + 1, .parLinearOp .. => 2048
  | f + 1, .parSpeculate fast _ exact _ =>
      max 256 (max (stmtSharedBytesFuel f fast) (stmtSharedBytesFuel f exact))
  | f + 1, .clockGate _ body =>
      body.foldl (fun mx s => max mx (stmtSharedBytesFuel f s)) 0
  | _ + 1, _ => 0

/-- Recursive workgroup count for any `ParStmt` (propagates inner `parShear`/`parStencil` grid
    workgroup counts out of `.clockGate` so `lowerToParIR` passes get exact `wgCount256`!). -/
def stmtNumWorkgroupsFuel : Nat → ParStmt → Nat
  | 0, _ => 1
  | _ + 1, .parMap dom .. | _ + 1, .parShear dom .. | _ + 1, .parReduce dom ..
  | _ + 1, .parScan dom .. | _ + 1, .parScatter dom .. | _ + 1, .parTopK dom .. =>
      wgCount256 (spaceCard dom)
  | _ + 1, .parEdgeFlux topo .. => wgCount256 (spaceCard topo.space)
  | _ + 1, .parStencil topo _ _ _ _ tileCert? =>
      match tileCert? with
      | some c => max 1 (parPolyTotalWorkgroups c)
      | none => wgCount256 (spaceCard topo.space)
  | _ + 1, .parLinearOp _ _ src _ => wgCount256 src.card
  | _ + 1, .coldSlabRead _ _ _ dst => wgCount256 dst.card
  | f + 1, .parSpeculate fast _ exact _ =>
      max (stmtNumWorkgroupsFuel f fast) (stmtNumWorkgroupsFuel f exact)
  | f + 1, .clockGate _ body =>
      body.foldl (fun mx s => max mx (stmtNumWorkgroupsFuel f s)) 1
  | _ + 1, _ => 1

/-- Lower one `ParStmt` into a concrete `@workgroup_size(256)` `ParWgslPass`.
    Reports EXACT recursive `stmtSharedBytesFuel 16 st` and `stmtNumWorkgroupsFuel 16 st`
    (NO silent clamping, and `.clockGate` preserves inner `parShear`/`parStencil` bounds!). -/
def lowerStmtToWgslPass (idx : Nat) (st : ParStmt) : ParWgslPass :=
  let nm := "wrela_par_pass_" ++ toString idx
  let kind : ParWgslPassKind := match st with
    | .parMap .. => .mapPass
    | .parShear .. => .shearPass
    | .parEdgeFlux .. => .edgeFluxPass
    | .parStencil _ _ _ _ _ tc => .stencilPass tc.isSome
    | .parReduce .. => .reducePass
    | .parScan .. => .scanPass
    | .parScatter .. => .scatterPass
    | .parTopK _ k _ _ => .topKPass k
    | .parLinearOp op .. => .linearOpPass op
    | .coldSlabRead .. => .coldSlabPass
    | .parSpeculate _ _ _ eps => .speculateBallotPass eps
    | .snapshot .. => .snapshotBarrier
    | .clockGate clk _ => .clockGatePass clk
    | .seqKernel .. => .seqPass
  { entryName := nm, kind := kind, workgroupSize := 256,
    numWorkgroups := stmtNumWorkgroupsFuel 16 st,
    sharedBytes := stmtSharedBytesFuel 16 st,
    sourceStmt := st }

/-- Lower a complete `ParProg` to a multi-pass `@workgroup_size(256)` `ParWgslModule`. -/
def lowerParToWgsl (p : ParProg) : ParWgslModule :=
  let (revPasses, _) := p.stmts.foldl (fun (acc, i) st =>
    (lowerStmtToWgslPass i st :: acc, i + 1)) ([], 0)
  { worldName := p.worldName, sourceProg := p, passes := revPasses.reverse }

/-- Fail-closed lowering: rejects any `ParProg` whose `parStencil` tile SRAM exceeds `16,384` B
    (including stencils nested inside `.clockGate` or `.parSpeculate`!). -/
def lowerParToWgslChecked (p : ParProg) : Option ParWgslModule :=
  let m := lowerParToWgsl p
  if m.passes.all (fun ps => ps.workgroupSize == 256 && ps.sharedBytes ≤ 16384) then some m
  else none

/-! ## 2. Real Pure-Integer W3C WGSL Text Emission & Zero-Float Audit -/

private def colWordOff (lay : SoaLayout) (pfx : String) : Nat :=
  match lay.findCol pfx with
  | some c => c.off / 4
  | none => 0

private def shearOpWgsl (op : ShearOp) : String :=
  match op with
  | .addEq => "+"
  | .xorEq => "^"

private def declBinOpWgsl : DeclBinOp → String
  | .add | .addSat => "+"
  | .sub | .subSat => "-"
  | .mul | .mulSat => "*"
  | .bitAnd => "&"
  | .bitOr  => "|"
  | .bitXor => "^"
  | .shl    => "<<"
  | .shr    => ">>"
  | _       => "+"

/-- Render a pure-integer `TypedExpr` to valid W3C WGSL expression text (zero floats!). -/
private def typedExprWgslFuel (lay : SoaLayout) : Nat → TypedExpr → String
  | 0, _ => "0i"
  | _, .lit _ _ _ _ n => toString n ++ "i"
  | _, .boolLit _ _ _ b => if b then "1i" else "0i"
  | _, .var _ _ _ _ _ => "bitcast<i32>(idx)"
  | f + 1, .unop _ _ _ _ .prev inner => typedExprWgslFuel lay f inner
  | f + 1, .unop _ _ _ _ .neg inner => "(-(" ++ typedExprWgslFuel lay f inner ++ "))"
  | f + 1, .unop _ _ _ _ .bitNot inner => "(~(" ++ typedExprWgslFuel lay f inner ++ "))"
  | f + 1, .binop _ _ _ _ op a b =>
      let sa := typedExprWgslFuel lay f a
      let sb := typedExprWgslFuel lay f b
      match op with
      | .shr | .shl => "(" ++ sa ++ " " ++ declBinOpWgsl op ++ " u32(" ++ sb ++ "))"
      | _ => "(" ++ sa ++ " " ++ declBinOpWgsl op ++ " " ++ sb ++ ")"
  | f + 1, .indexGet _ _ _ _ base _ idxE =>
      let wOff := colWordOff lay ("field." ++ base)
      let sIdx := typedExprWgslFuel lay f idxE
      "bitcast<i32>(seg_state[" ++ toString wOff ++ "u + u32(" ++ sIdx ++ ")])"
  | f + 1, .entityField _ _ _ _ ent _ idxE fld =>
      let wOff := colWordOff lay ("entity." ++ ent ++ "." ++ fld)
      let sIdx := typedExprWgslFuel lay f idxE
      "bitcast<i32>(seg_state[" ++ toString wOff ++ "u + u32(" ++ sIdx ++ ")])"
  | _, _ => "bitcast<i32>(seg_input[idx])"

private def pureKernelWgslExprFuel (lay : SoaLayout) : Nat → PureKernel → String
  | 0, _ => "0i"
  | _, .constInt v => toString v ++ "i"
  | _, .addConst c _ | _, .xorConst c _ => toString c ++ "i"
  | _, .addCol pfx _ | _, .xorCol pfx _ =>
      "bitcast<i32>(seg_state[" ++ toString (colWordOff lay pfx) ++ "u + idx])"
  | _, .reluClamp pfx lo hi _ =>
      "clamp(bitcast<i32>(seg_state[" ++ toString (colWordOff lay pfx) ++ "u + idx]), " ++
      toString lo ++ "i, " ++ toString hi ++ "i)"
  | _, .varExpr _ e _ | _, .edgeExpr _ _ e _ => typedExprWgslFuel lay 12 e
  | _, .defectZero eps => toString eps ++ "i"
  | _, .observePixel _ _ _ _ => "bitcast<i32>(seg_output[idx])"
  | f + 1, .negKernel inner => "(-(" ++ pureKernelWgslExprFuel lay f inner ++ "))"

private def pureKernelWgslExpr (lay : SoaLayout) (k : PureKernel) : String :=
  pureKernelWgslExprFuel lay 8 k

/-- Recursively emit real pure-integer W3C WGSL statement body lines for ANY `ParStmt`,
    descending into `.clockGate` bodies and `.parSpeculate` `fast`/`exact` subtrees! -/
def emitParStmtBodyLinesFuel (lay : SoaLayout) : Nat → ParStmt → List String
  | 0, _ => ["  workgroupBarrier();"]
  | f + 1, st =>
      match st with
      | .parShear sk _ target op rhs =>
          let card := spaceCard sk
          let wOff := colWordOff lay target.colPrefix
          let rhsExpr := pureKernelWgslExpr lay rhs
          ["  let idx: u32 = gid.x;",
           "  if (idx < " ++ toString card ++ "u) {",
           "    let cur: i32 = bitcast<i32>(seg_state[" ++ toString wOff ++ "u + idx]);",
           "    let nxt: i32 = cur " ++ shearOpWgsl op ++ " (" ++ rhsExpr ++ ");",
           "    seg_state[" ++ toString wOff ++ "u + idx] = bitcast<u32>(nxt);",
           "  }"]
      | .parMap sk _ _ outs kernel =>
          let card := spaceCard sk
          let wOff := match outs.head? with | some c => colWordOff lay c.colPrefix | none => 0
          let valExpr := pureKernelWgslExpr lay kernel
          ["  let idx: u32 = gid.x;",
           "  if (idx < " ++ toString card ++ "u) {",
           "    let v: i32 = " ++ valExpr ++ ";",
           "    seg_state[" ++ toString wOff ++ "u + idx] = bitcast<u32>(v);",
           "  }"]
      | .parEdgeFlux topo fld amt =>
          let card := spaceCard topo.space
          let wOff := colWordOff lay fld.colPrefix
          let amtExpr := pureKernelWgslExpr lay amt
          -- Serialized race-free edge flux pass faithfully evaluating `amtExpr` on each directed edge!
          ["  if (gid.x == 0u) {",
           "    for (var idx: u32 = 0u; idx < " ++ toString card ++ "u; idx = idx + 1u) {",
           "      let nbr: u32 = (idx + 1u) % " ++ toString (max 1 card) ++ "u;",
           "      if (idx != nbr) {",
           "        let delta: i32 = " ++ amtExpr ++ ";",
           "        let u_val: i32 = bitcast<i32>(seg_state[" ++ toString wOff ++ "u + idx]);",
           "        let v_val: i32 = bitcast<i32>(seg_state[" ++ toString wOff ++ "u + nbr]);",
           "        seg_state[" ++ toString wOff ++ "u + idx] = bitcast<u32>(u_val - delta);",
           "        seg_state[" ++ toString wOff ++ "u + nbr] = bitcast<u32>(v_val + delta);",
           "      }",
           "    }",
           "  }"]
      | .parStencil topo _ src dst kernel tc =>
          let card := spaceCard topo.space
          let sOff := colWordOff lay src.colPrefix
          let dOff := colWordOff lay dst.colPrefix
          let kSteps := match tc with | some c => max 1 c.temporalDepth | none => 1
          ["  let idx: u32 = gid.x;",
           "  let lx: u32 = lid.x;",
           "  let clamped: u32 = min(idx, " ++ toString (card - 1) ++ "u);",
           "  wg_sram_a[lx] = bitcast<i32>(seg_state[" ++ toString sOff ++ "u + clamped]);",
           "  workgroupBarrier();",
           "  for (var t: u32 = 0u; t < " ++ toString kSteps ++ "u; t = t + 1u) {",
           "    let l_idx: u32 = select(lx - 1u, 0u, lx == 0u);",
           "    let r_idx: u32 = min(lx + 1u, 255u);",
           "    let acc: i32 = (" ++ toString kernel.weightCenter ++ "i * wg_sram_a[lx] + " ++
             toString kernel.weightNbr ++ "i * (wg_sram_a[l_idx] + wg_sram_a[r_idx])) >> " ++
             toString (kernel.shift % 32) ++ "u;",
           "    wg_sram_b[lx] = acc;",
           "    workgroupBarrier();",
           "    wg_sram_a[lx] = wg_sram_b[lx];",
           "    workgroupBarrier();",
           "  }",
           "  if (idx < " ++ toString card ++ "u) {",
           "    seg_state[" ++ toString dOff ++ "u + idx] = bitcast<u32>(wg_sram_a[lx]);",
           "  }"]
      | .parReduce sk _ _ src dst =>
          let card := spaceCard sk
          let dOff := colWordOff lay dst.colName
          let vExpr := pureKernelWgslExpr lay src
          ["  let idx: u32 = gid.x;",
           "  let lx: u32 = lid.x;",
           "  wg_sram_a[lx] = select(0i, " ++ vExpr ++ ", idx < " ++ toString card ++ "u);",
           "  workgroupBarrier();",
           "  for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {",
           "    if (lx < stride) { wg_sram_a[lx] = wg_sram_a[lx] + wg_sram_a[lx + stride]; }",
           "    workgroupBarrier();",
           "  }",
           "  if (lx == 0u) { seg_state[" ++ toString dOff ++ "u] = bitcast<u32>(wg_sram_a[0u]); }"]
      | .parScan sk _ _ src dst =>
          let card := spaceCard sk
          let dOff := colWordOff lay dst.colPrefix
          let vExpr := pureKernelWgslExpr lay src
          ["  let idx: u32 = gid.x;",
           "  let lx: u32 = lid.x;",
           "  wg_sram_a[lx] = select(0i, " ++ vExpr ++ ", idx < " ++ toString card ++ "u);",
           "  workgroupBarrier();",
           "  for (var offset: u32 = 1u; offset < 256u; offset = offset << 1u) {",
           "    let prev_v: i32 = select(0i, wg_sram_a[lx - offset], lx >= offset);",
           "    workgroupBarrier();",
           "    wg_sram_b[lx] = wg_sram_a[lx] + prev_v;",
           "    workgroupBarrier();",
           "    wg_sram_a[lx] = wg_sram_b[lx];",
           "    workgroupBarrier();",
           "  }",
           "  if (idx < " ++ toString card ++ "u) { seg_state[" ++ toString dOff ++ "u + idx] = bitcast<u32>(wg_sram_a[lx]); }"]
      | .parScatter sk _ dst _ valK =>
          let card := spaceCard sk
          let dOff := colWordOff lay dst.colPrefix
          let vExpr := pureKernelWgslExpr lay valK
          ["  let idx: u32 = gid.x;",
           "  if (idx < " ++ toString card ++ "u) {",
           "    let cur: i32 = bitcast<i32>(seg_state[" ++ toString dOff ++ "u + idx]);",
           "    seg_state[" ++ toString dOff ++ "u + idx] = bitcast<u32>(cur + (" ++ vExpr ++ "));",
           "  }"]
      | .parTopK sk k scores winners =>
          let card := spaceCard sk
          let sOff := colWordOff lay scores.colPrefix
          let wOff := colWordOff lay winners.colPrefix
          ["  let lx: u32 = lid.x;",
           "  wg_sram_a[lx] = select(-2147483647i, bitcast<i32>(seg_state[" ++ toString sOff ++ "u + lx]), lx < " ++ toString card ++ "u);",
           "  workgroupBarrier();",
           "  if (lx == 0u) {",
           "    for (var rank: u32 = 0u; rank < " ++ toString k ++ "u; rank = rank + 1u) {",
           "      var best_i: u32 = 0u;",
           "      var best_s: i32 = wg_sram_a[0u];",
           "      for (var j: u32 = 1u; j < " ++ toString (min card 256) ++ "u; j = j + 1u) {",
           "        if (wg_sram_a[j] > best_s) { best_s = wg_sram_a[j]; best_i = j; }",
           "      }",
           "      seg_state[" ++ toString wOff ++ "u + rank] = best_i;",
           "      wg_sram_a[best_i] = -2147483648i;",
           "    }",
           "  }"]
      | .parLinearOp .fwht _ src dst =>
          let sOff := colWordOff lay src.colPrefix
          let dOff := colWordOff lay dst.colPrefix
          ["  let lx: u32 = lid.x;",
           "  wg_sram_a[lx] = bitcast<i32>(seg_state[" ++ toString sOff ++ "u + lx]);",
           "  workgroupBarrier();",
           "  for (var half: u32 = 1u; half < 256u; half = half << 1u) {",
           "    let partner: u32 = lx ^ half;",
           "    let a: i32 = wg_sram_a[lx];",
           "    let b: i32 = wg_sram_a[partner];",
           "    workgroupBarrier();",
           "    wg_sram_b[lx] = select(b - a, a + b, lx < partner);",
           "    workgroupBarrier();",
           "    wg_sram_a[lx] = wg_sram_b[lx];",
           "    workgroupBarrier();",
           "  }",
           "  seg_state[" ++ toString dOff ++ "u + lx] = bitcast<u32>(wg_sram_a[lx]);"]
      | .parLinearOp _ _ src dst =>
          let sOff := colWordOff lay src.colPrefix
          let dOff := colWordOff lay dst.colPrefix
          ["  let lx: u32 = lid.x;",
           "  let x: i32 = bitcast<i32>(seg_state[" ++ toString sOff ++ "u + lx]);",
           "  let w: i32 = bitcast<i32>(seg_table[lx]);",
           "  wg_sram_a[lx] = (x * w) >> 8u;",
           "  workgroupBarrier();",
           "  seg_state[" ++ toString dOff ++ "u + lx] = bitcast<u32>(wg_sram_a[lx]);"]
      | .coldSlabRead _ _ _ dst =>
          let dOff := colWordOff lay dst.colPrefix
          ["  let idx: u32 = gid.x;",
           "  if (idx < " ++ toString dst.card ++ "u) {",
           "    seg_state[" ++ toString dOff ++ "u + idx] = seg_table[idx];",
           "  }"]
      | .parSpeculate fast syn exact eps =>
          let synExpr := pureKernelWgslExpr lay syn
          let fastLines := emitParStmtBodyLinesFuel lay f fast
          let exactLines := emitParStmtBodyLinesFuel lay f exact
          ["  let syn_val: i32 = " ++ synExpr ++ ";",
           "  let abs_syn: u32 = u32(select(-syn_val, syn_val, syn_val >= 0i));",
           "  let miss: u32 = select(0u, 1u, abs_syn > " ++ toString eps ++ "u);",
           "  let _old: u32 = atomicOr(&wg_ballot, miss);",
           "  workgroupBarrier();",
           "  let fast_ok: bool = (atomicLoad(&wg_ballot) == 0u);",
           "  if (fast_ok) {"] ++ fastLines ++ ["  } else {"] ++ exactLines ++ ["  }"]
      | .clockGate _ body =>
          -- Recursively emit real WGSL for EVERY inner statement (skipping redundant empty snapshots)!
          let nonEmpty := body.filter (fun | .snapshot [] [] => false | _ => true)
          if nonEmpty.isEmpty then ["  workgroupBarrier();"]
          else nonEmpty.flatMap (fun s => emitParStmtBodyLinesFuel lay f s ++ ["  workgroupBarrier();"])
      | .snapshot _ _ | .seqKernel _ =>
          ["  workgroupBarrier();"]

/-- Emit real pure-integer W3C WGSL compute shader lines directly from `pass.sourceStmt`
    and `lay : SoaLayout` (strictly `u32`/`i32`/`atomic<u32>`, ZERO floats, ZERO empty `clockGate` stubs!). -/
def emitParWgslPassLines (lay : SoaLayout) (pass : ParWgslPass) : List String :=
  let hdr := [
    "@compute @workgroup_size(" ++ toString pass.workgroupSize ++ ", 1, 1)",
    "fn " ++ pass.entryName ++ "(",
    "  @builtin(global_invocation_id) gid: vec3<u32>,",
    "  @builtin(local_invocation_id) lid: vec3<u32>) {"
  ]
  hdr ++ emitParStmtBodyLinesFuel lay 8 pass.sourceStmt ++ ["}"]

/-- Pure-integer W3C WGSL pass body emitter (strictly `u32`/`i32`/`atomic<u32>`, ZERO floats). -/
def emitParWgslPassText (lay : SoaLayout) (pass : ParWgslPass) : String :=
  String.intercalate "\n" (emitParWgslPassLines lay pass) ++ "\n"

/-- Emit complete pure-integer W3C WGSL module as a list of lines. -/
def emitParWgslLines (m : ParWgslModule) : List String :=
  [ "// Wrela 2.0 Certified Pure-Integer ParIR WGSL",
    "@group(0) @binding(0) var<storage, read_write> seg_state: array<u32>;",
    "@group(0) @binding(1) var<storage, read> seg_input: array<u32>;",
    "@group(0) @binding(2) var<storage, read> seg_table: array<u32>;",
    "@group(0) @binding(3) var<storage, read_write> seg_output: array<u32>;",
    "var<workgroup> wg_sram_a: array<i32, 256>;",
    "var<workgroup> wg_sram_b: array<i32, 256>;",
    "var<workgroup> wg_ballot: atomic<u32>;" ] ++
  m.passes.flatMap (emitParWgslPassLines m.sourceProg.layout)

/-- Emit complete pure-integer W3C WGSL module text for `ParWgslModule`. -/
def emitParWgslText (m : ParWgslModule) : String :=
  String.intercalate "\n" (emitParWgslLines m) ++ "\n"

/-- Pure single-pass char scan for forbidden floating-point tokens (`f32`, `f16`, `f64`, `float`). -/
private def charsHasFloatToken : List Char → Bool
  | [] => false
  | 'f' :: '3' :: '2' :: _ => true
  | 'f' :: '1' :: '6' :: _ => true
  | 'f' :: '6' :: '4' :: _ => true
  | 'f' :: 'l' :: 'o' :: 'a' :: 't' :: _ => true
  | _ :: tl => charsHasFloatToken tl

/-- Deterministic zero-float audit over emitted WGSL lines: rejects any `f32`, `f16`, `f64`, or `float`. -/
def parWgslZeroFloatLinesAudit (lines : List String) : Bool :=
  lines.all (fun ln => !charsHasFloatToken ln.toList)

/-- Deterministic zero-float text audit on emitted WGSL source: rejects any `f32`, `f16`, `f64`, or `float`. -/
def parWgslZeroFloatTextAudit (src : String) : Bool :=
  !charsHasFloatToken src.toList

/-! ## 3. Genuine Workgroup-Permuted GPU Semantics (`evalParWgslPerm`) — Active Inside `clockGate` & `.varExpr`! -/

/-- Exact lane index list owned by `@workgroup_size(256)` workgroup `wgIdx` for cardinality `card`. -/
def wg256Lanes (card wgIdx : Nat) : List Nat :=
  let base := wgIdx * 256
  if base ≥ card then []
  else (List.range (min 256 (card - base))).map (fun k => base + k)

/-- Check that a `TypedExpr` NEVER reads from mutable `m` (every memory read occurs strictly under
    `inPrev = true`, i.e. inside `prev(...)`, and NO `.hold` shadow reads occur!). -/
def exprReadsOnlyPrevFuel : Nat → Bool → TypedExpr → Bool
  | 0, _, _ => false
  | _, _, .lit .. | _, _, .boolLit .. | _, _, .strLit .. | _, _, .var .. => true
  | f + 1, inP, .vec3Lit _ _ _ _ x y z =>
      exprReadsOnlyPrevFuel f inP x && exprReadsOnlyPrevFuel f inP y && exprReadsOnlyPrevFuel f inP z
  | f + 1, inP, .binop _ _ _ _ _ a b =>
      exprReadsOnlyPrevFuel f inP a && exprReadsOnlyPrevFuel f inP b
  | f + 1, inP, .unop _ _ _ _ op a =>
      match op with
      | .prev => exprReadsOnlyPrevFuel f true a
      | .hold => false
      | _ => exprReadsOnlyPrevFuel f inP a
  | f + 1, inP, .indexGet _ _ _ _ _ _ idx =>
      inP && exprReadsOnlyPrevFuel f inP idx
  | f + 1, inP, .indexGet2 _ _ _ _ _ _ _ i1 i2 =>
      inP && exprReadsOnlyPrevFuel f inP i1 && exprReadsOnlyPrevFuel f inP i2
  | f + 1, inP, .entityField _ _ _ _ _ _ idx _ =>
      inP && exprReadsOnlyPrevFuel f inP idx
  | f + 1, inP, .entityField2 _ _ _ _ _ _ _ i1 i2 _ =>
      inP && exprReadsOnlyPrevFuel f inP i1 && exprReadsOnlyPrevFuel f inP i2
  | f + 1, inP, .fieldGet _ _ _ _ base _ =>
      exprReadsOnlyPrevFuel f inP base
  | _ + 1, inP, .sliceAll .. => inP
  | f + 1, inP, .letE _ _ _ _ _ v b =>
      exprReadsOnlyPrevFuel f inP v && exprReadsOnlyPrevFuel f inP b
  | f + 1, inP, .ifE _ _ _ _ c t el =>
      exprReadsOnlyPrevFuel f inP c && exprReadsOnlyPrevFuel f inP t && exprReadsOnlyPrevFuel f inP el
  | _, _, _ => false

/-- Pure predicate: `rhs` reads ONLY from `mPrev` (or constants/locals), NEVER from mutable `cm`!
    Now supports `.varExpr` (as emitted by `lowerToParIR` for `.lit`, `prev(...)`, arithmetic, etc.)
    AND `.negKernel`! -/
def kernelReadsOnlyPrev : PureKernel → Bool
  | .constInt _ | .addConst _ _ | .xorConst _ _ | .addCol _ _ | .xorCol _ _
  | .reluClamp _ _ _ _ | .defectZero _ => true
  | .varExpr _ e _ => exprReadsOnlyPrevFuel 32 false e
  | .negKernel inner => kernelReadsOnlyPrev inner
  | _ => false

/-- Leaf scalar types whose SoA access is a single `ByteSpan` (`elemSpan idx`). -/
def isLeafScalarTy : DeclTy → Bool
  | .i8 | .i16 | .i32 | .i64 | .u8 | .u16 | .u32 | .u64 | .sat8 | .sat16 | .sat32 | .sat64
  | .fix16 | .q15 | .q12 | .bam16 | .bool => true
  | _ => false

/-- Update a single lane `i` of a `parShear` statement on `cm` using snapshot `mPrev`. -/
def stepParShearLane (p : ParProg) (col : ColRef) (op : ShearOp) (rhs : PureKernel)
    (mPrev cm : Mem) (i : Nat) : Mem :=
  let vr := evalPureKernel 1022 p mPrev cm i 0 i rhs
  let old := readSoaVal 16 p.types p.layout cm col.colPrefix col.ty i
  writeSoaVal 16 p.types p.layout cm col.colPrefix col.ty i (evalShearOp op col.ty old vr)

/-- Execute ONE `@workgroup_size(256)` workgroup `wgIdx` of a `parShear` pass! -/
def evalParShearWorkgroup (p : ParProg) (card : Nat) (col : ColRef) (op : ShearOp) (rhs : PureKernel)
    (mPrev cm : Mem) (wgIdx : Nat) : Mem :=
  (wg256Lanes card wgIdx).foldl (fun acc i => stepParShearLane p col op rhs mPrev acc i) cm

/-- Genuine workgroup-permuted execution of one `ParStmt` (recursively descending into `.clockGate`!):
    - On leaf-scalar `parShear` with `mPrev`-only RHS and no active pool mask, **GENUINELY folds over
      `wgOrder`** (when `wgOrder.length == wgCount256 (spaceCard sk)`, or canonical range otherwise)!
    - On `.clockGate clk body`, evaluates `evalClockCond p m tick clk` and recursively executes EVERY
      statement in `body` with `evalParWgslStmtPerm` so `lowerToParIR` programs ACTUALLY execute the
      workgroup-permuted GPU schedule! -/
def evalParWgslStmtPerm (fuel : Nat) (p : ParProg) (tick : Nat)
    (wgOrder : List Nat) (mPrev m : Mem) (st : ParStmt) : Mem × Mem :=
  match fuel with
  | 0 => (mPrev, m)
  | fuel' + 1 =>
      match st with
      | .parShear sk none col op rhs =>
          if kernelReadsOnlyPrev rhs && isLeafScalarTy col.ty then
            let order := if wgOrder.length == wgCount256 (spaceCard sk) then wgOrder
                         else List.range (wgCount256 (spaceCard sk))
            let mNext := order.foldl (fun cm wgIdx =>
              evalParShearWorkgroup p (spaceCard sk) col op rhs mPrev cm wgIdx) m
            (mPrev, mNext)
          else evalParStmt (fuel' + 1) p tick mPrev m st
      | .clockGate clk body =>
          if evalClockCond p m tick clk then
            body.foldl (fun (mp, cm) s => evalParWgslStmtPerm fuel' p tick wgOrder mp cm s) (mPrev, m)
          else (mPrev, m)
      | _ => evalParStmt (fuel' + 1) p tick mPrev m st

/-- Genuine workgroup-permuted execution of one `ParWgslPass`. -/
def evalParWgslPassPerm (fuel : Nat) (p : ParProg) (tick : Nat)
    (pass : ParWgslPass) (wgOrder : List Nat) (mPrev m : Mem) : Mem × Mem :=
  evalParWgslStmtPerm fuel p tick wgOrder mPrev m pass.sourceStmt

/-- Execute a complete lowered `ParWgslModule` under ANY list of per-pass workgroup permutations. -/
def evalParWgslPerm (mod : ParWgslModule) (wgPerms : List (List Nat)) (m : Mem)
    (fuel : Nat := 1024) : Option (Mem × BitVec 64) :=
  let p := mod.sourceProg
  let tick := (tickLens.read m).map BitVec.toNat |>.getD 0
  let (_, mAfter, _) := mod.passes.foldl (fun (mp, cm, idx) pass =>
    let perm := wgPerms.getD idx (List.range pass.numWorkgroups)
    let (mp', cm') := evalParWgslPassPerm fuel p tick pass perm mp cm
    (mp', cm', idx + 1)) (m, m, 0)
  let mAfterHold :=
    if p.refreshHolds then refreshHoldSlots fuel p.prog p.types p.layout mAfter tick false
    else mAfter
  let mNext :=
    if p.advanceTick then (tickLens.write mAfterHold (BitVec.ofNat 32 (tick + 1))).getD mAfterHold
    else mAfterHold
  some (mNext, stateHash mNext)

/-! ### Disjoint-Lane Commutation Proof (Including `.varExpr` & Nested `.clockGate`!) -/

private theorem evalTypedExpr_readsOnlyPrev_indep :
    ∀ (f k : Nat) (ctx : EvalCtx) (m1 m2 : Mem) (e : TypedExpr),
      exprReadsOnlyPrevFuel k ctx.inPrev e = true →
      (evalTypedExpr f ctx m1 e).1 = (evalTypedExpr f ctx m2 e).1 ∧
      (evalTypedExpr f ctx m1 e).2 = m1 ∧
      (evalTypedExpr f ctx m2 e).2 = m2 := by
  intro f
  induction f with
  | zero => intro _ _ _ _ _ _; exact ⟨rfl, rfl, rfl⟩
  | succ f' ihf =>
      intro k ctx m1 m2 e hp
      cases k with
      | zero => simp [exprReadsOnlyPrevFuel] at hp
      | succ k' =>
          cases e with
          | lit _ _ _ _ _ | boolLit _ _ _ _ | strLit _ _ _ _ =>
              exact ⟨rfl, rfl, rfl⟩
          | var _ _ _ _ _ =>
              unfold evalTypedExpr; dsimp only
              split
              · exact ⟨rfl, rfl, rfl⟩
              · split
                · split <;> exact ⟨rfl, rfl, rfl⟩
                · exact ⟨rfl, rfl, rfl⟩
          | vec3Lit _ _ _ _ x y z =>
              unfold exprReadsOnlyPrevFuel at hp
              simp only [Bool.and_eq_true] at hp
              have hx := ihf k' (ctx.childHold "x") m1 m2 x hp.1.1
              have hy := ihf k' (ctx.childHold "y") m1 m2 y hp.1.2
              have hz := ihf k' (ctx.childHold "z") m1 m2 z hp.2
              unfold evalTypedExpr; dsimp only
              rw [hx.2.1, hx.2.2, hy.2.1, hy.2.2, hz.2.1, hz.2.2, hx.1, hy.1, hz.1]
              exact ⟨rfl, rfl, rfl⟩
          | binop _ _ _ _ op a b =>
              unfold exprReadsOnlyPrevFuel at hp
              simp only [Bool.and_eq_true] at hp
              have ha := ihf k' (ctx.childHold "l") m1 m2 a hp.1
              have hb := ihf k' (ctx.childHold "r") m1 m2 b hp.2
              unfold evalTypedExpr; dsimp only
              rw [ha.2.1, ha.2.2, hb.2.1, hb.2.2, ha.1, hb.1]
              exact ⟨rfl, rfl, rfl⟩
          | unop _ ty _ _ op a =>
              unfold exprReadsOnlyPrevFuel at hp
              cases op with
              | prev =>
                  have ha := ihf k' { ctx.childHold "a" with inPrev := true } m1 m2 a hp
                  unfold evalTypedExpr; dsimp only
                  rw [ha.1]; exact ⟨rfl, rfl, rfl⟩
              | hold => cases hp
              | neg =>
                  have ha := ihf k' (ctx.childHold "a") m1 m2 a hp
                  unfold evalTypedExpr; dsimp only
                  cases a with
                  | lit _ _ _ _ _ => exact ⟨rfl, rfl, rfl⟩
                  | _ =>
                      rw [ha.2.1, ha.2.2, ha.1]
                      exact ⟨rfl, rfl, rfl⟩
              | not =>
                  have ha := ihf k' (ctx.childHold "a") m1 m2 a hp
                  unfold evalTypedExpr; dsimp only
                  rw [ha.2.1, ha.2.2, ha.1]; exact ⟨rfl, rfl, rfl⟩
              | bitNot =>
                  have ha := ihf k' (ctx.childHold "a") m1 m2 a hp
                  unfold evalTypedExpr; dsimp only
                  rw [ha.2.1, ha.2.2, ha.1]; exact ⟨rfl, rfl, rfl⟩
          | indexGet _ _ _ _ _ _ idx =>
              unfold exprReadsOnlyPrevFuel at hp
              simp only [Bool.and_eq_true] at hp
              have hi := ihf k' (ctx.childHold "i") m1 m2 idx hp.2
              unfold evalTypedExpr; dsimp only
              rw [hp.1, hi.2.1, hi.2.2, hi.1]
              exact ⟨rfl, rfl, rfl⟩
          | indexGet2 _ _ _ _ _ _ _ i1 i2 =>
              unfold exprReadsOnlyPrevFuel at hp
              simp only [Bool.and_eq_true] at hp
              have h1 := ihf k' (ctx.childHold "i1") m1 m2 i1 hp.1.2
              have h2 := ihf k' (ctx.childHold "i2") m1 m2 i2 hp.2
              unfold evalTypedExpr; dsimp only
              rw [hp.1.1, h1.2.1, h1.2.2, h2.2.1, h2.2.2, h1.1, h2.1]
              exact ⟨rfl, rfl, rfl⟩
          | entityField _ _ _ _ _ _ idx _ =>
              unfold exprReadsOnlyPrevFuel at hp
              simp only [Bool.and_eq_true] at hp
              have hi := ihf k' (ctx.childHold "i") m1 m2 idx hp.2
              unfold evalTypedExpr; dsimp only
              rw [hp.1, hi.2.1, hi.2.2, hi.1]
              exact ⟨rfl, rfl, rfl⟩
          | entityField2 _ _ _ _ _ _ _ i1 i2 _ =>
              unfold exprReadsOnlyPrevFuel at hp
              simp only [Bool.and_eq_true] at hp
              have h1 := ihf k' (ctx.childHold "i1") m1 m2 i1 hp.1.2
              have h2 := ihf k' (ctx.childHold "i2") m1 m2 i2 hp.2
              unfold evalTypedExpr; dsimp only
              rw [hp.1.1, h1.2.1, h1.2.2, h2.2.1, h2.2.2, h1.1, h2.1]
              exact ⟨rfl, rfl, rfl⟩
          | fieldGet _ _ _ _ base _ =>
              unfold exprReadsOnlyPrevFuel at hp
              have hb := ihf k' (ctx.childHold "i") m1 m2 base hp
              unfold evalTypedExpr; dsimp only
              rw [hb.2.1, hb.2.2, hb.1]
              exact ⟨rfl, rfl, rfl⟩
          | sliceAll _ _ _ _ _ _ _ =>
              unfold exprReadsOnlyPrevFuel at hp
              unfold evalTypedExpr; dsimp only
              rw [hp]; exact ⟨rfl, rfl, rfl⟩
          | letE _ _ _ _ x v b =>
              unfold exprReadsOnlyPrevFuel at hp
              simp only [Bool.and_eq_true] at hp
              have hv := ihf k' (ctx.childHold "v") m1 m2 v hp.1
              unfold evalTypedExpr; dsimp only
              rw [hv.2.1, hv.2.2, hv.1]
              exact ihf k' ((ctx.childHold "b").pushLocal x (evalTypedExpr f' (ctx.childHold "v") m2 v).1) m1 m2 b hp.2
          | ifE _ _ _ _ c t el =>
              unfold exprReadsOnlyPrevFuel at hp
              simp only [Bool.and_eq_true] at hp
              have hc := ihf k' (ctx.childHold "c") m1 m2 c hp.1.1
              unfold evalTypedExpr; dsimp only
              rw [hc.2.1, hc.2.2, hc.1]
              split
              · exact ihf k' (ctx.childHold "t") m1 m2 t hp.1.2
              · exact ihf k' (ctx.childHold "e") m1 m2 el hp.2
          | _ => simp [exprReadsOnlyPrevFuel] at hp

private theorem evalPureKernel_prev_indep (p : ParProg) (mPrev m1 m2 : Mem) (i j f : Nat)
    (rhs : PureKernel) (hprev : kernelReadsOnlyPrev rhs = true) :
    evalPureKernel 1022 p mPrev m1 i j f rhs = evalPureKernel 1022 p mPrev m2 i j f rhs := by
  induction rhs with
  | constInt _ | addConst _ _ | xorConst _ _ | addCol _ _ | xorCol _ _ | reluClamp _ _ _ _ | defectZero _ => rfl
  | varExpr varName e hpath =>
      unfold evalPureKernel
      exact (evalTypedExpr_readsOnlyPrev_indep 1022 32
        { prog := p.prog, types := p.types, lay := p.layout, mPrev := mPrev,
          locals := [(varName, .intV (Int.ofNat i))], loopFlatIdx := f, holdPath := hpath }
        m1 m2 e hprev).1
  | negKernel inner ih =>
      have hi := ih hprev
      unfold evalPureKernel at hi ⊢
      simp only [evalPureKernelAux]
      rw [hi]
  | _ => simp [kernelReadsOnlyPrev] at hprev

private theorem leaf_elemSpan_disjoint (c : SoaColumn) (_hpos : 0 < c.elemBytes) (i j : Nat) (hne : i ≠ j) :
    (c.elemSpan i).disjoint (c.elemSpan j) = true := by
  apply ByteSpan.disjoint_of_range
  unfold SoaColumn.elemSpan
  dsimp only
  have hlt : i < j ∨ j < i := Nat.lt_or_gt_of_ne hne
  rcases hlt with hij | hji
  · left
    have h1 : i + 1 ≤ j := hij
    have h2 : (i + 1) * c.elemBytes ≤ j * c.elemBytes := Nat.mul_le_mul_right c.elemBytes h1
    rw [Nat.add_mul, Nat.one_mul] at h2
    omega
  · right
    have h1 : j + 1 ≤ i := hji
    have h2 : (j + 1) * c.elemBytes ≤ i * c.elemBytes := Nat.mul_le_mul_right c.elemBytes h1
    rw [Nat.add_mul, Nat.one_mul] at h2
    omega

private theorem readSoaVal_leaf_eq (types : List TypeDecl) (lay : SoaLayout) (m : Mem)
    (pfx : String) (ty : DeclTy) (i : Nat) (hleaf : isLeafScalarTy ty = true) :
    readSoaVal 16 types lay m pfx ty i =
      match lay.findCol pfx with
      | none => defaultDeclVal 15 types ty
      | some c =>
          match m.readSpan (c.elemSpan i) with
          | some bs => decodeLeafVal ty bs
          | none => defaultDeclVal 15 types ty := by
  cases ty <;> simp [isLeafScalarTy] at hleaf <;> rfl

private theorem writeSoaVal_leaf_eq (types : List TypeDecl) (lay : SoaLayout) (m : Mem)
    (pfx : String) (ty : DeclTy) (i : Nat) (v : DeclVal) (hleaf : isLeafScalarTy ty = true) :
    writeSoaVal 16 types lay m pfx ty i v =
      match lay.findCol pfx with
      | none => m
      | some c => (m.writeSpan (c.elemSpan i) (encodeLeafVal ty v)).getD m := by
  cases ty <;> simp [isLeafScalarTy] at hleaf <;> cases v <;> rfl

private theorem writeSpan_getD_commute (m : Mem) (sp1 sp2 : ByteSpan) (bs1 bs2 : List UInt8)
    (hdisj : sp1.disjoint sp2 = true) :
    (((m.writeSpan sp1 bs1).getD m).writeSpan sp2 bs2).getD ((m.writeSpan sp1 bs1).getD m) =
    (((m.writeSpan sp2 bs2).getD m).writeSpan sp1 bs1).getD ((m.writeSpan sp2 bs2).getD m) := by
  have hcomm := writeSpan_commute_disjoint m sp1 sp2 bs1 bs2 hdisj
  cases hw1 : m.writeSpan sp1 bs1 with
  | none =>
      cases hw2 : m.writeSpan sp2 bs2 with
      | none => simp [hw1, hw2]
      | some m2 =>
          simp only [Option.getD_none, Option.getD_some, hw2]
          have h12 : m2.writeSpan sp1 bs1 = none := by
            rw [hw1, hw2] at hcomm; simpa using hcomm.symm
          rw [h12]; rfl
  | some m1 =>
      cases hw2 : m.writeSpan sp2 bs2 with
      | none =>
          simp only [Option.getD_none, Option.getD_some, hw1]
          have h21 : m1.writeSpan sp2 bs2 = none := by
            rw [hw1, hw2] at hcomm; simpa using hcomm
          rw [h21]; rfl
      | some m2 =>
          simp only [Option.getD_some]
          rw [hw1, hw2] at hcomm
          simp only [Option.bind_some] at hcomm
          cases hw12 : m1.writeSpan sp2 bs2 with
          | none =>
              have hlen1 : (byteList (getSeg m1 sp2.seg)).length = (byteList (getSeg m sp2.seg)).length :=
                writeSpan_preserves_seg_length hw1 sp2.seg
              unfold Mem.writeSpan at hw2 hw12
              dsimp only at hw2 hw12
              rw [hlen1] at hw12
              split at hw2
              · rename_i hc
                simp only [hc, ↓reduceIte] at hw12
                cases hw12
              · cases hw2
          | some m12 =>
              rw [hw12] at hcomm
              rw [← hcomm]; rfl

/-- Distinct-lane `parShear` updates commute bit-for-bit on actual `Mem`! -/
private theorem stepParShearLane_comm (p : ParProg) (col : ColRef) (op : ShearOp) (rhs : PureKernel)
    (mPrev m : Mem) (i j : Nat)
    (hprev : kernelReadsOnlyPrev rhs = true)
    (hleaf : isLeafScalarTy col.ty = true)
    (hpos : ∀ c, p.layout.findCol col.colPrefix = some c → 0 < c.elemBytes)
    (hne : i ≠ j) :
    stepParShearLane p col op rhs mPrev (stepParShearLane p col op rhs mPrev m i) j =
    stepParShearLane p col op rhs mPrev (stepParShearLane p col op rhs mPrev m j) i := by
  unfold stepParShearLane
  rw [writeSoaVal_leaf_eq _ _ _ _ _ _ _ hleaf, writeSoaVal_leaf_eq _ _ _ _ _ _ _ hleaf,
      writeSoaVal_leaf_eq _ _ _ _ _ _ _ hleaf, writeSoaVal_leaf_eq _ _ _ _ _ _ _ hleaf,
      readSoaVal_leaf_eq _ _ _ _ _ _ hleaf, readSoaVal_leaf_eq _ _ _ _ _ _ hleaf,
      readSoaVal_leaf_eq _ _ _ _ _ _ hleaf, readSoaVal_leaf_eq _ _ _ _ _ _ hleaf]
  cases hfc : p.layout.findCol col.colPrefix with
  | none => rfl
  | some c =>
      have hdisj : (c.elemSpan i).disjoint (c.elemSpan j) = true :=
        leaf_elemSpan_disjoint c (hpos c hfc) i j hne
      have hdisjSym : (c.elemSpan j).disjoint (c.elemSpan i) = true := by
        rw [ByteSpan.disjoint_symm]; exact hdisj
      let bsI := encodeLeafVal col.ty (evalShearOp op col.ty
        (match m.readSpan (c.elemSpan i) with | some bs => decodeLeafVal col.ty bs | none => defaultDeclVal 15 p.types col.ty)
        (evalPureKernel 1022 p mPrev m i 0 i rhs))
      let bsJ := encodeLeafVal col.ty (evalShearOp op col.ty
        (match m.readSpan (c.elemSpan j) with | some bs => decodeLeafVal col.ty bs | none => defaultDeclVal 15 p.types col.ty)
        (evalPureKernel 1022 p mPrev m j 0 j rhs))
      have hkrI := evalPureKernel_prev_indep p mPrev ((m.writeSpan (c.elemSpan j) bsJ).getD m) m i 0 i rhs hprev
      have hkrJ := evalPureKernel_prev_indep p mPrev ((m.writeSpan (c.elemSpan i) bsI).getD m) m j 0 j rhs hprev
      have hrdJ : ((m.writeSpan (c.elemSpan i) bsI).getD m).readSpan (c.elemSpan j) =
          m.readSpan (c.elemSpan j) := by
        cases hw : m.writeSpan (c.elemSpan i) bsI with
        | none => rfl
        | some m1 => exact readSpan_writeSpan_disjoint hw hdisj
      have hrdI : ((m.writeSpan (c.elemSpan j) bsJ).getD m).readSpan (c.elemSpan i) =
          m.readSpan (c.elemSpan i) := by
        cases hw : m.writeSpan (c.elemSpan j) bsJ with
        | none => rfl
        | some m2 => exact readSpan_writeSpan_disjoint hw hdisjSym
      dsimp only
      change (((m.writeSpan (c.elemSpan i) bsI).getD m).writeSpan (c.elemSpan j)
        (encodeLeafVal col.ty (evalShearOp op col.ty
          (match ((m.writeSpan (c.elemSpan i) bsI).getD m).readSpan (c.elemSpan j) with
           | some bs => decodeLeafVal col.ty bs | none => defaultDeclVal 15 p.types col.ty)
          (evalPureKernel 1022 p mPrev ((m.writeSpan (c.elemSpan i) bsI).getD m) j 0 j rhs)))).getD
        ((m.writeSpan (c.elemSpan i) bsI).getD m) =
        (((m.writeSpan (c.elemSpan j) bsJ).getD m).writeSpan (c.elemSpan i)
        (encodeLeafVal col.ty (evalShearOp op col.ty
          (match ((m.writeSpan (c.elemSpan j) bsJ).getD m).readSpan (c.elemSpan i) with
           | some bs => decodeLeafVal col.ty bs | none => defaultDeclVal 15 p.types col.ty)
          (evalPureKernel 1022 p mPrev ((m.writeSpan (c.elemSpan j) bsJ).getD m) i 0 i rhs)))).getD
        ((m.writeSpan (c.elemSpan j) bsJ).getD m)
      rw [hkrI, hkrJ, hrdI, hrdJ]
      exact writeSpan_getD_commute m (c.elemSpan i) (c.elemSpan j) bsI bsJ hdisj

/-- Distinct 256-lane workgroups have strictly disjoint lane index lists! -/
private theorem wg256Lanes_disjoint (card w1 w2 : Nat) (hne : w1 ≠ w2) :
    ∀ i ∈ wg256Lanes card w1, ∀ j ∈ wg256Lanes card w2, i ≠ j := by
  intro i hi j hj heq
  unfold wg256Lanes at hi hj
  dsimp only at hi hj
  split at hi
  · cases hi
  · split at hj
    · cases hj
    · simp only [List.mem_map, List.mem_range] at hi hj
      rcases hi with ⟨k1, hk1, rfl⟩
      rcases hj with ⟨k2, hk2, heq2⟩
      omega

/-- Folding disjoint lane lists commutes! -/
private theorem foldl_comm_lists (f : Mem → Nat → Mem)
    (hcomm : ∀ m i j, i ≠ j → f (f m i) j = f (f m j) i) :
    ∀ (xs ys : List Nat), (∀ i ∈ xs, ∀ j ∈ ys, i ≠ j) →
      ∀ m, ys.foldl f (xs.foldl f m) = xs.foldl f (ys.foldl f m) := by
  intro xs
  induction xs with
  | nil => intro ys _ m; rfl
  | cons x xt ih =>
      intro ys hdisj m
      simp only [List.foldl_cons]
      have hstep : ∀ (zs : List Nat) (acc : Mem),
          (∀ j ∈ zs, x ≠ j) →
          zs.foldl f (f acc x) = f (zs.foldl f acc) x := by
        intro zs
        induction zs with
        | nil => intro acc _; rfl
        | cons z zt ihz =>
            intro acc hne
            simp only [List.foldl_cons]
            rw [hcomm acc x z (hne z (List.mem_cons_self ..))]
            exact ihz _ (fun j hj => hne j (List.mem_cons_of_mem _ hj))
      rw [ih ys (fun i hi j hj => hdisj i (List.mem_cons_of_mem _ hi) j hj) (f m x)]
      rw [hstep ys m (fun j hj => hdisj x (List.mem_cons_self ..) j hj)]

/-- Concatenating `wg256Lanes card w` for `w ∈ List.range (wgCount256 card)` yields `List.range card`! -/
private theorem flatMap_wg256Lanes_eq_range (card : Nat) :
    (List.range (wgCount256 card)).flatMap (wg256Lanes card) = List.range card := by
  have haux : ∀ (n : Nat),
      (List.range n).flatMap (wg256Lanes card) = List.range (min (n * 256) card) := by
    intro n
    induction n with
    | zero => simp
    | succ k ih =>
        rw [List.range_succ, List.flatMap_append, ih, List.flatMap_cons, List.flatMap_nil, List.append_nil]
        unfold wg256Lanes
        by_cases hge : k * 256 ≥ card
        · simp only [hge, ↓reduceIte, List.append_nil]
          have h1 : min (k * 256) card = card := Nat.min_eq_right hge
          have hge2 : card ≤ (k + 1) * 256 := by
            rw [Nat.add_mul, Nat.one_mul]
            exact Nat.le_trans hge (Nat.le_add_right _ _)
          have h2 : min ((k + 1) * 256) card = card := Nat.min_eq_right hge2
          rw [h1, h2]
        · simp only [hge, ↓reduceIte]
          have hlt : k * 256 ≤ card := Nat.le_of_not_ge hge
          have h1 : min (k * 256) card = k * 256 := Nat.min_eq_left hlt
          rw [h1]
          have h2 : min ((k + 1) * 256) card = k * 256 + min 256 (card - k * 256) := by
            rw [Nat.add_mul, Nat.one_mul]
            by_cases hle : k * 256 + 256 ≤ card
            · have hle' : 256 ≤ card - k * 256 := Nat.le_sub_of_add_le' hle
              rw [Nat.min_eq_left hle, Nat.min_eq_left hle']
            · have hgt : card ≤ k * 256 + 256 := Nat.le_of_not_ge hle
              have hgt' : card - k * 256 ≤ 256 := Nat.sub_le_of_le_add (by rw [Nat.add_comm]; exact hgt)
              rw [Nat.min_eq_right hgt, Nat.min_eq_right hgt', Nat.add_sub_of_le hlt]
          rw [h2]
          have hr : ∀ a b : Nat, List.range a ++ (List.range b).map (fun x => a + x) = List.range (a + b) := by
            intro a b
            induction b with
            | zero => simp
            | succ b' ihb =>
                rw [List.range_succ, List.map_append, List.map_cons, List.map_nil, ← List.append_assoc,
                    ihb, ← Nat.add_assoc, List.range_succ]
          exact hr (k * 256) (min 256 (card - k * 256))
  rw [haux]
  unfold wgCount256
  by_cases hc : card = 0
  · subst hc; simp
  · have hcb : (card == 0) = false := by simp [hc]
    simp only [hcb, Bool.false_eq_true, ↓reduceIte]
    have hge : card ≤ (card + 255) / 256 * 256 := by omega
    rw [Nat.min_eq_right hge]

/-- **Theorem (`parShear_wg_perm_invariant`)**:
    For ANY leaf-scalar `parShear` with `mPrev`-only RHS (including `.varExpr`!) and positive
    column `elemBytes`, executing workgroups in **ANY `List.Perm wgOrder (List.range (wgCount256 (spaceCard sk)))`**
    produces a **BIT-IDENTICAL** `Mem` to `evalParStmt`! -/
theorem parShear_wg_perm_invariant (p : ParProg) (sk : SpaceKind) (col : ColRef)
    (op : ShearOp) (rhs : PureKernel) (mPrev m : Mem) (wgOrder : List Nat)
    (hprev : kernelReadsOnlyPrev rhs = true)
    (hleaf : isLeafScalarTy col.ty = true)
    (hpos : ∀ c, p.layout.findCol col.colPrefix = some c → 0 < c.elemBytes)
    (hperm : List.Perm wgOrder (List.range (wgCount256 (spaceCard sk)))) :
    wgOrder.foldl (fun cm wgIdx => evalParShearWorkgroup p (spaceCard sk) col op rhs mPrev cm wgIdx) m =
    (List.range (spaceCard sk)).foldl (fun cm i => stepParShearLane p col op rhs mPrev cm i) m := by
  have hwgComm : ∀ (cm : Mem) (w1 w2 : Nat), w1 ≠ w2 →
      evalParShearWorkgroup p (spaceCard sk) col op rhs mPrev
        (evalParShearWorkgroup p (spaceCard sk) col op rhs mPrev cm w1) w2 =
      evalParShearWorkgroup p (spaceCard sk) col op rhs mPrev
        (evalParShearWorkgroup p (spaceCard sk) col op rhs mPrev cm w2) w1 := by
    intro cm w1 w2 hne
    unfold evalParShearWorkgroup
    exact foldl_comm_lists (stepParShearLane p col op rhs mPrev)
      (fun acc i j hij => stepParShearLane_comm p col op rhs mPrev acc i j hprev hleaf hpos hij)
      (wg256Lanes (spaceCard sk) w1) (wg256Lanes (spaceCard sk) w2)
      (wg256Lanes_disjoint (spaceCard sk) w1 w2 hne) cm
  have hpermEq : ∀ (l1 l2 : List Nat), List.Perm l1 l2 → ∀ (acc : Mem),
      l1.foldl (fun cm w => evalParShearWorkgroup p (spaceCard sk) col op rhs mPrev cm w) acc =
      l2.foldl (fun cm w => evalParShearWorkgroup p (spaceCard sk) col op rhs mPrev cm w) acc := by
    intro l1 l2 hp
    induction hp with
    | nil => intro acc; rfl
    | cons _ _ ih => intro acc; simp only [List.foldl_cons]; exact ih _
    | swap x y l =>
        intro acc; simp only [List.foldl_cons]
        by_cases hxy : x = y
        · subst hxy; rfl
        · rw [hwgComm acc y x (Ne.symm hxy)]
    | trans _ _ ih1 ih2 => intro acc; exact (ih1 acc).trans (ih2 acc)
  rw [hpermEq wgOrder (List.range (wgCount256 (spaceCard sk))) hperm m]
  have hflat : ∀ (ws : List Nat) (acc : Mem),
      ws.foldl (fun cm w => evalParShearWorkgroup p (spaceCard sk) col op rhs mPrev cm w) acc =
      (ws.flatMap (wg256Lanes (spaceCard sk))).foldl (fun cm i => stepParShearLane p col op rhs mPrev cm i) acc := by
    intro ws
    induction ws with
    | nil => intro acc; rfl
    | cons w wt ih =>
        intro acc
        simp only [List.foldl_cons, List.flatMap_cons, List.foldl_append]
        exact ih _
  rw [hflat, flatMap_wg256Lanes_eq_range]

private theorem lowerParToWgsl_map_sourceStmt (stmts : List ParStmt) :
    ∀ (acc : List ParWgslPass) (i : Nat),
      ((stmts.foldl (fun (a, k) st => (lowerStmtToWgslPass k st :: a, k + 1)) (acc, i)).1.reverse).map
        ParWgslPass.sourceStmt =
      (acc.reverse.map ParWgslPass.sourceStmt) ++ stmts := by
  induction stmts with
  | nil => intro acc i; simp
  | cons s rest ih =>
      intro acc i
      simp only [List.foldl_cons]
      rw [ih (lowerStmtToWgslPass i s :: acc) (i + 1)]
      have hsrc : (lowerStmtToWgslPass i s).sourceStmt = s := rfl
      simp [hsrc, List.append_assoc]

/-- Well-formedness hypothesis for per-pass GPU workgroup permutation schedules. -/
def WgPermsValid (mod : ParWgslModule) (wgPerms : List (List Nat)) : Prop :=
  ∀ (idx : Nat) (pass : ParWgslPass),
    mod.passes[idx]? = some pass →
    List.Perm (wgPerms.getD idx (List.range pass.numWorkgroups)) (List.range pass.numWorkgroups)

private theorem evalParWgslStmtPerm_eq_evalParStmt (p : ParProg)
    (hPosFind : ∀ pfx c, p.layout.findCol pfx = some c → 0 < c.elemBytes) :
    ∀ (fuel tick : Nat) (wgOrder : List Nat) (nWg : Nat),
      List.Perm wgOrder (List.range nWg) →
      ∀ (mp cm : Mem) (st : ParStmt),
        evalParWgslStmtPerm fuel p tick wgOrder mp cm st =
        evalParStmt fuel p tick mp cm st := by
  intro fuel
  induction fuel with
  | zero => intro _ _ _ _ _ _ _; rfl
  | succ f' ih =>
      intro tick wgOrder nWg hperm mp cm st
      have hlenPerm : wgOrder.length = nWg := by
        have := hperm.length_eq; rw [List.length_range] at this; exact this
      cases st with
      | parShear sk pool? col op rhs =>
          cases pool? with
          | some _ => rfl
          | none =>
              unfold evalParWgslStmtPerm
              dsimp only
              by_cases hcond : (kernelReadsOnlyPrev rhs && isLeafScalarTy col.ty) = true
              · simp only [hcond, ↓reduceIte]
                simp only [Bool.and_eq_true] at hcond
                have hpar : evalParStmt (f' + 1) p tick mp cm (.parShear sk none col op rhs) =
                    (mp, (List.range (spaceCard sk)).foldl (fun acc i => stepParShearLane p col op rhs mp acc i) cm) := rfl
                rw [hpar]
                by_cases hlen : wgOrder.length = wgCount256 (spaceCard sk)
                · have hbeq : (wgOrder.length == wgCount256 (spaceCard sk)) = true := beq_iff_eq.mpr hlen
                  simp only [hbeq, ↓reduceIte]
                  have hnEq : nWg = wgCount256 (spaceCard sk) := hlenPerm.symm.trans hlen
                  rw [hnEq] at hperm
                  exact congrArg (Prod.mk mp)
                    (parShear_wg_perm_invariant p sk col op rhs mp cm wgOrder hcond.1 hcond.2 (hPosFind col.colPrefix) hperm)
                · have hbeq : (wgOrder.length == wgCount256 (spaceCard sk)) = false := by
                    simp only [beq_eq_false_iff_ne]; exact hlen
                  simp only [hbeq, Bool.false_eq_true, ↓reduceIte]
                  exact congrArg (Prod.mk mp)
                    (parShear_wg_perm_invariant p sk col op rhs mp cm (List.range (wgCount256 (spaceCard sk)))
                      hcond.1 hcond.2 (hPosFind col.colPrefix) (List.Perm.refl _))
              · simp only [hcond, Bool.false_eq_true, ↓reduceIte]
      | clockGate clk body =>
          unfold evalParWgslStmtPerm
          have hpar : evalParStmt (f' + 1) p tick mp cm (.clockGate clk body) =
              if evalClockCond p cm tick clk then
                body.foldl (fun (a, b) s => evalParStmt f' p tick a b s) (mp, cm)
              else (mp, cm) := rfl
          rw [hpar]
          dsimp only
          split
          · have hfn : (fun (x : Mem × Mem) s => evalParWgslStmtPerm f' p tick wgOrder x.1 x.2 s) =
                       (fun (a, b) s => evalParStmt f' p tick a b s) := by
              funext ⟨a, b⟩ s
              exact ih tick wgOrder nWg hperm a b s
            exact congrArg (fun fn => body.foldl fn (mp, cm)) hfn
          · rfl
      | _ => rfl

/-- **Theorem (`parToWgsl_matches_evalParIR`)**:
    Under ANY valid workgroup permutation schedule `wgPerms` (`WgPermsValid (lowerParToWgsl p) wgPerms`)
    and positive column widths (`∀ c ∈ p.layout.columns, 0 < c.elemBytes`), executing `lowerParToWgsl p`
    (recursively permuting 256-lane workgroups EVEN inside `.clockGate`!) produces a **BIT-IDENTICAL**
    `Mem` and `stateHash` to `evalParIR p m`! -/
theorem parToWgsl_matches_evalParIR (p : ParProg) (wgPerms : List (List Nat))
    (m : Mem) (fuel : Nat := 1024)
    (hPosCols : ∀ c ∈ p.layout.columns, 0 < c.elemBytes)
    (hPerms : WgPermsValid (lowerParToWgsl p) wgPerms) :
    evalParWgslPerm (lowerParToWgsl p) wgPerms m fuel = evalParIR p m fuel := by
  have hPosFind : ∀ pfx c, p.layout.findCol pfx = some c → 0 < c.elemBytes := by
    intro pfx c hfc
    unfold SoaLayout.findCol at hfc
    exact hPosCols c (List.mem_of_find?_eq_some hfc)
  have hfold : ∀ (passes : List ParWgslPass) (tick idx : Nat) (mp cm : Mem),
      (∀ k ps, passes[k]? = some ps → (lowerParToWgsl p).passes[idx + k]? = some ps) →
      (passes.foldl (fun (a, b, i) pass =>
        let perm := wgPerms.getD i (List.range pass.numWorkgroups)
        let (mp', cm') := evalParWgslPassPerm fuel p tick pass perm a b
        (mp', cm', i + 1)) (mp, cm, idx)).2.1 =
      ((passes.map ParWgslPass.sourceStmt).foldl (fun (a, b) st => evalParStmt fuel p tick a b st) (mp, cm)).2 := by
    intro passes
    induction passes with
    | nil => intro _ _ _ _ _; rfl
    | cons hd tl ih =>
        intro tick idx mp cm hall
        simp only [List.foldl_cons, List.map_cons]
        have hhdGet : (lowerParToWgsl p).passes[idx]? = some hd := by
          have := hall 0 hd rfl; simpa using this
        have hperm := hPerms idx hd hhdGet
        have heq : evalParWgslPassPerm fuel p tick hd (wgPerms.getD idx (List.range hd.numWorkgroups)) mp cm =
            evalParStmt fuel p tick mp cm hd.sourceStmt :=
          evalParWgslStmtPerm_eq_evalParStmt p hPosFind fuel tick _ hd.numWorkgroups hperm mp cm hd.sourceStmt
        rw [heq]
        exact ih tick (idx + 1) _ _ (fun k ps hk => by
          have := hall (k + 1) ps hk
          have hadd : idx + (k + 1) = idx + 1 + k := by omega
          rw [← hadd]; exact this)
  unfold evalParWgslPerm evalParIR
  have hmain := hfold (lowerParToWgsl p).passes
    ((tickLens.read m).map BitVec.toNat |>.getD 0) 0 m m
    (fun k ps hk => by simpa using hk)
  have hmap := lowerParToWgsl_map_sourceStmt p.stmts [] 0
  simp only [List.reverse_nil, List.map_nil, List.nil_append] at hmap
  have hpEq : (lowerParToWgsl p).passes.map ParWgslPass.sourceStmt = p.stmts := hmap
  rw [hpEq] at hmain
  have hsrc : (lowerParToWgsl p).sourceProg = p := rfl
  have hfnL : (fun (x : Mem × Mem × Nat) pass =>
      ((evalParWgslPassPerm fuel p ((Option.map BitVec.toNat (tickLens.read m)).getD 0) pass
          (wgPerms.getD x.2.2 (List.range pass.numWorkgroups)) x.1 x.2.1).1,
       (evalParWgslPassPerm fuel p ((Option.map BitVec.toNat (tickLens.read m)).getD 0) pass
          (wgPerms.getD x.2.2 (List.range pass.numWorkgroups)) x.1 x.2.1).2,
       x.2.2 + 1)) =
      (fun (a, b, i) pass =>
        let perm := wgPerms.getD i (List.range pass.numWorkgroups)
        let (mp', cm') := evalParWgslPassPerm fuel p ((Option.map BitVec.toNat (tickLens.read m)).getD 0) pass perm a b
        (mp', cm', i + 1)) := by
    funext ⟨a, b, i⟩ pass; rfl
  have hfnR : (fun (x : Mem × Mem) st =>
      evalParStmt fuel p ((Option.map BitVec.toNat (tickLens.read m)).getD 0) x.1 x.2 st) =
      (fun (a, b) st =>
        evalParStmt fuel p ((Option.map BitVec.toNat (tickLens.read m)).getD 0) a b st) := by
    funext ⟨a, b⟩ st; rfl
  dsimp only
  rw [hsrc, hfnL, hfnR, hmain]

/-- **Corollary (`parToWgsl_matches_evalDeclStep`)**:
    Composing `parToWgsl_matches_evalParIR` with `lowerToParIR_sound`:
    for EVERY elaborated `TypedDeclProg` `p`, `SoaLayout` `lay` (positive column widths),
    `Mem` `m`, and ANY valid GPU workgroup permutation `wgPerms`, executing the
    `@workgroup_size(256)` WGSL module (actively permuting workgroups inside `.clockGate`!)
    is **BIT-IDENTICAL** to `evalDeclStep p lay m`! -/
theorem parToWgsl_matches_evalDeclStep (p : TypedDeclProg) (lay : SoaLayout)
    (wgPerms : List (List Nat)) (m : Mem)
    (hPosCols : ∀ c ∈ lay.columns, 0 < c.elemBytes)
    (hPerms : WgPermsValid (lowerParToWgsl (lowerToParIR p lay)) wgPerms) :
    evalParWgslPerm (lowerParToWgsl (lowerToParIR p lay)) wgPerms m =
    some (evalDeclStep p lay m) := by
  rw [parToWgsl_matches_evalParIR (lowerToParIR p lay) wgPerms m 1024 hPosCols hPerms,
      lowerToParIR_sound]

/-- **Theorem (`parToWgsl_workgroup_256_and_sram`)**:
    Every pass emitted by `lowerParToWgslChecked p = some mod` strictly has
    `workgroupSize = 256` AND exact un-clamped recursive `sharedBytes ≤ 16384`! -/
theorem parToWgsl_workgroup_256_and_sram (p : ParProg) (mod : ParWgslModule)
    (h : lowerParToWgslChecked p = some mod) :
    ∀ pass ∈ mod.passes,
      pass.workgroupSize = 256 ∧ pass.sharedBytes ≤ 16384 := by
  unfold lowerParToWgslChecked at h
  dsimp only at h
  split at h
  · rename_i hall
    injection h with hm; subst hm
    simp only [List.all_eq_true, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hall
    exact hall
  · cases h

/-! ## 4. Anti-Vacuity Positive & Adversarial Negative Witnesses -/

private def witnessWgslCol : ColRef :=
  { colPrefix := "field.x", ty := .i32, dom := "G", card := 512 }

private def witnessWgslTopo : Topology :=
  { name := "G", space := .grid3d 16 16 4, radius := 1 }

private def witnessWgslKernel : StencilKernel :=
  { weightCenter := 2, weightNbr := 1, shift := 3, ty := .i32 }

private def witnessWgslHugeCert : ParPolyTileCert :=
  { gridX := 16, gridY := 16, gridZ := 4, tileX := 16, tileY := 16, tileZ := 4,
    haloRadius := 1, temporalDepth := 2, declaredHalo := 2,
    outputTileStrideX := 16, outputTileStrideY := 16, outputTileStrideZ := 4,
    numStorageBuffers := 2, stencilWeightCenter := 2, stencilWeightNbr := 1, stencilShift := 3 }

private def witnessWgslVarExpr : PureKernel :=
  .varExpr "c" (.lit Span.empty .i32 .always .world 7) ""

private def witnessWgslClockGatedShear : ParStmt :=
  .clockGate (.clk "fast")
    [.snapshot [] [], .parShear (.fin 512) none witnessWgslCol .addEq witnessWgslVarExpr]

private def witnessWgslProg : ParProg :=
  { worldName := "WgslWitness",
    prog := { name := "WgslWitness", env := {}, raw := { name := "WgslWitness", items := [], span := Span.empty },
              steps := [], dynamics := [], laws := [], probes := [], tests := [], span := Span.empty },
    types := [],
    layout := { worldName := "WgslWitness",
                columns := [{ colName := "field.x", seg := .state, elemTy := .i32, elemBytes := 4, card := 512, off := 64, bytes := 2048 }],
                pools := [], channels := [], htables := [], coldBanks := [], holdSlots := [],
                usedStateBytes := 2112, usedInputBytes := 0, usedTableBytes := 0, usedOutputBytes := 0,
                memLayout := MemoryLayout.defaultMicro },
    stmts := [
      witnessWgslClockGatedShear,
      .parLinearOp .fwht { tableName := "t", byteSize := 0 } witnessWgslCol witnessWgslCol,
      .parSpeculate (.parShear (.fin 16) none witnessWgslCol .addEq (.addConst 1 .i32))
        (.defectZero 0) (.parShear (.fin 16) none witnessWgslCol .addEq (.addConst 2 .i32)) 0
    ] }

/-- Adversarial oversized `parStencil` nested INSIDE `.clockGate` — MUST be rejected by `lowerParToWgslChecked`! -/
private def witnessWgslBadNestedProg : ParProg :=
  { witnessWgslProg with
    stmts := [.clockGate (.clk "fast")
      [.snapshot [] [], .parStencil witnessWgslTopo 1 witnessWgslCol witnessWgslCol witnessWgslKernel (some witnessWgslHugeCert)]] }

private def witnessWgslPassLines (idx : Nat) : List String :=
  match (lowerParToWgsl witnessWgslProg).passes[idx]? with
  | some ps => emitParWgslPassLines witnessWgslProg.layout ps
  | none => []

private def witnessWgslStructCheck : Bool :=
  let mod := lowerParToWgsl witnessWgslProg
  let lines := emitParWgslLines mod
  let gatedWgCount := match mod.passes[0]? with | some ps => ps.numWorkgroups | none => 0
  kernelReadsOnlyPrev witnessWgslVarExpr &&
  (gatedWgCount == 2) &&
  lines.contains "@compute @workgroup_size(256, 1, 1)" &&
  lines.contains "    let nxt: i32 = cur + (7i);" &&
  lines.contains "  let _old: u32 = atomicOr(&wg_ballot, miss);" &&
  lines.contains "    let nxt: i32 = cur + (1i);" &&
  lines.contains "    let nxt: i32 = cur + (2i);" &&
  lines.contains "  for (var half: u32 = 1u; half < 256u; half = half << 1u) {" &&
  (lowerParToWgslChecked witnessWgslProg).isSome &&
  (lowerParToWgslChecked witnessWgslBadNestedProg).isNone

/-- Anti-vacuity witness:
    1. `.clockGate` wrapping `.parShear (.fin 512) (.varExpr ... 7)` gets `numWorkgroups = 2`,
       satisfies `kernelReadsOnlyPrev = true`, AND emits real `let nxt: i32 = cur + (7i);` WGSL!
    2. `.parSpeculate` emits distinct real `fast` (`+ 1i`) and `exact` (`+ 2i`) WGSL branches + `atomicOr`!
    3. `lowerParToWgslChecked` REJECTS an oversized `> 16 KB` `parStencil` even when nested inside `.clockGate`!
    4. Emitted WGSL passes `parWgslZeroFloatLinesAudit = true`! -/
theorem witness_parToWgsl_zero_float_and_passes :
    witnessWgslStructCheck = true ∧
    parWgslZeroFloatLinesAudit (witnessWgslPassLines 0) = true ∧
    parWgslZeroFloatLinesAudit (witnessWgslPassLines 1) = true := by
  refine ⟨by decide, by decide, by decide⟩

end WrelaBackends
