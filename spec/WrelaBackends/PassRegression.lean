/- Retain the Phase 36 source-line regression for three syntax examples.
   These private examples produce no deployable module. Execution uses
   DirectWgsl and WordRegion. -/
import WrelaBackends.DirectWgsl

namespace WrelaBackends
open WrelaCore WrelaLang WrelaIR

private def shearOpWgsl (op : ShearOp) : String :=
  match op with
  | .addEq => "+"
  | .xorEq => "^"

private def exampleLines (lay : SoaLayout) : Nat → ParStmt → Option (List String)
  | 0, _ => none
  | _+1, .parShear sk none target op rhs => do
          let card := spaceCard sk
          let wOff := (← lay.findCol target.colPrefix).off / 4
          let rhsExpr := toString (← constRhsKernel? rhs) ++ "i"
          return ["  let idx: u32 = gid.x;",
           "  if (idx < " ++ toString card ++ "u) {",
           "    let cur: i32 = bitcast<i32>(seg_state[" ++ toString wOff ++ "u + idx]);",
           "    let nxt: i32 = cur " ++ shearOpWgsl op ++ " (" ++ rhsExpr ++ ");",
           "    seg_state[" ++ toString wOff ++ "u + idx] = bitcast<u32>(nxt);",
           "  }"]
  | _+1, .parLinearOp .fwht _ src dst => do
          let sOff := (← lay.findCol src.colPrefix).off / 4
          let dOff := (← lay.findCol dst.colPrefix).off / 4
          return ["  let lx: u32 = lid.x;",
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
  | f+1, .parSpeculate fast (.defectZero syn) exact eps => do
          let synExpr := toString syn ++ "i"
          let fastLines ← exampleLines lay f fast
          let exactLines ← exampleLines lay f exact
          return ["  let syn_val: i32 = " ++ synExpr ++ ";",
           "  let abs_syn: u32 = u32(select(-syn_val, syn_val, syn_val >= 0i));",
           "  let miss: u32 = select(0u, 1u, abs_syn > " ++ toString eps ++ "u);",
           "  let _old: u32 = atomicOr(&wg_ballot, miss);",
           "  workgroupBarrier();",
           "  let fast_ok: bool = (atomicLoad(&wg_ballot) == 0u);",
           "  if (fast_ok) {"] ++ fastLines ++ ["  } else {"] ++ exactLines ++ ["  }"]
  | f+1, .clockGate _ body => do
          let stmts := body.filter (fun | .snapshot [] [] => false | _ => true)
          guard (!stmts.isEmpty)
          return (← stmts.mapM (exampleLines lay f)).flatten
  | _, _ => none

private def emitParWgslPassLines (lay : SoaLayout) (pass : ParWgslPass) : Option (List String) := do
  let hdr := [
    "@compute @workgroup_size(" ++ toString pass.workgroupSize ++ ", 1, 1)",
    "fn " ++ pass.entryName ++ "(",
    "  @builtin(global_invocation_id) gid: vec3<u32>,",
    "  @builtin(local_invocation_id) lid: vec3<u32>) {"
  ]
  return hdr ++ (← exampleLines lay 8 pass.sourceStmt) ++ ["}"]

/-- Pure single-pass char scan for forbidden floating-point tokens (`f32`, `f16`, `f64`, `float`). -/
private def charsHasFloatToken : List Char → Bool
  | [] => false
  | 'f' :: '3' :: '2' :: _ => true
  | 'f' :: '1' :: '6' :: _ => true
  | 'f' :: '6' :: '4' :: _ => true
  | 'f' :: 'l' :: 'o' :: 'a' :: 't' :: _ => true
  | _ :: tl => charsHasFloatToken tl

/-- Deterministic zero-float audit over emitted WGSL lines: rejects any `f32`, `f16`, `f64`, or `float`. -/
private def parWgslZeroFloatLinesAudit (lines : List String) : Bool :=
  lines.all (fun ln => !charsHasFloatToken ln.toList)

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
    types := [], refreshHolds := false,
    layout := { worldName := "WgslWitness",
                columns := [{ colName := "field.x", seg := .state, elemTy := .i32, elemBytes := 4, card := 512, off := 64, bytes := 2048 }],
                pools := [], channels := [], htables := [], coldBanks := [], holdSlots := [],
                usedStateBytes := 2112, usedInputBytes := 0, usedTableBytes := 0, usedOutputBytes := 0,
                memLayout := {MemoryLayout.defaultMicro with stateBytes := 2112} },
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
  | some ps => (emitParWgslPassLines witnessWgslProg.layout ps).getD []
  | none => []

private def witnessWgslStructCheck : Bool :=
  let mod := lowerParToWgsl witnessWgslProg
  let lines := ((mod.passes.mapM (emitParWgslPassLines mod.sourceProg.layout)).getD []).flatten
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

private def nest (s : ParStmt) : Nat → ParStmt
  | 0 => s
  | n+1 => .clockGate .always [nest s n]

private def nestedOversize : ParProg :=
  { witnessWgslProg with stmts := [nest (.clockGate .always witnessWgslBadNestedProg.stmts) 32] }

private def denied (p : ParProg) (reason : String) : Bool :=
  match Direct.check p with
  | .error d => d.code == "E9112" && d.message == reason
  | .ok _ => false

private def single (k : PureKernel) : ParProg :=
  {witnessWgslProg with stmts := [nest (.parShear (.fin 512) none witnessWgslCol .addEq k) 2]}

theorem witness_direct_denies_holes :
    (lowerParToWgslChecked nestedOversize).isNone = true ∧
    (Direct.check (single witnessWgslVarExpr)).toOption.isSome = true ∧
    denied (single (.varExpr "i" (.var Span.empty .i32 .always .world "free"))) "Expected literal or same-lane column in direct WGSL for field.x" = true ∧
    denied (single (.addCol "field.unbound" .i32)) "Missing WGSL column field.unbound" = true ∧
    denied (single (.reluClamp "field.x" 1 9 .i32)) "Expected literal or same-lane column in direct WGSL for field.x" = true ∧
    denied {witnessWgslProg with stmts := [nest (.snapshot [] []) 3]} "Empty direct WGSL pass" = true ∧
    denied {witnessWgslProg with stmts := [nest (.parShear (.fin 512) none witnessWgslCol
      .addEq witnessWgslVarExpr) 8]} "Exceeded nesting limit in direct WGSL" = true := by decide

end WrelaBackends
