/- Lower a checked Wrela film entry as a normal scalar word program.
   There is no scene description, material rule or light model here.
   The only backend-specific parts are the source registers (uniforms
   vs fixed arguments) and the caller's channel transport. -/
import WrelaIR.AuthoredFilm
import WrelaIR.WordSharing
import WrelaBackends.WordRegion

namespace WrelaBackends.FilmCode
open WrelaIR WrelaLang WrelaCore WrelaIR.WordRegion

-- A film is allowed to gather aligned i32 words only from dense,
-- explicitly public fields. Check what actually survived inlining,
-- including every gather inside a helper and every loop body.
private def publicColumn (p : ParProg) (off : Nat) : Bool :=
  p.prog.raw.items.any fun
    | .fieldDecl f =>
      f.blanket == .world && f.ty == .i32 && (p.prog.env.findPool f.indexSet).isNone &&
      (p.layout.findCol ("field." ++ f.name)).any fun col =>
        col.seg == .state && col.elemTy == .i32 && col.elemBytes == 4 && col.elemMult == 1 &&
        off == col.off && off ≥ 4 && off % 4 == 0 &&
        col.card > 0 && p.prog.env.domCard? f.indexSet == some col.card &&
        col.bytes == col.card * 4 && off + col.bytes ≤ p.layout.memLayout.stateBytes
    | _ => false

private def checkReads (p : ParProg) (st : TypedStepDecl) (graph : Graph) : Build Unit := do
  unless graph.holds.isEmpty && graph.writes.isEmpty && graph.effect.ports.isEmpty &&
      graph.effect.stores.isEmpty && graph.effect.stream.isNone && graph.effect.guardReg.isNone do
    unsupported st.span "An observation cannot have state or port effects"
  for (off,sp) in graph.sharedReads do
    unless st.snapshot && publicColumn p off do
      unsupported sp "A snapshot requires an explicitly @world dense i32 column"
  unless graph.ops.all (fun
    | .gather off _ => st.snapshot && graph.sharedReads.any (·.1 == off)
    | .port .. | .load .. => false
    | _ => true) && (st.snapshot == !graph.sharedReads.isEmpty) do
    unsupported st.span "Only indexed public snapshot loads are allowed in a film"

def lower (p : ParProg) (st : TypedStepDecl) (args : List Nat) : Build (Nat × Nat × Nat) := do
  unless filmSignature st && args.length == 11 do
    unsupported st.span "Film entry must be (origin, rotor, xy, extent), all i32, returning packed i32"
  let anchors ← (st.params.drop 11).mapM fun (_,ty) => do
    let .idx dom := ty | unsupported st.span "Expected a domain witness"
    unless (p.prog.env.findPool dom).isNone && (p.prog.env.domCard? dom).any
        (fun n => n > 0 && n ≤ 2^31) do
      unsupported st.span "A snapshot requires a nonempty dense index domain"
    literal 0
  let env : Env := {p,dom := "",card := 1,lane := "$film",
                    locals := (st.params.map Prod.fst).zip (args ++ anchors)}
  let pixel ← lowerExpr env 512 st.body
  checkReads p st (← get)
  let byte := fun (i : Nat) => do
    binary .band (← binary .shr pixel (← literal (8*i))) (← literal 255)
  let r ← byte 0
  let g ← byte 1
  let b ← byte 2
  let source ← get
  -- Only the complete public observer can use this pass. No partial
  -- edit, mutable port, cached literal or half-word fixup may survive.
  unless source.blocksRev.isEmpty && source.halves.isEmpty &&
      source.effect.ports.isEmpty && source.effect.stores.isEmpty &&
      source.writes.isEmpty && source.holds.isEmpty do
    unsupported st.span "Expected a read-only word region"
  let some shared := WordSharing.checked source.ops |
    unsupported st.span "Unverified film register substitution"
  let some red := shared.rename[r]? | unsupported st.span "Missing red register"
  let some green := shared.rename[g]? | unsupported st.span "Missing green register"
  let some blue := shared.rename[b]? | unsupported st.span "Missing blue register"
  let result := {source with
    interned := [], nextFresh := some shared.ops.size, suffixRev := shared.ops.toList.reverse,
    literals := [], packets := []}
  checkReads p st result
  set result
  return (red,green,blue)

def wasmSamples (p : ParProg) (st : TypedStepDecl) (pose : Pga16Motor)
    (w h crop pitch : Nat) (sensor : Bool) : Build Unit := do
  let x ← emit .lane
  let y ← binary .add (← emit (.axis 0)) (← literal crop)
  let origin ← ((filmArgs pose w h 0 0).take 7).mapM litI
  let (r,g,b) ← lower p st (origin ++ [x,y,← literal w,← literal h])
  let values ← if sensor then pure [← luma r g b] else pure [r,g,b]
  modify fun graph => {graph with writes := values.zipIdx.map fun (v,i) => (4*pitch*(i+1),v)}

-- Inputs to this function are generated identifiers or signed word
-- literals. No Wrela identifier or source fragment is spliced into WGSL.
private def inputs (t : ObserveTarget) (rows : Option Nat) : List WgslExpr :=
  let a := match rows with
    | some _ => ["position.x","position.y","position.z","rotation.x","rotation.y","rotation.z",
                 "rotation.w"].map (fun s => WgslExpr.unop .bitcastU32 (.var ("camera." ++ s)))
    | none => ((filmArgs t.pose t.width t.height 0 0).take 7).map
        (fun n => WgslExpr.litU32 (n % 4294967296).toNat)
  let crop := (t.height - rows.getD t.height)/2
  a ++ [.unop .castU32 (.var "x"),.binop .add (.unop .castU32 (.var "row")) (.litU32 crop),
        .litU32 t.width,.litU32 t.height]

def shader (p : ParProg) (st : TypedStepDecl) (t : ObserveTarget) (rows : Option Nat) :
    Option String := do
  let args := inputs t rows
  let build : Build (Nat × Nat × Nat) := do
    let regs ← (List.range args.length).mapM fun d => emit (.axis d)
    lower p st regs
  let .ok ((r,g,b),graph) := build.run {} | none
  let ops := graph.ops
  guard (ops.length < 65534 && graph.holds.isEmpty && graph.writes.isEmpty &&
    graph.effect.ports.isEmpty && graph.effect.stores.isEmpty &&
    graph.effect.stream.isNone && graph.effect.guardReg.isNone &&
    ops.all (fun
      | .axis d => d < args.length
      | .gather .. => st.snapshot
      | .literal .. | .carry .. | .ordinal | .finish .. | .binary .. | .choose .. => true
      | _ => false))
  let region : WordRegion := {
    name := st.name, span := st.span, card := 1, period := 1,
    ops,requested := graph.requested,axes := args.length,writes := [(0,r),(4,g),(8,b)]}
  guard region.wellScoped
  let statements ← WordCode.structured ops
    (fun op i => match op with
      | .axis d => [WgslStmt.letBind s!"r{i}" .u32 (.var s!"a{d}")]
      | _ => [WordCode.bindShader WordCode.stateWord op i])
    (fun init n stop j next result body =>
      let inner := body ++ [WgslStmt.assignVar s!"r{j}" (WordCode.reg next)]
      -- Re-evaluate the stop predicate at the loop boundary. Once
      -- the accumulator is negative the previous guarded body was
      -- the identity for every remaining ordinal. In a single-step
      -- region retain an explicit ordinal zero and skip the loop.
      let nonnegative := WgslExpr.binop .lt (WordCode.reg j) (.litU32 2147483648)
      let limit := if stop then WgslExpr.select (.litU32 0) (.litU32 n) nonnegative
        else .litU32 n
      let execute := if n == 1 then
          let once := WgslStmt.letBind s!"r{j+1}" .u32 (.litU32 0) :: inner
          if stop then WgslStmt.ifStmt nonnegative once [] else WgslStmt.block once
        else WgslStmt.forRange s!"r{j+1}" (.litU32 0) limit inner
      [WgslStmt.varBind s!"r{j}" .u32 (WordCode.reg init), execute,
       .letBind s!"r{result}" .u32 (WordCode.reg j)])
  guard (wfWgslStmtListFuel 256 statements)
  let params := (List.range args.length).map fun i => s!"a{i}:u32"
  let call := args.map fun arg => String.intercalate " " (emitExprToks arg)
  let tokens := emitStmtListToksFuel 256 statements
  let channels := [r,g,b].map fun i =>
    String.intercalate " " (emitExprToks (.unop .castI32 (WordCode.reg i)))
  let bindings := if st.snapshot then
    String.intercalate " " (emitStorageBindingToks
      {group := 0,binding := 2,name := "seg_state",elemTy := .u32,access := .read}) ++ "\n"
    else ""
  return bindings ++ "fn film(" ++ String.intercalate "," params ++ ")->vec3i {\n" ++
    String.intercalate " " tokens ++ "\nreturn vec3i(" ++ String.intercalate "," channels ++ ");\n}\n" ++
    "fn shade(x:i32,row:i32)->vec3i { return film(" ++ String.intercalate "," call ++ "); }\n"

end WrelaBackends.FilmCode
