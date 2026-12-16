/- Lower a checked Wrela film entry as a normal scalar word program.
   There is no scene description, material rule or light model here.
   The only backend-specific parts are the source registers (uniforms
   vs fixed arguments) and the caller's channel transport. -/
import WrelaIR.AuthoredFilm
import WrelaIR.WordSharing
import WrelaIR.WordOpt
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
  let some opt := WordOpt.checked source.ops [r, g, b] |
    unsupported st.span "Unverified film register substitution"
  let [red, green, blue] := opt.roots | unsupported st.span "Missing RGB registers"
  let result := {source with
    interned := [], nextFresh := some opt.ops.size, suffixRev := opt.ops.toList.reverse,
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

/-- Lower an authored film for the shader entry once so callers can inspect
    the register count and emit WGSL without re-lowering the film body. -/
def lowerFilm (p : ParProg) (st : TypedStepDecl) : Except Diag ((Nat × Nat × Nat) × Graph) :=
  let build : Build (Nat × Nat × Nat) := do
    let regs ← (List.range 11).mapM fun d => emit (.axis d)
    lower p st regs
  build.run {}

private def wgslBinFast (op : WordBin) (s : Bool) (a b : WgslExpr) : WgslExpr :=
  match op, b with
  | .udiv, .litU32 d =>
    if d > 0 then .binop .udiv a (.litU32 d) else WordCode.wgslBin op s a b
  | _, _ => WordCode.wgslBin op s a b

/-- Direct string emitter matching `WgslCodec` syntax without allocating an
    intermediate flat list of hundreds of thousands of token strings. -/
private def appendExpr (acc : String) : WgslExpr → String
  | .litU32 n => acc ++ u32LitStr n
  | .litI32 z => acc ++ intToI32LitStr z
  | .var nm => acc ++ nm
  | .builtin b => acc ++ wgslBuiltinTok b
  | .index arr idx => appendExpr (acc ++ arr ++ "[") idx ++ "]"
  | .unop op e => appendExpr (acc ++ wgslUnOpTok op ++ "(") e ++ ")"
  | .binop op a b =>
    let acc := appendExpr (acc ++ "(") a ++ wgslBinOpTok op
    appendExpr acc b ++ ")"
  | .select f t c =>
    let acc := appendExpr (acc ++ "select(") f ++ ","
    let acc := appendExpr acc t ++ ","
    appendExpr acc c ++ ")"
  | .atomicLoad nm => acc ++ "atomicLoad(&" ++ nm ++ ")"
  | .vec4Make a b c d =>
    let acc := appendExpr (acc ++ "vec4<u32>(") a ++ ","
    let acc := appendExpr acc b ++ ","
    let acc := appendExpr acc c ++ ","
    appendExpr acc d ++ ")"

private def appendStmts : Nat → String → List WgslStmt → String
  | 0, acc, _ => acc
  | _, acc, [] => acc
  | fuel + 1, acc, s :: rest =>
    let acc := match s with
      | .letBind nm ty v =>
        appendExpr (acc ++ "let " ++ nm ++ ":" ++ wgslTyTok ty ++ "=") v ++ ";\n"
      | .varBind nm ty v =>
        appendExpr (acc ++ "var " ++ nm ++ ":" ++ wgslTyTok ty ++ "=") v ++ ";\n"
      | .assignVar nm v =>
        appendExpr (acc ++ nm ++ "=") v ++ ";\n"
      | .assignIndex arr idx v =>
        let acc := appendExpr (acc ++ arr ++ "[") idx ++ "]="
        appendExpr acc v ++ ";\n"
      | .atomicAdd nm v =>
        appendExpr (acc ++ "atomicAdd(&" ++ nm ++ ",") v ++ ");\n"
      | .atomicOr nm v =>
        appendExpr (acc ++ "atomicOr(&" ++ nm ++ ",") v ++ ");\n"
      | .workgroupBarrier => acc ++ "workgroupBarrier();\n"
      | .ifStmt c t e =>
        let acc := appendExpr (acc ++ "if(") c ++ "){\n"
        let acc := appendStmts fuel acc t
        if e.isEmpty then acc ++ "}\n"
        else appendStmts fuel (acc ++ "}else{\n") e ++ "}\n"
      | .forRange nm sE eE body =>
        let acc := appendExpr (acc ++ "for(var " ++ nm ++ ":u32=") sE ++ ";" ++ nm ++ "<"
        let acc := appendExpr acc eE ++ ";" ++ nm ++ "=" ++ nm ++ "+1u){\n"
        appendStmts fuel acc body ++ "}\n"
      | .block ss => appendStmts fuel (acc ++ "{\n") ss ++ "}\n"
    appendStmts (fuel + 1) acc rest

/-- Build inlineable single-use pure WGSL expressions within the same
    straight-line block (capped at AST depth 6), eliminating literal, axis,
    and single-use `let` bindings without ever moving work across loops. -/
private def inlinePlan (ops : Array WordOp) (r g b : Nat) :
    Array (Option WgslExpr) := Id.run do
  let n := ops.size
  let mut uses : Array Nat := Array.replicate n 0
  let mut defBlock : Array Nat := Array.replicate n 0
  let mut userBlock : Array Nat := Array.replicate n 0
  let mut curBlock := 0
  let mut nextBlock := 1
  let mut bstack : List Nat := []
  let addUse := fun (u : Array Nat) (ub : Array Nat) (k : Nat) (blk : Nat) (w : Nat) =>
    if k < n then (u.set! k (u[k]! + w), ub.set! k blk) else (u, ub)
  for i in [:n] do
    let some op := ops[i]? | continue
    match op with
    | .carry init _ _ =>
      defBlock := defBlock.set! i curBlock
      let (u', ub') := addUse uses userBlock init curBlock 1
      uses := u'; userBlock := ub'
      bstack := curBlock :: bstack
      curBlock := nextBlock
      nextBlock := nextBlock + 1
    | .ordinal =>
      defBlock := defBlock.set! i curBlock
    | .finish acc next =>
      let (u', ub') := addUse uses userBlock acc curBlock 1
      let (u', ub') := addUse u' ub' next curBlock 1
      uses := u'; userBlock := ub'
      let _ := bstack
      bstack := bstack.drop 1
      curBlock := nextBlock
      nextBlock := nextBlock + 1
      defBlock := defBlock.set! i curBlock
    | .binary .udiv _ a b =>
      defBlock := defBlock.set! i curBlock
      let (u', ub') := addUse uses userBlock a curBlock 1
      -- Guarded division may emit `b` twice when `b` is not a nonzero literal.
      let (u', ub') := addUse u' ub' b curBlock 2
      uses := u'; userBlock := ub'
    | _ =>
      defBlock := defBlock.set! i curBlock
      for k in WordRegion.operands op do
        let (u', ub') := addUse uses userBlock k curBlock 1
        uses := u'; userBlock := ub'
  for k in [r, g, b] do
    let (u', ub') := addUse uses userBlock k curBlock 1
    uses := u'; userBlock := ub'
  let mut exprs : Array (Option WgslExpr) := Array.replicate n none
  let mut depths : Array Nat := Array.replicate n 0
  let refExpr (es : Array (Option WgslExpr)) (ds : Array Nat) (k : Nat) : WgslExpr × Nat :=
    if k < n then
      match es[k]! with
      | some e => (e, ds[k]!)
      | none => (WordCode.reg k, 0)
    else (WordCode.reg k, 0)
  for i in [:n] do
    let some op := ops[i]? | continue
    match op with
    | .literal v =>
      exprs := exprs.set! i (some (.litU32 (v % 4294967296)))
      depths := depths.set! i 0
    | .axis d =>
      exprs := exprs.set! i (some (.var s!"a{d}"))
      depths := depths.set! i 0
    | .binary bin s a b =>
      if uses[i]! == 1 && userBlock[i]! == defBlock[i]! then
        let (ea, da) := refExpr exprs depths a
        let (eb, db) := refExpr exprs depths b
        let d := max da db + 1
        if d ≤ 6 then
          exprs := exprs.set! i (some (wgslBinFast bin s ea eb))
          depths := depths.set! i d
    | .choose c yes no =>
      if uses[i]! == 1 && userBlock[i]! == defBlock[i]! then
        let (ec, dc) := refExpr exprs depths c
        let (ey, dy) := refExpr exprs depths yes
        let (en, dn) := refExpr exprs depths no
        let d := max dc (max dy dn) + 1
        if d ≤ 6 then
          exprs := exprs.set! i (some (.select en ey (.binop .ne ec (.litU32 0))))
          depths := depths.set! i d
    | .gather off idx =>
      if uses[i]! == 1 && userBlock[i]! == defBlock[i]! then
        let (eidx, didx) := refExpr exprs depths idx
        let d := didx + 1
        if d ≤ 6 then
          exprs := exprs.set! i (some (WordCode.stateWord off eidx))
          depths := depths.set! i d
    | _ => pure ()
  return exprs

def shaderFrom (st : TypedStepDecl) (t : ObserveTarget) (rows : Option Nat)
    (r g b : Nat) (graph : Graph) : Option String := do
  let args := inputs t rows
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
  let opsArr := ops.toArray
  let inlined := inlinePlan opsArr r g b
  let exprOf (k : Nat) : WgslExpr :=
    if h : k < inlined.size then (inlined[k]'h).getD (WordCode.reg k) else WordCode.reg k
  let statements ← WordCode.structured ops
    (fun op i =>
      if h : i < inlined.size then
        if (inlined[i]'h).isSome then []
        else
          let rhs := match op with
            | .axis d => WgslExpr.var s!"a{d}"
            | .literal v => .litU32 (v % 4294967296)
            | .gather off idx => WordCode.stateWord off (exprOf idx)
            | .binary bin s a b => wgslBinFast bin s (exprOf a) (exprOf b)
            | .choose c yes no => .select (exprOf no) (exprOf yes) (.binop .ne (exprOf c) (.litU32 0))
            | _ => WordCode.wgslOp WordCode.stateWord op
          [WgslStmt.letBind s!"r{i}" .u32 rhs]
      else [WordCode.bindShader WordCode.stateWord op i])
    (fun init n stop j next result body =>
      let inner := body ++ [WgslStmt.assignVar s!"r{j}" (exprOf next)]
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
      [WgslStmt.varBind s!"r{j}" .u32 (exprOf init), execute,
       .letBind s!"r{result}" .u32 (WordCode.reg j)])
  guard (wfWgslStmtListFuel 256 statements)
  let params := (List.range args.length).map fun i => s!"a{i}:u32"
  let call := args.map fun arg => appendExpr "" arg
  let bodyStr := appendStmts 256 "" statements
  let channels := [r,g,b].map fun i =>
    appendExpr "" (.unop .castI32 (exprOf i))
  let bindings := if st.snapshot then
    String.intercalate " " (emitStorageBindingToks
      {group := 0,binding := 2,name := "seg_state",elemTy := .u32,access := .read}) ++ "\n"
    else ""
  return bindings ++ "fn film(" ++ String.intercalate "," params ++ ")->vec3i {\n" ++
    bodyStr ++ "return vec3i(" ++ String.intercalate "," channels ++ ");\n}\n" ++
    "fn shade(x:i32,row:i32)->vec3i { return film(" ++ String.intercalate "," call ++ "); }\n"

def shader (p : ParProg) (st : TypedStepDecl) (t : ObserveTarget) (rows : Option Nat) :
    Option String := do
  let .ok ((r,g,b),graph) := lowerFilm p st | none
  shaderFrom st t rows r g b graph

end WrelaBackends.FilmCode
