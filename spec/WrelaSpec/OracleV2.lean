import Lean.Data.Json
import WrelaLang.EntryUnit
import WrelaSpec.OracleDecl
import WrelaVerify.ExecutionPlan
import WrelaVerify.MindStability

namespace WrelaSpec

open Lean (Json toJson)

def siteFieldsCli (d : WrelaCore.Diag) : List (String × Json) :=
  match d.site with
  | none => []
  | some s =>
    [("node",toJson s.node),("operation",toJson s.operation),("type",toJson s.typeName),
     ("mode",toJson s.mode),("kernel",toJson s.kernel),("dynamics",toJson s.dynamics),
     ("path",toJson s.path)]

def loweringDetails (d : WrelaCore.Diag) : List (String × Json) :=
  let target := if d.code == "E9111" then "wasm" else if d.code == "E9112" then "wgsl"
    else if d.code == "E9113" then "sram" else "shared"
  [("code",toJson d.code),("target",toJson target),("reason",toJson d.message),
   ("byteStart",toJson d.span.byteStart),("byteEnd",toJson d.span.byteEnd)] ++ siteFieldsCli d

/-- Format a `WrelaCore.Diag` as JSON (`code`, `byteStart`, `byteEnd`, `message`). -/
def diagJsonCli (d : WrelaCore.Diag) : String :=
  (Json.mkObj ([("code",toJson d.code),("byteStart",toJson d.span.byteStart),
    ("byteEnd",toJson d.span.byteEnd),("message",toJson d.message)] ++ siteFieldsCli d)).compress

/-- Format a resolved `WrelaLang.Topology` entry as JSON. -/
def topoEntryJsonCli (entry : String × WrelaLang.Topology) : String :=
  "{\"name\":\"" ++ escapeJson entry.1 ++
  "\",\"card\":" ++ toString entry.2.space.card ++
  ",\"wf\":" ++ (if entry.2.space.wf then "true" else "false") ++ "}"

/-- Parse all repeatable `--dep KEY=PATH` pairs from CLI arguments. -/
def collectDepFlags : List String → List (String × String)
  | [] => []
  | "--dep" :: spec :: rest =>
      match spec.splitOn "=" with
      | [k, v] => (k, v) :: collectDepFlags rest
      | _ => collectDepFlags rest
  | _ :: rest => collectDepFlags rest

/-- All standalone V2 commands admit the same closed world before layout or execution. -/
private def admitV2Cli (prog : WrelaLang.DeclProg) : Except String WrelaLang.TypedDeclProg := do
  match WrelaLang.elabDeclProg prog with
  | .error d => throw ("{\"ok\":false,\"stage\":\"elab\",\"diag\":" ++ diagJsonCli d ++ "}")
  | .ok tp =>
      if let some (code, err) := WrelaVerify.MindStability.checkDeclProgMindStabilityDiag prog then
        let d : WrelaCore.Diag := { code, span := tp.span, message := err }
        throw ("{\"ok\":false,\"stage\":\"mind-stability\",\"diag\":" ++ diagJsonCli d ++ "}")
      return tp

/-- Phase 34 spanned parser + bidirectional elaborator CLI command:
    `wrela-oracle check-v2 --source F` -/
def checkV2Cmd (args : List String) : IO UInt32 := do
  match flagVal args "--source" with
  | some srcPath =>
      let bs ← IO.FS.readBinFile srcPath
      match WrelaLang.parseStandaloneEntry srcPath bs with
      | .error d =>
          IO.println ("{\"ok\":false,\"stage\":\"parse\",\"diag\":" ++ diagJsonCli d ++ "}")
          return 1
      | .ok (prog, cov) =>
          match admitV2Cli prog with
          | .error errJson =>
              IO.println errJson
              return 1
          | .ok tp =>
              let topoJsons := tp.env.topologies.map topoEntryJsonCli
              IO.println ("{\"ok\":true,\"world\":\"" ++ escapeJson tp.name ++
                "\",\"covMask\":" ++ toString cov.toNat ++
                ",\"topologies\":[" ++ String.intercalate "," topoJsons ++ "]" ++
                ",\"steps\":" ++ toString tp.steps.length ++
                ",\"dynamics\":" ++ toString tp.dynamics.length ++
                ",\"laws\":" ++ toString tp.laws.length ++
                ",\"probes\":" ++ toString tp.probes.length ++
                ",\"tests\":" ++ toString tp.tests.length ++ "}")
              return 0
  | none =>
      usage "check-v2 --source F"

/-- Unlike in-memory graphs, a file-backed selector resolves relative to the
    directory of the authored entry. Preserve explicit module mappings while
    refusing to relocate the selected world or rebase its nested imports. -/
private def rootDepPath (entry : WrelaLang.EntryUnit) (key file : String) :
    IO (Except String String) := do
  if entry.rootTemplate? != some key then return .ok file
  let reject := Except.error ((Lean.Json.mkObj [("ok", .bool false), ("stage", .str "module"),
    ("diag", Lean.Json.mkObj [("code", .str "E2003"),
      ("message", .str "root template must resolve to the named sibling of the selector")])]).compress)
  try
    let selector ← IO.FS.realPath entry.unit.path
    let parent := selector.parent
    let some dir := parent | return reject
    let target ← IO.FS.realPath (dir / key)
    if target.parent != parent || target == selector || target != (← IO.FS.realPath file) then return reject
    if (← target.metadata).type != .file then return reject
    return .ok target.toString
  catch _ =>
    return reject

/-- Phase 34 multi-file module monomorphization + bidirectional elaboration command:
    `wrela-oracle check-module --source F [--dep PATH=FILE ...]` -/
def checkModuleCmd (args : List String) : IO UInt32 := do
  match flagVal args "--source" with
  | some srcPath =>
      let rootBs ← IO.FS.readBinFile srcPath
      match WrelaLang.parseEntryUnit srcPath rootBs with
      | .error d =>
          IO.println ("{\"ok\":false,\"stage\":\"parse\",\"diag\":" ++ diagJsonCli d ++ "}")
          return 1
      | .ok (rootUnit, cov) =>
          let deps := collectDepFlags args
          let mut units : List WrelaLang.EntryUnit := [rootUnit]
          for (depKey, depPath) in deps do
            match ← rootDepPath rootUnit depKey depPath with
            | .error err =>
              IO.println err
              return 1
            | .ok path =>
              let depBs ← IO.FS.readBinFile path
              match WrelaLang.parseEntryUnit depKey depBs with
              | .error d =>
                  IO.println ("{\"ok\":false,\"stage\":\"parse\",\"dep\":\"" ++ escapeJson depKey ++
                    "\",\"diag\":" ++ diagJsonCli d ++ "}")
                  return 1
              | .ok (depUnit, _) =>
                  units := units ++ [depUnit]
          match WrelaLang.closeEntry srcPath units with
          | .error d =>
              IO.println ("{\"ok\":false,\"stage\":\"module\",\"diag\":" ++ diagJsonCli d ++ "}")
              return 1
          | .ok closedProg =>
              match admitV2Cli closedProg with
              | .error errJson =>
                  IO.println errJson
                  return 1
              | .ok tp =>
                  let topoJsons := tp.env.topologies.map topoEntryJsonCli
                  IO.println ("{\"ok\":true,\"world\":\"" ++ escapeJson tp.name ++
                    "\",\"covMask\":" ++ toString cov.toNat ++
                    ",\"items\":" ++ toString closedProg.items.length ++
                    ",\"topologies\":[" ++ String.intercalate "," topoJsons ++ "]" ++
                    ",\"steps\":" ++ toString tp.steps.length ++
                    ",\"dynamics\":" ++ toString tp.dynamics.length ++
                    ",\"laws\":" ++ toString tp.laws.length ++
                    ",\"probes\":" ++ toString tp.probes.length ++
                    ",\"tests\":" ++ toString tp.tests.length ++ "}")
                  return 0
  | none =>
      usage "check-module --source F [--dep KEY=FILE ...]"

/-- Format a `WrelaLang.DeclVal` as deterministic JSON. -/
def declValToJsonCli : Nat → WrelaLang.DeclVal → String
  | 0, _ => "null"
  | f + 1, v => match v with
      | .intV z => toString z
      | .boolV b => if b then "true" else "false"
      | .vec3V x y z => s!"[{x},{y},{z}]"
      | .fiber8V ls => "[" ++ String.intercalate "," (ls.map toString) ++ "]"
      | .htable8V ws => "[" ++ String.intercalate "," (ws.map toString) ++ "]"
      | .leech24V ls => "[" ++ String.intercalate "," (ls.map toString) ++ "]"
      | .hv4kV ws => "{\"hv4k_words\":" ++ toString ws.length ++ ",\"popcnt\":" ++ toString (WrelaLang.hv4kPopcnt ws) ++ "}"
      | .recordV fs => "{" ++ String.intercalate "," (fs.map fun (k, fv) => "\"" ++ escapeJson k ++ "\":" ++ declValToJsonCli f fv) ++ "}"
      | .enumV tag pay? =>
          match pay? with
          | none => "{\"tag\":" ++ toString tag ++ "}"
          | some p => "{\"tag\":" ++ toString tag ++ ",\"payload\":" ++ declValToJsonCli f p ++ "}"
      | .arrayV xs => "[" ++ String.intercalate "," (xs.map (declValToJsonCli f)) ++ "]"

/-- Parse, monomorphize (if `--dep` flags are present), and elaborate a `.Wrela 2.0` world. -/
private def loadAndElabV2Cli (srcPath : String) (args : List String) :
    IO (Except String WrelaLang.TypedDeclProg) := do
  let rootBs ← IO.FS.readBinFile srcPath
  let deps := collectDepFlags args
  let progRes : Except String WrelaLang.DeclProg ←
    if deps.isEmpty then
      match WrelaLang.parseStandaloneEntry srcPath rootBs with
      | .error d => pure (.error ("{\"ok\":false,\"stage\":\"parse\",\"diag\":" ++ diagJsonCli d ++ "}"))
      | .ok (p, _) => pure (.ok p)
    else
      match WrelaLang.parseEntryUnit srcPath rootBs with
      | .error d => pure (.error ("{\"ok\":false,\"stage\":\"parse\",\"diag\":" ++ diagJsonCli d ++ "}"))
      | .ok (rootUnit, _) => do
          let mut units : List WrelaLang.EntryUnit := [rootUnit]
          let mut err? : Option String := none
          for (depKey, depPath) in deps do
            if err?.isNone then
              match ← rootDepPath rootUnit depKey depPath with
              | .error err => err? := some err
              | .ok path =>
                let depBs ← IO.FS.readBinFile path
                match WrelaLang.parseEntryUnit depKey depBs with
                | .error d =>
                    err? := some ("{\"ok\":false,\"stage\":\"parse\",\"dep\":\"" ++ escapeJson depKey ++
                      "\",\"diag\":" ++ diagJsonCli d ++ "}")
                | .ok (depUnit, _) =>
                    units := units ++ [depUnit]
          match err? with
          | some e => pure (.error e)
          | none =>
              match WrelaLang.closeEntry srcPath units with
              | .error d => pure (.error ("{\"ok\":false,\"stage\":\"module\",\"diag\":" ++ diagJsonCli d ++ "}"))
              | .ok closedProg => pure (.ok closedProg)
  match progRes with
  | .error e => return .error e
  | .ok prog => return admitV2Cli prog

/-- Phase 35 `SoaLayout` + `CartridgeManifest` (with live `WrelaCore.Codec` round-trip check):
    `wrela-oracle manifest-v2 --source F [--dep KEY=FILE ...]` -/
def manifestV2Cmd (args : List String) : IO UInt32 := do
  match flagVal args "--source" with
  | some srcPath =>
      match ← loadAndElabV2Cli srcPath args with
      | .error errJson =>
          IO.println errJson
          return 1
      | .ok tp =>
          match WrelaLang.buildSoaLayout tp with
          | none =>
              IO.println "{\"ok\":false,\"stage\":\"layout\",\"message\":\"buildSoaLayout failed\"}"
              return 1
          | some lay =>
              let cm := WrelaLang.buildCartridgeManifest tp lay
              let encoded := WrelaLang.cartridgeManifestCodec.encode cm
              let rtOk := match WrelaLang.cartridgeManifestCodec.decode encoded 0 with
                | some (cm', consumed) => cm' == cm && consumed == encoded.size
                | none => false
              IO.println ("{\"ok\":true,\"codecBytes\":" ++ toString encoded.size ++
                ",\"codecRoundtrip\":" ++ (if rtOk then "true" else "false") ++
                ",\"manifest\":" ++ cm.toJson ++ "}")
              return 0
  | none =>
      usage "manifest-v2 --source F [--dep KEY=FILE ...]"

/-- Phase 35 honest reference evaluator `DeclEval` + `evalExactFrame`:
    `wrela-oracle eval-v2 --source F [--dep KEY=FILE ...] [--ticks N] [--frame-w W --frame-h H]` -/
def evalV2Cmd (args : List String) : IO UInt32 := do
  match flagVal args "--source" with
  | some srcPath =>
      match ← loadAndElabV2Cli srcPath args with
      | .error errJson =>
          IO.println errJson
          return 1
      | .ok tp =>
          match WrelaLang.buildSoaLayout tp with
          | none =>
              IO.println "{\"ok\":false,\"stage\":\"layout\",\"message\":\"buildSoaLayout failed\"}"
              return 1
          | some lay =>
              let ticks := (flagVal args "--ticks").bind String.toNat? |>.getD 1
              let mut mem := WrelaLang.initDeclMem tp lay
              let mut lastHash := WrelaCore.stateHash mem
              for _ in List.range ticks do
                let (m', h') := WrelaLang.evalDeclStep tp lay mem
                mem := m'
                lastHash := h'
              let probes := WrelaLang.evalProbes tp lay mem
              let laws := WrelaLang.evalLaws tp lay mem
              let probesJson := "{" ++ String.intercalate "," (probes.map fun (k, v) =>
                "\"" ++ escapeJson k ++ "\":" ++ declValToJsonCli 32 v) ++ "}"
              let lawsJson := "{" ++ String.intercalate "," (laws.map fun (k, b) =>
                "\"" ++ escapeJson k ++ "\":" ++ (if b then "true" else "false")) ++ "}"
              let fw := (flagVal args "--frame-w").bind String.toNat? |>.getD 0
              let fh := (flagVal args "--frame-h").bind String.toNat? |>.getD 0
              let frameJson :=
                if fw > 0 && fh > 0 then
                  let fr := WrelaLang.evalExactFrame tp mem WrelaLang.Pga16Motor.identity fw fh
                  ",\"frame\":{\"width\":" ++ toString fr.width ++
                  ",\"height\":" ++ toString fr.height ++
                  ",\"rgbBytes\":" ++ toString fr.rgb.length ++
                  ",\"frameHash\":" ++ toString fr.frameHash.toNat ++ "}"
                else ""
              IO.println ("{\"ok\":true,\"world\":\"" ++ escapeJson tp.name ++
                "\",\"ticks\":" ++ toString ticks ++
                ",\"stateHash\":" ++ toString lastHash.toNat ++
                ",\"probes\":" ++ probesJson ++
                ",\"laws\":" ++ lawsJson ++ frameJson ++ "}")
              return 0
  | none =>
      usage "eval-v2 --source F [--dep KEY=FILE ...] [--ticks N] [--frame-w W --frame-h H]"

private def spaceKindNameCli : WrelaLang.SpaceKind → String
  | .fin _ => "fin"
  | .grid2d _ _ => "grid2d"
  | .morton2d _ => "morton2d"
  | .grid3d _ _ _ => "grid3d"
  | .morton3d _ => "morton3d"
  | .prod _ _ => "prod"

private def spaceGridDimsJsonCli : WrelaLang.SpaceKind → String
  | .fin n => "[" ++ toString (max 1 n) ++ ",1,1]"
  | .grid2d nx ny => "[" ++ toString (max 1 nx) ++ "," ++ toString (max 1 ny) ++ ",1]"
  | .morton2d s => "[" ++ toString (max 1 s) ++ "," ++ toString (max 1 s) ++ ",1]"
  | .grid3d nx ny nz => "[" ++ toString (max 1 nx) ++ "," ++ toString (max 1 ny) ++ "," ++ toString (max 1 nz) ++ "]"
  | .morton3d s => "[" ++ toString (max 1 s) ++ "," ++ toString (max 1 s) ++ "," ++ toString (max 1 s) ++ "]"
  | .prod a b => "[" ++ toString (max 1 (WrelaIR.spaceCard a)) ++ "," ++ toString (max 1 (WrelaIR.spaceCard b)) ++ ",1]"

private def boundaryModeNameCli : WrelaLang.BoundaryMode → String
  | .clamp => "clamp"
  | .wrap => "wrap"
  | .zero => "zero"

private def parStmtIsObserveCli : Nat → WrelaIR.ParStmt → Bool
  | 0, _ => false
  | _, .parMap _ _ _ _ (.observePixel ..) => true
  | f + 1, .parSpeculate fast _ exact _ => parStmtIsObserveCli f fast || parStmtIsObserveCli f exact
  | f + 1, .clockGate _ body => body.any (parStmtIsObserveCli f)
  | _, _ => false

/-- Summarize one `WrelaIR.ParStmt` as structured JSON for syntax-blind Rust `ParIR` dispatch,
    emitting exact `spaceKind`, `gridDims: [gx, gy, gz]`, `boundary`, and `isObserve`. -/
def parStmtSummaryJsonCli : Nat → WrelaIR.ParStmt → String
  | 0, _ => "{\"kind\":\"nested\"}"
  | f + 1, st => match st with
      | .parMap sk _ _ outs k =>
          let isObs := match k with | .observePixel .. => true | _ => false
          "{\"kind\":\"parMap\",\"spaceKind\":\"" ++ spaceKindNameCli sk ++
          "\",\"gridDims\":" ++ spaceGridDimsJsonCli sk ++
          ",\"domCard\":" ++ toString (WrelaIR.spaceCard sk) ++
          ",\"isObserve\":" ++ (if isObs then "true" else "false") ++
          ",\"colPrefix\":\"" ++ escapeJson ((outs.head?.map (·.colPrefix)).getD "") ++ "\"}"
      | .parShear sk _ tgt _ _ =>
          "{\"kind\":\"parShear\",\"spaceKind\":\"" ++ spaceKindNameCli sk ++
          "\",\"gridDims\":" ++ spaceGridDimsJsonCli sk ++
          ",\"domCard\":" ++ toString (WrelaIR.spaceCard sk) ++
          ",\"colPrefix\":\"" ++ escapeJson tgt.colPrefix ++ "\"}"
      | .parEdgeFlux topo fld _ =>
          "{\"kind\":\"parEdgeFlux\",\"spaceKind\":\"" ++ spaceKindNameCli topo.space ++
          "\",\"gridDims\":" ++ spaceGridDimsJsonCli topo.space ++
          ",\"boundary\":\"" ++ boundaryModeNameCli topo.boundary ++
          "\",\"domCard\":" ++ toString (WrelaIR.spaceCard topo.space) ++
          ",\"radius\":" ++ toString topo.radius ++
          ",\"colPrefix\":\"" ++ escapeJson fld.colPrefix ++ "\"}"
      | .parStencil topo r _ dst _ tc =>
          "{\"kind\":\"parStencil\",\"spaceKind\":\"" ++ spaceKindNameCli topo.space ++
          "\",\"gridDims\":" ++ spaceGridDimsJsonCli topo.space ++
          ",\"boundary\":\"" ++ boundaryModeNameCli topo.boundary ++
          "\",\"domCard\":" ++ toString (WrelaIR.spaceCard topo.space) ++
          ",\"radius\":" ++ toString r ++
          ",\"tiled\":" ++ (if tc.isSome then "true" else "false") ++
          ",\"colPrefix\":\"" ++ escapeJson dst.colPrefix ++ "\"}"
      | .parReduce sk _ _ _ dst =>
          "{\"kind\":\"parReduce\",\"spaceKind\":\"" ++ spaceKindNameCli sk ++
          "\",\"gridDims\":" ++ spaceGridDimsJsonCli sk ++
          ",\"domCard\":" ++ toString (WrelaIR.spaceCard sk) ++
          ",\"colPrefix\":\"" ++ escapeJson dst.colName ++ "\"}"
      | .parScan sk _ _ _ dst =>
          "{\"kind\":\"parScan\",\"spaceKind\":\"" ++ spaceKindNameCli sk ++
          "\",\"gridDims\":" ++ spaceGridDimsJsonCli sk ++
          ",\"domCard\":" ++ toString (WrelaIR.spaceCard sk) ++
          ",\"colPrefix\":\"" ++ escapeJson dst.colPrefix ++ "\"}"
      | .parScatter sk _ dst _ _ =>
          "{\"kind\":\"parScatter\",\"spaceKind\":\"" ++ spaceKindNameCli sk ++
          "\",\"gridDims\":" ++ spaceGridDimsJsonCli sk ++
          ",\"domCard\":" ++ toString (WrelaIR.spaceCard sk) ++
          ",\"colPrefix\":\"" ++ escapeJson dst.colPrefix ++ "\"}"
      | .parTopK sk k _ win =>
          "{\"kind\":\"parTopK\",\"spaceKind\":\"" ++ spaceKindNameCli sk ++
          "\",\"gridDims\":" ++ spaceGridDimsJsonCli sk ++
          ",\"domCard\":" ++ toString (WrelaIR.spaceCard sk) ++
          ",\"k\":" ++ toString k ++
          ",\"colPrefix\":\"" ++ escapeJson win.colPrefix ++ "\"}"
      | .parLinearOp op _ _ dst =>
          "{\"kind\":\"parLinearOp\",\"op\":\"" ++ toString (repr op) ++
          "\",\"colPrefix\":\"" ++ escapeJson dst.colPrefix ++ "\"}"
      | .coldSlabRead bank _ delay dst =>
          "{\"kind\":\"coldSlabRead\",\"bank\":\"" ++ escapeJson bank.bankName ++
          "\",\"delay\":" ++ toString delay ++
          ",\"colPrefix\":\"" ++ escapeJson dst.colPrefix ++ "\"}"
      | .parSpeculate fast _ exact eps =>
          let isObs := parStmtIsObserveCli f fast || parStmtIsObserveCli f exact
          "{\"kind\":\"parSpeculate\",\"eps\":" ++ toString eps ++
          ",\"isObserve\":" ++ (if isObs then "true" else "false") ++ "}"
      | .snapshot _ _ => "{\"kind\":\"snapshot\"}"
      | .clockGate _ body =>
          "{\"kind\":\"clockGate\",\"body\":[" ++
          String.intercalate "," (body.map (parStmtSummaryJsonCli f)) ++ "]}"
      | .seqKernel sk =>
          "{\"kind\":\"seqKernel\",\"owner\":\"" ++ escapeJson sk.ownerName ++
          "\",\"stmts\":" ++ toString sk.stmts.length ++ "}"

abbrev referenceKernels := WrelaIR.referenceKernels

abbrev sameFrame := WrelaVerify.ExecutionPlan.sameFrame

def parV2Cmd (args : List String) : IO UInt32 := do
  match flagVal args "--source" with
  | some srcPath =>
      match ← loadAndElabV2Cli srcPath args with
      | .error errJson =>
          IO.println errJson
          return 1
      | .ok tp =>
          match WrelaLang.buildSoaLayout tp with
          | none =>
              IO.println "{\"ok\":false,\"stage\":\"layout\",\"message\":\"buildSoaLayout failed\"}"
              return 1
          | some lay =>
              let ticks := (flagVal args "--ticks").bind String.toNat? |>.getD 1
              let pp := WrelaIR.lowerToParIR tp lay
              let pwMod := WrelaBackends.lowerParToWgsl pp
              -- Keep permutation evidence available even if a backend rejects the
              -- program. Only the execution plan can report an artifact.
              let built := WrelaVerify.ExecutionPlan.build tp lay
              let (wgslText, wgsl256Ok, simdLoops, artifactInfo) := match built with
                | .error d => ("", false, 0, ",\"exactLowering\":false,\"blocked\":" ++
                  (Json.mkObj (("message",toJson d.message) :: loweringDetails d)).compress)
                | .ok c =>
                  let kernels := c.shader.entries.take c.groups.length
                  let parallel := !kernels.isEmpty && c.groups.length == kernels.length &&
                    kernels.all (fun k => k.wx == 256 && k.wy == 1 && k.wz == 1 && !k.body.isEmpty)
                  (WrelaBackends.emitWgslText c.shader, parallel,
                    WrelaVerify.ExecutionPlan.vectorLoops c.wasm,
                    ",\"exactLowering\":true,\"dispatches\":" ++ toString c.groups.length)
              let wgslZeroFloat := !wgslText.isEmpty && WrelaBackends.wgslTextZeroFloatAudit wgslText
              let wasmHasV128 := decide (simdLoops > 0)
              -- Compare each committed frame. This WGSL model can reuse source
              -- operations, so keep its evidence separate from device execution.
              let mem0 := WrelaLang.initDeclMem tp lay
              let revPerms := pwMod.passes.map (fun ps => (List.range ps.numWorkgroups).reverse)
              let mut mDecl := mem0
              let mut mPar := mem0
              let mut mWg := mem0
              let mut threeWayOk := decide (ticks > 0)
              for _ in [:ticks] do
                mDecl := (WrelaLang.evalDeclStep tp lay mDecl).1
                match WrelaIR.evalParIR pp mPar, WrelaBackends.evalParWgslPerm pwMod revPerms mWg with
                | some (nextPar, _), some (nextWg, _) =>
                  mPar := nextPar
                  mWg := nextWg
                  if !(sameFrame mDecl mPar && sameFrame mDecl mWg) then threeWayOk := false
                | _, _ => threeWayOk := false
              let hDecl := WrelaCore.stateHash mDecl
              let hPar := (WrelaCore.stateHash mPar).toNat
              let hWg := WrelaCore.stateHash mWg
              let refs := pp.stmts.flatMap (referenceKernels 8)
              let stmtJsons := pp.stmts.map (parStmtSummaryJsonCli 8)
              IO.println ("{\"ok\":true,\"world\":\"" ++ escapeJson tp.name ++
                "\",\"ticks\":" ++ toString ticks ++
                ",\"parStmts\":" ++ toString pp.stmts.length ++
                ",\"parStmtSummary\":[" ++ String.intercalate "," stmtJsons ++ "]" ++
                ",\"wgslPasses\":" ++ toString pwMod.passes.length ++
                ",\"wgslWorkgroup256\":" ++ (if wgsl256Ok then "true" else "false") ++
                ",\"wgslZeroFloat\":" ++ (if wgslZeroFloat then "true" else "false") ++
                ",\"wgslBytes\":" ++ toString wgslText.utf8ByteSize ++
                ",\"simdLoopCount\":" ++ toString simdLoops ++ artifactInfo ++
                ",\"wasmHasV128\":" ++ (if wasmHasV128 then "true" else "false") ++
                ",\"stateHashDecl\":" ++ toString hDecl.toNat ++
                ",\"stateHashPar\":" ++ toString hPar ++
                ",\"stateHashWgslPerm\":" ++ toString hWg.toNat ++
                ",\"comparison\":\"source models, every commit\",\"hardwareExecuted\":false" ++
                ",\"referenceKernels\":" ++ (Lean.toJson refs).compress ++
                ",\"threeWayParityOk\":" ++ (if threeWayOk then "true" else "false") ++ "}")
              return 0
  | none =>
      usage "par-v2 --source F [--dep KEY=FILE ...] [--ticks N]"

end WrelaSpec
