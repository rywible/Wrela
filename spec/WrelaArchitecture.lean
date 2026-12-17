/- Extract graphs with the compiler parsers. Run via scripts/v2_architecture.py
   from a built checkout. Kernel reduction checks the resulting edge list. -/
import Lean
import WrelaSpec.Audit
import WrelaLang.EntryUnit

namespace ArchitectureProbe
open WrelaVerify.Architecture
open Lean

private def libraries := ["WrelaCore","WrelaLang","WrelaIR","WrelaBackends","WrelaVerify"]

private structure Source where
  name : String
  level : Nat
  imports : List String

private def scan : IO (List Source) := do
  let mut inputs := []
  for (lib,level) in libraries.zipIdx do
    let dir : System.FilePath := lib
    let files := (← dir.walkDir).toList.filter (fun p => p.extension == some "lean")
    if files.isEmpty then throw (IO.userError s!"empty library {lib}")
    for file in ((dir.withExtension "lean") :: files) do
      let name := String.intercalate "." (file.withExtension "").components
      let (imps,_,msgs) ← Elab.parseImports (← IO.FS.readFile file) (some file.toString)
      if msgs.hasErrors then throw (IO.userError s!"header parse error in {file}")
      let mut deps := []
      for i in imps do
        if !["Init","Std"].contains i.module.getRoot.toString then
          deps := i.module.toString :: deps
      inputs := {name,level,imports := deps} :: inputs
  return inputs

private def cartridges : IO (List Source) := do
  let mut rows := []
  for path in ← (System.FilePath.mk "../cartridges").walkDir do
    if path.extension != some "Wrela" then continue
    let file := String.intercalate "/" (path.components.drop 2)
    let level := if file.startsWith "std/" then 0 else 1
    let bytes ← IO.FS.readBinFile path
    let .ok (u,_) := WrelaLang.parseEntryUnit file bytes | do
      let legacy := file.startsWith "bench/" ||
        ["std/dst.Wrela","std/math.Wrela","std/wrelac.Wrela"].contains file
      if !legacy || (String.fromUTF8! bytes).contains "import" then
        throw (IO.userError s!"unclassified cartridge {file}")
      rows := ⟨file,level,[]⟩ :: rows
      continue
    let mut deps := []
    for imp in u.requests do
      let localPath := String.intercalate "/" (path.components.drop 2).dropLast ++ "/" ++ imp.path
      if localPath != imp.path && (← (System.FilePath.mk "../cartridges" / localPath).pathExists)
          && (← (System.FilePath.mk "../cartridges" / imp.path).pathExists) then
        throw (IO.userError s!"ambiguous import {file} -> {imp.path}")
      let name := if ← (System.FilePath.mk "../cartridges" / localPath).pathExists then localPath else imp.path
      deps := name :: deps
    rows := ⟨file,level,deps⟩ :: rows
  return rows

private def rust : IO (List Source) := do
  let some path ← IO.getEnv "WRELA_CRATE_GRAPH" | throw (IO.userError "missing Cargo graph")
  let .ok raw := Json.parse (← IO.FS.readFile path) | throw (IO.userError "Cargo graph syntax")
  let .ok rows := (fromJson? raw : Except String (List (String × Nat × List String))) |
    throw (IO.userError "Cargo graph shape")
  return rows.map fun (n,k,ds) => ⟨n,k,ds⟩

private def snapshot : IO Graph := do
  let modules ← scan
  let units ← cartridges
  let crates ← rust
  for group in [units,crates] do
    unless group.any (fun r => !r.imports.isEmpty) do throw (IO.userError "empty dependency group")
  let src := modules ++ units ++ crates
  let some out ← IO.getEnv "WRELA_GRAPH" | throw (IO.userError "missing output path")
  IO.FS.writeFile out (toJson (src.map fun r => (r.name,r.level,r.imports))).compress
  let names := src.map Source.name
  unless names.eraseDups.length == src.length do throw (IO.userError "duplicate module name")
  for row in src do
    for dep in row.imports do
      let some dest := src.find? (·.name == dep)
        | throw (IO.userError s!"unclassified import {row.name} -> {dep}")
      if dest.level > row.level then
        throw (IO.userError s!"upward import {row.name} -> {dep}")
  let mut placed : List Vertex := []
  let mut todo := src
  let mut edges : Graph := []
  for _ in [:src.length] do
    if todo.isEmpty then break
    let (ready,rest) := todo.partition fun s =>
      s.imports.all (fun name => placed.any (fun v => v.2.2 == name))
    if ready.isEmpty then
      throw (IO.userError s!"cycle in remaining modules: {(todo.map Source.name).take 8}")
    for s in ready do
      let v : Vertex := (s.level,placed.length,s.name)
      for name in s.imports do
        let some u := placed.find? (·.2.2 == name) | throw (IO.userError name)
        edges := (v,u) :: edges
      placed := v :: placed
    todo := rest
  unless placed.length == src.length && edges.length == (src.map (·.imports.length)).sum do
    throw (IO.userError "incomplete graph")
  let cross := edges.filter (fun (a,b) => a.1 != b.1)
  IO.println s!"{modules.length} Lean modules, {crates.length} crates, {units.length} cartridges, {edges.length} edges, {cross.length} cross-layer"
  return edges

elab "wrelaGraph" : term => do
  let graph ← snapshot
  return toExpr graph

set_option maxRecDepth 10000
set_option maxHeartbeats 4000000

def current : Graph := wrelaGraph

theorem validated : Checks current = true := by decide +kernel

-- Require real crossings at all four adjacent layer boundaries.
theorem inhabited : [1,2,3,4].all (fun n =>
    current.any fun (a,b) => a.2.2.startsWith "Wrela" && a.1 == n && b.1 + 1 == n) = true := by decide +kernel

example (v : Vertex) : ¬ Path current v v := acyclic validated v
example {a b : Vertex} (higher : a.1 < b.1) : ¬ Path current a b := boundary validated higher

#print axioms validated
#print axioms inhabited
end ArchitectureProbe

namespace ArchitectureProbe
open Lean

-- Fingerprint the elaborated type, including implicit binders, propositions
-- and universes. Dependencies name the modules used by type and proof.
private def owner (env : Environment) (n : Name) :=
  (env.getModuleIdxFor? n).map (fun i => env.header.moduleNames[i.toNat]!.toString)

-- Bound variables use de Bruijn indices. Erase cosmetic names and
-- elaborator metadata only, retaining all arguments and binder modes.
private def canonical : Expr → Expr
  | .forallE _ t b bi => .forallE .anonymous (canonical t) (canonical b) bi
  | .lam _ t b bi => .lam .anonymous (canonical t) (canonical b) bi
  | .letE _ t v b nd => .letE .anonymous (canonical t) (canonical v) (canonical b) nd
  | .app f a => .app (canonical f) (canonical a)
  | .proj n i e => .proj n i (canonical e)
  | .mdata _ e => canonical e
  | e => e

set_option maxHeartbeats 0 in
run_cmd do
  let env ← getEnv
  let some file ← IO.getEnv "WRELA_CONTRACTS" | throwError "missing contracts output"
  let out ← IO.FS.Handle.mk file .write
  let mut queue := #[]
  for line in (← IO.FS.readFile "WrelaSpec/Audit.lean").splitOn "\n" do
    unless line.startsWith "#print axioms " do continue
    let name := (line.drop 14).toString.trimAscii.toString.toName
    let name ← resolveGlobalConstNoOverload (mkIdent name)
    let some info := env.find? name | throwError "unknown audited declaration {name}"
    let some source := owner env name | throwError "unknown owner {name}"
    queue := queue ++ info.type.getUsedConstants
    let refs := info.type.getUsedConstants ++
      ((info.value? true).map (·.getUsedConstants)).getD #[]
    let modules := (refs.toList.filterMap (owner env)).filter (·.startsWith "Wrela")
    let ty := repr (info.levelParams,canonical info.type)
    let row := Json.mkObj [("name",toJson name.toString), ("owner",toJson source),
      ("proposition",toJson info.isTheorem), ("binders",toJson info.type.getForallArity),
      ("type",toJson (ty.pretty 1024)), ("uses",toJson modules.eraseDups)]
    out.putStrLn row.compress

  -- A theorem can keep the same name and type while a named logical
  -- predicate in its statement is weakened. Pin those definitions too.
  let mut seen : NameSet := {}
  let mut i := 0
  while i < queue.size do
    let n := queue[i]!
    i := i+1
    if seen.contains n then continue
    seen := seen.insert n
    let some source := owner env n | continue
    unless source.startsWith "Wrela" do continue
    let some info := env.find? n | continue
    unless info.type.getForallBody == mkSort .zero do continue
    let mut terms := #[]
    match info with
    | .defnInfo d => terms := #[d.value]
    | .inductInfo d =>
        for ctor in d.ctors do
          let some c := env.find? ctor | throwError "missing constructor {ctor}"
          terms := terms.push c.type
    | _ => continue
    let refs := terms.foldl (fun a t => a ++ t.getUsedConstants) info.type.getUsedConstants
    queue := queue ++ refs
    let modules := (refs.toList.filterMap (owner env)).filter (·.startsWith "Wrela")
    let body := if let .defnInfo d := info then repr (d.levelParams,canonical d.type,canonical d.value)
                else repr (info.levelParams,canonical info.type,terms.map canonical)
    let row := Json.mkObj [("name",toJson ("@" ++ n.toString)), ("owner",toJson source),
      ("proposition",toJson true), ("binders",toJson info.type.getForallArity),
      ("type",toJson (body.pretty 1024)), ("uses",toJson modules.eraseDups)]
    out.putStrLn row.compress
end ArchitectureProbe
