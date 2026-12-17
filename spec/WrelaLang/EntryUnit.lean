/- Root-only configuration. An entry owns its complete world, never a module
   visible to another world. Specialization precedes ordinary graph closure. -/
import WrelaLang.DeclSpanParse

namespace WrelaLang
open WrelaCore

inductive EntryUnit where
  | ordinary (source : SourceUnit)
  | template (path : String) (decl : ModuleDecl) (original : DeclProg)
  | select (path : String) (selection : ImportDecl)

def EntryUnit.unit : EntryUnit → SourceUnit
  | .ordinary source => source
  | .template path _ w => {path, world := some w}
  | .select path _ => {path}

def EntryUnit.requests : EntryUnit → List ImportDecl
  | .select _ imp => [imp]
  | other => other.unit.allImports

def EntryUnit.explicit : EntryUnit → Bool
  | .ordinary _ => false
  | _ => true

/-- A logical selector key is never a directory or an absolute path. The
    file-backed resolvers also enforce canonical physical co-location. -/
private def siblingName (key : String) : Bool :=
  match key.splitOn "." with
  | [stem,"Wrela"] =>
    !stem.isEmpty && stem.toList.all (fun c => c.isAlphanum || c == '_' || c == '-')
  | _ => false

def EntryUnit.rootTemplate? : EntryUnit → Option String
  | .select _ imp => some imp.path
  | _ => none

private def onlyNaturals (args : List ModuleArg) : Bool :=
  !args.isEmpty && args.all (fun | .natArg _ => true | _ => false)

/-- A root's capability tuple seeds word-valued checks. Do not accept two
    distinct natural values that narrow to the same 32-bit word. This
    covers the full unsigned range and leaves ordinary modules alone. -/
private def requireRootWord (sp : Span) (n : Nat) (label : String) : CheckM Unit :=
  unless n < 4294967296 do
    CheckM.fail "E2003" sp s!"{label} must be in 0..4294967295; got {n}"

private def checkRootDefaults (md : ModuleDecl) : CheckM Unit := do
  for p in md.params do
    if let some n := p.defaultNat then
      requireRootWord p.span n s!"root default `{p.name}`"

private def checkRootArguments (imp : ImportDecl) : CheckM Unit := do
  for (arg,i) in imp.args.zipIdx do
    if let .natArg n := arg then
      requireRootWord imp.span n s!"root argument {i+1}"

/-- Keep the old parser and its diagnostics for every ordinary source.
    A root directive occupies the entire source, including its imports. -/
def parseEntryUnit (path : String) (bytes : ByteArray) (base : Nat := 0) :
    CheckM (EntryUnit × BitVec 64) := do
  match declSpanParseUnit path bytes base with
  | .ok (unit,cov) => return (.ordinary unit,cov)
  | .error d =>
    let input := byteList bytes
    let tokens ← declSpanLexListF input.length base input
    let fuel := tokens.length * 8 + 64
    match tokens with
    | ⟨.ident "root", _⟩ :: ⟨.ident "world", sp⟩ :: tail =>
      let (md,rem,cov) ← parseModuleTailF true fuel sp tail 0#64
      if !rem.isEmpty || md.params.isEmpty then
        CheckM.fail "E2003" sp "expected one root world with defaulted constants"
      else
        checkRootDefaults md
        let w ← standaloneDeclWorld md
        return (.template path md w,cov)
    | ⟨.ident "root", _⟩ :: (tail@(⟨.ident "import", sp⟩ :: _)) =>
      let (imp,rem,cov) ← parseImportDeclF fuel tail 0#64
      if !rem.isEmpty || !onlyNaturals imp.args then
        CheckM.fail "E2003" sp "expected a single root import with explicit natural arguments"
      else if !siblingName imp.path then
        CheckM.fail "E2003" sp "root import requires a sibling .Wrela filename"
      else
        checkRootArguments imp
        return (.select path imp,cov)
    | _ => .error d

private def instantiateRoot (md : ModuleDecl) (imp : ImportDecl) : CheckM DeclProg := do
  if md.name != imp.alias || md.params.length != imp.args.length || !onlyNaturals imp.args then
    CheckM.fail "E2003" imp.span "root name or constant tuple does not match declared world"
  else
    let params ← (md.params.zip imp.args).mapM fun (p,v) =>
      match p.kind, p.defaultNat, v with
      | .constParam, some _, .natArg n => pure {p with defaultNat := some n}
      | _, _, _ => CheckM.fail "E2003" imp.span "root arguments must bind defaulted constants"
    standaloneDeclWorld {md with params}

/-- Only a root may select a single declared template. No module, alias or
    unselected template can be injected into the resulting entry. -/
def prepareEntryGraph (path : String) (units : List EntryUnit) : CheckM ModuleGraph := do
  let raw := units.map EntryUnit.unit
  if !(units.any (·.explicit)) then return {entryPath := path, units := raw}
  -- Callers can construct EntryUnit values directly, independently of the
  -- byte parser. Validate before choosing a template or applying overrides.
  for u in units do
    match u with
    | .ordinary _ => pure ()
    | .template _ md _ => checkRootDefaults md
    | .select _ imp => checkRootArguments imp
  let paths := raw.map (·.path)
  if paths.eraseDups.length != paths.length then
    CheckM.fail "E2003" Span.empty "duplicate path in configured world"
  else
    let some entry := units.find? (·.unit.path == path) |
      CheckM.fail "E2001" Span.empty "configured entry not found"
    let rest := units.filter (·.unit.path != path)
    match entry with
    | .select _ imp =>
      let [.template src md _] := rest.filter (·.explicit) |
        CheckM.fail "E2001" imp.span "root import requires exactly one configured world"
      if src != imp.path || !siblingName src then
        CheckM.fail "E2001" imp.span "root import names a different source"
      else
        let body ← instantiateRoot md imp
        let selected : SourceUnit := {path, world := some body}
        return {entryPath := path, units := selected :: rest.map EntryUnit.unit}
    | _ =>
      if rest.any (·.explicit) then
        CheckM.fail "E2001" Span.empty "root world and selector are not importable modules"
      else return {entryPath := path, units := raw}

def closeEntry (path : String) (units : List EntryUnit) : CheckM DeclProg :=
  (prepareEntryGraph path units).bind monomorphizeWorld

/-- A configuration is not a separate compiler route. In particular no
    declaration, even an unused branch, gets an unexpanded import. -/
theorem closeEntry_closed (path : String) (units : List EntryUnit) (p : DeclProg)
    (h : closeEntry path units = .ok p) :
    ∃ g, prepareEntryGraph path units = .ok g ∧ monomorphizeWorld g = .ok p ∧
      ∀ item ∈ p.items, isImportItem item = false := by
  unfold closeEntry at h
  cases hg : prepareEntryGraph path units with
  | error e => simp [hg, Except.bind] at h
  | ok g =>
    have h' : monomorphizeWorld g = .ok p := by simpa [hg, Except.bind] using h
    exact ⟨g,rfl,h',monomorphizeWorld_no_remaining_imports _ _ h'⟩

/-- Retain the byte-oriented parser for ordinary single-world inputs.
    A configured entry must still close without any supplied dependencies. -/
def parseStandaloneEntry (path : String) (bytes : ByteArray) :
    CheckM (DeclProg × BitVec 64) := do
  match declSpanParse bytes with
  | .ok result => return result
  | .error d =>
    match parseEntryUnit path bytes with
    | .ok (entry,cov) =>
      if entry.explicit then return (← closeEntry path [entry], cov)
      else .error d
    | .error d' => if d'.code == "E2003" then .error d' else .error d

end WrelaLang
