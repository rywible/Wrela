import WrelaLang.EntryUnit
import WrelaLang.DeclRender
import WrelaLang.DeclEval
import WrelaLang.CartridgeManifest

open WrelaCore WrelaLang

private def demand (ok : Bool) (where_why : String) : IO Unit :=
  unless ok do throw (IO.userError s!"root entry: {where_why}")

private def fromCheck (atStage : String) (r : CheckM a) : IO a :=
  match r with
  | .ok x => pure x
  | .error d => throw (IO.userError s!"{atStage}: {d.code} at [{d.span.byteStart},{d.span.byteEnd}): {d.message}")

private def parse (p src : String) (base : Nat := 0) : IO EntryUnit :=
  Prod.fst <$> fromCheck ("parse " ++ p) (parseEntryUnit p src.toUTF8 base)

private def prefixSize (text mark : String) : Nat :=
  ((text.splitOn mark).headD "").utf8ByteSize

private def needRefusal (why : String) (r : CheckM a) : IO Unit :=
  match r with
  | .error _ => pure ()
  | .ok _ => throw (IO.userError s!"unexpected acceptance: {why}")

private def link (path : String) (units : List EntryUnit) : IO DeclProg :=
  fromCheck ("close " ++ path) (closeEntry path units)

private def checked (p : DeclProg) : IO (TypedDeclProg × SoaLayout) := do
  let tp ← fromCheck (p.name ++ " typing") (elabDeclProg p)
  let some lay := buildSoaLayout tp | throw (IO.userError "world has no layout")
  pure (tp,lay)

private def helpers : String :=
  "module Addend<const K> { step shift(v:i32)->i32 { v + K } }"

private def template : String := r#"
root world Solar<const Site=0, const Stride=3> {
  import "adder.Wrela" as Offset<Site>;
  import "adder.Wrela" as Fixed<2>;
  index Cell = fin(1);
  clock fast = @1x;
  field amount[Cell] : i32 = 5 @world;
  step next(v:i32)->i32 { let Site=v; Offset__shift(Fixed__shift(Site)) + Stride }
  dynamics update @fast (locality: 0, rewind: none) {
    for c:Cell { store amount[c] = next(amount[c]); }
  }
}
"#

-- An independently authored ordinary source, not derived by rewriting the template.
private def ordinaryDefault : String := r#"
world Solar {
  import "adder.Wrela" as Offset<0>;
  import "adder.Wrela" as Fixed<2>;
  index Cell = fin(1);
  clock fast = @1x;
  field amount[Cell] : i32 = 5 @world;
  step next(v:i32)->i32 { let Site=v; Offset__shift(Fixed__shift(Site)) + 3 }
  dynamics update @fast (locality: 0, rewind: none) {
    for c:Cell { store amount[c] = next(amount[c]); }
  }
}
"#

-- This case intentionally shares the layout and spells all non-template literals separately.
private def ordinarySelected : String := r#"
world Solar {
  import "adder.Wrela" as Offset<4>;
  import "adder.Wrela" as Fixed<2>;
  index Cell = fin(1);
  clock fast = @1x;
  field amount[Cell] : i32 = 5 @world;
  step next(v:i32)->i32 { let Site=v; Offset__shift(Fixed__shift(Site)) + 7 }
  dynamics update @fast (locality: 0, rewind: none) {
    for c:Cell { store amount[c] = next(amount[c]); }
  }
}
"#

private def checkArm (direct compare : DeclProg) (delta : Nat) : IO Unit := do
  demand (direct.name == "Solar" && compare.name == "Solar") "canonical world name was qualified or replaced"
  demand (direct.eraseSpans == compare.eraseSpans) "unexpected body rewrite or scope capture"
  demand (declRenderBytes direct 0 == declRenderBytes compare 0) "canonical artifact drift"
  let (tp,lay) ← checked direct
  let (wanted,wl) ← checked compare
  let image := buildCartridgeManifest tp lay
  let other := buildCartridgeManifest wanted wl
  demand (cartridgeManifestCodec.encode image == cartridgeManifestCodec.encode other)
    "bound program's ABI or observer metadata changed"
  let mut actual := initDeclMem tp lay
  let mut known := initDeclMem wanted wl
  for tick in [:5] do
    demand (actual.state == known.state && actual.input == known.input && actual.output == known.output)
      s!"cold or forward state at {tick} changed"
    demand (readColU32 lay actual "field.amount" 0 == 5 + delta * tick)
      s!"actual tuple/lexical reference became different at {tick}"
    actual := (evalDeclStep tp lay actual).1
    known := (evalDeclStep wanted wl known).1

private def parseBad (src : String) : IO Unit :=
  needRefusal src (parseEntryUnit "Selector.Wrela" src.toUTF8)

private def rejectLinked (src : String) (ds : List EntryUnit) : IO Unit := do
  match parseEntryUnit "Selector.Wrela" src.toUTF8 with
  | .error _ => pure ()
  | .ok (s,_) => needRefusal src (closeEntry "Selector.Wrela" (s :: ds))

private def needRootWordRefusal (why : String) (r : CheckM a) : IO Unit :=
  match r with
  | .ok _ => throw (IO.userError s!"unexpected acceptance: {why}")
  | .error d =>
    demand (d.code == "E2003" && (d.message.splitOn "0..4294967295").length == 2)
      s!"wrong diagnostic for {why}: {d.code} {d.message}"

private def rootWordChecks : IO Unit := do
  -- Use the full u32 word through the actual typed transition, not a
  -- signed-only range check or merely parser acceptance.
  let word ← parse "Word.Wrela" r#"
root world Word<const Bits=4294967295, const Unused=0> {
  index Cell = fin(1);
  clock fast = @1x;
  field word[Cell] : u32 = 0 @world;
  dynamics update @fast (locality: 0, rewind: none) {
    for c:Cell { store word[c] = Bits; }
  }
}
"#
  let maximum ← parse "Max.Wrela" "root import \"Word.Wrela\" as Word<4294967295,4294967295>;"
  for (entry,ds) in [("Word.Wrela",[word]),("Max.Wrela",[maximum,word])] do
    let (typed,lay) ← checked (← link entry ds)
    let m := (evalDeclStep typed lay (initDeclMem typed lay)).1
    demand (readColU32 lay m "field.word" 0 == 4294967295) "u32 root bound narrowed or clamped"

  -- Do not wait until a step reads the parameter. A root would otherwise
  -- admit 2^32+1 as the same apparent signed and unsigned word as 1.
  for n in [4294967296,4294967297,18446744073709551617] do
    let inactive := "root world Bad<const Unused=" ++ toString n ++ "> { }"
    needRootWordRefusal s!"unused default {n}" (parseEntryUnit "Bad.Wrela" inactive.toUTF8)
    let active := s!"root import \"Word.Wrela\" as Word<{n},0>;"
    needRootWordRefusal s!"overflow argument {n}" (parseEntryUnit "Bad.Wrela" active.toUTF8)
    let dormant := s!"root import \"Word.Wrela\" as Word<1,{n}>;"
    needRootWordRefusal s!"dormant argument {n}" (parseEntryUnit "Bad.Wrela" dormant.toUTF8)
  let alias := "root world Bad<const Flag=4294967297> { step visible()->i32 { if Flag==1 {1} else {0} } }"
  needRootWordRefusal "overflow raw default in standalone route"
    (parseStandaloneEntry "Bad.Wrela" alias.toUTF8)

  let .template path decl flat := word | throw (IO.userError "missing actual template")
  let md := {decl with params := decl.params.map fun p =>
    if p.name == "Unused" then {p with defaultNat := some 4294967297} else p}
  needRootWordRefusal "directly supplied overflowing inactive default"
    (closeEntry path [.template path md flat])
  needRootWordRefusal "a valid selector may not conceal an overflowing authored default"
    (closeEntry "Max.Wrela" [maximum,.template path md flat])
  let .select selectPath imp := maximum | throw (IO.userError "missing actual selector")
  let invalidSelector := EntryUnit.select selectPath {imp with args := [.natArg 1,.natArg 4294967297]}
  needRootWordRefusal "directly supplied overflowing unused selector"
    (closeEntry selectPath [invalidSelector,word])

  -- Scope this contract to explicit root capabilities; ordinary module
  -- semantics and their existing natural constant uses are unchanged.
  let moduleWorld ← parse "Wide.Wrela" "module world Wide<const K=4294967297> { }"
  let legacy ← link "Wide.Wrela" [moduleWorld]
  demand (legacy.name == "Wide") "root word admission disturbed ordinary module world"

def main : IO Unit := do
  rootWordChecks
  let addr ← parse "adder.Wrela" helpers 3000
  let rootBase := 1000
  let item ← parse "Solar.Wrela" template rootBase
  let selectedSource := "root import \"Solar.Wrela\" as Solar<4,7>;"
  let selection ← parse "Selected.Wrela" selectedSource 6000
  let asDefault ← parse "Default.Wrela" "root import \"Solar.Wrela\" as Solar<0,3>;"
  demand (item.unit.modules.isEmpty) "root-only template exposed via raw module namespace"
  demand (item.requests.map (·.path) == ["adder.Wrela","adder.Wrela"])
    "valid distinct body aliases did not request their shared module"
  demand (selection.requests.map (·.path) == ["Solar.Wrela"])
    "selector requested missing/wrong/duplicate primary dependency"
  demand (selection.unit.modules.isEmpty) "selector made visible as an implicit regular module"

  let legacy ← parse "Legacy.Wrela" ordinaryDefault
  let legacySelected ← parse "PlainSelected.Wrela" ordinarySelected
  let known ← link "Legacy.Wrela" [legacy,addr]
  let knownSelected ← link "PlainSelected.Wrela" [legacySelected,addr]
  let direct ← link "Solar.Wrela" [item,addr]
  let off ← link "Default.Wrela" [asDefault,item,addr]
  let on ← link "Selected.Wrela" [selection,item,addr]
  checkArm direct known 5
  checkArm off known 5
  checkArm on knownSelected 13
  demand (on.eraseSpans != off.eraseSpans) "non-default tuple ignored"
  -- Provenance of selected declarations is still the authored template, not selector.
  let found := on.items.findSome? fun it => match it with
    | .fieldDecl f => if f.name == "amount" then some f.span else none
    | _ => none
  let some span := found | throw (IO.userError "missing bound physical field")
  let expected := rootBase + prefixSize template "field amount"
  demand (span.byteStart == expected && span.byteEnd > expected && span.byteEnd < 6000)
    "field span is rendered/shifted/selector-relative instead of original template bytes"

  for key in ["nested/Lab.Wrela", "../Lab.Wrela", "/Lab.Wrela", ".Wrela", "Lab.other.Wrela", "Lab.wrela"] do
    parseBad s!"root import \"{key}\" as Solar<0,3>;"

  -- Syntactic-only alternatives. Old ordinary syntax remains independent.
  for bad in [
      "root import \"Solar.Wrela\" as Solar<>;",
      "root import \"Solar.Wrela\" as Solar;",
      "root import \"Solar.Wrela\" as Solar<0,3>; world Extra {}",
      "root import \"Solar.Wrela\" as Solar<0,3>; import \"adder.Wrela\" as More<2>;",
      "root import \"Solar.Wrela\" as Solar<0,3>; root import \"Solar.Wrela\" as Solar<4,7>;",
      "root import \"Solar.Wrela\" as Solar<0,3>; module Shadow {}",
      "import \"adder.Wrela\" as More<2>; root import \"Solar.Wrela\" as Solar<0,3>;",
      "import \"adder.Wrela\" as More<2>; root world Solar<const Site=0> {}",
      "root world Solar<const Site=0> {} world Extra {}",
      "root world Solar<const Site=0> {} module Shadow {}",
      "root world Solar<const Site=0> {} import \"adder.Wrela\" as Other<2>;",
      "root world Solar<const Site=0, const Site=1> {}",
      "root world Solar<const Site> {}",
      "world Solar<const Site=0> {}"
    ] do parseBad bad

  -- Reject selection unless all literal arguments and exact world name match.
  for bad in [
      "root import \"Solar.Wrela\" as Other<0,3>;",
      "root import \"Solar.Wrela\" as Solar<0>;",
      "root import \"Solar.Wrela\" as Solar<0,3,8>;",
      "root import \"Solar.Wrela\" as Solar<i32,3>;",
      "root import \"Solar.Wrela\" as Solar<Unbound,3>;",
      "root import \"Missing.Wrela\" as Solar<0,3>;",
      "root import \"Selected.Wrela\" as Solar<0,3>;"
    ] do rejectLinked bad [item,addr,selection]

  let ordinaryModule ← parse "Module.Wrela" "module Solar<const Site> {}"
  let aliasedWorld ← parse "Aliased.Wrela" "module world Solar<const Site=0> {}"
  let plainWorld ← parse "Plain.Wrela" "world Solar {}"
  for forbidden in ["Module.Wrela","Aliased.Wrela","Plain.Wrela"] do
    rejectLinked s!"root import \"{forbidden}\" as Solar<1>;" [ordinaryModule,aliasedWorld,plainWorld]

  let aliasesRoot ← parse "OldAlias.Wrela" "import \"Solar.Wrela\" as Test<0,3>; world Old {}"
  let aliasesSelector ← parse "OldSelectorAlias.Wrela"
    "import \"Selected.Wrela\" as Test; world Old {}"
  needRefusal "ordinary alias introduced a root-only template"
    (closeEntry "OldAlias.Wrela" [aliasesRoot,item,addr])
  needRefusal "ordinary alias introduced a selector"
    (closeEntry "OldSelectorAlias.Wrela" [aliasesSelector,selection,item,addr])
  -- Identical duplicates are enough to discriminate graph ambiguity rejection.
  needRefusal "duplicate supplied template path"
    (closeEntry "Selected.Wrela" [selection,item,item,addr])
  needRefusal "duplicate supplied helper path"
    (closeEntry "Selected.Wrela" [selection,item,addr,addr])
  needRefusal "duplicate supplied selector/entry path"
    (closeEntry "Selected.Wrela" [selection,selection,item,addr])

  -- Existing module-world and ordinary alias composition remains available.
  let oldUser ← parse "OldUser.Wrela" "import \"Aliased.Wrela\" as Existing<9>; world Old {}"
  let stillRunnable ← link "OldUser.Wrela" [oldUser,aliasedWorld]
  demand (stillRunnable.name == "Old") "running new selector disturbed ordinary module world"

  -- Full admission still checks dormant source if a literal choice is known.
  let broken ← parse "Broken.Wrela" r#"
root world Broken<const Site=0> {
  step bad()->i32 { if Site == 0 { 1 } else { missing() } }
}
"#
  let brokenSelect ← parse "BrokenSelect.Wrela" "root import \"Broken.Wrela\" as Broken<0>;"
  let brokenLinked ← link "BrokenSelect.Wrela" [brokenSelect,broken]
  needRefusal "default root inhibits checking ill-typed alternate source" (elabDeclProg brokenLinked)

  -- Distinct authored explicit tuples can intentionally flatten identically.
  -- The link receipt's original selector/template/dependency inputs, not the
  -- canonical output alone, must carry provenance for these.
  let stamp ← parse "Stamp.Wrela" "root world Stamp<const Unused=0> { }"
  let stampOne ← parse "StampOne.Wrela" "root import \"Stamp.Wrela\" as Stamp<1>;"
  let stampTwo ← parse "StampTwo.Wrela" "root import \"Stamp.Wrela\" as Stamp<2>;"
  let p1 ← link "StampOne.Wrela" [stampOne,stamp]
  let p2 ← link "StampTwo.Wrela" [stampTwo,stamp]
  demand (declRenderBytes p1 0 == declRenderBytes p2 0)
    "shape-identical roots unexpectedly encoded selector-level metadata inside program text"
  IO.println "Root-only entry: defaults, full tuple, lexical scope, exact world/layout/state, source span provenance, non-importability and refusal controls passed."
