/- Checked importer regression. Run from spec/:
     lake env lean -j1 --run WrelaModuleWorldDefaultsSmoke.lean
   The bundled CLI route also runs the non-parameterized compatibility cases. -/
import WrelaLang.DeclSpanParse
import WrelaLang.DeclModule
import WrelaLang.DeclEval
import WrelaLang.CartridgeManifest

open WrelaCore WrelaLang

private def need (ok : Bool) (why : String) : IO Unit :=
  unless ok do throw (IO.userError s!"module-world defaults: {why}")

private def check (stage : String) : CheckM α → IO α
  | .ok x => pure x
  | .error d => throw (IO.userError s!"{stage}: {d.code}: {d.message}")

private def parse (path src : String) : IO SourceUnit := do
  return (← check path (declSpanParseUnit path src.toUTF8)).1

private def allocate (u : SourceUnit) (deps : List SourceUnit)
    : IO (TypedDeclProg × SoaLayout) := do
  let p ← check "closure" (monomorphizeWorld {entryPath := u.path, units := u :: deps})
  let tp ← check "typing" (elabDeclProg p)
  let some l := buildSoaLayout tp | throw (IO.userError "missing default ABI")
  return (tp,l)

private def baseline : String := r#"
module world Device {
  import "dep" as Add<3>;
  index Cell = fin(1);
  clock fast = @1x;
  field amount[Cell] : i32 = 5 @world;
  step add(v:i32)->i32 { Add__sum(v) }
  dynamics tick @fast (locality: 0,rewind: none) {
    for c:Cell { store amount[c] = add(amount[c]); }
  }
}
"#

private def template : String := r#"
module world Device<const Limit=3, const Shape=1> {
  import "dep" as Add<Limit>;
  index Cell = fin(1);
  clock fast = @1x;
  field amount[Cell] : i32 = 5 @world;
  step add(v:i32)->i32 { let Limit=v; Add__sum(Limit) + (Shape-1) }
  dynamics tick @fast (locality: 0,rewind: none) {
    for c:Cell { store amount[c] = add(amount[c]); }
  }
}
"#

def main : IO Unit := do
  let dep ← parse "dep" "module Addend<const N> { step sum(v:i32)->i32 { v+N } }"
  let stock ← parse "stock" baseline
  let model ← parse "model" template
  let (base,bl) ← allocate stock [dep]
  let (direct,dl) ← allocate model [dep]
  let bm := cartridgeManifestCodec.encode (buildCartridgeManifest base bl)
  let dm := cartridgeManifestCodec.encode (buildCartridgeManifest direct dl)
  need (bm == dm) "standalone changed the exact old manifest"
  let mut left := initDeclMem base bl
  let mut right := initDeclMem direct dl
  for after in [0,1,2,3] do
    need (left.state == right.state && left.input == right.input && left.output == right.output)
      s!"standalone layout/state changed after {after} ticks"
    need (readColU32 dl right "field.amount" 0 == 5+3*after) "default or shadowed binding ignored"
    left := (evalDeclStep base bl left).1
    right := (evalDeclStep direct dl right).1

  let host ← parse "host" r#"
     import "model" as Default;
     import "model" as Override<7,3>;
     world Pair { }"#
  let (pair,pl) ← allocate host [dep,model]
  let mut st := initDeclMem pair pl
  for after in [0,1,2,3] do
    need (readColU32 pl st "field.Default__amount" 0 == 5+3*after) "default import lost qualification or forwarding"
    need (readColU32 pl st "field.Override__amount" 0 == 5+9*after) "explicit overrides lost qualification or forwarding"
    st := (evalDeclStep pair pl st).1

  for (fragment, code) in [
      ("module world Bad<> {}", "E2003"),
      ("module world Bad<const A=1,> {}", "E2003"),
      ("module world Bad<const A> {}", "E2003"),
      ("module world Bad<type A=i32> {}", "E2003"),
      ("module world Bad<const A=1, const A=2> {}", "E2003"),
      (r#"import "dep" as D<Limit>; module world Bad<const Limit=3> {}"#, "E2003"),
      ("world Private<const A=1> {}", "E1002")] do
    let .error d := declSpanParseUnit "invalid" fragment.toUTF8 |
      throw (IO.userError s!"unexpected acceptance: {fragment}")
    need (d.code == code) s!"wrong error: {d.code} (expected {code})"
  for fragment in [
      r#"import "model" as Broken<0>; world Reject {}"#,
      r#"import "model" as Broken<i32,0>; world Reject {}"#] do
    let malformed ← parse "host" fragment
    let .error d := monomorphizeWorld {entryPath := "host",units := [malformed, model,dep]} |
      throw (IO.userError "partial or wrong-kind override admitted")
    need (d.code == "E2003") s!"wrong override diagnostic: {d.code}"

  let privateWorld ← parse "private" "world Private {}"
  let illegal ← parse "host" r#"import "private" as Hidden; world Reject {}"#
  let .error err := monomorphizeWorld {entryPath := "host",units := [illegal,privateWorld]} |
    throw (IO.userError "ordinary private world escaped entry scope")
  need (err.code == "E2001") "plain-world import refusal changed"

  let invalid ← parse "invalid" r#"
    module world Invalid<const Mode=0> {
      step reading()->i32 { if Mode==0 { 1 } else { missing() } }
    }"#
  let override ← parse "host" r#"import "invalid" as Broken<1>; world Reject {}"#
  for (entry,deps) in [(invalid, []),(override,[invalid])] do
    let closed ← check "must close before checker" (monomorphizeWorld {entryPath := entry.path, units := entry :: deps})
    need (!(elabDeclProg closed).isOk) "constant configuration bypassed typechecking a source branch"
  let unused ← parse "unused" "module Template<const Mode> { step reading()->i32 { missing() } }"
  let _: TypedDeclProg × SoaLayout ← allocate stock [dep,unused]
  IO.println "Module-world defaults: exact ABI/state, disjoint override transitions, lexical and admission controls passed."
