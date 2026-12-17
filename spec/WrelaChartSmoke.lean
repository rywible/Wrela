/- W2 chart sampling: run from spec/ with
     lake env lean -j1 --run WrelaChartSmoke.lean
   Uses the same WorldRegions steps as BrowserWalk and checks the actual
   DeclEval and lowered WordRegion transitions. It does not render pixels. -/
import WrelaLang.DeclSpanParse
import WrelaLang.DeclModule
import WrelaLang.DeclEval
import WrelaIR.WordRegion
import WrelaIR.WordEval

open WrelaCore WrelaLang WrelaIR

private def demand (ok : Bool) (message : String) : IO Unit :=
  unless ok do throw (IO.userError s!"chart: {message}")

private def checked (result : CheckM α) : IO α :=
  match result with
  | .ok a => pure a
  | .error d => throw (IO.userError s!"chart: {d.code}: {d.message}")

-- Exact closed-axis model under the Wrela callers' signed coordinate /
-- side bound. The final interval uses phase 1024 at its high endpoint.
private theorem closedAxis (coord side : Int) (hside : 2 ≤ side) :
    let q := min (max coord 0) ((side - 1) * 1024)
    let i := min (q / 1024) (side - 2)
    0 ≤ i ∧ i + 1 < side ∧ 0 ≤ q - i * 1024 ∧ q - i * 1024 ≤ 1024 := by
  dsimp
  omega

private def fixture : String := r#"
import "std/world_regions.Wrela" as Chart;
world ChartBoundary {
  index Samples = fin(1);
  clock fast = @1x;
  field xq[Samples] : i32 = 0;
  field zq[Samples] : i32 = 0;
  field coordinate[Samples] : i32 = 0;
  field up_normal[Samples] : i32 = 0;
  field nearest[Samples] : i32 = 0;

  // A linear height ruler expressed as bilerp on the two x-axis samples.
  step surface(x: i32) -> i32 {
    let i = Chart__chart_origin(x, 64);
    let u = Chart__chart_phase(x, 64);
    let low = i * 1024;
    let high = low + 1024;
    ((1024-u)*low + u*high) >> 10
  }
  dynamics sample @fast (locality: 0, rewind: none) {
    for p: Samples {
      let x = xq[p];
      let z = zq[p];
      store coordinate[p] = surface(x);
      store up_normal[p] = surface(x+32) - surface(x-32);
      store nearest[p] = Chart__chart_nearest(x,64) + Chart__chart_nearest(z,64)*64;
    }
  }
}
"#

private def compile (lib source : String) : IO (TypedDeclProg × SoaLayout × List WordRegion) := do
  let (root, _) ← checked (declSpanParseUnit "fixture" source.toUTF8)
  let (dep, _) ← checked (declSpanParseUnit "std/world_regions.Wrela" lib.toUTF8 (source.utf8ByteSize + 1))
  let program ← checked (monomorphizeWorld {entryPath := root.path, units := [root, dep]})
  let p ← checked (elabDeclProg program)
  let some l := buildSoaLayout p | throw (IO.userError "chart fixture layout")
  let rs ← checked (WordRegion.lowerProgram (lowerToParIR p l))
  return (p,l,rs)

private def sample (p : TypedDeclProg) (l : SoaLayout) (rs : List WordRegion)
    (x z : Int) : IO (Int × Int × Int) := do
  let m := writeColU32 l (initDeclMem p l) "field.xq" 0 (x % (2^32)).toNat
  let m := writeColU32 l m "field.zq" 0 (z % (2^32)).toNat
  let eager := (evalDeclStep p l m).1
  let .ok scheduled := WordRegion.executeSchedule rs m
    | throw (IO.userError "chart region execution")
  demand (eager.state == scheduled.state && eager.input == scheduled.input && eager.output == scheduled.output)
    s!"reference / region disagreement at ({x}, {z})"
  let read (name : String) := fromTwosComp .i32 (readColU32 l eager ("field." ++ name) 0)
  return (read "coordinate", read "up_normal", read "nearest")

def main : IO Unit := do
  let lib ← IO.FS.readFile "../cartridges/std/world_regions.Wrela"
  let (p,l,rs) ← compile lib fixture
  for (x,z,h,n,site) in [
      (-1024,1024,0,0,64), (-1,1024,0,31,64), (0,1024,0,32,64),
      (1023,1024,1023,64,65), (1024,1024,1024,64,65),
      (64000,64512,64000,64,4095), (64511,64512,64511,33,4095),
      (64512,64512,64512,32,4095), (65536,64512,64512,0,4095)] do
    let got ← sample p l rs x z
    demand (got == (h,n,site)) s!"wrong sample at ({x},{z}): {got}"
  let oldPhase := "let u = Chart__chart_phase(x, 64);"
  demand ((fixture.splitOn oldPhase).length == 2) "mutation anchor changed"
  let mutant := fixture.replace oldPhase "let u = x & 1023;"
  let (q,k,qs) ← compile lib mutant
  let (backstep,n,_) ← sample q k qs 64512 64512
  demand (backstep == 63488 && n == -960)
    "wrapping the phase did not reproduce the old jump and slope reversal"
  let oldNearest := "Chart__chart_nearest(x,64) + Chart__chart_nearest(z,64)*64"
  demand ((fixture.splitOn oldNearest).length == 2) "nearest mutation anchor changed"
  let (r,a,ars) ← compile lib (fixture.replace oldNearest "((x+512)>>10) + ((z+512)>>10)*64")
  let (_,_,spilled) ← sample r a ars (-1024) 1024
  demand (spilled == 63) "flattening first did not reproduce the adjacent-row alias"
  IO.println "WorldRegions chart: matched boundary samples, slope controls and exact WordRegion parity."
