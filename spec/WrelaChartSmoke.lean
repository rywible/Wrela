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

private def intervalWidth (a b : Int) : Int :=
  max 0 (min (a+512) (b+512) - max (a-512) (b-512))

private theorem supportedAdjacent (u : Int) (lo : 0 ≤ u) (hi : u < 1024) :
    intervalWidth u 0 = 1024-u ∧ intervalWidth u 1024 = u := by
  unfold intervalWidth
  omega

private theorem noOuterOverlap (u cell : Int) (lo : 0 ≤ u) (hi : u < 1024)
    (outside : cell < 0 ∨ 1 < cell) : intervalWidth u (cell*1024) = 0 := by
  unfold intervalWidth
  omega

-- A geometric overlap is between positive-area parts of one footprint.
-- No mass/height association is implied, and no second chart owns it.
private theorem overlap_area (u v : Int) :
    (1024-u)*(1024-v) + u*(1024-v) + (1024-u)*v + u*v = 1048576 := by
  rw [Int.add_assoc ((1024-u)*(1024-v) + u*(1024-v)) ((1024-u)*v) (u*v)]
  rw [← Int.add_mul (1024-u) u (1024-v), ← Int.add_mul (1024-u) u v, ← Int.mul_add]
  have zu : 1024-u+u = 1024 := by omega
  have zv : 1024-v+v = 1024 := by omega
  rw [zu,zv]
  rfl

private def overlapFixture : String := r#"
import "std/world_regions.Wrela" as Chart;
world ChartOverlap {
  index Probe = fin(1);
  clock fast = @1x;
  field center_x[Probe] : i32 = 0;
  field center_z[Probe] : i32 = 0;
  field width[Probe] : i32 = 64;
  field height[Probe] : i32 = 64;
  field overlap[Probe] : fiber8<i32> = 0;
  dynamics project @fast (locality: 0, rewind: none) {
    for p: Probe {
      store overlap[p] = Chart__chart_overlap_q20(center_x[p], center_z[p], width[p], height[p]);
    }
  }
}
"#

-- Independent interval intersection, not a second point-nearest chart.
-- Cases are small; enumerating all receiver cells lets the test reject
-- loss, duplicate addresses, an accidental clamped edge and aliasing.
private def intervalCover (x z w h : Int) : List (Int × Int) := Id.run do
  if w < 1 || h < 1 || w > 128 || h > 128 then return []
  let mut covered := []
  for r in [:h.toNat] do
    let dz := intervalWidth z (Int.ofNat r * 1024)
    for c in [:w.toNat] do
      let dx := intervalWidth x (Int.ofNat c * 1024)
      if dx*dz > 0 then covered := covered ++ [(Int.ofNat r * w + Int.ofNat c,dx*dz)]
  if (covered.map Prod.snd).sum == 1048576 then return covered else return []

private def checkOverlap (lib : String) : IO Unit := do
  let (p,l,rs) ← compile lib overlapFixture
  let boot := initDeclMem p l
  let examples : List (Int × Int × Int × Int) := [
    (27085,60416,64,64), -- measured centre offset: 563/461 in X, aligned in Z
    (0,0,1,1), (0,1,1,1), (1,0,1,1), (-1,0,1,1),
    (512,512,2,2), (1023,1023,2,2), (1024,1024,2,2), (1025,1024,2,2),
    (1231,537,8,4), (1023,2049,8,4), (3072,122,8,4),
    (65536,-1,64,64), (64512,64512,64,64), (64513,64512,64,64),
    (0,0,0,64), (0,0,64,0), (7,8,32769,64)]
  for (x,z,w,h) in examples do
    let fields := [("center_x",x),("center_z",z),("width",w),("height",h)]
    let before := fields.foldl
      (fun m (name,val) => writeColU32 l m ("field." ++ name) 0 (val % (2^32)).toNat) boot
    let expected := (evalDeclStep p l before).1
    let .ok actual := WordRegion.executeSchedule rs before
      | throw (IO.userError "chart overlap region execution")
    demand (expected.state == actual.state && expected.input == actual.input && expected.output == actual.output)
      s!"chart overlap evaluator disagreement at {x}/{z}"
    let .fiber8V lanes := readSoaVal 8 [] l actual "field.overlap" (.fiber8 .i32) 0
      | throw (IO.userError "chart overlap ABI missing")
    let (addresses,areas) := (lanes.take 4,lanes.drop 4)
    let got := (List.zip addresses areas).filter fun q => q.2 > 0
    let want := intervalCover x z w h
    demand (got == want && (List.zip addresses areas).all fun (a,b) =>
      if b == 0 then a == -1 else b > 0 && a >= 0)
      s!"finite chart footprint at {x}/{z}/{w}/{h}: {lanes}, expected {want}"
    if x == 27085 then
      demand (got == [(3802,576512),(3803,472064)])
        "a whole-cell nearest mapping hid the actual survey's fractional split"
  let nearest := "Chart__chart_overlap_q20(center_x[p], center_z[p], width[p], height[p])"
  demand ((overlapFixture.splitOn nearest).length == 2) "missing whole-cell mutation site"
  let mutant := overlapFixture.replace nearest
    "pack8_i32(Chart__chart_nearest(center_x[p],width[p]) + width[p] * Chart__chart_nearest(center_z[p],height[p]), -1,-1,-1, 1048576,0,0,0)"
  let (q,k,qs) ← compile lib mutant
  let overwritten := writeColU32 k (initDeclMem q k) "field.center_x" 0 27085
  let overwritten := writeColU32 k overwritten "field.center_z" 0 60416
  let .ok bad := WordRegion.executeSchedule qs overwritten
    | throw (IO.userError "whole-cell mutant did not execute")
  let .fiber8V vals := readSoaVal 8 [] k bad "field.overlap" (.fiber8 .i32) 0
    | throw (IO.userError "whole-cell mutant lost overlap result")
  demand ((vals.drop 4).sum == 1048576)
    "the whole-cell mutant should mask its geometry error behind conserved total"
  demand ((List.zip (vals.take 4) (vals.drop 4) |>.filter (·.2 > 0)) != intervalCover 27085 60416 64 64)
    "whole-cell nearest ownership silently passed the measured overlap control"
  IO.println "WorldRegions survey overlap: 18 compiled area/finite-edge controls, exact total and complete WordRegion parity; conservation alone misses whole-cell alias."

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
  checkOverlap lib
  IO.println "WorldRegions chart: matched boundary samples, slope controls and exact WordRegion parity."
