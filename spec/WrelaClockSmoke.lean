import WrelaVerify.ClockWire

open WrelaVerify.TimeBridge

def assertClock (p : Bool) (why : String) : IO Unit := do
  unless p do throw (IO.userError why)

def smoke : IO Unit := do
  let rates := [3,1,3,1,3,1].map (·*one)
  let mut c : Credit := ⟨0,1⟩
  let mut intervals := []
  for g in rates do
    let (dt,next) := batch c g 1
    intervals := dt::intervals
    c := next
  assertClock (intervals.reverse == [16666,50000,16667,50000,16667,50000] &&
    c == ⟨0,1⟩ && runCredit 3 0 rates == (200000,0)) "credit carry"
  assertClock (!covers 3 ⟨1,7⟩ && covers 21 ⟨1,7⟩ &&
    runCredit 21 (units 21 ⟨1,7⟩) rates == (200000,3)) "missing entry denominator"
  assertClock (batch ⟨0,1⟩ (2^32-1) 1 == (0,reduce C (2^32-1))) "maximum rate"
  let some head := Wire.header "1 0 24000000 1 1200000 50000 0 0 2147483647 3 196608 2"
    | throw (IO.userError "clock header")
  let a := "0 400000 16666 196608 0 16666 2 3 0 400000"
  let gap := "2 400000 400001 196608 0"
  let b := "0 800001 16667 196608 0 33333 1 3 0 800001"
  let valid := [a,gap,b]
  assertClock ((Wire.check head valid).isSome) "24 MHz positive"
  assertClock ((Wire.check head [a,gap,b.replace "800001 16667" "800002 16667" |>.replace "3 0 800001" "3 1 800001"]).isSome)
    "one-count late completion"
  let mutations := [
    [a,gap,b.replace "16667" "16668"],
    [a,gap,b.replace "800001" "399999"],
    [a,gap,b.replace "196608 0" "196608 1"],
    [a,gap,b.replace "1 3" "2 3"],
    [a,gap,b.replace "1 3" "2 6"],
    [a,gap,b.replace "3 0 800001" "3 1 800001"],
    [a,gap,b.replace "3 0 800001" "3 0 800000"],
    [a,gap,b.replace "196608 0" "196608 4294967296"],
    [a,gap,b.replace "196608 0" "0 0"],
    [a,gap,b.replace "800001 16667" "800002 16667"],
    [a,gap.replace "400001" "400000",b],
    [a,gap.replace "196608 0" "196608 1",b],
    [a,gap],
    [a,gap,b,b]]
  for rows in mutations do
    assertClock ((Wire.check head rows).isNone) s!"accepted altered clock {rows}"
  let bad := {head with law:={head.law with hzNum:=24000001}}
  assertClock ((Wire.check bad valid).isNone) "invalid oscillator"
  IO.println s!"{mutations.length+1} rejected time mutations"

def main (args : List String) : IO Unit := do
  smoke
  for file in args do
    let lines := (← IO.FS.readFile file).trimAsciiEnd.toString.splitOn "\n"
    let name :: rows := lines | throw (IO.userError "empty file")
    let some header := Wire.header name | throw (IO.userError "invalid header")
    let some s := Wire.check header rows | throw (IO.userError s!"invalid pace trace {file}")
    IO.println s!"{file} {s.ticks} verified steps, {s.gaps} paused counts"
