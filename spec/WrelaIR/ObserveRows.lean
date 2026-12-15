/- A bounded horizontal strip for checking large display targets.
   The cache lives only within one row or one strip. It never contains
   pixels from another pose, program or state. -/
import WrelaIR.ObserveRun

namespace WrelaIR.Observation.Rows
open WrelaCore WrelaLang

def following {K : Type} [DecidableEq K] (key : Nat → K) (sample : Nat → List UInt8)
    (prev : Nat) (saved : List UInt8) : List Nat → List UInt8
  | [] => []
  | i :: tail =>
    let pixel := if key i = key prev then saved else sample i
    pixel ++ following key sample i pixel tail

def reuse {K : Type} [DecidableEq K] (key : Nat → K) (sample : Nat → List UInt8) :
    List Nat → List UInt8
  | [] => []
  | i :: rest =>
    let value := sample i
    value ++ following key sample i value rest

def horizontal (w x : Nat) : Int :=
  Film.horizontal w x

/-- Miss colors depend on the original scanline even where the
    quantized direction is identical. Include all three sky quotients. -/
def vertical (h y : Nat) : Int × Int × Int × Int :=
  (Film.vertical h y,
   (y : Int)*32 / ((max 1 h : Nat) : Int), (y : Int)*48 / ((max 1 h : Nat) : Int),
   (y : Int)*96 / ((max 1 h : Nat) : Int))

def row (sdf : Int → Int → Int → Int) (pose : Pga16Motor)
    (w h y : Nat) : List UInt8 :=
  let (ox,oy,oz) := pose.applyPoint 0 0 (-1024)
  reuse (horizontal w) (fun x => shadePixelExact sdf pose ox oy oz w h x y) (List.range w)

def read (p : ParProg) (t : ObserveTarget) (start count : Nat) : List UInt8 :=
  let sdf := resolveObserveSdf p.prog t.shapeName
  reuse (vertical t.height) (row sdf t.pose t.width t.height) (List.range' start count)

def strip (p : ParProg) (t : ObserveTarget) (c : ScanoutCert)
    (start count : Nat) : Option ByteArray := do
  let .humanScanout .. := t | none
  guard (checkScanoutCert p t c && c.tolerance == 0 && count > 0 &&
    start+count ≤ c.height && count*c.width ≤ 262144)
  return ofBytesList (read p t start count)

end WrelaIR.Observation.Rows
