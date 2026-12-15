/- Shared integer range analysis of resolved shape expressions. -/
import WrelaLang.DeclEval

namespace WrelaIR.WordRegion
open WrelaLang

abbrev resolveShape := resolveShapeDecl

def rotorFactor (x y z s : Int) :=
  max 1 (Nat.gcd (Nat.gcd x.natAbs y.natAbs) (Nat.gcd z.natAbs s.natAbs))

def shapeRotor (x y z s : Int) : Pga16Motor :=
  let g := rotorFactor x y z s
  { s := s/g, b23 := x/g, b31 := y/g, b12 := z/g, tx := 0, ty := 0, tz := 0 }

def distanceBound (bound : Nat) : ShapeExpr → Option Nat
  | .sphereS _ r => do
    guard (bound ≤ 1048576 && r ≤ 1048576)
    return max (2*bound) r
  | .boxS _ a b c => do
    let limit := max bound (max a (max b c))
    guard (limit ≤ 1048576)
    return limit
  | .moveS _ p x y z => distanceBound (bound + max x.natAbs (max y.natAbs z.natAbs)) p
  | .repS _ p a b c => do
    guard (bound ≤ 1048576 && max a (max b c) ≤ 1048576)
    distanceBound bound p
  | .rotorS _ p x y z s => do
    let n := (shapeRotor x y z s).rotNormSq.toNat
    guard (n ≤ 2147483647 && 3 * max 1 n * bound ≤ 2147483647)
    distanceBound (3*bound) p
  | .unionS _ a b | .interS _ a b | .diffS _ a b => do
    return max (← distanceBound bound a) (← distanceBound bound b)
  | .varS .. => none

end WrelaIR.WordRegion
