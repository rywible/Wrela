/- Fixed-width representation for integral sensitivities. Reconstruction is
   checked against every residue. It is unique only in the open centered range. -/
import Std

namespace WrelaIR.Residue

def basis : List Nat :=
  [65521, 65519, 65497, 65479, 65449, 65447, 65437, 65423,
   65419, 65413, 65407, 65393, 65381, 65371, 65357, 65353,
   65327, 65323, 65309, 65293, 65287, 65269, 65267, 65257,
   65239, 65213, 65203, 65183, 65179, 65173, 65171, 65167]

def modulus := basis.prod

def fold16 (d z : Nat) := z % 65536 + d * (z / 65536)
def narrow (p z : Nat) := if z ≥ p then z - p else z
def reduce (p z : Nat) :=
  let f := fold16 (65536-p)
  narrow p (f (f (f z)))

def sub (p x y : Nat) := (if x < y then x + p else x) - y
def add (p x y : Nat) := narrow p (x+y)
def mul (p x y : Nat) := reduce p (x*y)
def signed (p z : Nat) :=
  let d := 65536 - p
  let x := reduce p z
  if z ≥ 2147483648 then sub p x (reduce p (d * d)) else x

def Independent : List Nat → Bool
  | [] => true
  | p :: ps => 65025 ≤ p && p < 65536 && p.gcd ps.prod == 1 && Independent ps

def Fits (z : Int) : Prop := 2 * z.natAbs < modulus

def encode (z : Int) : List Nat := basis.map fun (p : Nat) => (z % p).toNat

/-- Multiply the basis cofactors by inverses from the extended Euclidean algorithm. -/
private def bezout : Nat → Nat → Nat → Int × Int
  | 0, _, _ => (0,0)
  | f + 1, m, p =>
    if p == 0 then (1,0)
    else
      let (a,b) := bezout f p (m % p)
      (b, a - (m / p : Nat) * b)

def weight (p : Nat) : Nat :=
  let m := modulus / p
  m * (((bezout 40 m p).1 % (p : Int)).toNat)

def weights := basis.map weight

def decode (rs : List Nat) : Option Int :=
  let h := ((rs.zipWith (· * ·) weights).sum % modulus : Nat)
  let z := if 2*h < modulus then (h : Int) else (h : Int) - modulus
  if 2 * z.natAbs < modulus && encode z == rs then some z else none

end WrelaIR.Residue
