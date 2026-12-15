/- Finite specification of the switch panels. The trace test compares
   both the recovered terms and every observed response to this file.
   The kernel checks the mathematical functions, not the compiler. -/
import Std

namespace HiddenLaw

def lamp (id x : Nat) : Nat :=
  let a := x % 2
  let b := x / 4 % 2
  let c := x / 128 % 2
  let base := 53 ^^^ (99*a) ^^^ (17*b) ^^^ (201*c) ^^^ (42*a*b) ^^^ (151*b*c)
  match id with
  | 0 => base
  | 1 => 11 ^^^ (26 * (x/2%2)) ^^^ (213 * (x/16%2) * (x/64%2))
  | 2 => base ^^^ (77*a*b*c)
  | 3 => ((173*x + 71) ^^^ (x*x/8)) % 256
  | _ => base ^^^ (if x % 16 = 15 then 31 else 0)

-- Pairs are (required switch mask, byte to XOR). Newest comes first.
def baseTerms : List (Nat × Nat) :=
  [(132,151), (5,42), (128,201), (4,17), (1,99), (0,53)]

def terms : Nat → List (Nat × Nat)
  | 0 => baseTerms
  | 1 => [(80,213), (2,26), (0,11)]
  | 2 => (133,77) :: baseTerms
  | 3 => [(64,192), (32,32), (16,112), (8,224), (4,190), (2,230), (1,179), (0,71)]
  | _ => baseTerms

def predict (bank : List (Nat × Nat)) (x : Nat) : Nat :=
  bank.foldl (fun y term => if x &&& term.1 = term.1 then y ^^^ term.2 else y) 0

set_option maxHeartbeats 2000000

theorem recovered : ∀ i : Fin 3, ∀ x : Fin 256,
    predict (terms i.val) x.val = lamp i.val x.val := by decide +kernel

theorem repair_needed : predict baseTerms 133 ≠ lamp 2 133 := by decide +kernel
theorem exhausted : predict (terms 3) 3 ≠ lamp 3 3 := by decide +kernel
theorem unseen : predict (terms 4) 15 ≠ lamp 4 15 := by decide +kernel

-- Machine-readable witness for the cross-check against the actual run.
#eval (List.range 5).map fun i =>
  [(terms i).map fun p => 256 * p.2 + p.1, (List.range 256).map (lamp i)]

end HiddenLaw
