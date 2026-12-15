/- Validate the actual operand chain of every read feeding a line tile.
   The checker follows register identities through value numbering. It does
   not trust a claimed radius, the width of the loop or the source term. -/
import WrelaIR.WordGraph

namespace WrelaIR.LineAccess

inductive Expr where
  | lit (v : Nat)
  | center
  | digit
  | bin (op : WordBin) (x y : Expr)
  | select (c x y : Expr)

def matchesAt (ops : Array WordOp) : Expr → Nat → Bool
  | .lit v, i => decide (ops[i]? = some (.literal v))
  | .center, i => decide (ops[i]? = some .lane)
  | .digit, i => decide (ops[i]? = some (.axis 0))
  | .bin op x y, i =>
    match ops[i]? with
    | some (.binary k false a b) => decide (k = op) && matchesAt ops x a && matchesAt ops y b
    | _ => false
  | .select c x y, i =>
    match ops[i]? with
    | some (.choose f a b) => matchesAt ops c f && matchesAt ops x a && matchesAt ops y b
    | _ => false

def clippedTap (n r : Nat) : Expr :=
  let raw := Expr.bin .sub (.bin .add .center .digit) (.lit r)
  let tap := Expr.select (.bin .lt raw (.lit n)) raw .center
  .bin .add (.lit 0) (.bin .mul tap (.lit 1))

def allowed (ops : Array WordOp) (n r : Nat) : WordOp → Bool
  | .lane | .literal .. | .axis 0 | .load .. | .binary .. | .choose .. => true
  | .gather _ i => matchesAt ops .center i || matchesAt ops (clippedTap n r) i
  | _ => false

def valid (g : WordRegion) : Bool :=
  let r := g.width / 2
  let ops := g.ops.toArray
  g.card > 256 && g.card < 2^28 && g.axes == 1 && r > 0 && r ≤ 3 &&
    g.width == 2*r+1 && g.writes.all (fun w => w.2 < ops.size) &&
    g.ops.zipIdx.all (fun (op,i) =>
      allowed ops g.card r op && (WordRegion.operands op).all (· < i))

end WrelaIR.LineAccess
