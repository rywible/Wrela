/- Check the private register views after all region rewrites. In particular
   a Walsh butterfly may reuse an earlier expression. Follow the references
   rather than assuming 24 fresh operations were appended. -/
import WrelaIR.WordBlocks

namespace WrelaIR.LaneCheck
open WordRegion

def stride (n : Nat) := 2^n
def plus (n i : Nat) := i / stride n % 2 == 0
def low (n i : Nat) := if plus n i then i else i - stride n

/-- A fixed, depth-three check from one root to its eight input leaves. -/
def wire (ops : Array WordOp) (inputs : List Nat) : Nat → Nat → Nat → Bool
  | 0, i, reg => inputs[i]? == some reg
  | n+1, i, reg =>
    match ops[reg]? with
    | some (.binary op false a b) =>
      let j := low n i
      decide (op = if plus n i then .add else .sub) && a < reg && b < reg &&
        wire ops inputs n j a && wire ops inputs n (j + stride n) b
    | _ => false

def transform (ops : Array WordOp) (b : LaneBlock) :=
  (List.range 8).all fun i =>
    b.outputs[i]?.any (wire ops b.inputs 3 i)

def arithmetic : WordOp → Bool
  | .literal n => n < 2^32
  | .binary .. | .choose .. => true
  | _ => false

/-- Each read belongs to the input view or an earlier slot of the same
    invocation. This excludes captures through a previous loop's locals. -/
def straight (inputs : List Nat) (start : Nat) : Nat → List WordOp → Bool
  | _, [] => true
  | i, op :: ops => arithmetic op &&
    (operands op).all (fun j => j < i && (start ≤ j || inputs.contains j)) &&
    straight inputs start (i+1) ops

def ranked (ops : Array WordOp) (b : LaneBlock) (k : Nat) : Bool :=
  let code := Ranking.compile k b.start b.inputs
  b.count == code.ops.length && b.outputs == code.out &&
    decide ((ops.extract b.start (b.start+b.count)).toList = code.ops) &&
    straight b.inputs b.start b.start code.ops

def views (b : LaneBlock) (src dst : ColRef) (input output : String) (n : Nat) :=
  src.ty == .i32 && dst.ty == .i32 && src.card == 8 && dst.card == n &&
    src.dom == dst.dom && src.blanket == dst.blanket &&
    src.colPrefix == b.path ++ "/" ++ input && dst.colPrefix == b.path ++ "/" ++ output

def bounds (ops : Array WordOp) (b : LaneBlock) :=
  !b.path.isEmpty && b.inputs.length == 8 && b.outputs.length == 8 &&
    b.start + b.count ≤ ops.size && b.inputs.all (· < b.start) &&
    b.outputs.all (· < b.start + b.count)

def check (ops : Array WordOp) (b : LaneBlock) :=
  bounds ops b && match b.op with
    | .parLinearOp .fwht ⟨"",0⟩ src dst =>
      views b src dst "input" "transform" 8 && transform ops b
    | .parTopK (.fin 8) k src dst =>
      0 < k && k ≤ 8 && views b src dst "scores" "winners" k && ranked ops b k
    | _ => false

def region (r : WordRegion) :=
  if r.blocks.isEmpty then true else r.blocks.all (check r.ops.toArray)

end WrelaIR.LaneCheck
