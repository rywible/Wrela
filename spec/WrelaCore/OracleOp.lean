/- The framed worker and generated host operation table share this order.
   Ordinal zero is reserved for replies. Unknown requests are rejected. -/
import WrelaCore.OracleFrame

namespace WrelaCore

inductive OracleOp where
  | Check | Inspect | Compile | Prove | LowerAdjoint | VerifyCert
  | EvaluateDecl | CompileEndToEnd | EvaluateAudit | RunV2 | Link
  | CrossCheckV2 | Scanout | CheckParV2 | ExplainV2 | PacketLens | ReplayGain
  deriving Repr, DecidableEq, BEq

namespace OracleOp

def order : List OracleOp :=
  [.Check,.Inspect,.Compile,.Prove,.LowerAdjoint,.VerifyCert,.EvaluateDecl,
   .CompileEndToEnd,.EvaluateAudit,.RunV2,.Link,.CrossCheckV2,.Scanout,
   .CheckParV2,.ExplainV2,.PacketLens,.ReplayGain]

def tag (op : OracleOp) : UInt8 := (order.idxOf op + 1).toUInt8

def ofTag (t : UInt8) : Option OracleOp :=
  if t == 0 then none else order[t.toNat-1]?

def dual : OracleOp → Bool
  | .Compile | .LowerAdjoint | .CompileEndToEnd => true
  | _ => false

def cached : OracleOp → Bool
  | .Check | .Inspect | .RunV2 | .CrossCheckV2 | .CheckParV2 => true
  | _ => false

theorem roundtrip (op : OracleOp) : ofTag op.tag = some op := by
  cases op <;> decide

theorem unique {a b : OracleOp} (eq : a.tag = b.tag) : a = b :=
  Option.some.inj ((roundtrip a).symm.trans ((congrArg ofTag eq).trans (roundtrip b)))

theorem ordered : order.Nodup := by decide

end OracleOp
end WrelaCore
