/- Compile requested Wrela sums into a read-only observer on a copy of the
   post-transition state. An affine sum is checked also over the integers,
   so a modular collision cannot satisfy this extra monitor. -/
import WrelaBackends.WordRegion

namespace WrelaBackends.Readout

open WrelaLang WrelaIR WrelaIR.WordRegion WrelaCore

structure Row where
  name : String
  expected : Option Nat
  period : Nat
  lanes : Nat
  registers : Nat
  value : List WasmInstrV2

/-- Only whole public i32 columns in the stated domain are readable. -/
def column (e : Env) (name : String) : Option Nat := do
  let some f := e.p.prog.env.findField name | none
  guard (f.blanket == .world && f.ty == .i32 && f.dom == e.dom)
  let some c := e.p.layout.findCol ("field." ++ name) | none
  guard (c.seg == .state && c.card == e.card && c.elemTy == .i32 && c.elemBytes == 4 &&
         c.elemMult == 1 && c.off % 4 == 0 && c.off ≥ 4 &&
         c.off + 4*e.card ≤ e.p.layout.memLayout.stateBytes)
  return c.off

/-- Absolute coefficient bound is independent of cancellations, including
    cancellation of two occurrences of the same column. -/
structure Linear where
  weight : Nat
  code : List WasmInstrV2

def linear (e : Env) : TypedExpr → Option Linear
  | .indexGet _ .i32 _ _ name dom (.var _ _ _ _ x) => do
    guard (x == e.lane && dom == e.dom)
    let off ← column e name
    return ⟨1,[.localGet 1,.i32Const 2,.i32Shl,.i32Load 2 off,.i64ExtendI32S]⟩
  | .binop _ .i32 _ _ .mul (.lit _ .i32 _ _ k) y => do
    guard (k < 2^31)
    let b ← linear e y
    -- Bound the child even when an outer coefficient vanishes.
    guard (b.weight * 2^31 < 2^63)
    return ⟨k*b.weight,b.code ++ [.i64Const k,.i64Mul]⟩
  | .binop _ .i32 _ _ op x y => do
    guard (op == .add || op == .sub)
    let a ← linear e x
    let b ← linear e y
    return ⟨a.weight+b.weight,a.code ++ b.code ++ [if op == .add then .i64Add else .i64Sub]⟩
  | _ => none

/-- Count a lane predicate. Never allow a hold, port, private load, effect
    or indexed access through a condition. -/
def flags (e : Env) (body : TypedExpr) : Option (List WasmInstrV2 × Nat) := do
  let .ifE _ .i32 _ _ _ (.lit _ .i32 _ _ a) (.lit _ .i32 _ _ b) := body | none
  guard (a+b == 1)
  let .ok (reg,g) := (lowerExpr e 256 body).run {} | none
  guard (g.holds.isEmpty && g.writes.isEmpty && reg < g.ops.length)
  let publicWords := e.p.prog.env.fields.filterMap (fun f => column e f.name)
  guard (g.ops.all fun
    | .load off => publicWords.contains off
    | .binary .. | .literal .. | .choose .. | .lane => true
    | _ => false)
  let code := g.ops.zipIdx.flatMap fun (op,i) => WordCode.bindWasm 0 0 0 false op i
  return (code ++ [WordCode.getReg reg,.i64ExtendI32U],g.ops.length)

def row (p : ParProg) (name : String) (clk : ClockId) (expected : Option Nat) (expr : TypedExpr) :
    Option Row := do
  let .soacReduce sp .i32 _ _ .add (.lit _ .i32 _ _ 0)
    (.forExpr _ .i32 _ _ lane dom body) := expr | none
  let card ← domainCardOf p.prog.env dom
  guard (0 < card && card < 2^30 && (p.prog.env.findPool dom).isNone)
  let .ok period := clockPeriod p sp clk | none
  let env : Env := {p,dom,card,lane}
  if let some a := linear env body then
    guard (a.weight * 2^31 * card < 2^63)
    return ⟨name,expected,period,card,0,a.code⟩
  let (code,n) ← flags env body
  return ⟨name,expected,period,card,n,code⟩

def rows (p : ParProg) : Option (List Row) := do
  let laws ← p.prog.laws.mapM fun law => do
    let .binop _ .bool _ _ .eq lhs (.lit _ .i32 _ _ n) := law.expr | none
    guard (n < 2^31)
    row p law.name law.clk (some n) lhs
  let probes ← p.prog.probes.mapM fun probe => row p probe.name probe.clk none probe.expr
  let all := laws ++ probes
  let some first := all.head? | none
  guard ((all.map (·.name)).Nodup && all.all (·.period == first.period))
  return all

def reduceRow (acc off : Nat) (r : Row) : List WasmInstrV2 :=
  [.i32Const 0,.localSet 1,.i64Const 0,.localSet acc,
   .loop ([.localGet acc] ++ r.value ++
          [.i64Add,.localSet acc,.localGet 1,.i32Const 1,.i32Add,.localTee 1,
           .i32Const r.lanes,.i32LtU,.brIf 0]),
   .i32Const 0,.localGet acc,.i64Store 3 off]

def outputBase (p : ParProg) := ((p.layout.memLayout.stateBytes+7)/8)*8

def emit (p : ParProg) (rs : List Row) : WasmModV2 :=
  let acc := 2 + rs.foldl (fun n r => max n r.registers) 0
  let base := outputBase p
  { memPages := (base+8*rs.length+65535)/65536
    funcName := "measure", params := [.i32], results := [.i32]
    locals := List.replicate (acc-1) .i32 ++ [.i64]
    body := rs.zipIdx.flatMap (fun (r,j) => reduceRow acc (base+8*j) r) ++ [.i32Const 0] }

def checked (p : ParProg) : Option (List Row × WasmModV2) := do
  let rs ← rows p
  let m := emit p rs
  if wfWasmV2 m then return (rs,m) else none

theorem roundtrip {p : ParProg} {rs : List Row} {m : WasmModV2} (h : checked p = some (rs,m)) :
    decodeAuditWasmV2 (encodeWasmV2 m) = some m ∧
    passesBinaryAuditV2 (encodeWasmV2 m) = true := by
  unfold checked at h
  cases hr : rows p with
  | none => simp [hr] at h
  | some t =>
    by_cases hw : wfWasmV2 (emit p t)
    · simp [hr,hw] at h
      exact decode_encode_wasmV2 m (h.2 ▸ hw)
    · simp [hr,hw] at h

end WrelaBackends.Readout
