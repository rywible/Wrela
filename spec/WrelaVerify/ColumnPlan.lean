/- The direct loop checker retains both its source order and the ParIR
   request. Splitting a loop requires a separation check across the entire
   original body, including operations destined for different dispatches. -/
import WrelaVerify.DirectSource
import WrelaBackends.WasmColumn

namespace WrelaVerify.Columns
open WrelaLang WrelaCore WrelaIR WrelaBackends WrelaBackends.Direct

deriving instance DecidableEq for WrelaBackends.Direct.Write

private def blocked {α} (span : Span) (message : String) : CheckM α :=
  CheckM.fail "E9100" span message

inductive Argument where
  | literal (v : Int)
  | field (col : SoaColumn)

def Argument.kernel (ty : DeclTy) (op : ShearOp) : Argument → PureKernel
  | .literal v => match op with
    | .addEq => .addConst v ty
    | .xorEq => .xorConst v ty
  | .field col => match op with
    | .addEq => .addCol col.colName ty
    | .xorEq => .xorCol col.colName ty

def Argument.operand : Argument → Operand
  | .literal v => .bits (BitVec.ofInt 32 v)
  | .field col => .column (BitVec.ofNat 32 (col.off / 4))

structure Cell where
  dst : SoaColumn
  ty : DeclTy
  scope : BlanketScope
  op : ShearOp
  argument : Argument

def Cell.write (n : Nat) (a : Cell) : Write :=
  ⟨BitVec.ofNat 32 n,BitVec.ofNat 32 (a.dst.off / 4),some a.op,a.argument.operand⟩

def Cell.stmt (space : SpaceKind) (dom : String) (a : Cell) : ParStmt :=
  let target : ColRef := ⟨a.dst.colName,a.ty,dom,spaceCard space,a.scope⟩
  .clockGate .always [.snapshot [] [], .parShear space none target a.op
    (a.argument.kernel a.ty a.op)]

structure Loop where
  space : SpaceKind
  dom : String
  first : Cell
  rest : List Cell

def Loop.cells (l : Loop) := l.first :: l.rest
def Loop.stmts (l : Loop) := l.cells.map (Cell.stmt l.space l.dom)
def Loop.writes (l : Loop) := l.cells.map (Cell.write (spaceCard l.space))

/-- Both backends consume the same validated cells. The kernel's byte
    addresses are state-relative. State begins at Wasm address zero. -/
def Cell.wasm (n : Nat) (a : Cell) : List WasmInstrV2 :=
  match a.argument with
  | .literal v => emitWasmShearI32SimdAndTail a.dst.off n a.op v
  | .field col => WasmColumn.Kernel.emit ⟨a.dst.off,col.off,a.op⟩ n

def Loop.wasm (l : Loop) := l.cells.flatMap (Cell.wasm (spaceCard l.space))

def wasmModule (p : ParProg) (ls : List Loop) : WasmModV2 :=
  { lowerParToWasmV2 {p with stmts := []} with
    body := ls.flatMap Loop.wasm ++ emitWasmAdvanceTick ++ [.i32Const 0] }

/-- A single logical dispatch before splitting. This is used only to check
    aliasing on the original body. Each emitted grid passes its own check. -/
def Loop.unsplit (l : Loop) : Dispatch :=
  let n := spaceCard l.space
  ⟨l.first.write n,l.rest.map (Cell.write n),wgCount256 n⟩

def column (tp : TypedDeclProg) (lay : SoaLayout) (span : Span) (name dom : String)
    (ty : DeclTy) (n : Nat) : CheckM SoaColumn := do
  let some field := tp.env.findField name | blocked span s!"Unknown field {name}"
  unless field.dom == dom && field.ty == ty do blocked span s!"Wrong type or domain of {name}"
  storage lay span ("field." ++ name) ty n

def argument (tp : TypedDeclProg) (lay : SoaLayout) (dom idx : String) (n : Nat)
    (ty : DeclTy) (dst : SoaColumn) (e : TypedExpr) : CheckM Argument := do
  match e with
  | .indexGet s srcTy _ _ src srcDom (.var _ _ _ _ var) =>
    unless srcDom == dom && var == idx && srcTy == ty do blocked s "Cross-lane or mixed-type read"
    let col ← column tp lay s src dom ty n
    unless col.toByteSpan.disjoint dst.toByteSpan do blocked s "Overlapping shear operands"
    return .field col
  | _ =>
    let some v := constRhsKernel? (.varExpr idx e) |
      blocked e.span "Expected a literal or a same-index field read"
    return .literal v

def cell (sp : Span) (tp : TypedDeclProg) (lay : SoaLayout) (dom idx : String) (n : Nat)
    (st : TypedDynStmt) : CheckM Cell := do
  let .shear span _ scope (.fieldT name i) ty op e := st |
    blocked sp "Expected a field shear"
  unless i == idx do blocked span "Cross-lane write"
  let dst ← column tp lay span name dom ty n
  let rhs ← argument tp lay dom idx n ty dst e
  return ⟨dst,ty,scope,op,rhs⟩

def lower (tp : TypedDeclProg) (lay : SoaLayout) (d : TypedDynamicsDecl) : CheckM Loop := do
  let some .rate1x := tp.env.findClock d.clk |
    blocked d.span s!"{d.name} requires a conditional clock"
  let [.forEach sp _ _ v dom body] := d.body |
    blocked d.span s!"{d.name} needs a single dense loop for direct execution"
  let some space := spaceKindOfDom tp.env dom | blocked sp s!"Unsupported domain {dom}"
  let n := spaceCard space
  unless (tp.env.findPool dom).isNone && (lay.pools.find? (·.poolName == dom)).isNone &&
      (domainCardOf tp.env dom).getD 0 == n && n > 0 && n ≤ 4096 do
    blocked sp s!"{dom} requires 1–4096 unmasked elements"
  let a :: rest ← body.mapM (cell sp tp lay dom v n) | blocked sp "Empty ordered loop"
  let loop : Loop := ⟨space,dom,a,rest⟩
  unless loop.unsplit.valid do blocked sp "Overlapping columns in the unsplit source loop"
  return loop

def accepts (ls : List Loop) (p : Program) : Bool :=
  p.advanceTick && decide (p.passes.flatMap Dispatch.writes = ls.flatMap Loop.writes)

end WrelaVerify.Columns
