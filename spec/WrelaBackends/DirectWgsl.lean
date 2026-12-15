/- A dispatch here contains a nonempty sequence of same-lane word stores.
   Convert from ParIR before constructing any shader syntax. -/
import WrelaBackends.WasmCodec
import WrelaBackends.WgslCodec

namespace WrelaBackends.Direct
open WrelaCore WrelaLang WrelaIR

inductive Operand where
  | bits (value : BitVec 32)
  | column (word : BitVec 32)
  deriving DecidableEq, Repr

structure Write where
  card : BitVec 32
  dst : BitVec 32
  op : Option ShearOp
  rhs : Operand
  deriving Repr

structure Dispatch where
  first : Write
  rest : List Write
  groups : Nat
  deriving Repr

def Dispatch.writes (d : Dispatch) := d.first :: d.rest

structure Program where
  first : Dispatch
  rest : List Dispatch
  advanceTick : Bool
  deriving Repr

def Program.passes (p : Program) := p.first :: p.rest

def Write.bases (w : Write) : List (BitVec 32) :=
  w.dst :: match w.rhs with | .bits _ => [] | .column src => [src]

/-- The same column may occur many times in a fused pass. Distinct
    columns may never overlap, even across different source statements. -/
def Write.separated (a b : Write) : Bool :=
  a.bases.all fun x => b.bases.all fun y =>
    x == y || decide (x.toNat + a.card.toNat ≤ y.toNat) ||
      decide (y.toNat + b.card.toNat ≤ x.toNat)

def Dispatch.valid (d : Dispatch) : Bool :=
  d.groups ≤ 65535 && d.writes.all fun w =>
    0 < w.card.toNat && w.card.toNat ≤ 256 * d.groups &&
    w.bases.all (fun base => 0 < base.toNat && base.toNat + w.card.toNat ≤ 2^32) &&
    d.writes.all (w.separated ·)

def Program.valid (p : Program) : Bool := p.passes.all Dispatch.valid

private def blocked {α} (sp : Span) (msg : String) : CheckM α :=
  CheckM.fail "E9112" sp msg

def storage (lay : SoaLayout) (sp : Span) (name : String) (ty : DeclTy)
    (n : Nat) : CheckM SoaColumn := do
  let some col := lay.findCol name | blocked sp s!"Missing WGSL column {name}"
  unless (ty == .u32 || ty == .i32) && col.elemTy == ty && col.seg == .state &&
      col.off ≥ 4 && col.off % 4 == 0 && col.elemBytes == 4 && col.card == n &&
      col.elemMult == 1 && col.bytes == n * 4 && n > 0 && n ≤ 4096 && col.off + n * 4 ≤ lay.memLayout.stateBytes &&
      col.off + n * 4 < 2^30 do
    blocked sp s!"Expected an aligned i32 or u32 state column for {name}, got {reprStr ty}"
  return col

def kernelSpan (k : PureKernel) (fallback : Span) : Span :=
  match k with
  | .varExpr _ e _ | .edgeExpr _ _ e _ => e.span
  | _ => fallback

/-- Literal eligibility and normalization are shared with the Wasm proof.
    Only explicit, typed column operands can produce a load. -/
def operand (lay : SoaLayout) (sp : Span) (dst : SoaColumn) (k : PureKernel) :
    CheckM Operand := do
  match k with
  | .addCol name ty | .xorCol name ty =>
    let src ← storage lay sp name ty dst.card
    unless ty == dst.elemTy && src.toByteSpan.disjoint dst.toByteSpan do
      blocked sp "Aliased or mixed-type column operand"
    return .column (BitVec.ofNat 32 (src.off / 4))
  | _ =>
    let some n := constRhsKernel? k |
      blocked (kernelSpan k sp) s!"Expected literal or same-lane column in direct WGSL for {dst.colName}"
    return .bits (BitVec.ofInt 32 n)

def write (lay : SoaLayout) (fallback : Span) (dom : SpaceKind) (t : ColRef)
    (op : Option ShearOp) (k : PureKernel) : CheckM Write := do
  let sp := kernelSpan k fallback
  let n := spaceCard dom
  let dst ← storage lay sp t.colPrefix t.ty n
  unless t.card == n do blocked sp "Inconsistent target cardinality"
  return ⟨BitVec.ofNat 32 n, BitVec.ofNat 32 (dst.off / 4), op, ← operand lay sp dst k⟩

/-- A marker records a real ParIR snapshot. It can be erased only if no
    subsequent column operand relies on an old value across a write. -/
def steps (lay : SoaLayout) (sp : Span) : Nat → ParStmt → CheckM (List (Option Write))
  | 0, _ => blocked sp "Exceeded nesting limit in direct WGSL"
  | _+1, .snapshot [] [] => .ok [none]
  | _+1, .parShear dom none t op k => do return [some (← write lay sp dom t op k)]
  | _+1, .parMap dom none _ [t] k => do return [some (← write lay sp dom t none k)]
  | f+1, .clockGate .always body => do
    unless !body.isEmpty do blocked sp "Empty WGSL clock body"
    return (← body.mapM (steps lay sp f)).flatten
  | _+1, .clockGate .. => blocked sp "Conditional WGSL clock needs an explicit gate"
  | _+1, .parShear _ (some _) _ _ _ | _+1, .parMap _ (some _) _ _ _ =>
    blocked sp "Masked WGSL store requires a checked active lane"
  | _+1, .parMap .. => blocked sp "Expected one map output"
  | _+1, _ => blocked sp "Unsupported direct WGSL statement"

def collect (sp : Span) (fresh : Bool) : List (Option Write) → CheckM (List Write)
  | [] => .ok []
  | none :: xs => collect sp true xs
  | some w :: xs => do
    if let .column _ := w.rhs then
      unless fresh do blocked sp "No fresh snapshot before column read"
    return w :: (← collect sp false xs)

def dispatch (lay : SoaLayout) (sp : Span) (pass : ParWgslPass) : CheckM Dispatch := do
  let ops ← steps lay sp 8 pass.sourceStmt
  let w :: ws ← collect sp false ops | blocked sp "Empty direct WGSL pass"
  unless pass.workgroupSize == 256 && pass.sharedBytes ≤ 16384 do
    blocked sp "Insufficient or oversized direct WGSL dispatch"
  return ⟨w,ws,pass.numWorkgroups⟩

def translate (p : ParProg) : CheckM Program := do
  let m := lowerParToWgsl p
  let sp := p.prog.span
  unless !p.refreshHolds && m.passes.length == p.stmts.length do
    blocked sp "Direct WGSL needs explicit hold refresh and one pass per statement"
  let d :: ds ← m.passes.mapM (dispatch p.layout sp) | blocked sp "No direct WGSL passes"
  return ⟨d,ds,p.advanceTick⟩

def check (p : ParProg) : CheckM Program :=
  match translate p with
  | .error d => .error d
  | .ok code =>
    if code.valid then .ok code else blocked p.prog.span "Overlapping columns or insufficient grid in direct WGSL"

theorem check_valid {p : ParProg} {code : Program} (ok : check p = .ok code) :
    code.valid = true := by
  unfold check at ok
  split at ok <;> try contradiction
  split at ok
  · cases ok
    assumption
  · contradiction

def atLane (base : BitVec 32) : WgslExpr := .binop .add (.litU32 base.toNat) (.var "idx")

def Operand.emit : Operand → WgslExpr
  | .bits b => .litU32 b.toNat
  | .column off => .index "seg_state" (atLane off)

def Write.expr (w : Write) : WgslExpr :=
  let current := WgslExpr.var "cur"
  match w.op with
  | none => w.rhs.emit
  | some .addEq => .binop .add current w.rhs.emit
  | some .xorEq => .binop .bitXor current w.rhs.emit

def Write.emit (w : Write) : WgslStmt :=
  .ifStmt (.binop .lt (.var "idx") (.litU32 w.card.toNat))
    ((if w.op.isSome then [.letBind "cur" .u32 (.index "seg_state" (atLane w.dst))] else []) ++
      [.assignIndex "seg_state" (atLane w.dst) w.expr]) []

def Dispatch.entry (d : Dispatch) (i : Nat) : WgslEntryPoint :=
  { name := "pass_" ++ natToDecStr i
    wx := 256, wy := 1, wz := 1
    body := .letBind "idx" .u32 (.builtin .gidX) :: d.writes.map Write.emit }

def Program.shader (p : Program) : WgslModule :=
  { storageBindings := wordBindings, workgroupVars := []
    entries := p.passes.zipIdx.map (fun (d,i) => d.entry i) ++
      (if p.advanceTick then [tickEntry] else []) }

theorem Operand.wf (rhs : Operand) : wfWgslExpr rhs.emit = true := by
  cases rhs <;> rfl

theorem Write.wf (w : Write) : wfWgslExpr w.expr = true := by
  unfold expr
  cases w.op with
  | none => exact w.rhs.wf
  | some op =>
    cases op <;> change (true && wfWgslExpr w.rhs.emit) = true <;> rw [w.rhs.wf] <;> rfl

private theorem stores_wf (ws : List Write) :
    wfWgslStmtListWith (wfWgslStmtListFuel 31) (ws.map Write.emit) = true := by
  induction ws with
  | nil => rfl
  | cons w ws ih =>
    rw [List.map_cons, wfWgslStmtListWith, ih]
    have h : wfWgslStmtWith (wfWgslStmtListFuel 31) w.emit = true := by
      unfold Write.emit
      split <;> simp only [List.cons_append, List.nil_append, wfWgslStmtWith,
        wfWgslStmtListFuel, wfWgslStmtListWith, w.wf] <;> rfl
    rw [h]
    rfl

theorem Dispatch.wf (d : Dispatch) (i : Nat) : wfWgslEntryPoint (d.entry i) = true := by
  unfold entry wfWgslEntryPoint
  simp only [Bool.and_eq_true, decide_eq_true_eq]
  refine ⟨⟨⟨⟨passName_wf i, by decide⟩, by decide⟩, by decide⟩, ?_⟩
  rw [wfWgslStmtListFuel, wfWgslStmtListWith, stores_wf]
  rfl

theorem Program.wf (p : Program) : wellFormedWgsl p.shader = true := by
  unfold shader wellFormedWgsl
  simp only [Bool.and_eq_true, List.all_eq_true]
  refine ⟨⟨by decide, by decide⟩, ?_⟩
  intro e he
  rcases List.mem_append.mp he with he | he
  · obtain ⟨⟨d,i⟩, _, rfl⟩ := List.mem_map.mp he
    exact d.wf i
  · split at he
    · cases List.mem_singleton.mp he
      decide
    · contradiction

end WrelaBackends.Direct
