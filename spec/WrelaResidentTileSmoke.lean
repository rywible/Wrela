/- Test the real resident emitter's two logical phases against its unchanged
   split path, including the first input/output frame and clock boundaries. -/
import WrelaVerify.PlanLowering
import WrelaBackends.LineTile

open WrelaBackends WrelaVerify WrelaIR

private def fixture := "
world ResidentPorts {
  index One = fin(1);
  index Cell = fin(7);
  clock fast = @1x;
  clock slow = @4x;
  clock delayed = delay(1);
  channel inbound[cap: 8] : i32 @input;
  channel pending[cap: 8] : i32 @input;
  channel outbound[cap: 8] : i32 @output;
  field captured[One] : i32 = 0 @world;
  field count[One] : i32 = 0 @world;
  field echo[Cell] : i32 = 0 @world;
  field bias[Cell] : i32 = 5 @world;
  dynamics ingress @fast (locality: 0, rewind: none) {
    pop payload = inbound;
    for i: One { store captured[i] = payload; }
  }
  dynamics hold_count @slow (locality: 0, rewind: none) {
    for i: One { store count[i] = count[i] + 5; }
  }
  dynamics publish @delayed (locality: 0, rewind: none) {
    pop v = pending;
    push outbound(v);
  }
  dynamics copy_count @fast (locality: 0, rewind: none) {
    for i: Cell { store echo[i] = echo[i] + bias[i]; }
  }
}
"

private inductive Mutation where
  | none | dropPort | dropMidpoint | freezeClock
  deriving BEq

-- Only the phase gate, clock's RHS and first-only snapshots may depend on
-- pair_step. We leave every other operand, block and address in place.
private def phaseExpr (k : Nat) : WgslExpr → WgslExpr
  | .var "pair_step" => .litU32 k
  | .binop op l r => .binop op (phaseExpr k l) (phaseExpr k r)
  | e => e

mutual
private def phaseStmt (m : Mutation) (k : Nat) : WgslStmt → List WgslStmt
  | .ifStmt (.binop .eq (.var "pair_step") (.litU32 0)) yes no =>
    let missing := match yes with
      | [.assignIndex "mid_output" _ _] => m == .dropPort
      | .forRange "chunk" _ _ _ :: _ => m == .dropMidpoint
      | _ => false
    if k == 0 && !missing then phaseStmts m k yes else phaseStmts m k no
  | .ifStmt c yes no =>
    [.ifStmt (phaseExpr (if m == .freezeClock then 0 else k) c)
      (phaseStmts m k yes) (phaseStmts m k no)]
  | .forRange n lo hi b => [.forRange n lo hi (phaseStmts m k b)]
  | .block b => [.block (phaseStmts m k b)]
  | s => [s]
termination_by structural s => s

private def phaseStmts (m : Mutation) (k : Nat) : List WgslStmt → List WgslStmt
  | [] => []
  | s :: rest => phaseStmt m k s ++ phaseStmts m k rest
termination_by structural ss => ss
end

private def loopBodies (e : WgslEntryPoint) : List (List WgslStmt) :=
  e.body.filterMap fun
    | .forRange "pair_step" (.litU32 0) (.litU32 2) body => some body
    | _ => none

private def unroll (m : Mutation) (e : WgslEntryPoint) : List WgslStmt :=
  let code := e.body.flatMap fun
    | .forRange "pair_step" (.litU32 0) (.litU32 2) body =>
      phaseStmts m 0 body ++ phaseStmts m 1 body
    | s => [s]
  -- The compact route adds a uniform, redundant end-of-pair barrier.
  (code.foldl (fun acc s =>
    if s == .workgroupBarrier && acc.head? == some .workgroupBarrier then acc else s :: acc) []).reverse

def main : IO Unit := do
  let .ok plan := ExecutionPlan.compileSource fixture.toUTF8 |
    throw (IO.userError "cannot lower resident clock and port witness")
  let p := plan.program
  let rs := plan.regions
  let some bias := p.layout.findCol "field.bias" |
    throw (IO.userError "witness must retain its actual nonresident read")
  unless rs.any (fun r => !r.always && r.period == 4) &&
      rs.any (fun r => r.startTick == 1 && r.effect.ports.any (fun (a,_,_) => !a.input)) &&
      rs.any (fun r => r.always && r.effect.ports.any (fun (a,_,_) => a.input)) &&
      rs.any (fun r => r.ops.contains (.load bias.off)) do
    throw (IO.userError "witness lost actual delay, input clear, output, or ordinary read")
  let .ok (paired,groups,bytes) := WordCode.resident p rs |
    throw (IO.userError "missing resident pair")
  -- Out of every column: force the independently emitted split branch
  -- without changing a single selected load in the reference artifact.
  let unused := p.layout.memLayout.stateBytes + 4
  let .ok (split,groups',bytes') := WordCode.resident p rs [unused] |
    throw (IO.userError "missing literal split reference")
  let .ok (published,_,_) := WordCode.resident p rs [bias.off] |
    throw (IO.userError "missing published midpoint read reference")
  let [pair,step] := paired.entries | throw (IO.userError "expected pair and clock entries")
  let [reference,step'] := split.entries | throw (IO.userError "expected split and clock entries")
  let [liveRead,_] := published.entries | throw (IO.userError "expected published pair")
  unless (loopBodies pair).length == 1 && (loopBodies reference).isEmpty &&
      (loopBodies liveRead).isEmpty && liveRead != reference &&
      groups == groups' && bytes == bytes' && step == step' &&
      paired.storageBindings == split.storageBindings &&
      paired.workgroupVars == split.workgroupVars &&
      decodeWgslText (emitWgslText paired) == some paired &&
      unroll .none pair == reference.body do
    throw (IO.userError "resident phase specialization, midpoint fallback, or ABI changed")
  for m in [Mutation.dropPort, .dropMidpoint, .freezeClock] do
    if unroll m pair == reference.body then
      throw (IO.userError "phase comparison missed a material mutation")
  IO.println "Resident clock, midpoint stores and channel snapshots match exact split phases; real external reads opt out; three mutations rejected."
