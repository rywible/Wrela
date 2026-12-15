/- A proof over decoded WGSL, independent of the pass permutation model.
   It is relative to the memory-word meaning of Direct.Program. -/
import WrelaVerify.DirectMachine

namespace WrelaVerify.Shader
open WrelaLang WrelaBackends WrelaBackends.Direct

def read (id : Word) (m : Heap) : Operand → Option Word
  | .bits w => some w
  | .column base => m (base + id)

def result (id : Word) (m : Heap) (w : Write) : Option Word := do
  match w.op with
  | none => read id m w.rhs
  | some op => do
    let x ← m (w.dst + id)
    let y ← read id m w.rhs
    return match op with
      | .addEq => x + y
      | .xorEq => x ^^^ y

def applyWrite (id : Word) (m : Heap) (w : Write) : Option Heap :=
  if id < w.card then (result id m w).bind (store m (w.dst + id)) else some m

private theorem literal (id : Word) (m : Heap) (env : Locals) (w : Word) :
    eval id m env (.litU32 w.toNat) = some w := by
  rw [eval, ite_eq_left w.isLt]
  simp

private theorem address (id : Word) (m : Heap) (env : Locals) (base : Word)
    (lane : env "idx" = some id) :
    eval id m env (atLane base) = some (base + id) := by
  unfold atLane
  rw [eval, literal]
  simp only [eval, lane]
  rfl

theorem read_refines (id : Word) (m : Heap) (env : Locals) (r : Operand)
    (lane : env "idx" = some id) : eval id m env r.emit = read id m r := by
  cases r with
  | bits v => exact literal id m env v
  | column b =>
    rw [Operand.emit, eval, address id m env b lane]
    rfl

private theorem inside (id : Word) (m : Heap) (env : Locals) (card : Word)
    (lane : env "idx" = some id) :
    test id m env (.binop .lt (.var "idx") (.litU32 card.toNat)) = some (decide (id < card)) := by
  rw [test, literal, eval, lane]
  rfl

private theorem put (id : Word) (m : Heap) (env : Locals) (i : Word)
    (lane : env "idx" = some id) (e : WgslExpr) :
    exec id [.assignIndex "seg_state" (atLane i) e] env m =
      (eval id m env e).bind (store m (i + id)) := by
  rw [exec, step, address _ _ _ _ lane]
  cases eval id m env e with
  | none => rfl
  | some v =>
    simp only [Option.bind_eq_bind, Option.bind_some, Option.pure_def, exec]
    cases store m (i + id) v <;> rfl

private theorem body (id : Word) (m : Heap) (env : Locals) (w : Write)
    (lane : env "idx" = some id) :
    exec id ((if w.op.isSome then [.letBind "cur" .u32 (.index "seg_state" (atLane w.dst))] else []) ++
      [.assignIndex "seg_state" (atLane w.dst) w.expr]) env m =
      (result id m w).bind (store m (w.dst + id)) := by
  unfold Write.expr result
  cases w.op with
  | none =>
    change exec _ [.assignIndex "seg_state" (atLane w.dst) w.rhs.emit] env m = _
    rw [put _ _ _ _ lane, read_refines _ _ _ _ lane]
  | some op =>
    simp only [Option.isSome_some, ↓reduceIte, List.cons_append, List.nil_append]
    rw [exec, step, eval, address _ _ _ _ lane]
    simp only [Option.bind_eq_bind, Option.bind_some, Option.pure_def]
    cases h : m (w.dst + id) with
    | none => rfl
    | some x =>
      have lane' : extend env "cur" x "idx" = some id := lane
      have cur : extend env "cur" x "cur" = some x := rfl
      simp only [Option.bind_some]
      rw [put _ _ _ _ lane']
      cases op <;> rw [eval, read_refines _ _ _ _ lane', eval, cur] <;>
        cases read id m w.rhs <;> rfl

theorem write_refines (id : Word) (m : Heap) (env : Locals) (w : Write)
    (lane : env "idx" = some id) :
    step id w.emit env m = (applyWrite id m w).map (env, ·) := by
  rw [Write.emit, step, inside _ _ _ _ lane, body _ _ _ _ lane]
  simp only [Option.bind_eq_bind, Option.bind_some, Option.pure_def, applyWrite, exec]
  by_cases h : id < w.card <;> simp only [h, decide_true, decide_false, ↓reduceIte]
  · cases (result id m w).bind (store m (w.dst + id)) <;> rfl
  · rfl

theorem stores_refine (id : Word) (m : Heap) (env : Locals) (ws : List Write)
    (lane : env "idx" = some id) :
    exec id (ws.map Write.emit) env m = ws.foldlM (applyWrite id) m := by
  induction ws generalizing m with
  | nil => rfl
  | cons w ws ih =>
    rw [List.map_cons, exec, write_refines _ _ _ _ lane, List.foldlM_cons]
    cases applyWrite id m w with
    | none => rfl
    | some next => exact ih next

theorem invoke_refines (d : Dispatch) (i : Nat) (m : Heap) (id : Word) :
    invoke (d.entry i).body m id = d.writes.foldlM (applyWrite id) m := by
  unfold invoke Dispatch.entry
  rw [exec, step, eval]
  exact stores_refine id m (extend (fun _ => none) "idx" id) d.writes rfl

def advance (m : Heap) : Option Heap := do
  let t ← m 0
  store m 0 (t + 1)

theorem tick_refines (m : Heap) (id : Word) : invoke tickEntry.body m id = advance m := by
  unfold invoke tickEntry advance
  simp only [exec, step, eval, Option.bind_eq_bind, Option.pure_def, Option.bind_some,
    show 0 < 2^32 from by decide, show 1 < 2^32 from by decide, ↓reduceIte]
  change (((m 0).bind (fun t => some (t + 1))).bind fun v =>
    (store m 0 v).bind fun h => some ((fun _ => none : Locals), h)).bind
      (fun x => some x.2) = ((m 0).bind fun t => store m 0 (t + 1))
  cases m 0 with
  | none => rfl
  | some t =>
    simp only [Option.bind_some]
    cases store m 0 (t+1) <;> rfl

def issue (d : Dispatch) (ids : List Word) (m : Heap) : Option Heap :=
  ids.foldlM (fun h id => d.writes.foldlM (applyWrite id) h) m

theorem issue_refines (d : Dispatch) (i : Nat) (ids : List Word) (m : Heap) :
    ids.foldlM (invoke (d.entry i).body) m = issue d ids m := by
  have eq := funext fun h => funext fun id => invoke_refines d i h id
  unfold issue
  rw [eq]

def schedule : List Dispatch → List (List Word) → Heap → Option Heap
  | [], [], m => some m
  | d :: ds, ids :: rest, m => do
    let next ← issue d ids m
    schedule ds rest next
  | _, _, _ => none

def tickIf (advanceTick : Bool) (m : Heap) : Option Heap :=
  if advanceTick then advance m else some m

theorem schedule_refines (ds : List Dispatch) (orders : List (List Word))
    (n : Nat) (m : Heap) (tick : Bool) (ok : orders.length = ds.length) :
    execute ((ds.zipIdx n).map (fun (d,i) => d.entry i) ++ (if tick then [tickEntry] else []))
        (orders ++ (if tick then [[0]] else [])) m =
      (schedule ds orders m).bind (tickIf tick) := by
  induction ds generalizing n m orders with
  | nil =>
    have e : orders = [] := List.eq_nil_of_length_eq_zero ok
    subst orders
    cases tick with
    | false => rfl
    | true =>
      simp [execute, schedule, tickIf, tick_refines]
  | cons d ds ih =>
    cases orders with
    | nil => contradiction
    | cons ids rest =>
      have eq := Nat.succ.inj ok
      rw [List.zipIdx_cons, List.map_cons, List.cons_append, List.cons_append, execute,
        schedule]
      dsimp only
      rw [issue_refines]
      cases issue d ids m with
      | none => rfl
      | some next => exact ih rest _ next eq

theorem decoded_refines (p : Program) (orders : List (List Word))
    (m : Heap) (ok : orders.length = p.passes.length) :
    (decodeWgslText (emitWgslText p.shader)).bind (fun sh =>
      execute sh.entries (orders ++ (if p.advanceTick then [[0]] else [])) m) =
    (schedule p.passes orders m).bind (tickIf p.advanceTick) := by
  rw [decode_emit_wgsl p.shader p.wf]
  exact schedule_refines p.passes orders 0 m p.advanceTick ok

end WrelaVerify.Shader
