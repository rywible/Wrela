/- Structural diagnostic for one current Frontier planner predicate.
   No replacement source or executable candidate is returned. -/
import WrelaVerify.SubgoalReach
import Std

namespace WrelaVerify.ReachCycle
open WrelaVerify.SubgoalReach

/-- The source force-adds an arc to the next lane, then clips to low byte and
    ORs a reflexive diagonal. The matrix words themselves are not assumed. -/
def cycleInit (m : Rows) (i : Fin 8) : BitVec 32 :=
  ((m i ||| BitVec.ofNat 32 (2 ^ ((i.val + 1) % 8))) &&& 255#32) |||
    BitVec.ofNat 32 (2 ^ i.val)

def boolRow (row : BitVec 32) (m : Rows) : BitVec 32 :=
  (if row.getLsbD 0 then m 0 else 0) |||
  (if row.getLsbD 1 then m 1 else 0) |||
  (if row.getLsbD 2 then m 2 else 0) |||
  (if row.getLsbD 3 then m 3 else 0) |||
  (if row.getLsbD 4 then m 4 else 0) |||
  (if row.getLsbD 5 then m 5 else 0) |||
  (if row.getLsbD 6 then m 6 else 0) |||
  (if row.getLsbD 7 then m 7 else 0)

def twoGoal (i : Fin 8) : Fin 8 := ⟨(i.val + 2) % 8, Nat.mod_lt _ (by decide)⟩

private theorem idx_cases (i : Fin 8) :
    i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 ∨ i = 5 ∨ i = 6 ∨ i = 7 := by
  have h : i.val = 0 ∨ i.val = 1 ∨ i.val = 2 ∨ i.val = 3 ∨ i.val = 4 ∨
      i.val = 5 ∨ i.val = 6 ∨ i.val = 7 := by omega
  rcases h with h|h|h|h|h|h|h|h
  · exact Or.inl (Fin.ext h)
  · exact Or.inr (Or.inl (Fin.ext h))
  · exact Or.inr (Or.inr (Or.inl (Fin.ext h)))
  · exact Or.inr (Or.inr (Or.inr (Or.inl (Fin.ext h))))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (Fin.ext h)))))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (Fin.ext h))))))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (Fin.ext h)))))))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Fin.ext h)))))))

private theorem bitAt_get (w : BitVec 32) (i : Fin 8) :
    bitAt w i = w.getLsbD i.val := by
  have hi : i.val < 32 := by omega
  simp only [bitAt, BitVec.and_one_eq_setWidth_ofBool_getLsbD,
    BitVec.getLsbD_sshiftRight, Nat.add_zero, hi, ↓reduceIte]
  cases hv : w.getLsbD i.val <;> decide

private theorem get_if (p : Prop) [Decidable p] (a b : BitVec 32) (j : Nat) :
    (if p then a else b).getLsbD j = if p then a.getLsbD j else b.getLsbD j := by
  by_cases h : p <;> simp [h]

def nextInCycle (i : Fin 8) : Fin 8 := ⟨(i.val + 1) % 8, Nat.mod_lt _ (by decide)⟩

private theorem cycleKeepsEdge (m : Rows) (i : Fin 8) :
    (cycleInit m i).getLsbD (nextInCycle i).val = true := by
  have h : (nextInCycle i).val < 8 := (nextInCycle i).isLt
  have h32 : (nextInCycle i).val < 32 := by omega
  have mask : (255 : Nat).testBit (nextInCycle i).val = true := by
    change (2 ^ 8 - 1).testBit (nextInCycle i).val = true
    rw [Nat.testBit_two_pow_sub_one]
    exact decide_eq_true h
  simp [cycleInit, BitVec.getLsbD_ofNat, nextInCycle, show (i.val + 1) % 8 < 32 from h32,
    show (255 : Nat).testBit ((i.val + 1) % 8) = true from mask, Nat.testBit_two_pow_self]

private theorem searchedRowKeeps (r : BitVec 32) (m : Rows) (mid : Fin 8) (endBit : Nat)
    (first : r.getLsbD mid.val = true) (second : (m mid).getLsbD endBit = true) :
    (boolRow r m).getLsbD endBit = true := by
  rcases idx_cases mid with h|h|h|h|h|h|h|h <;> subst mid
  all_goals
    first
    | change r.getLsbD 0 = true at first
    | change r.getLsbD 1 = true at first
    | change r.getLsbD 2 = true at first
    | change r.getLsbD 3 = true at first
    | change r.getLsbD 4 = true at first
    | change r.getLsbD 5 = true at first
    | change r.getLsbD 6 = true at first
    | change r.getLsbD 7 = true at first
    simp only [boolRow, BitVec.getLsbD_or, get_if,
      first, second, ↓reduceIte, Bool.or_true, Bool.true_or]

/-- Exact for every arbitrary input matrix, every current lane, wrapping
    at the 6→0 and 7→1 query. No memo, source effects or probability. -/
theorem forced_two_cycle_steps (m : Rows) (i : Fin 8) :
    bitAt (boolRow (cycleInit m i) (cycleInit m)) (twoGoal i) = true := by
  have goal : twoGoal i = nextInCycle (nextInCycle i) := by
    apply Fin.ext
    simp [twoGoal, nextInCycle]
  rw [bitAt_get,goal]
  exact searchedRowKeeps (cycleInit m i) (cycleInit m) (nextInCycle i)
    (nextInCycle (nextInCycle i)).val (cycleKeepsEdge m i) (cycleKeepsEdge m (nextInCycle i))

/-- The source's signed i32 key clamp and target bit mask implement precisely
    8-lane modular arithmetic; no restriction on the upstream policy key. -/
theorem signed_lane_mask (key : BitVec 32) :
    key &&& 7#32 = (key.extractLsb' 0 3).zeroExtend 32 ∧
    (((key &&& 7#32) + 2#32) &&& 7#32) =
      ((key.extractLsb' 0 3) + 2#3).zeroExtend 32 := by
  constructor
  · apply BitVec.eq_of_toNat_eq
    simp [BitVec.zeroExtend, BitVec.extractLsb', Nat.and_two_pow_sub_one_eq_mod key.toNat 3]
    omega
  · apply BitVec.eq_of_toNat_eq
    simp [BitVec.zeroExtend, BitVec.extractLsb', Nat.and_two_pow_sub_one_eq_mod key.toNat 3]
    have less : (key.toNat % 8 + 2) < 4294967296 := by omega
    rw [Nat.mod_eq_of_lt less]
    have mod8 : (key.toNat % 8 + 2) &&& 7 = (key.toNat % 8 + 2) % 8 :=
      Nat.and_two_pow_sub_one_eq_mod (key.toNat % 8 + 2) 3
    rw [mod8]
    omega

/-- If either of the two arcs does not exist, no general full-graph
    reachability proof can be derived for this policy. Two tiny no-edge
    false controls use actual canonical multiplication semantics. -/
def brokenAfter (missing : Fin 8) (i : Fin 8) : BitVec 32 :=
  if i == missing then BitVec.ofNat 32 (2 ^ i.val) else cycleInit (fun _ => 0) i

example :
    bitAt (boolRow (brokenAfter 0 0) (brokenAfter 0)) (twoGoal 0) = false ∧
    bitAt (boolRow (brokenAfter 1 0) (brokenAfter 1)) (twoGoal 0) = false := by
  decide

open WrelaLang WrelaCore

private def template := r#"
world ReachCycleWitness {
  dynamics witness @fast blanket(a) (locality: 0, rewind: none) {
    for a: Agent {
      let cur_state = (key & 7);
      let goal_state = (cur_state + 2) & 7;
      let adj = pack8_i32(
        lane8_i32(Mind__adj_graph[a], 0) | 2,
        lane8_i32(Mind__adj_graph[a], 1) | 4,
        lane8_i32(Mind__adj_graph[a], 2) | 8,
        lane8_i32(Mind__adj_graph[a], 3) | 16,
        lane8_i32(Mind__adj_graph[a], 4) | 32,
        lane8_i32(Mind__adj_graph[a], 5) | 64,
        lane8_i32(Mind__adj_graph[a], 6) | 128,
        lane8_i32(Mind__adj_graph[a], 7) | 1);
      let reachable = Plan__reach_selected(Plan__reach_init(adj), cur_state, goal_state);
    }
  }
}
"#

private def templateCode : Except String (List DynStmt) := do
  let .ok (ast, _) := declSpanParse template.toUTF8 | throw "templateParse"
  let [.dynamicsDecl d] := ast.items | throw "templateDecl"
  let [.forEach _ "a" "Agent" [c,g,a,r]] := d.body | throw "templateShape"
  return [c,g,a,r]

private def hasFragment (pattern : List DeclToken) : List DynStmt → Bool
  | [] => false
  | head :: rest =>
    renderDynStmtListToks ((head :: rest).take 4) 0 == pattern || hasFragment pattern rest

/-- Pin the exact mandatory rows and source/goal wiring, in addition to the
    checked helper names/bodies and sole square consumer that the earlier
    selected-row certificate recognizes. This is a diagnostic only: no
    folded code or learned-topology claim. -/
def checkLiveShape (p : DeclProg) : Except String Unit := do
  let selected ← specializeSource p
  let shape ← templateCode
  let [.dynamicsDecl d] := selected.program.items.filter (fun
    | .dynamicsDecl d => d.name == "policy"
    | _ => false) | throw "missingPolicy"
  let [.forEach _ "a" "Agent" body] := d.body | throw "mismatchedPolicyBody"
  unless hasFragment (renderDynStmtListToks shape 0) body do
    throw "cycleDependencyShapeRejected"

end WrelaVerify.ReachCycle
