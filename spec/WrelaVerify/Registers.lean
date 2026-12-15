/- Straight-line local register code. Only declared inputs are assumed
   to be live at the cut. Induction constructs a register assignment. -/
import WrelaVerify.LaneExact

namespace WrelaVerify.Regs
open WrelaIR WrelaIR.WordRegion WrelaIR.LaneCheck WrelaVerify.LineRegs
open Rank

abbrev Word := BitVec 32
def lane (s : Registers) : Run := ⟨0,0,fun _ _ => 0,s⟩
def compute (s : Registers) (op : WordOp) := result 0 0 (fun _ _ => 0) s op

def Seen (inputs : List Nat) (start i j : Nat) := j < i ∧ (start ≤ j ∨ j ∈ inputs)

theorem reads {inputs : List Nat} {start i : Nat} {op : WordOp} {rest : List WordOp}
    (valid : straight inputs start i (op :: rest)) :
    arithmetic op ∧ (∀ j ∈ operands op, Seen inputs start i j) ∧
    straight inputs start (i+1) rest := by
  simpa only [straight,Bool.and_eq_true,List.all_eq_true,Bool.or_eq_true,
    decide_eq_true_eq,List.contains_iff_mem,Seen,and_assoc] using valid

theorem value {op : WordOp} (valid : arithmetic op) (s : Registers) :
    ∃ v, compute s op = some v ∧
      ∀ t : Registers, (∀ j ∈ operands op, t j = s j) → compute t op = some v := by
  cases op <;> simp only [arithmetic] at valid <;> try contradiction
  all_goals
    refine ⟨_,rfl,?_⟩
    intro t same
    simp [operands] at same
    simp_all [compute,result]

/-- Construct the final assignment from arbitrary initial registers,
    including arbitrary values outside the declared input slots. -/
theorem realize (inputs : List Nat) (start i : Nat) (ops : List WordOp) (s : Registers)
    (ok : straight inputs start i ops) :
    ∃ t : Registers, (∀ j < i, t j = s j) ∧ Follows (lane t) i ops := by
  induction ops generalizing s i with
  | nil => exact ⟨s,fun _ _ => rfl,trivial⟩
  | cons op ops ih =>
    obtain ⟨arith,addr,more⟩ := reads ok
    obtain ⟨v,_,eval⟩ := value arith s
    let next := fun j => if j = i then v else s j
    obtain ⟨t,saved,rest⟩ := ih _ next more
    have previous (j : Nat) (h : j < i) : t j = s j := by
      rw [saved _ (by omega)]
      simp [next, Nat.ne_of_lt h]
    refine ⟨t,previous,?_,rest⟩
    change some (t i) = compute t op
    rw [eval t (fun j hj => previous j (addr j hj).1),saved i (by omega)]
    simp [next]


theorem fresh_insert (p : Ranking.Key) (acc : List Ranking.Key) (base start : Nat)
    (old : start ≤ p.1) (bound : start ≤ base)
    (heads : ∀ q ∈ acc, start ≤ q.1) :
    ∀ q ∈ (Ranking.insert base p acc).out, start ≤ q.1 := by
  induction acc generalizing base p with
  | nil => simpa [Ranking.insert] using old
  | cons x xs ih =>
    intro q h
    rw [Ranking.insert] at h
    rcases List.mem_cons.mp h with rfl | h
    · simp [Ranking.compare]; omega
    · exact ih _ _ (by simp [Ranking.compare]; omega) (by omega)
        (fun y hy => heads y (List.mem_cons_of_mem _ hy)) _ h

theorem fresh_select (acc xs : List Ranking.Key) (base k start : Nat)
    (bound : start ≤ base) (heads : ∀ q ∈ acc, start ≤ q.1) :
    ∀ q ∈ (Ranking.select k base acc xs).out, start ≤ q.1 := by
  induction xs generalizing acc base with
  | nil => exact heads
  | cons x xs ih =>
    obtain ⟨i,j⟩ := x
    rw [Ranking.select]
    intro q h
    have ready := fresh_insert (base,j) acc (base+1) start bound (by omega) heads
    exact ih _ _ (by omega) (fun p hp => ready p (List.mem_of_mem_take hp)) q h

theorem fresh (k base : Nat) (inputs : List Nat) :
    ∀ j ∈ (Ranking.compile k base inputs).out, base ≤ j := by
  intro j h
  simp only [Ranking.compile,List.mem_append,List.mem_map,List.mem_replicate] at h
  rcases h with ⟨p,hp,rfl⟩ | ⟨_,rfl⟩
  · exact fresh_select [] _ _ k base (by omega) (by simp) p hp
  · exact Nat.le_refl _

def code (ops : List WordOp) (b : LaneBlock) := (ops.drop b.start).take b.count

structure Block (ops : List WordOp) (b : LaneBlock) (k : Nat) : Prop where
  size : (code ops b).length = b.count
  order : straight b.inputs b.start b.start (code ops b)
  inputs : ∀ j ∈ b.inputs, j < b.start
  outputs : ∀ j ∈ b.outputs, b.start ≤ j ∧ j < b.start + b.count
  eight : b.inputs.length = 8
  lower : code ops b = (Ranking.compile k b.start b.inputs).ops
  upper : b.outputs = (Ranking.compile k b.start b.inputs).out

theorem accepted {plan : ExecutionPlan} {tp : WrelaLang.TypedDeclProg} {lay : WrelaLang.SoaLayout}
    {g : WordRegion} {b : LaneBlock} {k : Nat} {src dst : ColRef}
    (ok : ExecutionPlan.build tp lay = .ok plan)
    (body : g ∈ plan.regions) (block : b ∈ g.blocks)
    (node : b.op = .parTopK (.fin 8) k src dst) : Block g.ops b k := by
  have h := ExecutionPlan.lane_checked ok body block
  simp only [check,node,Bool.and_eq_true,decide_eq_true_eq] at h
  have range := h.1
  have eqs := h.2.2
  simp only [bounds,Bool.and_eq_true,List.all_eq_true,decide_eq_true_eq,beq_iff_eq] at range
  simp only [ranked,Bool.and_eq_true,beq_iff_eq,decide_eq_true_eq,Array.toList_extract,
    List.toList_toArray,List.extract_eq_take_drop,Nat.add_sub_cancel_left] at eqs
  obtain ⟨⟨⟨count,out⟩,lower⟩,order⟩ := eqs
  refine ⟨?_,?_,range.1.2,?_,range.1.1.1.1.2,lower,out⟩
  · rw [code,lower,count]
  · rwa [code,lower]
  · intro j hj
    refine ⟨?_,range.2 j hj⟩
    rw [out] at hj
    exact fresh _ _ _ j hj

theorem Block.run {ops : List WordOp} {b : LaneBlock} {k : Nat}
    (checked : Block ops b k) (initial : Registers) :
    ∃ t, (∀ j < b.start, t j = initial j) ∧
      Follows (lane t) b.start (code ops b) ∧
      b.outputs.map (signed (lane t)) = ranked8 k (b.inputs.map (signed (lane initial))) := by
  obtain ⟨t,prefixEq,steps⟩ := realize _ _ _ _ initial checked.order
  refine ⟨t,prefixEq,steps,?_⟩
  rw [checked.lower] at steps
  rw [checked.upper,compiled _ _ _ _ checked.eight steps]
  congr 1
  refine List.map_congr_left (fun j hj => ?_)
  change (t j).toInt = (initial j).toInt
  rw [prefixEq j (checked.inputs j hj)]
end WrelaVerify.Regs