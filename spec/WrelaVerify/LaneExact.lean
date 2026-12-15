/- From an accepted plan to signed ranking and the three-stage Walsh
   network. Register equations are local to this invocation. -/
import WrelaVerify.ExecutionPlan
import WrelaVerify.RankWords

namespace WrelaVerify.LaneExact
open WrelaIR WrelaIR.LaneCheck WrelaIR.WordRegion WrelaLang
open Rank

variable {ops : List WordOp} {b : LaneBlock} {k : Nat} {p : ExecutionPlan}
  {tp : TypedDeclProg} {lay : SoaLayout} {g : WordRegion}

theorem sizes (h : bounds ops.toArray b) : b.inputs.length = 8 ∧
    b.outputs.length = 8 ∧ b.start + b.count ≤ ops.length := by
  simp only [bounds,Bool.and_eq_true,beq_iff_eq,decide_eq_true_eq,List.size_toArray] at h
  exact ⟨h.1.1.1.1.2,h.1.1.1.2,h.1.1.2⟩

theorem ranked_result (r : Run) (ok : bounds ops.toArray b)
    (valid : ranked ops.toArray b k)
    (run : OnSegment r ops b.start b.count) :
    b.outputs.map (signed r) = ranked8 k (b.inputs.map (signed r)) := by
  have dim := sizes ok
  simp only [ranked,Bool.and_eq_true,beq_iff_eq,decide_eq_true_eq,Array.toList_extract,
    List.toList_toArray,List.extract_eq_take_drop,Nat.add_sub_cancel_left] at valid
  obtain ⟨⟨⟨_,out⟩,code⟩,_⟩ := valid
  let pre := ops.take b.start
  let tail := ops.drop b.start
  have len : pre.length = b.start := by
    rw [List.length_take,Nat.min_eq_left (by omega)]
  have parts : pre ++ (tail.take b.count) ++ tail.drop b.count = ops := by
    rw [List.append_assoc,List.take_append_drop]
    exact List.take_append_drop _ _
  have count : (tail.take b.count).length = b.count := by
    simp only [tail,List.length_take,List.length_drop]
    omega
  have f := segment r pre (tail.take b.count) (tail.drop b.count) (by
    rw [parts,len,count]
    exact run)
  unfold tail at f
  rw [len,code] at f
  rw [out]
  exact compiled r _ _ _ dim.1 f

theorem plan_ranked (r : Run) (accepted : ExecutionPlan.build tp lay = .ok p)
    (region : g ∈ p.regions) (block : b ∈ g.blocks)
    {src dst : ColRef} (node : b.op = .parTopK (.fin 8) k src dst)
    (run : OnSegment r g.ops b.start b.count) :
    0 < k ∧ k ≤ 8 ∧ b.outputs.map (signed r) = ranked8 k (b.inputs.map (signed r)) := by
  have h := ExecutionPlan.lane_checked accepted region block
  simp only [check,node,Bool.and_eq_true,decide_eq_true_eq] at h
  exact ⟨h.2.1.1.1,h.2.1.1.2,ranked_result r h.1 h.2.2 run⟩


/-- The integer sum for one output at depth n before word truncation.
    Per-stage word wrapping and a single final truncation coincide. -/
def coefficient (inputs : List Int) : Nat → Nat → Int
  | 0, i => inputs[i]?.getD 0
  | n+1, i =>
    let j := low n i
    let x := coefficient inputs n j
    let y := coefficient inputs n (j+stride n)
    if plus n i then x + y else x - y

def BinaryValues (r : Run) (code : Array WordOp) : Prop :=
  ∀ i op x y, code[i]? = some (.binary op false x y) →
    r.s i = evalBinary op false (r.s x) (r.s y)

theorem wire_value (r : Run) {code : Array WordOp} (eqs : BinaryValues r code)
    (inputs : List Nat) (n i reg : Nat) (h : wire code inputs n i reg) :
    r.s reg = BitVec.ofInt 32 (coefficient (inputs.map (signed r)) n i) := by
  induction n generalizing i reg with
  | zero =>
    have found := beq_iff_eq.mp h
    simp [coefficient,List.getElem?_map,found,signed]
  | succ n ih =>
    rw [wire] at h
    split at h <;> try contradiction
    rename_i op a b defn
    simp only [Bool.and_eq_true,decide_eq_true_eq] at h
    obtain ⟨⟨⟨⟨e,_⟩,_⟩,l⟩,u⟩ := h
    rw [eqs _ _ _ _ defn,e,ih _ _ l,ih _ _ u,coefficient]
    cases plus n i <;> simp [evalBinary,Int.sub_eq_add_neg,BitVec.ofInt_add,
      BitVec.ofInt_neg,BitVec.sub_eq_add_neg]

theorem matrix (inputs : List Int) (eight : inputs.length = 8) :
    (List.range 8).map (coefficient inputs 3) = fwht8 inputs := by
  rcases inputs with _ | ⟨a,xs⟩ <;> simp at eight
  iterate 7
    rcases xs with _ | ⟨_,xs⟩ <;> simp at eight
  subst xs
  rfl

theorem mask (x : Int) : (BitVec.ofInt 32 x).toInt = maskDeclInt .i32 x := by
  rw [BitVec.toInt_eq_toNat_cond, BitVec.toNat_ofInt,maskDeclInt]
  let u := (x % 4294967296).toNat
  change (if 2*u < 4294967296 then (u : Int) else (u : Int) - 4294967296) =
    if u ≥ 2147483648 then (u : Int) - 4294967296 else (u : Int)
  split <;> split <;> omega

theorem transform_value (r : Run) (ok : bounds ops.toArray b)
    (valid : transform ops.toArray b) (run : BinaryValues r ops.toArray) :
    b.outputs.map (signed r) =
      (fwht8 (b.inputs.map (signed r))).map (maskDeclInt .i32) := by
  obtain ⟨inLen,outLen,_⟩ := sizes ok
  have width : (b.inputs.map (signed r)).length = 8 := by simp [inLen]
  rw [← matrix _ width]
  apply List.ext_getElem
  · simp [outLen]
  intro i left right
  simp only [List.length_map,List.length_range] at right
  have hit := List.all_eq_true.mp valid i (List.mem_range.mpr right)
  have lt : i < b.outputs.length := by omega
  rw [List.getElem?_eq_getElem lt] at hit
  have found := wire_value r run b.inputs 3 i b.outputs[i] hit
  simp only [List.getElem_map,List.getElem_range,signed,found,mask]

theorem plan_transform (r : Run) (accepted : ExecutionPlan.build tp lay = .ok p)
    (region : g ∈ p.regions) (block : b ∈ g.blocks)
    {src dst : ColRef} (node : b.op = .parLinearOp .fwht ⟨"",0⟩ src dst)
    (run : BinaryValues r g.ops.toArray) (weights : List Int) :
    b.outputs.map (signed r) =
      (evalLinearOpKind .fwht (b.inputs.map (signed r)) weights).map (maskDeclInt .i32) := by
  have h := ExecutionPlan.lane_checked accepted region block
  simp only [check,node,Bool.and_eq_true] at h
  rw [transform_value r h.1 h.2.2 run,evalLinearOpKind]
  have width : (b.inputs.map (signed r)).length = 8 := by simp [(sizes h.1).1]
  generalize b.inputs.map (signed r) = xs at *
  cases xs with
  | nil => contradiction
  | cons x xs => rw [evalFwhtVec,ite_eq_left (beq_iff_eq.mpr width)] <;> simp
end WrelaVerify.LaneExact