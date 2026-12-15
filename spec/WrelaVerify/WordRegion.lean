import WrelaIR.WordEval
import WrelaBackends.WordRegion

namespace WrelaIR.WordRegion

/-- The SIMD commit may add the original lane after the gather, even
    when a signed transfer wraps. This is a word identity only. -/
theorem deferred_sum (x : BitVec 32) (ds : List (BitVec 32)) :
    ds.foldl (· + ·) x = ds.foldl (· + ·) 0 + x := by
  induction ds generalizing x with
  | nil => simp
  | cons a ds ih =>
    simp only [List.foldl_cons]
    rw [ih (x+a), ih (0+a)]
    ac_rfl

variable {α : Type}

/-- For a fixed lane, input snapshot and pure operator semantics, each
    register contains the result of its defining operation. -/
def Models (eval : WordOp → List (Option α) → α) (ops : List WordOp) (regs : List α) : Prop :=
  regs.length = ops.length ∧ ∀ i op, ops[i]? = some op →
    (∀ j ∈ operands op, j < i) ∧ regs[i]? = some (eval op ((operands op).map (fun j => regs[j]?)))

/-- Moving a register to a surrounding coordinate loop is valid for
    every pair of iterations with the same outer coordinates. The two
    interpretations can differ on *all* inner axes. They agree on the
    immutable lane inputs, loads and pure operations. -/
theorem gather_invariant {axes : Nat} {ops : List WordOp} {scope : Array Nat}
    (checked : checkScopes axes ops scope = true)
    {a b : WordOp → List (Option α) → α} {x y : List α}
    (mx : Models a ops x) (my : Models b ops y) (depth : Nat)
    (inputs : ∀ op k, minScope op = some k → k ≤ depth → ∀ args, a op args = b op args)
    (i : Nat) (hi : i < ops.length) (moved : scope[i]?.getD 0 ≤ depth) :
    x[i]? = y[i]? := by
  induction i using Nat.strongRecOn with
  | ind i ih =>
    have h := List.getElem?_eq_getElem hi
    obtain ⟨k, hk, low, _, deps⟩ := checkScopes_sound checked h
    rw [(mx.2 i _ h).2, (my.2 i _ h).2, inputs _ k hk (Nat.le_trans low moved)]
    congr 2
    apply List.map_congr_left
    intro j hj
    obtain ⟨lt, le⟩ := deps j hj
    exact ih j lt (Nat.lt_trans lt hi) (Nat.le_trans le moved)

/-- Value numbering in the emitted word DAG. A reusable definition and
    a fresh one both return the value of the requested operation, preserving
    the semantics of every earlier register (even if unused by this op). -/
theorem reuseAt_value (slot : Nat) (eval : WordOp → List (Option α) → α)
    {ops : List WordOp} {regs : List α} (m : Models eval ops regs) (op : WordOp)
    (live : ∀ j ∈ operands op, j < ops.length) :
    ∃ regs', Models eval (reuseAt ops op slot).1 regs' ∧
      regs'[(reuseAt ops op slot).2]? = some (eval op ((operands op).map (fun j => regs[j]?))) ∧
      ∀ i < regs.length, regs'[i]? = regs[i]? := by
  dsimp only [reuseAt]
  split
  · rename_i h
    exact ⟨regs,m,(m.2 _ _ h).2,fun _ _ => rfl⟩
  · let v := eval op ((operands op).map (fun j => regs[j]?))
    have old (i : Nat) (hi : i < regs.length) : (regs ++ [v])[i]? = regs[i]? :=
      List.getElem?_append_left hi
    have stable (o : WordOp) (ho : ∀ j ∈ operands o, j < ops.length) :
        (operands o).map (fun j => (regs ++ [v])[j]?) = (operands o).map (fun j => regs[j]?) :=
      List.map_congr_left (fun j hj => old j (m.1.symm ▸ ho j hj))
    have hv : (regs ++ [v])[ops.length]? = some v := by rw [← m.1]; simp
    refine ⟨regs ++ [v], ⟨by simp [m.1], ?_⟩, hv, old⟩
    intro i other h
    by_cases hi : i < ops.length
    · rw [List.getElem?_append_left hi] at h
      obtain ⟨scope, val⟩ := m.2 _ _ h
      refine ⟨scope, ?_⟩
      rw [old i (m.1.symm ▸ hi), stable other (fun j hj => Nat.lt_trans (scope j hj) hi)]
      exact val
    · have lt := List.getElem?_eq_some_iff.mp h
      obtain ⟨bound, alt⟩ := lt
      clear alt
      simp only [List.length_append, List.length_cons, List.length_nil] at bound
      have eq : i = ops.length := by omega
      subst i
      change (ops ++ [op])[ops.length]? = some other at h
      have hlast : (ops ++ [op])[ops.length]? = some op := by simp
      rw [hlast] at h
      injection h with h
      subst other
      exact ⟨live, by rw [stable op live]; exact hv⟩

theorem intern_value (eval : WordOp → List (Option α) → α)
    {ops : List WordOp} {regs : List α} (m : Models eval ops regs) (op : WordOp)
    (live : ∀ j ∈ operands op, j < ops.length) :
    ∃ regs', Models eval (intern ops op).1 regs' ∧
      regs'[(intern ops op).2]? = some (eval op ((operands op).map (fun j => regs[j]?))) ∧
      ∀ i < regs.length, regs'[i]? = regs[i]? := by
  exact reuseAt_value _ eval m op live

open WrelaLang WrelaCore

/-- The accepted source clock, the register interpreter and the backend
    mask all use the same entering tick. No initial phase restriction. -/
theorem clockPeriod_sound (p : ParProg) (sp : Span) (clk : ClockId) (period : Nat)
    (accepted : clockPeriod p sp clk = .ok period) (m : Mem) (tick : Nat) :
    clockFiresAt p.prog.env p.types p.layout m tick clk = (tick % period == 0) ∧
    tick &&& (period - 1) = tick % period := by
  cases clk with
  | always =>
    simp [clockPeriod] at accepted
    subst period
    simp [clockFiresAt, clockFiresAtFuel,Nat.mod_one]
  | clk name =>
    cases h : p.prog.env.findClock name with
    | none => simp [clockPeriod,h,CheckM.fail] at accepted
    | some rate =>
      cases rate <;> simp [clockPeriod,h,CheckM.fail] at accepted <;> subst period <;>
        refine ⟨?_,?_⟩
      all_goals first
        | exact Nat.and_two_pow_sub_one_eq_mod tick 0
        | exact Nat.and_two_pow_sub_one_eq_mod tick 2
        | exact Nat.and_two_pow_sub_one_eq_mod tick 4
        | exact Nat.and_two_pow_sub_one_eq_mod tick 6
        | simp [clockFiresAt,clockFiresAtFuel,h,Nat.mod_one]

/-- A pair of directed transfers with arbitrary (possibly negative) word
    amounts. The gather subtracts the reversed debit, so the two commits
    agree individually with executing the transfers in source order. -/
theorem paired_gather (x y forward reverse : BitVec 32) :
    let a := evalBinary .sub false 0 forward
    let b := evalBinary .sub false 0 reverse
    let u := evalBinary .add false x (evalBinary .sub false a b)
    let v := evalBinary .add false y (evalBinary .sub false b a)
    u = x - forward + reverse ∧ v = y + forward - reverse ∧ u + v = x + y := by
  have h (a b : BitVec 32) : evalBinary .sub false (evalBinary .sub false 0 a)
      (evalBinary .sub false 0 b) = -a + b := by
    change (0#32 - a) - (0#32 - b) = _
    rw [BitVec.sub_eq_add_neg, BitVec.sub_eq_add_neg, BitVec.sub_eq_add_neg,
        BitVec.zero_add, BitVec.zero_add, BitVec.neg_neg]
  simp only [h]
  simp only [evalBinary, BitVec.sub_eq_add_neg]
  refine ⟨by ac_rfl, by ac_rfl, ?_⟩
  calc
    _ = (x + y) + ((forward + -forward) + (reverse + -reverse)) := by ac_rfl
    _ = x + y := by simp [BitVec.add_right_neg]

set_option maxRecDepth 4096 in
/-- Halfword stores can be staged independently before the v128 blend.
    Both masks can be false and either neighbor may saturate or change sign. -/
theorem packed_blend (old lo hi : BitVec 32) (even odd : Bool) :
    let low : BitVec 32 := 65535
    let high := ~~~low
    let writeLow := fun w => if even then (w &&& high) ||| (lo &&& low) else w
    let writeHigh := fun w => if odd then (w &&& low) ||| ((hi <<< 16) &&& high) else w
    (writeLow old &&& low) ||| (writeHigh old &&& high) = writeHigh (writeLow old) := by
  generalize (65535 : BitVec 32) = mask
  dsimp only
  apply BitVec.eq_of_getLsbD_eq
  intro i hi'
  cases even <;> cases odd <;>
    simp only [Bool.false_eq_true, ↓reduceIte, BitVec.getLsbD_or, BitVec.getLsbD_and,
      BitVec.getLsbD_not] <;>
    cases h : mask.getLsbD i <;> simp_all

end WrelaIR.WordRegion

namespace WrelaVerify.WordCode
open WrelaBackends WrelaBackends.WordCode WrelaIR WrelaIR.WordRegion WrelaCore

variable (L : MemoryLayout) (sub loopF : List WasmInstrV2 → WasmStateV2 → WasmStateV2)
    (stk loc : List WasmValV2) (m : Mem)

/-- Evaluation of the actual emitter's operand fetches and binary opcode.
    The untouched stack suffix, locals and memory are part of the result. -/
theorem scalar_binary (base axis i j : Nat) (op : WordBin) (signed : Bool)
    (x y : BitVec 32) (hi : loc.getD (2+i) (.i32 0) = .i32 x)
    (hj : loc.getD (2+j) (.i32 0) = .i32 y) :
    evalWasmSeqWith L sub loopF (wasmOp base axis (.binary op signed i j))
      ⟨stk,loc,m,.normal⟩ = ⟨.i32 (evalBinary op signed x y) :: stk,loc,m,.normal⟩ := by
  by_cases guard : op = .udiv
  · subst op
    simp at hi hj
    by_cases h : y = 0#32 <;>
      simp [wasmOp,getReg,evalWasmSeqWith,evalWasmInstrWith,WasmValV2.asI32,hi,hj,
        evalBinary,h]
  simp only [wasmOp, guard, ↓reduceIte]
  change evalWasmInstrWith L sub loopF
    ⟨loc.getD (2+j) (.i32 0) :: loc.getD (2+i) (.i32 0) :: stk,loc,m,.normal⟩
    (wasmBin signed op) = _
  rw [hi,hj]
  cases op <;> cases signed <;> first | contradiction | rfl | simp [wasmBin,evalWasmInstrWith,WasmValV2.asI32,evalBinary]
  all_goals split <;> rename_i h <;> simp only [h, ↓reduceIte]

theorem scalar_choose (base axis c i j : Nat) (flag x y : BitVec 32)
    (hc : loc.getD (2+c) (.i32 0) = .i32 flag)
    (hi : loc.getD (2+i) (.i32 0) = .i32 x)
    (hj : loc.getD (2+j) (.i32 0) = .i32 y) :
    evalWasmSeqWith L sub loopF (wasmOp base axis (.choose c i j))
      ⟨stk,loc,m,.normal⟩ = ⟨.i32 (if flag != 0 then x else y) :: stk,loc,m,.normal⟩ := by
  change evalWasmInstrWith L sub loopF
    ⟨loc.getD (2+c) (.i32 0) :: loc.getD (2+j) (.i32 0) :: loc.getD (2+i) (.i32 0) :: stk,loc,m,.normal⟩
    .select = _
  rw [hc,hi,hj]
  simp only [evalWasmInstrWith,WasmValV2.asI32]
  simp [apply_ite WasmValV2.i32]

private theorem join_nat (hi lo : BitVec 32) :
    (hi ++ lo).toNat = lo.toNat + hi.toNat * 4294967296 := by
  rw [BitVec.toNat_append, Nat.shiftLeft_eq, Nat.mul_comm, ← Nat.two_pow_add_eq_or_of_lt lo.isLt]
  omega

private theorem low (hi lo : BitVec 32) : (hi ++ lo).toNat % 4294967296 = lo.toNat := by
  rw [join_nat]
  omega

private theorem high (hi lo : BitVec 32) : (hi ++ lo).toNat / 4294967296 = hi.toNat := by
  rw [join_nat]
  omega

private theorem joined (hi lo : BitVec 32) :
    BitVec.ofNat 64 (lo.toNat + hi.toNat * 4294967296) = hi ++ lo := by
  rw [← join_nat]
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (hi ++ lo).isLt]

private theorem mul_lane (a b : BitVec 32) :
    a.toNat * b.toNat % 4294967296 = (a*b).toNat := (BitVec.toNat_mul a b).symm

private theorem add_lane (a b : BitVec 32) :
    (a.toNat + b.toNat) % 4294967296 = (a+b).toNat := (BitVec.toNat_add a b).symm

private theorem sub_lane (a b : BitVec 32) :
    (a.toNat + 4294967296 - b.toNat) % 4294967296 = (a-b).toNat := by
  rw [BitVec.toNat_sub]
  omega

/-- Every admitted SIMD binary operation implements four scalar graph
    operations. No equality of lanes, signed range or alignment premise. -/
theorem vector_binary (base start i j : Nat) (op : WordBin) (signed : Bool)
    (x y z w a b c d : BitVec 32) (code : List WasmInstrV2)
    (admitted : vectorOp base start (.binary op signed i j) = some code)
    (hi : loc.getD (start+i) (.i32 0) = .v128 (y ++ x) (w ++ z))
    (hj : loc.getD (start+j) (.i32 0) = .v128 (b ++ a) (d ++ c)) :
    evalWasmSeqWith L sub loopF code ⟨stk,loc,m,.normal⟩ =
    ⟨.v128 (evalBinary op signed y b ++ evalBinary op signed x a)
       (evalBinary op signed w d ++ evalBinary op signed z c) :: stk,loc,m,.normal⟩ := by
  have fetch (instr : WasmInstrV2) :
      evalWasmSeqWith L sub loopF [.localGet (start+i),.localGet (start+j),instr] ⟨stk,loc,m,.normal⟩ =
      evalWasmInstrWith L sub loopF
        ⟨.v128 (b ++ a) (d ++ c) :: .v128 (y ++ x) (w ++ z) :: stk,loc,m,.normal⟩ instr := by
    rw [← hi,← hj]
    rfl
  cases op <;> simp [vectorOp] at admitted <;> subst code <;> rw [fetch] <;>
    simp only [evalWasmInstrWith,WasmValV2.asV128,wasmI32x4Add,wasmAddPair,wasmI32x4Sub,
      wasmI32x4Mul,evalBinary,← BitVec.and_append,← BitVec.or_append,← BitVec.xor_append,
      low,high,add_lane,sub_lane,mul_lane,joined] <;> try rfl

end WrelaVerify.WordCode
