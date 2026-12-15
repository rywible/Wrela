/- Execute a register interval of the WGSL AST. A continuation can read
   every published slot. The interval itself has no memory writes. -/
import Std.Data.String.ToNat
import WrelaVerify.Registers

namespace WrelaVerify.Regs
open WrelaIR WrelaIR.WordRegion WrelaIR.LaneCheck WrelaVerify.LineRegs
open WrelaBackends WrelaBackends.WordCode
open Rank

variable (id : Word) (m : Shader.Heap) (e : Shader.Locals) (load : Nat → WgslExpr → WgslExpr)

theorem shader_binary (op : WordBin) (sign : Bool) (i j : Nat) (x y : Word)
    (a : e s!"r{i}" = some x) (b : e s!"r{j}" = some y) :
    Shader.eval id m e (wgslOp load (.binary op sign i j)) =
      some (evalBinary op sign x y) := by
  simp at a b
  by_cases guard : op = .udiv
  · subst op
    by_cases h : y = 0#32 <;>
      simp [wgslOp,wgslBin,reg,Shader.eval,Shader.compareWords,evalBinary,a,b,h]
  cases op <;> try contradiction
  all_goals cases sign <;>
    simp [wgslOp,wgslBin,reg,Shader.eval,Shader.compareWords,Shader.compareSigned,
      a,b,evalBinary,BitVec.lt_def,BitVec.le_def]

theorem reg_inj {i j : Nat} (h : s!"r{i}" = s!"r{j}") : i = j := by
  apply Nat.repr_injective
  exact (String.append_right_inj "r").mp h

def ShaderReady (s : Registers) (env : Shader.Locals) (inputs : List Nat) (start i : Nat) :=
  ∀ j, Seen inputs start i j → env s!"r{j}" = some (s j)

theorem shader_value {op : WordOp} (s : Registers) (arith : arithmetic op)
    (ready : ∀ j ∈ operands op, e s!"r{j}" = some (s j)) :
    Shader.eval id m e (wgslOp load op) = compute s op := by
  cases op <;> simp only [arithmetic] at arith <;> try contradiction
  case literal =>
    simp [compute,result,wgslOp,Shader.eval,of_decide_eq_true arith]
  case binary =>
    exact shader_binary _ _ _ _ _ _ _ _ _ _ (ready _ (by simp [operands]))
      (ready _ (by simp [operands]))
  case choose =>
    simp [operands] at ready
    simp [compute,result,IndexedWord.choose,wgslOp,reg,Shader.eval,Shader.compareWords,
      ready.1,ready.2.1,ready.2.2]


theorem shader_exec (s : Registers) (inputs : List Nat) (start i : Nat) (ops : List WordOp)
    (ok : straight inputs start i ops) (steps : Follows (lane s) i ops)
    (ready : ShaderReady s e inputs start i) :
    ∃ out, ShaderReady s out inputs start (i+ops.length) ∧
      (∀ name, (∀ j, i ≤ j → j < i+ops.length → name ≠ s!"r{j}") → out name = e name) ∧
      ∀ rest, Shader.exec id (shaderCode load i ops ++ rest) e m = Shader.exec id rest out m := by
  induction ops generalizing i e with
  | nil =>
    refine ⟨e,ready,fun _ _ => rfl,fun _ => rfl⟩
  | cons op ops ih =>
    obtain ⟨arith,addr,valid⟩ := reads ok
    obtain ⟨eq,tail⟩ := steps
    have value : Shader.eval id m e (wgslOp load op) = some (s i) :=
      (shader_value _ _ _ _ s arith (fun j h => ready j (addr j h))).trans eq.symm
    let next := Shader.extend e s!"r{i}" (s i)
    have new : ShaderReady s next inputs start (i+1) := by
      intro j valid
      by_cases same : j = i
      · subst j; simp [next,Shader.extend]
      · have old := ready j ⟨by have := valid.1; omega,valid.2⟩
        have names : s!"r{j}" ≠ s!"r{i}" := fun h => same (reg_inj h)
        unfold next Shader.extend
        rw [ite_eq_right (mt beq_iff_eq.mp names)]
        exact old
    obtain ⟨out,bound,preserve,run⟩ := ih next _ valid tail new
    rw [List.length_cons,show i+(ops.length+1) = i+1+ops.length by omega]
    refine ⟨out,bound,?_,?_⟩
    · intro name outside
      rw [preserve name (fun j lo hi => outside j (by omega) hi)]
      unfold next Shader.extend
      rw [ite_eq_right (mt beq_iff_eq.mp (outside _ (by omega) (by omega)))]
    · intro rest
      have bind : Shader.step id (bindShader load op i) e m = some (next,m) := by
        simp [bindShader,Shader.step,value,next]
      rw [shaderCode,List.cons_append,Shader.exec,bind]
      exact run rest

theorem Block.shader {ops : List WordOp} {b : LaneBlock} {k : Nat}
    (checked : Block ops b k) (initial : Registers)
    (given : ∀ j ∈ b.inputs, e s!"r{j}" = some (initial j)) :
    ∃ out : Shader.Locals,
      b.outputs.map (fun j => (out s!"r{j}").map BitVec.toInt) =
        (ranked8 k (b.inputs.map (signed (lane initial)))).map some ∧
      (∀ j < b.start, out s!"r{j}" = e s!"r{j}") ∧
      ∀ rest, Shader.exec id (shaderCode load b.start (code ops b) ++ rest) e m =
        Shader.exec id rest out m := by
  obtain ⟨s,pre,steps,correct⟩ := checked.run initial
  have beginReady : ShaderReady s e b.inputs b.start b.start := by
    intro j seen
    have mem := seen.2.resolve_left (Nat.not_le.mpr seen.1)
    rw [pre j seen.1,given _ mem]
  obtain ⟨out,final,preserve,run⟩ := shader_exec id m e load _ _ _ _ _ checked.order steps beginReady
  rw [checked.size] at final
  refine ⟨out,?_,?_,run⟩
  · rw [← correct,List.map_map]
    refine List.map_congr_left (fun j hj => ?_)
    have range := checked.outputs j hj
    rw [final j ⟨range.2,.inl range.1⟩]
    rfl
  · intro i hi
    exact preserve _ (fun j lo _ eq => (Nat.ne_of_lt (Nat.lt_of_lt_of_le hi lo)) (reg_inj eq))
end WrelaVerify.Regs