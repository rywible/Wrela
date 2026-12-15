import WrelaBackends.TileArgs
import WrelaVerify.DirectMachine

/- An immutable operand buffer is permitted only when specialization
   reproduces the full closed shader, including barriers and all branches. -/
namespace WrelaVerify.TileOperands
open WrelaCore WrelaIR WrelaBackends TileArgs

variable {m : WgslModule} {p : Package} {rs : List WordRegion}

theorem prepared (ok : prepare rs m = .ok p) (someValues : p.words.size ≠ 0) :
    valid m p = true := by
  simp only [prepare,bind,Except.bind, pure, Except.pure] at ok
  split at ok
  · cases ok
    contradiction
  split at ok
  · cases ok
    contradiction
  split at ok
  · cases ok
    assumption
  · contradiction

theorem resolves (ok : valid m p = true) :
    wellFormedWgsl p.code = true ∧ specialize p = some m ∧
    (∀ v ∈ p.words, v < 2^32) ∧ p.words.size < 2^30 := by
  unfold valid at ok
  split at ok <;> try contradiction
  rename_i candidate equation
  simp only [Bool.and_eq_true,beq_iff_eq,decide_eq_true_eq] at ok
  obtain ⟨⟨⟨⟨⟨⟨_,size⟩,words⟩,wf⟩,shader⟩,wf'⟩,text⟩ := ok
  have eq : candidate = m := by
    have joined : emitWgslText candidate = emitWgslText m := by
      simp only [emitWgslText,text]
    have := decode_emit_wgsl candidate wf'
    rw [joined,decode_emit_wgsl m wf] at this
    exact (Option.some.inj this).symm
  refine ⟨shader, eq ▸ equation,?_,size⟩
  intro v hv
  obtain ⟨i,hi,rfl⟩ := Array.mem_iff_getElem.mp hv
  exact of_decide_eq_true (Array.all_eq_true.mp words i hi)

theorem decoded (ok : prepare rs m = .ok p) (someValues : p.words.size ≠ 0) :
    ∃ sh, decodeWgslText (emitWgslText p.code) = some sh ∧
      specialize {p with code := sh} = some m := by
  obtain ⟨wf,eq,_⟩ := resolves (prepared ok someValues)
  exact ⟨p.code,decode_emit_wgsl _ wf,eq⟩


private theorem at_word {xs : List Nat} {i v : Nat} (h : xs[i]? = some v) :
    ((xs.flatMap (encodeLEBytes 4)).drop (i*4)).take 4 = encodeLEBytes 4 v := by
  induction xs generalizing i with
  | nil => simp at h
  | cons a xs ih =>
    rw [List.flatMap_cons]
    cases i with
    | zero =>
      simp only [List.getElem?_cons_zero,Option.some.injEq] at h
      subst v
      simp only [Nat.zero_mul,List.drop_zero]
      rw [List.take_append_of_le_length (by simp),List.take_of_length_le (by simp)]
    | succ i =>
      rw [Nat.succ_mul,Nat.add_comm,← List.drop_drop]
      have hd := List.drop_left (l₁ := encodeLEBytes 4 a) (l₂ := xs.flatMap (encodeLEBytes 4))
      rw [encodeLEBytes_length] at hd
      rw [hd]
      exact ih h

theorem byte_size (p : Package) : p.bytes.size = p.words.size * 4 := by
  simp [Package.bytes,ByteArray.size,List.length_flatMap]
  rw [show (fun (_ : Nat) => 4) = Function.const Nat 4 from rfl,List.map_const,List.sum_replicate_nat]
  simp

def readBuffer (bs : ByteArray) (i : Nat) : Option Shader.Word :=
  if i*4 + 4 ≤ bs.size then
    some (BitVec.ofNat 32 (decodeLEBytes (((byteList bs).drop (i*4)).take 4)))
  else none

theorem bytes (ok : valid m p) {i v : Nat} (h : p.words[i]? = some v) :
    i < 2^32 ∧ readBuffer p.bytes i = some (BitVec.ofNat 32 v) := by
  obtain ⟨_,_,range,lim⟩ := resolves ok
  have hl : p.words.toList[i]? = some v := by simpa using h
  obtain ⟨hi,hv⟩ := getElem?_eq_some_iff.mp h
  have small := range v (Array.mem_of_getElem hv)
  have bound : i*4 + 4 ≤ p.bytes.size := by rw [byte_size]; omega
  refine ⟨by omega, ?_⟩
  rw [readBuffer,ite_eq_left bound]
  simp only [byteList,Package.bytes,List.toList_toArray,at_word hl,decodeLEBytes_encodeLEBytes]
  rw [Nat.mod_eq_of_lt (show v < 256 ^ 4 by omega)]

theorem load (ok : valid m p) (name : String) (i pos next : Nat) (stmt : WgslStmt)
    (read : (loadWord p.words (reference name i)).run pos = some (stmt,next)) :
    ∃ v, pos = i ∧ next = i + 1 ∧ stmt = .letBind name .u32 (.litU32 v) ∧
      p.words[i]? = some v ∧ readBuffer p.bytes i = some (BitVec.ofNat 32 v) := by
  simp [loadWord,reference,StateT.run] at read
  obtain ⟨eq,v,hw,hs,hn⟩ := read
  exact ⟨v,eq.symm,hn.symm,hs.symm,hw,(bytes ok hw).2⟩


/-- Execute an indexed read directly against the immutable bytes,
    leaving the writable heap untouched. -/
def operandStep (bs : ByteArray) (env : Shader.Locals) (heap : Shader.Heap) :
    WgslStmt → Option (Shader.Locals × Shader.Heap)
  | .letBind name .u32 (.index "tile_words" (.litU32 j)) => do
    guard (j < 2^32)
    let v ← readBuffer bs j
    return (Shader.extend env name v,heap)
  | _ => none

theorem step (ok : valid m p) (name : String) (i pos next : Nat) (stmt : WgslStmt)
    (read : (loadWord p.words (reference name i)).run pos = some (stmt,next))
    (id : Shader.Word) (env : Shader.Locals) (heap : Shader.Heap) :
    operandStep p.bytes env heap (reference name i) = Shader.step id stmt env heap ∧
    ∃ out, Shader.step id stmt env heap = some (out,heap) := by
  obtain ⟨v,_,_,rfl,hv,readValue⟩ := load ok name i pos next stmt read
  obtain ⟨hi,_⟩ := bytes ok hv
  obtain ⟨_,_,range,_⟩ := resolves ok
  obtain ⟨_,eq⟩ := getElem?_eq_some_iff.mp hv
  have small := range _ (Array.mem_of_getElem eq)
  simp [operandStep,reference,guard,hi,readValue,Shader.step,Shader.eval,small]

end WrelaVerify.TileOperands
