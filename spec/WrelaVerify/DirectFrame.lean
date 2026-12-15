/- Complete memory outside the binding seen by the u32 shader. This
   includes the final zero to three bytes of a non-word-sized state. -/
import WrelaVerify.DirectIsolation
import WrelaBackends.WasmLoops

namespace WrelaVerify.Shader
open WrelaCore WrelaBackends WrelaLang

def wordCount (l : MemoryLayout) := min (l.stateBytes / 4) (2^32)

def outside (l : MemoryLayout) (m : Mem) : Mem :=
  {m with state := ofBytesList ((byteList m.state).drop (wordCount l * 4))}

theorem drop_patch {bs patch : List UInt8} {off count : Nat}
    (inside : off + patch.length ≤ bs.length) (past : off + patch.length ≤ count) :
    (spliceSlice bs off patch).drop count = bs.drop count := by
  unfold spliceSlice
  have len : (bs.take off ++ patch).length = off + patch.length := by
    rw [List.length_append,List.length_take,Nat.min_eq_left (by omega)]
  rw [List.drop_append,List.drop_of_length_le (by omega),
    List.nil_append,List.drop_drop,len,Nat.add_sub_of_le past]

theorem outside_store {m : Mem} {l : MemoryLayout} (wf : WFLayout l m)
    {off : Nat} (aligned : off % 4 = 0) (fits : off + 4 ≤ 2^32 * 4)
    (bound : off + 4 ≤ l.stateBytes) (v : Word) :
    outside l (wasmMemWriteU32 l m off v) = outside l m := by
  have past : off + 4 ≤ wordCount l * 4 := by unfold wordCount; omega
  unfold wasmMemWriteU32
  rw [wasmAddrToSpan_state _ _ _ (by omega)]
  simp only [Mem.writeSpan,getSeg,byteList_length,wfLayout_state_size wf,encodeLEBytes_length,
    bound,beq_self_eq_true,decide_true,↓reduceIte,Bool.and_self]
  simp only [outside,setSeg,byteList_ofBytesList]
  rw [drop_patch (by rw [byteList_length,wfLayout_state_size wf,encodeLEBytes_length]; exact bound)
    (by rw [encodeLEBytes_length]; exact past)]

theorem outside_tick {m : Mem} {l : MemoryLayout} (wf : WFLayout l m)
    (size : 4 ≤ l.stateBytes) (v : Word) :
    outside l ((tickLens.write m v).getD m) = outside l m := by
  have eq := outside_store wf (off := 0) rfl (by decide) size v
  rw [wasmMemWriteU32,wasmAddrToSpan_state _ _ _ (by omega)] at eq
  unfold tickLens MemLens.write MemLens.u32Lens
  dsimp only
  cases h : m.writeSpan { seg:=.state, off:=0, len:=4 } (encodeLEBytes 4 v.toNat) <;>
    rw [h] at eq <;> exact eq


def piece (m : Mem) (i : Nat) := ((byteList m.state).drop (i*4)).take 4

theorem view_piece {m : Mem} {l : MemoryLayout} (wf : WFLayout l m)
    {i : Nat} (lt : i < wordCount l) :
    (view m (BitVec.ofNat 32 i)).map (fun w => encodeLEBytes 4 w.toNat) =
      some (piece m i) := by
  unfold wordCount at lt
  have bound : i*4+4 ≤ l.stateBytes := by omega
  have len : (piece m i).length = 4 := by
    rw [piece,List.length_take,List.length_drop,byteList_length,wfLayout_state_size wf]
    omega
  have low : decodeLEBytes (piece m i) < 2^32 := by
    have h := WrelaBackends.decodeLEBytes_lt (piece m i)
    rw [len] at h
    exact h
  simp only [view,cell,MemLens.u32Lens,MemLens.read,Mem.readSpan,getSeg,
    index32 (show i < 2^32 by omega),byteList_length,wfLayout_state_size wf,bound,↓reduceIte,
    Option.bind_some,← piece.eq_def,len,beq_self_eq_true,Option.map_some,BitVec.toNat_ofNat,
    Nat.mod_eq_of_lt low]
  have roundtrip := encodeLEBytes_decodeLEBytes (piece m i)
  rw [len] at roundtrip
  exact congrArg some roundtrip

theorem view_complete {m n : Mem} {l : MemoryLayout} (a : WFLayout l m) (b : WFLayout l n)
    (rest : outside l m = outside l n) (same : view m = view n) : m = n := by
  have pre : ∀ k ≤ wordCount l, (byteList m.state).take (k*4) = (byteList n.state).take (k*4) := by
    intro k
    induction k with
    | zero => intros; rfl
    | succ i ih =>
      intro hi
      have eq := view_piece a hi
      rw [same,view_piece b hi] at eq
      rw [Nat.succ_mul,List.take_add,List.take_add,ih (by omega)]
      exact congrArg _ (Option.some.inj eq.symm)
  have join (x : Mem) : x =
      setSeg (outside l x) .state
        (ofBytesList ((byteList x.state).take (wordCount l*4) ++ byteList (outside l x).state)) := by
    simp only [outside,setSeg,byteList_ofBytesList,List.take_append_drop,ofBytesList_byteList]
  exact (join m).trans (by rw [pre _ (Nat.le_refl _),rest]; exact (join n).symm)
end WrelaVerify.Shader
