/- Execute the real vector and remainder loops. Each iteration is
   related to scalar operations on the caller's current memory. -/
import WrelaBackends.WasmColumn
import WrelaBackends.WasmLoops

namespace WrelaBackends.WasmColumn
open WrelaLang WrelaCore WrelaIR

def Kernel.atIndex (k : Kernel) (l : MemoryLayout) (m : Mem) (i : Nat) :=
  shearAt l k.op (wasmMemReadU32 l m (k.src+i*4)) m (k.dst+i*4)

def Kernel.run (k : Kernel) (l : MemoryLayout) (m : Mem) (start count : Nat) :=
  (List.range count).foldl (fun h j => k.atIndex l h (start+j)) m

theorem run_append (k : Kernel) (l : MemoryLayout) (m : Mem) (i a b : Nat) :
    k.run l m i (a+b) = k.run l (k.run l m i a) (i+a) b := by
  unfold Kernel.run
  rw [List.range_add,List.foldl_append,List.foldl_map]
  simp only [Nat.add_assoc]

theorem run_wf (k : Kernel) (l : MemoryLayout) (m : Mem) (i count : Nat)
    (wf : WFLayout l m) : WFLayout l (k.run l m i count) := by
  induction count with
  | zero => exact wf
  | succ n ih =>
    rw [run_append]
    exact wasmMemWriteU32_preserves_WF _ _ ih _ _

theorem read_after {l : MemoryLayout} {k : Kernel} {n : Nat} (ok : Within l k n)
    (m : Mem) {i j : Nat} (hi : i < n) (hj : j < n) :
    wasmMemReadU32 l (k.atIndex l m i) (k.src+j*4) = wasmMemReadU32 l m (k.src+j*4) := by
  obtain ⟨_,dst,src,apart⟩ := ok
  suffices ∀ v, wasmMemReadU32 l (wasmMemWriteU32 l m (k.dst+i*4) v) (k.src+j*4) =
      wasmMemReadU32 l m (k.src+j*4) from this _
  intro v
  unfold wasmMemWriteU32
  split
  · rename_i h
    unfold wasmMemReadU32
    rw [readSpan_writeSpan_disjoint h]
    rw [wasmAddrToSpan_state _ _ _ (by omega),wasmAddrToSpan_state _ _ _ (by omega)]
    simp [ByteSpan.disjoint]
    omega
  · rfl


theorem run_succ (k : Kernel) (l : MemoryLayout) (m : Mem) (i count : Nat) :
    k.run l m i (count+1) = k.atIndex l (k.run l m i count) (i+count) := by
  rw [run_append]
  simp [Kernel.run,List.range_succ]

theorem read_after_run {l : MemoryLayout} {k : Kernel} {n : Nat} (ok : Within l k n)
    (m : Mem) {i count j : Nat} (hi : i+count ≤ n) (hj : j < n) :
    wasmMemReadU32 l (k.run l m i count) (k.src+j*4) = wasmMemReadU32 l m (k.src+j*4) := by
  induction count with
  | zero => rfl
  | succ t ih =>
    rw [run_succ,read_after ok _ (by omega) hj,ih (by omega)]

def Kernel.vector (k : Kernel) (l : MemoryLayout) (m : Mem) (i : Nat) :=
  let a := wasmMemReadV128 l m (k.dst+i*4)
  let b := wasmMemReadV128 l m (k.src+i*4)
  let lo := match k.op with | .addEq => (wasmI32x4Add a b).1 | .xorEq => a.1 ^^^ b.1
  let hi := match k.op with | .addEq => (wasmI32x4Add a b).2 | .xorEq => a.2 ^^^ b.2
  wasmMemWriteV128 l m (k.dst+i*4) lo hi

theorem vector_exact {l : MemoryLayout} {k : Kernel} {n : Nat} (ok : Within l k n)
    {m : Mem} (wf : WFLayout l m) {i : Nat} (hi : i+4 ≤ n) :
    k.vector l m i = k.run l m i 4 := by
  have d := ok.dst
  have s := ok.src
  have one : ∀ j < 4, k.run l m i (j+1) =
      shearAt l k.op (wasmMemReadU32 l m (k.src+i*4+j*4)) (k.run l m i j) (k.dst+i*4+j*4) := by
    intro j small
    rw [run_succ,Kernel.atIndex,read_after_run ok _ (by omega) (by omega),
        Nat.add_mul,← Nat.add_assoc,← Nat.add_assoc]
  unfold Kernel.vector
  rw [wasmMemReadV128_lanes _ _ wf (k.src+i*4) (by omega)]
  rw [one 3 (by decide),one 2 (by decide),one 1 (by decide),one 0 (by decide)]
  exact wasmV128Shear_four l m wf (k.dst+i*4) (by omega) k.op _ _ _ _

def cursor (t : WasmValV2) (r : List WasmValV2) (m : Mem) (i : Nat)
    (ctrl : WasmCtrl := .normal) : WasmStateV2 :=
  ⟨[],t :: .i32 (BitVec.ofNat 32 (i*4)) :: r,m,ctrl⟩

private theorem disp (i : Nat) (hi : i ≤ 4096) :
    (BitVec.ofInt 32 (Int.ofNat (i*4))).toNat = i*4 := by
  rw [BitVec.toNat_ofInt]
  change (↑(i*4 : Nat) % (2^32 : Int)).toNat = _
  rw [Int.emod_eq_of_lt (by omega) (by omega)]
  rfl

theorem body_step {l : MemoryLayout} {k : Kernel} {n : Nat} (ok : Within l k n)
    {m : Mem} (wf : WFLayout l m) (t : WasmValV2) (r : List WasmValV2)
    (budget d i stop : Nat) (w : Width) (last : i+w.words ≤ stop) (fits : stop ≤ n) :
    evalWasmFuel l budget (d+1) (k.body w stop) (cursor t r m i) =
    cursor t r (k.run l m i w.words) (i+w.words)
      (if i+w.words < stop then .branch 0 else .normal) := by
  have cap := ok.cap
  have addr : (BitVec.ofNat 32 (i*4)).toNat = i*4 := Nat.mod_eq_of_lt (by omega)
  have next : BitVec.ofNat 32 (i*4) + BitVec.ofInt 32 (Int.ofNat (w.words*4)) =
      BitVec.ofNat 32 ((i+w.words)*4) := by
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_add,addr,disp _ (by omega),BitVec.toNat_ofNat,Nat.add_mul]
  have nextAddr : (BitVec.ofNat 32 ((i+w.words)*4)).toNat = (i+w.words)*4 :=
    Nat.mod_eq_of_lt (by omega)
  have ptr : (t :: WasmValV2.i32 (BitVec.ofNat 32 (i*4)) :: r).getD 1 (.i32 0#32) =
      .i32 (BitVec.ofNat 32 (i*4)) := rfl
  have width : k.run l m i w.words = match w with
      | .one => k.atIndex l m i | .four => k.vector l m i := by
    cases w
    · rfl
    · exact (vector_exact ok wf (Nat.le_trans last fits)).symm
  have branch : (((if i+w.words < stop then 1#32 else 0#32) != 0#32) = true) ↔ i+w.words < stop := by
    by_cases test : i+w.words < stop <;> simp [test]
  have cmp : (i+w.words)*4 < stop*4 ↔ i+w.words < stop := by omega
  rw [width,evalWasmFuel]
  cases k with
  | mk dst src op =>
    cases w <;> cases op <;>
      simp only [cursor,Kernel.body,wasmShearScalOp,wasmShearSimdOp,
        evalWasmSeq_cons_normal,evalWasmSeq_nil,evalWasmInstr_localGet,ptr,
        evalWasmInstr_i32Load,evalWasmInstr_i32Store,evalWasmInstr_i32Add,evalWasmInstr_i32Xor,
        evalWasmInstr_v128Load,evalWasmInstr_v128Store,evalWasmInstr_i32x4Add,evalWasmInstr_v128Xor,
        evalWasmInstr_i32Const,evalWasmInstr_localTee,evalWasmInstr_i32LtU,evalWasmInstr_brIf,
        addr,next,nextAddr,disp stop (by omega),cmp,branch,Nat.add_comm (i*4) src,Nat.add_comm (i*4) dst]
    all_goals split <;> simp only [WrelaBackends.listSetAt,Kernel.atIndex,shearAt,Kernel.vector]

theorem run_zero (k : Kernel) (l : MemoryLayout) (m : Mem) (i : Nat) : k.run l m i 0 = m := rfl

theorem loop_exact {l : MemoryLayout} {k : Kernel} {n : Nat} (ok : Within l k n)
    {m : Mem} (wf : WFLayout l m) (t : WasmValV2) (r : List WasmValV2)
    (budget d : Nat) (w : Width) (i count b : Nat) (positive : 0 < count)
    (fuel : count ≤ b) (fits : i + count*w.words ≤ n) :
    evalWasmLoopFuel l (evalWasmFuel l budget (d+1)) b
      (k.body w (i+count*w.words)) (cursor t r m i) =
    cursor t r (k.run l m i (count*w.words)) (i+count*w.words) := by
  induction count generalizing i b m with
  | zero => contradiction
  | succ count ih =>
    cases b with
    | zero => omega
    | succ b =>
      have sum : i + (count+1)*w.words = i + w.words + count*w.words := by
        rw [Nat.succ_mul]
        omega
      have splitRun : k.run l m i ((count+1)*w.words) =
          k.run l (k.run l m i w.words) (i+w.words) (count*w.words) := by
        rw [Nat.succ_mul,Nat.add_comm (count*w.words),run_append]
      rw [evalWasmLoopFuel,body_step ok wf t r _ _ _ _ w (by omega) fits,splitRun,sum]
      cases count with
      | zero =>
        simp only [Nat.zero_mul,Nat.add_zero,Nat.lt_irrefl,↓reduceIte,run_zero,cursor]
      | succ q =>
        have cont : i+w.words < i+w.words+(q+1)*w.words := by
          have hw : 0 < w.words := by cases w <;> decide
          exact Nat.lt_add_of_pos_right (Nat.mul_pos (by omega) hw)
        rw [ite_eq_left cont]
        exact ih (run_wf _ _ _ _ _ wf) _ b (by omega) (by omega) (by omega)

theorem segment_exact {l : MemoryLayout} {k : Kernel} {n : Nat} (ok : Within l k n)
    {m : Mem} (wf : WFLayout l m) (t : WasmValV2) (r : List WasmValV2)
    (budget d : Nat) (w : Width) (i count : Nat) (fuel : count ≤ budget)
    (fits : i + count*w.words ≤ n) :
    evalWasmFuel l budget (d+2) (k.segment w i count) (cursor t r m i) =
      cursor t r (k.run l m i (count*w.words)) (i+count*w.words) := by
  rw [Kernel.segment,evalWasmFuel]
  split
  · rename_i eq
    rw [beq_iff_eq] at eq
    subst count
    rw [Nat.zero_mul,Nat.add_zero]
    rfl
  · rename_i pos
    rw [evalWasmSeq_cons_normal _ _ _ _ _ _ rfl,evalWasmSeq_nil,evalWasmInstr_loop]
    exact loop_exact ok wf t r budget d w i count budget
      (Nat.pos_of_ne_zero (by simpa using pos)) fuel fits

theorem append (l : MemoryLayout) (budget d : Nat) (xs ys : List WasmInstrV2) (s : WasmStateV2) :
    evalWasmFuel l budget (d+1) (xs ++ ys) s =
      evalWasmFuel l budget (d+1) ys (evalWasmFuel l budget (d+1) xs s) := by
  simp only [evalWasmFuel,evalWasmSeq_append]

theorem emit_exact {l : MemoryLayout} {k : Kernel} {n : Nat} (ok : Within l k n)
    {m : Mem} (wf : WFLayout l m) (t ptr : WasmValV2) (r : List WasmValV2)
    (budget d : Nat) (fuel : n ≤ budget) :
    evalWasmFuel l budget (d+2) (k.emit n) ⟨[],t :: ptr :: r,m,.normal⟩ =
      cursor t r (k.run l m 0 n) n := by
  have init :
      evalWasmFuel l budget (d+2) [.i32Const 0,.localSet 1] ⟨[],t :: ptr :: r,m,.normal⟩ =
        cursor t r m 0 := by
    simp only [evalWasmFuel,evalWasmSeq_cons_normal,evalWasmSeq_nil,
      evalWasmInstr_i32Const,evalWasmInstr_localSet]
    rfl
  rw [Kernel.emit,append,append,init,
    segment_exact ok wf t r budget d .four 0 (n/4) (by omega) (by simp [Width.words]; omega)]
  simp only [Width.words,Nat.zero_add]
  rw [segment_exact ok (run_wf _ _ _ _ _ wf) t r budget d .one (n/4*4) (n%4)
        (by omega) (by simp only [Width.words]; omega)]
  have size : n/4*4+n%4 = n := by omega
  simp only [Width.words,Nat.mul_one,size]
  have total := run_append k l m 0 (n/4*4) (n%4)
  rw [Nat.zero_add,size] at total
  rw [total]

end WrelaBackends.WasmColumn
