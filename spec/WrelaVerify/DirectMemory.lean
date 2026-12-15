/- Interpret the storage binding as the actual little-endian state bytes. -/
import WrelaVerify.DirectFrame

namespace WrelaVerify.Shader
open WrelaBackends WrelaBackends.Direct WrelaCore WrelaLang WrelaIR

theorem view_zero (m : Mem) : view m 0 = tickLens.read m := rfl

theorem cells_apart {i j : Word} (ne : i ≠ j) :
    (cell i).span.disjoint (cell j).span = true := by
  change (decide (i.toNat * 4 + 4 ≤ j.toNat * 4) || decide (j.toNat * 4 + 4 ≤ i.toNat * 4)) = true
  have := mt BitVec.toNat_inj.mp ne
  simp only [Bool.or_eq_true,decide_eq_true_eq]
  omega

theorem view_write {m m' : Mem} {i v : Word} (h : (cell i).write m v = some m') :
    view m' = replace (view m) i v := by
  funext j
  unfold view replace
  by_cases eq : j = i
  · subst j
    simpa only [beq_self_eq_true,↓reduceIte] using (cell i).read_write_same h
  · rw [ite_eq_right (by simp [eq])]
    exact MemLens.read_write_disjoint _ _ h (cells_apart (Ne.symm eq))

theorem view_read {m : Mem} {l : MemoryLayout} (wf : WFLayout l m)
    {i : Word} {off : Nat} (addr : i.toNat * 4 = off) (bound : off + 4 ≤ l.stateBytes) :
    view m i = some (wasmMemReadU32 l m off) := by
  subst off
  unfold wasmMemReadU32 view cell MemLens.u32Lens MemLens.read
  rw [wasmAddrToSpan_state _ _ _ (by omega)]
  simp only [Mem.readSpan,getSeg,byteList_length,wfLayout_state_size wf,
    bound,↓reduceIte,Option.bind_some,List.length_take,List.length_drop]
  rw [Nat.min_eq_left (by omega)]
  rfl

theorem store_word {m : Mem} {l : MemoryLayout} (wf : WFLayout l m)
    {i : Word} {off : Nat} (addr : i.toNat * 4 = off) (bound : off + 4 ≤ l.stateBytes) (v : Word) :
    store (view m) i v = some (view (wasmMemWriteU32 l m off v)) := by
  have haveWrite : ∃ next, (cell i).write m v = some next := by
    simp only [cell,MemLens.write,MemLens.u32Lens,Mem.writeSpan,addr,encodeLEBytes_length,getSeg,
      byteList_length,wfLayout_state_size wf,bound,beq_self_eq_true,decide_true]
    exact ⟨_,rfl⟩
  obtain ⟨next,eq⟩ := haveWrite
  have same : wasmMemWriteU32 l m off v = next := by
    subst off
    rw [wasmMemWriteU32,wasmAddrToSpan_state _ _ _ (by omega)]
    change (match (cell i).write m v with | some n => n | none => m) = next
    rw [eq]
  unfold store
  rw [view_read wf addr bound, same, view_write eq]
  rfl

def combine (op : Option ShearOp) (a b : Word) : Word :=
  match op with
  | none => b
  | some .addEq => a+b
  | some .xorEq => a ^^^ b

def applyAt (l : MemoryLayout) (op : Option ShearOp) (off : Nat) (m : Mem) (rhs : Word) :=
  wasmMemWriteU32 l m off (combine op (wasmMemReadU32 l m off) rhs)

theorem evaluated_value (m : Heap) (i : Word) (w : Write) {a b : Word}
    (dst : m (w.dst+i) = some a) (src : read i m w.rhs = some b) :
    result i m w = some (combine w.op a b) := by
  unfold result
  rw [dst,src]
  cases w.op with
  | none => rfl
  | some op => cases op <;> rfl

theorem apply_at {m : Mem} {l : MemoryLayout} (wf : WFLayout l m)
    (w : Write) {i : Word} (inside : i < w.card) {off : Nat}
    (addr : (w.dst+i).toNat * 4 = off) (bound : off + 4 ≤ l.stateBytes)
    {v : Word} (src : read i (view m) w.rhs = some v) :
    applyWrite i (view m) w = some (view (applyAt l w.op off m v)) := by
  rw [applyWrite, ite_eq_left inside, evaluated_value _ _ _ (view_read wf addr bound) src]
  exact store_word wf addr bound _

theorem lane_address {base n i : Nat} (aligned : base % 4 = 0)
    (fits : base + n*4 < 2^30) (lt : i < n) :
    (BitVec.ofNat 32 (base / 4) + BitVec.ofNat 32 i).toNat * 4 = base + i*4 := by
  rw [BitVec.toNat_add, index32 (by omega),index32 (by omega), Nat.mod_eq_of_lt (by omega)]
  omega

def literalWrite (off n : Nat) (op : Option ShearOp) (v : Int) : Write :=
  ⟨BitVec.ofNat 32 n, BitVec.ofNat 32 (off / 4), op, .bits (BitVec.ofInt 32 v)⟩

theorem literal_lane {l : MemoryLayout} {m : Mem} (wf : WFLayout l m)
    {off n i : Nat} (aligned : off % 4 = 0) (fits : off+n*4 < 2^30)
    (bound : off+n*4 ≤ l.stateBytes) (lt : i < n) (op : Option ShearOp) (v : Int) :
    applyWrite (BitVec.ofNat 32 i) (view m) (literalWrite off n op v) =
      some (view (applyAt l op (off+i*4) m (BitVec.ofInt 32 v))) := by
  have inside : BitVec.ofNat 32 i < BitVec.ofNat 32 n := by
    rw [BitVec.lt_def, index32 (by omega),index32 (by omega)]
    exact lt
  exact apply_at wf (literalWrite off n op v) (i := BitVec.ofNat 32 i) inside
    (off := off+i*4) (lane_address aligned fits lt) (by omega) (v := BitVec.ofInt 32 v) rfl

theorem advance_view {l : MemoryLayout} {m : Mem} (wf : WFLayout l m) (cap : 4 ≤ l.stateBytes)
    {t : Word} (tick : tickLens.read m = some t) :
    advance (view m) = some (view ((tickLens.write m (BitVec.ofNat 32 (t.toNat+1))).getD m)) := by
  unfold advance
  rw [view_zero,tick]
  have upd := store_word wf (i := 0) (off := 0) rfl cap (t+1)
  rw [wasmMemWriteU32, wasmAddrToSpan_state _ _ _ (by omega)] at upd
  have eq : BitVec.ofNat 32 (t.toNat+1) = t+1 := by
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_ofNat,BitVec.toNat_add]
    rfl
  rw [eq]
  change store (view m) 0 (t + 1) = _
  rw [upd]
  unfold tickLens MemLens.write MemLens.u32Lens
  cases m.writeSpan {seg:=.state, off:=0,len:=4} (encodeLEBytes 4 (t+1).toNat) <;> rfl

theorem tick_effect (w : Write) (startsAfter : w.dst ≠ 0)
    (inside : w.dst.toNat + w.card.toNat ≤ 2^32)
    {id : Word} (active : id < w.card)
    {m next : Heap} (update : applyWrite id m w = some next) :
    next 0 = m 0 := by
  rw [value_update active] at update
  cases h : nextValue id w m with
  | none => rw [h] at update; contradiction
  | some v =>
    rw [h] at update
    cases update
    unfold replace
    apply ite_eq_right
    rw [beq_iff_eq]
    intro e
    have nz : w.dst.toNat ≠ 0 := fun z => startsAfter (BitVec.toNat_inj.mp z)
    have x := congrArg BitVec.toNat e
    rw [BitVec.lt_def] at active
    rw [BitVec.toNat_add,Nat.mod_eq_of_lt (by omega),show (0 : Word).toNat = 0 from rfl] at x
    omega

structure Sim (l : MemoryLayout) (m final : Mem) (writes : List Write) : Prop where
  wf : WFLayout l final
  clock : tickLens.read final = tickLens.read m
  rest : outside l final = outside l m
  shader : writes.foldl sweep (some (view m)) = some (view final)

theorem Sim.skip {l : MemoryLayout} {m : Mem} (wf : WFLayout l m) : Sim l m m [] :=
  ⟨wf,rfl,rfl,rfl⟩

theorem Sim.join {l : MemoryLayout} {m next last : Mem} {xs ys : List Write}
    (a : Sim l m next xs) (b : Sim l next last ys) : Sim l m last (xs ++ ys) := by
  refine ⟨b.wf,b.clock.trans a.clock,b.rest.trans a.rest,?_⟩
  rw [List.foldl_append,a.shader,b.shader]

theorem loop_sim {l : MemoryLayout} {m : Mem} (wf : WFLayout l m)
    {w : Write} {n : Nat} (len : w.card.toNat = n) (startsAfter : w.dst ≠ 0)
    (inside : w.dst.toNat + w.card.toNat ≤ 2^32) (f : Mem → Nat → Mem)
    (each : ∀ h, WFLayout l h → ∀ i, i < n → WFLayout l (f h i) ∧
      outside l (f h i) = outside l h ∧
      applyWrite (BitVec.ofNat 32 i) (view h) w = some (view (f h i))) :
    Sim l m ((List.range n).foldl f m) [w] := by
  have runs : ∀ k ≤ n, let out := (List.range k).foldl f m
        WFLayout l out ∧ tickLens.read out = tickLens.read m ∧
        outside l out = outside l m ∧
        column (grid k) (some (view m)) w = some (view out) := by
    intro k
    induction k with
    | zero => intro; exact ⟨wf,rfl,rfl,rfl⟩
    | succ k ih =>
      intro hk
      obtain ⟨good,clock,rest,prev⟩ := ih (by omega)
      obtain ⟨good',frame,eq⟩ := each _ good k hk
      have active : BitVec.ofNat 32 k < w.card := by
        have := w.card.isLt
        rw [BitVec.lt_def, index32 (by omega)]
        omega
      have clk := tick_effect w startsAfter inside active eq
      simp only [List.range_succ,List.foldl_append,List.foldl_cons,List.foldl_nil]
      refine ⟨good',clk.trans clock,frame.trans rest,?_⟩
      unfold column grid at prev ⊢
      rw [List.range_succ,List.map_append, List.foldl_append, prev]
      exact eq
  obtain ⟨good,clock,rest,prev⟩ := runs n (Nat.le_refl _)
  refine ⟨good,clock,rest,?_⟩
  rw [List.foldl_cons,List.foldl_nil,sweep,len,prev]

theorem literal_loop {l : MemoryLayout} {m : Mem} (wf : WFLayout l m)
    {off n : Nat} (after : 4 ≤ off) (aligned : off % 4 = 0) (fits : off+n*4 < 2^30)
    (bound : off+n*4 ≤ l.stateBytes) (op : Option ShearOp) (v : Int)
    (f : Mem → Nat → Mem) (body : ∀ h, WFLayout l h → ∀ i, i < n →
      applyAt l op (off+i*4) h (BitVec.ofInt 32 v) = f h i) :
    Sim l m ((List.range n).foldl f m) [literalWrite off n op v] := by
  apply loop_sim wf _ _ _ f
  · intro h hh i hi
    rw [← body h hh i hi]
    exact ⟨wasmMemWriteU32_preserves_WF _ _ hh _ _,
      outside_store hh (off := off+i*4) (by omega) (by omega) (by omega) _,
      literal_lane hh aligned fits bound hi op v⟩
  · exact index32 (by omega)
  · intro eq
    have e : (BitVec.ofNat 32 (off/4)).toNat = 0 := congrArg BitVec.toNat eq
    rw [index32 (by omega)] at e
    omega
  · change (BitVec.ofNat 32 (off/4)).toNat + (BitVec.ofNat 32 n).toNat ≤ 2^32
    rw [index32 (by omega), index32 (by omega)]
    omega

end WrelaVerify.Shader
