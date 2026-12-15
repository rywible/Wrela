/- The mask controls iteration. Equal live values alone do not determine
   the next occupant, so cover the allocator, generations and free list. -/
import WrelaVerify.Projection

namespace WrelaVerify.Projection
open WrelaCore WrelaLang FieldEffects

def tracksPool (v : View) (lay : SoaLayout) (pd : PoolLayoutDesc) : Bool :=
  covers v lay pd.countCol 1 && covers v lay pd.freeHeadCol 1 &&
  covers v lay pd.freeNextCol pd.maxCap && covers v lay pd.genCol pd.maxCap &&
  covers v lay pd.activeMaskCol (bitsetWords pd.maxCap)

theorem Agrees.bit {v : View} {a b : Mem} (h : Agrees v a b) {lay : SoaLayout}
    {pd : PoolLayoutDesc} (hp : tracksPool v lay pd = true)
    (i : Nat) (hi : i < pd.maxCap) :
    readBitset lay a pd.activeMaskCol i = readBitset lay b pd.activeMaskCol i := by
  have mask := (Bool.and_eq_true_iff.mp hp).2
  unfold readBitset
  rw [h.word mask (i/32) (by unfold bitsetWords; omega)]

theorem Agrees.active {v : View} {a b : Mem} (h : Agrees v a b) {lay : SoaLayout}
    {pd : PoolLayoutDesc} (hp : tracksPool v lay pd = true) :
    poolActiveIndices lay a pd = poolActiveIndices lay b pd := by
  apply List.filter_congr
  intro i hi
  exact h.bit hp i (List.mem_range.mp hi)

private theorem write_bit {v : View} {a b : Mem} (h : Agrees v a b) {lay : SoaLayout}
    {pd : PoolLayoutDesc} (mask : covers v lay pd.activeMaskCol (bitsetWords pd.maxCap) = true)
    (i : Nat) (hi : i < pd.maxCap) (flag : Bool) :
    Agrees v (writeBitset lay a pd.activeMaskCol i flag)
      (writeBitset lay b pd.activeMaskCol i flag) := by
  have hw : i / 32 < bitsetWords pd.maxCap := by unfold bitsetWords; omega
  unfold writeBitset
  dsimp only
  rw [h.word mask _ hw]
  exact h.writeWord mask _ hw _

def enrolled (lay : SoaLayout) (m : Mem) (pd : PoolLayoutDesc) : Mem :=
  match poolSpawn lay m pd with
  | some (_,t) => t
  | none => m

theorem Agrees.spawn {v : View} {a b : Mem} (h : Agrees v a b) {lay : SoaLayout}
    {pd : PoolLayoutDesc} (hp : tracksPool v lay pd = true) :
    Agrees v (enrolled lay a pd) (enrolled lay b pd) := by
  simp only [tracksPool,Bool.and_eq_true] at hp
  obtain ⟨⟨⟨⟨cnt,head⟩,nxt⟩,gen⟩,mask⟩ := hp
  simp only [enrolled,poolSpawn,h.word cnt 0 (by decide),h.word head 0 (by decide),
    Bool.or_eq_true,decide_eq_true_eq]
  by_cases full : readColU32 lay b pd.countCol 0 ≥ pd.maxCap ∨
      readColU32 lay b pd.freeHeadCol 0 ≥ pd.maxCap
  · simp only [full,ite_true]
    exact h
  · have hi := Nat.lt_of_not_ge (not_or.mp full).2
    simp only [full,ite_false,h.word nxt _ hi,h.word gen _ hi]
    exact (write_bit ((h.writeWord cnt 0 (by decide) _).writeWord head 0 (by decide) _)
      mask _ hi true).writeWord gen _ hi _

end WrelaVerify.Projection
