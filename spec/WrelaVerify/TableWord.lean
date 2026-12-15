import WrelaVerify.HashWord
import WrelaVerify.TableMemory

namespace WrelaVerify.TableWord
open WrelaCore WrelaLang WrelaLang.HTable8 HashWord

/-- Wrapping candidate mask, skipping bits before the initial bucket,
    and isolating the least significant eligible bit. -/
def pick (available : Word) (start : Nat) : Word :=
  let twice := available ||| available <<< 8
  let tail := twice &&& (4294967295#32 <<< start)
  let first := tail &&& (0 - tail)
  (first ||| first >>> 8) &&& 255

def oneHot (pos : Option Nat) : Word := pos.elim 0 (fun i => 1#32 <<< i)

def probeBits (m : Word) (start : Nat) :=
  HTable.probe 8 m.getLsbD 8 start

theorem finite :
    ∀ b : Fin 8, ∀ n : Fin 256,
    pick (BitVec.ofNat 32 n.val) b.val =
      oneHot (probeBits (BitVec.ofNat 32 n.val) b.val) := by decide +kernel

theorem picker {m : Word} (octet : m.toNat < 256) {b : Nat} (small : b < 8) :
    pick m b = oneHot (probeBits m b) := by
  simpa using finite ⟨b,small⟩ ⟨m.toNat,octet⟩

theorem wrap {cap x y n : Nat} (stop : Nat → Bool) (eq : x % cap = y % cap) :
    HTable.probe cap stop n x = HTable.probe cap stop n y := by
  induction n generalizing x y with
  | zero => rfl
  | succ n ih =>
    rw [HTable.probe,HTable.probe,eq]
    split
    · rfl
    · apply ih
      rw [Nat.add_mod x,eq,← Nat.add_mod]

theorem locate (key : UInt32) (ws : Words) {m : Word} (octet : m.toNat < 256)
    (matchesSlot : ∀ i < capacity, m.getLsbD i = (!occupied ws i || keyAt ws i == key)) :
    pick m (hash32 key.toBitVec &&& 7).toNat = oneHot (slot ws key) := by
  have h : key.toBitVec.toNat = key.toNat := rfl
  rw [position,h,picker octet (Nat.mod_lt _ (by decide))]
  simp only [slot,HTable.locate,show (capacity == 0) = false by decide,
    Bool.false_eq_true,↓reduceIte]
  apply congrArg oneHot
  unfold probeBits
  rw [TableProbe.congruent (cap := 8) (alt := m.getLsbD) (by decide) matchesSlot]
  exact wrap _ (Nat.mod_mod _ 8)

def add (ws : Words) (key : UInt32) (m : Word) (i : Nat) :=
  m ||| (if keyAt ws i == key then 1#32 else 0#32) <<< i

def vacancies (ws : Words) : Word :=
  ((HTable8.word ws 0).toBitVec ^^^ 255) &&& 255

def candidates (ws : Words) (key : UInt32) :=
  (List.range 8).foldl (add ws key) (vacancies ws)

theorem mask_bit (j : Nat) :
    (255 : Word).getLsbD j = decide (j < 8) := by
  have all : (255 : Word) = (BitVec.allOnes 8).setWidth 32 := by decide
  rw [all,BitVec.getLsbD_setWidth,BitVec.getLsbD_allOnes]
  by_cases h : j < 8
  · simp [h,show j < 32 by omega]
  · simp [h]

theorem add_bit (ws : Words) (key : UInt32) (m : Word) (i j : Nat) :
    (add ws key m i).getLsbD j =
    (m.getLsbD j || (decide (j < 32) && decide (j = i) && (keyAt ws j == key))) := by
  unfold add
  rw [BitVec.getLsbD_or]
  split
  · rename_i eq
    rw [← BitVec.twoPow_eq,BitVec.getLsbD_twoPow]
    by_cases h : j = i
    · subst j
      simp [eq]
    · simp [h,Ne.symm h]
  · rename_i ne
    by_cases h : j = i
    · subst j
      simp [ne]
    · simp [h]

theorem fold_bit (ws : Words) (key : UInt32) (m : Word) (xs : List Nat) (j : Nat) :
    (xs.foldl (add ws key) m).getLsbD j =
    (m.getLsbD j || (decide (j < 32) && decide (j ∈ xs) && (keyAt ws j == key))) := by
  induction xs generalizing m with
  | nil => simp
  | cons i xs ih =>
    rw [List.foldl_cons,ih,add_bit]
    by_cases eq : j = i
    · simp [eq,Bool.or_assoc]
      cases keyAt ws i == key <;> cases decide (i < 32) <;> simp
    · simp [eq]

theorem eligible (ws : Words) (key : UInt32) (j : Nat) :
    (candidates ws key).getLsbD j =
      (decide (j < 8) && (!occupied ws j || keyAt ws j == key)) := by
  rw [candidates,fold_bit,vacancies,BitVec.getLsbD_and,BitVec.getLsbD_xor,mask_bit]
  by_cases h : j < 8
  · simp [occupied,h,show j < 32 by omega]
  · simp [h]

theorem octet_bound (ws : Words) (key : UInt32) :
    (candidates ws key).toNat < 256 := by
  have same : candidates ws key &&& 255 = candidates ws key := by
    apply BitVec.eq_of_getLsbD_eq_iff.mpr
    intro j _
    rw [BitVec.getLsbD_and,eligible,mask_bit]
    cases decide (j < 8) <;> simp
  have low := congrArg BitVec.toNat same
  rw [BitVec.toNat_and] at low
  have eq : (candidates ws key).toNat % 256 = (candidates ws key).toNat :=
    (Nat.and_two_pow_sub_one_eq_mod _ 8).symm.trans low
  exact eq ▸ Nat.mod_lt _ (by decide : 0 < 256)

def chosen (ws : Words) (key : UInt32) :=
  pick (candidates ws key) (hash32 key.toBitVec &&& 7).toNat

theorem choice (ws : Words) (key : UInt32) :
    chosen ws key = oneHot (slot ws key) := by
  apply locate key ws (octet_bound ws key)
  intro i hi
  unfold capacity at hi
  simp [eligible,hi]
end WrelaVerify.TableWord
