/- The physical word representation of the clamp tape. Match the
   comparisons, shifts and bit operations used by the register emitter. -/
import WrelaVerify.ParAD
import WrelaIR.WordAdjoint

namespace WrelaVerify.LandauerTape
open WrelaIR WordRegion

abbrev W := BitVec 32

def flag (b : Bool) : W := if b then 1 else 0

def store (z : W) (j : Nat) (b : Bool) :=
  evalBinary .bor false z (evalBinary .shl false (flag b) (.ofNat 32 j))

def load (z : W) (j : Nat) :=
  evalBinary .band false (evalBinary .shr false z (.ofNat 32 j)) 1

def record : List Bool → Nat → W → W
  | [], _, z => z
  | b :: rest, j, z => record rest (j+1) (store z j b)

def packed (t : LandauerTape) := record t.bits 0 0

private theorem shift_count {j : Nat} (h : j < 32) :
    (BitVec.ofNat 32 j).toNat % 32 = j := by
  rw [BitVec.toNat_ofNat,Nat.mod_eq_of_lt (show j < 2^32 by omega),Nat.mod_eq_of_lt h]

theorem store_bit {j : Nat} (h : j < 32) (z : W) (b : Bool) (k : Nat) :
    (store z j b).getLsbD k = (z.getLsbD k || (b && decide (j = k))) := by
  simp only [store,evalBinary,shift_count h,BitVec.getLsbD_or,BitVec.getLsbD_shiftLeft]
  cases b
  · simp [flag]
  · by_cases e : j = k
    · subst k
      simp [flag,h]
    · by_cases lt : k < j
      · simp [flag,lt,e]
      · have ne : k-j ≠ 0 := by omega
        simp [flag,ne,e]

theorem load_bit {j : Nat} (h : j < 32) (z : W) :
    load z j = flag (z.getLsbD j) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  simp only [load,evalBinary,shift_count h,BitVec.getLsbD_and]
  cases i <;> cases hbit : z.getLsbD j <;> simp [flag,hbit]

theorem record_prefix (bs : List Bool) (z : W) (i k : Nat)
    (fit : i + bs.length ≤ 32) (prev : k < i) :
    (record bs i z).getLsbD k = z.getLsbD k := by
  induction bs generalizing z i with
  | nil => rfl
  | cons b bs ih =>
    simp only [List.length_cons] at fit
    rw [record,ih _ _ (by omega) (by omega),store_bit (by omega)]
    simp [show i ≠ k by omega]

theorem record_bit (bs : List Bool) (z : W) (i k : Nat) (b : Bool)
    (fit : i + bs.length ≤ 32) (zero : ∀ j, i ≤ j → z.getLsbD j = false)
    (present : bs[k]? = some b) : (record bs i z).getLsbD (i+k) = b := by
  induction bs generalizing z i k with
  | nil => contradiction
  | cons v bs ih =>
    simp only [List.length_cons] at fit
    cases k with
    | zero =>
      simp only [List.getElem?_cons_zero,Option.some.injEq] at present
      rw [record,Nat.add_zero,record_prefix _ _ _ _ (by omega) (by omega),store_bit (by omega)]
      simp [zero,present]
    | succ k =>
      rw [record,show i + k.succ = i+1+k by omega]
      apply ih _ _ _ (by omega) _ (by simpa using present)
      intro j hj
      rw [store_bit (by omega),zero j (by omega)]
      simp [show i ≠ j by omega]

theorem packed_read (t : LandauerTape) (fit : t.bits.length ≤ 32)
    {k : Nat} {b : Bool} (present : t.bits[k]? = some b) : load (packed t) k = flag b := by
  have len := List.getElem?_eq_some_iff.mp present
  have h := record_bit t.bits 0 0 k b (by omega) (by simp) present
  simp only [Nat.zero_add] at h
  rw [load_bit (by obtain ⟨_,_⟩ := len; omega),packed,h]

/-- The two nested selects lower a clamp to a strict minimum followed
    by a strict maximum. A tie has zero derivative at either bound. -/
def clip (x lo hi : W) : W :=
  let a := evalBinary .lt true x hi
  let mid := if a != 0 then x else hi
  let b := evalBinary .gt true mid lo
  evalBinary .band false b a

theorem clip_mask (x lo hi : W) : clip x lo hi =
    flag (reluClampFwd lo.toInt hi.toInt x.toInt).2 := by
  by_cases lt : x.toInt < hi.toInt
  · by_cases gt : lo.toInt < x.toInt
    · simp [clip,evalBinary,flag,reluClampFwd,lt,gt]
    · simp [clip,evalBinary,flag,reluClampFwd,lt,gt]
  · simp [clip,evalBinary,flag,reluClampFwd,lt]

theorem masked_vjp (t : LandauerTape) (fit : t.bits.length ≤ 32)
    {k : Nat} {b : Bool} (present : t.bits[k]? = some b) (z : Int) :
    (if load (packed t) k != 0 then z else 0) = reluClampVjp b z := by
  rw [packed_read t fit present]
  cases b <;> simp [reluClampVjp,flag]

end WrelaVerify.LandauerTape
