/- A finite-volume slice of std/world_regions.Wrela. Orient accepted
   quantities first. Carry signed pressure only on a connected, supplied
   face. The algebra here does not imply accuracy of the fluid solver. -/
import WrelaVerify.RegionExchange
namespace WrelaVerify.SurfaceMotion

def pressure (h : Int) : Int := if h < 0 then -((-h)/16) else h/16
def rest (h : Int) := h - 16*pressure h
def drive (head old : Int) (up down : Nat) (edge : Bool) : Int :=
  let wet := if head>0 then up>0 ∧ down<4096 else down>0 ∧ up<4096
  let aligned := if head>0 then max 0 old else min 0 old
  if edge ∧ wet ∧ head.natAbs>1 then head+aligned else 16*pressure head

theorem pressure_split (h : Int) :
    pressure (-h) = -pressure h ∧ rest (-h) = -rest h ∧
    -15 ≤ rest h ∧ rest h ≤ 15 ∧ 16*pressure h + rest h = h := by
  unfold rest pressure
  split <;> split <;> omega

theorem mirrored (head old : Int) (up down : Nat) (edge : Bool) :
    drive (-head) (-old) down up edge = -drive head old up down edge := by
  unfold drive
  rw [(pressure_split head).1]
  simp only [Int.natAbs_neg]
  repeat' first | omega | split

theorem reversal (head old : Int) (up down : Nat) (edge : Bool)
    (mismatch : (head ≤ 0 ∧ old ≥ 0) ∨ (head ≥ 0 ∧ old ≤ 0)) :
    drive head old up down edge = drive head 0 up down edge := by
  dsimp only [drive]
  repeat' first | omega | split

theorem blocked (head old : Int) (up down : Nat) (edge : Bool)
    (stop : edge = false ∨ head.natAbs ≤ 1 ∨
      (0 < head ∧ (up=0 ∨ down≥4096)) ∨ (head<0 ∧ (down=0 ∨ up≥4096))) :
    rest (drive head old up down edge) = 0 := by
  have inactive : drive head old up down edge = 16*pressure head := by
    rcases stop with rfl | stop
    · simp [drive]
    dsimp only [drive]
    repeat' first | rfl | omega | split
  rw [inactive]
  unfold rest pressure
  repeat' first | omega | split

/-- Direct pressure, before stock allocation. The bound applies to
    a continuing active slope with unopposed acceleration. -/
def accumulate : Nat → Nat → Nat → Nat × Nat
  | 0,_,c => (0,c)
  | k+1,h,c =>
    let (out,r) := accumulate k h c
    (out+(r+h)/16,(r+h)%16)

theorem account (k h c : Nat) (ok : c<16) :
    16*(accumulate k h c).1 + (accumulate k h c).2 = k*h+c ∧
    (accumulate k h c).2 < 16 := by
  induction k with
  | zero => simp [accumulate,ok]
  | succ k ih =>
    rw [accumulate, Nat.succ_mul k h]
    dsimp only
    omega

theorem progress (h c : Nat) (slope : 2 ≤ h) (subunit : h < 16) (ok : c < 16) :
    (accumulate 8 h c).1 > 0 ∧ (8*(h/16) = 0) := by
  have := account 8 h c ok
  omega

def offset (q : Int) (volume : Nat) : Int :=
  if volume = 0 then 0 else
    let size := Int.ofNat (q.natAbs*1024/volume)
    if q < 0 then -size else size

theorem offset_mirror (q : Int) (volume : Nat) :
    offset (-q) volume = -offset q volume := by
  simp only [offset, Int.natAbs_neg]
  by_cases zero : q = 0
  · subst q; simp
  · split
    · simp
    · split <;> split <;> first | omega | apply (Int.neg_neg _).symm

theorem offset_bound (p n a b prior after : Nat) (outgoing : p+n ≤ prior)
    (incoming : a+b ≤ after) (start : prior ≤ 4096) (finish : after ≤ 4096) :
    let q := (p:Int)-n+a-b
    q.natAbs*1024 < 2^31 ∧ (offset q (prior+after)).natAbs ≤ 1024 := by
  let q := (p:Int)-n+a-b
  have mag : q.natAbs ≤ prior+after := by dsimp [q]; omega
  refine ⟨by change q.natAbs*1024 < 2^31; omega, ?_⟩
  by_cases hz : prior+after=0
  · simp [offset,hz]
  have le : q.natAbs*1024/(prior+after) ≤ 1024 := by
    apply (Nat.div_le_iff_le_mul (by omega : prior+after > 0)).mpr
    omega
  change (offset q _).natAbs ≤ 1024
  simp only [offset, hz, ↓reduceIte]
  split
  · rw [Int.natAbs_neg]; exact le
  · exact le

theorem floor_counterexample :
    (-1024 : Int)/2000 = -1 ∧ (1024 : Int)/2000 = 0 ∧
    offset 1 2000 = offset (-1) 2000 ∧ offset 1 2000 = 0 := by decide

end WrelaVerify.SurfaceMotion
