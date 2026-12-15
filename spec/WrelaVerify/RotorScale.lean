/- Removing a shared rotor factor preserves Euclidean quotients of both
   signs, including the identity convention for a zero rotor. -/
import WrelaVerify.OpticalRotation

namespace WrelaVerify.OpticalRange
open WrelaLang WrelaIR.WordRegion

def scaled (m : Pga16Motor) (g : Int) : Pga16Motor :=
  {m with s := m.s*g, b23 := m.b23*g, b31 := m.b31*g, b12 := m.b12*g}

theorem mass_scaled (m : Pga16Motor) (g : Int) :
    (scaled m g).rotNormSq = m.rotNormSq * (g*g) := by
  simp only [scaled,Pga16Motor.rotNormSq]
  grind

theorem rows_scaled (m : Pga16Motor) (g x y z : Int) :
    let a := scaled m g
    let small := sandwichRows m.s m.b23 m.b31 m.b12
    let big := sandwichRows a.s a.b23 a.b31 a.b12
    rowDot big.1 x y z = rowDot small.1 x y z * (g*g) ∧
    rowDot big.2.1 x y z = rowDot small.2.1 x y z * (g*g) ∧
    rowDot big.2.2 x y z = rowDot small.2.2 x y z * (g*g) := by
  simp only [scaled,rowDot,sandwichRows]
  grind

theorem scaled_direction (m : Pga16Motor) {g : Int} (pos : 0 < g) (x y z : Int) :
    (scaled m g).rotateDir x y z = m.rotateDir x y z := by
  have ⟨a,b,c⟩ := rows_scaled m g x y z
  have hp := Int.mul_pos pos pos
  have same : m.rotNormSq * (g*g) ≤ 0 ↔ m.rotNormSq ≤ 0 := by
    by_cases h : 0 < m.rotNormSq
    · have := Int.mul_pos h hp
      omega
    · have := Int.mul_le_mul_of_nonneg_right (by omega : m.rotNormSq ≤ 0)
        (by omega : 0 ≤ g*g)
      rw [Int.zero_mul] at this
      omega
  simp only [Pga16Motor.rotateDir,mass_scaled,same,a,b,c,Int.mul_ediv_mul_of_pos_left _ _ hp]

def sourceRotor (x y z s : Int) : Pga16Motor :=
  {s,b23 := x,b31 := y,b12 := z,tx := 0,ty := 0,tz := 0}

theorem source_scaled (x y z s : Int) :
    sourceRotor x y z s = scaled (shapeRotor x y z s) (rotorFactor x y z s) := by
  let a := Nat.gcd x.natAbs y.natAbs
  let b := Nat.gcd z.natAbs s.natAbs
  let n := Nat.gcd a b
  let k : Int := rotorFactor x y z s
  have restore (v : Int) (dvd : n ∣ v.natAbs) : v/k*k = v := by
    apply Int.ediv_mul_cancel
    rw [← Int.natAbs_dvd_natAbs]
    change (↑(max 1 n) : Int).natAbs ∣ v.natAbs
    rw [Int.natAbs_natCast]
    rcases Nat.eq_zero_or_pos n with zero | pos
    · simp [zero]
    · rw [Nat.max_eq_right pos]
      exact dvd
  have hx := restore x (Nat.dvd_trans (Nat.gcd_dvd_left a b) (Nat.gcd_dvd_left _ _))
  have hy := restore y (Nat.dvd_trans (Nat.gcd_dvd_left a b) (Nat.gcd_dvd_right _ _))
  have hz := restore z (Nat.dvd_trans (Nat.gcd_dvd_right a b) (Nat.gcd_dvd_left _ _))
  have hs := restore s (Nat.dvd_trans (Nat.gcd_dvd_right a b) (Nat.gcd_dvd_right _ _))
  dsimp only [k] at hx hy hz hs
  simp only [sourceRotor,scaled,shapeRotor,hx,hy,hz,hs]

theorem shapeRotor_exact (a b c d x y z : Int) :
    (sourceRotor a b c d).applyInvPoint x y z =
      (shapeRotor a b c d).applyInvPoint x y z := by
  let q := shapeRotor a b c d
  let g : Int := rotorFactor a b c d
  have pos : 0 < g := by unfold g rotorFactor; omega
  rw [source_scaled]
  have h := scaled_direction {q with b23 := -q.b23, b31 := -q.b31, b12 := -q.b12}
    pos (x-q.tx) (y-q.ty) (z-q.tz)
  simp only [scaled,Int.neg_mul] at h
  simp only [Pga16Motor.applyInvPoint,Pga16Motor.invRotateDir,scaled]
  exact h

end WrelaVerify.OpticalRange
