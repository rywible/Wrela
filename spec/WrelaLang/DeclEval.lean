/-
  WrelaLang.DeclEval — Phase 35 Part 2: Honest Reference Operational Semantics on `TypedDeclProg`.

  Evaluates elaborated `.Wrela 2.0` programs (`TypedDeclProg`) directly over `WrelaLang.SoaLayout`
  and `WrelaCore.Mem` with zero 4-byte collapsing and zero floating-point arithmetic:
  - `vec3<T>`: exact componentwise `(x, y, z)` triple (never collapsed to `x + y + z`);
  - `fiber8<T>`: exact contiguous 8-lane vector; `leech24`: exact contiguous 24-lane `3×8D` vector;
  - `hv4k`: exact 512-byte (`128 × u32` = `4096`-bit) VSA bitvector (`xor_bind`, `permute`,
    `popcnt`, `hamming`, `bundle_maj`) with proved `hv4k_xor_bind_self_inverse`, `hv4k_hamming_symm`,
    and `hv4k_hamming_self`;
  - True 3D `shape` CSG on `(px, py, pz)` in `fix16` Q8.8:
    - `box(hx, hy, hz)` = exact 3D Chebyshev box SDF `max(|px|-hx, |py|-hy, |pz|-hz)` (frozen in spec)
    - `sphere(r)` = exact `isqrt(px^2 + py^2 + pz^2) - r` with proved `isqrt_spec`, `isqrt_mono`,
      and `sdf_step_safe_3d` (exact zero-slack 3D Lagrange-identity sphere-tracing safety!)
    - `move(dx, dy, dz)`, exact `Pga16Motor` `rotor(rx, ry, rz, rw)` rigid transform, per-axis `rep(rx, ry, rz)`
    - `a | b` = `min`, `a & b` = `max`, `a \ b` = `max(a, -b)`
    - `sdf_raymarch(shape, origin, dir, max_steps)`: bounded pure-integer 3D LOS raymarcher;
  - `q15` fixed-point complex phasor ops and real local `sheaf_h1` over witnessed `Topology.edgeList`;
  - Bounded `HTable` `ht_get` / `ht_put` with deterministic linear probing (`≤ P` steps);
  - True `Topology.edgeList` `forEdge` (2D/3D Morton & Grid Chebyshev neighbors);
  - Active-masked `pool` (`for`, `spawn`, `retire`) over `O(1)` free-list columns;
  - Bounded ring `channel` (`push`, `pop`) over `Segment.input` / `Segment.output`;
  - SOACs (`map`, `reduce`, `scan`, `scatter`);
  - `prev` snapshot semantics and `hold` shadow slots in `Segment.state`;
  - Pure-integer reference pixel evaluator `evalExactFrame (p : TypedDeclProg) (m : Mem) (pose : Pga16Motor) (w h : Nat)`
    producing deterministic `RGB8` bytes and canonical `frameHash`.

  Reference citations for integer mathematics:
  - 3D PGA `Cl(3,0,1)` rigid motor sandwich product: Gunn, "On the Homogeneous Model of Euclidean
    Geometry" (2011) & `WrelaSpec/LeechClifford.lean` conventions.
  - 3D sphere tracing 1-Lipschitz safety: Hart, "Sphere Tracing: A Geometric Method for the
    Antialiased Ray Tracing of Implicit Surfaces" (The Visual Computer, 1996).
  - FNV-1a 64-bit hashing: Fowler/Noll/Vo (public domain), via `WrelaCore.stateHashBytes`.
-/
import WrelaCore.MemRegion
import WrelaLang.SoaLayout
import WrelaLang.StableIteration
import WrelaLang.Walsh
import WrelaLang.Ranking
import WrelaLang.Film
import WrelaLang.ShapeLookup

namespace WrelaLang

open WrelaCore

/-! ## 1. Exact Integer Square Root & 3D Sphere-Tracing Safety (`sdf_step_safe_3d`) -/

/-- Exact integer square root `⌊√n⌋` (total, pure, zero-axiom). -/
def isqrt (n : Nat) : Nat := Nat.sqrt n

/-- Exact integer square root specification: `(isqrt n)^2 ≤ n < (isqrt n + 1)^2`. -/
theorem isqrt_spec (n : Nat) :
    isqrt n * isqrt n ≤ n ∧ n < (isqrt n + 1) * (isqrt n + 1) :=
  ⟨Nat.sqrt_le n, Nat.lt_succ_sqrt n⟩

/-- Monotonicity of `isqrt`. -/
theorem isqrt_mono {a b : Nat} (h : a ≤ b) : isqrt a ≤ isqrt b := by
  by_cases hle : isqrt a ≤ isqrt b
  · exact hle
  · have h1 : isqrt b + 1 ≤ isqrt a := by omega
    have h2 : (isqrt b + 1) * (isqrt b + 1) ≤ isqrt a * isqrt a := Nat.mul_le_mul h1 h1
    have h3 := (isqrt_spec a).1
    have h4 := (isqrt_spec b).2
    omega

/-- Squared Euclidean norm of a 3D integer vector `(x, y, z)`. -/
def normSq3D (x y z : Int) : Int :=
  x * x + y * y + z * z

/-- Exact integer Euclidean distance `⌊√(x² + y² + z²)⌋`. -/
def norm3D (x y z : Int) : Nat :=
  isqrt (x.natAbs * x.natAbs + y.natAbs * y.natAbs + z.natAbs * z.natAbs)

private theorem pair_lagrange_id (a b c d : Int) :
    (a * c) * (b * d) = (a * d) * (b * c) := by
  have h1 : a * c * (b * d) = a * (c * (b * d)) := Int.mul_assoc a c (b * d)
  have h2 : c * (b * d) = (c * b) * d := (Int.mul_assoc c b d).symm
  have h3 : c * b = b * c := Int.mul_comm c b
  have h4 : (b * c) * d = d * (b * c) := Int.mul_comm (b * c) d
  have h5 : a * (d * (b * c)) = (a * d) * (b * c) := (Int.mul_assoc a d (b * c)).symm
  rw [h1, h2, h3, h4, h5]

private theorem sq_diff_expand (p q : Int) :
    (p - q) * (p - q) = p * p - 2 * (p * q) + q * q := by
  rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm q p]
  omega

private theorem sq_add3_expand (x y z : Int) :
    (x + y + z) * (x + y + z) =
    x * x + y * y + z * z + 2 * (x * y) + 2 * (x * z) + 2 * (y * z) := by
  simp only [Int.add_mul, Int.mul_add]
  have h1 : y * x = x * y := Int.mul_comm y x
  have h2 : z * x = x * z := Int.mul_comm z x
  have h3 : z * y = y * z := Int.mul_comm z y
  omega

private theorem mul_sq_comm (a b : Int) : (a * a) * (b * b) = (a * b) * (a * b) := by
  rw [pair_lagrange_id a b a b, Int.mul_comm b a]

/-- Exact 3D Lagrange identity in `Int`:
    `(ux² + uy² + uz²)(dx² + dy² + dz²) - (ux·dx + uy·dy + uz·dz)²`
    `= (uy·dz - uz·dy)² + (uz·dx - ux·dz)² + (ux·dy - uy·dx)² ≥ 0`. -/
theorem cauchy_schwarz_3d_int (ux uy uz dx dy dz : Int) :
    (ux * dx + uy * dy + uz * dz) * (ux * dx + uy * dy + uz * dz) ≤
    normSq3D ux uy uz * normSq3D dx dy dz := by
  have hlag :
      normSq3D ux uy uz * normSq3D dx dy dz -
      (ux * dx + uy * dy + uz * dz) * (ux * dx + uy * dy + uz * dz) =
      (uy * dz - uz * dy) * (uy * dz - uz * dy) +
      (uz * dx - ux * dz) * (uz * dx - ux * dz) +
      (ux * dy - uy * dx) * (ux * dy - uy * dx) := by
    unfold normSq3D
    rw [sq_add3_expand, sq_diff_expand, sq_diff_expand, sq_diff_expand]
    simp only [Int.add_mul, Int.mul_add]
    have hx1 := mul_sq_comm ux dx
    have hx2 := mul_sq_comm ux dy
    have hx3 := mul_sq_comm ux dz
    have hy1 := mul_sq_comm uy dx
    have hy2 := mul_sq_comm uy dy
    have hy3 := mul_sq_comm uy dz
    have hz1 := mul_sq_comm uz dx
    have hz2 := mul_sq_comm uz dy
    have hz3 := mul_sq_comm uz dz
    have hc1 := pair_lagrange_id uy uz dz dy
    have hc2 := pair_lagrange_id uz ux dx dz
    have hc3 := pair_lagrange_id ux uy dy dx
    have hm1 : uy * dy * (uz * dz) = uy * dz * (uz * dy) := by
      rw [← hc1]
    have hm2 : ux * dx * (uz * dz) = uz * dx * (ux * dz) := by
      rw [Int.mul_comm (ux * dx) (uz * dz), ← hc2]
    have hm3 : ux * dx * (uy * dy) = ux * dy * (uy * dx) := by
      rw [← hc3]
    omega
  have hsq : ∀ a : Int, 0 ≤ a * a := fun a => by
    rcases Int.le_total 0 a with h | h
    · exact Int.mul_nonneg h h
    · have := Int.mul_nonneg (Int.neg_nonneg.mpr h) (Int.neg_nonneg.mpr h)
      simpa [Int.neg_mul, Int.mul_neg, Int.neg_neg] using this
  have h1 := hsq (uy * dz - uz * dy)
  have h2 := hsq (uz * dx - ux * dz)
  have h3 := hsq (ux * dy - uy * dx)
  omega

/-- Exact 3D sphere SDF in `fix16` Q8.8: `isqrt(px² + py² + pz²) - r`. -/
def sphereSdf3D (r : Int) (px py pz : Int) : Int :=
  (norm3D px py pz : Int) - r

/-- Exact 3D Chebyshev box SDF in `fix16` Q8.8 (documented and frozen in spec):
    `max (|px| - hx) (max (|py| - hy) (|pz| - hz))`. -/
def boxSdf3D (hx hy hz : Int) (px py pz : Int) : Int :=
  let dx := (px.natAbs : Int) - hx
  let dy := (py.natAbs : Int) - hy
  let dz := (pz.natAbs : Int) - hz
  max dx (max dy dz)

private theorem int_natAbs_mul_self (a : Int) : ((a.natAbs * a.natAbs : Nat) : Int) = a * a := by
  cases a with
  | ofNat n => simp
  | negSucc n =>
      have : Int.negSucc n = -((n + 1 : Nat) : Int) := rfl
      rw [this, Int.natAbs_neg, Int.natAbs_natCast, Int.neg_mul, Int.mul_neg, Int.neg_neg]
      simp

private theorem normSq3D_eq_nat (x y z : Int) :
    normSq3D x y z = ((x.natAbs * x.natAbs + y.natAbs * y.natAbs + z.natAbs * z.natAbs : Nat) : Int) := by
  unfold normSq3D
  rw [Int.natCast_add, Int.natCast_add, int_natAbs_mul_self x, int_natAbs_mul_self y, int_natAbs_mul_self z]

/-- **Theorem (`sdf_step_safe_3d`)**:
    Zero-slack 1-Lipschitz 3D sphere-tracing safety theorem in exact integer arithmetic!
    If a point `p = (px, py, pz)` lies outside a sphere of radius `r ≥ 0` with signed distance
    `d = sphereSdf3D r px py pz ≥ 0`, and we step by any integer displacement `δ = (dx, dy, dz)`
    whose squared Euclidean length satisfies `dx² + dy² + dz² ≤ d²`, then the landing point
    `p + δ` NEVER overshoots inside the sphere: `sphereSdf3D r (px + dx) (py + dy) (pz + dz) ≥ 0`! -/
theorem sdf_step_safe_3d (r px py pz dx dy dz : Int) (hr : 0 ≤ r)
    (hd : 0 ≤ sphereSdf3D r px py pz)
    (hstep : normSq3D dx dy dz ≤ sphereSdf3D r px py pz * sphereSdf3D r px py pz) :
    0 ≤ sphereSdf3D r (px + dx) (py + dy) (pz + dz) := by
  let d := sphereSdf3D r px py pz
  let ux := px + dx
  let uy := py + dy
  let uz := pz + dz
  have hnorm_p : (r + d) * (r + d) ≤ normSq3D px py pz := by
    have hsp := (isqrt_spec (px.natAbs * px.natAbs + py.natAbs * py.natAbs + pz.natAbs * pz.natAbs)).1
    have hcast : ((norm3D px py pz * norm3D px py pz : Nat) : Int) ≤ normSq3D px py pz := by
      rw [normSq3D_eq_nat]; exact Int.ofNat_le.mpr hsp
    have hrd : r + d = (norm3D px py pz : Int) := by
      simp only [d, sphereSdf3D]; omega
    rw [hrd]
    simpa [Int.natCast_mul] using hcast
  have hu_ge : r * r ≤ normSq3D ux uy uz := by
    by_cases hge : r * r ≤ normSq3D ux uy uz
    · exact hge
    · have hu_lt : normSq3D ux uy uz < r * r := by omega
      have hcs := cauchy_schwarz_3d_int ux uy uz dx dy dz
      have hu_nn : 0 ≤ normSq3D ux uy uz := by
        rw [normSq3D_eq_nat]; exact Int.ofNat_nonneg _
      have hprod_le : normSq3D ux uy uz * normSq3D dx dy dz ≤ (r * d) * (r * d) := by
        have hstep1 : normSq3D ux uy uz * normSq3D dx dy dz ≤ normSq3D ux uy uz * (d * d) :=
          Int.mul_le_mul_of_nonneg_left hstep hu_nn
        have hstep2 : normSq3D ux uy uz * (d * d) ≤ (r * r) * (d * d) :=
          Int.mul_le_mul_of_nonneg_right (by omega) (Int.mul_nonneg hd hd)
        have hassoc : (r * r) * (d * d) = (r * d) * (r * d) := mul_sq_comm r d
        omega
      have hdot_sq : (ux * dx + uy * dy + uz * dz) * (ux * dx + uy * dy + uz * dz) ≤ (r * d) * (r * d) := by
        omega
      have hrd_nn : 0 ≤ r * d := Int.mul_nonneg hr hd
      have hneg_dot : -(ux * dx + uy * dy + uz * dz) ≤ r * d := by
        by_cases hle : -(ux * dx + uy * dy + uz * dz) ≤ r * d
        · exact hle
        · have h1 : r * d < -(ux * dx + uy * dy + uz * dz) := by omega
          have h2 : (r * d) * (r * d) < (-(ux * dx + uy * dy + uz * dz)) * (-(ux * dx + uy * dy + uz * dz)) := by
            have ha : (r * d) * (r * d) ≤ (r * d) * (-(ux * dx + uy * dy + uz * dz)) :=
              Int.mul_le_mul_of_nonneg_left (by omega) hrd_nn
            have hb : (r * d) * (-(ux * dx + uy * dy + uz * dz)) <
                      (-(ux * dx + uy * dy + uz * dz)) * (-(ux * dx + uy * dy + uz * dz)) :=
              Int.mul_lt_mul_of_pos_right h1 (by omega)
            omega
          have h3 : (-(ux * dx + uy * dy + uz * dz)) * (-(ux * dx + uy * dy + uz * dz)) =
                    (ux * dx + uy * dy + uz * dz) * (ux * dx + uy * dy + uz * dz) := by
            simp [Int.neg_mul, Int.mul_neg, Int.neg_neg]
          omega
      have hid : normSq3D px py pz = normSq3D ux uy uz - 2 * (ux * dx + uy * dy + uz * dz) + normSq3D dx dy dz := by
        simp only [normSq3D, ux, uy, uz]
        have hx : px * px = (px + dx) * (px + dx) - 2 * ((px + dx) * dx) + dx * dx := by
          rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.add_mul, Int.mul_comm dx px]; omega
        have hy : py * py = (py + dy) * (py + dy) - 2 * ((py + dy) * dy) + dy * dy := by
          rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.add_mul, Int.mul_comm dy py]; omega
        have hz : pz * pz = (pz + dz) * (pz + dz) - 2 * ((pz + dz) * dz) + dz * dz := by
          rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.add_mul, Int.mul_comm dz pz]; omega
        omega
      have hexp : (r + d) * (r + d) = r * r + 2 * (r * d) + d * d := by
        rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm d r]; omega
      have hstep' : normSq3D dx dy dz ≤ d * d := hstep
      omega
  unfold sphereSdf3D
  have hr_nat : (r.toNat : Int) = r := Int.toNat_of_nonneg hr
  have hsq_nat : r.toNat * r.toNat ≤ ux.natAbs * ux.natAbs + uy.natAbs * uy.natAbs + uz.natAbs * uz.natAbs := by
    have hcast : ((r.toNat * r.toNat : Nat) : Int) ≤
        ((ux.natAbs * ux.natAbs + uy.natAbs * uy.natAbs + uz.natAbs * uz.natAbs : Nat) : Int) := by
      rw [← normSq3D_eq_nat]
      simpa [Int.natCast_mul, hr_nat] using hu_ge
    exact Int.ofNat_le.mp hcast
  have hle_sqrt : r.toNat ≤ norm3D ux uy uz := by
    unfold norm3D
    have h1 := isqrt_mono hsq_nat
    have h2 : r.toNat ≤ isqrt (r.toNat * r.toNat) := by
      by_cases hk : r.toNat ≤ isqrt (r.toNat * r.toNat)
      · exact hk
      · have hlt : isqrt (r.toNat * r.toNat) + 1 ≤ r.toNat := by omega
        have hmul := Nat.mul_le_mul hlt hlt
        have hsp := (isqrt_spec (r.toNat * r.toNat)).2
        omega
    omega
  have hnu : (norm3D ux uy uz : Int) = (norm3D (px + dx) (py + dy) (pz + dz) : Int) := rfl
  have : r ≤ (norm3D (px + dx) (py + dy) (pz + dz) : Int) := by
    rw [← hr_nat, ← hnu]; exact Int.ofNat_le.mpr hle_sqrt
  omega

/-- Exact 1-Lipschitz step safety for 3D Chebyshev `boxSdf3D`. -/
theorem boxSdf3D_step_safe_3d (hx hy hz px py pz dx dy dz : Int)
    (hd : 0 ≤ boxSdf3D hx hy hz px py pz)
    (hstepX : (dx.natAbs : Int) ≤ boxSdf3D hx hy hz px py pz)
    (hstepY : (dy.natAbs : Int) ≤ boxSdf3D hx hy hz px py pz)
    (hstepZ : (dz.natAbs : Int) ≤ boxSdf3D hx hy hz px py pz) :
    0 ≤ boxSdf3D hx hy hz (px + dx) (py + dy) (pz + dz) := by
  unfold boxSdf3D at *
  dsimp only at *
  have htri : ∀ a b : Int, (a.natAbs : Int) - (b.natAbs : Int) ≤ ((a + b).natAbs : Int) := by
    intro a b; omega
  have hx' := htri px dx
  have hy' := htri py dy
  have hz' := htri pz dz
  have hmax : ∀ a b : Int, max a b = if a ≤ b then b else a := fun _ _ => rfl
  simp only [hmax] at *
  split at hd <;> split at hstepX <;> split at hstepY <;> split at hstepZ <;>
    split <;> split <;> omega

/-! ## 2. Exact `Pga16Motor` (`Cl(3,0,1)`) Rigid Transforms -/

/-- Even-subalgebra 3D Projective Geometric Algebra (`Cl(3,0,1)`) rigid motor.
    Rotation part is integer quaternion `(s, b23, b31, b12)` with squared norm
    `rotNormSq = s² + b23² + b31² + b12² > 0`; translation `(tx, ty, tz)` is in `fix16` Q8.8. -/
structure Pga16Motor where
  s : Int
  b23 : Int
  b31 : Int
  b12 : Int
  tx : Int
  ty : Int
  tz : Int
  p : Int := 0
  deriving DecidableEq, Repr, Inhabited

def Pga16Motor.identity : Pga16Motor :=
  { s := 1, b23 := 0, b31 := 0, b12 := 0, tx := 0, ty := 0, tz := 0, p := 0 }

def Pga16Motor.rotNormSq (m : Pga16Motor) : Int :=
  m.s * m.s + m.b23 * m.b23 + m.b31 * m.b31 + m.b12 * m.b12

abbrev IntTriple := Int × Int × Int

/-- Numerators of the three rows, shared with the register lowerer. -/
def sandwichRows (s x y z : Int) : IntTriple × IntTriple × IntTriple :=
  ((s*s+x*x-y*y-z*z, 2*(x*y-s*z), 2*(x*z+s*y)),
   (2*(x*y+s*z), s*s-x*x+y*y-z*z, 2*(y*z-s*x)),
   (2*(x*z-s*y), 2*(y*z+s*x), s*s-x*x-y*y+z*z))

def rowDot (row : IntTriple) (x y z : Int) :=
  row.1*x + row.2.1*y + row.2.2*z

/-- Rotate a 3D integer direction vector `(vx, vy, vz)` by `m`'s exact quaternion sandwich
    `q v q* / rotNormSq`. -/
def Pga16Motor.rotateDir (m : Pga16Motor) (vx vy vz : Int) : Int × Int × Int :=
  let n2 := m.rotNormSq
  if n2 ≤ 0 then (vx, vy, vz)
  else
    let (a,b,c) := sandwichRows m.s m.b23 m.b31 m.b12
    (rowDot a vx vy vz / n2, rowDot b vx vy vz / n2, rowDot c vx vy vz / n2)

/-- Inverse rotation (`q* v q / rotNormSq`). -/
def Pga16Motor.invRotateDir (m : Pga16Motor) (vx vy vz : Int) : Int × Int × Int :=
  let mInv : Pga16Motor := { m with b23 := -m.b23, b31 := -m.b31, b12 := -m.b12 }
  mInv.rotateDir vx vy vz

/-- Forward rigid transform `p ↦ R(p) + t`. -/
def Pga16Motor.applyPoint (m : Pga16Motor) (px py pz : Int) : Int × Int × Int :=
  let (rx, ry, rz) := m.rotateDir px py pz
  (rx + m.tx, ry + m.ty, rz + m.tz)

/-- Inverse rigid transform `p ↦ R⁻¹(p - t)` for SDF `rotor(...)` evaluation. -/
def Pga16Motor.applyInvPoint (m : Pga16Motor) (px py pz : Int) : Int × Int × Int :=
  m.invRotateDir (px - m.tx) (py - m.ty) (pz - m.tz)

/-! ## 3. Exact 512-Byte `hv4k` VSA Algebra (`128 × u32` = `4096` bits) -/

/-- Canonical 512-byte `hv4k` representation: 128 little-endian `UInt32` words. -/
abbrev Hv4kWords := List UInt32

def hv4kZero : Hv4kWords := List.replicate 128 0

def hv4kFromSeed (seed : Nat) : Hv4kWords :=
  (List.range 128).map fun i =>
    let h := fnv1a64 (encodeLEBytes 8 (seed + i * 2654435761))
    UInt32.ofNat (h.toNat % (2 ^ 32))

def hv4kXorBind (a b : Hv4kWords) : Hv4kWords :=
  List.zipWith (· ^^^ ·) a b

/-- Popcount of a single 32-bit word (exact, total, fast O(1) on zero words). -/
def popcntU32 (w : UInt32) : Nat :=
  let rec go (fuel : Nat) (x : Nat) (acc : Nat) : Nat :=
    if x == 0 then acc
    else match fuel with
      | 0 => acc
      | f + 1 => go f (x / 2) (acc + x % 2)
  go 32 w.toNat 0

/-- Exact bit-width-aware popcount of the low `bits` bits of `x` (8, 16, 32, or 64 bits). -/
def popcntNat : Nat → Nat → Nat
  | 0, _ => 0
  | b + 1, x => (x % 2) + popcntNat b (x / 2)

def hv4kPopcnt (a : Hv4kWords) : Nat :=
  a.foldl (fun acc w => acc + popcntU32 w) 0

def hv4kHamming (a b : Hv4kWords) : Nat :=
  hv4kPopcnt (hv4kXorBind a b)

/-- Exact bitwise majority of three 512-byte `hv4k` hypervectors: `(a & b) | (b & c) | (a & c)`. -/
def hv4kBundleMaj (a b c : Hv4kWords) : Hv4kWords :=
  List.zipWith (fun ab cw => (ab.1 &&& ab.2) ||| (ab.2 &&& cw) ||| (ab.1 &&& cw))
    (List.zip a b) c

/-- Cyclic bit-level permutation of a 4096-bit `hv4k` hypervector by `k` bits (left rotation mod 4096). -/
def hv4kPermute (a : Hv4kWords) (k : Nat) : Hv4kWords :=
  let shift := k % 4096
  let wordShift := shift / 32
  let bitShift := shift % 32
  let arr := a.toArray
  if arr.size != 128 then a
  else
    (List.range 128).map fun i =>
      let src0 := (i + 128 - wordShift) % 128
      let w0 := arr[src0]!
      if bitShift == 0 then w0
      else
        let src1 := (i + 128 - wordShift - 1) % 128
        let w1 := arr[src1]!
        (w0 <<< UInt32.ofNat bitShift) ||| (w1 >>> UInt32.ofNat (32 - bitShift))

theorem hv4k_xor_bind_self_inverse (a b : Hv4kWords) (hlen : a.length = b.length) :
    hv4kXorBind (hv4kXorBind a b) b = a := by
  induction a generalizing b with
  | nil => cases b with | nil => rfl | cons _ _ => cases hlen
  | cons x xs ih =>
      cases b with
      | nil => cases hlen
      | cons y ys =>
          simp only [hv4kXorBind, List.zipWith_cons_cons, List.cons.injEq]
          refine ⟨?_, ih ys (Nat.succ.inj hlen)⟩
          apply UInt32.eq_of_toBitVec_eq
          simp [BitVec.xor_assoc, BitVec.xor_self]

theorem hv4k_xor_bind_comm (a b : Hv4kWords) :
    hv4kXorBind a b = hv4kXorBind b a := by
  induction a generalizing b with
  | nil => cases b <;> rfl
  | cons x xs ih =>
      cases b with
      | nil => rfl
      | cons y ys =>
          simp only [hv4kXorBind, List.zipWith_cons_cons, List.cons.injEq]
          refine ⟨?_, ih ys⟩
          apply UInt32.eq_of_toBitVec_eq
          exact BitVec.xor_comm _ _

theorem hv4k_hamming_symm (a b : Hv4kWords) :
    hv4kHamming a b = hv4kHamming b a := by
  unfold hv4kHamming
  rw [hv4k_xor_bind_comm]

theorem hv4k_bundle_maj_idemp (a b : Hv4kWords) (hlen : a.length = b.length) :
    hv4kBundleMaj a a b = a := by
  induction a generalizing b with
  | nil => cases b with | nil => rfl | cons _ _ => cases hlen
  | cons x xs ih =>
      cases b with
      | nil => cases hlen
      | cons y ys =>
          simp only [hv4kBundleMaj, List.zip_cons_cons, List.zipWith_cons_cons, List.cons.injEq]
          refine ⟨?_, ih ys (Nat.succ.inj hlen)⟩
          apply UInt32.eq_of_toBitVec_eq
          have hbv : ∀ (u v : BitVec 32), ((u &&& u) ||| (u &&& v) ||| (u &&& v)) = u := by
            intro u v
            ext i
            simp only [BitVec.getElem_or, BitVec.getElem_and]
            cases u[i] <;> cases v[i] <;> rfl
          exact hbv x.toBitVec y.toBitVec

theorem hv4k_hamming_self (a : Hv4kWords) :
    hv4kHamming a a = 0 := by
  unfold hv4kHamming hv4kPopcnt hv4kXorBind
  have hzero : ∀ (xs : List UInt32) (acc : Nat),
      (List.zipWith (· ^^^ ·) xs xs).foldl (fun acc w => acc + popcntU32 w) acc = acc := by
    intro xs
    induction xs with
    | nil => intro acc; rfl
    | cons x rest ih =>
        intro acc
        simp only [List.zipWith_cons_cons, List.foldl_cons]
        have hx : x ^^^ x = 0 := by
          apply UInt32.eq_of_toBitVec_eq; simp
        rw [hx]
        have hp : popcntU32 0 = 0 := by decide
        rw [hp, Nat.add_zero]
        exact ih acc
  exact hzero a 0

/-! ## 4. Runtime Values (`DeclVal`) & Exact Type Truncation/Saturation -/

/-- Exact integer wrap / saturation semantics for every primitive `DeclTy`. -/
def maskDeclInt (ty : DeclTy) (v : Int) : Int :=
  match ty with
  | .i8 =>
      let u := (v.emod 256).toNat
      if u ≥ 128 then (u : Int) - 256 else (u : Int)
  | .u8 => (v.emod 256).toNat
  | .sat8 => max (-128) (min 127 v)
  | .i16 | .fix16 | .q15 | .q12 =>
      let u := (v.emod 65536).toNat
      if u ≥ 32768 then (u : Int) - 65536 else (u : Int)
  | .u16 | .bam16 => (v.emod 65536).toNat
  | .sat16 => max (-32768) (min 32767 v)
  | .i32 =>
      let u := (v.emod (2 ^ 32)).toNat
      if u ≥ 2 ^ 31 then (u : Int) - (2 ^ 32 : Int) else (u : Int)
  | .u32 | .idx _ => (v.emod (2 ^ 32)).toNat
  | .sat32 => max (-(2 ^ 31 : Int)) (min (2 ^ 31 - 1 : Int) v)
  | .i64 =>
      let u := (v.emod (2 ^ 64)).toNat
      if u ≥ 2 ^ 63 then (u : Int) - (2 ^ 64 : Int) else (u : Int)
  | .u64 => (v.emod (2 ^ 64)).toNat
  | .sat64 => max (-(2 ^ 63 : Int)) (min (2 ^ 63 - 1 : Int) v)
  | _ => v

/-- Exact saturating clamp for both signed and unsigned primitive types (`WrelaCore.ArithMode`). -/
def clampForSat (ty : DeclTy) (v : Int) : Int :=
  match ty with
  | .u8 => max 0 (min 255 v)
  | .u16 | .bam16 => max 0 (min 65535 v)
  | .u32 | .idx _ => max 0 (min (2 ^ 32 - 1 : Int) v)
  | .u64 => max 0 (min (2 ^ 64 - 1 : Int) v)
  | .i8 | .sat8 => max (-128) (min 127 v)
  | .i16 | .sat16 | .fix16 | .q15 | .q12 => max (-32768) (min 32767 v)
  | .i32 | .sat32 => max (-(2 ^ 31 : Int)) (min (2 ^ 31 - 1 : Int) v)
  | .i64 | .sat64 => max (-(2 ^ 63 : Int)) (min (2 ^ 63 - 1 : Int) v)
  | _ => maskDeclInt ty v

/-- True iff `ty` is a signed integer or signed fixed-point scalar type. -/
def isSignedDeclTy : DeclTy → Bool
  | .i8 | .i16 | .i32 | .i64 | .sat8 | .sat16 | .sat32 | .sat64 | .fix16 | .q15 | .q12 => true
  | _ => false

/-- Exact two's-complement unsigned bit-pattern in `[0, 2^(8*bytes))` for memory & bitwise ops. -/
def toTwosComp (ty : DeclTy) (x : Int) : Nat :=
  let mod : Int := (2 ^ (8 * declLeafByteSize ty) : Nat)
  (x.emod mod).toNat

/-- Exact two's-complement decoding from an unsigned bit-pattern `u` to signed/unsigned `Int`
    (always sign-extends `sat8`/`sat16`/`sat32`/`sat64` as well as `i8..i64` and `fix16`/`q12`/`q15`!). -/
def fromTwosComp (ty : DeclTy) (u : Nat) : Int :=
  match ty with
  | .i8 | .sat8 =>
      let v := u % 256
      if v ≥ 128 then (v : Int) - 256 else (v : Int)
  | .u8 => Int.ofNat (u % 256)
  | .i16 | .sat16 | .fix16 | .q15 | .q12 =>
      let v := u % 65536
      if v ≥ 32768 then (v : Int) - 65536 else (v : Int)
  | .u16 | .bam16 => Int.ofNat (u % 65536)
  | .i32 | .sat32 =>
      let v : Nat := u % (2 ^ 32)
      if v ≥ 2 ^ 31 then (v : Int) - (2 ^ 32 : Int) else (v : Int)
  | .u32 | .idx _ => Int.ofNat (u % (2 ^ 32))
  | .i64 | .sat64 =>
      let v : Nat := u % (2 ^ 64)
      if v ≥ 2 ^ 63 then (v : Int) - (2 ^ 64 : Int) else (v : Int)
  | .u64 => Int.ofNat (u % (2 ^ 64))
  | _ => Int.ofNat u

/-- Exact saturating Q15 fixed-point multiply `(a * b) / 32768` (matches `WrelaCore.ArithMode.fix`). -/
def q15Mul (a b : Int) : Int :=
  clampForSat .q15 ((a * b) / 32768)

/-- Exact saturating Q8.8 `fix16` multiply `(a * b) / 256` (matches `WrelaCore.ArithMode.fix`). -/
def fix16Mul (a b : Int) : Int :=
  clampForSat .fix16 ((a * b) / 256)

/-- Exact saturating Q4.12 `q12` multiply `(a * b) / 4096` (matches `WrelaCore.ArithMode.fix`). -/
def q12Mul (a b : Int) : Int :=
  clampForSat .q12 ((a * b) / 4096)

/-- Complex Q15 saturating phasor multiply `(ar + i·ai) * (br + i·bi)`. -/
def q15ComplexMul (ar ai br bi : Int) : Int × Int :=
  (clampForSat .q15 ((ar * br - ai * bi) / 32768),
   clampForSat .q15 ((ar * bi + ai * br) / 32768))

/-- Honest typed runtime value for `WrelaLang.DeclEval` (zero 4-byte collapsing). -/
inductive DeclVal where
  | intV     (v : Int)
  | boolV    (b : Bool)
  | vec3V    (x y z : Int)
  | fiber8V  (lanes : List Int)   -- exact 8 lanes
  | htable8V (words : HTable8.Words)
  | leech24V (lanes : List Int)   -- exact 24 i16 lanes (3 × 8D)
  | hv4kV    (words : Hv4kWords)  -- exact 128 × u32 = 512 bytes
  | recordV  (fields : List (String × DeclVal))
  | enumV    (tag : Nat) (payload : Option DeclVal)
  | arrayV   (elems : List DeclVal)
  deriving Repr, Inhabited

private def mapFieldsAux {α β : Type} (f : String → α → β) : List (String × α) → List (String × β)
  | [] => []
  | (k, v) :: rest => (k, f k v) :: mapFieldsAux f rest

private def foldFieldsAux {α σ : Type} (f : σ → String → α → σ) (acc : σ) : List (String × α) → σ
  | [] => acc
  | (k, v) :: rest => foldFieldsAux f (f acc k v) rest

private def beqFieldsAux (eq : DeclVal → DeclVal → Bool) :
    List (String × DeclVal) → List (String × DeclVal) → Bool
  | [], [] => true
  | (k1, v1) :: r1, (k2, v2) :: r2 => k1 == k2 && eq v1 v2 && beqFieldsAux eq r1 r2
  | _, _ => false

private def beqListAux (eq : DeclVal → DeclVal → Bool) : List DeclVal → List DeclVal → Bool
  | [], [] => true
  | a :: r1, b :: r2 => eq a b && beqListAux eq r1 r2
  | _, _ => false

def declValBeqFuel : Nat → DeclVal → DeclVal → Bool
  | 0, _, _ => false
  | _ + 1, .intV a, .intV b => a == b
  | _ + 1, .boolV a, .boolV b => a == b
  | _ + 1, .vec3V x1 y1 z1, .vec3V x2 y2 z2 => x1 == x2 && y1 == y2 && z1 == z2
  | _ + 1, .fiber8V a, .fiber8V b => a == b
  | _ + 1, .htable8V a, .htable8V b => a == b
  | _ + 1, .leech24V a, .leech24V b => a == b
  | _ + 1, .hv4kV a, .hv4kV b => a == b
  | fuel + 1, .recordV a, .recordV b => beqFieldsAux (declValBeqFuel fuel) a b
  | _ + 1, .enumV t1 none, .enumV t2 none => t1 == t2
  | fuel + 1, .enumV t1 (some p1), .enumV t2 (some p2) => t1 == t2 && declValBeqFuel fuel p1 p2
  | fuel + 1, .arrayV a, .arrayV b => beqListAux (declValBeqFuel fuel) a b
  | _ + 1, _, _ => false

instance : BEq DeclVal := ⟨declValBeqFuel 32⟩

/-- Default zero value for any `DeclTy`. -/
def defaultDeclVal : Nat → List TypeDecl → DeclTy → DeclVal
  | 0, _, _ => .intV 0
  | fuel + 1, types, ty =>
      match ty with
      | .bool => .boolV false
      | .vec3 _ => .vec3V 0 0 0
      | .fiber8 _ => .fiber8V (List.replicate 8 0)
      | .htable8 => .htable8V HTable8.empty
      | .leech24 => .leech24V (List.replicate 24 0)
      | .hv4k => .hv4kV hv4kZero
      | .named nm =>
          match lookupTypeDeclSoa types nm with
          | some (.recordT fs) =>
              .recordV (mapFieldsAux (fun _ ft => defaultDeclVal fuel types ft) fs)
          | some (.enumT ((_, pty?) :: _)) =>
              .enumV 0 (match pty? with | some pt => some (defaultDeclVal fuel types pt) | none => none)
          | _ => .intV 0
      | _ => .intV 0

def DeclVal.asInt : DeclVal → Int
  | .intV v => v
  | .boolV b => if b then 1 else 0
  | _ => 0

def DeclVal.asBool : DeclVal → Bool
  | .boolV b => b
  | .intV v => v != 0
  | _ => false

def DeclVal.asVec3 : DeclVal → Int × Int × Int
  | .vec3V x y z => (x, y, z)
  | .intV v => (v, v, v)
  | _ => (0, 0, 0)

def DeclVal.asHv4k : DeclVal → Hv4kWords
  | .hv4kV ws => ws
  | .intV n => hv4kFromSeed n.natAbs
  | _ => hv4kZero

/-! ## 5. Memory Read/Write Helpers Over `SoaLayout` & `WrelaCore.Mem` -/

/-- Encode a single `DeclVal` leaf of primitive type `ty` into `declLeafByteSize ty` bytes. -/
def encodeLeafVal (ty : DeclTy) (v : DeclVal) : List UInt8 :=
  match ty, v with
  | .bool, .boolV b => [if b then 1 else 0]
  | .fiber8 inner, .fiber8V ls =>
      let k := declLeafByteSize inner
      let padded := (ls ++ List.replicate 8 0).take 8
      encodeLaneWords k (padded.map fun z => (z.emod ((256 ^ k : Nat) : Int)).toNat)
  | .leech24, .leech24V ls =>
      let padded := (ls ++ List.replicate 24 0).take 24
      encodeLaneWords 2 (padded.map fun z => (z.emod 65536).toNat)
  | .htable8, .htable8V ws =>
      encodeLaneWords 4 (((ws ++ HTable8.empty).take HTable8.width).map UInt32.toNat)
  | .hv4k, .hv4kV ws =>
      let padded := (ws ++ List.replicate 128 0).take 128
      encodeLaneWords 4 (padded.map UInt32.toNat)
  | _, .intV z =>
      let k := declLeafByteSize ty
      encodeLEBytes k (z.emod ((256 ^ k : Nat) : Int)).toNat
  | _, _ =>
      List.replicate (declLeafByteSize ty) 0

/-- Decode a single leaf `DeclVal` from `declLeafByteSize ty` bytes (uses two's-complement
    sign-extension via `fromTwosComp` so negative `sat8..sat64` values round-trip identically!). -/
def decodeLeafVal (ty : DeclTy) (bs : List UInt8) : DeclVal :=
  match ty with
  | .bool => .boolV (decodeLEBytes bs != 0)
  | .fiber8 inner =>
      let k := declLeafByteSize inner
      match decodeLaneWords k 8 bs with
      | some ws => .fiber8V (ws.map fun (u : Nat) => fromTwosComp inner u)
      | none => .fiber8V (List.replicate 8 0)
  | .leech24 =>
      match decodeLaneWords 2 24 bs with
      | some ws => .leech24V (ws.map fun (u : Nat) => fromTwosComp .i16 u)
      | none => .leech24V (List.replicate 24 0)
  | .htable8 =>
      match decodeLaneWords 4 HTable8.width bs with
      | some ws => .htable8V (ws.map UInt32.ofNat)
      | none => .htable8V HTable8.empty
  | .hv4k =>
      match decodeLaneWords 4 128 bs with
      | some ws => .hv4kV (ws.map UInt32.ofNat)
      | none => .hv4kV hv4kZero
  | _ => .intV (fromTwosComp ty (decodeLEBytes bs))

/-- **Theorem (`sat32_encode_decode_roundtrip`)**:
    Encoding and decoding ANY in-range signed 32-bit saturating integer (`sat32`, including
    negatives like `-5` and `-2^31`) via `encodeLeafVal`/`decodeLeafVal` recovers the EXACT value! -/
theorem sat32_encode_decode_roundtrip (x : Int)
    (hlo : -(2 ^ 31 : Int) ≤ x) (hhi : x ≤ (2 ^ 31 : Int) - 1) :
    decodeLeafVal .sat32 (encodeLeafVal .sat32 (.intV x)) = .intV x := by
  simp only [encodeLeafVal, decodeLeafVal, declLeafByteSize, fromTwosComp]
  congr 1
  have h256 : (256 ^ 4 : Nat) = 2 ^ 32 := by decide
  have h256i : ((256 ^ 4 : Nat) : Int) = (2 ^ 32 : Int) := by decide
  have hmod_lt32 : (x.emod (2 ^ 32 : Int)).toNat < 2 ^ 32 := by
    have hnn : (0 : Int) ≤ x.emod (2 ^ 32 : Int) := Int.emod_nonneg x (by decide)
    have hlt : x.emod (2 ^ 32 : Int) < (2 ^ 32 : Int) := Int.emod_lt_of_pos x (by decide)
    omega
  simp only [decodeLEBytes_encodeLEBytes, h256, h256i, Nat.mod_eq_of_lt hmod_lt32]
  by_cases hneg : x < 0
  · have hsum : (0 : Int) ≤ x + (2 ^ 32 : Int) ∧ x + (2 ^ 32 : Int) < (2 ^ 32 : Int) := by omega
    have heq : x.emod (2 ^ 32 : Int) = x + (2 ^ 32 : Int) := by
      have h1 : x.emod (2 ^ 32 : Int) = ((x + (2 ^ 32 : Int)) + (2 ^ 32 : Int) * (-1)).emod (2 ^ 32 : Int) :=
        congrArg (fun (z : Int) => z.emod (2 ^ 32 : Int)) (by omega)
      rw [h1]
      change ((x + (2 ^ 32 : Int)) + (2 ^ 32 : Int) * (-1)) % (2 ^ 32 : Int) = x + (2 ^ 32 : Int)
      rw [Int.add_mul_emod_self_left]
      exact Int.emod_eq_of_lt hsum.1 hsum.2
    simp only [heq]
    split <;> omega
  · have heq : x.emod (2 ^ 32 : Int) = x :=
      Int.emod_eq_of_lt (by omega) (by omega)
    simp only [heq]
    split <;> omega

/-- Read a `u32` scalar from a named column at index `idx`. -/
def readColU32 (lay : SoaLayout) (m : Mem) (colName : String) (idx : Nat) : Nat :=
  match lay.findCol colName with
  | none => 0
  | some col =>
      match m.readSpan (col.elemSpan idx) with
      | some bs => decodeLEBytes bs
      | none => 0

/-- Write a `u32` scalar into a named column at index `idx`. -/
def writeColU32 (lay : SoaLayout) (m : Mem) (colName : String) (idx : Nat) (val : Nat) : Mem :=
  match lay.findCol colName with
  | none => m
  | some col =>
      (m.writeSpan (col.elemSpan idx) (encodeLEBytes 4 val)).getD m

/-- Bitset read at bit index `idx` inside a `u32` bitset column. -/
def readBitset (lay : SoaLayout) (m : Mem) (colName : String) (idx : Nat) : Bool :=
  let word := readColU32 lay m colName (idx / 32)
  ((word >>> (idx % 32)) &&& 1) == 1

/-- Bitset write at bit index `idx` inside a `u32` bitset column. -/
def writeBitset (lay : SoaLayout) (m : Mem) (colName : String) (idx : Nat) (bit : Bool) : Mem :=
  let wIdx := idx / 32
  let mask := 1 <<< (idx % 32)
  let old := readColU32 lay m colName wIdx
  let nw := if bit then old ||| mask else old &&& (0xFFFFFFFF ^^^ mask)
  writeColU32 lay m colName wIdx nw

/-- Encode a compound `DeclVal` into flat bytes (for enum payload serialization & HTable key hashing). -/
def encodeFlatVal : Nat → List TypeDecl → DeclTy → DeclVal → List UInt8
  | 0, _, _, _ => []
  | fuel + 1, types, ty, v =>
      match ty, v with
      | .vec3 inner, .vec3V x y z =>
          encodeFlatVal fuel types inner (.intV x) ++
          encodeFlatVal fuel types inner (.intV y) ++
          encodeFlatVal fuel types inner (.intV z)
      | .named nm, .recordV rfs =>
          match lookupTypeDeclSoa types nm with
          | some (.recordT fs) =>
              fs.flatMap fun (fn, ft) =>
                let fv := (rfs.find? (fun p => p.1 == fn)).map (·.2) |>.getD (defaultDeclVal fuel types ft)
                encodeFlatVal fuel types ft fv
          | _ => []
      | .named nm, .enumV tag pay? =>
          match lookupTypeDeclSoa types nm with
          | some (.enumT vs) =>
              let maxP := (enumMaxPayloadBytesSoa fuel types vs).getD 0
              let pBytes := match vs[tag]?, pay? with
                | some (_, some pty), some pv => encodeFlatVal fuel types pty pv
                | _, _ => []
              let padded := (pBytes ++ List.replicate maxP 0).take maxP
              encodeLEBytes 4 tag ++ padded
          | _ => encodeLEBytes 4 tag
      | _, _ => encodeLeafVal ty v

/-- Decode a compound `DeclVal` from flat bytes (inverse of `encodeFlatVal`). -/
def decodeFlatVal : Nat → List TypeDecl → DeclTy → List UInt8 → DeclVal × List UInt8
  | 0, _, _, bs => (.intV 0, bs)
  | fuel + 1, types, ty, bs =>
      match ty with
      | .vec3 inner =>
          let (vx, r1) := decodeFlatVal fuel types inner bs
          let (vy, r2) := decodeFlatVal fuel types inner r1
          let (vz, r3) := decodeFlatVal fuel types inner r2
          (.vec3V vx.asInt vy.asInt vz.asInt, r3)
      | .named nm =>
          match lookupTypeDeclSoa types nm with
          | some (.recordT fs) =>
              let rec go (rest : List (String × DeclTy)) (cur : List UInt8) :
                  List (String × DeclVal) × List UInt8 :=
                match rest with
                | [] => ([], cur)
                | (fn, ft) :: tl =>
                    let (fv, cur1) := decodeFlatVal fuel types ft cur
                    let (more, cur2) := go tl cur1
                    ((fn, fv) :: more, cur2)
              let (vals, rem) := go fs bs
              (.recordV vals, rem)
          | some (.enumT vs) =>
              let maxP := (enumMaxPayloadBytesSoa fuel types vs).getD 0
              let tag := decodeLEBytes (bs.take 4)
              let payBs := (bs.drop 4).take maxP
              let rem := bs.drop (4 + maxP)
              let pay? := match vs[tag]? with
                | some (_, some pty) => some (decodeFlatVal fuel types pty payBs).1
                | _ => none
              (.enumV tag pay?, rem)
          | _ => (.intV 0, bs)
      | _ =>
          let k := declLeafByteSize ty
          (decodeLeafVal ty (bs.take k), bs.drop k)

/-- Read any `DeclTy` value stored in SoA columns with prefix `pfx` at element index `idx`. -/
def readSoaVal : Nat → List TypeDecl → SoaLayout → Mem → String → DeclTy → Nat → DeclVal
  | 0, _, _, _, _, _, _ => .intV 0
  | fuel + 1, types, lay, m, pfx, ty, idx =>
      match ty with
      | .vec3 inner =>
          let vx := readSoaVal fuel types lay m (pfx ++ ".x") inner idx
          let vy := readSoaVal fuel types lay m (pfx ++ ".y") inner idx
          let vz := readSoaVal fuel types lay m (pfx ++ ".z") inner idx
          .vec3V vx.asInt vy.asInt vz.asInt
      | .named nm =>
          match lookupTypeDeclSoa types nm with
          | some (.recordT fs) =>
              .recordV (mapFieldsAux (fun fn ft => readSoaVal fuel types lay m (pfx ++ "." ++ fn) ft idx) fs)
          | some (.enumT vs) =>
              let tag := readColU32 lay m (pfx ++ ".__tag") idx
              let maxP := (enumMaxPayloadBytesSoa fuel types vs).getD 0
              let pay? :=
                if maxP == 0 then none
                else match vs[tag]?, lay.findCol (pfx ++ ".__payload") with
                | some (_, some pty), some pCol =>
                    match m.readSpan (pCol.itemSpan idx) with
                    | some bs => some (decodeFlatVal fuel types pty bs).1
                    | none => none
                | _, _ => none
              .enumV tag pay?
          | _ => .intV 0
      | _ =>
          match lay.findCol pfx with
          | none => defaultDeclVal fuel types ty
          | some col =>
              match m.readSpan (col.elemSpan idx) with
              | some bs => decodeLeafVal ty bs
              | none => defaultDeclVal fuel types ty

/-- Write any `DeclTy` value into SoA columns with prefix `pfx` at element index `idx`. -/
def writeSoaVal : Nat → List TypeDecl → SoaLayout → Mem → String → DeclTy → Nat → DeclVal → Mem
  | 0, _, _, m, _, _, _, _ => m
  | fuel + 1, types, lay, m, pfx, ty, idx, v =>
      match ty, v with
      | .vec3 inner, .vec3V x y z =>
          let m1 := writeSoaVal fuel types lay m (pfx ++ ".x") inner idx (.intV x)
          let m2 := writeSoaVal fuel types lay m1 (pfx ++ ".y") inner idx (.intV y)
          writeSoaVal fuel types lay m2 (pfx ++ ".z") inner idx (.intV z)
      | .vec3 inner, .intV x =>
          let m1 := writeSoaVal fuel types lay m (pfx ++ ".x") inner idx (.intV x)
          let m2 := writeSoaVal fuel types lay m1 (pfx ++ ".y") inner idx (.intV x)
          writeSoaVal fuel types lay m2 (pfx ++ ".z") inner idx (.intV x)
      | .named nm, .recordV rfs =>
          match lookupTypeDeclSoa types nm with
          | some (.recordT fs) =>
              foldFieldsAux (fun acc fn ft =>
                let fv := (rfs.find? (fun p => p.1 == fn)).map (·.2) |>.getD (defaultDeclVal fuel types ft)
                writeSoaVal fuel types lay acc (pfx ++ "." ++ fn) ft idx fv) m fs
          | _ => m
      | .named nm, .enumV tag pay? =>
          match lookupTypeDeclSoa types nm with
          | some (.enumT vs) =>
              let m1 := writeColU32 lay m (pfx ++ ".__tag") idx tag
              let maxP := (enumMaxPayloadBytesSoa fuel types vs).getD 0
              if maxP == 0 then m1
              else match vs[tag]?, pay?, lay.findCol (pfx ++ ".__payload") with
              | some (_, some pty), some pv, some pCol =>
                  let raw := encodeFlatVal fuel types pty pv
                  let padded := (raw ++ List.replicate maxP 0).take maxP
                  (m1.writeSpan (pCol.itemSpan idx) padded).getD m1
              | _, _, _ => m1
          | _ => m
      | _, _ =>
          match lay.findCol pfx with
          | none => m
          | some col =>
              let bs := encodeLeafVal ty v
              (m.writeSpan (col.elemSpan idx) bs).getD m

/-! ## 6. Pool (`O(1)` Free-List), Ring Channel, & Bounded `HTable` Operations -/

/-- Initialize a `pool`'s deterministic `O(1)` free-list (`freeHead := 0`, `freeNext[i] := i + 1`,
    `count := 0`, `activeMask := 0`, `gen := 0`). -/
def initPool (lay : SoaLayout) (m : Mem) (pd : PoolLayoutDesc) : Mem :=
  let m1 := writeColU32 lay m pd.countCol 0 0
  let m2 := writeColU32 lay m1 pd.freeHeadCol 0 0
  (List.range pd.maxCap).foldl (fun acc i =>
    let next := if i + 1 < pd.maxCap then i + 1 else pd.maxCap
    writeColU32 lay acc pd.freeNextCol i next) m2

/-- Deterministic `O(1)` pool `spawn`: pops `freeHead`, marks `activeMask[slot] = 1`, increments
    `count` and `gen[slot]`, returns `some (slot, mem')` (or `none` if full). -/
def poolSpawn (lay : SoaLayout) (m : Mem) (pd : PoolLayoutDesc) : Option (Nat × Mem) :=
  let cnt := readColU32 lay m pd.countCol 0
  let head := readColU32 lay m pd.freeHeadCol 0
  if cnt ≥ pd.maxCap || head ≥ pd.maxCap then none
  else
    let nxt := readColU32 lay m pd.freeNextCol head
    let g := readColU32 lay m pd.genCol head
    let m1 := writeColU32 lay m pd.countCol 0 (cnt + 1)
    let m2 := writeColU32 lay m1 pd.freeHeadCol 0 nxt
    let m3 := writeBitset lay m2 pd.activeMaskCol head true
    let m4 := writeColU32 lay m3 pd.genCol head (g + 1)
    some (head, m4)

/-- Deterministic `O(1)` pool `retire`: clears `activeMask[slot] = 0`, pushes `slot` onto
    `freeHead`, decrements `count`. No-op if `slot ≥ maxCap` or already inactive. -/
def poolRetire (lay : SoaLayout) (m : Mem) (pd : PoolLayoutDesc) (slot : Nat) : Mem :=
  if slot ≥ pd.maxCap || !readBitset lay m pd.activeMaskCol slot then m
  else
    let cnt := readColU32 lay m pd.countCol 0
    let head := readColU32 lay m pd.freeHeadCol 0
    let m1 := writeBitset lay m pd.activeMaskCol slot false
    let m2 := writeColU32 lay m1 pd.freeNextCol slot head
    let m3 := writeColU32 lay m2 pd.freeHeadCol 0 slot
    writeColU32 lay m3 pd.countCol 0 (cnt - 1)

/-- Return the ordered list of currently active indices in `pool`. -/
def poolActiveIndices (lay : SoaLayout) (m : Mem) (pd : PoolLayoutDesc) : List Nat :=
  (List.range pd.maxCap).filter (fun i => readBitset lay m pd.activeMaskCol i)

/-- Bounded ring `channel` `push`: deterministic drop-on-full when `count ≥ cap`. -/
def channelPush (types : List TypeDecl) (lay : SoaLayout) (m : Mem)
    (cd : ChannelLayoutDesc) (v : DeclVal) : Mem :=
  let cnt := readColU32 lay m cd.countCol 0
  if cnt ≥ cd.cap || cd.cap == 0 then m
  else
    let tail := readColU32 lay m cd.tailCol 0 % cd.cap
    let m1 := writeSoaVal 16 types lay m cd.ringPrefix cd.ty tail v
    let m2 := writeColU32 lay m1 cd.tailCol 0 ((tail + 1) % cd.cap)
    writeColU32 lay m2 cd.countCol 0 (cnt + 1)

/-- Bounded ring `channel` `pop`: returns `some (val, mem')` if `count > 0`, else `none`. -/
def channelPop (types : List TypeDecl) (lay : SoaLayout) (m : Mem)
    (cd : ChannelLayoutDesc) : Option (DeclVal × Mem) :=
  let cnt := readColU32 lay m cd.countCol 0
  if cnt == 0 || cd.cap == 0 then none
  else
    let head := readColU32 lay m cd.headCol 0 % cd.cap
    let v := readSoaVal 16 types lay m cd.ringPrefix cd.ty head
    let m1 := writeColU32 lay m cd.headCol 0 ((head + 1) % cd.cap)
    let m2 := writeColU32 lay m1 cd.countCol 0 (cnt - 1)
    some (v, m2)

/-- Non-destructive peek at the front item of a ring `channel` (used by `refreshHoldStmt` for `popChan`). -/
def channelPeek (types : List TypeDecl) (lay : SoaLayout) (m : Mem)
    (cd : ChannelLayoutDesc) : DeclVal :=
  let cnt := readColU32 lay m cd.countCol 0
  if cnt == 0 || cd.cap == 0 then defaultDeclVal 8 types cd.ty
  else
    let head := readColU32 lay m cd.headCol 0 % cd.cap
    readSoaVal 16 types lay m cd.ringPrefix cd.ty head

/-- Indexed HTable storage and inline table values use the same
    linear probe. Hash equality is never enough to retrieve a key. -/
private def htableSlot (types : List TypeDecl) (lay : SoaLayout) (m : Mem)
    (hd : HTableLayoutDesc) (key : DeclVal) : Option Nat :=
  let bs := encodeFlatVal 16 types hd.keyTy key
  HTable.locate hd.cap hd.probeBound bs (readBitset lay m hd.occupiedCol) fun slot =>
    let cur := readSoaVal 16 types lay m hd.keyPrefix hd.keyTy slot
    encodeFlatVal 16 types hd.keyTy cur == bs

def htableGet (types : List TypeDecl) (lay : SoaLayout) (m : Mem)
    (hd : HTableLayoutDesc) (key : DeclVal) : DeclVal :=
  let missing := defaultDeclVal 16 types hd.valTy
  match htableSlot types lay m hd key with
  | none => missing
  | some slot =>
    if readBitset lay m hd.occupiedCol slot then
      readSoaVal 16 types lay m hd.valPrefix hd.valTy slot
    else missing

def htablePut (types : List TypeDecl) (lay : SoaLayout) (m : Mem)
    (hd : HTableLayoutDesc) (key val : DeclVal) : Bool × Mem :=
  match htableSlot types lay m hd key with
  | none => (false,m)
  | some slot =>
    let updated := if readBitset lay m hd.occupiedCol slot then m else
      let mark := writeBitset lay m hd.occupiedCol slot true
      writeSoaVal 16 types lay mark hd.keyPrefix hd.keyTy slot key
    (true,writeSoaVal 16 types lay updated hd.valPrefix hd.valTy slot val)

/-! ## 7. True 3D `shape` CSG & Bounded `sdf_raymarch` Evaluator -/

/-- Periodic domain repetition fold along one axis (`p` folded to `[-r/2, r/2)` when `r > 0`). -/
def foldAxis (p r : Int) : Int :=
  if r ≤ 0 then p
  else
    let half := r / 2
    ((p + half).emod r) - half

/-- Pure-integer evaluation of a `ShapeExpr` at 3D point `(px, py, pz)` in `fix16` Q8.8. -/
def evalShapeExpr3D (e : ShapeExpr) (px py pz : Int) : Int :=
  match e with
  | .boxS _ hx hy hz =>
      boxSdf3D (hx : Int) (hy : Int) (hz : Int) px py pz
  | .sphereS _ r =>
      sphereSdf3D (r : Int) px py pz
  | .moveS _ body dx dy dz =>
      evalShapeExpr3D body (px - dx) (py - dy) (pz - dz)
  | .rotorS _ body rx ry rz rw =>
      let m : Pga16Motor := { s := rw, b23 := rx, b31 := ry, b12 := rz, tx := 0, ty := 0, tz := 0 }
      let (qx, qy, qz) := m.applyInvPoint px py pz
      evalShapeExpr3D body qx qy qz
  | .repS _ body rx ry rz =>
      evalShapeExpr3D body
        (foldAxis px (rx : Int))
        (foldAxis py (ry : Int))
        (foldAxis pz (rz : Int))
  | .unionS _ a b =>
      min (evalShapeExpr3D a px py pz) (evalShapeExpr3D b px py pz)
  | .interS _ a b =>
      max (evalShapeExpr3D a px py pz) (evalShapeExpr3D b px py pz)
  | .diffS _ a b =>
      max (evalShapeExpr3D a px py pz) (-(evalShapeExpr3D b px py pz))
  | .varS _ _ => 0

/-- Resolve lexical shape bindings once, in source order. -/
def resolveShapeDecl (sh : ShapeDecl) : ShapeExpr :=
  let rec subst (env : List (String × ShapeExpr)) (e : ShapeExpr) : ShapeExpr :=
    match e with
    | .varS _ nm => (env.find? (fun p => p.1 == nm)).map (·.2) |>.getD e
    | .unionS sp a b => .unionS sp (subst env a) (subst env b)
    | .interS sp a b => .interS sp (subst env a) (subst env b)
    | .diffS sp a b => .diffS sp (subst env a) (subst env b)
    | .moveS sp b dx dy dz => .moveS sp (subst env b) dx dy dz
    | .rotorS sp b rx ry rz rw => .rotorS sp (subst env b) rx ry rz rw
    | .repS sp b rx ry rz => .repS sp (subst env b) rx ry rz
    | other => other
  let env := sh.lets.foldl (fun acc (nm, rhs) => (nm, subst acc rhs) :: acc) []
  subst env sh.body

def evalShapeDecl3D (sh : ShapeDecl) : Int → Int → Int → Int :=
  evalShapeExpr3D (resolveShapeDecl sh)

/-- Inclusive ray parameter limit in Q8.8 units. Check it before sampling,
    including after a long step that would land directly on a surface. -/
def rayLimit : Nat := 16384

/-- Bounded pure-integer 3D sphere-tracing raymarcher `sdf_raymarch(shape, origin, dir, max_steps)`.
    `origin` is in `fix16` Q8.8; `dir` is a Q8.8 direction vector (`256 = 1.0`).
    Returns hit distance `t ≥ 0` in `fix16` Q8.8 on surface hit (`d ≤ 0`), or `-1` on miss! -/
def sdfRaymarch3D (sdf : Int → Int → Int → Int)
    (ox oy oz dx dy dz : Int) (maxSteps : Nat) : Int :=
  let rec go (rem : Nat) (t : Int) : Int :=
    match rem with
    | 0 => -1
    | r + 1 =>
        if t > (rayLimit : Int) then -1 else
        let px := ox + (dx * t) / 256
        let py := oy + (dy * t) / 256
        let pz := oz + (dz * t) / 256
        let d := sdf px py pz
        if d ≤ 0 then t else go r (t + max 1 d)
  go maxSteps 0

/-- No surface hit can alias a short depth when stored as a signed halfword. -/
theorem sdfRaymarch3D_range (sdf : Int → Int → Int → Int)
    (ox oy oz dx dy dz : Int) (steps : Nat) :
    let hit := sdfRaymarch3D sdf ox oy oz dx dy dz steps
    hit = -1 ∨ (0 ≤ hit ∧ hit ≤ 16384) := by
  have bound (k : Nat) (t : Int) (ht : 0 ≤ t) :
      let hit := sdfRaymarch3D.go sdf ox oy oz dx dy dz k t
      hit = -1 ∨ (0 ≤ hit ∧ hit ≤ 16384) := by
    induction k generalizing t with
    | zero => exact Or.inl rfl
    | succ k ih =>
      rw [sdfRaymarch3D.go]
      split
      · exact Or.inl rfl
      · rename_i h
        dsimp only
        split
        · exact Or.inr ⟨ht, by unfold rayLimit at h; omega⟩
        · exact ih _ (by omega)
  exact bound steps 0 (by decide)

#guard sdfRaymarch3D (fun _ _ z => 16384 - z) 0 0 0 0 0 256 2 == 16384
#guard sdfRaymarch3D (fun _ _ z => 16385 - z) 0 0 0 0 0 256 2 == -1

/-! ## 8. Full Operational Semantics (`evalDeclStep`) Over `TypedDeclProg` + `SoaLayout` + `Mem` -/

/-- Runtime environment for expression & statement evaluation. -/
structure EvalCtx where
  prog : TypedDeclProg
  types : List TypeDecl
  lay : SoaLayout
  mPrev : Mem            -- snapshot for `prev` reads
  locals : List (String × DeclVal) := []
  inPrev : Bool := false -- true inside `prev(...)`
  loopFlatIdx : Nat := 0 -- flattened enclosing loop iteration index for per-cell `hold` shadow slots
  holdPath : String := "" -- unique structural AST path matching `HoldSlotDesc.structKey`

def EvalCtx.findLocal (ctx : EvalCtx) (nm : String) : Option DeclVal :=
  (ctx.locals.find? (fun p => p.1 == nm)).map (·.2)

def EvalCtx.pushLocal (ctx : EvalCtx) (nm : String) (v : DeclVal) : EvalCtx :=
  { ctx with locals := (nm, v) :: ctx.locals }

-- A path is consumed only by hold lookup. In a hold-free program, avoid
-- allocating a new path at every expression node of every iteration.
@[inline] def SoaLayout.holdChild (lay : SoaLayout) (path tag : String) : String :=
  if lay.holdSlots.isEmpty then path else holdPathChild path tag

@[inline] def EvalCtx.childHold (ctx : EvalCtx) (tag : String) : EvalCtx :=
  { ctx with holdPath := ctx.lay.holdChild ctx.holdPath tag }

theorem EvalCtx.childHold_lookup (ctx : EvalCtx) (tag : String) :
    ctx.lay.findHoldSlotByKey (ctx.childHold tag).holdPath =
      ctx.lay.findHoldSlotByKey (holdPathChild ctx.holdPath tag) := by
  simp only [childHold, SoaLayout.holdChild, SoaLayout.findHoldSlotByKey]
  cases ctx.lay.holdSlots <;> rfl

/-- Resolve a `Topology` for an edge domain OR a base topology domain (preserving exact `boundary`!). -/
def topologyOfDom (env : ElabEnv) (edgeDom : String) : Option Topology :=
  match edgeTopologyOf env edgeDom with
  | some t => some t
  | none => env.findTopo edgeDom

/-- Compute exact local `sheaf_h1` 1-cocycle disagreement energy over witnessed `Topology.edgeList`.
    When `active? = some act`, skips any edge whose endpoint is an inactive pool slot! -/
def computeSheafH1 (vals : List DeclVal) (topo : Topology) (active? : Option (Array Bool) := none) : Int :=
  let arr := vals.toArray
  let edges := edgeList topo.space topo.radius topo.boundary
  edges.foldl (fun acc (u, v) =>
    let activeOk := match active? with
      | none => true
      | some act => act.getD u false && act.getD v false
    if activeOk && u < arr.size && v < arr.size then
      let duv := match arr[u]!, arr[v]! with
        | .hv4kV a, .hv4kV b => (hv4kHamming a b : Int)
        | .intV a, .intV b => ((a - b).natAbs : Int)
        | .vec3V x1 y1 z1, .vec3V x2 y2 z2 =>
            (((x1 - x2).natAbs + (y1 - y2).natAbs + (z1 - z2).natAbs) : Int)
        | .fiber8V a, .fiber8V b =>
            (List.zipWith (fun p q => ((p - q).natAbs : Int)) a b).foldl (· + ·) 0
        | .leech24V a, .leech24V b =>
            (List.zipWith (fun p q => ((p - q).natAbs : Int)) a b).foldl (· + ·) 0
        | _, _ => 0
      acc + duv
    else acc) 0

/-- Apply a scalar integer binary operator at exact type `ty` (non-recursive).
    - Bitwise `&`, `|`, `^` use exact two's-complement bit-width representation (`toTwosComp`/`fromTwosComp`),
      preserving bijectivity (`(x ^ y) ^ y = x`) for ALL signed, saturating (`sat8..sat64`), and unsigned types!
    - `<<` / `>>` mask shift counts modulo operand bit-width (`8 * declLeafByteSize ty`), using arithmetic
      floor-shift (`Int.ediv`) on signed types and logical shift on unsigned.
    - `+`, `-`, `*` on `fix16`, `q12`, `q15` saturate and scale cleanly matching `WrelaCore.ArithMode.fix`.
    - `+|`, `-|`, `*|` saturate cleanly for BOTH signed and unsigned types (`clampForSat`). -/
def evalIntBinOp (op : DeclBinOp) (ty : DeclTy) (x y : Int) : Int :=
  match op with
  | .add =>
      match ty with
      | .fix16 | .q12 | .q15 => clampForSat ty (x + y)
      | _ => maskDeclInt ty (x + y)
  | .sub =>
      match ty with
      | .fix16 | .q12 | .q15 => clampForSat ty (x - y)
      | _ => maskDeclInt ty (x - y)
  | .addSat => clampForSat ty (x + y)
  | .subSat => clampForSat ty (x - y)
  | .mul =>
      match ty with
      | .q15 => q15Mul x y
      | .fix16 => fix16Mul x y
      | .q12 => q12Mul x y
      | _ => maskDeclInt ty (x * y)
  | .mulSat =>
      match ty with
      | .q15 => q15Mul x y
      | .fix16 => fix16Mul x y
      | .q12 => q12Mul x y
      | _ => clampForSat ty (x * y)
  | .div => if y == 0 then 0 else maskDeclInt ty (x / y)
  | .mod => if y == 0 then 0 else maskDeclInt ty (x % y)
  | .bitAnd => fromTwosComp ty (toTwosComp ty x &&& toTwosComp ty y)
  | .bitOr  => fromTwosComp ty (toTwosComp ty x ||| toTwosComp ty y)
  | .bitXor => fromTwosComp ty (toTwosComp ty x ^^^ toTwosComp ty y)
  | .shl =>
      let bits := max 1 (8 * declLeafByteSize ty)
      let sh := y.natAbs % bits
      maskDeclInt ty (x * (2 ^ sh : Int))
  | .shr =>
      let bits := max 1 (8 * declLeafByteSize ty)
      let sh := y.natAbs % bits
      if isSignedDeclTy ty then
        maskDeclInt ty (x.ediv ((2 ^ sh : Nat) : Int))
      else
        fromTwosComp ty (toTwosComp ty x / (2 ^ sh))
  | _ => 0

private theorem toTwosComp_fromTwosComp_32 (u : Nat) (hu : u < 2 ^ 32) :
    toTwosComp .i32 (fromTwosComp .i32 u) = u := by
  have hmod_nat : ((u : Int).emod (2 ^ 32 : Int)) = (u : Int) :=
    Int.emod_eq_of_lt (Int.natCast_nonneg u) (by omega)
  simp only [toTwosComp, fromTwosComp, declLeafByteSize]
  have hpow : (((2 ^ (8 * 4) : Nat) : Int)) = (2 ^ 32 : Int) := rfl
  rw [hpow, Nat.mod_eq_of_lt hu]
  split
  · have hsub : ((u : Int) - (2 ^ 32 : Int)).emod (2 ^ 32 : Int) = (u : Int) := by
      have h1 : (u : Int) - (2 ^ 32 : Int) = (u : Int) + (2 ^ 32 : Int) * (-1) := by omega
      rw [h1]
      change ((u : Int) + (2 ^ 32 : Int) * (-1)) % (2 ^ 32 : Int) = (u : Int)
      rw [Int.add_mul_emod_self_left]
      exact hmod_nat
    rw [hsub, Int.toNat_natCast]
  · rw [hmod_nat, Int.toNat_natCast]

private theorem toTwosComp_i32_lt (z : Int) : toTwosComp .i32 z < 2 ^ 32 := by
  simp only [toTwosComp, declLeafByteSize]
  have hpow : (2 ^ (8 * 4) : Nat) = 2 ^ 32 := rfl
  rw [hpow]
  have hnn : (0 : Int) ≤ z.emod ((2 ^ 32 : Nat) : Int) := Int.emod_nonneg z (by decide)
  have hlt : z.emod ((2 ^ 32 : Nat) : Int) < ((2 ^ 32 : Nat) : Int) := Int.emod_lt_of_pos z (by decide)
  omega

/-- **Theorem (`evalIntBinOp_xor_self_inverse_i32`)**:
    Two's-complement `^` on `i32` is strictly self-inverse for ALL signed 32-bit integers
    (including negatives like `-5`), preserving `shear x ^= y` Landauer bijectivity! -/
theorem evalIntBinOp_xor_self_inverse_i32 (x y : Int) (hx : maskDeclInt .i32 x = x) :
    evalIntBinOp .bitXor .i32 (evalIntBinOp .bitXor .i32 x y) y = x := by
  have hxor_lt : (toTwosComp .i32 x ^^^ toTwosComp .i32 y) < 2 ^ 32 :=
    Nat.xor_lt_two_pow (toTwosComp_i32_lt x) (toTwosComp_i32_lt y)
  simp only [evalIntBinOp]
  rw [toTwosComp_fromTwosComp_32 _ hxor_lt]
  have hcancel : (toTwosComp .i32 x ^^^ toTwosComp .i32 y) ^^^ toTwosComp .i32 y = toTwosComp .i32 x := by
    rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]
  rw [hcancel]
  have hux : toTwosComp .i32 x < 2 ^ 32 := toTwosComp_i32_lt x
  have heq_mask : fromTwosComp .i32 (toTwosComp .i32 x) = maskDeclInt .i32 x := by
    simp only [fromTwosComp, maskDeclInt, Nat.mod_eq_of_lt hux]
    simp only [toTwosComp, declLeafByteSize]
    have hpow : (((2 ^ (8 * 4) : Nat) : Int)) = (2 ^ 32 : Int) := rfl
    simp only [hpow]
  rw [heq_mask, hx]

/-- **Theorem (`evalIntBinOp_xor_self_inverse_sat32`)**:
    Two's-complement `^` on `sat32` is strictly self-inverse for ALL in-range signed 32-bit
    saturating integers (including negatives like `-5`), NEVER corrupting negatives to `+MAX_INT`! -/
theorem evalIntBinOp_xor_self_inverse_sat32 (x y : Int) (hx : clampForSat .sat32 x = x) :
    evalIntBinOp .bitXor .sat32 (evalIntBinOp .bitXor .sat32 x y) y = x := by
  have hrange : -(2 ^ 31 : Int) ≤ x ∧ x ≤ (2 ^ 31 : Int) - 1 := by
    simp only [clampForSat] at hx; omega
  have hmask : maskDeclInt .i32 x = x := by
    simp only [maskDeclInt]
    by_cases hneg : x < 0
    · have hsum : (0 : Int) ≤ x + (2 ^ 32 : Int) ∧ x + (2 ^ 32 : Int) < (2 ^ 32 : Int) := by omega
      have heq : x.emod (2 ^ 32 : Int) = x + (2 ^ 32 : Int) := by
        have h1 : x.emod (2 ^ 32 : Int) = ((x + (2 ^ 32 : Int)) + (2 ^ 32 : Int) * (-1)).emod (2 ^ 32 : Int) :=
          congrArg (fun (z : Int) => z.emod (2 ^ 32 : Int)) (by omega)
        rw [h1]
        change ((x + (2 ^ 32 : Int)) + (2 ^ 32 : Int) * (-1)) % (2 ^ 32 : Int) = x + (2 ^ 32 : Int)
        rw [Int.add_mul_emod_self_left]
        exact Int.emod_eq_of_lt hsum.1 hsum.2
      rw [heq]; split <;> omega
    · have heq : x.emod (2 ^ 32 : Int) = x := Int.emod_eq_of_lt (by omega) (by omega)
      rw [heq]; split <;> omega
  have hsame : evalIntBinOp .bitXor .sat32 (evalIntBinOp .bitXor .sat32 x y) y =
      evalIntBinOp .bitXor .i32 (evalIntBinOp .bitXor .i32 x y) y := rfl
  rw [hsame]
  exact evalIntBinOp_xor_self_inverse_i32 x y hmask

/-- Apply a binary operator on two `DeclVal`s (handling scalars, componentwise `vec3`, `fiber8`,
    `leech24`, `bool`, and `q15`). -/
def evalBinOp (op : DeclBinOp) (ty : DeclTy) (a b : DeclVal) : DeclVal :=
  match op with
  | .eq  => .boolV (a == b)
  | .ne  => .boolV (a != b)
  | .lt  => .boolV (a.asInt < b.asInt)
  | .le  => .boolV (a.asInt ≤ b.asInt)
  | .gt  => .boolV (a.asInt > b.asInt)
  | .ge  => .boolV (a.asInt ≥ b.asInt)
  | .and => .boolV (a.asBool && b.asBool)
  | .or  => .boolV (a.asBool || b.asBool)
  | _ =>
      match a, b with
      | .vec3V x1 y1 z1, .vec3V x2 y2 z2 =>
          let inner := match ty with | .vec3 t => t | _ => .i32
          .vec3V (evalIntBinOp op inner x1 x2) (evalIntBinOp op inner y1 y2) (evalIntBinOp op inner z1 z2)
      | .vec3V x1 y1 z1, .intV s =>
          let inner := match ty with | .vec3 t => t | _ => .i32
          .vec3V (evalIntBinOp op inner x1 s) (evalIntBinOp op inner y1 s) (evalIntBinOp op inner z1 s)
      | .fiber8V l1, .fiber8V l2 =>
          let inner := match ty with | .fiber8 t => t | _ => .i16
          .fiber8V (List.zipWith (evalIntBinOp op inner) l1 l2)
      | .fiber8V l1, .intV s =>
          let inner := match ty with | .fiber8 t => t | _ => .i16
          .fiber8V (l1.map fun lane => evalIntBinOp op inner lane s)
      | .leech24V l1, .leech24V l2 =>
          .leech24V (List.zipWith (evalIntBinOp op .i16) l1 l2)
      | .leech24V l1, .intV s =>
          .leech24V (l1.map fun lane => evalIntBinOp op .i16 lane s)
      | .hv4kV w1, .hv4kV w2 =>
          match op with
          | .bitXor => .hv4kV (hv4kXorBind w1 w2)
          | .bitAnd => .hv4kV (List.zipWith (· &&& ·) w1 w2)
          | .bitOr  => .hv4kV (List.zipWith (· ||| ·) w1 w2)
          | _ => .hv4kV w1
      | _, _ => .intV (evalIntBinOp op ty a.asInt b.asInt)

/-- Apply a bijective `ShearOp` (`+=` or `^=`). -/
def evalShearOp (op : ShearOp) (ty : DeclTy) (a b : DeclVal) : DeclVal :=
  match op with
  | .addEq => evalBinOp .add ty a b
  | .xorEq => evalBinOp .bitXor ty a b

/-- Apply a SOAC operator (`+`, `^`, `&`, `|`, `min`, `max`). -/
def evalSoacOp (op : SoacOp) (ty : DeclTy) (a b : DeclVal) : DeclVal :=
  match op with
  | .add => evalBinOp .add ty a b
  | .sub => evalBinOp .sub ty a b
  | .xor => evalBinOp .bitXor ty a b
  | .bitAnd => evalBinOp .bitAnd ty a b
  | .bitOr => evalBinOp .bitOr ty a b
  | .min =>
      match a, b with
      | .vec3V x1 y1 z1, .vec3V x2 y2 z2 => .vec3V (min x1 x2) (min y1 y2) (min z1 z2)
      | _, _ => .intV (min a.asInt b.asInt)
  | .max =>
      match a, b with
      | .vec3V x1 y1 z1, .vec3V x2 y2 z2 => .vec3V (max x1 x2) (max y1 y2) (max z1 z2)
      | _, _ => .intV (max a.asInt b.asInt)

/-- Compute flat index into a 2D product domain `A × B`: `i1 * card(B) + i2`. -/
def flatProdIdx (env : ElabEnv) (d2 : String) (i1 i2 : Nat) : Nat :=
  let c2 := (domainCardOf env d2).getD 1
  i1 * c2 + i2

def selectArm (ctx : EvalCtx) (vs : DeclVal) (ai : Nat) : List (DeclPat × TypedExpr) → Option (EvalCtx × TypedExpr)
  | [] => none
  | (pat, body) :: rest =>
      let armBase := ctx.childHold ("arm" ++ toString ai)
      match pat with
      | .wild => some (armBase, body)
      | .lit n => if vs.asInt == (n : Int) then some (armBase, body) else selectArm ctx vs (ai + 1) rest
      | .boolLit b => if vs.asBool == b then some (armBase, body) else selectArm ctx vs (ai + 1) rest
      | .variant vnm bind? =>
          match vs with
          | .enumV tag pay? =>
              let matchesTag : Bool := match ctx.prog.env.findVariant vnm with
                | some (enm, _) =>
                    match lookupTypeDeclSoa ctx.types enm with
                    | some (.enumT evs) => evs.findIdx (fun p => p.1 == vnm) == tag
                    | _ => false
                | none => false
              if matchesTag then
                let ctx2 := match bind?, pay? with
                  | some b, some pv => armBase.pushLocal b pv
                  | _, _ => armBase
                some (ctx2, body)
              else selectArm ctx vs (ai + 1) rest
          | _ => selectArm ctx vs (ai + 1) rest

/-- Clamp an integer to `[0, 255]` as a `UInt8`. -/
def clampU8 (z : Int) : UInt8 :=
  if z ≤ 0 then 0
  else if z ≥ 255 then 255
  else UInt8.ofNat z.toNat

/-- A single integer camera ray. The screen height and row also fix the
    background gradient. No floating-point normalization or hardware texture. -/
def shadeRayExactRGB (sdf : Int → Int → Int → Int) (ox oy oz dx dy dz : Int)
    (h pyIdx : Nat) : UInt8 × UInt8 × UInt8 :=
  let dLen := max 1 (norm3D dx dy dz : Int)
  let ndx := (dx * 256) / dLen
  let ndy := (dy * 256) / dLen
  let ndz := (dz * 256) / dLen
  let hitT := sdfRaymarch3D sdf ox oy oz ndx ndy ndz 32
  if hitT < 0 then
    let r := clampU8 (24 + (pyIdx * 32) / max 1 h)
    let g := clampU8 (36 + (pyIdx * 48) / max 1 h)
    let b := clampU8 (64 + (pyIdx * 96) / max 1 h)
    (r, g, b)
  else
    let hx := ox + (ndx * hitT) / 256
    let hy := oy + (ndy * hitT) / 256
    let hz := oz + (ndz * hitT) / 256
    let eps : Int := 4
    let nx := sdf (hx + eps) hy hz - sdf (hx - eps) hy hz
    let ny := sdf hx (hy + eps) hz - sdf hx (hy - eps) hz
    let nz := sdf hx hy (hz + eps) - sdf hx hy (hz - eps)
    let nLen := max 1 (norm3D nx ny nz : Int)
    let lambert := max 0 (((nx * 148 + ny * 180 + nz * (-108)) / nLen) / 2)
    let amb : Int := 42
    let fog := min 120 (hitT / 32)
    let r := clampU8 (amb + lambert - fog / 2)
    let g := clampU8 (amb + (lambert * 5) / 4 - fog / 3)
    let b := clampU8 (amb + 24 + (lambert * 3) / 4 - fog / 4)
    (r, g, b)

/-- Single-pixel pure-integer SDF raymarch + Lambert shader returning exact `(R, G, B)` bytes. -/
def shadePixelExactRGB (sdf : Int → Int → Int → Int) (pose : Pga16Motor)
    (ox oy oz : Int) (w h pxIdx pyIdx : Nat) : UInt8 × UInt8 × UInt8 :=
  let (dx, dy, dz) := pose.rotateDir (Film.horizontal w pxIdx) (Film.vertical h pyIdx) 256
  shadeRayExactRGB sdf ox oy oz dx dy dz h pyIdx

/-- One horizontal octet. Wide view uses a 16² raster. Foveal view
    uses the central 64² pixels of a 128² frustum. The ordinal enumerates
    each row from left to right with wrap, beginning at the optical axis.
    Gaze is a Q8.8 offset in the projection plane, with +y pointing up. -/
def sensorLuma8 (sdf : Int → Int → Int → Int) (ox oy oz yaw pitch spacing block : Int) : List Int :=
  let tile := Film.tile spacing block
  (List.range 8).map fun j =>
    let (dx,dy,dz) := tile.direction yaw pitch j
    let (r,g,b) := shadeRayExactRGB sdf ox oy oz dx dy dz tile.extent tile.y
    ((r.toNat + 2 * g.toNat + b.toNat) / 4 : Int)

/-- Intrinsics have no memory access after argument evaluation. Returning
    none delegates a user-defined step, shape or enum constructor. -/
def evalIntrinsic (p : TypedDeclProg) (ty : DeclTy) (fn : String) (args : List TypedExpr)
    (vals : List DeclVal) : Option DeclVal :=
  if fn == "min" then
    match vals with | [a, b] => some (evalSoacOp .min ty a b) | _ => some (.intV 0)
  else if fn == "max" then
    match vals with | [a, b] => some (evalSoacOp .max ty a b) | _ => some (.intV 0)
  else if fn == "abs" then
    match vals with | [a] => some (.intV (maskDeclInt ty (a.asInt.natAbs : Int))) | _ => some (.intV 0)
  else if fn == "isqrt" then
    match vals with
    | [a] =>
        let n := if a.asInt ≤ 0 then 0 else a.asInt.toNat
        some (.intV (maskDeclInt ty (Int.ofNat (isqrt n))))
    | _ => some (.intV 0)
  else if fn == "$index_at" then
    match vals with | [_, x, hi] => some (.intV (max 0 (min hi.asInt x.asInt))) | _ => some (.intV 0)
  else if fn == "clamp" then
    match vals with | [x, lo, hi] => some (.intV (max lo.asInt (min hi.asInt x.asInt))) | _ => some (.intV 0)
  else if fn == "xor_bind" then
    match vals with | [a, b] => some (.hv4kV (hv4kXorBind a.asHv4k b.asHv4k)) | _ => some (.hv4kV hv4kZero)
  else if fn == "permute" then
    match vals with
    | [a, k] => some (.hv4kV (hv4kPermute a.asHv4k (k.asInt.emod 4096).toNat))
    | _ => some (.hv4kV hv4kZero)
  else if fn == "bundle_maj" then
    match vals with | [a, b, c] => some (.hv4kV (hv4kBundleMaj a.asHv4k b.asHv4k c.asHv4k)) | _ => some (.hv4kV hv4kZero)
  else if fn == "popcnt" then
    match vals, args.map TypedExpr.ty with
    | [.hv4kV ws], _ => some (.intV (hv4kPopcnt ws : Int))
    | [a], [ty] =>
        let bits := 8 * declLeafByteSize ty
        some (.intV (popcntNat bits (toTwosComp ty a.asInt) : Int))
    | [a], _ => some (.intV (popcntNat 32 (toTwosComp .u32 a.asInt) : Int))
    | _, _ => some (.intV 0)
  else if fn == "hamming" then
    match vals with | [a, b] => some (.intV (hv4kHamming a.asHv4k b.asHv4k : Int)) | _ => some (.intV 0)
  else if fn == "to_fix16" then
    match vals with | [a] => some (.intV (maskDeclInt .fix16 a.asInt)) | _ => some (.intV 0)
  else if fn == "to_i32" then
    match vals with | [a] => some (.intV (maskDeclInt .i32 a.asInt)) | _ => some (.intV 0)
  else if fn == "to_u32" then
    match vals with | [a] => some (.intV (maskDeclInt .u32 a.asInt)) | _ => some (.intV 0)
  else if fn == "q15_raw" then
    match vals with | [.intV n] => some (.intV (clampForSat .q15 n)) | _ => none
  else if fn == "phasor_re" || fn == "phasor_im" then
    match vals with
    | [.intV a, .intV b, .intV c, .intV d] =>
      let (x,y) := q15ComplexMul a b c d
      some (.intV (if fn == "phasor_re" then x else y))
    | _ => none
  else if fn == "lo16" then
    match vals with | [a] => some (.intV (maskDeclInt .i16 a.asInt)) | _ => none
  else if fn == "pack24" then
    some (.leech24V (vals.map fun a => maskDeclInt .i16 a.asInt))
  else if fn == "sdf_luma8" then
    match args, vals with
    | .var _ _ _ _ name :: _, [_, origin, lens, block] =>
      let (x,y,z) := origin.asVec3
      let (u,v,d) := lens.asVec3
      match shapeNamed p name with
      | some sh => some (.fiber8V (sensorLuma8 (evalShapeDecl3D sh) x y z u v d block.asInt))
      | none => none
    | _, _ => none
  else if fn == "ht8_get" || fn == "ht8_status" then
    match vals with
    | [.htable8V ws, .intV k] =>
      let key := HTable8.bits k
      if fn == "ht8_status" then some (.intV (HTable8.status ws key))
      else some (.intV (fromTwosComp .i32 (HTable8.lookup ws key).toNat))
    | _ => none
  else if fn == "ht8_put" then
    match vals with
    | [.htable8V ws, .intV k, .intV value] =>
      some (.htable8V (HTable8.put ws (HTable8.bits k) (HTable8.bits value)))
    | _ => none
  else if fn == "pack8_i32" then
    if vals.length == 8 then some (.fiber8V (vals.map DeclVal.asInt)) else none
  else if fn == "topk8" then
    match vals with
    | [.fiber8V xs, .intV k] =>
      if xs.length == 8 && 1 ≤ k && k ≤ 8 then some (.fiber8V (WrelaIR.ranked8 k.toNat xs))
      else none
    | _ => none
  else if fn == "fwht8" then
    if vals.length == 8 then some (.fiber8V ((WrelaIR.fwht8 (vals.map DeclVal.asInt)).map (maskDeclInt .i32)))
    else none
  else if fn == "walsh8" then
    match vals with
    | [.fiber8V xs] => some (.fiber8V ((WrelaIR.fwht8 xs).map (maskDeclInt .i16)))
    | _ => none
  else if fn == "lane8" || fn == "lane8_i32" then
    match vals with
    | [.fiber8V xs, i] => some (.intV (xs[i.asInt.toNat]?.getD 0))
    | _ => none
  else if fn == "lane24" then
    match vals with
    | [.leech24V xs, i] => some (.intV (xs[i.asInt.toNat]?.getD 0))
    | _ => none
  else none

def evalShapeOrVariant (ctx : EvalCtx) (ty : DeclTy) (fn : String) (vals : List DeclVal) : DeclVal :=
  match shapeNamed ctx.prog fn with
  | some sd =>
      let (px, py, pz) := match vals with | [v] => v.asVec3 | _ => (0, 0, 0)
      let d := evalShapeDecl3D sd px py pz
      (.intV (maskDeclInt ty d))
  | none =>
      match ctx.prog.env.findVariant fn with
      | some (enm, pty?) =>
          match lookupTypeDeclSoa ctx.types enm with
          | some (.enumT vs) =>
              let tag := vs.findIdx (fun p => p.1 == fn)
              let pay := match pty? with | some _ => vals.head? | none => none
              (.enumV tag pay)
          | _ => (defaultDeclVal 8 ctx.types ty)
      | _ => (defaultDeclVal 8 ctx.types ty)

abbrev ExprEvaluator := EvalCtx → Mem → TypedExpr → DeclVal × Mem

def evalArgs (ev : ExprEvaluator) (ctx : EvalCtx) (m : Mem) (args : List TypedExpr) :
    List DeclVal × Mem × Nat :=
  args.foldl (fun (acc, cm, ai) ae =>
    let (av, cm') := ev (ctx.childHold ("arg" ++ toString ai)) cm ae
    (av :: acc, cm', ai + 1)) ([], m, 0)

def evalOrdinaryCall (ev : ExprEvaluator) (ctx : EvalCtx) (m : Mem)
    (ty : DeclTy) (fn : String) (args : List TypedExpr) : DeclVal × Mem :=
  let (revArgs, mA, _) := evalArgs ev ctx m args
  let vals := revArgs.reverse
  match evalIntrinsic ctx.prog ty fn args vals with
  | some val => (val, mA)
  | none =>
    match ctx.prog.steps.find? (fun st => st.name == fn) with
    | some st =>
        let stepLocals := List.zip (st.params.map Prod.fst) vals
        ev { ctx with locals := stepLocals } mA st.body
    | none => (evalShapeOrVariant ctx ty fn vals, mA)

/-- Index one lane of an explicit held comprehension. Its structural
    owner is arg0/b, including the enclosing loop's flattened offset.
    Sampling has no effect on refresh: all source lanes still refresh
    in source order even in an unselected branch. -/
def heldElement (ctx : EvalCtx) (m : Mem) (ty : DeclTy) (dom : String) (i : Int) : DeclVal :=
  let card := (domainCardOf ctx.prog.env dom).getD 0
  if 0 ≤ i ∧ i.natAbs < card then
    match ctx.lay.findHoldSlotByKey ((ctx.childHold "arg0").childHold "b").holdPath with
    | some slot =>
      let offset := (ctx.loopFlatIdx * card + i.natAbs) % max 1 slot.card
      readSoaVal 16 ctx.types ctx.lay m slot.colPrefix ty offset
    | none => defaultDeclVal 16 ctx.types ty
  else defaultDeclVal 16 ctx.types ty

def evalCall (ev : ExprEvaluator) (ctx : EvalCtx) (m : Mem)
    (ty : DeclTy) (fn : String) (args : List TypedExpr) : DeclVal × Mem :=
  let curMem := if ctx.inPrev then ctx.mPrev else m
  if fn == "sheaf_h1" then
    match args with
    | [sliceE, .var _ _ _ _ edgeDom] =>
        let (elems, active?, m1) := match sliceE with
          | .sliceAll _ sty _ _ ent dom fld =>
              match ctx.lay.pools.find? (fun pd => pd.poolName == dom) with
              | some pd =>
                  let pfx := "entity." ++ ent ++ "." ++ fld
                  let rawVals := (List.range pd.maxCap).map fun i =>
                    readSoaVal 16 ctx.types ctx.lay curMem pfx sty i
                  let actArr := ((List.range pd.maxCap).map fun i =>
                    readBitset ctx.lay curMem pd.activeMaskCol i).toArray
                  (rawVals, some actArr, m)
              | none =>
                  let (vs, m1) := ev (ctx.childHold "arg0") m sliceE
                  let xs := match vs with | .arrayV ys => ys | y => [y]
                  (xs, none, m1)
          | .forExpr _ _ _ _ v dom bE | .soacMap _ _ _ _ v dom bE =>
              match ctx.lay.pools.find? (fun pd => pd.poolName == dom) with
              | some pd =>
                  let c := max 1 pd.maxCap
                  let bCtx := (ctx.childHold "arg0").childHold "b"
                  let actList := (List.range pd.maxCap).map fun i =>
                    readBitset ctx.lay curMem pd.activeMaskCol i
                  let (revVals, mFinal) := (List.range pd.maxCap).foldl (fun (acc, cm) idx =>
                    if readBitset ctx.lay curMem pd.activeMaskCol idx then
                      let ctx' := { bCtx.pushLocal v (.intV (Int.ofNat idx)) with
                                    loopFlatIdx := ctx.loopFlatIdx * c + idx }
                      let (bv, cm') := ev ctx' cm bE
                      (bv :: acc, cm')
                    else
                      (defaultDeclVal 8 ctx.types bE.ty :: acc, cm)) ([], m)
                  (revVals.reverse, some actList.toArray, mFinal)
              | none =>
                  let (vs, m1) := ev (ctx.childHold "arg0") m sliceE
                  let xs := match vs with | .arrayV ys => ys | y => [y]
                  (xs, none, m1)
          | _ =>
              let (vs, m1) := ev (ctx.childHold "arg0") m sliceE
              let xs := match vs with | .arrayV ys => ys | y => [y]
              (xs, none, m1)
        let energy := match topologyOfDom ctx.prog.env edgeDom with
          | some topo => computeSheafH1 elems topo active?
          | none => 0
        (.intV (maskDeclInt ty energy), m1)
    | _ => (.intV 0, m)
  else if fn == "ht_get" then
    match args with
    | [.var _ _ _ _ tNm, keyE] =>
        let (vk, m1) := ev (ctx.childHold "arg1") m keyE
        let res := match ctx.lay.htables.find? (fun hd => hd.tableName == tNm) with
          | some hd => htableGet ctx.types ctx.lay (if ctx.inPrev then ctx.mPrev else m1) hd vk
          | none => defaultDeclVal 8 ctx.types ty
        (res, m1)
    | _ => (defaultDeclVal 8 ctx.types ty, m)
  else if fn == "ht_put" then
    match args with
    | [.var _ _ _ _ tNm, keyE, valE] =>
        let (vk, m1) := ev (ctx.childHold "arg1") m keyE
        let (vv, m2) := ev (ctx.childHold "arg2") m1 valE
        match ctx.lay.htables.find? (fun hd => hd.tableName == tNm) with
        | some hd =>
            let (ok, m3) := htablePut ctx.types ctx.lay m2 hd vk vv
            (.boolV ok, m3)
        | none => (.boolV false, m2)
    | _ => (.boolV false, m)
  else if fn == "sdf_raymarch" then
    match args with
    | [.var _ _ _ _ sNm, origE, dirE, stepsE] =>
        let (vo, m1) := ev (ctx.childHold "arg1") m origE
        let (vd, m2) := ev (ctx.childHold "arg2") m1 dirE
        let (vs, m3) := ev (ctx.childHold "arg3") m2 stepsE
        let (ox, oy, oz) := vo.asVec3
        let (dx, dy, dz) := vd.asVec3
        let maxS := vs.asInt.natAbs
        let dist := match shapeNamed ctx.prog sNm with
          | some sd =>
              sdfRaymarch3D (fun x y z => evalShapeDecl3D sd x y z)
                ox oy oz dx dy dz maxS
          | none => -1
        (.intV (maskDeclInt ty dist), m3)
    | _ => (.intV (-1), m)
  else if fn == "$held_at" then
    match args with
    | [.forExpr _ _ _ _ _ dom (.unop _ _ _ _ .hold _), ix] =>
        let (i, m1) := ev (ctx.childHold "arg1") m ix
        (heldElement ctx m1 ty dom i.asInt, m1)
    | _ => (defaultDeclVal 16 ctx.types ty, m)
  else
    evalOrdinaryCall ev ctx m ty fn args

-- A stable accumulator is insufficient for effectful expressions.
-- Test all six segments, and only after an integer value has repeated.
private def sameIntegerState (limit : Nat) (x y : DeclVal × Mem) : Bool :=
  match x.1, y.1 with
  | .intV a, .intV b => limit ≥ 32 && a == b && decide (x.2 = y.2)
  | _, _ => false

private theorem sameIntegerState_sound (limit : Nat) (x y : DeclVal × Mem)
    (h : sameIntegerState limit x y = true) : x = y := by
  unfold sameIntegerState at h
  split at h
  · simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
    exact Prod.ext (by simp_all) h.2
  · contradiction

/-- An imported index word can denote an address in the next column.
    Check the value regardless of how it arrived (local, field, call or
    channel). Composite fields have component columns and use the domain
    extent. Raw SoA and Wasm address lemmas retain their byte semantics. -/
def readIndexed (types : List TypeDecl) (env : ElabEnv) (lay : SoaLayout) (m : Mem)
    (name dom : String) (ty : DeclTy) (index : Int) : DeclVal :=
  let card := match lay.findCol name with
    | some c => c.card
    | none => (domainCardOf env dom).getD 0
  if 0 ≤ index ∧ index.natAbs < card then
    readSoaVal 16 types lay m name ty index.natAbs
  else defaultDeclVal 16 types ty

/-- Both components must be in range before flattening. Otherwise the
    first unused y address can name the first element of the next row. -/
def readIndexedPair (types : List TypeDecl) (env : ElabEnv) (lay : SoaLayout) (m : Mem)
    (name d1 d2 : String) (ty : DeclTy) (i j : Int) : DeclVal :=
  if 0 ≤ i ∧ i.natAbs < (domainCardOf env d1).getD 0 ∧
      0 ≤ j ∧ j.natAbs < (domainCardOf env d2).getD 0 then
    readSoaVal 16 types lay m name ty (flatProdIdx env d2 i.natAbs j.natAbs)
  else defaultDeclVal 16 types ty

/-- Bounded fuel-based evaluator for `TypedExpr` (returns `(val, updatedMem)`).
    `hold(e)` reads from its statically-allocated span-keyed shadow slot at index
    `ctx.loopFlatIdx % slot.card` (zero aliasing across branches, skipped clocks, or loops!). -/
def evalTypedExpr (fuel : Nat) (ctx : EvalCtx) (m : Mem) (e : TypedExpr) : DeclVal × Mem :=
  match fuel with
  | 0 => (defaultDeclVal 8 ctx.types e.ty, m)
  | fuel' + 1 =>
      let curMem := if ctx.inPrev then ctx.mPrev else m
      match e with
      | .lit _ ty _ _ n => (.intV (maskDeclInt ty (n : Int)), m)
      | .boolLit _ _ _ b => (.boolV b, m)
      | .strLit _ _ _ _ => (.intV 0, m)
      | .var _ _ _ _ x =>
          match ctx.findLocal x with
          | some v => (v, m)
          | none =>
              match ctx.prog.env.findVariant x with
              | some (enm, none) =>
                  match lookupTypeDeclSoa ctx.types enm with
                  | some (.enumT vs) =>
                      let tag := vs.findIdx (fun p => p.1 == x)
                      (.enumV tag none, m)
                  | _ => (.intV 0, m)
              | _ => (.intV 0, m)
      | .vec3Lit _ et _ _ ex ey ez =>
          let (vx, m1) := evalTypedExpr fuel' (ctx.childHold "x") m ex
          let (vy, m2) := evalTypedExpr fuel' (ctx.childHold "y") m1 ey
          let (vz, m3) := evalTypedExpr fuel' (ctx.childHold "z") m2 ez
          (.vec3V (maskDeclInt et vx.asInt) (maskDeclInt et vy.asInt) (maskDeclInt et vz.asInt), m3)
      | .binop _ ty _ _ op a b =>
          let (va, m1) := evalTypedExpr fuel' (ctx.childHold "l") m a
          let (vb, m2) := evalTypedExpr fuel' (ctx.childHold "r") m1 b
          (evalBinOp op ty va vb, m2)
      | .unop _ ty _ _ op a =>
          match op with
          | .prev =>
              let (va, _) := evalTypedExpr fuel' { ctx.childHold "a" with inPrev := true } m a
              (va, m)
          | .hold =>
              match ctx.lay.findHoldSlotByKey ctx.holdPath with
              | some slot =>
                  let idx := ctx.loopFlatIdx % max 1 slot.card
                  (readSoaVal 16 ctx.types ctx.lay m slot.colPrefix ty idx, m)
              | none =>
                  let (va, _) := evalTypedExpr fuel' (ctx.childHold "a") m a
                  (va, m)
          | .neg =>
              match a with
              | .lit _ _ _ _ n =>
                  (.intV (maskDeclInt ty (-(n : Int))), m)
              | _ =>
                  let (va, m1) := evalTypedExpr fuel' (ctx.childHold "a") m a
                  let res := match va with
                    | .vec3V x y z =>
                        let inner := match ty with | .vec3 t => t | _ => .i32
                        .vec3V (maskDeclInt inner (-x)) (maskDeclInt inner (-y)) (maskDeclInt inner (-z))
                    | .fiber8V ls =>
                        let inner := match ty with | .fiber8 t => t | _ => .i16
                        .fiber8V (ls.map fun z => maskDeclInt inner (-z))
                    | .leech24V ls => .leech24V (ls.map fun z => maskDeclInt .i16 (-z))
                    | _ => .intV (maskDeclInt ty (-va.asInt))
                  (res, m1)
          | .not =>
              let (va, m1) := evalTypedExpr fuel' (ctx.childHold "a") m a
              (.boolV (!va.asBool), m1)
          | .bitNot =>
              let (va, m1) := evalTypedExpr fuel' (ctx.childHold "a") m a
              let notInt (t : DeclTy) (z : Int) : Int :=
                let maskAll := 2 ^ (8 * declLeafByteSize t) - 1
                fromTwosComp t (toTwosComp t z ^^^ maskAll)
              let res := match va with
                | .fiber8V ls =>
                    let inner := match ty with | .fiber8 t => t | _ => .i16
                    .fiber8V (ls.map (notInt inner))
                | .leech24V ls => .leech24V (ls.map (notInt .i16))
                | .hv4kV ws => .hv4kV (ws.map fun w => w ^^^ 0xFFFFFFFF)
                | _ => .intV (notInt ty va.asInt)
              (res, m1)
      | .indexGet _ ty _ _ base dom idxE =>
          let (vi, m1) := evalTypedExpr fuel' (ctx.childHold "i") m idxE
          let v := readIndexed ctx.types ctx.prog.env ctx.lay
            (if ctx.inPrev then ctx.mPrev else m1) ("field." ++ base) dom ty vi.asInt
          (v, m1)
      | .indexGet2 _ ty _ _ base d1 d2 i1E i2E =>
          let (v1, m1) := evalTypedExpr fuel' (ctx.childHold "i1") m i1E
          let (v2, m2) := evalTypedExpr fuel' (ctx.childHold "i2") m1 i2E
          let v := readIndexedPair ctx.types ctx.prog.env ctx.lay
            (if ctx.inPrev then ctx.mPrev else m2) ("field." ++ base) d1 d2 ty v1.asInt v2.asInt
          (v, m2)
      | .entityField _ ty _ _ ent dom idxE fld =>
          let (vi, m1) := evalTypedExpr fuel' (ctx.childHold "i") m idxE
          let v := readIndexed ctx.types ctx.prog.env ctx.lay (if ctx.inPrev then ctx.mPrev else m1)
            ("entity." ++ ent ++ "." ++ fld) dom ty vi.asInt
          (v, m1)
      | .entityField2 _ ty _ _ ent d1 d2 i1E i2E fld =>
          let (v1, m1) := evalTypedExpr fuel' (ctx.childHold "i1") m i1E
          let (v2, m2) := evalTypedExpr fuel' (ctx.childHold "i2") m1 i2E
          let v := readIndexedPair ctx.types ctx.prog.env ctx.lay (if ctx.inPrev then ctx.mPrev else m2)
            ("entity." ++ ent ++ "." ++ fld) d1 d2 ty v1.asInt v2.asInt
          (v, m2)
      | .fieldGet _ ty _ _ base fld =>
          let (vb, m1) := evalTypedExpr fuel' (ctx.childHold "i") m base
          let res := match vb with
            | .vec3V x y z =>
                if fld == "x" then .intV x
                else if fld == "y" then .intV y
                else if fld == "z" then .intV z
                else .intV 0
            | .recordV fs =>
                (fs.find? (fun p => p.1 == fld)).map (·.2) |>.getD (defaultDeclVal 8 ctx.types ty)
            | _ => defaultDeclVal 8 ctx.types ty
          (res, m1)
      | .sliceAll _ ty _ _ ent dom fld =>
          let idxs := match ctx.lay.pools.find? (fun pd => pd.poolName == dom) with
            | some pd => poolActiveIndices ctx.lay curMem pd
            | none => List.range ((domainCardOf ctx.prog.env dom).getD 0)
          let pfx := "entity." ++ ent ++ "." ++ fld
          let elems := idxs.map fun i => readSoaVal 16 ctx.types ctx.lay curMem pfx ty i
          (.arrayV elems, m)
      | .letE _ _ _ _ x vE bE =>
          let (vv, m1) := evalTypedExpr fuel' (ctx.childHold "v") m vE
          evalTypedExpr fuel' ((ctx.childHold "b").pushLocal x vv) m1 bE
      | .ifE _ _ _ _ cE tE eE =>
          let (vc, m1) := evalTypedExpr fuel' (ctx.childHold "c") m cE
          if vc.asBool then evalTypedExpr fuel' (ctx.childHold "t") m1 tE
          else evalTypedExpr fuel' (ctx.childHold "e") m1 eE
      | .matchE _ ty _ _ sE arms =>
          let (vs, m1) := evalTypedExpr fuel' (ctx.childHold "s") m sE
          match selectArm ctx vs 0 arms with
          | some (ctxArm, bodyArm) => evalTypedExpr fuel' ctxArm m1 bodyArm
          | none => (defaultDeclVal 8 ctx.types ty, m1)
      | .repeatE _ _ _ _ maxK acc iE bE =>
          let (vi, m1) := evalTypedExpr fuel' (ctx.childHold "i") m iE
          let bCtx := ctx.childHold "b"
          iterateStable maxK (sameIntegerState maxK) (sameIntegerState_sound maxK) (fun (av, cm) =>
            evalTypedExpr fuel' (bCtx.pushLocal acc av) cm bE) (vi, m1)
      | .foldE _ _ _ _ v dom acc iE bE =>
          let (vi, m1) := evalTypedExpr fuel' (ctx.childHold "i") m iE
          let bCtx := ctx.childHold "b"
          let c := max 1 ((domainCardOf ctx.prog.env dom).getD 1)
          let idxs := match ctx.lay.pools.find? (fun pd => pd.poolName == dom) with
            | some pd => poolActiveIndices ctx.lay m1 pd
            | none => List.range ((domainCardOf ctx.prog.env dom).getD 0)
          idxs.foldl (fun (av, cm) (idx : Nat) =>
            let ctx' := { (bCtx.pushLocal v (.intV (Int.ofNat idx))).pushLocal acc av with
                          loopFlatIdx := ctx.loopFlatIdx * c + idx }
            evalTypedExpr fuel' ctx' cm bE) (vi, m1)
      | .forExpr _ _ _ _ v dom bE | .soacMap _ _ _ _ v dom bE =>
          let bCtx := ctx.childHold "b"
          let c := max 1 ((domainCardOf ctx.prog.env dom).getD 1)
          let idxs := match ctx.lay.pools.find? (fun pd => pd.poolName == dom) with
            | some pd => poolActiveIndices ctx.lay m pd
            | none => List.range ((domainCardOf ctx.prog.env dom).getD 0)
          let (revVals, mFinal) := idxs.foldl (fun (acc, cm) (idx : Nat) =>
            let ctx' := { bCtx.pushLocal v (.intV (Int.ofNat idx)) with
                          loopFlatIdx := ctx.loopFlatIdx * c + idx }
            let (bv, cm') := evalTypedExpr fuel' ctx' cm bE
            (bv :: acc, cm')) ([], m)
          (.arrayV revVals.reverse, mFinal)
      | .soacReduce _ ty _ _ op iE sE =>
          let (vi, m1) := evalTypedExpr fuel' (ctx.childHold "i") m iE
          let (vs, m2) := evalTypedExpr fuel' (ctx.childHold "s") m1 sE
          let elems := match vs with | .arrayV xs => xs | x => [x]
          let res := elems.foldl (fun acc x => evalSoacOp op ty acc x) vi
          (res, m2)
      | .soacScan _ ty _ _ op iE sE =>
          let (vi, m1) := evalTypedExpr fuel' (ctx.childHold "i") m iE
          let (vs, m2) := evalTypedExpr fuel' (ctx.childHold "s") m1 sE
          let elems := match vs with | .arrayV xs => xs | x => [x]
          let (_, revOut) := elems.foldl (fun (acc, out) x =>
            let nxt := evalSoacOp op ty acc x
            (nxt, nxt :: out)) (vi, [])
          (.arrayV revOut.reverse, m2)
      | .soacScatter _ ty _ _ op dst iE sE =>
          let (vi, m1) := evalTypedExpr fuel' (ctx.childHold "i") m iE
          let (vs, m2) := evalTypedExpr fuel' (ctx.childHold "s") m1 sE
          let idx := vi.asInt.natAbs
          let pfx := "field." ++ dst
          let oldV := readSoaVal 16 ctx.types ctx.lay m2 pfx ty idx
          let newV := evalSoacOp op ty oldV vs
          let m3 := writeSoaVal 16 ctx.types ctx.lay m2 pfx ty idx newV
          (newV, m3)
      | .call _ ty _ _ fn args =>
          evalCall (evalTypedExpr fuel') ctx m ty fn args

/-- Execute a `TypedDynStmt` over `(EvalCtx, Mem)`. -/
def evalTypedStmt (fuel : Nat) (ctx : EvalCtx) (m : Mem) (s : TypedDynStmt) : EvalCtx × Mem :=
  match fuel with
  | 0 => (ctx, m)
  | fuel' + 1 =>
      match s with
      | .letS _ _ _ x rhs =>
          let (v, m1) := evalTypedExpr fuel' (ctx.childHold "rhs") m rhs
          (ctx.pushLocal x v, m1)
      | .store _ _ _ f i ty rhs =>
          let (value, m1) := evalTypedExpr fuel' (ctx.childHold "rhs") m rhs
          let idx := ((ctx.findLocal i).getD (.intV 0)).asInt.natAbs
          (ctx, writeSoaVal 16 ctx.types ctx.lay m1 ("field." ++ f) ty idx value)
      | .shear _ _ _ tgt ty op rhs =>
          let (vr, m1) := evalTypedExpr fuel' (ctx.childHold "rhs") m rhs
          match tgt with
          | .varT v =>
              let old := (ctx.findLocal v).getD (defaultDeclVal 8 ctx.types ty)
              let nw := evalShearOp op ty old vr
              (ctx.pushLocal v nw, m1)
          | .fieldT f i =>
              let idx := ((ctx.findLocal i).getD (.intV 0)).asInt.natAbs
              let pfx := "field." ++ f
              let old := readSoaVal 16 ctx.types ctx.lay m1 pfx ty idx
              let nw := evalShearOp op ty old vr
              (ctx, writeSoaVal 16 ctx.types ctx.lay m1 pfx ty idx nw)
          | .field2T f i j =>
              let idx1 := ((ctx.findLocal i).getD (.intV 0)).asInt.natAbs
              let idx2 := ((ctx.findLocal j).getD (.intV 0)).asInt.natAbs
              let d2 := match ctx.prog.env.findField f with
                | some fi => match ctx.prog.env.findProdDom fi.dom with | some (_, b) => b | none => ""
                | none => ""
              let idx := flatProdIdx ctx.prog.env d2 idx1 idx2
              let pfx := "field." ++ f
              let old := readSoaVal 16 ctx.types ctx.lay m1 pfx ty idx
              let nw := evalShearOp op ty old vr
              (ctx, writeSoaVal 16 ctx.types ctx.lay m1 pfx ty idx nw)
          | .entityT e i fld =>
              let idx := ((ctx.findLocal i).getD (.intV 0)).asInt.natAbs
              let pfx := "entity." ++ e ++ "." ++ fld
              let old := readSoaVal 16 ctx.types ctx.lay m1 pfx ty idx
              let nw := evalShearOp op ty old vr
              (ctx, writeSoaVal 16 ctx.types ctx.lay m1 pfx ty idx nw)
          | .entity2T e i j fld =>
              let idx1 := ((ctx.findLocal i).getD (.intV 0)).asInt.natAbs
              let idx2 := ((ctx.findLocal j).getD (.intV 0)).asInt.natAbs
              let d2 := match ctx.prog.env.findEntity e with
                | some ei => match ctx.prog.env.findProdDom ei.dom with | some (_, b) => b | none => ""
                | none => ""
              let idx := flatProdIdx ctx.prog.env d2 idx1 idx2
              let pfx := "entity." ++ e ++ "." ++ fld
              let old := readSoaVal 16 ctx.types ctx.lay m1 pfx ty idx
              let nw := evalShearOp op ty old vr
              (ctx, writeSoaVal 16 ctx.types ctx.lay m1 pfx ty idx nw)
      | .flux _ _ _ field u v _ fty amt =>
          let (va, m1) := evalTypedExpr fuel' (ctx.childHold "rhs") m amt
          let iu := ((ctx.findLocal u).getD (.intV 0)).asInt.natAbs
          let iv := ((ctx.findLocal v).getD (.intV 0)).asInt.natAbs
          let pfx := "field." ++ field
          let oldU := readSoaVal 16 ctx.types ctx.lay m1 pfx fty iu
          let oldV := readSoaVal 16 ctx.types ctx.lay m1 pfx fty iv
          let newU := evalBinOp .sub fty oldU va
          let newV := evalBinOp .add fty oldV va
          let m2 := writeSoaVal 16 ctx.types ctx.lay m1 pfx fty iu newU
          let m3 := writeSoaVal 16 ctx.types ctx.lay m2 pfx fty iv newV
          (ctx, m3)
      | .forEach _ _ _ var dom body =>
          let c := max 1 ((domainCardOf ctx.prog.env dom).getD 1)
          let idxs := match ctx.lay.pools.find? (fun pd => pd.poolName == dom) with
            | some pd => poolActiveIndices ctx.lay m pd
            | none => List.range ((domainCardOf ctx.prog.env dom).getD 0)
          let mFinal := idxs.foldl (fun cm (idx : Nat) =>
            let bodyCtx := { ctx.pushLocal var (.intV (Int.ofNat idx)) with
                             loopFlatIdx := ctx.loopFlatIdx * c + idx }
            let (_, cm', _) := body.foldl (fun (c0, mm, si) st =>
              let (c1, mm1) := evalTypedStmt fuel' (c0.childHold ("s" ++ toString si)) mm st
              ({ c1 with holdPath := c0.holdPath }, mm1, si + 1)) (bodyCtx, cm, 0)
            cm') m
          (ctx, mFinal)
      | .forEdge _ _ _ u v edgeDom baseDom _ body =>
          let rawEdges := match topologyOfDom ctx.prog.env edgeDom with
            | some topo => edgeList topo.space topo.radius topo.boundary
            | none => []
          let eCard := max 1 rawEdges.length
          let poolOpt := ctx.lay.pools.find? (fun pd => pd.poolName == baseDom)
          let (mFinal, _) := rawEdges.foldl (fun (cm, eIdx) (iu, iv) =>
            let activeOk := match poolOpt with
              | some pd => readBitset ctx.lay cm pd.activeMaskCol iu && readBitset ctx.lay cm pd.activeMaskCol iv
              | none => true
            if activeOk then
              let bodyCtx := { (ctx.pushLocal u (.intV (Int.ofNat iu))).pushLocal v (.intV (Int.ofNat iv)) with
                               loopFlatIdx := ctx.loopFlatIdx * eCard + eIdx }
              let (_, cm', _) := body.foldl (fun (c0, mm, si) st =>
                let (c1, mm1) := evalTypedStmt fuel' (c0.childHold ("s" ++ toString si)) mm st
                ({ c1 with holdPath := c0.holdPath }, mm1, si + 1)) (bodyCtx, cm, 0)
              (cm', eIdx + 1)
            else
              (cm, eIdx + 1)) (m, 0)
          (ctx, mFinal)
      | .pushChan _ _ _ ch val =>
          let (vv, m1) := evalTypedExpr fuel' (ctx.childHold "rhs") m val
          let m2 := match ctx.lay.channels.find? (fun cd => cd.chanName == ch) with
            | some cd => channelPush ctx.types ctx.lay m1 cd vv
            | none => m1
          (ctx, m2)
      | .popChan _ _ _ bind ch _ =>
          match ctx.lay.channels.find? (fun cd => cd.chanName == ch) with
          | some cd =>
              match channelPop ctx.types ctx.lay m cd with
              | some (v, m1) => (ctx.pushLocal bind v, m1)
              | none => (ctx.pushLocal bind (defaultDeclVal 8 ctx.types cd.ty), m)
          | none => (ctx, m)
      | .spawn _ _ _ pl initE =>
          let (_, m0) := evalTypedExpr fuel' (ctx.childHold "rhs") m initE
          let m1 := match ctx.lay.pools.find? (fun pd => pd.poolName == pl) with
            | some pd => match poolSpawn ctx.lay m0 pd with | some (_, m') => m' | none => m0
            | none => m0
          (ctx, m1)
      | .retire _ _ _ pl idxVar =>
          let idx := ((ctx.findLocal idxVar).getD (.intV 0)).asInt.natAbs
          let m2 := match ctx.lay.pools.find? (fun pd => pd.poolName == pl) with
            | some pd => poolRetire ctx.lay m pd idx
            | none => m
          (ctx, m2)

/-! ### Verified `@[csimp]` Streaming Accelerator for Dense `i32` Stencil Edge Flux -/

private def split3LUT64 : Array UInt32 :=
  Array.ofFn (n := 64) fun i => (split3Bits 6 i.1).toUInt32

private def compact3LUT64 : Array UInt32 :=
  Array.ofFn (n := 64) fun i => (compact3Bits 2 i.1).toUInt32

private theorem split3LUT64_get (x : Nat) (hx : x < 64) :
    (split3LUT64.getD x 0).toNat = split3Bits 6 x := by
  have hlt : split3Bits 6 x < 2 ^ 32 := by
    simp only [split3Bits]; omega
  simp only [Array.getD, split3LUT64, Array.size_ofFn, hx, ↓reduceDIte]
  change ((Array.ofFn (n := 64) fun i => (split3Bits 6 i.1).toUInt32)[x]'(by simp [hx])).toNat = split3Bits 6 x
  rw [Array.getElem_ofFn]
  simp only [UInt32.toNat_ofNat', Nat.mod_eq_of_lt hlt]

private theorem compact3LUT64_get (x : Nat) (hx : x < 64) :
    (compact3LUT64.getD x 0).toNat = compact3Bits 2 x := by
  have hlt : compact3Bits 2 x < 2 ^ 32 := by
    simp only [compact3Bits]; omega
  simp only [Array.getD, compact3LUT64, Array.size_ofFn, hx, ↓reduceDIte]
  change ((Array.ofFn (n := 64) fun i => (compact3Bits 2 i.1).toUInt32)[x]'(by simp [hx])).toNat = compact3Bits 2 x
  rw [Array.getElem_ofFn]
  simp only [UInt32.toNat_ofNat', Nat.mod_eq_of_lt hlt]

@[inline] private def morton3dEncode64 (x y z : Nat) : Nat :=
  (split3LUT64.getD x 0).toNat + 2 * (split3LUT64.getD y 0).toNat + 4 * (split3LUT64.getD z 0).toNat

private theorem morton3dEncode64_eq {x y z : Nat} (hx : x < 64) (hy : y < 64) (hz : z < 64) :
    morton3dEncode64 x y z = morton3dEncode 64 x y z := by
  unfold morton3dEncode64 morton3dEncode
  have hlog : log2Floor 64 = 6 := by decide
  rw [hlog, split3LUT64_get x hx, split3LUT64_get y hy, split3LUT64_get z hz]
  rfl

private theorem compact3Bits_6_split (m : Nat) :
    compact3Bits 6 m =
      compact3Bits 2 (m % 64) + 4 * compact3Bits 2 ((m / 64) % 64) + 16 * compact3Bits 2 ((m / 4096) % 64) := by
  simp only [compact3Bits]
  have h1 : ∀ n, (n % 64) % 2 = n % 2 := fun n => by omega
  have h2 : ∀ n, ((n % 64) / 8) % 2 = (n / 8) % 2 := fun n => by omega
  have h3 : ∀ n, ((n / 64) % 64) % 2 = (n / 8 / 8) % 2 := fun n => by omega
  have h4 : ∀ n, (((n / 64) % 64) / 8) % 2 = (n / 8 / 8 / 8) % 2 := fun n => by omega
  have h5 : ∀ n, ((n / 4096) % 64) % 2 = (n / 8 / 8 / 8 / 8) % 2 := fun n => by omega
  have h6 : ∀ n, (((n / 4096) % 64) / 8) % 2 = (n / 8 / 8 / 8 / 8 / 8) % 2 := fun n => by omega
  rw [h1, h2, h3, h4, h5, h6]
  omega

@[inline] private def compact3Fast6 (m : Nat) : Nat :=
  (compact3LUT64.getD (m &&& 63) 0).toNat +
  4 * (compact3LUT64.getD ((m >>> 6) &&& 63) 0).toNat +
  16 * (compact3LUT64.getD ((m >>> 12) &&& 63) 0).toNat

private theorem compact3Fast6_eq (m : Nat) : compact3Fast6 m = compact3Bits 6 m := by
  unfold compact3Fast6
  have ha : ∀ n, n &&& 63 = n % 64 := fun n => by
    have : (63 : Nat) = 2 ^ 6 - 1 := rfl
    rw [this, Nat.and_two_pow_sub_one_eq_mod]
  have hs6 : m >>> 6 = m / 64 := by rw [Nat.shiftRight_eq_div_pow]
  have hs12 : m >>> 12 = m / 4096 := by rw [Nat.shiftRight_eq_div_pow]
  rw [hs6, hs12, ha, ha, ha,
      compact3LUT64_get _ (Nat.mod_lt _ (by decide)),
      compact3LUT64_get _ (Nat.mod_lt _ (by decide)),
      compact3LUT64_get _ (Nat.mod_lt _ (by decide)),
      compact3Bits_6_split]

@[inline] private def morton3dDecode64 (u : Nat) : Nat × Nat × Nat :=
  (compact3Fast6 u, compact3Fast6 (u >>> 1), compact3Fast6 (u >>> 2))

private theorem morton3dDecode64_eq (u : Nat) : morton3dDecode64 u = morton3dDecode 64 u := by
  unfold morton3dDecode64 morton3dDecode morton3dDecodeBits
  have hlog : log2Floor 64 = 6 := by decide
  have hs1 : u >>> 1 = u / 2 := by rw [Nat.shiftRight_eq_div_pow]
  have hs2 : u >>> 2 = u / 4 := by rw [Nat.shiftRight_eq_div_pow]
  rw [hlog, hs1, hs2, compact3Fast6_eq, compact3Fast6_eq, compact3Fast6_eq]

private theorem dedupNatList_nodup : ∀ {xs : List Nat}, xs.Nodup → dedupNatList xs = xs
  | [], _ => rfl
  | x :: xs, hnd => by
      have ⟨hnot, htail⟩ := List.nodup_cons.mp hnd
      simp only [dedupNatList, dedupNatList_nodup htail]
      have hnc : xs.contains x = false := by
        cases hc : xs.contains x with
        | false => rfl
        | true => exact absurd (List.contains_iff_mem.mp hc) hnot
      rw [hnc]; rfl

private def mortonInteriorOffsets : List (Nat × Nat × Nat) :=
  [(0,0,0), (0,0,1), (0,0,2), (0,1,0), (0,1,1), (0,1,2), (0,2,0), (0,2,1), (0,2,2),
   (1,0,0), (1,0,1), (1,0,2), (1,1,0),          (1,1,2), (1,2,0), (1,2,1), (1,2,2),
   (2,0,0), (2,0,1), (2,0,2), (2,1,0), (2,1,1), (2,1,2), (2,2,0), (2,2,1), (2,2,2)]

private theorem mortonInteriorOffsets_prop :
    ∀ p ∈ mortonInteriorOffsets, p.1 ≤ 2 ∧ p.2.1 ≤ 2 ∧ p.2.2 ≤ 2 ∧ p ≠ (1, 1, 1) := by
  decide

private theorem nodup_map_of_inj_on {α β : Type} {f : α → β} :
    ∀ {xs : List α}, xs.Nodup → (∀ a ∈ xs, ∀ b ∈ xs, f a = f b → a = b) → (xs.map f).Nodup
  | [], _, _ => List.nodup_nil
  | x :: xs, hnd, hinj => by
      have ⟨hnot, htail⟩ := List.nodup_cons.mp hnd
      rw [List.map_cons, List.nodup_cons]
      refine ⟨?_, nodup_map_of_inj_on htail (fun a ha b hb h =>
        hinj a (List.mem_cons_of_mem x ha) b (List.mem_cons_of_mem x hb) h)⟩
      intro hmem
      obtain ⟨y, hy, hfy⟩ := List.mem_map.mp hmem
      have hxy := hinj y (List.mem_cons_of_mem x hy) x List.mem_cons_self hfy
      subst hxy
      exact hnot hy

private theorem morton3d_64_interior_neighbors {u x y z : Nat}
    (hu : u < 64 * 64 * 64)
    (hdec : morton3dDecode 64 u = (x, y, z))
    (hx : 1 ≤ x ∧ x ≤ 62) (hy : 1 ≤ y ∧ y ≤ 62) (hz : 1 ≤ z ∧ z ≤ 62) :
    neighborList (.morton3d 64) 1 .clamp u =
      mortonInteriorOffsets.map fun (dx, dy, dz) =>
        morton3dEncode64 (x + dx - 1) (y + dy - 1) (z + dz - 1) := by
  have hp : isPow2 64 = true := by decide
  have hstepM : ∀ c, 1 ≤ c → c ≤ 62 → stepCoord .clamp 64 c (-1) = some (c - 1) := by
    intro c hc1 hc2; unfold stepCoord
    simp only [show ((64 : Nat) == 0) = false by decide, Bool.false_eq_true, ↓reduceIte]
    split; · omega
    · split; · omega
      · congr 1; omega
  have hstep0 : ∀ c, 1 ≤ c → c ≤ 62 → stepCoord .clamp 64 c 0 = some c := by
    intro c hc1 hc2; unfold stepCoord
    simp only [show ((64 : Nat) == 0) = false by decide, Bool.false_eq_true, ↓reduceIte]
    split; · omega
    · split; · omega
      · rfl
  have hstepP : ∀ c, 1 ≤ c → c ≤ 62 → stepCoord .clamp 64 c 1 = some (c + 1) := by
    intro c hc1 hc2; unfold stepCoord
    simp only [show ((64 : Nat) == 0) = false by decide, Bool.false_eq_true, ↓reduceIte]
    split; · omega
    · split; · omega
      · rfl
  have hraw : neighborListRaw (.morton3d 64) 1 .clamp u =
      mortonInteriorOffsets.map fun (dx, dy, dz) =>
        morton3dEncode64 (x + dx - 1) (y + dy - 1) (z + dz - 1) := by
    unfold neighborListRaw
    simp only [hp, Bool.not_true, Bool.false_eq_true, ↓reduceIte, hdec]
    have hoffs : signedOffsets 1 = [-1, 0, 1] := by decide
    rw [hoffs]
    simp only [List.flatMap_cons, List.flatMap_nil, List.filterMap_cons, List.filterMap_nil,
               List.append_nil, List.nil_append, List.cons_append,
               hstepM x hx.1 hx.2, hstep0 x hx.1 hx.2, hstepP x hx.1 hx.2,
               hstepM y hy.1 hy.2, hstep0 y hy.1 hy.2, hstepP y hy.1 hy.2,
               hstepM z hz.1 hz.2, hstep0 z hz.1 hz.2, hstepP z hz.1 hz.2,
               beq_self_eq_true, Bool.and_true, Bool.and_false,
               Bool.false_eq_true, ↓reduceIte,
               show ((-1 : Int) == 0) = false by decide,
               show ((1 : Int) == 0) = false by decide]
    simp only [mortonInteriorOffsets, List.map_cons, List.map_nil]
    have henc : ∀ a b c, a < 64 → b < 64 → c < 64 → morton3dEncode 64 a b c = morton3dEncode64 a b c :=
      fun a b c ha hb hc => (morton3dEncode64_eq ha hb hc).symm
    have h0 : ∀ n, n + 0 - 1 = n - 1 := fun n => by omega
    have h1 : ∀ n, 1 ≤ n → n + 1 - 1 = n := fun n _ => by omega
    have h2 : ∀ n, 1 ≤ n → n + 2 - 1 = n + 1 := fun n _ => by omega
    simp only [h0, h1 x hx.1, h1 y hy.1, h1 z hz.1, h2 x hx.1, h2 y hy.1, h2 z hz.1]
    have hxm : x - 1 < 64 := by omega
    have hx0 : x < 64 := by omega
    have hxp : x + 1 < 64 := by omega
    have hym : y - 1 < 64 := by omega
    have hy0 : y < 64 := by omega
    have hyp : y + 1 < 64 := by omega
    have hzm : z - 1 < 64 := by omega
    have hz0 : z < 64 := by omega
    have hzp : z + 1 < 64 := by omega
    simp only [henc (x - 1) (y - 1) (z - 1) hxm hym hzm, henc (x - 1) (y - 1) z hxm hym hz0,
               henc (x - 1) (y - 1) (z + 1) hxm hym hzp, henc (x - 1) y (z - 1) hxm hy0 hzm,
               henc (x - 1) y z hxm hy0 hz0, henc (x - 1) y (z + 1) hxm hy0 hzp,
               henc (x - 1) (y + 1) (z - 1) hxm hyp hzm, henc (x - 1) (y + 1) z hxm hyp hz0,
               henc (x - 1) (y + 1) (z + 1) hxm hyp hzp,
               henc x (y - 1) (z - 1) hx0 hym hzm, henc x (y - 1) z hx0 hym hz0,
               henc x (y - 1) (z + 1) hx0 hym hzp, henc x y (z - 1) hx0 hy0 hzm,
               henc x y (z + 1) hx0 hy0 hzp, henc x (y + 1) (z - 1) hx0 hyp hzm,
               henc x (y + 1) z hx0 hyp hz0, henc x (y + 1) (z + 1) hx0 hyp hzp,
               henc (x + 1) (y - 1) (z - 1) hxp hym hzm, henc (x + 1) (y - 1) z hxp hym hz0,
               henc (x + 1) (y - 1) (z + 1) hxp hym hzp, henc (x + 1) y (z - 1) hxp hy0 hzm,
               henc (x + 1) y z hxp hy0 hz0, henc (x + 1) y (z + 1) hxp hy0 hzp,
               henc (x + 1) (y + 1) (z - 1) hxp hyp hzm, henc (x + 1) (y + 1) z hxp hyp hz0,
               henc (x + 1) (y + 1) (z + 1) hxp hyp hzp]
  unfold neighborList
  rw [hraw]
  have hencU : morton3dEncode 64 x y z = u := by
    have h := morton3d_encode_decode 64 u hp hu
    simp only [hdec] at h; exact h
  have hinj : ∀ a1 b1 c1 a2 b2 c2,
      a1 < 64 → b1 < 64 → c1 < 64 → a2 < 64 → b2 < 64 → c2 < 64 →
      morton3dEncode64 a1 b1 c1 = morton3dEncode64 a2 b2 c2 →
      a1 = a2 ∧ b1 = b2 ∧ c1 = c2 := by
    intro a1 b1 c1 a2 b2 c2 ha1 hb1 hc1 ha2 hb2 hc2 heq
    rw [morton3dEncode64_eq ha1 hb1 hc1, morton3dEncode64_eq ha2 hb2 hc2] at heq
    have h1 := morton3d_decode_encode 64 a1 b1 c1 hp ha1 hb1 hc1
    have h2 := morton3d_decode_encode 64 a2 b2 c2 hp ha2 hb2 hc2
    rw [heq, h2] at h1
    exact ⟨(Prod.mk.inj h1).1.symm, (Prod.mk.inj (Prod.mk.inj h1).2).1.symm, (Prod.mk.inj (Prod.mk.inj h1).2).2.symm⟩
  have hneU : ∀ p ∈ mortonInteriorOffsets,
      morton3dEncode64 (x + p.1 - 1) (y + p.2.1 - 1) (z + p.2.2 - 1) ≠ u := by
    intro p hpMem heq
    have hbounds := mortonInteriorOffsets_prop p hpMem
    rcases p with ⟨p1, p2, p3⟩
    rcases hbounds with ⟨hp1, hp2, hp3, hpne⟩
    dsimp only at hp1 hp2 hp3 heq
    rcases hx with ⟨hx1, hx2⟩; rcases hy with ⟨hy1, hy2⟩; rcases hz with ⟨hz1, hz2⟩
    rw [← hencU, ← morton3dEncode64_eq (by omega) (by omega) (by omega)] at heq
    have ⟨e1, e2, e3⟩ := hinj _ _ _ _ _ _ (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) heq
    apply hpne
    simp only [Prod.mk.injEq]
    exact ⟨by omega, by omega, by omega⟩
  have hfilt : (mortonInteriorOffsets.map fun (dx, dy, dz) =>
      morton3dEncode64 (x + dx - 1) (y + dy - 1) (z + dz - 1)).filter (fun v => v != u) =
      mortonInteriorOffsets.map fun (dx, dy, dz) =>
        morton3dEncode64 (x + dx - 1) (y + dy - 1) (z + dz - 1) := by
    rw [List.filter_eq_self]
    intro v hv
    obtain ⟨p, hpMem, rfl⟩ := List.mem_map.mp hv
    simp only [bne_iff_ne, ne_eq]
    exact hneU p hpMem
  rw [hfilt]
  apply dedupNatList_nodup
  have hnodupOff : mortonInteriorOffsets.Nodup := by decide
  apply nodup_map_of_inj_on hnodupOff
  intro p1 hp1 p2 hp2 heq
  have b1 := mortonInteriorOffsets_prop p1 hp1
  have b2 := mortonInteriorOffsets_prop p2 hp2
  rcases p1 with ⟨a1, b1', c1⟩; rcases p2 with ⟨a2, b2', c2⟩
  rcases b1 with ⟨ha1, hb1, hc1, _⟩; rcases b2 with ⟨ha2, hb2, hc2, _⟩
  dsimp only at ha1 hb1 hc1 ha2 hb2 hc2 heq
  rcases hx with ⟨hx1, hx2⟩; rcases hy with ⟨hy1, hy2⟩; rcases hz with ⟨hz1, hz2⟩
  have ⟨e1, e2, e3⟩ := hinj _ _ _ _ _ _ (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) heq
  simp only [Prod.mk.injEq]
  exact ⟨by omega, by omega, by omega⟩

private theorem ba_set_size_decl (cur : ByteArray) (i : Nat) (b : UInt8) (h : i < cur.size) :
    (cur.set i b h).size = cur.size := by
  simp only [ByteArray.size, ByteArray.set, Array.size_set]

@[inline] def readI32BytesDecl (cur : ByteArray) (off : Nat) : Int32 :=
  if h : off + 4 ≤ cur.size then
    let b0 := (cur.get off (by omega)).toUInt32
    let b1 := (cur.get (off + 1) (by omega)).toUInt32
    let b2 := (cur.get (off + 2) (by omega)).toUInt32
    let b3 := (cur.get (off + 3) (by omega)).toUInt32
    (b0 ||| (b1 <<< 8) ||| (b2 <<< 16) ||| (b3 <<< 24)).toInt32
  else 0

@[inline] def writeI32BytesDecl (cur : ByteArray) (off : Nat) (v : Int32) : ByteArray :=
  if h : off + 4 ≤ cur.size then
    let u := v.toUInt32
    let a0 := cur.set off u.toUInt8 (by omega)
    let a1 := a0.set (off + 1) (u >>> 8).toUInt8 (by simp only [a0, ba_set_size_decl]; omega)
    let a2 := a1.set (off + 2) (u >>> 16).toUInt8 (by simp only [a1, a0, ba_set_size_decl]; omega)
    a2.set (off + 3) (u >>> 24).toUInt8 (by simp only [a2, a1, a0, ba_set_size_decl]; omega)
  else cur

theorem writeI32BytesDecl_size (cur : ByteArray) (off : Nat) (v : Int32) :
    (writeI32BytesDecl cur off v).size = cur.size := by
  unfold writeI32BytesDecl
  split
  · simp only [ba_set_size_decl]
  · rfl

private theorem pack4_toNat_decl (x0 x1 x2 x3 : UInt8) :
    (x0.toUInt32 ||| (x1.toUInt32 <<< 8) ||| (x2.toUInt32 <<< 16) ||| (x3.toUInt32 <<< 24)).toNat =
      x0.toNat + 256 * (x1.toNat + 256 * (x2.toNat + 256 * (x3.toNat + 256 * 0))) := by
  have h0 : x0.toNat < 256 := x0.toBitVec.isLt
  have h1 : x1.toNat < 256 := x1.toBitVec.isLt
  have h2 : x2.toNat < 256 := x2.toBitVec.isLt
  have h3 : x3.toNat < 256 := x3.toBitVec.isLt
  have hb : ∀ (a b k : Nat), a < 2 ^ k → a ||| (b <<< k) = a + b * 2 ^ k := by
    intro a b k ha
    apply Nat.eq_of_testBit_eq
    intro i
    rw [Nat.testBit_or, Nat.testBit_shiftLeft]
    by_cases hi : i < k
    · have hge : ¬(i ≥ k) := by omega
      simp only [hge, decide_false, Bool.false_and, Bool.or_false, Nat.testBit, Nat.shiftRight_eq_div_pow]
      have hk : 2 ^ k = 2 ^ i * 2 ^ (k - i) := by rw [← Nat.pow_add, Nat.add_sub_cancel' (by omega)]
      have hdiv : (a + b * 2 ^ k) / 2 ^ i = a / 2 ^ i + b * 2 ^ (k - i) := by
        rw [hk, ← Nat.mul_assoc, Nat.mul_comm b (2 ^ i), Nat.mul_assoc,
            Nat.add_mul_div_left _ _ (Nat.two_pow_pos i)]
      have heven : (b * 2 ^ (k - i)) % 2 = 0 := by
        have h2 : 2 ^ (k - i) = 2 * 2 ^ (k - i - 1) := by
          rw [← Nat.pow_succ']; exact congrArg (2 ^ ·) (by omega)
        rw [h2, ← Nat.mul_assoc, Nat.mul_comm b 2, Nat.mul_assoc, Nat.mul_mod_right]
      rw [hdiv]
      have hmod : (a / 2 ^ i + b * 2 ^ (k - i)) % 2 = (a / 2 ^ i) % 2 := by omega
      simp [hmod]
    · have hge : i ≥ k := by omega
      have hta : a.testBit i = false :=
        Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le ha (Nat.pow_le_pow_right (by omega) hge))
      simp only [hge, decide_true, Bool.true_and, hta, Bool.false_or]
      simp only [Nat.testBit, Nat.shiftRight_eq_div_pow]
      have hi_eq : 2 ^ i = 2 ^ k * 2 ^ (i - k) := by rw [← Nat.pow_add, Nat.add_sub_cancel' hge]
      rw [hi_eq, ← Nat.div_div_eq_div_mul, Nat.add_mul_div_right _ _ (Nat.two_pow_pos k),
          Nat.div_eq_of_lt ha, Nat.zero_add]
  simp only [UInt32.toNat_or, UInt32.toNat_shiftLeft, UInt8.toNat_toUInt32]
  have hm8 : (8 : UInt32).toNat % 32 = 8 := rfl
  have hm16 : (16 : UInt32).toNat % 32 = 16 := rfl
  have hm24 : (24 : UInt32).toNat % 32 = 24 := rfl
  rw [hm8, hm16, hm24]
  have hs1 : (x1.toNat <<< 8) % 2^32 = x1.toNat <<< 8 := by rw [Nat.shiftLeft_eq]; exact Nat.mod_eq_of_lt (by omega)
  have hs2 : (x2.toNat <<< 16) % 2^32 = x2.toNat <<< 16 := by rw [Nat.shiftLeft_eq]; exact Nat.mod_eq_of_lt (by omega)
  have hs3 : (x3.toNat <<< 24) % 2^32 = x3.toNat <<< 24 := by rw [Nat.shiftLeft_eq]; exact Nat.mod_eq_of_lt (by omega)
  rw [hs1, hs2, hs3, hb x0.toNat x1.toNat 8 (by omega),
      hb (x0.toNat + x1.toNat * 2 ^ 8) x2.toNat 16 (by omega),
      hb (x0.toNat + x1.toNat * 2 ^ 8 + x2.toNat * 2 ^ 16) x3.toNat 24 (by omega)]
  omega

theorem readSoaI32_eq_bytes {types : List TypeDecl} {lay : SoaLayout} {m : Mem}
    {pfx : String} {col : SoaColumn} {idx : Nat}
    (hcol : lay.findCol pfx = some col) (hseg : col.seg = .state) (heb : col.elemBytes = 4)
    (hin : col.off + 4 * idx + 4 ≤ m.state.size) :
    readSoaVal 16 types lay m pfx .i32 idx = .intV (readI32BytesDecl m.state (col.off + 4 * idx)).toInt := by
  have hsp : col.elemSpan idx = { seg := .state, off := col.off + 4 * idx, len := 4 } := by
    simp only [SoaColumn.elemSpan, hseg, heb, Nat.mul_comm]
  have hlen : (byteList m.state).length = m.state.size := by simp [byteList]
  have hread : m.readSpan (col.elemSpan idx) =
      some [m.state.get (col.off + 4 * idx) (by omega),
            m.state.get (col.off + 4 * idx + 1) (by omega),
            m.state.get (col.off + 4 * idx + 2) (by omega),
            m.state.get (col.off + 4 * idx + 3) (by omega)] := by
    rw [hsp, Mem.readSpan]
    simp only [getSeg, hlen, hin, ↓reduceIte, Option.some.injEq]
    apply List.ext_getElem
    · rw [List.length_take, List.length_drop, byteList, Array.length_toList]
      change min 4 (m.state.size - (col.off + 4 * idx)) = 4; omega
    · intro i hi1 hi2
      have hi : i < 4 := by simpa using hi2
      have hget : (((byteList m.state).drop (col.off + 4 * idx)).take 4)[i] =
          m.state.data[col.off + 4 * idx + i]'(by change col.off + 4 * idx + i < m.state.size; omega) := by
        simp only [List.getElem_take, List.getElem_drop, byteList, Array.getElem_toList]
      rw [hget]
      rcases i with _ | _ | _ | _ | i
      · rfl
      · rfl
      · rfl
      · rfl
      · omega
  simp only [readSoaVal, hcol, hread, decodeLeafVal, fromTwosComp, readI32BytesDecl, hin, ↓reduceDIte]
  congr 1
  have hpack := pack4_toNat_decl
    (m.state.get (col.off + 4 * idx) (by omega))
    (m.state.get (col.off + 4 * idx + 1) (by omega))
    (m.state.get (col.off + 4 * idx + 2) (by omega))
    (m.state.get (col.off + 4 * idx + 3) (by omega))
  let u := (m.state.get (col.off + 4 * idx) (by omega)).toUInt32 |||
    ((m.state.get (col.off + 4 * idx + 1) (by omega)).toUInt32 <<< 8) |||
    ((m.state.get (col.off + 4 * idx + 2) (by omega)).toUInt32 <<< 16) |||
    ((m.state.get (col.off + 4 * idx + 3) (by omega)).toUInt32 <<< 24)
  have hdec : decodeLEBytes [m.state.get (col.off + 4 * idx) (by omega),
      m.state.get (col.off + 4 * idx + 1) (by omega),
      m.state.get (col.off + 4 * idx + 2) (by omega),
      m.state.get (col.off + 4 * idx + 3) (by omega)] = u.toNat := by
    simp only [decodeLEBytes]; exact hpack.symm
  have hult : u.toNat < 2 ^ 32 := u.toBitVec.isLt
  rw [hdec, Nat.mod_eq_of_lt hult]
  have htoInt : u.toInt32.toInt = if u.toNat ≥ 2 ^ 31 then (u.toNat : Int) - 2 ^ 32 else (u.toNat : Int) := by
    rw [Int32.toInt, UInt32.toBitVec_toInt32, BitVec.toInt_eq_toNat_cond]
    change (if 2 * u.toNat < 2 ^ 32 then (u.toNat : Int) else (u.toNat : Int) - (2 ^ 32 : Nat)) = _
    split <;> split <;> omega
  exact htoInt.symm

private theorem set4_eq_splice_decl (xs : List UInt8) (off : Nat) (b0 b1 b2 b3 : UInt8)
    (h : off + 4 ≤ xs.length) :
    (((xs.set off b0).set (off + 1) b1).set (off + 2) b2).set (off + 3) b3 =
      spliceSlice xs off [b0, b1, b2, b3] := by
  have htake : (xs.take off).length = off := by rw [List.length_take]; omega
  apply List.ext_getElem
  · simp [spliceSlice, htake]; omega
  · intro i hi1 hi2
    have hi : i < xs.length := by simpa using hi1
    simp only [spliceSlice]
    by_cases h0 : i = off
    · subst h0
      rw [List.getElem_set_ne (by omega), List.getElem_set_ne (by omega),
          List.getElem_set_ne (by omega), List.getElem_set_self,
          List.getElem_append_left (by simp [htake]), List.getElem_append_right (by omega)]
      simp [htake]
    · by_cases h1 : i = off + 1
      · subst h1
        rw [List.getElem_set_ne (by omega), List.getElem_set_ne (by omega), List.getElem_set_self,
            List.getElem_append_left (by simp [htake]), List.getElem_append_right (by omega)]
        simp [htake]
      · by_cases h2 : i = off + 2
        · subst h2
          rw [List.getElem_set_ne (by omega), List.getElem_set_self,
              List.getElem_append_left (by simp [htake]), List.getElem_append_right (by omega)]
          simp [htake]
        · by_cases h3 : i = off + 3
          · subst h3
            rw [List.getElem_set_self,
                List.getElem_append_left (by simp [htake]), List.getElem_append_right (by omega)]
            simp [htake]
          · rw [List.getElem_set_ne (by omega), List.getElem_set_ne (by omega),
                List.getElem_set_ne (by omega), List.getElem_set_ne (by omega)]
            by_cases hlt : i < off
            · rw [List.getElem_append_left (by simp [htake]; omega),
                  List.getElem_append_left (by omega), List.getElem_take]
            · rw [List.getElem_append_right (by simp [htake]; omega), List.getElem_drop]
              congr 1; simp [htake]; omega

theorem writeSoaI32_eq_bytes {types : List TypeDecl} {lay : SoaLayout} {m : Mem}
    {pfx : String} {col : SoaColumn} {idx : Nat} (v : Int32)
    (hcol : lay.findCol pfx = some col) (hseg : col.seg = .state) (heb : col.elemBytes = 4)
    (hin : col.off + 4 * idx + 4 ≤ m.state.size) :
    writeSoaVal 16 types lay m pfx .i32 idx (.intV v.toInt) =
      { m with state := writeI32BytesDecl m.state (col.off + 4 * idx) v } := by
  have hsp : col.elemSpan idx = { seg := .state, off := col.off + 4 * idx, len := 4 } := by
    simp only [SoaColumn.elemSpan, hseg, heb, Nat.mul_comm]
  have henc : encodeLeafVal .i32 (.intV v.toInt) = encodeLEBytes 4 v.toUInt32.toNat := by
    simp only [encodeLeafVal, declLeafByteSize]
    have hpow : ((256 ^ 4 : Nat) : Int) = (2 ^ 32 : Int) := by decide
    rw [hpow]
    have hmod : (v.toInt.emod (2 ^ 32 : Int)).toNat = v.toUInt32.toNat := by
      have hlt : v.toUInt32.toNat < 2 ^ 32 := v.toUInt32.toBitVec.isLt
      have hto : v.toInt = if v.toUInt32.toNat ≥ 2 ^ 31 then (v.toUInt32.toNat : Int) - 2 ^ 32 else (v.toUInt32.toNat : Int) := by
        rw [Int32.toInt, BitVec.toInt_eq_toNat_cond]
        change (if 2 * v.toUInt32.toNat < 2 ^ 32 then (v.toUInt32.toNat : Int) else (v.toUInt32.toNat : Int) - (2 ^ 32 : Nat)) = _
        split <;> split <;> omega
      rw [hto]
      split
      · have h1 : ((v.toUInt32.toNat : Int) - 2 ^ 32).emod (2 ^ 32 : Int) = (v.toUInt32.toNat : Int) := by
          have : (v.toUInt32.toNat : Int) - 2 ^ 32 = (v.toUInt32.toNat : Int) + (2 ^ 32 : Int) * (-1) := by omega
          rw [this]; change ((v.toUInt32.toNat : Int) + (2 ^ 32 : Int) * (-1)) % (2 ^ 32 : Int) = _
          rw [Int.add_mul_emod_self_left, Int.emod_eq_of_lt (by omega) (by omega)]
        rw [h1]; omega
      · change ((v.toUInt32.toNat : Int) % (2 ^ 32 : Int)).toNat = v.toUInt32.toNat
        rw [Int.emod_eq_of_lt (by omega) (by omega)]; omega
    rw [hmod]
  have hlen : (byteList m.state).length = m.state.size := by simp [byteList]
  have hbytes : encodeLEBytes 4 v.toUInt32.toNat =
      [v.toUInt32.toUInt8, (v.toUInt32 >>> 8).toUInt8,
       (v.toUInt32 >>> 16).toUInt8, (v.toUInt32 >>> 24).toUInt8] := by
    let u := v.toUInt32
    change encodeLEBytes 4 u.toNat = [u.toUInt8, (u >>> 8).toUInt8, (u >>> 16).toUInt8, (u >>> 24).toUInt8]
    simp only [encodeLEBytes]
    refine List.cons.injEq .. |>.mpr ⟨?_, List.cons.injEq .. |>.mpr ⟨?_, List.cons.injEq .. |>.mpr ⟨?_, List.cons.injEq .. |>.mpr ⟨?_, rfl⟩⟩⟩⟩
    · apply UInt8.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq; simp
    · apply UInt8.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq; simp [Nat.shiftRight_eq_div_pow]
    · apply UInt8.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq; simp [Nat.shiftRight_eq_div_pow]; omega
    · apply UInt8.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq; simp [Nat.shiftRight_eq_div_pow]; omega
  simp only [writeSoaVal, hcol, henc, hsp, Mem.writeSpan, getSeg, setSeg, encodeLEBytes_length,
             beq_self_eq_true, Bool.true_and, hlen, hin, decide_true, ↓reduceIte, Option.getD_some,
             writeI32BytesDecl, ↓reduceDIte]
  congr 1
  apply ByteArray.ext
  apply Array.toList_inj.mp
  rw [hbytes]
  simp only [ofBytesList, ByteArray.set, Array.toList_set]
  exact (set4_eq_splice_decl (byteList m.state) (col.off + 4 * idx) _ _ _ _ (by rw [hlen]; exact hin)).symm

theorem evalIntBinOp_i32_add (a b : Int32) :
    evalIntBinOp .add .i32 a.toInt b.toInt = (a + b).toInt := by
  simp only [evalIntBinOp, maskDeclInt]
  have ha : -(2 ^ 31 : Int) ≤ a.toInt ∧ a.toInt < 2 ^ 31 := ⟨a.le_toInt, a.toInt_lt⟩
  have hb : -(2 ^ 31 : Int) ≤ b.toInt ∧ b.toInt < 2 ^ 31 := ⟨b.le_toInt, b.toInt_lt⟩
  have hadd : (a + b).toInt = (a.toBitVec + b.toBitVec).toInt := by
    rw [Int32.toInt, Int32.toBitVec_add]
  rw [hadd, BitVec.toInt_add]
  have h2 : (2 ^ 32 : Int) = ((2 ^ 32 : Nat) : Int) := rfl
  change (if ((a.toInt + b.toInt).emod (2 ^ 32 : Int)).toNat ≥ 2 ^ 31 then _ else _) =
    (a.toInt + b.toInt).bmod (2 ^ 32)
  rw [Int.bmod_def]
  have he : (a.toInt + b.toInt).emod (2 ^ 32 : Int) = (a.toInt + b.toInt) % (2 ^ 32 : Int) := rfl
  rw [he]
  have hnn : 0 ≤ (a.toInt + b.toInt) % (2 ^ 32 : Int) := Int.emod_nonneg _ (by decide)
  have hlt : (a.toInt + b.toInt) % (2 ^ 32 : Int) < 2 ^ 32 := Int.emod_lt_of_pos _ (by decide)
  split <;> split <;> omega

theorem evalIntBinOp_i32_sub (a b : Int32) :
    evalIntBinOp .sub .i32 a.toInt b.toInt = (a - b).toInt := by
  simp only [evalIntBinOp, maskDeclInt]
  have hsub : (a - b).toInt = (a.toBitVec - b.toBitVec).toInt := by
    rw [Int32.toInt, Int32.toBitVec_sub]
  rw [hsub, BitVec.toInt_sub]
  change (if ((a.toInt - b.toInt).emod (2 ^ 32 : Int)).toNat ≥ 2 ^ 31 then _ else _) =
    (a.toInt - b.toInt).bmod (2 ^ 32)
  rw [Int.bmod_def]
  have he : (a.toInt - b.toInt).emod (2 ^ 32 : Int) = (a.toInt - b.toInt) % (2 ^ 32 : Int) := rfl
  rw [he]
  have hnn : 0 ≤ (a.toInt - b.toInt) % (2 ^ 32 : Int) := Int.emod_nonneg _ (by decide)
  have hlt : (a.toInt - b.toInt) % (2 ^ 32 : Int) < 2 ^ 32 := Int.emod_lt_of_pos _ (by decide)
  split <;> split <;> omega

theorem evalIntBinOp_i32_shr (a : Int32) (k : Nat) (hk : k < 32) :
    evalIntBinOp .shr .i32 a.toInt (Int.ofNat k) = (a >>> Int32.ofNat k).toInt := by
  have hsh : (Int.ofNat k).natAbs % max 1 (8 * 4) = k := by
    have : (Int.ofNat k).natAbs = k := rfl
    rw [this]; exact Nat.mod_eq_of_lt hk
  simp only [evalIntBinOp, isSignedDeclTy, declLeafByteSize, ↓reduceIte, maskDeclInt, hsh]
  have hpos : (0 : Int) < ((2 ^ k : Nat) : Int) := by
    have : 0 < 2 ^ k := Nat.two_pow_pos k; omega
  have hsr : (a >>> Int32.ofNat k).toInt = a.toInt.fdiv ((2 ^ k : Nat) : Int) := by
    rw [Int32.toInt, Int32.toBitVec_shiftRight]
    have hk_mod : ((Int32.ofNat k).toBitVec.smod 32).toNat = k := by
      have hm : (Int32.ofNat k).toBitVec = BitVec.ofNat 32 k := rfl
      rw [hm]
      have hmsb : (BitVec.ofNat 32 k).msb = false := by
        simp [BitVec.msb_eq_decide]; omega
      simp [BitVec.smod_eq, hmsb, show (32#32).msb = false from rfl]
      omega
    rw [BitVec.sshiftRight', hk_mod, BitVec.toInt_sshiftRight, Int.shiftRight_eq_div_pow]
    exact (Int.fdiv_eq_ediv_of_nonneg a.toInt (b := ((2 ^ k : Nat) : Int)) (by omega)).symm
  rw [hsr]
  have hed : a.toInt.ediv ((2 ^ k : Nat) : Int) = a.toInt.fdiv ((2 ^ k : Nat) : Int) :=
    (Int.fdiv_eq_ediv_of_nonneg a.toInt (b := ((2 ^ k : Nat) : Int)) (by omega)).symm
  rw [hed]
  have ha1 : -(2 ^ 31 : Int) ≤ a.toInt := a.le_toInt
  have ha2 : a.toInt < 2 ^ 31 := a.toInt_lt
  have h2k : (1 : Int) ≤ ((2 ^ k : Nat) : Int) := by
    have : 1 ≤ 2 ^ k := Nat.one_le_two_pow; omega
  have hq1 : -(2 ^ 31 : Int) ≤ a.toInt.fdiv ((2 ^ k : Nat) : Int) := by
    rw [Int.fdiv_eq_ediv_of_nonneg _ (by omega)]
    have hle := Int.ediv_le_ediv hpos ha1
    have hdiv_ge : (-(2 ^ 31 : Int)) / ((2 ^ k : Nat) : Int) ≥ -(2 ^ 31 : Int) := by
      have hstep : -(2 ^ 31 : Int) * ((2 ^ k : Nat) : Int) ≤ -(2 ^ 31 : Int) := by
        have h1 : (2 ^ 31 : Int) * 1 ≤ (2 ^ 31 : Int) * ((2 ^ k : Nat) : Int) :=
          Int.mul_le_mul_of_nonneg_left h2k (by decide)
        omega
      have hmul := Int.le_ediv_of_mul_le hpos hstep
      exact hmul
    omega
  have hq2 : a.toInt.fdiv ((2 ^ k : Nat) : Int) < 2 ^ 31 := by
    rw [Int.fdiv_eq_ediv_of_nonneg a.toInt (b := ((2 ^ k : Nat) : Int)) (by omega)]
    have hle1 := Int.ediv_le_ediv (by omega : (0 : Int) < ((2 ^ k : Nat) : Int)) (by omega : a.toInt ≤ 2 ^ 31 - 1)
    have hdiv_le : (2 ^ 31 - 1 : Int) / ((2 ^ k : Nat) : Int) ≤ 2 ^ 31 - 1 :=
      Int.ediv_le_self ((2 ^ k : Nat) : Int) (by decide)
    omega
  let q := a.toInt.fdiv ((2 ^ k : Nat) : Int)
  change (if (q.emod (2 ^ 32 : Int)).toNat ≥ 2 ^ 31 then ((q.emod (2 ^ 32 : Int)).toNat : Int) - 2 ^ 32 else ((q.emod (2 ^ 32 : Int)).toNat : Int)) = q
  by_cases hneg : q < 0
  · have hsum : (0 : Int) ≤ q + 2 ^ 32 ∧ q + 2 ^ 32 < 2 ^ 32 := by omega
    have hm : q.emod (2 ^ 32 : Int) = q + 2 ^ 32 := by
      have hqeq : q = (q + 2 ^ 32) + (2 ^ 32 : Int) * (-1) := by omega
      have : q.emod (2 ^ 32 : Int) = ((q + 2 ^ 32) + (2 ^ 32 : Int) * (-1)) % (2 ^ 32 : Int) :=
        congrArg (fun z => z.emod (2 ^ 32 : Int)) hqeq
      rw [this, Int.add_mul_emod_self_left, Int.emod_eq_of_lt hsum.1 hsum.2]
    rw [hm]; split <;> omega
  · have hm : q.emod (2 ^ 32 : Int) = q := Int.emod_eq_of_lt (by omega) (by omega)
    rw [hm]; split <;> omega

@[inline] def edgeShiftDiffStep (prevSt curSt : ByteArray) (colOff shift iu iv : Nat) : ByteArray :=
  let pu := readI32BytesDecl prevSt (colOff + 4 * iu)
  let pv := readI32BytesDecl prevSt (colOff + 4 * iv)
  let dq := (pu - pv) >>> Int32.ofNat shift
  let cu := readI32BytesDecl curSt (colOff + 4 * iu)
  let cv := readI32BytesDecl curSt (colOff + 4 * iv)
  let st1 := writeI32BytesDecl curSt (colOff + 4 * iu) (cu - dq)
  writeI32BytesDecl st1 (colOff + 4 * iv) (cv + dq)

theorem edgeShiftDiffStep_size (prevSt curSt : ByteArray) (colOff shift iu iv : Nat) :
    (edgeShiftDiffStep prevSt curSt colOff shift iu iv).size = curSt.size := by
  unfold edgeShiftDiffStep
  simp only [writeI32BytesDecl_size]

private def foldRange (n : Nat) (f : α → Nat → α) (init : α) : α :=
  let rec go (i : Nat) (acc : α) : α :=
    if h : i < n then go (i + 1) (f acc i) else acc
  termination_by n - i
  go 0 init

private theorem foldRange_eq_range_foldl {α : Type} (n : Nat) (f : α → Nat → α) (init : α) :
    foldRange n f init = (List.range n).foldl f init := by
  have hgo : ∀ (k : Nat) (i : Nat) (acc : α), n - i = k →
      foldRange.go n f i acc = (List.range k).foldl (fun a j => f a (i + j)) acc := by
    intro k
    induction k with
    | zero =>
      intro i acc hni
      unfold foldRange.go
      have hge : ¬(i < n) := by omega
      simp [hge]
    | succ k ih =>
      intro i acc hni
      unfold foldRange.go
      have hlt : i < n := by omega
      simp only [hlt, ↓reduceDIte]
      rw [ih (i + 1) (f acc i) (by omega)]
      rw [List.range_succ_eq_map, List.foldl_cons, List.foldl_map]
      simp only [Nat.add_zero]
      have hfn : (fun a j => f a (i + 1 + j)) = (fun a j => f a (i + (j + 1))) := by
        funext a j; congr 1; omega
      rw [hfn]
  unfold foldRange
  rw [hgo n 0 init (Nat.sub_zero n)]
  simp only [Nat.zero_add]

@[inline] private def foldMorton64Interior (prevSt curSt : ByteArray) (colOff shift u x y z : Nat) : ByteArray :=
  let s := edgeShiftDiffStep prevSt curSt colOff shift u (morton3dEncode64 (x - 1) (y - 1) (z - 1))
  let s := edgeShiftDiffStep prevSt s colOff shift u (morton3dEncode64 (x - 1) (y - 1) z)
  let s := edgeShiftDiffStep prevSt s colOff shift u (morton3dEncode64 (x - 1) (y - 1) (z + 1))
  let s := edgeShiftDiffStep prevSt s colOff shift u (morton3dEncode64 (x - 1) y (z - 1))
  let s := edgeShiftDiffStep prevSt s colOff shift u (morton3dEncode64 (x - 1) y z)
  let s := edgeShiftDiffStep prevSt s colOff shift u (morton3dEncode64 (x - 1) y (z + 1))
  let s := edgeShiftDiffStep prevSt s colOff shift u (morton3dEncode64 (x - 1) (y + 1) (z - 1))
  let s := edgeShiftDiffStep prevSt s colOff shift u (morton3dEncode64 (x - 1) (y + 1) z)
  let s := edgeShiftDiffStep prevSt s colOff shift u (morton3dEncode64 (x - 1) (y + 1) (z + 1))
  let s := edgeShiftDiffStep prevSt s colOff shift u (morton3dEncode64 x (y - 1) (z - 1))
  let s := edgeShiftDiffStep prevSt s colOff shift u (morton3dEncode64 x (y - 1) z)
  let s := edgeShiftDiffStep prevSt s colOff shift u (morton3dEncode64 x (y - 1) (z + 1))
  let s := edgeShiftDiffStep prevSt s colOff shift u (morton3dEncode64 x y (z - 1))
  let s := edgeShiftDiffStep prevSt s colOff shift u (morton3dEncode64 x y (z + 1))
  let s := edgeShiftDiffStep prevSt s colOff shift u (morton3dEncode64 x (y + 1) (z - 1))
  let s := edgeShiftDiffStep prevSt s colOff shift u (morton3dEncode64 x (y + 1) z)
  let s := edgeShiftDiffStep prevSt s colOff shift u (morton3dEncode64 x (y + 1) (z + 1))
  let s := edgeShiftDiffStep prevSt s colOff shift u (morton3dEncode64 (x + 1) (y - 1) (z - 1))
  let s := edgeShiftDiffStep prevSt s colOff shift u (morton3dEncode64 (x + 1) (y - 1) z)
  let s := edgeShiftDiffStep prevSt s colOff shift u (morton3dEncode64 (x + 1) (y - 1) (z + 1))
  let s := edgeShiftDiffStep prevSt s colOff shift u (morton3dEncode64 (x + 1) y (z - 1))
  let s := edgeShiftDiffStep prevSt s colOff shift u (morton3dEncode64 (x + 1) y z)
  let s := edgeShiftDiffStep prevSt s colOff shift u (morton3dEncode64 (x + 1) y (z + 1))
  let s := edgeShiftDiffStep prevSt s colOff shift u (morton3dEncode64 (x + 1) (y + 1) (z - 1))
  let s := edgeShiftDiffStep prevSt s colOff shift u (morton3dEncode64 (x + 1) (y + 1) z)
  edgeShiftDiffStep prevSt s colOff shift u (morton3dEncode64 (x + 1) (y + 1) (z + 1))

private theorem foldMorton64Interior_eq (prevSt curSt : ByteArray) (colOff shift u x y z : Nat)
    (hx : 1 ≤ x) (hy : 1 ≤ y) (hz : 1 ≤ z) :
    foldMorton64Interior prevSt curSt colOff shift u x y z =
      (mortonInteriorOffsets.map fun (dx, dy, dz) =>
        morton3dEncode64 (x + dx - 1) (y + dy - 1) (z + dz - 1)).foldl
          (fun s v => edgeShiftDiffStep prevSt s colOff shift u v) curSt := by
  unfold foldMorton64Interior mortonInteriorOffsets
  simp only [List.map_cons, List.map_nil, List.foldl_cons, List.foldl_nil]
  have h0 : ∀ n, n + 0 - 1 = n - 1 := fun n => by omega
  have h1 : ∀ n, 1 ≤ n → n + 1 - 1 = n := fun n _ => by omega
  have h2 : ∀ n, 1 ≤ n → n + 2 - 1 = n + 1 := fun n _ => by omega
  simp only [h0, h1 x hx, h1 y hy, h1 z hz, h2 x hx, h2 y hy, h2 z hz]

@[inline] private def stepMorton64Cell (prevSt : ByteArray) (colOff shift : Nat) (st : ByteArray) (u : Nat) : ByteArray :=
  let (x, y, z) := morton3dDecode64 u
  if 1 ≤ x && x ≤ 62 && 1 ≤ y && y ≤ 62 && 1 ≤ z && z ≤ 62 then
    foldMorton64Interior prevSt st colOff shift u x y z
  else
    (neighborList (.morton3d 64) 1 .clamp u).foldl
      (fun s v => edgeShiftDiffStep prevSt s colOff shift u v) st

private theorem stepMorton64Cell_eq (prevSt st : ByteArray) (colOff shift u : Nat)
    (hu : u < 64 * 64 * 64) :
    stepMorton64Cell prevSt colOff shift st u =
      (neighborList (.morton3d 64) 1 .clamp u).foldl
        (fun s v => edgeShiftDiffStep prevSt s colOff shift u v) st := by
  unfold stepMorton64Cell
  rw [morton3dDecode64_eq]
  cases hdec : morton3dDecode 64 u with
  | mk x yz =>
    cases yz with
    | mk y z =>
      dsimp only
      split
      · rename_i hint
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hint
        rw [morton3d_64_interior_neighbors hu hdec ⟨hint.1.1.1.1.1, hint.1.1.1.1.2⟩
              ⟨hint.1.1.1.2, hint.1.1.2⟩ ⟨hint.1.2, hint.2⟩,
            foldMorton64Interior_eq _ _ _ _ _ _ _ _ hint.1.1.1.1.1 hint.1.1.1.2 hint.1.2]
      · rfl

def fluxShiftDiffState (topo : Topology) (colOff shift : Nat) (prevSt curSt : ByteArray) : ByteArray :=
  match topo.space, topo.radius, topo.boundary with
  | .morton3d 64, 1, .clamp =>
    foldRange (64 * 64 * 64) (stepMorton64Cell prevSt colOff shift) curSt
  | sp, r, b =>
    foldRange sp.card (fun st u =>
      (neighborList sp r b u).foldl
        (fun s v => edgeShiftDiffStep prevSt s colOff shift u v) st) curSt

theorem fluxShiftDiffState_eq (topo : Topology) (colOff shift : Nat) (prevSt curSt : ByteArray) :
    fluxShiftDiffState topo colOff shift prevSt curSt =
      (edgeList topo.space topo.radius topo.boundary).foldl
        (fun s (iu, iv) => edgeShiftDiffStep prevSt s colOff shift iu iv) curSt := by
  have hedge : (edgeList topo.space topo.radius topo.boundary).foldl
      (fun s (iu, iv) => edgeShiftDiffStep prevSt s colOff shift iu iv) curSt =
      (List.range topo.space.card).foldl (fun st u =>
        (neighborList topo.space topo.radius topo.boundary u).foldl
          (fun s v => edgeShiftDiffStep prevSt s colOff shift u v) st) curSt := by
    simp only [edgeList, List.foldl_flatMap, List.foldl_map]
  rw [hedge]
  unfold fluxShiftDiffState
  split
  · rename_i hsp hr hb
    rw [hsp, hr, hb, foldRange_eq_range_foldl]
    have hcard : SpaceKind.card (.morton3d 64) = 64 * 64 * 64 := rfl
    rw [hcard]
    have hmem : ∀ (xs : List Nat) (st0 : ByteArray), (∀ u ∈ xs, u < 64 * 64 * 64) →
        xs.foldl (stepMorton64Cell prevSt colOff shift) st0 =
        xs.foldl (fun st u =>
          (neighborList (.morton3d 64) 1 .clamp u).foldl
            (fun s v => edgeShiftDiffStep prevSt s colOff shift u v) st) st0 := by
      intro xs
      induction xs with
      | nil => intro _ _; rfl
      | cons u rest ih =>
        intro st0 hall
        simp only [List.foldl_cons]
        rw [stepMorton64Cell_eq prevSt st0 colOff shift u (hall u List.mem_cons_self)]
        exact ih _ fun w hw => hall w (List.mem_cons_of_mem u hw)
    exact hmem _ _ (fun u hu => List.mem_range.mp hu)
  · rw [foldRange_eq_range_foldl]

private structure ShiftDiffSpec where
  u : String
  v : String
  edgeDom : String
  baseDom : String
  q : String
  fld : String
  k : Nat

private def matchPrevFieldVar (e : TypedExpr) : Option (String × String) :=
  match e with
  | .unop _ .i32 _ _ .prev idxE =>
    match idxE with
    | .indexGet _ .i32 _ _ fld _ varE =>
      match varE with
      | .var _ _ _ _ nm => some (fld, nm)
      | _ => none
    | _ => none
  | _ => none

private theorem matchPrevFieldVar_spec {e : TypedExpr} {fld nm : String}
    (h : matchPrevFieldVar e = some (fld, nm)) :
    ∃ spP ckP bkP spI ckI bkI dom spV tyV ckV bkV,
      e = .unop spP .i32 ckP bkP .prev
            (.indexGet spI .i32 ckI bkI fld dom (.var spV tyV ckV bkV nm)) := by
  cases e <;> try (simp [matchPrevFieldVar] at h; done)
  case unop spP tyP ckP bkP op idxE =>
    cases tyP <;> try (simp [matchPrevFieldVar] at h; done)
    cases op <;> try (simp [matchPrevFieldVar] at h; done)
    cases idxE <;> try (simp [matchPrevFieldVar] at h; done)
    case indexGet spI tyI ckI bkI f dom varE =>
      cases tyI <;> try (simp [matchPrevFieldVar] at h; done)
      cases varE <;> try (simp [matchPrevFieldVar] at h; done)
      case var spV tyV ckV bkV v =>
        simp only [matchPrevFieldVar, Option.some.injEq, Prod.mk.injEq] at h
        rcases h with ⟨rfl, rfl⟩
        exact ⟨spP, ckP, bkP, spI, ckI, bkI, dom, spV, tyV, ckV, bkV, rfl⟩

def matchShiftDiffRhs (e : TypedExpr) : Option (String × String × String × String × Nat) :=
  match e with
  | .binop _ .i32 _ _ .shr diffE shiftE =>
    match diffE with
    | .binop _ .i32 _ _ .sub prevU prevV =>
      match shiftE with
      | .lit _ .i32 _ _ k =>
        match matchPrevFieldVar prevU with
        | some (f1, u1) =>
          match matchPrevFieldVar prevV with
          | some (f2, v1) => some (f1, u1, f2, v1, k)
          | none => none
        | none => none
      | _ => none
    | _ => none
  | _ => none

theorem matchShiftDiffRhs_spec {e : TypedExpr} {f1 u1 f2 v1 : String} {k : Nat}
    (h : matchShiftDiffRhs e = some (f1, u1, f2, v1, k)) :
    ∃ spB1 ckB1 bkB1 spB2 ckB2 bkB2
      spP1 ckP1 bkP1 spI1 ckI1 bkI1 dom1 spV1 tyV1 ckV1 bkV1
      spP2 ckP2 bkP2 spI2 ckI2 bkI2 dom2 spV2 tyV2 ckV2 bkV2
      spK ckK bkK,
      e = .binop spB1 .i32 ckB1 bkB1 .shr
            (.binop spB2 .i32 ckB2 bkB2 .sub
              (.unop spP1 .i32 ckP1 bkP1 .prev (.indexGet spI1 .i32 ckI1 bkI1 f1 dom1 (.var spV1 tyV1 ckV1 bkV1 u1)))
              (.unop spP2 .i32 ckP2 bkP2 .prev (.indexGet spI2 .i32 ckI2 bkI2 f2 dom2 (.var spV2 tyV2 ckV2 bkV2 v1))))
            (.lit spK .i32 ckK bkK k) := by
  cases e <;> try (simp [matchShiftDiffRhs] at h; done)
  case binop spB1 tyB1 ckB1 bkB1 op1 diffE shiftE =>
    cases tyB1 <;> try (simp [matchShiftDiffRhs] at h; done)
    cases op1 <;> try (simp [matchShiftDiffRhs] at h; done)
    cases diffE <;> try (simp [matchShiftDiffRhs] at h; done)
    case binop spB2 tyB2 ckB2 bkB2 op2 prevU prevV =>
      cases tyB2 <;> try (simp [matchShiftDiffRhs] at h; done)
      cases op2 <;> try (simp [matchShiftDiffRhs] at h; done)
      cases shiftE <;> try (simp [matchShiftDiffRhs] at h; done)
      case lit spK tyK ckK bkK k' =>
        cases tyK <;> try (simp [matchShiftDiffRhs] at h; done)
        simp only [matchShiftDiffRhs] at h
        cases hu : matchPrevFieldVar prevU with
        | none => rw [hu] at h; cases h
        | some pr1 =>
          rcases pr1 with ⟨f1', u1'⟩
          rw [hu] at h
          cases hv : matchPrevFieldVar prevV with
          | none => rw [hv] at h; cases h
          | some pr2 =>
            rcases pr2 with ⟨f2', v1'⟩
            rw [hv] at h
            simp only [Option.some.injEq, Prod.mk.injEq] at h
            rcases h with ⟨rfl, rfl, rfl, rfl, rfl⟩
            obtain ⟨spP1, ckP1, bkP1, spI1, ckI1, bkI1, dom1, spV1, tyV1, ckV1, bkV1, hU⟩ := matchPrevFieldVar_spec hu
            obtain ⟨spP2, ckP2, bkP2, spI2, ckI2, bkI2, dom2, spV2, tyV2, ckV2, bkV2, hV⟩ := matchPrevFieldVar_spec hv
            subst hU; subst hV
            exact ⟨spB1, ckB1, bkB1, spB2, ckB2, bkB2,
              spP1, ckP1, bkP1, spI1, ckI1, bkI1, dom1, spV1, tyV1, ckV1, bkV1,
              spP2, ckP2, bkP2, spI2, ckI2, bkI2, dom2, spV2, tyV2, ckV2, bkV2,
              spK, ckK, bkK, rfl⟩

private def matchShiftDiffForEdge (s : TypedDynStmt) : Option ShiftDiffSpec :=
  match s with
  | .forEdge _ _ _ u v edgeDom baseDom _ body =>
    match body with
    | [s0, s1] =>
      match s0 with
      | .letS _ _ _ q rhs =>
        match s1 with
        | .flux _ _ _ f3 u2 v2 _ .i32 amt =>
          match amt with
          | .var _ _ _ _ q2 =>
            match matchShiftDiffRhs rhs with
            | some (f1, u1, f2, v1, k) =>
              if u != v && u1 == u && v1 == v && u2 == u && v2 == v && q2 == q &&
                 q != u && q != v && f1 == f3 && f2 == f3 && k < 32 then
                some { u, v, edgeDom, baseDom, q, fld := f3, k }
              else none
            | none => none
          | _ => none
        | _ => none
      | _ => none
    | _ => none
  | _ => none

private theorem matchShiftDiffForEdge_spec {s : TypedDynStmt} {sp : ShiftDiffSpec}
    (h : matchShiftDiffForEdge s = some sp) :
    sp.u ≠ sp.v ∧ sp.q ≠ sp.u ∧ sp.q ≠ sp.v ∧ sp.k < 32 ∧
    ∃ spE ckE bkE r1 spL ckL bkL
      spB1 ckB1 bkB1 spB2 ckB2 bkB2
      spP1 ckP1 bkP1 spI1 ckI1 bkI1 dom1 spV1 tyV1 ckV1 bkV1
      spP2 ckP2 bkP2 spI2 ckI2 bkI2 dom2 spV2 tyV2 ckV2 bkV2
      spK ckK bkK spF ckF bkF ed2 spVq tyVq ckVq bkVq,
      s = .forEdge spE ckE bkE sp.u sp.v sp.edgeDom sp.baseDom r1
            [.letS spL ckL bkL sp.q (.binop spB1 .i32 ckB1 bkB1 .shr
                (.binop spB2 .i32 ckB2 bkB2 .sub
                  (.unop spP1 .i32 ckP1 bkP1 .prev (.indexGet spI1 .i32 ckI1 bkI1 sp.fld dom1 (.var spV1 tyV1 ckV1 bkV1 sp.u)))
                  (.unop spP2 .i32 ckP2 bkP2 .prev (.indexGet spI2 .i32 ckI2 bkI2 sp.fld dom2 (.var spV2 tyV2 ckV2 bkV2 sp.v))))
                (.lit spK .i32 ckK bkK sp.k)),
             .flux spF ckF bkF sp.fld sp.u sp.v ed2 .i32 (.var spVq tyVq ckVq bkVq sp.q)] := by
  cases s <;> try (simp [matchShiftDiffForEdge] at h; done)
  case forEdge spE ckE bkE u v edgeDom baseDom r1 body =>
    cases body with
    | nil => cases h
    | cons s0 rest1 =>
      cases rest1 with
      | nil => cases h
      | cons s1 rest2 =>
        cases rest2 with
        | cons _ _ => cases h
        | nil =>
          cases s0 <;> try (simp [matchShiftDiffForEdge] at h; done)
          case letS spL ckL bkL q rhs =>
            cases s1 <;> try (simp [matchShiftDiffForEdge] at h; done)
            case flux spF ckF bkF f3 u2 v2 ed2 fty amt =>
              cases fty <;> try (simp [matchShiftDiffForEdge] at h; done)
              cases amt <;> try (simp [matchShiftDiffForEdge] at h; done)
              case var spVq tyVq ckVq bkVq q2 =>
                simp only [matchShiftDiffForEdge] at h
                cases hrhs : matchShiftDiffRhs rhs with
                | none => rw [hrhs] at h; cases h
                | some res =>
                  rcases res with ⟨f1, u1, f2, v1, k⟩
                  rw [hrhs] at h
                  dsimp only at h
                  split at h
                  · rename_i hflags
                    simp only [Option.some.injEq] at h
                    subst h
                    simp only [Bool.and_eq_true, bne_iff_ne, beq_iff_eq, decide_eq_true_eq] at hflags
                    rcases hflags with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨huv, hu1⟩, hv1⟩, hu2⟩, hv2⟩, hq2⟩, hqu⟩, hqv⟩, hf1⟩, hf2⟩, hk32⟩
                    subst hu1; subst hv1; subst hu2; subst hv2; subst hq2; subst hf1; subst hf2
                    obtain ⟨spB1, ckB1, bkB1, spB2, ckB2, bkB2,
                      spP1, ckP1, bkP1, spI1, ckI1, bkI1, dom1, spV1, tyV1, ckV1, bkV1,
                      spP2, ckP2, bkP2, spI2, ckI2, bkI2, dom2, spV2, tyV2, ckV2, bkV2,
                      spK, ckK, bkK, hR⟩ := matchShiftDiffRhs_spec hrhs
                    subst hR
                    exact ⟨huv, hqu, hqv, hk32,
                      spE, ckE, bkE, r1, spL, ckL, bkL,
                      spB1, ckB1, bkB1, spB2, ckB2, bkB2,
                      spP1, ckP1, bkP1, spI1, ckI1, bkI1, dom1, spV1, tyV1, ckV1, bkV1,
                      spP2, ckP2, bkP2, spI2, ckI2, bkI2, dom2, spV2, tyV2, ckV2, bkV2,
                      spK, ckK, bkK, spF, ckF, bkF, ed2, spVq, tyVq, ckVq, bkVq, rfl⟩
                  · cases h

private def evalTypedStmtFast (fuel : Nat) (ctx : EvalCtx) (m : Mem) (s : TypedDynStmt) : EvalCtx × Mem :=
  if 7 ≤ fuel then
    match matchShiftDiffForEdge s with
    | some sp =>
      if (ctx.lay.pools.find? (fun pd => pd.poolName == sp.baseDom)).isNone then
        match topologyOfDom ctx.prog.env sp.edgeDom, ctx.lay.findCol ("field." ++ sp.fld) with
        | some topo, some col =>
          if topo.space.wf && col.seg == .state && col.elemBytes == 4 &&
             topo.space.card ≤ col.card &&
             col.off + 4 * topo.space.card ≤ m.state.size &&
             col.off + 4 * topo.space.card ≤ ctx.mPrev.state.size then
            let finalSt := fluxShiftDiffState topo col.off sp.k ctx.mPrev.state m.state
            (ctx, { m with state := finalSt })
          else evalTypedStmt fuel ctx m s
        | _, _ => evalTypedStmt fuel ctx m s
      else evalTypedStmt fuel ctx m s
    | none => evalTypedStmt fuel ctx m s
  else evalTypedStmt fuel ctx m s

theorem evalTypedExpr_lit_i32_eq (f : Nat) (ctx : EvalCtx) (m : Mem) sp ck bk k (hk : k < 32) :
    evalTypedExpr (f + 1) ctx m (.lit sp .i32 ck bk k) = (.intV (Int.ofNat k), m) := by
  have heq : evalTypedExpr (f + 1) ctx m (.lit sp .i32 ck bk k) = (.intV (maskDeclInt .i32 (k : Int)), m) := rfl
  rw [heq]
  have hm : maskDeclInt .i32 (k : Int) = (k : Int) := by
    simp only [maskDeclInt]
    have hlt : ((k : Int).emod (2 ^ 32 : Int)) = (k : Int) := Int.emod_eq_of_lt (by omega) (by omega)
    rw [hlt]; split <;> omega
  rw [hm]; rfl

theorem evalTypedExpr_var_local_eq {f : Nat} {ctx : EvalCtx} {m : Mem} {sp ty ck bk nm val}
    (h : ctx.findLocal nm = some val) :
    evalTypedExpr (f + 1) ctx m (.var sp ty ck bk nm) = (val, m) := by
  have heq : evalTypedExpr (f + 1) ctx m (.var sp ty ck bk nm) =
      match ctx.findLocal nm with
      | some v => (v, m)
      | none =>
          match ctx.prog.env.findVariant nm with
          | some (enm, none) =>
              match lookupTypeDeclSoa ctx.types enm with
              | some (.enumT vs) =>
                  let tag := vs.findIdx (fun (pr : String × Option DeclTy) => pr.1 == nm)
                  (.enumV tag none, m)
              | _ => (.intV 0, m)
          | _ => (.intV 0, m) := rfl
  rw [heq, h]

theorem evalTypedExpr_indexGet_eq (f : Nat) (ctx : EvalCtx) (m : Mem) sp ty ck bk base dom idxE :
    evalTypedExpr (f + 1) ctx m (.indexGet sp ty ck bk base dom idxE) =
      let (vi, m1) := evalTypedExpr f (ctx.childHold "i") m idxE
      (readIndexed ctx.types ctx.prog.env ctx.lay (if ctx.inPrev then ctx.mPrev else m1) ("field." ++ base) dom ty vi.asInt, m1) := rfl

theorem evalTypedExpr_prev_eq (f : Nat) (ctx : EvalCtx) (m : Mem) sp ty ck bk a :
    evalTypedExpr (f + 1) ctx m (.unop sp ty ck bk .prev a) =
      ((evalTypedExpr f { ctx.childHold "a" with inPrev := true } m a).1, m) := rfl

theorem evalTypedExpr_binop_eq (f : Nat) (ctx : EvalCtx) (m : Mem) sp ty ck bk op a b :
    evalTypedExpr (f + 1) ctx m (.binop sp ty ck bk op a b) =
      let (va, m1) := evalTypedExpr f (ctx.childHold "l") m a
      let (vb, m2) := evalTypedExpr f (ctx.childHold "r") m1 b
      (evalBinOp op ty va vb, m2) := rfl

private theorem evalTypedStmt_letS_eq (f : Nat) (ctx : EvalCtx) (m : Mem) sp ck bk x rhs :
    evalTypedStmt (f + 1) ctx m (.letS sp ck bk x rhs) =
      let (v, m1) := evalTypedExpr f (ctx.childHold "rhs") m rhs
      (ctx.pushLocal x v, m1) := rfl

private theorem evalTypedStmt_flux_eq (f : Nat) (ctx : EvalCtx) (m : Mem) sp ck bk field u v ed fty amt :
    evalTypedStmt (f + 1) ctx m (.flux sp ck bk field u v ed fty amt) =
      let (va, m1) := evalTypedExpr f (ctx.childHold "rhs") m amt
      let iu := ((ctx.findLocal u).getD (.intV 0)).asInt.natAbs
      let iv := ((ctx.findLocal v).getD (.intV 0)).asInt.natAbs
      let pfx := "field." ++ field
      let oldU := readSoaVal 16 ctx.types ctx.lay m1 pfx fty iu
      let oldV := readSoaVal 16 ctx.types ctx.lay m1 pfx fty iv
      let m2 := writeSoaVal 16 ctx.types ctx.lay m1 pfx fty iu (evalBinOp .sub fty oldU va)
      (ctx, writeSoaVal 16 ctx.types ctx.lay m2 pfx fty iv (evalBinOp .add fty oldV va)) := rfl

private theorem evalTypedStmt_forEdge_eq (f : Nat) (ctx : EvalCtx) (m : Mem) sp ck bk u v edgeDom baseDom r1 body :
    evalTypedStmt (f + 1) ctx m (.forEdge sp ck bk u v edgeDom baseDom r1 body) =
      let rawEdges := match topologyOfDom ctx.prog.env edgeDom with
        | some topo => edgeList topo.space topo.radius topo.boundary
        | none => []
      let eCard := max 1 rawEdges.length
      let poolOpt := ctx.lay.pools.find? (fun pd => pd.poolName == baseDom)
      let (mFinal, _) := rawEdges.foldl (fun (cm, eIdx) (iu, iv) =>
        let activeOk := match poolOpt with
          | some pd => readBitset ctx.lay cm pd.activeMaskCol iu && readBitset ctx.lay cm pd.activeMaskCol iv
          | none => true
        if activeOk then
          let bodyCtx := { (ctx.pushLocal u (.intV (Int.ofNat iu))).pushLocal v (.intV (Int.ofNat iv)) with
                           loopFlatIdx := ctx.loopFlatIdx * eCard + eIdx }
          let (_, cm', _) := body.foldl (fun (c0, mm, si) st =>
            let (c1, mm1) := evalTypedStmt f (c0.childHold ("s" ++ toString si)) mm st
            ({ c1 with holdPath := c0.holdPath }, mm1, si + 1)) (bodyCtx, cm, 0)
          (cm', eIdx + 1)
        else
          (cm, eIdx + 1)) (m, 0)
      (ctx, mFinal) := rfl

private theorem prod_let_fst {α β γ : Type} (p : α × β) (f : α → γ) :
    (let (a, _) := p; f a) = f p.1 := by
  cases p; rfl

private theorem foldl_two_stmts_snd (f : Nat) (ctx : EvalCtx) (m : Mem) (s0 s1 : TypedDynStmt) :
    ([s0, s1].foldl (fun (st3 : EvalCtx × Mem × Nat) st =>
      let p := evalTypedStmt f (st3.1.childHold ("s" ++ toString st3.2.2)) st3.2.1 st
      ({ p.1 with holdPath := st3.1.holdPath }, p.2, st3.2.2 + 1)) (ctx, m, 0)).2.1 =
    (let p1 := evalTypedStmt f (ctx.childHold "s0") m s0
     evalTypedStmt f ({ p1.1 with holdPath := ctx.holdPath }.childHold "s1") p1.2 s1).2 := by
  simp only [List.foldl_cons, List.foldl_nil]
  have hs0 : "s" ++ toString (0 : Nat) = "s0" := rfl
  have hs1 : "s" ++ toString (0 + 1 : Nat) = "s1" := rfl
  rw [hs0, hs1]

private theorem evalTypedStmt_forEdge_eq_fst (f : Nat) (ctx : EvalCtx) (m : Mem) sp ck bk u v edgeDom baseDom r1 body :
    evalTypedStmt (f + 1) ctx m (.forEdge sp ck bk u v edgeDom baseDom r1 body) =
      let rawEdges := match topologyOfDom ctx.prog.env edgeDom with
        | some topo => edgeList topo.space topo.radius topo.boundary
        | none => []
      let eCard := max 1 rawEdges.length
      let poolOpt := ctx.lay.pools.find? (fun pd => pd.poolName == baseDom)
      (ctx, (rawEdges.foldl (fun (acc : Mem × Nat) (e : Nat × Nat) =>
        let activeOk := match poolOpt with
          | some pd => readBitset ctx.lay acc.1 pd.activeMaskCol e.1 && readBitset ctx.lay acc.1 pd.activeMaskCol e.2
          | none => true
        if activeOk then
          let bodyCtx := { (ctx.pushLocal u (.intV (Int.ofNat e.1))).pushLocal v (.intV (Int.ofNat e.2)) with
                           loopFlatIdx := ctx.loopFlatIdx * eCard + acc.2 }
          let cm' := (body.foldl (fun (st3 : EvalCtx × Mem × Nat) st =>
            let p := evalTypedStmt f (st3.1.childHold ("s" ++ toString st3.2.2)) st3.2.1 st
            ({ p.1 with holdPath := st3.1.holdPath }, p.2, st3.2.2 + 1)) (bodyCtx, acc.1, 0)).2.1
          (cm', acc.2 + 1)
        else
          (acc.1, acc.2 + 1)) (m, 0)).1) := by
  rw [evalTypedStmt_forEdge_eq]

private theorem shiftDiff_let_step (fuel' : Nat) (bCtx : EvalCtx) (cm : Mem)
    (spL : Span) (ckL : ClockId) (bkL : BlanketScope) (q u v fld : String) (k : Nat)
    (spB1 : Span) (ckB1 : ClockId) (bkB1 : BlanketScope)
    (spB2 : Span) (ckB2 : ClockId) (bkB2 : BlanketScope)
    (spP1 : Span) (ckP1 : ClockId) (bkP1 : BlanketScope)
    (spI1 : Span) (ckI1 : ClockId) (bkI1 : BlanketScope) (dom1 : String)
    (spV1 : Span) (tyV1 : DeclTy) (ckV1 : ClockId) (bkV1 : BlanketScope)
    (spP2 : Span) (ckP2 : ClockId) (bkP2 : BlanketScope)
    (spI2 : Span) (ckI2 : ClockId) (bkI2 : BlanketScope) (dom2 : String)
    (spV2 : Span) (tyV2 : DeclTy) (ckV2 : ClockId) (bkV2 : BlanketScope)
    (spK : Span) (ckK : ClockId) (bkK : BlanketScope)
    (col : SoaColumn) (iu iv : Nat)
    (hcol : bCtx.lay.findCol ("field." ++ fld) = some col)
    (hseg : col.seg = .state) (heb : col.elemBytes = 4) (hk32 : k < 32)
    (hiu_c : iu < col.card) (hiv_c : iv < col.card)
    (hinPU : col.off + 4 * iu + 4 ≤ bCtx.mPrev.state.size)
    (hinPV : col.off + 4 * iv + 4 ≤ bCtx.mPrev.state.size)
    (hlocU : bCtx.findLocal u = some (.intV (Int.ofNat iu)))
    (hlocV : bCtx.findLocal v = some (.intV (Int.ofNat iv))) :
    evalTypedStmt (fuel' + 6) (bCtx.childHold "s0") cm
      (.letS spL ckL bkL q (.binop spB1 .i32 ckB1 bkB1 .shr
        (.binop spB2 .i32 ckB2 bkB2 .sub
          (.unop spP1 .i32 ckP1 bkP1 .prev (.indexGet spI1 .i32 ckI1 bkI1 fld dom1 (.var spV1 tyV1 ckV1 bkV1 u)))
          (.unop spP2 .i32 ckP2 bkP2 .prev (.indexGet spI2 .i32 ckI2 bkI2 fld dom2 (.var spV2 tyV2 ckV2 bkV2 v))))
        (.lit spK .i32 ckK bkK k))) =
      ((bCtx.childHold "s0").pushLocal q
        (.intV ((readI32BytesDecl bCtx.mPrev.state (col.off + 4 * iu) -
                 readI32BytesDecl bCtx.mPrev.state (col.off + 4 * iv)) >>> Int32.ofNat k).toInt), cm) := by
  have hiu_abs : (Int.ofNat iu).natAbs = iu := rfl
  have hiv_abs : (Int.ofNat iv).natAbs = iv := rfl
  have hiu_in : (0 : Int) ≤ Int.ofNat iu ∧ iu < col.card := ⟨Int.natCast_nonneg iu, hiu_c⟩
  have hiv_in : (0 : Int) ≤ Int.ofNat iv ∧ iv < col.card := ⟨Int.natCast_nonneg iv, hiv_c⟩
  rw [evalTypedStmt_letS_eq, evalTypedExpr_binop_eq, evalTypedExpr_binop_eq,
      evalTypedExpr_prev_eq, evalTypedExpr_indexGet_eq,
      evalTypedExpr_var_local_eq (val := .intV (Int.ofNat iu))
        (h := by simpa [EvalCtx.findLocal, EvalCtx.childHold] using hlocU)]
  dsimp only
  rw [evalTypedExpr_prev_eq, evalTypedExpr_indexGet_eq,
      evalTypedExpr_var_local_eq (val := .intV (Int.ofNat iv))
        (h := by simpa [EvalCtx.findLocal, EvalCtx.childHold] using hlocV)]
  dsimp only
  rw [evalTypedExpr_lit_i32_eq _ _ _ _ _ _ _ hk32]
  dsimp only [DeclVal.asInt, EvalCtx.childHold, EvalCtx.pushLocal]
  have hru : readIndexed bCtx.types bCtx.prog.env bCtx.lay bCtx.mPrev ("field." ++ fld) dom1 .i32 (Int.ofNat iu) =
      .intV (readI32BytesDecl bCtx.mPrev.state (col.off + 4 * iu)).toInt := by
    unfold readIndexed
    simp only [hcol, hiu_abs, hiu_in, and_self, ↓reduceIte]
    exact readSoaI32_eq_bytes hcol hseg heb hinPU
  have hrv : readIndexed bCtx.types bCtx.prog.env bCtx.lay bCtx.mPrev ("field." ++ fld) dom2 .i32 (Int.ofNat iv) =
      .intV (readI32BytesDecl bCtx.mPrev.state (col.off + 4 * iv)).toInt := by
    unfold readIndexed
    simp only [hcol, hiv_abs, hiv_in, and_self, ↓reduceIte]
    exact readSoaI32_eq_bytes hcol hseg heb hinPV
  simp only [↓reduceIte, hru, hrv, evalBinOp, DeclVal.asInt, evalIntBinOp_i32_sub, evalIntBinOp_i32_shr _ k hk32]

private theorem shiftDiff_flux_step (fuel' : Nat) (bCtx : EvalCtx) (cm : Mem)
    (spF : Span) (ckF : ClockId) (bkF : BlanketScope) (fld u v ed2 q : String)
    (spVq : Span) (tyVq : DeclTy) (ckVq : ClockId) (bkVq : BlanketScope)
    (col : SoaColumn) (k iu iv : Nat) (dq : Int32)
    (hcol : bCtx.lay.findCol ("field." ++ fld) = some col)
    (hseg : col.seg = .state) (heb : col.elemBytes = 4)
    (hinU : col.off + 4 * iu + 4 ≤ cm.state.size)
    (hinV : col.off + 4 * iv + 4 ≤ cm.state.size)
    (hqu : q ≠ u) (hqv : q ≠ v)
    (hlocU : bCtx.findLocal u = some (.intV (Int.ofNat iu)))
    (hlocV : bCtx.findLocal v = some (.intV (Int.ofNat iv)))
    (hdq : dq = (readI32BytesDecl bCtx.mPrev.state (col.off + 4 * iu) -
                 readI32BytesDecl bCtx.mPrev.state (col.off + 4 * iv)) >>> Int32.ofNat k) :
    (evalTypedStmt (fuel' + 6)
      ({ (bCtx.childHold "s0").pushLocal q (.intV dq.toInt) with holdPath := bCtx.holdPath }.childHold "s1") cm
      (.flux spF ckF bkF fld u v ed2 .i32 (.var spVq tyVq ckVq bkVq q))).2 =
      { cm with state := edgeShiftDiffStep bCtx.mPrev.state cm.state col.off k iu iv } := by
  have hne_qu : (q == u) = false := beq_false_of_ne hqu
  have hne_qv : (q == v) = false := beq_false_of_ne hqv
  have hiu_abs : (Int.ofNat iu).natAbs = iu := rfl
  have hiv_abs : (Int.ofNat iv).natAbs = iv := rfl
  rw [evalTypedStmt_flux_eq,
      evalTypedExpr_var_local_eq (val := .intV dq.toInt)
        (h := by simp [EvalCtx.findLocal, EvalCtx.childHold, EvalCtx.pushLocal])]
  dsimp only
  have hfU : ({ (bCtx.childHold "s0").pushLocal q (.intV dq.toInt) with holdPath := bCtx.holdPath }.childHold "s1").findLocal u =
      some (.intV (Int.ofNat iu)) := by
    simpa [EvalCtx.findLocal, EvalCtx.childHold, EvalCtx.pushLocal, hne_qu] using hlocU
  have hfV : ({ (bCtx.childHold "s0").pushLocal q (.intV dq.toInt) with holdPath := bCtx.holdPath }.childHold "s1").findLocal v =
      some (.intV (Int.ofNat iv)) := by
    simpa [EvalCtx.findLocal, EvalCtx.childHold, EvalCtx.pushLocal, hne_qv] using hlocV
  rw [hfU, hfV]
  dsimp only [Option.getD_some, DeclVal.asInt, EvalCtx.childHold, EvalCtx.pushLocal]
  rw [hiu_abs, hiv_abs,
      readSoaI32_eq_bytes hcol hseg heb hinU,
      readSoaI32_eq_bytes hcol hseg heb hinV]
  have hsubU : evalBinOp .sub .i32 (.intV (readI32BytesDecl cm.state (col.off + 4 * iu)).toInt) (.intV dq.toInt) =
      .intV (readI32BytesDecl cm.state (col.off + 4 * iu) - dq).toInt := by
    simp only [evalBinOp, DeclVal.asInt, evalIntBinOp_i32_sub]
  have haddV : evalBinOp .add .i32 (.intV (readI32BytesDecl cm.state (col.off + 4 * iv)).toInt) (.intV dq.toInt) =
      .intV (readI32BytesDecl cm.state (col.off + 4 * iv) + dq).toInt := by
    simp only [evalBinOp, DeclVal.asInt, evalIntBinOp_i32_add]
  rw [hsubU, haddV, writeSoaI32_eq_bytes _ hcol hseg heb hinU]
  have hst1Sz : (writeI32BytesDecl cm.state (col.off + 4 * iu) (readI32BytesDecl cm.state (col.off + 4 * iu) - dq)).size = cm.state.size :=
    writeI32BytesDecl_size _ _ _
  have hinV1 : col.off + 4 * iv + 4 ≤ (writeI32BytesDecl cm.state (col.off + 4 * iu) (readI32BytesDecl cm.state (col.off + 4 * iu) - dq)).size := by omega
  rw [writeSoaI32_eq_bytes _ hcol hseg heb hinV1]
  subst hdq
  rfl

private theorem shiftDiff_fold_eq (fuel' : Nat) (ctx : EvalCtx) (topo : Topology) (col : SoaColumn)
    (u v : String) (k : Nat) (s0 s1 : TypedDynStmt)
    (hstep : ∀ (cm : Mem) (eIdx iu iv : Nat),
      iu < topo.space.card → iv < topo.space.card →
      col.off + 4 * topo.space.card ≤ cm.state.size →
      ([s0, s1].foldl (fun (st3 : EvalCtx × Mem × Nat) st =>
        let p := evalTypedStmt (fuel' + 6) (st3.1.childHold ("s" ++ toString st3.2.2)) st3.2.1 st
        ({ p.1 with holdPath := st3.1.holdPath }, p.2, st3.2.2 + 1))
        ({ (ctx.pushLocal u (.intV (Int.ofNat iu))).pushLocal v (.intV (Int.ofNat iv)) with
           loopFlatIdx := ctx.loopFlatIdx * max 1 (edgeList topo.space topo.radius topo.boundary).length + eIdx },
         cm, 0)).2.1 =
      { cm with state := edgeShiftDiffStep ctx.mPrev.state cm.state col.off k iu iv }) :
    ∀ (es : List (Nat × Nat)) (cm : Mem) (eIdx : Nat),
      col.off + 4 * topo.space.card ≤ cm.state.size →
      (∀ e ∈ es, e.1 < topo.space.card ∧ e.2 < topo.space.card) →
      (es.foldl (fun (acc : Mem × Nat) (e : Nat × Nat) =>
        let bodyCtx := { (ctx.pushLocal u (.intV (Int.ofNat e.1))).pushLocal v (.intV (Int.ofNat e.2)) with
                         loopFlatIdx := ctx.loopFlatIdx * max 1 (edgeList topo.space topo.radius topo.boundary).length + acc.2 }
        let cm' := ([s0, s1].foldl (fun (st3 : EvalCtx × Mem × Nat) st =>
          let p := evalTypedStmt (fuel' + 6) (st3.1.childHold ("s" ++ toString st3.2.2)) st3.2.1 st
          ({ p.1 with holdPath := st3.1.holdPath }, p.2, st3.2.2 + 1)) (bodyCtx, acc.1, 0)).2.1
        (cm', acc.2 + 1)) (cm, eIdx)).1 =
      { cm with state := es.foldl (fun s (e : Nat × Nat) => edgeShiftDiffStep ctx.mPrev.state s col.off k e.1 e.2) cm.state } := by
  intro es
  induction es with
  | nil => intro cm _ _ _; cases cm; rfl
  | cons e rest ih =>
    intro cm eIdx hcmSz hall
    rcases e with ⟨iu, iv⟩
    have ⟨hiu, hiv⟩ := hall (iu, iv) List.mem_cons_self
    rw [List.foldl_cons, List.foldl_cons]
    dsimp only
    rw [hstep cm eIdx iu iv hiu hiv hcmSz]
    exact ih _ (eIdx + 1) (by simp only [edgeShiftDiffStep_size]; exact hcmSz)
      (fun w hw => hall w (List.mem_cons_of_mem (iu, iv) hw))

@[csimp] theorem evalTypedStmt_fast : evalTypedStmt = evalTypedStmtFast := by
  funext fuel ctx m s
  unfold evalTypedStmtFast
  by_cases h7 : 7 ≤ fuel
  · obtain ⟨fuel', rfl⟩ : ∃ f', fuel = f' + 7 := ⟨fuel - 7, by omega⟩
    simp only [h7, ↓reduceIte]
    cases hm : matchShiftDiffForEdge s with
    | none => rfl
    | some sp =>
      dsimp only
      by_cases hpool : (ctx.lay.pools.find? (fun pd => pd.poolName == sp.baseDom)).isNone = true
      · simp only [hpool, ↓reduceIte]
        cases htopo : topologyOfDom ctx.prog.env sp.edgeDom with
        | none => rfl
        | some topo =>
          cases hcol : ctx.lay.findCol ("field." ++ sp.fld) with
          | none => rfl
          | some col =>
            dsimp only
            by_cases hok : (topo.space.wf && col.seg == .state && col.elemBytes == 4 &&
               topo.space.card ≤ col.card &&
               col.off + 4 * topo.space.card ≤ m.state.size &&
               col.off + 4 * topo.space.card ≤ ctx.mPrev.state.size) = true
            · simp only [hok, ↓reduceIte]
              obtain ⟨huv, hqu, hqv, hk32,
                spE, ckE, bkE, r1, spL, ckL, bkL,
                spB1, ckB1, bkB1, spB2, ckB2, bkB2,
                spP1, ckP1, bkP1, spI1, ckI1, bkI1, dom1, spV1, tyV1, ckV1, bkV1,
                spP2, ckP2, bkP2, spI2, ckI2, bkI2, dom2, spV2, tyV2, ckV2, bkV2,
                spK, ckK, bkK, spF, ckF, bkF, ed2, spVq, tyVq, ckVq, bkVq, hs⟩ :=
                matchShiftDiffForEdge_spec hm
              subst hs
              simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hok
              rcases hok with ⟨⟨⟨⟨⟨hwf, hseg⟩, heb⟩, hcard⟩, hmSz⟩, hprevSz⟩
              have hpoolNone : ctx.lay.pools.find? (fun pd => pd.poolName == sp.baseDom) = none := by
                cases hp : ctx.lay.pools.find? (fun pd => pd.poolName == sp.baseDom) with
                | none => rfl
                | some _ => rw [hp] at hpool; cases hpool
              rw [fluxShiftDiffState_eq, evalTypedStmt_forEdge_eq_fst]
              simp only [htopo, hpoolNone, ↓reduceIte]
              have hne_vu : (sp.v == sp.u) = false := beq_false_of_ne (Ne.symm huv)
              have hstep : ∀ (cm : Mem) (eIdx iu iv : Nat),
                  iu < topo.space.card → iv < topo.space.card →
                  col.off + 4 * topo.space.card ≤ cm.state.size →
                  ([TypedDynStmt.letS spL ckL bkL sp.q (.binop spB1 .i32 ckB1 bkB1 .shr
                      (.binop spB2 .i32 ckB2 bkB2 .sub
                        (.unop spP1 .i32 ckP1 bkP1 .prev (.indexGet spI1 .i32 ckI1 bkI1 sp.fld dom1 (.var spV1 tyV1 ckV1 bkV1 sp.u)))
                        (.unop spP2 .i32 ckP2 bkP2 .prev (.indexGet spI2 .i32 ckI2 bkI2 sp.fld dom2 (.var spV2 tyV2 ckV2 bkV2 sp.v))))
                      (.lit spK .i32 ckK bkK sp.k)),
                    TypedDynStmt.flux spF ckF bkF sp.fld sp.u sp.v ed2 .i32 (.var spVq tyVq ckVq bkVq sp.q)].foldl
                    (fun (st3 : EvalCtx × Mem × Nat) st =>
                      let p := evalTypedStmt (fuel' + 6) (st3.1.childHold ("s" ++ toString st3.2.2)) st3.2.1 st
                      ({ p.1 with holdPath := st3.1.holdPath }, p.2, st3.2.2 + 1))
                    ({ (ctx.pushLocal sp.u (.intV (Int.ofNat iu))).pushLocal sp.v (.intV (Int.ofNat iv)) with
                       loopFlatIdx := ctx.loopFlatIdx * max 1 (edgeList topo.space topo.radius topo.boundary).length + eIdx },
                     cm, 0)).2.1 =
                  { cm with state := edgeShiftDiffStep ctx.mPrev.state cm.state col.off sp.k iu iv } := by
                intro cm eIdx iu iv hiu hiv hcmSz
                let bCtx : EvalCtx :=
                  { (ctx.pushLocal sp.u (.intV (Int.ofNat iu))).pushLocal sp.v (.intV (Int.ofNat iv)) with
                    loopFlatIdx := ctx.loopFlatIdx * max 1 (edgeList topo.space topo.radius topo.boundary).length + eIdx }
                have hlu : bCtx.findLocal sp.u = some (.intV (Int.ofNat iu)) := by
                  simp [bCtx, EvalCtx.findLocal, EvalCtx.pushLocal, hne_vu]
                have hlv : bCtx.findLocal sp.v = some (.intV (Int.ofNat iv)) := by
                  simp [bCtx, EvalCtx.findLocal, EvalCtx.pushLocal]
                have hprevEq : bCtx.mPrev = ctx.mPrev := rfl
                rw [foldl_two_stmts_snd]
                rw [shiftDiff_let_step fuel' bCtx cm spL ckL bkL sp.q sp.u sp.v sp.fld sp.k
                    spB1 ckB1 bkB1 spB2 ckB2 bkB2 spP1 ckP1 bkP1 spI1 ckI1 bkI1 dom1 spV1 tyV1 ckV1 bkV1
                    spP2 ckP2 bkP2 spI2 ckI2 bkI2 dom2 spV2 tyV2 ckV2 bkV2 spK ckK bkK col iu iv
                    hcol hseg heb hk32 (by omega) (by omega) (by rw [hprevEq]; omega) (by rw [hprevEq]; omega) hlu hlv]
                exact shiftDiff_flux_step fuel' bCtx cm spF ckF bkF sp.fld sp.u sp.v ed2 sp.q spVq tyVq ckVq bkVq
                    col sp.k iu iv _ hcol hseg heb (by omega) (by omega) hqu hqv hlu hlv rfl
              have hallEdges : ∀ e ∈ edgeList topo.space topo.radius topo.boundary,
                  e.1 < topo.space.card ∧ e.2 < topo.space.card := by
                intro e he; rcases e with ⟨iu, iv⟩
                exact edgeList_in_bounds topo.space topo.radius topo.boundary hwf iu iv he
              have hfold := shiftDiff_fold_eq fuel' ctx topo col sp.u sp.v sp.k _ _ hstep
                (edgeList topo.space topo.radius topo.boundary) m 0 hmSz hallEdges
              have hfnEq : (fun s (iu, iv) => edgeShiftDiffStep ctx.mPrev.state s col.off sp.k iu iv) =
                  (fun s (e : Nat × Nat) => edgeShiftDiffStep ctx.mPrev.state s col.off sp.k e.1 e.2) := by
                funext s ⟨iu, iv⟩; rfl
              rw [hfnEq]
              exact congrArg (Prod.mk ctx) hfold
            · simp only [hok, Bool.false_eq_true, ↓reduceIte]
      · simp only [hpool, Bool.false_eq_true, ↓reduceIte]
  · simp only [h7, ↓reduceIte]

/-- Evaluate whether a declared clock fires on `tick` (`@1x/@4x/@16x/@64x`, `delay(d)`,
    and `when(cond)` over `field`, `channel`, `clock`, or `entity`!). -/
def clockFiresAtFuel (env : ElabEnv) (types : List TypeDecl) (lay : SoaLayout) (m : Mem) (tick : Nat) :
    Nat → ClockId → Bool
  | 0, _ => false
  | _, .always => true
  | fuel' + 1, .clk nm =>
      match env.findClock nm with
      | some .rate1x => true
      | some .rate4x => tick % 4 == 0
      | some .rate16x => tick % 16 == 0
      | some .rate64x => tick % 64 == 0
      | some (.delayClock d) => tick ≥ d
      | some (.whenClock condVar) =>
          match env.findField condVar with
          | some fi => (readSoaVal 16 types lay m ("field." ++ condVar) fi.ty 0).asBool
          | none =>
              match lay.channels.find? (fun cd => cd.chanName == condVar) with
              | some cd => readColU32 lay m cd.countCol 0 > 0
              | none =>
                  match env.findClock condVar with
                  | some _ => clockFiresAtFuel env types lay m tick fuel' (.clk condVar)
                  | none =>
                      match env.findEntity condVar with
                      | some ei =>
                          match lay.pools.find? (fun pd => pd.poolName == ei.dom) with
                          | some pd => readColU32 lay m pd.countCol 0 > 0
                          | none =>
                              match ei.fields.head? with
                              | some (fnm, fty) =>
                                  (readSoaVal 16 types lay m ("entity." ++ condVar ++ "." ++ fnm) fty 0).asBool
                              | none => false
                      | none => false
      | none => true

def clockFiresAt (env : ElabEnv) (types : List TypeDecl) (lay : SoaLayout) (m : Mem) (tick : Nat)
    (cid : ClockId) : Bool :=
  clockFiresAtFuel env types lay m tick 16 cid

/-- Traverse an expression tree and refresh EVERY statically-allocated `hold` shadow slot
    keyed by `ctx.holdPath` (`HoldSlotDesc.structKey`), preserving local bindings across
    `letE`, `matchE` (variant payload), `repeatE` (running acc), and `foldE` (running acc + var)! -/
def refreshHoldExpr (fuel : Nat) (ctx : EvalCtx) (tick : Nat) (forceAll : Bool) :
    Nat → Mem → TypedExpr → Mem
  | 0, cm, _ => cm
  | d + 1, cm, e =>
      match e with
      | .lit _ _ _ _ _ | .boolLit _ _ _ _ | .strLit _ _ _ _ | .var _ _ _ _ _ | .sliceAll _ _ _ _ _ _ _ => cm
      | .unop _ ty _ _ .hold inner =>
          -- Refresh any nested `hold`s inside `inner` first, then refresh this slot!
          let cm0 := refreshHoldExpr fuel (ctx.childHold "a") tick forceAll d cm inner
          if forceAll || clockFiresAt ctx.prog.env ctx.types ctx.lay cm0 tick inner.clk then
            match ctx.lay.findHoldSlotByKey ctx.holdPath with
            | some slot =>
                let idx := ctx.loopFlatIdx % max 1 slot.card
                let (v, _) := evalTypedExpr fuel (ctx.childHold "a") cm0 inner
                writeSoaVal 16 ctx.types ctx.lay cm0 slot.colPrefix ty idx v
            | none => cm0
          else cm0
      | .unop _ _ _ _ _ a => refreshHoldExpr fuel (ctx.childHold "a") tick forceAll d cm a
      | .vec3Lit _ _ _ _ x y z =>
          let m1 := refreshHoldExpr fuel (ctx.childHold "x") tick forceAll d cm x
          let m2 := refreshHoldExpr fuel (ctx.childHold "y") tick forceAll d m1 y
          refreshHoldExpr fuel (ctx.childHold "z") tick forceAll d m2 z
      | .binop _ _ _ _ _ a b =>
          let m1 := refreshHoldExpr fuel (ctx.childHold "l") tick forceAll d cm a
          refreshHoldExpr fuel (ctx.childHold "r") tick forceAll d m1 b
      | .call _ _ _ _ _ args =>
          let (mFinal, _) := args.foldl (fun (acc, ai) a =>
            (refreshHoldExpr fuel (ctx.childHold ("arg" ++ toString ai)) tick forceAll d acc a, ai + 1)) (cm, 0)
          mFinal
      | .indexGet _ _ _ _ _ _ i | .entityField _ _ _ _ _ _ i _ | .fieldGet _ _ _ _ i _ =>
          refreshHoldExpr fuel (ctx.childHold "i") tick forceAll d cm i
      | .indexGet2 _ _ _ _ _ _ _ i1 i2 | .entityField2 _ _ _ _ _ _ _ i1 i2 _ =>
          let m1 := refreshHoldExpr fuel (ctx.childHold "i1") tick forceAll d cm i1
          refreshHoldExpr fuel (ctx.childHold "i2") tick forceAll d m1 i2
      | .letE _ _ _ _ x v b =>
          let m1 := refreshHoldExpr fuel (ctx.childHold "v") tick forceAll d cm v
          let (vv, _) := evalTypedExpr fuel (ctx.childHold "v") m1 v
          refreshHoldExpr fuel ((ctx.childHold "b").pushLocal x vv) tick forceAll d m1 b
      | .ifE _ _ _ _ c t f =>
          let m1 := refreshHoldExpr fuel (ctx.childHold "c") tick forceAll d cm c
          let m2 := refreshHoldExpr fuel (ctx.childHold "t") tick forceAll d m1 t
          refreshHoldExpr fuel (ctx.childHold "e") tick forceAll d m2 f
      | .matchE _ _ _ _ s arms =>
          let m1 := refreshHoldExpr fuel (ctx.childHold "s") tick forceAll d cm s
          let (vs, _) := evalTypedExpr fuel (ctx.childHold "s") m1 s
          let (mFinal, _) := arms.foldl (fun (acc, ai) (pat, ae) =>
            let armBase := ctx.childHold ("arm" ++ toString ai)
            let armCtx := match pat with
              | .variant vnm (some bnm) =>
                  match vs with
                  | .enumV tag (some pv) =>
                      let matchesTag : Bool := match ctx.prog.env.findVariant vnm with
                        | some (enm, _) =>
                            match lookupTypeDeclSoa ctx.types enm with
                            | some (.enumT evs) => evs.findIdx (fun p => p.1 == vnm) == tag
                            | _ => false
                        | none => false
                      if matchesTag then armBase.pushLocal bnm pv
                      else
                        let dty := match ctx.prog.env.findVariant vnm with
                          | some (_, some pty) => pty | _ => .i32
                        armBase.pushLocal bnm (defaultDeclVal 8 ctx.types dty)
                  | _ =>
                      let dty := match ctx.prog.env.findVariant vnm with
                        | some (_, some pty) => pty | _ => .i32
                      armBase.pushLocal bnm (defaultDeclVal 8 ctx.types dty)
              | _ => armBase
            (refreshHoldExpr fuel armCtx tick forceAll d acc ae, ai + 1)) (m1, 0)
          mFinal
      | .repeatE _ _ _ _ maxK acc i b =>
          let m1 := refreshHoldExpr fuel (ctx.childHold "i") tick forceAll d cm i
          let (vi, _) := evalTypedExpr fuel (ctx.childHold "i") m1 i
          let bCtx := ctx.childHold "b"
          let (_, mFinal) := (List.range (max 1 maxK)).foldl (fun (curAcc, mm) _ =>
            let iterCtx := bCtx.pushLocal acc curAcc
            let mm1 := refreshHoldExpr fuel iterCtx tick forceAll d mm b
            let (nextAcc, _) := evalTypedExpr fuel iterCtx mm1 b
            (nextAcc, mm1)) (vi, m1)
          mFinal
      | .foldE _ _ _ _ v dom acc i b =>
          let m1 := refreshHoldExpr fuel (ctx.childHold "i") tick forceAll d cm i
          let c := max 1 ((domainCardOf ctx.prog.env dom).getD 1)
          let (vi, _) := evalTypedExpr fuel (ctx.childHold "i") m1 i
          let bCtx := ctx.childHold "b"
          let (_, mFinal) := (List.range c).foldl (fun (curAcc, mm) idx =>
            let ctx' := { (bCtx.pushLocal v (.intV (Int.ofNat idx))).pushLocal acc curAcc with
                          loopFlatIdx := ctx.loopFlatIdx * c + idx }
            let mm1 := refreshHoldExpr fuel ctx' tick forceAll d mm b
            let (nextAcc, _) := evalTypedExpr fuel ctx' mm1 b
            (nextAcc, mm1)) (vi, m1)
          mFinal
      | .forExpr _ _ _ _ v dom b | .soacMap _ _ _ _ v dom b =>
          let c := max 1 ((domainCardOf ctx.prog.env dom).getD 1)
          let bCtx := ctx.childHold "b"
          (List.range c).foldl (fun mm idx =>
            let ctx' := { bCtx.pushLocal v (.intV (Int.ofNat idx)) with
                          loopFlatIdx := ctx.loopFlatIdx * c + idx }
            refreshHoldExpr fuel ctx' tick forceAll d mm b) cm
      | .soacReduce _ _ _ _ _ i s | .soacScan _ _ _ _ _ i s | .soacScatter _ _ _ _ _ _ i s =>
          let m1 := refreshHoldExpr fuel (ctx.childHold "i") tick forceAll d cm i
          refreshHoldExpr fuel (ctx.childHold "s") tick forceAll d m1 s

namespace HoldRefresh

/-- Empty subtrees have no slot to refresh. A depth limit is the same
    one as the evaluator's, independent of the user's loop extents. -/
def idle : Nat → TypedExpr → Bool
  | 0, _ => true
  | d+1, e =>
    match e with
    | .lit .. | .boolLit .. | .strLit .. | .var .. | .sliceAll .. => true
    | .unop _ _ _ _ .hold _ => false
    | .unop _ _ _ _ _ a | .indexGet _ _ _ _ _ _ a | .entityField _ _ _ _ _ _ a _
    | .fieldGet _ _ _ _ a _ | .soacMap _ _ _ _ _ _ a | .forExpr _ _ _ _ _ _ a => idle d a
    | .binop _ _ _ _ _ a b | .indexGet2 _ _ _ _ _ _ _ a b
    | .entityField2 _ _ _ _ _ _ _ a b _ | .letE _ _ _ _ _ a b
    | .soacReduce _ _ _ _ _ a b | .soacScan _ _ _ _ _ a b | .soacScatter _ _ _ _ _ _ a b =>
        idle d a && idle d b
    | .vec3Lit _ _ _ _ a b c | .ifE _ _ _ _ a b c => idle d a && idle d b && idle d c
    | .call _ _ _ _ _ args => args.all (idle d)
    | _ => false

private theorem fixed {α β : Type} (f : α → β → α) (x : α) (xs : List β)
    (h : ∀ a ∈ xs, f x a = x) : xs.foldl f x = x := by
  induction xs with
  | nil => rfl
  | cons a xs ih =>
    rw [List.foldl_cons,h a (List.mem_cons_self ..)]
    exact ih fun b hb => h b (List.mem_cons_of_mem a hb)

private theorem args_idle {α : Type} {p : α → Bool}
    (f : Mem × Nat → α → Mem × Nat) (xs : List α) (m : Mem) (i : Nat)
    (ok : xs.all p = true)
    (same : ∀ a, p a = true → ∀ j, (f (m,j) a).1 = m) :
    (xs.foldl f (m,i)).1 = m := by
  induction xs generalizing i with
  | nil => rfl
  | cons a xs ih =>
    simp only [List.all_cons, Bool.and_eq_true] at ok
    rw [List.foldl_cons, ← Prod.eta (f (m,i) a), same a ok.1]
    exact ih _ ok.2

set_option maxHeartbeats 700000 in
theorem idle_sound (fuel tick : Nat) (force : Bool) (d : Nat) (e : TypedExpr)
    (ok : idle d e = true) (ctx : EvalCtx) (m : Mem) :
    refreshHoldExpr fuel ctx tick force d m e = m := by
  induction d generalizing e ctx m with
  | zero => rfl
  | succ d ih =>
    cases e with
    | unop _ _ _ _ op a =>
      cases op <;> simp only [idle, refreshHoldExpr, Bool.false_eq_true] at ok ⊢ <;>
        first | contradiction | exact ih a ok _ _
    | forExpr | soacMap =>
      all_goals
        simp only [idle] at ok
        rw [refreshHoldExpr]
        exact fixed _ _ _ fun _ _ => ih _ ok _ _
    | call =>
      simp only [idle] at ok
      rw [refreshHoldExpr]
      exact args_idle _ _ _ _ ok fun arg ha _ => ih arg ha _ _
    | lit | boolLit | strLit | var | sliceAll => rfl
    | indexGet | entityField | fieldGet =>
      simp only [idle] at ok
      rw [refreshHoldExpr]
      exact ih _ ok _ _
    | binop | indexGet2 | entityField2 | letE | soacReduce | soacScan | soacScatter =>
      simp only [idle, Bool.and_eq_true] at ok
      rw [refreshHoldExpr]
      simp only [ih _ ok.1, ih _ ok.2]
    | vec3Lit | ifE =>
      simp only [idle, Bool.and_eq_true] at ok
      rw [refreshHoldExpr]
      simp only [ih _ ok.1.1, ih _ ok.1.2, ih _ ok.2]
    | matchE | repeatE | foldE => contradiction

/-- Selecting the stored sample agrees with entering the corresponding
    lane of the fully expanded comprehension, including nested owners. -/
theorem heldElement_lane (ctx : EvalCtx) (m : Mem) (ty : DeclTy) (v dom : String)
    (i card fuel : Nat) (sp : Span) (c : ClockId) (sc : BlanketScope) (inner : TypedExpr)
    (hc : domainCardOf ctx.prog.env dom = some card) (hi : i < card) (slot : HoldSlotDesc)
    (found : ctx.lay.findHoldSlotByKey ((ctx.childHold "arg0").childHold "b").holdPath = some slot) :
    let base := (ctx.childHold "arg0").childHold "b"
    let lane := { base.pushLocal v (.intV i) with loopFlatIdx := ctx.loopFlatIdx * max 1 card + i }
    evalTypedExpr (fuel+1) lane m (.unop sp ty c sc .hold inner) =
      (heldElement ctx m ty dom i, m) := by
  have hp : max 1 card = card := Nat.max_eq_right (by omega)
  have atLane : ((ctx.childHold "arg0").childHold "b").lay.findHoldSlotByKey
      ((ctx.childHold "arg0").childHold "b").holdPath = some slot := found
  simp only [heldElement,hc,Option.getD_some,Int.natCast_nonneg,Int.natAbs_natCast,hi,and_self,
    ↓reduceIte,found,atLane,hp,evalTypedExpr,EvalCtx.pushLocal]
  rfl

theorem heldElement_outside (ctx : EvalCtx) (m : Mem) (ty : DeclTy) (dom : String) (i : Int)
    (h : i < 0 ∨ (domainCardOf ctx.prog.env dom).getD 0 ≤ i.natAbs) :
    heldElement ctx m ty dom i = defaultDeclVal 16 ctx.types ty := by
  unfold heldElement
  exact ite_eq_right (by omega)

/-- No source cell is due and neither the held value nor the
    address has a nested active hold. This also covers event clocks,
    since the premise uses exactly the memory at this expression. -/
def dormant (ctx : EvalCtx) (tick : Nat) (force : Bool) (m : Mem) :
    Nat → TypedExpr → Bool
  | d+3, .call _ _ _ _ _ [.forExpr _ _ _ _ _ _ (.unop _ _ _ _ .hold e),ix] =>
      !(force || clockFiresAt ctx.prog.env ctx.types ctx.lay m tick e.clk) &&
        idle d e && idle (d+2) ix
  | _, _ => false

theorem dormant_sound (fuel tick : Nat) (force : Bool) (d : Nat) (e : TypedExpr) (ctx : EvalCtx)
    (m : Mem) (ok : dormant ctx tick force m d e = true) :
    refreshHoldExpr fuel ctx tick force d m e = m := by
  unfold dormant at ok
  split at ok
  · rename_i k sp ty clk sc fn s et c b v dom p t h a x ix
    simp only [Bool.and_eq_true, Bool.not_eq_true'] at ok
    rw [refreshHoldExpr]
    dsimp only [List.foldl]
    rw [idle_sound _ _ _ _ _ ok.2]
    rw [refreshHoldExpr]
    refine fixed _ _ _ ?_
    intro i _
    rw [refreshHoldExpr]
    dsimp only
    rw [idle_sound _ _ _ _ _ ok.1.2]
    exact ite_eq_right (by exact Bool.eq_false_iff.mp ok.1.1)
  · contradiction

def quickExpr (fuel : Nat) (ctx : EvalCtx) (tick : Nat) (force : Bool) (d : Nat)
    (m : Mem) (e : TypedExpr) : Mem :=
  if idle d e || dormant ctx tick force m d e then m else refreshHoldExpr fuel ctx tick force d m e

@[csimp] theorem expr_eq : refreshHoldExpr = quickExpr := by
  funext fuel ctx tick force d m e
  unfold quickExpr
  split
  · rename_i h
    cases Bool.or_eq_true_iff.mp h with
    | inl a => exact idle_sound _ _ _ _ _ a _ _
    | inr a => exact dormant_sound _ _ _ _ _ _ _ a
  · rfl

end HoldRefresh

/-- Traverse statements (iterating EVERY cell of `forEach` and EVERY edge of `forEdge`, AND
    threading `EvalCtx` across `letS` and `popChan`!) to refresh per-cell `hold` shadow slots. -/
def refreshHoldStmt (fuel : Nat) (ctx : EvalCtx) (tick : Nat) (forceAll : Bool) :
    Nat → Mem → TypedDynStmt → EvalCtx × Mem
  | 0, cm, _ => (ctx, cm)
  | d + 1, cm, st =>
      match st with
      | .letS _ _ _ x rhs =>
          let rCtx := ctx.childHold "rhs"
          let m1 := refreshHoldExpr fuel rCtx tick forceAll 64 cm rhs
          let (vv, _) := evalTypedExpr fuel rCtx m1 rhs
          (ctx.pushLocal x vv, m1)
      | .shear _ _ _ tgt ty op rhs =>
          let rCtx := ctx.childHold "rhs"
          let m1 := refreshHoldExpr fuel rCtx tick forceAll 64 cm rhs
          match tgt with
          | .varT v =>
              let (vr, _) := evalTypedExpr fuel rCtx m1 rhs
              let old := (ctx.findLocal v).getD (defaultDeclVal 8 ctx.types ty)
              let nw := evalShearOp op ty old vr
              (ctx.pushLocal v nw, m1)
          | _ => (ctx, m1)
      | .store _ _ _ _ _ _ rhs | .flux _ _ _ _ _ _ _ _ rhs | .pushChan _ _ _ _ rhs | .spawn _ _ _ _ rhs =>
          (ctx, refreshHoldExpr fuel (ctx.childHold "rhs") tick forceAll 64 cm rhs)
      | .forEach _ _ _ var dom body =>
          let c := max 1 ((domainCardOf ctx.prog.env dom).getD 1)
          let mFinal := (List.range c).foldl (fun mm idx =>
            let bodyCtx := { ctx.pushLocal var (.intV (Int.ofNat idx)) with
                             loopFlatIdx := ctx.loopFlatIdx * c + idx }
            let (_, mm', _) := body.foldl (fun (c0, m0, si) s =>
              let (c1, m1) := refreshHoldStmt fuel (c0.childHold ("s" ++ toString si)) tick forceAll d m0 s
              ({ c1 with holdPath := c0.holdPath }, m1, si + 1)) (bodyCtx, mm, 0)
            mm') cm
          (ctx, mFinal)
      | .forEdge _ _ _ u v edgeDom _ _ body =>
          let edges := match topologyOfDom ctx.prog.env edgeDom with
            | some topo => edgeList topo.space topo.radius topo.boundary
            | none => []
          let eCard := max 1 edges.length
          let (mFinal, _) := edges.foldl (fun (mm, eIdx) (iu, iv) =>
            let bodyCtx := { (ctx.pushLocal u (.intV (Int.ofNat iu))).pushLocal v (.intV (Int.ofNat iv)) with
                             loopFlatIdx := ctx.loopFlatIdx * eCard + eIdx }
            let (_, mm', _) := body.foldl (fun (c0, m0, si) s =>
              let (c1, m1) := refreshHoldStmt fuel (c0.childHold ("s" ++ toString si)) tick forceAll d m0 s
              ({ c1 with holdPath := c0.holdPath }, m1, si + 1)) (bodyCtx, mm, 0)
            (mm', eIdx + 1)) (cm, 0)
          (ctx, mFinal)
      | .popChan _ _ _ bind ch _ =>
          let v := match ctx.lay.channels.find? (fun cd => cd.chanName == ch) with
            | some cd => channelPeek ctx.types ctx.lay cm cd
            | none => .intV 0
          (ctx.pushLocal bind v, cm)
      | .retire _ _ _ _ _ => (ctx, cm)

namespace HoldRefresh

/-- Conservative certification of flat loop bodies. Top-level locals are
    observable by later statements so we only erase complete loops. -/
def clear : TypedDynStmt → Bool
  | .letS _ _ _ _ e | .store _ _ _ _ _ _ e | .flux _ _ _ _ _ _ _ _ e
  | .pushChan _ _ _ _ e | .spawn _ _ _ _ e => idle 64 e
  | .popChan .. | .retire .. => true
  | _ => false

theorem clear_sound (fuel tick : Nat) (force : Bool) (d : Nat) (s : TypedDynStmt)
    (ok : clear s = true) (ctx : EvalCtx) (m : Mem) :
    (refreshHoldStmt fuel ctx tick force d m s).2 = m := by
  cases d with
  | zero => rfl
  | succ d =>
    cases s with
    | letS | store | flux | pushChan | spawn =>
      simp only [clear] at ok
      rw [refreshHoldStmt]
      exact idle_sound _ _ _ _ _ ok _ _
    | popChan | retire => rfl
    | _ => contradiction

private theorem body_clear (f : EvalCtx × Mem × Nat → TypedDynStmt → EvalCtx × Mem × Nat)
    (xs : List TypedDynStmt) (ctx : EvalCtx) (m : Mem) (i : Nat)
    (ok : xs.all clear = true)
    (same : ∀ a, clear a = true → ∀ c j, (f (c,m,j) a).2.1 = m) :
    (xs.foldl f (ctx,m,i)).2.1 = m := by
  induction xs generalizing ctx i with
  | nil => rfl
  | cons a xs ih =>
    simp only [List.all_cons, Bool.and_eq_true] at ok
    rw [List.foldl_cons, ← Prod.eta (f (ctx,m,i) a), ← Prod.eta (f (ctx,m,i) a).2, same a ok.1]
    exact ih _ _ ok.2

def quickStmt (fuel : Nat) (ctx : EvalCtx) (tick : Nat) (force : Bool) (d : Nat)
    (m : Mem) (s : TypedDynStmt) : EvalCtx × Mem :=
  match s with
  | .forEach _ _ _ _ _ body =>
    if body.all clear then (ctx,m) else refreshHoldStmt fuel ctx tick force d m s
  | _ => refreshHoldStmt fuel ctx tick force d m s

@[csimp] theorem stmt_eq : refreshHoldStmt = quickStmt := by
  funext fuel ctx tick force d m s
  cases s with
  | forEach _ _ _ _ _ body =>
    simp only [quickStmt]
    split
    · rename_i ok
      cases d with
      | zero => rfl
      | succ d =>
        rw [refreshHoldStmt]
        congr 1
        refine fixed _ _ _ fun _ _ => ?_
        exact body_clear _ _ _ _ _ ok fun a ha _ _ => clear_sound fuel tick force d a ha _ _
    · rfl
  | _ => rfl

end HoldRefresh

/-- Refresh all `hold` shadow slots across `dynamics`, `laws`, and `probes` in `Segment.state`. -/
def refreshHoldSlots (fuel : Nat) (p : TypedDeclProg) (types : List TypeDecl) (lay : SoaLayout)
    (m : Mem) (tick : Nat) (forceAll : Bool := false) : Mem :=
  if lay.holdSlots.isEmpty then m else
  let (m1, _) := p.dynamics.foldl (fun (cm, di) d =>
    let rootCtx : EvalCtx :=
      { prog := p, types := types, lay := lay, mPrev := cm,
        holdPath := "dyn:" ++ d.name ++ "#" ++ toString di }
    let (_, cm', _) := d.body.foldl (fun (c0, mm, si) st =>
      let (c1, mm1) := refreshHoldStmt fuel (c0.childHold ("s" ++ toString si)) tick forceAll 32 mm st
      ({ c1 with holdPath := c0.holdPath }, mm1, si + 1)) (rootCtx, cm, 0)
    (cm', di + 1)) (m, 0)
  let (m2, _) := p.laws.foldl (fun (cm, li) lw =>
    let rootCtx : EvalCtx :=
      { prog := p, types := types, lay := lay, mPrev := cm,
        holdPath := "law:" ++ lw.name ++ "#" ++ toString li }
    (refreshHoldExpr fuel rootCtx tick forceAll 64 cm lw.expr, li + 1)) (m1, 0)
  let (m3, _) := p.probes.foldl (fun (cm, pi) pr =>
    let rootCtx : EvalCtx :=
      { prog := p, types := types, lay := lay, mPrev := cm,
        holdPath := "probe:" ++ pr.name ++ "#" ++ toString pi }
    (refreshHoldExpr fuel rootCtx tick forceAll 64 cm pr.expr, pi + 1)) (m2, 0)
  m3

/-- Allocate a zero-initialized `WrelaCore.Mem` matching `L : MemoryLayout`. -/
def zeroMemForLayout (L : MemoryLayout) : Mem where
  state := zeroBytes L.stateBytes
  input := zeroBytes L.inputBytes
  table := zeroBytes L.tableBytes
  output := zeroBytes L.outputBytes
  evalSeg := zeroBytes L.evalBytes
  scratch := zeroBytes L.scratchBytes

/-- Zero-filled storage needs just one write for a point source. -/
def initialLanes (n : Nat) : Option Nat → List Nat
  | none => List.range n
  | some i => if i < n then [i] else []

theorem initialLanes_spec (n : Nat) (site : Option Nat) (i : Nat) :
    i ∈ initialLanes n site ↔ i < n ∧ (site = none ∨ site = some i) := by
  cases site with
  | none => simp [initialLanes]
  | some j =>
    by_cases h : j < n
    · simp [initialLanes,h]
      omega
    · simp [initialLanes,h]
      omega

theorem initialLanes_single (env : ElabEnv) (d : FieldDecl) (i n : Nat)
    (atCell : d.initAt = some i) (ok : checkFieldInit env d = .ok ())
    (card : domainCardOf env d.indexSet = some n) : initialLanes n d.initAt = [i] := by
  have hi := initial_cell_bounded env d i atCell ok
  unfold domainCardOf at card
  split at card <;> try contradiction
  rename_i size hs
  split at card <;> try contradiction
  cases card
  rw [hs] at hi
  change i < n at hi
  simp [initialLanes,atCell,hi]

/-- Initialize fresh `WrelaCore.Mem` for a `TypedDeclProg` and its `SoaLayout`:
    populates all field initializers, pool `O(1)` free-lists, and initial `hold` shadow slots! -/
def initDeclMem (p : TypedDeclProg) (lay : SoaLayout) : Mem :=
  let types : List TypeDecl := p.raw.items.filterMap fun | .typeDecl d => some d | _ => none
  let m0 := zeroMemForLayout lay.memLayout
  let m1 := lay.pools.foldl (fun acc pd => initPool lay acc pd) m0
  let m2 := p.raw.items.foldl (fun acc it =>
    match it with
    | .fieldDecl f =>
        match domainCardOf p.env f.indexSet with
        | none => acc
        | some card =>
            let iv : Int := (f.initVal : Int)
            let initV : DeclVal := match f.ty with
              | .vec3 inner =>
                  let mv := maskDeclInt inner iv
                  .vec3V mv mv mv
              | .fiber8 inner => .fiber8V (List.replicate 8 (maskDeclInt inner iv))
              | .leech24 => .leech24V (List.replicate 24 (maskDeclInt .i16 iv))
              | .htable8 => .htable8V HTable8.empty
              | .hv4k => .hv4kV (if f.initVal == 0 then hv4kZero else hv4kFromSeed f.initVal)
              | .bool => .boolV (f.initVal != 0)
              | _ => .intV (maskDeclInt f.ty iv)
            match f.initHex with
            | none =>
              (initialLanes card f.initAt).foldl (fun mm i =>
                writeSoaVal 16 types lay mm ("field." ++ f.name) f.ty i initV) acc
            | some hex =>
              match lay.findCol ("field." ++ f.name), packedWords? hex card with
              | some col, some bytes =>
                if col.seg == .state && col.bytes == bytes.size && col.off+bytes.size ≤ acc.state.size then
                  {acc with state := bytes.copySlice 0 acc.state col.off bytes.size}
                else acc
              | _, _ => acc
    | _ => acc) m1
  -- Seed initial `hold` shadow slots from initial field values so tick-0 reads are well-defined.
  refreshHoldSlots 256 p types lay m2 0 true

/-- Execute one deterministic synchronous world tick (`evalDeclStep`):
    1. Read current `tick` from `tickLens`;
    2. Run every `dynamics` block whose clock fires at `tick` (taking a pre-block `mPrev` snapshot);
    3. Refresh `hold` shadow slots in `Segment.state` for every source clock firing at `tick`;
    4. Increment `tick` in `tickLens` and return `(mem', stateHash mem')`. -/
def evalDeclStep (p : TypedDeclProg) (lay : SoaLayout) (m : Mem) (fuel : Nat := 1024) :
    Mem × BitVec 64 :=
  let types : List TypeDecl := p.raw.items.filterMap fun | .typeDecl d => some d | _ => none
  let tick := (tickLens.read m).map BitVec.toNat |>.getD 0
  let (mAfterDyn, _) := p.dynamics.foldl (fun (cm, di) d =>
    if clockFiresAt p.env types lay cm tick (.clk d.clk) then
      let ctx : EvalCtx :=
        { prog := p, types := types, lay := lay, mPrev := cm,
          holdPath := "dyn:" ++ d.name ++ "#" ++ toString di }
      let (_, cm', _) := d.body.foldl (fun (c, mm, si) st =>
        let (c1, mm1) := evalTypedStmt fuel (c.childHold ("s" ++ toString si)) mm st
        ({ c1 with holdPath := c.holdPath }, mm1, si + 1)) (ctx, cm, 0)
      (cm', di + 1)
    else
      (cm, di + 1)) (m, 0)
  let mAfterHold := refreshHoldSlots fuel p types lay mAfterDyn tick false
  let mNext := (tickLens.write mAfterHold (BitVec.ofNat 32 (tick + 1))).getD mAfterHold
  (mNext, stateHash mNext)

/-- Evaluate all named `probe` declarations on a given memory state. -/
def evalProbes (p : TypedDeclProg) (lay : SoaLayout) (m : Mem) (fuel : Nat := 1024) :
    List (String × DeclVal) :=
  let types : List TypeDecl := p.raw.items.filterMap fun | .typeDecl d => some d | _ => none
  let (revOut, _) := p.probes.foldl (fun (acc, pi) pr =>
    let ctx : EvalCtx :=
      { prog := p, types := types, lay := lay, mPrev := m,
        holdPath := "probe:" ++ pr.name ++ "#" ++ toString pi }
    ((pr.name, (evalTypedExpr fuel ctx m pr.expr).1) :: acc, pi + 1)) ([], 0)
  revOut.reverse

/-- A law uses its declaration index even if earlier clocks did not fire.
    Endpoints and scheduled samples share exactly this denotation. -/
def evalLawAt (p : TypedDeclProg) (lay : SoaLayout) (types : List TypeDecl)
    (m : Mem) (lw : TypedLawDecl) (li : Nat) (fuel : Nat := 1024) : Bool :=
  let ctx : EvalCtx :=
    { prog := p, types := types, lay := lay, mPrev := m,
      holdPath := "law:" ++ lw.name ++ "#" ++ toString li }
  (evalTypedExpr fuel ctx m lw.expr).1.asBool

/-- Evaluate all named laws at a snapshot, irrespective of their clocks. -/
def evalLaws (p : TypedDeclProg) (lay : SoaLayout) (m : Mem) (fuel : Nat := 1024) :
    List (String × Bool) :=
  let types : List TypeDecl := p.raw.items.filterMap fun | .typeDecl d => some d | _ => none
  p.laws.zipIdx.map fun (lw, li) => (lw.name, evalLawAt p lay types m lw li fuel)

/-! ## 9. Pure-Integer Reference Pixel Evaluator (`evalExactFrame`) -/

/-- Pure-integer deterministic reference rendered frame (`RGB8` bytes + canonical 64-bit `frameHash`). -/
structure ExactFrame where
  width : Nat
  height : Nat
  rgb : List UInt8
  frameHash : UInt64
  deriving DecidableEq, Repr

def shadePixelExact (sdf : Int → Int → Int → Int) (pose : Pga16Motor)
    (ox oy oz : Int) (w h pxIdx pyIdx : Nat) : List UInt8 :=
  let (r, g, b) := shadePixelExactRGB sdf pose ox oy oz w h pxIdx pyIdx
  [r, g, b]

theorem shadePixelExact_length (sdf : Int → Int → Int → Int) (pose : Pga16Motor)
    (ox oy oz : Int) (w h pxIdx pyIdx : Nat) :
    (shadePixelExact sdf pose ox oy oz w h pxIdx pyIdx).length = 3 := rfl

/-- Pure-integer reference pixel evaluator `evalExactFrame (p : TypedDeclProg) (_m : Mem) (pose : Pga16Motor) (w h : Nat)`:
    Generates pure-integer pinhole rays transformed by `pose`, traces the world's primary 3D
    `shape` via `sdfRaymarch3D` (32 steps max), shades hits with exact finite-difference integer
    normals (and deterministic sky gradient on miss), and returns `3 * w * h` `RGB8` bytes
    plus their canonical FNV-1a64 `frameHash`. Note: `_m` is threaded for read-only world-state
    scene binding (extended in Phase 36 `WrelaIR/ParObserve.lean`). -/
def evalExactFrame (p : TypedDeclProg) (_m : Mem) (pose : Pga16Motor) (w h : Nat) : ExactFrame :=
  let shapeOpt := p.raw.items.findSome? fun
    | .shapeDecl sd => some sd
    | _ => none
  let sdf (px py pz : Int) : Int :=
    match shapeOpt with
    | some sd => evalShapeDecl3D sd px py pz
    | none => min (py + 256) (sphereSdf3D 128 px py pz)
  let (ox, oy, oz) := pose.applyPoint 0 0 (-1024)
  let rgb := (List.range h).flatMap fun y => (List.range w).flatMap fun x =>
    shadePixelExact sdf pose ox oy oz w h x y
  { width := w, height := h, rgb := rgb, frameHash := fnv1a64 rgb }

/-- **Theorem (`evalExactFrame_len`)**: `evalExactFrame` emits exactly `3 * w * h` `RGB8` bytes. -/
theorem evalExactFrame_len (p : TypedDeclProg) (m : Mem) (pose : Pga16Motor) (w h : Nat) :
    (evalExactFrame p m pose w h).rgb.length = 3 * w * h := by
  unfold evalExactFrame
  dsimp only
  have hflat : ∀ {α β : Type} (xs : List α) (g : α → List β) (k : Nat),
      (∀ a ∈ xs, (g a).length = k) → (xs.flatMap g).length = xs.length * k := by
    intro α β xs g k hg
    induction xs with
    | nil => simp
    | cons a rest ih =>
        simp only [List.flatMap_cons, List.length_append, List.length_cons, Nat.add_mul, Nat.one_mul]
        rw [hg a (List.mem_cons_self ..), ih (fun b hb => hg b (List.mem_cons_of_mem _ hb))]
        omega
  rw [hflat (List.range h) _ (w * 3)]
  · rw [List.length_range, Nat.mul_comm h (w * 3), Nat.mul_comm w 3]
  · intro y _
    rw [hflat (List.range w) _ 3]
    · rw [List.length_range]
    · intro x _
      exact shadePixelExact_length _ _ _ _ _ _ _ _ _

/-! ## 10. Kernel-Checked Phase 35 Anti-Vacuity Witnesses (Non-Vacuous End-to-End Evaluation) -/

/-- Helper minimal empty `TypedDeclProg` and `SoaLayout` for self-contained kernel witnesses. -/
private def emptyWitnessProg : TypedDeclProg :=
  { name := "Witness", env := {}, raw := { name := "Witness", items := [], span := Span.empty },
    steps := [], dynamics := [], laws := [], probes := [], tests := [], span := Span.empty }

private def witnessMicroLayout : MemoryLayout :=
  { MemoryLayout.defaultMicro with
    stateBytes := 48, inputBytes := 8, tableBytes := 8,
    outputBytes := 48, evalBytes := 8, scratchBytes := 8 }

private def emptyWitnessLayout : SoaLayout :=
  { worldName := "Witness", columns := [], pools := [], channels := [], htables := [],
    coldBanks := [], holdSlots := [], usedStateBytes := 48, usedInputBytes := 0,
    usedTableBytes := 0, usedOutputBytes := 0, memLayout := witnessMicroLayout }

/-- Anti-vacuity witness 1 (NON-VACUOUS): evaluates `.fieldGet (.vec3Lit 1 2 3) "y"` directly
    through `evalTypedExpr` and proves it returns `.intV 2` (NOT `6 = 1 + 2 + 3`), `.x = 1`, `.z = 3`! -/
theorem witness_vec3_component_y :
    let m0 := zeroMemForLayout witnessMicroLayout
    let ctx : EvalCtx := { prog := emptyWitnessProg, types := [], lay := emptyWitnessLayout, mPrev := m0 }
    let vExpr : TypedExpr := .vec3Lit Span.empty .fix16 .always .world
      (.lit Span.empty .fix16 .always .world 1)
      (.lit Span.empty .fix16 .always .world 2)
      (.lit Span.empty .fix16 .always .world 3)
    let ex := TypedExpr.fieldGet Span.empty .fix16 .always .world vExpr "x"
    let ey := TypedExpr.fieldGet Span.empty .fix16 .always .world vExpr "y"
    let ez := TypedExpr.fieldGet Span.empty .fix16 .always .world vExpr "z"
    (evalTypedExpr 16 ctx m0 ex).1 == .intV 1 ∧
    (evalTypedExpr 16 ctx m0 ey).1 == .intV 2 ∧
    (evalTypedExpr 16 ctx m0 ez).1 == .intV 3 := by
  dsimp only
  simp only [evalTypedExpr, maskDeclInt, DeclVal.asInt]
  have hx : ("x" == "x") = true := rfl
  have hyx : ("y" == "x") = false := rfl
  have hyy : ("y" == "y") = true := rfl
  have hzx : ("z" == "x") = false := rfl
  have hzy : ("z" == "y") = false := rfl
  have hzz : ("z" == "z") = true := rfl
  simp only [hx, hyx, hyy, hzx, hzy, hzz, ↓reduceIte, Bool.false_eq_true]
  decide

/-- Anti-vacuity witness 2: 3D SDF LOS raymarch distinguishes occluded wall (hit) vs open corridor (miss). -/
theorem witness_3d_sdf_los_occlusion :
    let wall (px py pz : Int) : Int := boxSdf3D 256 256 32 px py (pz - 512)
    let hitDist := sdfRaymarch3D wall 0 0 0 0 0 256 32
    let missDist := sdfRaymarch3D wall 0 0 0 256 0 0 32
    hitDist ≥ 0 ∧ missDist = -1 := by decide

/-- Anti-vacuity witness 3: `morton3d(4)` `neighborList` visits all 26 real 3D Chebyshev radius-1
    neighbors of interior cell `(1, 1, 1)` (`3^3 - 1 = 26`). -/
theorem witness_morton3d_4_neighbors :
    let center := morton3dEncode 2 1 1 1
    (neighborList (.morton3d 4) 1 .clamp center).length = 26 := by decide

/-- Helper: `hv4kPopcnt` distributes over `List.cons` and vanishes on `List.replicate n 0`. -/
private theorem hv4kPopcnt_foldl_shift (xs : Hv4kWords) (acc : Nat) :
    xs.foldl (fun a w => a + popcntU32 w) acc = acc + xs.foldl (fun a w => a + popcntU32 w) 0 := by
  induction xs generalizing acc with
  | nil => simp
  | cons w rest ih =>
      simp only [List.foldl_cons, Nat.zero_add]
      rw [ih (acc + popcntU32 w), ih (popcntU32 w)]
      omega

private theorem hv4kPopcnt_cons (w : UInt32) (rest : Hv4kWords) :
    hv4kPopcnt (w :: rest) = popcntU32 w + hv4kPopcnt rest := by
  unfold hv4kPopcnt
  simp only [List.foldl_cons, Nat.zero_add]
  exact hv4kPopcnt_foldl_shift rest (popcntU32 w)

private theorem hv4kPopcnt_replicate_zero (n : Nat) :
    hv4kPopcnt (List.replicate n 0) = 0 := by
  induction n with
  | zero => rfl
  | succ k ih =>
      rw [List.replicate_succ, hv4kPopcnt_cons, ih]
      decide

set_option maxRecDepth 2048 in
/-- Anti-vacuity witness 4: 512-byte `hv4k` VSA ops (`xor_bind`, `permute`, `bundle_maj`, `hamming`, `popcnt`). -/
theorem witness_hv4k_vsa_ops :
    let a : Hv4kWords := (0xA5A55A5A : UInt32) :: List.replicate 127 0
    let b : Hv4kWords := (0x0F0FF0F0 : UInt32) :: List.replicate 127 0
    let c : Hv4kWords := (0x3333CCCC : UInt32) :: List.replicate 127 0
    a.length = 128 ∧
    hv4kXorBind (hv4kXorBind a b) b = a ∧
    hv4kHamming a a = 0 ∧
    hv4kHamming a b > 0 ∧
    hv4kBundleMaj a a b = a ∧
    hv4kPopcnt (hv4kBundleMaj a b c) > 0 ∧
    (hv4kPermute (hv4kPermute a 17) (4096 - 17)).head? = some 0xA5A55A5A ∧
    (hv4kPermute a 17).head? ≠ some 0xA5A55A5A := by
  refine ⟨rfl,
          hv4k_xor_bind_self_inverse _ _ rfl,
          hv4k_hamming_self _,
          ?_,
          hv4k_bundle_maj_idemp _ _ rfl,
          ?_,
          by decide,
          by decide⟩
  · unfold hv4kHamming hv4kXorBind
    simp only [List.zipWith_cons_cons, hv4kPopcnt_cons]
    have hp : popcntU32 ((0xA5A55A5A : UInt32) ^^^ (0x0F0FF0F0 : UInt32)) > 0 := by decide
    omega
  · unfold hv4kBundleMaj
    simp only [List.zip_cons_cons, List.zipWith_cons_cons, hv4kPopcnt_cons]
    have hp : popcntU32 (((0xA5A55A5A : UInt32) &&& (0x0F0FF0F0 : UInt32)) |||
                         ((0x0F0FF0F0 : UInt32) &&& (0x3333CCCC : UInt32)) |||
                         ((0xA5A55A5A : UInt32) &&& (0x3333CCCC : UInt32))) > 0 := by decide
    omega

/-- Anti-vacuity witness 5: `q15` complex phasor multiply preserves unit magnitude (`i * i = -1`),
    `fix16`/`q12` saturating add & multiply, negative `sat8..sat64` two's-complement encode/decode
    and bitwise XOR, bit-width-aware `popcntNat`, and signed `>>`. -/
theorem witness_q15_complex_phasor :
    let (re, im) := q15ComplexMul 0 32767 0 32767
    re < -32760 ∧ im = 0 ∧
    evalIntBinOp .mul .fix16 256 256 = 256 ∧
    evalIntBinOp .mul .fix16 (-1) 1 = -1 ∧
    evalIntBinOp .add .fix16 30000 10000 = 32767 ∧
    evalIntBinOp .mul .q12 4096 4096 = 4096 ∧
    evalIntBinOp .addSat .u8 250 20 = 255 ∧
    evalIntBinOp .subSat .u8 250 255 = 0 ∧
    evalIntBinOp .bitXor .i32 (-5) 0 = -5 ∧
    evalIntBinOp .bitXor .sat32 (-5) 0 = -5 ∧
    decodeLeafVal .sat8 (encodeLeafVal .sat8 (.intV (-1))) == .intV (-1) ∧
    decodeLeafVal .sat16 (encodeLeafVal .sat16 (.intV (-5))) == .intV (-5) ∧
    decodeLeafVal .sat32 (encodeLeafVal .sat32 (.intV (-5))) == .intV (-5) ∧
    decodeLeafVal .sat64 (encodeLeafVal .sat64 (.intV (-1))) == .intV (-1) ∧
    popcntNat 8 (toTwosComp .i8 (-1)) = 8 ∧
    popcntNat 16 (toTwosComp .i16 (-1)) = 16 ∧
    popcntNat 64 (toTwosComp .i64 (-1)) = 64 ∧
    popcntNat 64 (toTwosComp .u64 ((1 : Int) * (2 ^ 40 : Int))) = 1 ∧
    evalBinOp .shr (.fiber8 .i16) (.fiber8V (List.replicate 8 16)) (.intV 1) == .fiber8V (List.replicate 8 8) ∧
    evalIntBinOp .shr .i32 (-1) 1 = -1 := by decide

/-- Anti-vacuity witness 6: `sheaf_h1` is `0` on globally consistent beliefs, `> 0` on disagreement,
    AND strictly respects raw pool slot active masks (ignoring retired slot `0` with value `1000`
    while measuring active edge `(1, 2)` + `(2, 1)` = `20`!). -/
theorem witness_sheaf_h1_obstruction :
    let topo : Topology := { name := "E", space := .fin 3, radius := 1 }
    let consistent : List DeclVal := [.intV 7, .intV 7, .intV 7]
    let obstructed : List DeclVal := [.intV 1, .intV 5, .intV 9]
    let poolTopo : Topology := { name := "PE", space := .fin 4, radius := 1 }
    let poolVals : List DeclVal := [.intV 1000, .intV 10, .intV 20, .intV 999]
    let poolActive : Array Bool := #[false, true, true, false]
    computeSheafH1 consistent topo = 0 ∧
    computeSheafH1 obstructed topo > 0 ∧
    computeSheafH1 poolVals poolTopo (some poolActive) = 20 := by decide

/-- Anti-vacuity witness 7: bounded `HTable` `htablePut` / `htableGet` (hit, update, miss, AND probe-bound overflow). -/
theorem witness_htable_put_get_and_overflow :
    let hd : HTableLayoutDesc :=
      { tableName := "t", cap := 2, probeBound := 2, keyTy := .u32, valTy := .i32,
        occupiedCol := "htable.t.occupied", keyPrefix := "htable.t.key", valPrefix := "htable.t.val" }
    let lay : SoaLayout :=
      { emptyWitnessLayout with
        columns := [
          { colName := "htable.t.occupied", seg := .state, elemTy := .u32, elemBytes := 4, card := 1, off := 0, bytes := 4 },
          { colName := "htable.t.key", seg := .state, elemTy := .u32, elemBytes := 4, card := 2, off := 8, bytes := 8 },
          { colName := "htable.t.val", seg := .state, elemTy := .i32, elemBytes := 4, card := 2, off := 16, bytes := 8 }
        ],
        htables := [hd] }
    let m0 := zeroMemForLayout witnessMicroLayout
    let (ok1, m1) := htablePut [] lay m0 hd (.intV 10) (.intV 111)
    let (ok2, m2) := htablePut [] lay m1 hd (.intV 20) (.intV 222)
    let (ok3, m3) := htablePut [] lay m2 hd (.intV 30) (.intV 333) -- cap=2 full -> overflow returns false!
    let (okUpd, m4) := htablePut [] lay m3 hd (.intV 10) (.intV 444) -- update existing key succeeds!
    (ok1 && ok2 && !ok3 && okUpd &&
      (htableGet [] lay m4 hd (.intV 10) == .intV 444) &&
      (htableGet [] lay m4 hd (.intV 20) == .intV 222) &&
      (htableGet [] lay m4 hd (.intV 30) == .intV 0)) = true := by
  dsimp only
  simp only [htablePut, htableGet]
  decide

/-- Anti-vacuity witness 8: active `pool` `O(1)` free-list `initPool` / `poolSpawn` / `poolRetire` slot reuse + generation bump. -/
theorem witness_pool_spawn_retire_reuse :
    let pd : PoolLayoutDesc :=
      { poolName := "p", maxCap := 2,
        countCol := "pool.p.count", freeHeadCol := "pool.p.freeHead",
        activeMaskCol := "pool.p.activeMask", freeNextCol := "pool.p.freeNext", genCol := "pool.p.gen" }
    let lay : SoaLayout :=
      { emptyWitnessLayout with
        columns := [
          { colName := "pool.p.count", seg := .state, elemTy := .u32, elemBytes := 4, card := 1, off := 0, bytes := 4 },
          { colName := "pool.p.freeHead", seg := .state, elemTy := .u32, elemBytes := 4, card := 1, off := 4, bytes := 4 },
          { colName := "pool.p.activeMask", seg := .state, elemTy := .u32, elemBytes := 4, card := 1, off := 8, bytes := 4 },
          { colName := "pool.p.freeNext", seg := .state, elemTy := .u32, elemBytes := 4, card := 2, off := 16, bytes := 8 },
          { colName := "pool.p.gen", seg := .state, elemTy := .u32, elemBytes := 4, card := 2, off := 24, bytes := 8 }
        ],
        pools := [pd] }
    let m0 := initPool lay (zeroMemForLayout witnessMicroLayout) pd
    (match poolSpawn lay m0 pd with
    | none => false
    | some (s0, m1) =>
        match poolSpawn lay m1 pd with
        | none => false
        | some (s1, m2) =>
            let fullNone := (poolSpawn lay m2 pd).isNone
            let m3 := poolRetire lay m2 pd s0
            let actAfterRetire := poolActiveIndices lay m3 pd
            match poolSpawn lay m3 pd with
            | none => false
            | some (s2, m4) =>
                (s0 == 0) && (s1 == 1) && fullNone &&
                (actAfterRetire == [1]) && (s2 == 0) &&
                (readColU32 lay m4 pd.genCol 0 == 2)) = true := by decide

/-- Anti-vacuity witness 9: ring `channel` `channelPush` / `channelPop` FIFO order, drop-on-full, and wrap-around. -/
theorem witness_channel_push_pop_wrap :
    let cd : ChannelLayoutDesc :=
      { chanName := "c", dir := .output, seg := .output, cap := 2, ty := .i32,
        headCol := "channel.c.head", tailCol := "channel.c.tail",
        countCol := "channel.c.count", ringPrefix := "channel.c.ring" }
    let lay : SoaLayout :=
      { emptyWitnessLayout with
        columns := [
          { colName := "channel.c.head", seg := .output, elemTy := .u32, elemBytes := 4, card := 1, off := 0, bytes := 4 },
          { colName := "channel.c.tail", seg := .output, elemTy := .u32, elemBytes := 4, card := 1, off := 4, bytes := 4 },
          { colName := "channel.c.count", seg := .output, elemTy := .u32, elemBytes := 4, card := 1, off := 8, bytes := 4 },
          { colName := "channel.c.ring", seg := .output, elemTy := .i32, elemBytes := 4, card := 2, off := 16, bytes := 8 }
        ],
        channels := [cd] }
    let m0 := zeroMemForLayout witnessMicroLayout
    let m1 := channelPush [] lay m0 cd (.intV 10)
    let m2 := channelPush [] lay m1 cd (.intV 20)
    let m3 := channelPush [] lay m2 cd (.intV 30) -- cap=2 full -> dropped deterministically!
    (match channelPop [] lay m3 cd with
    | none => false
    | some (v1, m4) =>
        let m5 := channelPush [] lay m4 cd (.intV 40) -- wraps tail around to slot 0!
        match channelPop [] lay m5 cd with
        | none => false
        | some (v2, m6) =>
            match channelPop [] lay m6 cd with
            | none => false
            | some (v3, m7) =>
                (v1 == .intV 10) && (v2 == .intV 20) && (v3 == .intV 40) &&
                (channelPop [] lay m7 cd).isNone) = true := by
  dsimp only
  simp only [channelPush, channelPop, readSoaVal, writeSoaVal]
  decide

end WrelaLang
