/-
  WrelaLang.Topology — Unified Spatial and Product Index Abstraction (Phase 34).

  Implements:
  - `BoundaryMode` (`clamp | wrap | zero`)
  - `SpaceKind` (`fin n | morton2d side | grid2d nx ny | morton3d side | grid3d nx ny nz | prod a b`)
  - Exact product bijection `Fin (card a) × Fin (card b) ↔ Fin (card a * card b)`
  - Exact 2D and 3D Morton Z-order encode/decode for power-of-two `side` with proved bijections
    (`morton2d_decode_encode`, `morton2d_encode_decode`, `morton3d_decode_encode`, `morton3d_encode_decode`),
    following G. M. Morton (1966) and H. S. Warren Jr., *Hacker's Delight* (Ch. 7).
  - Exact 2D and 3D row-major grid encode/decode (`grid2dEncode`/`Decode`, `grid3dEncode`/`Decode`) with bijections
  - `neighborList` and `edgeList` with proved bounds (`edgeList_in_bounds`), irreflexivity
    (`neighborList_no_self_loop`), and 2D/3D Chebyshev distance bounds
    (`edgeList_chebyshev_bound`, `edgeList_chebyshev_bound_euclidean`).

  Strict 3-axiom TCB hygiene: zero `sorry`, `admit`, `axiom`, `native_decide`,
  `Float`, `unsafe`, `partial`, `opaque`, `extern`.
-/
import WrelaCore

namespace WrelaLang

/-- Boundary condition for spatial neighbor queries on bounded lattices. -/
inductive BoundaryMode where
  | clamp
  | wrap
  | zero
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Unified finite index-space topology descriptor. -/
inductive SpaceKind where
  | fin (n : Nat)
  | morton2d (side : Nat)
  | grid2d (nx ny : Nat)
  | morton3d (side : Nat)
  | grid3d (nx ny nz : Nat)
  | prod (a b : SpaceKind)
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Named topology binding a `SpaceKind`, stencil radius, and boundary mode. -/
structure Topology where
  name : String
  space : SpaceKind
  radius : Nat := 1
  boundary : BoundaryMode := .clamp
  deriving Repr, DecidableEq, BEq

/-! ## 1. Power-of-Two & Binary Logarithm Primitives -/

/-- Recursive power-of-two test (structurally decreasing via explicit fuel). -/
def isPow2Fuel : Nat → Nat → Bool
  | 0, _ => false
  | _, 0 => false
  | _, 1 => true
  | fuel + 1, n => (n % 2 == 0) && isPow2Fuel fuel (n / 2)

/-- Exact power-of-two predicate on `Nat`. -/
def isPow2 (n : Nat) : Bool :=
  isPow2Fuel (n + 1) n

/-- Recursive floor base-2 logarithm (structurally decreasing via explicit fuel). -/
def log2FloorFuel : Nat → Nat → Nat
  | 0, _ => 0
  | _, 0 => 0
  | _, 1 => 0
  | fuel + 1, n => 1 + log2FloorFuel fuel (n / 2)

/-- Exact floor base-2 logarithm on `Nat`. -/
def log2Floor (n : Nat) : Nat :=
  log2FloorFuel (n + 1) n

private theorem isPow2Fuel_mono : ∀ fuel1 fuel2 n,
    n < fuel1 → n < fuel2 → isPow2Fuel fuel1 n = isPow2Fuel fuel2 n := by
  intro fuel1
  induction fuel1 with
  | zero => intro _ n hn; omega
  | succ f1 ih =>
      intro fuel2 n hn1 hn2
      cases fuel2 with
      | zero => omega
      | succ f2 =>
          cases n with
          | zero => rfl
          | succ m =>
              cases m with
              | zero => rfl
              | succ k =>
                  simp only [isPow2Fuel]
                  congr 1
                  exact ih f2 ((k + 2) / 2) (by omega) (by omega)

private theorem log2FloorFuel_mono : ∀ fuel1 fuel2 n,
    n < fuel1 → n < fuel2 → log2FloorFuel fuel1 n = log2FloorFuel fuel2 n := by
  intro fuel1
  induction fuel1 with
  | zero => intro _ n hn; omega
  | succ f1 ih =>
      intro fuel2 n hn1 hn2
      cases fuel2 with
      | zero => omega
      | succ f2 =>
          cases n with
          | zero => rfl
          | succ m =>
              cases m with
              | zero => rfl
              | succ k =>
                  simp only [log2FloorFuel]
                  congr 1
                  exact ih f2 ((k + 2) / 2) (by omega) (by omega)

private theorem pow2_log2Floor_aux : ∀ fuel n,
    n < fuel → isPow2Fuel fuel n = true → 2 ^ (log2FloorFuel fuel n) = n := by
  intro fuel
  induction fuel with
  | zero => intro n hn; omega
  | succ f ih =>
      intro n hn hp
      cases n with
      | zero => simp [isPow2Fuel] at hp
      | succ m =>
          cases m with
          | zero => simp [log2FloorFuel]
          | succ k =>
              simp only [isPow2Fuel, Bool.and_eq_true, beq_iff_eq] at hp
              simp only [log2FloorFuel]
              have hrec := ih ((k + 2) / 2) (by omega) hp.2
              rw [Nat.add_comm 1, Nat.pow_succ, hrec]
              omega

/-- Every power-of-two `n` satisfies `2 ^ (log2Floor n) = n`. -/
theorem two_pow_log2Floor_eq (n : Nat) (h : isPow2 n = true) :
    2 ^ (log2Floor n) = n :=
  pow2_log2Floor_aux (n + 1) n (by omega) h

/-- Every power-of-two `n` is strictly positive. -/
theorem isPow2_pos (n : Nat) (h : isPow2 n = true) : 0 < n := by
  have hpow := two_pow_log2Floor_eq n h
  have h1 : 0 < 2 ^ log2Floor n := Nat.two_pow_pos _
  omega

/-- `SpaceKind` cardinality (total number of elements). -/
def SpaceKind.card : SpaceKind → Nat
  | .fin n => n
  | .morton2d s => s * s
  | .grid2d nx ny => nx * ny
  | .morton3d s => s * s * s
  | .grid3d nx ny nz => nx * ny * nz
  | .prod a b => a.card * b.card

/-- Well-formedness of a `SpaceKind` (positive sizes; power-of-two side for `morton2d`/`morton3d`). -/
def SpaceKind.wf : SpaceKind → Bool
  | .fin n => decide (0 < n)
  | .morton2d s => isPow2 s
  | .grid2d nx ny => decide (0 < nx) && decide (0 < ny)
  | .morton3d s => isPow2 s
  | .grid3d nx ny nz => decide (0 < nx) && decide (0 < ny) && decide (0 < nz)
  | .prod a b => a.wf && b.wf

/-- Spatial Chebyshev diameter of a `SpaceKind`. -/
def SpaceKind.diameter : SpaceKind → Nat
  | .fin n => n
  | .morton2d s => s
  | .grid2d nx ny => max nx ny
  | .morton3d s => s
  | .grid3d nx ny nz => max nx (max ny nz)
  | .prod a b => max a.diameter b.diameter

theorem SpaceKind.card_pos : ∀ sp : SpaceKind, sp.wf = true → 0 < sp.card := by
  intro sp
  induction sp with
  | fin n =>
      intro h; simp [SpaceKind.wf, SpaceKind.card] at h ⊢; exact h
  | morton2d s =>
      intro h
      simp only [SpaceKind.wf] at h
      have hs := isPow2_pos s h
      simp only [SpaceKind.card]
      exact Nat.mul_pos hs hs
  | grid2d nx ny =>
      intro h
      simp only [SpaceKind.wf, Bool.and_eq_true, decide_eq_true_eq] at h
      simp only [SpaceKind.card]
      exact Nat.mul_pos h.1 h.2
  | morton3d s =>
      intro h
      simp only [SpaceKind.wf] at h
      have hs := isPow2_pos s h
      simp only [SpaceKind.card]
      exact Nat.mul_pos (Nat.mul_pos hs hs) hs
  | grid3d nx ny nz =>
      intro h
      simp only [SpaceKind.wf, Bool.and_eq_true, decide_eq_true_eq] at h
      simp only [SpaceKind.card]
      exact Nat.mul_pos (Nat.mul_pos h.1.1 h.1.2) h.2
  | prod a b iha ihb =>
      intro h
      simp only [SpaceKind.wf, Bool.and_eq_true] at h
      simp only [SpaceKind.card]
      exact Nat.mul_pos (iha h.1) (ihb h.2)

/-! ## 2. Product Domain Bijection (`Fin ca × Fin cb ↔ Fin (ca * cb)`) -/

/-- Encode a product index `(a, b) ∈ Fin ca × Fin cb` into `Fin (ca * cb)`. -/
def prodEncode {ca cb : Nat} (a : Fin ca) (b : Fin cb) : Fin (ca * cb) :=
  ⟨a.val * cb + b.val, by
    have ha : a.val + 1 ≤ ca := a.isLt
    have h1 : (a.val + 1) * cb ≤ ca * cb := Nat.mul_le_mul_right cb ha
    have h2 : a.val * cb + cb = (a.val + 1) * cb := by
      rw [Nat.succ_mul]
    omega⟩

/-- Decode a flat product index `u ∈ Fin (ca * cb)` into `Fin ca × Fin cb`. -/
def prodDecode {ca cb : Nat} (hcb : 0 < cb) (u : Fin (ca * cb)) : Fin ca × Fin cb :=
  (⟨u.val / cb, Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq u.isLt (Nat.mul_comm ca cb))⟩,
   ⟨u.val % cb, Nat.mod_lt u.val hcb⟩)

/-- Left inverse of product bijection (`prodDecode (prodEncode a b) = (a, b)`). -/
theorem prod_decode_encode {ca cb : Nat} (hcb : 0 < cb) (a : Fin ca) (b : Fin cb) :
    prodDecode hcb (prodEncode a b) = (a, b) := by
  ext
  · simp only [prodDecode, prodEncode]
    rw [Nat.mul_comm a.val cb, Nat.mul_add_div hcb, Nat.div_eq_of_lt b.isLt, Nat.add_zero]
  · simp only [prodDecode, prodEncode]
    rw [Nat.mul_comm a.val cb, Nat.mul_add_mod, Nat.mod_eq_of_lt b.isLt]

/-- Right inverse of product bijection (`prodEncode (prodDecode u) = u`). -/
theorem prod_encode_decode {ca cb : Nat} (hcb : 0 < cb) (u : Fin (ca * cb)) :
    let p := prodDecode hcb u
    prodEncode p.1 p.2 = u := by
  ext
  simp only [prodEncode, prodDecode]
  have h := Nat.div_add_mod u.val cb
  rw [Nat.mul_comm] at h
  exact h

/-- Flat `Nat` helpers for product indices. -/
def prodEncodeNat (cb a b : Nat) : Nat := a * cb + b
def prodDecodeNat (cb u : Nat) : Nat × Nat := (u / cb, u % cb)

theorem prodEncodeNat_lt {ca cb a b : Nat} (ha : a < ca) (hb : b < cb) :
    prodEncodeNat cb a b < ca * cb :=
  (prodEncode (⟨a, ha⟩ : Fin ca) (⟨b, hb⟩ : Fin cb)).isLt

theorem prodDecodeNat_lt {ca cb u : Nat} (hcb : 0 < cb) (hu : u < ca * cb) :
    (prodDecodeNat cb u).1 < ca ∧ (prodDecodeNat cb u).2 < cb :=
  ⟨Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq hu (Nat.mul_comm ca cb)), Nat.mod_lt u hcb⟩

/-! ## 2b. Exact 2D Morton Z-Order & 2D Grid Encode/Decode with Proved Bijections -/

/-- Spread the low `k` bits of `x` into bit positions `0, 2, 4, ..., 2*(k-1)`
    (G. M. Morton 1966; H. S. Warren Jr., *Hacker's Delight*, Ch. 7). -/
def split2Bits : Nat → Nat → Nat
  | 0, _ => 0
  | k + 1, x => (x % 2) + 4 * split2Bits k (x / 2)

/-- Compact bit positions `0, 2, 4, ..., 2*(k-1)` of `m` into the low `k` bits. -/
def compact2Bits : Nat → Nat → Nat
  | 0, _ => 0
  | k + 1, m => (m % 2) + 2 * compact2Bits k (m / 4)

/-- `k`-bit 2D Morton encoder interleaving `(x, y) ∈ [0, 2^k)^2` into `[0, 4^k)`. -/
def morton2dEncodeBits (k x y : Nat) : Nat :=
  split2Bits k x + 2 * split2Bits k y

/-- `k`-bit 2D Morton decoder extracting `(x, y) ∈ [0, 2^k)^2` from `m ∈ [0, 4^k)`. -/
def morton2dDecodeBits (k m : Nat) : Nat × Nat :=
  (compact2Bits k m, compact2Bits k (m / 2))

private theorem compact2Bits_lt : ∀ k m, compact2Bits k m < 2 ^ k := by
  intro k
  induction k with
  | zero => intro m; simp [compact2Bits]
  | succ k ih =>
      intro m
      simp only [compact2Bits, Nat.pow_succ]
      have h := ih (m / 4)
      omega

private theorem morton2dEncodeBits_lt : ∀ k x y, morton2dEncodeBits k x y < 4 ^ k := by
  intro k
  induction k with
  | zero => intro x y; simp [morton2dEncodeBits, split2Bits]
  | succ k ih =>
      intro x y
      simp only [morton2dEncodeBits, split2Bits, Nat.pow_succ]
      have h := ih (x / 2) (y / 2)
      simp only [morton2dEncodeBits] at h
      omega

private theorem four_pow_eq_sq : ∀ k, 4 ^ k = (2 ^ k) * (2 ^ k) := by
  intro k
  induction k with
  | zero => rfl
  | succ k ih =>
      rw [Nat.pow_succ, Nat.pow_succ, ih]
      have h2 : (2 ^ k * 2) * (2 ^ k * 2) = (2 ^ k * 2 ^ k) * 4 := by
        calc (2 ^ k * 2) * (2 ^ k * 2)
            = 2 ^ k * (2 * (2 ^ k * 2)) := by rw [Nat.mul_assoc]
          _ = 2 ^ k * (2 ^ k * 4) := by
                congr 1
                calc 2 * (2 ^ k * 2) = (2 * 2 ^ k) * 2 := by rw [Nat.mul_assoc]
                  _ = (2 ^ k * 2) * 2 := by rw [Nat.mul_comm 2 (2 ^ k)]
                  _ = 2 ^ k * 4 := by rw [Nat.mul_assoc]
          _ = (2 ^ k * 2 ^ k) * 4 := by rw [Nat.mul_assoc]
      exact h2.symm

private theorem morton2d_decode_encode_bits : ∀ k x y,
    x < 2 ^ k → y < 2 ^ k →
    morton2dDecodeBits k (morton2dEncodeBits k x y) = (x, y) := by
  intro k
  induction k with
  | zero =>
      intro x y hx hy
      simp only [Nat.pow_zero] at hx hy
      simp only [morton2dDecodeBits, compact2Bits]
      exact Prod.ext (by omega) (by omega)
  | succ k ih =>
      intro x y hx hy
      simp only [Nat.pow_succ] at hx hy
      simp only [morton2dDecodeBits, morton2dEncodeBits, split2Bits, compact2Bits]
      have hm_mod2 : (x % 2 + 4 * split2Bits k (x / 2) + 2 * (y % 2 + 4 * split2Bits k (y / 2))) % 2 = x % 2 := by omega
      have hm_div2_mod2 : ((x % 2 + 4 * split2Bits k (x / 2) + 2 * (y % 2 + 4 * split2Bits k (y / 2))) / 2) % 2 = y % 2 := by omega
      have hm_div4 : (x % 2 + 4 * split2Bits k (x / 2) + 2 * (y % 2 + 4 * split2Bits k (y / 2))) / 4 =
          morton2dEncodeBits k (x / 2) (y / 2) := by
        simp only [morton2dEncodeBits]; omega
      have hm_div2_div4 : ((x % 2 + 4 * split2Bits k (x / 2) + 2 * (y % 2 + 4 * split2Bits k (y / 2))) / 2) / 4 =
          morton2dEncodeBits k (x / 2) (y / 2) / 2 := by
        simp only [morton2dEncodeBits]; omega
      have hih := ih (x / 2) (y / 2) (by omega) (by omega)
      simp only [morton2dDecodeBits, Prod.mk.injEq] at hih
      rw [hm_mod2, hm_div2_mod2, hm_div4, hm_div2_div4, hih.1, hih.2]
      exact Prod.ext (by omega) (by omega)

private theorem morton2d_encode_decode_bits : ∀ k m,
    m < 4 ^ k →
    let (x, y) := morton2dDecodeBits k m
    morton2dEncodeBits k x y = m := by
  intro k
  induction k with
  | zero =>
      intro m hm
      simp only [Nat.pow_zero] at hm
      simp only [morton2dEncodeBits, split2Bits]
      omega
  | succ k ih =>
      intro m hm
      simp only [Nat.pow_succ] at hm
      simp only [morton2dDecodeBits, morton2dEncodeBits, split2Bits, compact2Bits]
      have hih := ih (m / 4) (by omega)
      simp only [morton2dDecodeBits, morton2dEncodeBits] at hih
      have hd1 : (m % 2 + 2 * compact2Bits k (m / 4)) % 2 = m % 2 := by omega
      have hd2 : (m % 2 + 2 * compact2Bits k (m / 4)) / 2 = compact2Bits k (m / 4) := by omega
      have hd3 : ((m / 2) % 2 + 2 * compact2Bits k (m / 2 / 4)) % 2 = (m / 2) % 2 := by omega
      have hd4 : ((m / 2) % 2 + 2 * compact2Bits k (m / 2 / 4)) / 2 = compact2Bits k (m / 2 / 4) := by omega
      have hdiv2 : (m / 2) / 4 = (m / 4) / 2 := by omega
      rw [hd1, hd2, hd3, hd4, hdiv2]
      omega

/-- Exact 2D Morton Z-order encoder for power-of-two square `side`. -/
def morton2dEncode (side x y : Nat) : Nat :=
  morton2dEncodeBits (log2Floor side) x y

/-- Exact 2D Morton Z-order decoder for power-of-two square `side`. -/
def morton2dDecode (side m : Nat) : Nat × Nat :=
  morton2dDecodeBits (log2Floor side) m

/-- Encoded 2D Morton index lies strictly inside `[0, side^2)`. -/
theorem morton2d_encode_lt (side x y : Nat) (hp : isPow2 side = true) :
    morton2dEncode side x y < side * side := by
  have hpow := two_pow_log2Floor_eq side hp
  have hlt := morton2dEncodeBits_lt (log2Floor side) x y
  rw [four_pow_eq_sq, hpow] at hlt
  exact hlt

/-- Decoded 2D Morton coordinates lie strictly inside `[0, side)`. -/
theorem morton2d_decode_lt (side m : Nat) (hp : isPow2 side = true) :
    let (x, y) := morton2dDecode side m
    x < side ∧ y < side := by
  have hpow := two_pow_log2Floor_eq side hp
  simp only [morton2dDecode, morton2dDecodeBits]
  refine ⟨?_, ?_⟩
  · have h := compact2Bits_lt (log2Floor side) m; omega
  · have h := compact2Bits_lt (log2Floor side) (m / 2); omega

/-- Left inverse of 2D Morton bijection (`morton2dDecode (morton2dEncode x y) = (x, y)`). -/
theorem morton2d_decode_encode (side x y : Nat) (hp : isPow2 side = true)
    (hx : x < side) (hy : y < side) :
    morton2dDecode side (morton2dEncode side x y) = (x, y) := by
  have hpow := two_pow_log2Floor_eq side hp
  exact morton2d_decode_encode_bits (log2Floor side) x y (by omega) (by omega)

/-- Right inverse of 2D Morton bijection (`morton2dEncode (morton2dDecode m) = m`). -/
theorem morton2d_encode_decode (side m : Nat) (hp : isPow2 side = true)
    (hm : m < side * side) :
    let (x, y) := morton2dDecode side m
    morton2dEncode side x y = m := by
  have hpow := two_pow_log2Floor_eq side hp
  have hm4 : m < 4 ^ (log2Floor side) := by
    rw [four_pow_eq_sq, hpow]; exact hm
  exact morton2d_encode_decode_bits (log2Floor side) m hm4

/-- Row-major 2D grid encoder `(x, y) ↦ x * ny + y`. -/
def grid2dEncode (nx ny x y : Nat) : Nat :=
  let _ := nx
  x * ny + y

/-- Row-major 2D grid decoder `u ↦ (u / ny, u % ny)`. -/
def grid2dDecode (nx ny u : Nat) : Nat × Nat :=
  let _ := nx
  (u / ny, u % ny)

theorem grid2d_encode_lt {nx ny x y : Nat} (hx : x < nx) (hy : y < ny) :
    grid2dEncode nx ny x y < nx * ny :=
  prodEncodeNat_lt hx hy

theorem grid2d_decode_lt {nx ny u : Nat} (hny : 0 < ny) (hu : u < nx * ny) :
    let (x, y) := grid2dDecode nx ny u
    x < nx ∧ y < ny :=
  prodDecodeNat_lt hny hu

theorem grid2d_decode_encode {nx ny x y : Nat} (hny : 0 < ny) (hy : y < ny) :
    grid2dDecode nx ny (grid2dEncode nx ny x y) = (x, y) := by
  simp only [grid2dDecode, grid2dEncode]
  have hdiv : (x * ny + y) / ny = x := by
    rw [Nat.mul_comm x ny, Nat.mul_add_div hny, Nat.div_eq_of_lt hy, Nat.add_zero]
  have hmod : (x * ny + y) % ny = y := by
    rw [Nat.mul_comm x ny, Nat.mul_add_mod, Nat.mod_eq_of_lt hy]
  rw [hdiv, hmod]

theorem grid2d_encode_decode {nx ny u : Nat} :
    let (x, y) := grid2dDecode nx ny u
    grid2dEncode nx ny x y = u := by
  simp only [grid2dDecode, grid2dEncode]
  have h := Nat.div_add_mod u ny; rw [Nat.mul_comm] at h; exact h

/-! ## 3. Exact 3D Morton Z-Order Encode/Decode and Proved Bijections -/

/-- Spread the low `k` bits of `x` into bit positions `0, 3, 6, ..., 3*(k-1)`. -/
def split3Bits : Nat → Nat → Nat
  | 0, _ => 0
  | k + 1, x => (x % 2) + 8 * split3Bits k (x / 2)

/-- Compact bit positions `0, 3, 6, ..., 3*(k-1)` of `m` into the low `k` bits. -/
def compact3Bits : Nat → Nat → Nat
  | 0, _ => 0
  | k + 1, m => (m % 2) + 2 * compact3Bits k (m / 8)

/-- `k`-bit 3D Morton encoder interleaving `(x, y, z) ∈ [0, 2^k)^3` into `[0, 8^k)`. -/
def morton3dEncodeBits (k x y z : Nat) : Nat :=
  split3Bits k x + 2 * split3Bits k y + 4 * split3Bits k z

/-- `k`-bit 3D Morton decoder extracting `(x, y, z) ∈ [0, 2^k)^3` from `m ∈ [0, 8^k)`. -/
def morton3dDecodeBits (k m : Nat) : Nat × Nat × Nat :=
  (compact3Bits k m, compact3Bits k (m / 2), compact3Bits k (m / 4))

private theorem compact3Bits_lt : ∀ k m, compact3Bits k m < 2 ^ k := by
  intro k
  induction k with
  | zero => intro m; simp [compact3Bits]
  | succ k ih =>
      intro m
      simp only [compact3Bits, Nat.pow_succ]
      have h := ih (m / 8)
      omega

private theorem split3Bits_lt : ∀ k x, split3Bits k x < 8 ^ k := by
  intro k
  induction k with
  | zero => intro x; simp [split3Bits]
  | succ k ih =>
      intro x
      simp only [split3Bits, Nat.pow_succ]
      have h := ih (x / 2)
      omega

private theorem morton3dEncodeBits_step (k x y z : Nat) :
    morton3dEncodeBits (k + 1) x y z =
      (x % 2) + 2 * (y % 2) + 4 * (z % 2) + 8 * morton3dEncodeBits k (x / 2) (y / 2) (z / 2) := by
  simp only [morton3dEncodeBits, split3Bits]
  omega

private theorem morton3dEncodeBits_lt : ∀ k x y z,
    morton3dEncodeBits k x y z < 8 ^ k := by
  intro k
  induction k with
  | zero => intro x y z; simp [morton3dEncodeBits, split3Bits]
  | succ k ih =>
      intro x y z
      rw [morton3dEncodeBits_step, Nat.pow_succ]
      have h := ih (x / 2) (y / 2) (z / 2)
      omega

private theorem eight_pow_eq_cube (k : Nat) : 8 ^ k = (2 ^ k) * (2 ^ k) * (2 ^ k) := by
  induction k with
  | zero => rfl
  | succ k ih =>
      rw [Nat.pow_succ, ih, Nat.pow_succ]
      have h : (2 ^ k * 2) * (2 ^ k * 2) * (2 ^ k * 2) = 2 ^ k * 2 ^ k * 2 ^ k * (2 * 2 * 2) := by
        simp only [Nat.mul_assoc]
        ac_rfl
      omega

private theorem morton3d_decode_encode_bits : ∀ k x y z,
    x < 2 ^ k → y < 2 ^ k → z < 2 ^ k →
    morton3dDecodeBits k (morton3dEncodeBits k x y z) = (x, y, z) := by
  intro k
  induction k with
  | zero =>
      intro x y z hx hy hz
      simp only [Nat.pow_zero] at hx hy hz
      simp only [morton3dDecodeBits, compact3Bits]
      have hx0 : x = 0 := by omega
      have hy0 : y = 0 := by omega
      have hz0 : z = 0 := by omega
      subst hx0; subst hy0; subst hz0; rfl
  | succ k ih =>
      intro x y z hx hy hz
      rw [Nat.pow_succ] at hx hy hz
      have hstep := morton3dEncodeBits_step k x y z
      let m' := morton3dEncodeBits k (x / 2) (y / 2) (z / 2)
      have hx2 : x / 2 < 2 ^ k := by omega
      have hy2 : y / 2 < 2 ^ k := by omega
      have hz2 : z / 2 < 2 ^ k := by omega
      have hih := ih (x / 2) (y / 2) (z / 2) hx2 hy2 hz2
      simp only [morton3dDecodeBits, Prod.mk.injEq] at hih
      obtain ⟨hcx, hcy, hcz⟩ := hih
      simp only [morton3dDecodeBits, hstep, compact3Bits, Prod.mk.injEq]
      change (x % 2 + 2 * (y % 2) + 4 * (z % 2) + 8 * m') % 2 +
          2 * compact3Bits k ((x % 2 + 2 * (y % 2) + 4 * (z % 2) + 8 * m') / 8) = x ∧
        ((x % 2 + 2 * (y % 2) + 4 * (z % 2) + 8 * m') / 2) % 2 +
          2 * compact3Bits k (((x % 2 + 2 * (y % 2) + 4 * (z % 2) + 8 * m') / 2) / 8) = y ∧
        ((x % 2 + 2 * (y % 2) + 4 * (z % 2) + 8 * m') / 4) % 2 +
          2 * compact3Bits k (((x % 2 + 2 * (y % 2) + 4 * (z % 2) + 8 * m') / 4) / 8) = z
      have hm_mod2 : ((x % 2) + 2 * (y % 2) + 4 * (z % 2) + 8 * m') % 2 = x % 2 := by omega
      have hm_div8 : ((x % 2) + 2 * (y % 2) + 4 * (z % 2) + 8 * m') / 8 = m' := by omega
      have hm2_mod2 : (((x % 2) + 2 * (y % 2) + 4 * (z % 2) + 8 * m') / 2) % 2 = y % 2 := by omega
      have hm2_div8 : (((x % 2) + 2 * (y % 2) + 4 * (z % 2) + 8 * m') / 2) / 8 = m' / 2 := by omega
      have hm4_mod2 : (((x % 2) + 2 * (y % 2) + 4 * (z % 2) + 8 * m') / 4) % 2 = z % 2 := by omega
      have hm4_div8 : (((x % 2) + 2 * (y % 2) + 4 * (z % 2) + 8 * m') / 4) / 8 = m' / 4 := by omega
      rw [hm_mod2, hm_div8, hcx, hm2_mod2, hm2_div8, hcy, hm4_mod2, hm4_div8, hcz]
      refine ⟨by omega, by omega, by omega⟩

private theorem morton3d_encode_decode_bits : ∀ k m,
    m < 8 ^ k →
    let (x, y, z) := morton3dDecodeBits k m
    morton3dEncodeBits k x y z = m := by
  intro k
  induction k with
  | zero =>
      intro m hm
      simp only [Nat.pow_zero] at hm
      simp only [morton3dEncodeBits, split3Bits]
      omega
  | succ k ih =>
      intro m hm
      rw [Nat.pow_succ] at hm
      simp only [morton3dDecodeBits, compact3Bits]
      rw [morton3dEncodeBits_step]
      have hih := ih (m / 8) (by omega)
      simp only [morton3dDecodeBits] at hih
      have hd1 : ((m % 2) + 2 * compact3Bits k (m / 8)) % 2 = m % 2 := by omega
      have hd2 : ((m % 2) + 2 * compact3Bits k (m / 8)) / 2 = compact3Bits k (m / 8) := by omega
      have hd3 : (((m / 2) % 2) + 2 * compact3Bits k ((m / 2) / 8)) % 2 = (m / 2) % 2 := by omega
      have hd4 : (((m / 2) % 2) + 2 * compact3Bits k ((m / 2) / 8)) / 2 = compact3Bits k ((m / 2) / 8) := by omega
      have hd5 : (((m / 4) % 2) + 2 * compact3Bits k ((m / 4) / 8)) % 2 = (m / 4) % 2 := by omega
      have hd6 : (((m / 4) % 2) + 2 * compact3Bits k ((m / 4) / 8)) / 2 = compact3Bits k ((m / 4) / 8) := by omega
      have hdiv2 : (m / 2) / 8 = (m / 8) / 2 := by omega
      have hdiv4 : (m / 4) / 8 = (m / 8) / 4 := by omega
      rw [hd1, hd2, hd3, hd4, hd5, hd6, hdiv2, hdiv4, hih]
      omega

/-- Exact 3D Morton Z-order encoder for power-of-two cube `side`. -/
def morton3dEncode (side x y z : Nat) : Nat :=
  morton3dEncodeBits (log2Floor side) x y z

/-- Exact 3D Morton Z-order decoder for power-of-two cube `side`. -/
def morton3dDecode (side m : Nat) : Nat × Nat × Nat :=
  morton3dDecodeBits (log2Floor side) m

/-- Encoded 3D Morton index lies strictly inside `[0, side^3)`. -/
theorem morton3d_encode_lt (side x y z : Nat) (hp : isPow2 side = true) :
    morton3dEncode side x y z < side * side * side := by
  have hpow := two_pow_log2Floor_eq side hp
  have hlt := morton3dEncodeBits_lt (log2Floor side) x y z
  rw [eight_pow_eq_cube, hpow] at hlt
  exact hlt

/-- Decoded 3D Morton coordinates all lie strictly inside `[0, side)`. -/
theorem morton3d_decode_lt (side m : Nat) (hp : isPow2 side = true) :
    let (x, y, z) := morton3dDecode side m
    x < side ∧ y < side ∧ z < side := by
  have hpow := two_pow_log2Floor_eq side hp
  simp only [morton3dDecode, morton3dDecodeBits]
  refine ⟨?_, ?_, ?_⟩
  · have h := compact3Bits_lt (log2Floor side) m; omega
  · have h := compact3Bits_lt (log2Floor side) (m / 2); omega
  · have h := compact3Bits_lt (log2Floor side) (m / 4); omega

/-- Left inverse of 3D Morton bijection (`morton3dDecode (morton3dEncode x y z) = (x, y, z)`). -/
theorem morton3d_decode_encode (side x y z : Nat) (hp : isPow2 side = true)
    (hx : x < side) (hy : y < side) (hz : z < side) :
    morton3dDecode side (morton3dEncode side x y z) = (x, y, z) := by
  have hpow := two_pow_log2Floor_eq side hp
  exact morton3d_decode_encode_bits (log2Floor side) x y z
    (by omega) (by omega) (by omega)

/-- Right inverse of 3D Morton bijection (`morton3dEncode (morton3dDecode m) = m`). -/
theorem morton3d_encode_decode (side m : Nat) (hp : isPow2 side = true)
    (hm : m < side * side * side) :
    let (x, y, z) := morton3dDecode side m
    morton3dEncode side x y z = m := by
  have hpow := two_pow_log2Floor_eq side hp
  have hm8 : m < 8 ^ (log2Floor side) := by
    rw [eight_pow_eq_cube, hpow]; exact hm
  exact morton3d_encode_decode_bits (log2Floor side) m hm8

/-! ## 4. Exact 3D Grid Encode/Decode and Proved Bijections -/

/-- Row-major 3D grid encoder `(x, y, z) ↦ (x * ny + y) * nz + z`. -/
def grid3dEncode (nx ny nz x y z : Nat) : Nat :=
  let _ := nx
  (x * ny + y) * nz + z

/-- Row-major 3D grid decoder `u ↦ (x, y, z)`. -/
def grid3dDecode (nx ny nz u : Nat) : Nat × Nat × Nat :=
  let _ := nx
  let xy := u / nz
  (xy / ny, xy % ny, u % nz)

theorem grid3d_encode_lt {nx ny nz x y z : Nat}
    (hx : x < nx) (hy : y < ny) (hz : z < nz) :
    grid3dEncode nx ny nz x y z < nx * ny * nz := by
  simp only [grid3dEncode]
  have hxy : x * ny + y < nx * ny := prodEncodeNat_lt hx hy
  exact prodEncodeNat_lt hxy hz

theorem grid3d_decode_lt {nx ny nz u : Nat}
    (hny : 0 < ny) (hnz : 0 < nz) (hu : u < nx * ny * nz) :
    let (x, y, z) := grid3dDecode nx ny nz u
    x < nx ∧ y < ny ∧ z < nz := by
  simp only [grid3dDecode]
  have h1 := prodDecodeNat_lt (ca := nx * ny) (cb := nz) hnz hu
  have h2 := prodDecodeNat_lt (ca := nx) (cb := ny) hny h1.1
  exact ⟨h2.1, h2.2, h1.2⟩

theorem grid3d_decode_encode {nx ny nz x y z : Nat}
    (hny : 0 < ny) (hnz : 0 < nz) (hy : y < ny) (hz : z < nz) :
    grid3dDecode nx ny nz (grid3dEncode nx ny nz x y z) = (x, y, z) := by
  simp only [grid3dDecode, grid3dEncode]
  have hdivz : ((x * ny + y) * nz + z) / nz = x * ny + y := by
    rw [Nat.mul_comm (x * ny + y) nz, Nat.mul_add_div hnz, Nat.div_eq_of_lt hz, Nat.add_zero]
  have hmodz : ((x * ny + y) * nz + z) % nz = z := by
    rw [Nat.mul_comm (x * ny + y) nz, Nat.mul_add_mod, Nat.mod_eq_of_lt hz]
  rw [hdivz, hmodz]
  have hdivy : (x * ny + y) / ny = x := by
    rw [Nat.mul_comm x ny, Nat.mul_add_div hny, Nat.div_eq_of_lt hy, Nat.add_zero]
  have hmody : (x * ny + y) % ny = y := by
    rw [Nat.mul_comm x ny, Nat.mul_add_mod, Nat.mod_eq_of_lt hy]
  rw [hdivy, hmody]

theorem grid3d_encode_decode {nx ny nz u : Nat} :
    let (x, y, z) := grid3dDecode nx ny nz u
    grid3dEncode nx ny nz x y z = u := by
  simp only [grid3dDecode, grid3dEncode]
  have h1 : (u / nz) / ny * ny + (u / nz) % ny = u / nz := by
    have h := Nat.div_add_mod (u / nz) ny; rw [Nat.mul_comm] at h; exact h
  rw [h1]
  have h2 := Nat.div_add_mod u nz; rw [Nat.mul_comm] at h2; exact h2

/-! ## 5. Coordinate Stepping, Chebyshev Distance, `neighborList`, and `edgeList` -/

/-- Step a single axis coordinate `c ∈ [0, dim)` by signed offset `delta` under `BoundaryMode`. -/
def stepCoord (mode : BoundaryMode) (dim : Nat) (c : Nat) (delta : Int) : Option Nat :=
  if dim == 0 then none
  else
    let raw : Int := (c : Int) + delta
    match mode with
    | .clamp =>
        if raw < 0 then some 0
        else if raw ≥ (dim : Int) then some (dim - 1)
        else some raw.toNat
    | .wrap =>
        let dI : Int := (dim : Int)
        let r := raw % dI
        some r.toNat
    | .zero =>
        if raw < 0 || raw ≥ (dim : Int) then none
        else some raw.toNat

/-- Euclidean axis distance `|a - c|`. -/
def euclideanAxisDist (a c : Nat) : Nat :=
  ((a : Int) - (c : Int)).natAbs

/-- Periodic (toroidal) axis distance on `ℤ / dim ℤ`. -/
def toroidalAxisDist (dim a c : Nat) : Nat :=
  let d := euclideanAxisDist a c
  min d (dim - d)

/-- Mode-aware axis distance (`euclideanAxisDist` for `clamp`/`zero`, `toroidalAxisDist` for `wrap`). -/
def axisDist (mode : BoundaryMode) (dim a c : Nat) : Nat :=
  match mode with
  | .clamp | .zero => euclideanAxisDist a c
  | .wrap => toroidalAxisDist dim a c

/-- 3D Chebyshev distance between two 3D coordinates under `BoundaryMode`. -/
def chebyshev3d (mode : BoundaryMode) (nx ny nz : Nat)
    (p1 p2 : Nat × Nat × Nat) : Nat :=
  max (axisDist mode nx p1.1 p2.1)
    (max (axisDist mode ny p1.2.1 p2.2.1) (axisDist mode nz p1.2.2 p2.2.2))

/-- Pure Euclidean 3D Chebyshev distance `max(|x1-x2|, |y1-y2|, |z1-z2|)`. -/
def chebyshev3dEuclidean (p1 p2 : Nat × Nat × Nat) : Nat :=
  max (euclideanAxisDist p1.1 p2.1)
    (max (euclideanAxisDist p1.2.1 p2.2.1) (euclideanAxisDist p1.2.2 p2.2.2))

theorem stepCoord_lt {mode : BoundaryMode} {dim c c' : Nat} {delta : Int}
    (h : stepCoord mode dim c delta = some c') : c' < dim := by
  simp only [stepCoord] at h
  split at h
  · cases h
  · rename_i hne
    have hpos : 0 < dim := by
      have : dim ≠ 0 := by intro h0; simp [h0] at hne
      omega
    cases mode with
    | clamp =>
        simp only [] at h
        split at h
        · injection h with h'; subst h'; exact hpos
        · split at h
          · injection h with h'; subst h'; omega
          · injection h with h'; subst h'; omega
    | wrap =>
        simp only [] at h
        injection h with h'; subst h'
        have hdI : (0 : Int) < (dim : Int) := by omega
        have hmod : ((c : Int) + delta) % (dim : Int) < (dim : Int) :=
          Int.emod_lt_of_pos _ hdI
        have hnn : 0 ≤ ((c : Int) + delta) % (dim : Int) :=
          Int.emod_nonneg _ (by omega)
        omega
    | zero =>
        simp only [] at h
        split at h
        · cases h
        · rename_i hok
          simp only [Bool.or_eq_true, decide_eq_true_eq, not_or] at hok
          injection h with h'; subst h'; omega

theorem stepCoord_euclidean_dist {mode : BoundaryMode} {dim c c' : Nat} {delta : Int}
    (hmode : mode = .clamp ∨ mode = .zero) (hc : c < dim)
    (h : stepCoord mode dim c delta = some c') :
    euclideanAxisDist c c' ≤ delta.natAbs := by
  simp only [stepCoord] at h
  split at h
  · cases h
  · rcases hmode with rfl | rfl
    · simp only [] at h
      split at h
      · injection h with h'; subst h'
        simp only [euclideanAxisDist]; omega
      · split at h
        · injection h with h'; subst h'
          simp only [euclideanAxisDist]; omega
        · injection h with h'; subst h'
          simp only [euclideanAxisDist]; omega
    · simp only [] at h
      split at h
      · cases h
      · rename_i hok
        simp only [Bool.or_eq_true, decide_eq_true_eq, not_or] at hok
        injection h with h'; subst h'
        simp only [euclideanAxisDist]; omega

private theorem toroidalAxisDist_wrap_le {dim c : Nat} {delta : Int}
    (hdim : 0 < dim) (hc : c < dim) :
    let dI : Int := (dim : Int)
    let r : Nat := (((c : Int) + delta) % dI).toNat
    toroidalAxisDist dim c r ≤ delta.natAbs := by
  intro dI r
  have hdI_pos : (0 : Int) < dI := by omega
  have hnn : 0 ≤ ((c : Int) + delta) % dI := Int.emod_nonneg _ (by omega)
  have hlt : ((c : Int) + delta) % dI < dI := Int.emod_lt_of_pos _ hdI_pos
  have hr_int : (r : Int) = ((c : Int) + delta) % dI := by
    simp only [r]; omega
  have hr_lt : r < dim := by omega
  have hdiv : dI * (((c : Int) + delta) / dI) + (r : Int) = (c : Int) + delta := by
    rw [hr_int]; exact Int.mul_ediv_add_emod ((c : Int) + delta) dI
  let q := ((c : Int) + delta) / dI
  have hdiv' : dI * q + (r : Int) = (c : Int) + delta := hdiv
  simp only [toroidalAxisDist, euclideanAxisDist]
  by_cases hq0 : q = 0
  · rw [hq0, Int.mul_zero, Int.zero_add] at hdiv'; omega
  · by_cases hq1 : q = 1
    · rw [hq1, Int.mul_one] at hdiv'; omega
    · by_cases hqm1 : q = -1
      · rw [hqm1] at hdiv'; omega
      · have hqabs : q ≥ 2 ∨ q ≤ -2 := by omega
        rcases hqabs with hge | hle
        · have hmul : dI * q ≥ dI * 2 := Int.mul_le_mul_of_nonneg_left hge (by omega)
          omega
        · have hmul : dI * q ≤ dI * (-2) := Int.mul_le_mul_of_nonneg_left hle (by omega)
          omega

theorem stepCoord_axisDist {mode : BoundaryMode} {dim c c' : Nat} {delta : Int}
    (hc : c < dim) (h : stepCoord mode dim c delta = some c') :
    axisDist mode dim c c' ≤ delta.natAbs := by
  cases mode with
  | clamp =>
      exact stepCoord_euclidean_dist (Or.inl rfl) hc h
  | zero =>
      exact stepCoord_euclidean_dist (Or.inr rfl) hc h
  | wrap =>
      simp only [stepCoord] at h
      split at h
      · cases h
      · rename_i hne
        have hdim : 0 < dim := by omega
        injection h with h'; subst h'
        exact toroidalAxisDist_wrap_le hdim hc

/-- Generate signed offsets `[-r, ..., r]` of length `2 * r + 1`. -/
def signedOffsets (r : Nat) : List Int :=
  (List.range (2 * r + 1)).map (fun (i : Nat) => (i : Int) - (r : Int))

theorem signedOffsets_bound {r : Nat} {d : Int} (h : d ∈ signedOffsets r) :
    d.natAbs ≤ r := by
  simp only [signedOffsets, List.mem_map, List.mem_range] at h
  obtain ⟨i, hi, rfl⟩ := h
  omega

/-- Remove duplicate indices from a neighbor list while preserving first-seen order. -/
def dedupNatList : List Nat → List Nat
  | [] => []
  | x :: xs =>
      let rest := dedupNatList xs
      if rest.contains x then rest else x :: rest

private theorem mem_dedupNatList {v : Nat} : ∀ {xs : List Nat}, v ∈ dedupNatList xs → v ∈ xs
  | [], h => by cases h
  | x :: xs, h => by
      simp only [dedupNatList] at h
      split at h
      · exact List.mem_cons_of_mem x (mem_dedupNatList h)
      · rcases List.mem_cons.mp h with rfl | hrest
        · exact List.mem_cons_self
        · exact List.mem_cons_of_mem x (mem_dedupNatList hrest)

/-- Raw stencil neighbor generator (may contain clamped self-loops or duplicates). -/
def neighborListRaw (sp : SpaceKind) (r : Nat) (b : BoundaryMode) (u : Nat) : List Nat :=
  match sp with
  | .fin n =>
      (signedOffsets r).filterMap fun d =>
        if d == 0 then none else stepCoord b n u d
  | .morton2d side =>
      if !isPow2 side then []
      else
        let (x, y) := morton2dDecode side u
        let offs := signedOffsets r
        offs.flatMap fun dx =>
          offs.filterMap fun dy =>
            if dx == 0 && dy == 0 then none
            else
              match stepCoord b side x dx, stepCoord b side y dy with
              | some x', some y' => some (morton2dEncode side x' y')
              | _, _ => none
  | .grid2d nx ny =>
      if nx == 0 || ny == 0 then []
      else
        let (x, y) := grid2dDecode nx ny u
        let offs := signedOffsets r
        offs.flatMap fun dx =>
          offs.filterMap fun dy =>
            if dx == 0 && dy == 0 then none
            else
              match stepCoord b nx x dx, stepCoord b ny y dy with
              | some x', some y' => some (grid2dEncode nx ny x' y')
              | _, _ => none
  | .morton3d side =>
      if !isPow2 side then []
      else
        let (x, y, z) := morton3dDecode side u
        let offs := signedOffsets r
        offs.flatMap fun dx =>
          offs.flatMap fun dy =>
            offs.filterMap fun dz =>
              if dx == 0 && dy == 0 && dz == 0 then none
              else
                match stepCoord b side x dx, stepCoord b side y dy, stepCoord b side z dz with
                | some x', some y', some z' => some (morton3dEncode side x' y' z')
                | _, _, _ => none
  | .grid3d nx ny nz =>
      if nx == 0 || ny == 0 || nz == 0 then []
      else
        let (x, y, z) := grid3dDecode nx ny nz u
        let offs := signedOffsets r
        offs.flatMap fun dx =>
          offs.flatMap fun dy =>
            offs.filterMap fun dz =>
              if dx == 0 && dy == 0 && dz == 0 then none
              else
                match stepCoord b nx x dx, stepCoord b ny y dy, stepCoord b nz z dz with
                | some x', some y', some z' => some (grid3dEncode nx ny nz x' y' z')
                | _, _, _ => none
  | .prod spA spB =>
      let cb := spB.card
      if cb == 0 then []
      else
        let (ua, ub) := prodDecodeNat cb u
        let fromA := (neighborListRaw spA r b ua).map (fun va => prodEncodeNat cb va ub)
        let fromB := (neighborListRaw spB r b ub).map (fun vb => prodEncodeNat cb ua vb)
        fromA ++ fromB

/-- Compute the deduplicated, self-loop-free list of neighbor indices of `u` in `sp`
    within radius `r` under `BoundaryMode`. -/
def neighborList (sp : SpaceKind) (r : Nat) (b : BoundaryMode) (u : Nat) : List Nat :=
  dedupNatList ((neighborListRaw sp r b u).filter (fun v => v != u))

private theorem neighborList_mem_raw_and_ne {sp : SpaceKind} {r : Nat} {b : BoundaryMode}
    {u v : Nat} (hv : v ∈ neighborList sp r b u) :
    v ∈ neighborListRaw sp r b u ∧ v ≠ u := by
  have h1 := mem_dedupNatList hv
  have h2 := List.mem_filter.mp h1
  refine ⟨h2.1, ?_⟩
  have hne := h2.2
  simp only [bne_iff_ne, ne_eq] at hne
  exact hne

/-- `neighborList` never emits a self-loop `(u, u)`, even under `BoundaryMode.clamp`. -/
theorem neighborList_no_self_loop (sp : SpaceKind) (r : Nat) (b : BoundaryMode) (u : Nat) :
    u ∉ neighborList sp r b u := by
  intro hmem
  exact (neighborList_mem_raw_and_ne hmem).2 rfl

/-- Complete directed neighbor edge list `(u, v)` over `sp` for stencil radius `r` and mode `b`. -/
def edgeList (sp : SpaceKind) (r : Nat) (b : BoundaryMode) : List (Nat × Nat) :=
  (List.range sp.card).flatMap fun u =>
    (neighborList sp r b u).map fun v => (u, v)

private theorem neighborListRaw_in_bounds : ∀ (sp : SpaceKind) (r : Nat) (b : BoundaryMode) (u v : Nat),
    sp.wf = true → u < sp.card → v ∈ neighborListRaw sp r b u → v < sp.card := by
  intro sp
  induction sp with
  | fin n =>
      intro r b u v _ _ hv
      simp only [neighborListRaw, List.mem_filterMap] at hv
      obtain ⟨d, _, hstep⟩ := hv
      split at hstep
      · cases hstep
      · exact stepCoord_lt hstep
  | morton2d side =>
      intro r b u v hwf _ hv
      simp only [SpaceKind.wf] at hwf
      simp only [neighborListRaw, hwf, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
        List.mem_flatMap, List.mem_filterMap] at hv
      obtain ⟨dx, _, dy, _, hstep⟩ := hv
      split at hstep
      · cases hstep
      · split at hstep
        · injection hstep with h'; subst h'
          exact morton2d_encode_lt side _ _ hwf
        · cases hstep
  | grid2d nx ny =>
      intro r b u v hwf _ hv
      simp only [SpaceKind.wf, Bool.and_eq_true, decide_eq_true_eq] at hwf
      have hnz : (nx == 0 || ny == 0) = false := by
        have h1 : (nx == 0) = false := by simp; omega
        have h2 : (ny == 0) = false := by simp; omega
        simp [h1, h2]
      simp only [neighborListRaw, hnz, Bool.false_eq_true, ↓reduceIte,
        List.mem_flatMap, List.mem_filterMap] at hv
      obtain ⟨dx, _, dy, _, hstep⟩ := hv
      split at hstep
      · cases hstep
      · split at hstep
        · rename_i x' y' hx' hy'
          injection hstep with h'; subst h'
          exact grid2d_encode_lt (stepCoord_lt hx') (stepCoord_lt hy')
        · cases hstep
  | morton3d side =>
      intro r b u v hwf _ hv
      simp only [SpaceKind.wf] at hwf
      simp only [neighborListRaw, hwf, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
        List.mem_flatMap, List.mem_filterMap] at hv
      obtain ⟨dx, _, dy, _, dz, _, hstep⟩ := hv
      split at hstep
      · cases hstep
      · split at hstep
        · injection hstep with h'; subst h'
          exact morton3d_encode_lt side _ _ _ hwf
        · cases hstep
  | grid3d nx ny nz =>
      intro r b u v hwf _ hv
      simp only [SpaceKind.wf, Bool.and_eq_true, decide_eq_true_eq] at hwf
      have hnz : (nx == 0 || ny == 0 || nz == 0) = false := by
        have h1 : (nx == 0) = false := by simp; omega
        have h2 : (ny == 0) = false := by simp; omega
        have h3 : (nz == 0) = false := by simp; omega
        simp [h1, h2, h3]
      simp only [neighborListRaw, hnz, Bool.false_eq_true, ↓reduceIte,
        List.mem_flatMap, List.mem_filterMap] at hv
      obtain ⟨dx, _, dy, _, dz, _, hstep⟩ := hv
      split at hstep
      · cases hstep
      · split at hstep
        · rename_i x' y' z' hx' hy' hz'
          injection hstep with h'; subst h'
          exact grid3d_encode_lt (stepCoord_lt hx') (stepCoord_lt hy') (stepCoord_lt hz')
        · cases hstep
  | prod spA spB iha ihb =>
      intro r b u v hwf hu hv
      simp only [SpaceKind.wf, Bool.and_eq_true] at hwf
      have hcb_pos : 0 < spB.card := SpaceKind.card_pos spB hwf.2
      have hcb_ne : (spB.card == 0) = false := by simp; omega
      simp only [neighborListRaw, hcb_ne, Bool.false_eq_true, ↓reduceIte,
        List.mem_append, List.mem_map] at hv
      simp only [SpaceKind.card] at hu ⊢
      have hdec := prodDecodeNat_lt hcb_pos hu
      rcases hv with ⟨va, hva, rfl⟩ | ⟨vb, hvb, rfl⟩
      · exact prodEncodeNat_lt (iha r b _ va hwf.1 hdec.1 hva) hdec.2
      · exact prodEncodeNat_lt hdec.1 (ihb r b _ vb hwf.2 hdec.2 hvb)

/-- Every neighbor returned by `neighborList` is strictly in bounds `< sp.card`. -/
theorem neighborList_in_bounds (sp : SpaceKind) (r : Nat) (b : BoundaryMode) (u v : Nat)
    (hwf : sp.wf = true) (hu : u < sp.card) (hv : v ∈ neighborList sp r b u) : v < sp.card :=
  neighborListRaw_in_bounds sp r b u v hwf hu (neighborList_mem_raw_and_ne hv).1

/-- Every `(u, v) ∈ edgeList sp r b` satisfies `u < sp.card ∧ v < sp.card`. -/
theorem edgeList_in_bounds (sp : SpaceKind) (r : Nat) (b : BoundaryMode)
    (hwf : sp.wf = true) :
    ∀ u v, (u, v) ∈ edgeList sp r b → u < sp.card ∧ v < sp.card := by
  intro u v hmem
  simp only [edgeList, List.mem_flatMap, List.mem_range, List.mem_map, Prod.mk.injEq] at hmem
  obtain ⟨u', hu', v', hv', rfl, rfl⟩ := hmem
  exact ⟨hu', neighborList_in_bounds sp r b u' v' hwf hu' hv'⟩

/-- Decode a spatial coordinate (embedding 2D into `(x, y, 0)` for unified Chebyshev distance). -/
def decode3dCoord (sp : SpaceKind) (u : Nat) : Nat × Nat × Nat :=
  match sp with
  | .morton2d side =>
      let (x, y) := morton2dDecode side u
      (x, y, 0)
  | .grid2d nx ny =>
      let (x, y) := grid2dDecode nx ny u
      (x, y, 0)
  | .morton3d side => morton3dDecode side u
  | .grid3d nx ny nz => grid3dDecode nx ny nz u
  | _ => (u, 0, 0)

/-- Dimensions `(nx, ny, nz)` for a 2D or 3D spatial space (`nz = 1` for 2D). -/
def dims3d (sp : SpaceKind) : Nat × Nat × Nat :=
  match sp with
  | .morton2d side => (side, side, 1)
  | .grid2d nx ny => (nx, ny, 1)
  | .morton3d side => (side, side, side)
  | .grid3d nx ny nz => (nx, ny, nz)
  | _ => (sp.card, 1, 1)

/-- Spatial-space predicate (`morton2d`, `grid2d`, `morton3d`, or `grid3d`). -/
def SpaceKind.isSpatial (sp : SpaceKind) : Prop :=
  (∃ side, sp = .morton2d side) ∨
  (∃ nx ny, sp = .grid2d nx ny) ∨
  (∃ side, sp = .morton3d side) ∨
  (∃ nx ny nz, sp = .grid3d nx ny nz)

/-- For `morton2d`, `grid2d`, `morton3d`, and `grid3d`, every `(u, v) ∈ edgeList sp r b`
    has Chebyshev distance `≤ r`. -/
theorem edgeList_chebyshev_bound (sp : SpaceKind) (r : Nat) (b : BoundaryMode)
    (hwf : sp.wf = true) (hsp : sp.isSpatial) :
    ∀ u v, (u, v) ∈ edgeList sp r b →
      let (nx, ny, nz) := dims3d sp
      chebyshev3d b nx ny nz (decode3dCoord sp u) (decode3dCoord sp v) ≤ r := by
  intro u v hmem
  simp only [edgeList, List.mem_flatMap, List.mem_range, List.mem_map, Prod.mk.injEq] at hmem
  obtain ⟨u', hu', v', hv', rfl, rfl⟩ := hmem
  have hvRaw := (neighborList_mem_raw_and_ne hv').1
  rcases hsp with ⟨side, rfl⟩ | ⟨nx, ny, rfl⟩ | ⟨side, rfl⟩ | ⟨nx, ny, nz, rfl⟩
  · simp only [SpaceKind.wf] at hwf
    simp only [neighborListRaw, hwf, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
      List.mem_flatMap, List.mem_filterMap] at hvRaw
    obtain ⟨dx, hdx, dy, hdy, hstep⟩ := hvRaw
    split at hstep
    · cases hstep
    · split at hstep
      · rename_i x' y' hx' hy'
        injection hstep with h'; subst h'
        have hlt := morton2d_decode_lt side u' hwf
        have hx'lt := stepCoord_lt hx'
        have hy'lt := stepCoord_lt hy'
        have hdec := morton2d_decode_encode side x' y' hwf hx'lt hy'lt
        simp only [dims3d, decode3dCoord, chebyshev3d, hdec]
        have hbx := Nat.le_trans (stepCoord_axisDist hlt.1 hx') (signedOffsets_bound hdx)
        have hby := Nat.le_trans (stepCoord_axisDist hlt.2 hy') (signedOffsets_bound hdy)
        have hbz : axisDist b 1 0 0 ≤ r := by cases b <;> simp [axisDist, euclideanAxisDist, toroidalAxisDist]
        exact Nat.max_le.mpr ⟨hbx, Nat.max_le.mpr ⟨hby, hbz⟩⟩
      · cases hstep
  · simp only [SpaceKind.wf, Bool.and_eq_true, decide_eq_true_eq] at hwf
    have hnz : (nx == 0 || ny == 0) = false := by
      have h1 : (nx == 0) = false := by simp; omega
      have h2 : (ny == 0) = false := by simp; omega
      simp [h1, h2]
    simp only [neighborListRaw, hnz, Bool.false_eq_true, ↓reduceIte,
      List.mem_flatMap, List.mem_filterMap] at hvRaw
    obtain ⟨dx, hdx, dy, hdy, hstep⟩ := hvRaw
    split at hstep
    · cases hstep
    · split at hstep
      · rename_i x' y' hx' hy'
        injection hstep with h'; subst h'
        have hlt := grid2d_decode_lt hwf.2 hu'
        have hy'lt := stepCoord_lt hy'
        have hdec := grid2d_decode_encode (nx := nx) (x := x') hwf.2 hy'lt
        simp only [dims3d, decode3dCoord, chebyshev3d, hdec]
        have hbx := Nat.le_trans (stepCoord_axisDist hlt.1 hx') (signedOffsets_bound hdx)
        have hby := Nat.le_trans (stepCoord_axisDist hlt.2 hy') (signedOffsets_bound hdy)
        have hbz : axisDist b 1 0 0 ≤ r := by cases b <;> simp [axisDist, euclideanAxisDist, toroidalAxisDist]
        exact Nat.max_le.mpr ⟨hbx, Nat.max_le.mpr ⟨hby, hbz⟩⟩
      · cases hstep
  · simp only [SpaceKind.wf] at hwf
    simp only [neighborListRaw, hwf, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
      List.mem_flatMap, List.mem_filterMap] at hvRaw
    obtain ⟨dx, hdx, dy, hdy, dz, hdz, hstep⟩ := hvRaw
    split at hstep
    · cases hstep
    · split at hstep
      · rename_i x' y' z' hx' hy' hz'
        injection hstep with h'; subst h'
        have hlt := morton3d_decode_lt side u' hwf
        have hx'lt := stepCoord_lt hx'
        have hy'lt := stepCoord_lt hy'
        have hz'lt := stepCoord_lt hz'
        have hdec := morton3d_decode_encode side x' y' z' hwf hx'lt hy'lt hz'lt
        simp only [dims3d, decode3dCoord, chebyshev3d, hdec]
        have hbx := Nat.le_trans (stepCoord_axisDist hlt.1 hx') (signedOffsets_bound hdx)
        have hby := Nat.le_trans (stepCoord_axisDist hlt.2.1 hy') (signedOffsets_bound hdy)
        have hbz := Nat.le_trans (stepCoord_axisDist hlt.2.2 hz') (signedOffsets_bound hdz)
        exact Nat.max_le.mpr ⟨hbx, Nat.max_le.mpr ⟨hby, hbz⟩⟩
      · cases hstep
  · simp only [SpaceKind.wf, Bool.and_eq_true, decide_eq_true_eq] at hwf
    have hnz : (nx == 0 || ny == 0 || nz == 0) = false := by
      have h1 : (nx == 0) = false := by simp; omega
      have h2 : (ny == 0) = false := by simp; omega
      have h3 : (nz == 0) = false := by simp; omega
      simp [h1, h2, h3]
    simp only [neighborListRaw, hnz, Bool.false_eq_true, ↓reduceIte,
      List.mem_flatMap, List.mem_filterMap] at hvRaw
    obtain ⟨dx, hdx, dy, hdy, dz, hdz, hstep⟩ := hvRaw
    split at hstep
    · cases hstep
    · split at hstep
      · rename_i x' y' z' hx' hy' hz'
        injection hstep with h'; subst h'
        have hlt := grid3d_decode_lt hwf.1.2 hwf.2 hu'
        have hy'lt := stepCoord_lt hy'
        have hz'lt := stepCoord_lt hz'
        have hdec := grid3d_decode_encode (nx := nx) (x := x') hwf.1.2 hwf.2 hy'lt hz'lt
        simp only [dims3d, decode3dCoord, chebyshev3d, hdec]
        have hbx := Nat.le_trans (stepCoord_axisDist hlt.1 hx') (signedOffsets_bound hdx)
        have hby := Nat.le_trans (stepCoord_axisDist hlt.2.1 hy') (signedOffsets_bound hdy)
        have hbz := Nat.le_trans (stepCoord_axisDist hlt.2.2 hz') (signedOffsets_bound hdz)
        exact Nat.max_le.mpr ⟨hbx, Nat.max_le.mpr ⟨hby, hbz⟩⟩
      · cases hstep

/-- Stronger pure Euclidean Chebyshev bound for non-wrapping boundaries (`clamp` / `zero`). -/
theorem edgeList_chebyshev_bound_euclidean (sp : SpaceKind) (r : Nat) (b : BoundaryMode)
    (hb : b = .clamp ∨ b = .zero) (hwf : sp.wf = true) (hsp : sp.isSpatial) :
    ∀ u v, (u, v) ∈ edgeList sp r b →
      chebyshev3dEuclidean (decode3dCoord sp u) (decode3dCoord sp v) ≤ r := by
  intro u v hmem
  have h := edgeList_chebyshev_bound sp r b hwf hsp u v hmem
  rcases hb with rfl | rfl <;> exact h

end WrelaLang
