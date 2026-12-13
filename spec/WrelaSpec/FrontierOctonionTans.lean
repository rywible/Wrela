/-
  WrelaSpec.FrontierOctonionTans — Phase 9 Frontier Mathematics & Proof-Carrying
  Certificates:
  1. Integral Octonions (Cayley-Dickson O over Z^8) & Spin(8) triality / Moufang
     identities:
     - Degen's 8-square norm identity: `N(a * b) = N(a) * N(b)`
     - Exact closed-form conjugate inverse: `a * conj(a) = N(a) * 1`, `conj(a) * a = N(a) * 1`
     - Moufang middle identity `(a * x) * (y * a) = a * (x * y) * a` and Spin(8)
       norm-preserving triality scaling (`N(L_u(x)) = N(u)*N(x)`, `N(B_u(x)) = N(u)^2*N(x)`)
     - Exact fixed-point truncation rounding bound for scaled octonion products
  2. Weyl-group W(E8) / Coxeter subgroup quotient folding:
     - Formal 2*E8 lattice invariant (uniform parity mod 2 + coordinate sum ≡ 0 mod 4)
     - Signed-permutation `W(D8) ⊂ W(E8)` action (`WeylSignPerm`) + block-Hadamard
       orthogonal involution `weylH4x2` in `W(E8)` (product of Hadamard reflections
       along `(1/2)(1^4,0^4)` and `(1/2)(0^4,1^4)`)
     - Proof of exact 2*E8 closure under both even-sign-flip permutations
       (`weylSignPerm_preserves_2E8`) and block-Hadamard `weylH4x2` (`weylH4x2_preserves_2E8`)
     - Exact inverse (`weylUnfold_inv`) and fundamental Weyl chamber certificate
       checker (`checkWeylChamberCert_sound`) covering both signed permutations and `weylH4x2`
  3. In-register `i8x16.swizzle` 4-bit LUT MatMul (T-MAC / E8P style):
     - Exact 4-bit partial-sum LUT equivalence (`lut4_matmul_exact`) over signed {-1, +1}
       4-bit weight nibbles
     - XOR sign-mask pushdown (`lut4_xor_sign_pushdown`)
     - Overflow-free `i16x8` accumulation soundness (`lut4_i16_accum_no_overflow`)
     - Concrete `v128` `evalLane .swizzle` lane-level T-MAC equivalence (`v128_swizzle_lut4_lane_exact`)
  4. Fused tANS (tabled Asymmetric Numeral Systems) register-only decompression:
     - Finite-state tANS encoder/decoder + table bijectivity & frequency certificate checker
     - Exact step bijection (`tans_step_roundtrip`) and full stream bijection
       (`tans_stream_roundtrip`)
     - Exact SIMD128 `evalLane .dotI16` (`i32x4.dot_i16x8_s`) equivalence (`evalLane_dotI16_exact`)
       and fused `tANS decode → Weyl E8 unfold → evalLane .dotI16` register-only
       pipeline soundness (`fused_tans_weyl_dot_v128_sound`)
  5. Anti-vacuity positive & negative certificate witnesses (`phase9_anti_vacuity_witnesses`),
     including Lean kernel certification of the exact 16-state `[9,4,2,1]` benchmark tANS table.

  TCB hygiene: zero `sorry`, `admit`, `axiom`, `native_decide`, `Float`, `partial`,
  `unsafe`, `opaque`, `extern`, `implemented_by`.
-/
import WrelaSpec.Eval

namespace WrelaSpec

/-! ## 1. Integral Octonions (Cayley–Dickson `O` over `Int^8`) & Spin(8) Triality -/

/-- An integral octonion `(c0, c1, c2, c3, c4, c5, c6, c7) ∈ Z^8`, represented
    via Cayley–Dickson doubling of Hamilton quaternions `H × H`. -/
structure Octonion where
  c0 : Int
  c1 : Int
  c2 : Int
  c3 : Int
  c4 : Int
  c5 : Int
  c6 : Int
  c7 : Int
  deriving DecidableEq, Repr, Inhabited

/-- Embed an integer scalar into `O`. -/
def octScalar (s : Int) : Octonion :=
  { c0 := s, c1 := 0, c2 := 0, c3 := 0, c4 := 0, c5 := 0, c6 := 0, c7 := 0 }

/-- Octonion negation. -/
def octNeg (a : Octonion) : Octonion :=
  { c0 := -a.c0, c1 := -a.c1, c2 := -a.c2, c3 := -a.c3,
    c4 := -a.c4, c5 := -a.c5, c6 := -a.c6, c7 := -a.c7 }

/-- Octonion addition. -/
def octAdd (a b : Octonion) : Octonion :=
  { c0 := a.c0 + b.c0, c1 := a.c1 + b.c1, c2 := a.c2 + b.c2, c3 := a.c3 + b.c3,
    c4 := a.c4 + b.c4, c5 := a.c5 + b.c5, c6 := a.c6 + b.c6, c7 := a.c7 + b.c7 }

/-- Octonion scalar multiplication. -/
def octScale (s : Int) (a : Octonion) : Octonion :=
  { c0 := s * a.c0, c1 := s * a.c1, c2 := s * a.c2, c3 := s * a.c3,
    c4 := s * a.c4, c5 := s * a.c5, c6 := s * a.c6, c7 := s * a.c7 }

/-- Octonion conjugate `conj(a) = (a0, -a1, -a2, -a3, -a4, -a5, -a6, -a7)`. -/
def octConj (a : Octonion) : Octonion :=
  { c0 := a.c0, c1 := -a.c1, c2 := -a.c2, c3 := -a.c3,
    c4 := -a.c4, c5 := -a.c5, c6 := -a.c6, c7 := -a.c7 }

/-- Squared Euclidean norm `N(a) = ∑_{i=0}^7 a_i^2`. -/
def octNorm (a : Octonion) : Int :=
  a.c0 * a.c0 + a.c1 * a.c1 + a.c2 * a.c2 + a.c3 * a.c3 +
  a.c4 * a.c4 + a.c5 * a.c5 + a.c6 * a.c6 + a.c7 * a.c7

/-- Cayley–Dickson octonion multiplication `(p, q) * (r, s) = (p*r - conj(s)*q, s*p + q*conj(r))`
    expanded directly in the 8 standard basis coordinates `(1, e1..e7)`. -/
def octMul (a b : Octonion) : Octonion :=
  -- p = (a0,a1,a2,a3), q = (a4,a5,a6,a7), r = (b0,b1,b2,b3), s = (b4,b5,b6,b7)
  -- pr = p * r
  let pr0 := a.c0 * b.c0 - a.c1 * b.c1 - a.c2 * b.c2 - a.c3 * b.c3
  let pr1 := a.c0 * b.c1 + a.c1 * b.c0 + a.c2 * b.c3 - a.c3 * b.c2
  let pr2 := a.c0 * b.c2 - a.c1 * b.c3 + a.c2 * b.c0 + a.c3 * b.c1
  let pr3 := a.c0 * b.c3 + a.c1 * b.c2 - a.c2 * b.c1 + a.c3 * b.c0
  -- conj(s) * q where conj(s) = (b4, -b5, -b6, -b7)
  let sq0 := b.c4 * a.c4 + b.c5 * a.c5 + b.c6 * a.c6 + b.c7 * a.c7
  let sq1 := b.c4 * a.c5 - b.c5 * a.c4 - b.c6 * a.c7 + b.c7 * a.c6
  let sq2 := b.c4 * a.c6 + b.c5 * a.c7 - b.c6 * a.c4 - b.c7 * a.c5
  let sq3 := b.c4 * a.c7 - b.c5 * a.c6 + b.c6 * a.c5 - b.c7 * a.c4
  -- s * p
  let sp0 := b.c4 * a.c0 - b.c5 * a.c1 - b.c6 * a.c2 - b.c7 * a.c3
  let sp1 := b.c4 * a.c1 + b.c5 * a.c0 + b.c6 * a.c3 - b.c7 * a.c2
  let sp2 := b.c4 * a.c2 - b.c5 * a.c3 + b.c6 * a.c0 + b.c7 * a.c1
  let sp3 := b.c4 * a.c3 + b.c5 * a.c2 - b.c6 * a.c1 + b.c7 * a.c0
  -- q * conj(r) where conj(r) = (b0, -b1, -b2, -b3)
  let qr0 := a.c4 * b.c0 + a.c5 * b.c1 + a.c6 * b.c2 + a.c7 * b.c3
  let qr1 := -a.c4 * b.c1 + a.c5 * b.c0 - a.c6 * b.c3 + a.c7 * b.c2
  let qr2 := -a.c4 * b.c2 + a.c5 * b.c3 + a.c6 * b.c0 - a.c7 * b.c1
  let qr3 := -a.c4 * b.c3 - a.c5 * b.c2 + a.c6 * b.c1 + a.c7 * b.c0
  { c0 := pr0 - sq0, c1 := pr1 - sq1, c2 := pr2 - sq2, c3 := pr3 - sq3,
    c4 := sp0 + qr0, c5 := sp1 + qr1, c6 := sp2 + qr2, c7 := sp3 + qr3 }

private theorem int_mul_self_nonneg (x : Int) : 0 ≤ x * x := by
  by_cases h : 0 ≤ x
  · exact Int.mul_nonneg h h
  · have h' : 0 ≤ -x := by omega
    have hmul := Int.mul_nonneg h' h'
    grind

theorem octNorm_nonneg (a : Octonion) : 0 ≤ octNorm a := by
  unfold octNorm
  have h0 := int_mul_self_nonneg a.c0
  have h1 := int_mul_self_nonneg a.c1
  have h2 := int_mul_self_nonneg a.c2
  have h3 := int_mul_self_nonneg a.c3
  have h4 := int_mul_self_nonneg a.c4
  have h5 := int_mul_self_nonneg a.c5
  have h6 := int_mul_self_nonneg a.c6
  have h7 := int_mul_self_nonneg a.c7
  omega

theorem octConj_conj (a : Octonion) : octConj (octConj a) = a := by
  cases a; simp [octConj]

theorem octNorm_conj (a : Octonion) : octNorm (octConj a) = octNorm a := by
  cases a; simp only [octConj, octNorm]; grind

/-- **Degen's 8-Square Norm Identity** (composition algebra theorem for `O`):
    `N(a * b) = N(a) * N(b)` for all integral octonions `a, b ∈ Z^8`. -/
theorem octonion_norm_mul (a b : Octonion) :
    octNorm (octMul a b) = octNorm a * octNorm b := by
  cases a with | mk a0 a1 a2 a3 a4 a5 a6 a7 =>
  cases b with | mk b0 b1 b2 b3 b4 b5 b6 b7 =>
  simp only [octNorm, octMul]
  -- Proved algebraically via Lean 4 core `grind` / ring normalization!
  grind

/-- Exact closed-form right inverse identity: `a * conj(a) = N(a) * 1`. -/
theorem octMul_conj_right (a : Octonion) :
    octMul a (octConj a) = octScalar (octNorm a) := by
  cases a with | mk a0 a1 a2 a3 a4 a5 a6 a7 =>
  simp only [octMul, octConj, octScalar, octNorm]
  congr 1 <;> grind

/-- Exact closed-form left inverse identity: `conj(a) * a = N(a) * 1`. -/
theorem octMul_conj_left (a : Octonion) :
    octMul (octConj a) a = octScalar (octNorm a) := by
  cases a with | mk a0 a1 a2 a3 a4 a5 a6 a7 =>
  simp only [octMul, octConj, octScalar, octNorm]
  congr 1 <;> grind

/-- Exact `@reversible` left-multiplication inverse theorem:
    multiplying by `conj(u)` undoes left multiplication by `u` up to exact scalar `N(u)`. -/
theorem octMul_left_cancel_conj (u x : Octonion) :
    octMul (octConj u) (octMul u x) = octScale (octNorm u) x := by
  cases u with | mk u0 u1 u2 u3 u4 u5 u6 u7 =>
  cases x with | mk x0 x1 x2 x3 x4 x5 x6 x7 =>
  simp only [octMul, octConj, octScale, octNorm]
  congr 1 <;> grind

/-- Exact `@reversible` right-multiplication inverse theorem:
    multiplying on the right by `conj(u)` undoes right multiplication by `u` up to `N(u)`. -/
theorem octMul_right_cancel_conj (x u : Octonion) :
    octMul (octMul x u) (octConj u) = octScale (octNorm u) x := by
  cases u with | mk u0 u1 u2 u3 u4 u5 u6 u7 =>
  cases x with | mk x0 x1 x2 x3 x4 x5 x6 x7 =>
  simp only [octMul, octConj, octScale, octNorm]
  congr 1 <;> grind

/-- **Middle Moufang / Spin(8) Triality Identity**:
    `(u * x) * (y * u) = u * ((x * y) * u)` for all integral octonions `u, x, y ∈ Z^8`.
    Combined with Degen's 8-square identity, this certifies Spin(8) triality
    layers `(L_u, R_u, B_u)` with 4×–8× fewer parameters than dense 8×8 orthogonal matrices. -/
theorem octonion_moufang_middle (u x y : Octonion) :
    octMul (octMul u x) (octMul y u) = octMul u (octMul (octMul x y) u) := by
  cases u with | mk u0 u1 u2 u3 u4 u5 u6 u7 =>
  cases x with | mk x0 x1 x2 x3 x4 x5 x6 x7 =>
  cases y with | mk y0 y1 y2 y3 y4 y5 y6 y7 =>
  simp only [octMul]
  congr 1 <;> grind

/-- **Spin(8) Triality Norm Preservation**:
    Left (`L_u x = u * x`), right (`R_u x = x * u`), and bimodule (`B_u x = (u * x) * u`)
    triality operators scale squared norms by exact factors `N(u)`, `N(u)`, `N(u)^2`. -/
theorem octonion_spin8_triality_norms (u x : Octonion) :
    octNorm (octMul u x) = octNorm u * octNorm x ∧
    octNorm (octMul x u) = octNorm x * octNorm u ∧
    octNorm (octMul (octMul u x) u) = octNorm u * octNorm u * octNorm x := by
  refine ⟨octonion_norm_mul u x, octonion_norm_mul x u, ?_⟩
  rw [octonion_norm_mul, octonion_norm_mul]
  grind

/-- Exact Euclidean right-shift rounding of an octonion by `S > 0` (e.g., `S = 2^k`
    for fixed-point `fix16`/`q15` octonion layers). -/
def octDivScale (a : Octonion) (S : Int) : Octonion :=
  { c0 := a.c0 / S, c1 := a.c1 / S, c2 := a.c2 / S, c3 := a.c3 / S,
    c4 := a.c4 / S, c5 := a.c5 / S, c6 := a.c6 / S, c7 := a.c7 / S }

/-- Per-coordinate fixed-point rounding error bound: for any `S > 0`,
    `0 ≤ c - S * (c / S) < S`, hence `|c - S * (c / S)| < S`. -/
private theorem int_ediv_rem_bound (c S : Int) (hS : 0 < S) :
    0 ≤ c - S * (c / S) ∧ c - S * (c / S) < S := by
  have hmod := Int.mul_ediv_add_emod c S
  have h0 : 0 ≤ c % S := Int.emod_nonneg c (by omega)
  have h1 : c % S < S := Int.emod_lt_of_pos c hS
  omega

/-- **Fixed-Point Octonion Layer Rounding Bound**:
    Quantizing an exact octonion product `p = octMul a b` by integer scale `S > 0`
    produces quantized octonion `q = octDivScale p S` whose reconstruction error
    `r = p - S * q` satisfies `0 ≤ r_i < S` in every coordinate and total squared
    L2 rounding error `octNorm r < 8 * S * S` (equivalently `≤ 8 * (S - 1)^2`). -/
theorem octMul_fixed_point_round_bound (a b : Octonion) (S : Int) (hS : 0 < S) :
    let p := octMul a b
    let q := octDivScale p S
    let r : Octonion :=
      { c0 := p.c0 - S * q.c0, c1 := p.c1 - S * q.c1,
        c2 := p.c2 - S * q.c2, c3 := p.c3 - S * q.c3,
        c4 := p.c4 - S * q.c4, c5 := p.c5 - S * q.c5,
        c6 := p.c6 - S * q.c6, c7 := p.c7 - S * q.c7 }
    (0 ≤ r.c0 ∧ r.c0 < S) ∧ (0 ≤ r.c1 ∧ r.c1 < S) ∧
    (0 ≤ r.c2 ∧ r.c2 < S) ∧ (0 ≤ r.c3 ∧ r.c3 < S) ∧
    (0 ≤ r.c4 ∧ r.c4 < S) ∧ (0 ≤ r.c5 ∧ r.c5 < S) ∧
    (0 ≤ r.c6 ∧ r.c6 < S) ∧ (0 ≤ r.c7 ∧ r.c7 < S) ∧
    octNorm r ≤ 8 * (S - 1) * (S - 1) := by
  intro p q r
  have b0 := int_ediv_rem_bound p.c0 S hS
  have b1 := int_ediv_rem_bound p.c1 S hS
  have b2 := int_ediv_rem_bound p.c2 S hS
  have b3 := int_ediv_rem_bound p.c3 S hS
  have b4 := int_ediv_rem_bound p.c4 S hS
  have b5 := int_ediv_rem_bound p.c5 S hS
  have b6 := int_ediv_rem_bound p.c6 S hS
  have b7 := int_ediv_rem_bound p.c7 S hS
  have sq_le : ∀ z : Int, 0 ≤ z → z < S → z * z ≤ (S - 1) * (S - 1) := by
    intro z hz1 hz2
    have hle : z ≤ S - 1 := by omega
    have h1 : z * z ≤ z * (S - 1) := Int.mul_le_mul_of_nonneg_left hle hz1
    have h2 : z * (S - 1) ≤ (S - 1) * (S - 1) := Int.mul_le_mul_of_nonneg_right hle (by omega)
    omega
  refine ⟨b0, b1, b2, b3, b4, b5, b6, b7, ?_⟩
  unfold octNorm
  have s0 := sq_le r.c0 b0.1 b0.2
  have s1 := sq_le r.c1 b1.1 b1.2
  have s2 := sq_le r.c2 b2.1 b2.2
  have s3 := sq_le r.c3 b3.1 b3.2
  have s4 := sq_le r.c4 b4.1 b4.2
  have s5 := sq_le r.c5 b5.1 b5.2
  have s6 := sq_le r.c6 b6.1 b6.2
  have s7 := sq_le r.c7 b7.1 b7.2
  have h8 : 8 * ((S - 1) * (S - 1)) = 8 * (S - 1) * (S - 1) := by grind
  omega

/-! ## 2. Weyl-Group `W(E8)` / Coxeter Subgroup Quotient Folding -/

/-- An 8D integer vector represented as a function `Fin 8 → Int`. -/
abbrev Vec8Int := Fin 8 → Int

/-- Scaled `2 * E8` lattice membership predicate:
    all 8 coordinates share the same parity mod 2 (either all even `D8` or all odd `D8+1`),
    and their coordinate sum is divisible by 4. -/
def isScaled2E8 (v : Vec8Int) : Prop :=
  (∀ i : Fin 8, v i % 2 = v 0 % 2) ∧
  (v 0 + v 1 + v 2 + v 3 + v 4 + v 5 + v 6 + v 7) % 4 = 0

/-- Decidable Boolean checker for `isScaled2E8` over an 8-element `List Int`. -/
def checkScaled2E8List (xs : List Int) : Bool :=
  match xs with
  | [x0, x1, x2, x3, x4, x5, x6, x7] =>
      let p := x0 % 2
      (x1 % 2 == p) && (x2 % 2 == p) && (x3 % 2 == p) &&
      (x4 % 2 == p) && (x5 % 2 == p) && (x6 % 2 == p) && (x7 % 2 == p) &&
      ((x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7) % 4 == 0)
  | _ => false

/-- A Coxeter signed-permutation element of the `D8 ⊂ W(E8)` subgroup:
    `perm : Fin 8 → Fin 8` is a bijection (coordinate permutation) and
    `signMask : Nat` flips the sign of coordinate `i` when bit `i` is set.
    For `2*E8` closure, `signMask` has even popcount (or `v` is in `D8` where all
    coords are even, or any even number of odd coords are negated). -/
structure WeylSignPerm where
  perm : Fin 8 → Fin 8
  invPerm : Fin 8 → Fin 8
  signMask : Nat

/-- Bit `i` of `mask` is set. -/
def bitAt (mask i : Nat) : Bool := (mask >>> i) % 2 == 1

/-- Sign factor `+1` or `-1` from `signMask` at lane `i`. -/
def weylSign (signMask : Nat) (i : Nat) : Int :=
  if bitAt signMask i then -1 else 1

/-- Apply a Weyl signed permutation: `(g · v)_i = s_i * v_{perm(i)}`. -/
def applyWeylSignPerm (g : WeylSignPerm) (v : Vec8Int) : Vec8Int :=
  fun i => weylSign g.signMask i.val * v (g.perm i)

/-- Inverse Weyl signed permutation: `(g⁻¹ · w)_j = s_{invPerm(j)} * w_{invPerm(j)}`. -/
def applyWeylSignPermInv (g : WeylSignPerm) (w : Vec8Int) : Vec8Int :=
  fun j => weylSign g.signMask (g.invPerm j).val * w (g.invPerm j)

/-- Popcount of the low 8 bits of `mask`. -/
def popcnt8Nat (mask : Nat) : Nat :=
  (if bitAt mask 0 then 1 else 0) + (if bitAt mask 1 then 1 else 0) +
  (if bitAt mask 2 then 1 else 0) + (if bitAt mask 3 then 1 else 0) +
  (if bitAt mask 4 then 1 else 0) + (if bitAt mask 5 then 1 else 0) +
  (if bitAt mask 6 then 1 else 0) + (if bitAt mask 7 then 1 else 0)

/-- Validity predicate for a `WeylSignPerm` element of the `W(D8) ⊂ W(E8)` subgroup:
    `invPerm` is two-sided inverse to `perm`, and `signMask` has even popcount. -/
def weylSignPermOk (g : WeylSignPerm) : Prop :=
  (∀ i : Fin 8, g.invPerm (g.perm i) = i) ∧
  (∀ j : Fin 8, g.perm (g.invPerm j) = j) ∧
  popcnt8Nat g.signMask % 2 = 0

/-- Exact inverse theorem for Weyl `W(D8) ⊂ W(E8)` unfolding:
    `g⁻¹ (g v) = v` for every `v : Vec8Int`. -/
theorem weylSignPerm_inv_exact (g : WeylSignPerm) (hg : weylSignPermOk g) (v : Vec8Int) :
    applyWeylSignPermInv g (applyWeylSignPerm g v) = v := by
  funext j
  simp only [applyWeylSignPermInv, applyWeylSignPerm, hg.2.1 j]
  unfold weylSign
  cases bitAt g.signMask (g.invPerm j).val <;> simp

/-- Helper: negating an integer preserves parity mod 2. -/
private theorem neg_mod2_eq (x : Int) : (-x) % 2 = x % 2 := by omega

/-- Helper: for any integer `x`, `((-x) - x) % 4 = (2 * (x % 2)) % 4`. -/
private theorem neg_sub_mod4 (x : Int) : ((-x) - x) % 4 = (2 * (x % 2)) % 4 := by omega

/-- Helper: sum of a permutation of 8 elements equals the original sum. -/
private theorem sum8_perm_eq (p inv : Fin 8 → Fin 8)
    (h1 : ∀ i, inv (p i) = i) (h2 : ∀ j, p (inv j) = j) (v : Vec8Int) :
    v (p 0) + v (p 1) + v (p 2) + v (p 3) + v (p 4) + v (p 5) + v (p 6) + v (p 7) =
    v 0 + v 1 + v 2 + v 3 + v 4 + v 5 + v 6 + v 7 := by
  -- Both sides are sums of `v` over `Fin 8`, where `p` is a bijection on `Fin 8`.
  -- We prove by showing the list `[p 0, ..., p 7]` is a permutation of `[0, ..., 7]`
  -- via counting occurrences of each `k : Fin 8`.
  have hinj : ∀ a b : Fin 8, p a = p b → a = b := by
    intro a b hab
    have := congrArg inv hab
    rw [h1 a, h1 b] at this
    exact this
  have hsurj : ∀ k : Fin 8, ∃ i : Fin 8, p i = k := fun k => ⟨inv k, h2 k⟩
  -- Express each `v (p i)` as `∑_{k : Fin 8} (if p i == k then v k else 0)` and swap sums!
  have hdecomp : ∀ i : Fin 8,
      v (p i) =
      (if p i = 0 then v 0 else 0) + (if p i = 1 then v 1 else 0) +
      (if p i = 2 then v 2 else 0) + (if p i = 3 then v 3 else 0) +
      (if p i = 4 then v 4 else 0) + (if p i = 5 then v 5 else 0) +
      (if p i = 6 then v 6 else 0) + (if p i = 7 then v 7 else 0) := by
    intro i
    match hpi : p i with
    | ⟨0, _⟩ => simp
    | ⟨1, _⟩ => simp
    | ⟨2, _⟩ => simp
    | ⟨3, _⟩ => simp
    | ⟨4, _⟩ => simp
    | ⟨5, _⟩ => simp
    | ⟨6, _⟩ => simp
    | ⟨7, _⟩ => simp
  have hcol : ∀ k : Fin 8,
      (if p 0 = k then v k else 0) + (if p 1 = k then v k else 0) +
      (if p 2 = k then v k else 0) + (if p 3 = k then v k else 0) +
      (if p 4 = k then v k else 0) + (if p 5 = k then v k else 0) +
      (if p 6 = k then v k else 0) + (if p 7 = k then v k else 0) = v k := by
    intro k
    obtain ⟨i0, hi0⟩ := hsurj k
    have huniq : ∀ j : Fin 8, (p j = k) ↔ (j = i0) := by
      intro j
      constructor
      · intro hj; exact hinj j i0 (hj.trans hi0.symm)
      · intro hj; subst hj; exact hi0
    simp only [huniq]
    match i0 with
    | ⟨0, _⟩ => simp
    | ⟨1, _⟩ => simp
    | ⟨2, _⟩ => simp
    | ⟨3, _⟩ => simp
    | ⟨4, _⟩ => simp
    | ⟨5, _⟩ => simp
    | ⟨6, _⟩ => simp
    | ⟨7, _⟩ => simp
  rw [hdecomp 0, hdecomp 1, hdecomp 2, hdecomp 3, hdecomp 4, hdecomp 5, hdecomp 6, hdecomp 7]
  have c0 := hcol 0; have c1 := hcol 1; have c2 := hcol 2; have c3 := hcol 3
  have c4 := hcol 4; have c5 := hcol 5; have c6 := hcol 6; have c7 := hcol 7
  omega

/-- **Weyl Group `W(D8) ⊂ W(E8)` Closure Theorem**:
    Every signed permutation with even sign-flip popcount preserves the `2*E8`
    lattice invariant (`isScaled2E8`). This certifies collapsing any `W(D8)`-orbit
    in the E8 codebook to a single fundamental-chamber representative. -/
theorem weylSignPerm_preserves_2E8 (g : WeylSignPerm) (hg : weylSignPermOk g)
    (v : Vec8Int) (hv : isScaled2E8 v) :
    isScaled2E8 (applyWeylSignPerm g v) := by
  obtain ⟨hinv1, hinv2, hpop⟩ := hg
  obtain ⟨hpar, hsum⟩ := hv
  constructor
  · intro i
    simp only [applyWeylSignPerm, weylSign]
    have hp_i : v (g.perm i) % 2 = v 0 % 2 := hpar (g.perm i)
    have hp_0 : v (g.perm 0) % 2 = v 0 % 2 := hpar (g.perm 0)
    cases bitAt g.signMask i.val <;> cases bitAt g.signMask (0 : Fin 8).val <;>
      simp only [Bool.false_eq_true, ↓reduceIte, Int.one_mul, Int.neg_mul] <;> omega
  · simp only [applyWeylSignPerm]
    have hps := sum8_perm_eq g.perm g.invPerm hinv1 hinv2 v
    have hstep : ∀ i : Fin 8,
        ∃ q : Int,
          weylSign g.signMask i.val * v (g.perm i) - v (g.perm i) =
            4 * q + (if bitAt g.signMask i.val then 2 else 0) * (v 0 % 2) := by
      intro i
      have hpi := hpar (g.perm i)
      unfold weylSign
      cases bitAt g.signMask i.val
      · exact ⟨0, by simp⟩
      · simp only [↓reduceIte, Int.neg_mul, Int.one_mul]
        exact ⟨-(v (g.perm i) / 2 + v 0 % 2), by omega⟩
    obtain ⟨q0, hq0⟩ := hstep 0
    obtain ⟨q1, hq1⟩ := hstep 1
    obtain ⟨q2, hq2⟩ := hstep 2
    obtain ⟨q3, hq3⟩ := hstep 3
    obtain ⟨q4, hq4⟩ := hstep 4
    obtain ⟨q5, hq5⟩ := hstep 5
    obtain ⟨q6, hq6⟩ := hstep 6
    obtain ⟨q7, hq7⟩ := hstep 7
    have hfin0 : (0 : Fin 8).val = 0 := rfl
    have hfin1 : (1 : Fin 8).val = 1 := rfl
    have hfin2 : (2 : Fin 8).val = 2 := rfl
    have hfin3 : (3 : Fin 8).val = 3 := rfl
    have hfin4 : (4 : Fin 8).val = 4 := rfl
    have hfin5 : (5 : Fin 8).val = 5 := rfl
    have hfin6 : (6 : Fin 8).val = 6 := rfl
    have hfin7 : (7 : Fin 8).val = 7 := rfl
    simp only [hfin0, hfin1, hfin2, hfin3, hfin4, hfin5, hfin6, hfin7] at hq0 hq1 hq2 hq3 hq4 hq5 hq6 hq7 ⊢
    have hpop_int :
        ((if bitAt g.signMask 0 then (1 : Int) else 0) +
         (if bitAt g.signMask 1 then 1 else 0) +
         (if bitAt g.signMask 2 then 1 else 0) +
         (if bitAt g.signMask 3 then 1 else 0) +
         (if bitAt g.signMask 4 then 1 else 0) +
         (if bitAt g.signMask 5 then 1 else 0) +
         (if bitAt g.signMask 6 then 1 else 0) +
         (if bitAt g.signMask 7 then 1 else 0)) % 2 = 0 := by
      have hcast : ∀ b : Bool, ((if b = true then 1 else 0 : Nat) : Int) = if b = true then 1 else 0 := by
        intro b; cases b <;> rfl
      have hmod_int : ((popcnt8Nat g.signMask : Int) % 2) = 0 := by
        have := congrArg (fun n : Nat => (n : Int)) hpop
        simpa [Int.natCast_emod] using this
      unfold popcnt8Nat at hmod_int
      simp only [Int.natCast_add, hcast] at hmod_int
      exact hmod_int
    have hsum_diff :
        (weylSign g.signMask 0 * v (g.perm 0) + weylSign g.signMask 1 * v (g.perm 1) +
         weylSign g.signMask 2 * v (g.perm 2) + weylSign g.signMask 3 * v (g.perm 3) +
         weylSign g.signMask 4 * v (g.perm 4) + weylSign g.signMask 5 * v (g.perm 5) +
         weylSign g.signMask 6 * v (g.perm 6) + weylSign g.signMask 7 * v (g.perm 7)) -
        (v (g.perm 0) + v (g.perm 1) + v (g.perm 2) + v (g.perm 3) +
         v (g.perm 4) + v (g.perm 5) + v (g.perm 6) + v (g.perm 7)) =
        4 * (q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7) +
        2 * (v 0 % 2) *
          ((if bitAt g.signMask 0 then (1 : Int) else 0) +
           (if bitAt g.signMask 1 then 1 else 0) +
           (if bitAt g.signMask 2 then 1 else 0) +
           (if bitAt g.signMask 3 then 1 else 0) +
           (if bitAt g.signMask 4 then 1 else 0) +
           (if bitAt g.signMask 5 then 1 else 0) +
           (if bitAt g.signMask 6 then 1 else 0) +
           (if bitAt g.signMask 7 then 1 else 0)) := by
      have hmul2 : ∀ b : Bool, (if b then (2 : Int) else 0) * (v 0 % 2) =
          2 * (v 0 % 2) * (if b then 1 else 0) := by
        intro b; cases b <;> grind
      grind
    have hv0 : v 0 % 2 = 0 ∨ v 0 % 2 = 1 := by omega
    rcases hv0 with hv0 | hv0 <;>
    · rw [hv0] at hsum_diff
      omega

/-- Block-Hadamard orthogonal involution `(1/2)(H_4 ⊕ H_4) ∈ W(E8)` (determinant `+1`,
    product of orthogonal Weyl reflections along `(1/2)(1,1,1,1,0,0,0,0)` and
    `(1/2)(0,0,0,0,1,1,1,1)`): maps each 4-tuple `(x0,x1,x2,x3)` to
    `((x0+x1+x2+x3)/2, (x0-x1+x2-x3)/2, (x0+x1-x2-x3)/2, (x0-x1-x2+x3)/2)`. -/
def weylH4Block (x0 x1 x2 x3 : Int) : Int × Int × Int × Int :=
  ((x0 + x1 + x2 + x3) / 2,
   (x0 - x1 + x2 - x3) / 2,
   (x0 + x1 - x2 - x3) / 2,
   (x0 - x1 - x2 + x3) / 2)

/-- Full 8D block-Hadamard Weyl operator `weylH4x2 : Vec8Int → Vec8Int` in `W(E8)`. -/
def weylH4x2 (v : Vec8Int) : Vec8Int :=
  let (y0, y1, y2, y3) := weylH4Block (v 0) (v 1) (v 2) (v 3)
  let (y4, y5, y6, y7) := weylH4Block (v 4) (v 5) (v 6) (v 7)
  fun i =>
    match i with
    | ⟨0, _⟩ => y0 | ⟨1, _⟩ => y1 | ⟨2, _⟩ => y2 | ⟨3, _⟩ => y3
    | ⟨4, _⟩ => y4 | ⟨5, _⟩ => y5 | ⟨6, _⟩ => y6 | ⟨7, _⟩ => y7

/-- Each 4D Hadamard block is an exact involution on same-parity 4-tuples
    (`x0 ≡ x1 ≡ x2 ≡ x3 (mod 2)`). -/
theorem weylH4Block_involutive (x0 x1 x2 x3 : Int)
    (h1 : x1 % 2 = x0 % 2) (h2 : x2 % 2 = x0 % 2) (h3 : x3 % 2 = x0 % 2) :
    let (y0, y1, y2, y3) := weylH4Block x0 x1 x2 x3
    weylH4Block y0 y1 y2 y3 = (x0, x1, x2, x3) := by
  simp only [weylH4Block, Prod.mk.injEq]
  omega

/-- Each 4D Hadamard block preserves squared L2 norm on same-parity 4-tuples. -/
theorem weylH4Block_preserves_norm (x0 x1 x2 x3 : Int)
    (h1 : x1 % 2 = x0 % 2) (h2 : x2 % 2 = x0 % 2) (h3 : x3 % 2 = x0 % 2) :
    let (y0, y1, y2, y3) := weylH4Block x0 x1 x2 x3
    y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3 = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 := by
  dsimp only [weylH4Block]
  have hd0 : 2 * ((x0 + x1 + x2 + x3) / 2) = x0 + x1 + x2 + x3 := by omega
  have hd1 : 2 * ((x0 - x1 + x2 - x3) / 2) = x0 - x1 + x2 - x3 := by omega
  have hd2 : 2 * ((x0 + x1 - x2 - x3) / 2) = x0 + x1 - x2 - x3 := by omega
  have hd3 : 2 * ((x0 - x1 - x2 + x3) / 2) = x0 - x1 - x2 + x3 := by omega
  grind

private theorem weylH4Block_props (a b c d : Int)
    (h1 : b % 2 = a % 2) (h2 : c % 2 = a % 2) (h3 : d % 2 = a % 2) :
    let r := weylH4Block a b c d
    r.2.1 % 2 = r.1 % 2 ∧
    r.2.2.1 % 2 = r.1 % 2 ∧
    r.2.2.2 % 2 = r.1 % 2 ∧
    r.1 + r.2.1 + r.2.2.1 + r.2.2.2 = 2 * a ∧
    2 * r.1 = a + b + c + d := by
  simp only [weylH4Block]
  omega

/-- **8D Block-Hadamard Weyl Involution Theorem**:
    `weylH4x2 (weylH4x2 v) = v` for every `v ∈ 2*E8`. -/
theorem weylH4x2_involutive (v : Vec8Int) (hv : isScaled2E8 v) :
    weylH4x2 (weylH4x2 v) = v := by
  obtain ⟨hpar, _⟩ := hv
  have p1 := hpar 1; have p2 := hpar 2; have p3 := hpar 3
  have p4 := hpar 4; have p5 := hpar 5; have p6 := hpar 6; have p7 := hpar 7
  have hiA := weylH4Block_involutive (v 0) (v 1) (v 2) (v 3) p1 p2 p3
  have hiB := weylH4Block_involutive (v 4) (v 5) (v 6) (v 7)
    (by omega) (by omega) (by omega)
  have a0 : (weylH4Block (weylH4Block (v 0) (v 1) (v 2) (v 3)).1
      (weylH4Block (v 0) (v 1) (v 2) (v 3)).2.1
      (weylH4Block (v 0) (v 1) (v 2) (v 3)).2.2.1
      (weylH4Block (v 0) (v 1) (v 2) (v 3)).2.2.2).1 = v 0 := congrArg (fun p => p.1) hiA
  have a1 := congrArg (fun p => p.2.1) hiA
  have a2 := congrArg (fun p => p.2.2.1) hiA
  have a3 := congrArg (fun p => p.2.2.2) hiA
  have b0 := congrArg (fun p => p.1) hiB
  have b1 := congrArg (fun p => p.2.1) hiB
  have b2 := congrArg (fun p => p.2.2.1) hiB
  have b3 := congrArg (fun p => p.2.2.2) hiB
  funext i
  rcases i with ⟨idx, hi⟩
  match idx with
  | 0 => exact a0
  | 1 => exact a1
  | 2 => exact a2
  | 3 => exact a3
  | 4 => exact b0
  | 5 => exact b1
  | 6 => exact b2
  | 7 => exact b3

/-- **8D Block-Hadamard `2*E8` Closure Theorem**:
    `weylH4x2` preserves `isScaled2E8` (uniform parity mod 2 and coordinate sum ≡ 0 mod 4)
    for every `v ∈ 2*E8`. -/
theorem weylH4x2_preserves_2E8 (v : Vec8Int) (hv : isScaled2E8 v) :
    isScaled2E8 (weylH4x2 v) := by
  obtain ⟨hpar, hsum⟩ := hv
  have p1 := hpar 1; have p2 := hpar 2; have p3 := hpar 3
  have p4 := hpar 4; have p5 := hpar 5; have p6 := hpar 6; have p7 := hpar 7
  have hA := weylH4Block_props (v 0) (v 1) (v 2) (v 3) p1 p2 p3
  have hB := weylH4Block_props (v 4) (v 5) (v 6) (v 7) (by omega) (by omega) (by omega)
  obtain ⟨ha1, ha2, ha3, hasum, ha2y⟩ := hA
  obtain ⟨hb1, hb2, hb3, hbsum, hb2y⟩ := hB
  have hy4_par : (weylH4Block (v 4) (v 5) (v 6) (v 7)).1 % 2 =
      (weylH4Block (v 0) (v 1) (v 2) (v 3)).1 % 2 := by omega
  constructor
  · intro i
    rcases i with ⟨idx, hi⟩
    match idx with
    | 0 => rfl
    | 1 => exact ha1
    | 2 => exact ha2
    | 3 => exact ha3
    | 4 => exact hy4_par
    | 5 => exact hb1.trans hy4_par
    | 6 => exact hb2.trans hy4_par
    | 7 => exact hb3.trans hy4_par
  · change
      ((weylH4Block (v 0) (v 1) (v 2) (v 3)).1 + (weylH4Block (v 0) (v 1) (v 2) (v 3)).2.1 +
       (weylH4Block (v 0) (v 1) (v 2) (v 3)).2.2.1 + (weylH4Block (v 0) (v 1) (v 2) (v 3)).2.2.2 +
       (weylH4Block (v 4) (v 5) (v 6) (v 7)).1 + (weylH4Block (v 4) (v 5) (v 6) (v 7)).2.1 +
       (weylH4Block (v 4) (v 5) (v 6) (v 7)).2.2.1 + (weylH4Block (v 4) (v 5) (v 6) (v 7)).2.2.2) % 4 = 0
    omega

/-- Combined `W(E8)` unfolding operator: signed permutation in `W(D8)` followed by
    optional block-Hadamard involution `weylH4x2`. -/
def applyWeylUnfold (op : WeylSignPerm) (applyH4 : Bool) (v : Vec8Int) : Vec8Int :=
  let w := applyWeylSignPerm op v
  if applyH4 then weylH4x2 w else w

/-- Exact inverse of `applyWeylUnfold`: undo `weylH4x2` (self-inverse), then undo `WeylSignPerm`. -/
def applyWeylUnfoldInv (op : WeylSignPerm) (applyH4 : Bool) (w : Vec8Int) : Vec8Int :=
  let u := if applyH4 then weylH4x2 w else w
  applyWeylSignPermInv op u

/-- **Exact Weyl Unfold Inverse Theorem (`weylUnfold_inv`)**:
    For every `v ∈ 2*E8` and valid `W(D8)` signed permutation `op` + optional
    block-Hadamard `applyH4`, `applyWeylUnfoldInv` exactly recovers `v`. -/
theorem weylUnfold_inv (op : WeylSignPerm) (applyH4 : Bool) (hok : weylSignPermOk op)
    (v : Vec8Int) (hv : isScaled2E8 v) :
    applyWeylUnfoldInv op applyH4 (applyWeylUnfold op applyH4 v) = v := by
  unfold applyWeylUnfoldInv applyWeylUnfold
  cases applyH4 with
  | false => exact weylSignPerm_inv_exact op hok v
  | true =>
      simp only [↓reduceIte]
      have hw : isScaled2E8 (applyWeylSignPerm op v) := weylSignPerm_preserves_2E8 op hok v hv
      rw [weylH4x2_involutive _ hw]
      exact weylSignPerm_inv_exact op hok v

/-- Register-resident Weyl fundamental chamber certificate:
    A 16-byte `v128` register holds fundamental chamber prototypes, and any
    codeword in the quotiented codebook is reconstructed via a `W(D8)` signed
    permutation (`op`) plus optional block-Hadamard `weylH4x2` (`applyH4x2`). -/
structure WeylChamberCert where
  chamber : List Int       -- 8 fundamental chamber coordinates
  op : WeylSignPerm
  applyH4x2 : Bool := false
  expected : List Int      -- expected reconstructed 8D codeword

def evalWeylChamberList (chamber : List Int) (op : WeylSignPerm) (applyH4x2 : Bool := false) :
    List Int :=
  let v : Vec8Int := fun i => chamber.getD i.val 0
  let w := applyWeylUnfold op applyH4x2 v
  (List.finRange 8).map w

def checkWeylChamberCert (cert : WeylChamberCert) : Bool :=
  cert.chamber.length == 8 &&
  cert.expected.length == 8 &&
  checkScaled2E8List cert.chamber &&
  (List.finRange 8).all (fun i => cert.op.invPerm (cert.op.perm i) == i) &&
  (List.finRange 8).all (fun j => cert.op.perm (cert.op.invPerm j) == j) &&
  (popcnt8Nat cert.op.signMask % 2 == 0) &&
  (evalWeylChamberList cert.chamber cert.op cert.applyH4x2 == cert.expected)

/-- Soundness of the O(1) Weyl chamber certificate checker (covering both signed
    permutations and block-Hadamard `weylH4x2`):
    when `checkWeylChamberCert cert = true`, the reconstructed codeword is guaranteed
    to lie in `2*E8` and match `cert.expected` coordinate-for-coordinate. -/
theorem checkWeylChamberCert_sound (cert : WeylChamberCert)
    (h : checkWeylChamberCert cert = true) :
    checkScaled2E8List cert.expected = true ∧
    evalWeylChamberList cert.chamber cert.op cert.applyH4x2 = cert.expected := by
  unfold checkWeylChamberCert at h
  simp only [Bool.and_eq_true, beq_iff_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨hcl, hel⟩, h2e8⟩, hi1⟩, hi2⟩, hpop⟩, heq⟩ := h
  refine ⟨?_, heq⟩
  rw [← heq]
  let v : Vec8Int := fun i => cert.chamber.getD i.val 0
  have hok : weylSignPermOk cert.op := by
    refine ⟨?_, ?_, hpop⟩
    · intro i
      have := List.all_eq_true.mp hi1 i (List.mem_finRange i)
      simpa using this
    · intro j
      have := List.all_eq_true.mp hi2 j (List.mem_finRange j)
      simpa using this
  have hv2e8 : isScaled2E8 v := by
    match hc : cert.chamber with
    | [x0, x1, x2, x3, x4, x5, x6, x7] =>
        simp only [hc, checkScaled2E8List, Bool.and_eq_true, beq_iff_eq] at h2e8
        obtain ⟨⟨⟨⟨⟨⟨⟨p1, p2⟩, p3⟩, p4⟩, p5⟩, p6⟩, p7⟩, hsm⟩ := h2e8
        have hv0 : v 0 = x0 := by simp [v, hc]
        have hv1 : v 1 = x1 := by simp [v, hc]
        have hv2 : v 2 = x2 := by simp [v, hc]
        have hv3 : v 3 = x3 := by simp [v, hc]; rfl
        have hv4 : v 4 = x4 := by simp [v, hc]; rfl
        have hv5 : v 5 = x5 := by simp [v, hc]; rfl
        have hv6 : v 6 = x6 := by simp [v, hc]; rfl
        have hv7 : v 7 = x7 := by simp [v, hc]; rfl
        constructor
        · intro i
          match i with
          | ⟨0, _⟩ => rfl
          | ⟨1, _⟩ => exact hv1 ▸ hv0 ▸ p1
          | ⟨2, _⟩ => exact hv2 ▸ hv0 ▸ p2
          | ⟨3, _⟩ => exact hv3 ▸ hv0 ▸ p3
          | ⟨4, _⟩ => exact hv4 ▸ hv0 ▸ p4
          | ⟨5, _⟩ => exact hv5 ▸ hv0 ▸ p5
          | ⟨6, _⟩ => exact hv6 ▸ hv0 ▸ p6
          | ⟨7, _⟩ => exact hv7 ▸ hv0 ▸ p7
        · rw [hv0, hv1, hv2, hv3, hv4, hv5, hv6, hv7]; exact hsm
    | [] | [_] | [_, _] | [_, _, _] | [_, _, _, _] | [_, _, _, _, _]
    | [_, _, _, _, _, _] | [_, _, _, _, _, _, _] | _::_::_::_::_::_::_::_::_::_ =>
        simp [hc] at hcl
  have hres : isScaled2E8 (applyWeylUnfold cert.op cert.applyH4x2 v) := by
    unfold applyWeylUnfold
    have hsp := weylSignPerm_preserves_2E8 cert.op hok v hv2e8
    cases cert.applyH4x2 with
    | false => exact hsp
    | true => exact weylH4x2_preserves_2E8 _ hsp
  obtain ⟨hrp, hrs⟩ := hres
  let w := applyWeylUnfold cert.op cert.applyH4x2 v
  have hrp1 : w 1 % 2 = w 0 % 2 := hrp 1
  have hrp2 : w 2 % 2 = w 0 % 2 := hrp 2
  have hrp3 : w 3 % 2 = w 0 % 2 := hrp 3
  have hrp4 : w 4 % 2 = w 0 % 2 := hrp 4
  have hrp5 : w 5 % 2 = w 0 % 2 := hrp 5
  have hrp6 : w 6 % 2 = w 0 % 2 := hrp 6
  have hrp7 : w 7 % 2 = w 0 % 2 := hrp 7
  change
    ((w 1 % 2 == w 0 % 2) && (w 2 % 2 == w 0 % 2) && (w 3 % 2 == w 0 % 2) &&
     (w 4 % 2 == w 0 % 2) && (w 5 % 2 == w 0 % 2) && (w 6 % 2 == w 0 % 2) &&
     (w 7 % 2 == w 0 % 2) &&
     ((w 0 + w 1 + w 2 + w 3 + w 4 + w 5 + w 6 + w 7) % 4 == 0)) = true
  simp only [Bool.and_eq_true, beq_iff_eq]
  exact ⟨⟨⟨⟨⟨⟨⟨hrp1, hrp2⟩, hrp3⟩, hrp4⟩, hrp5⟩, hrp6⟩, hrp7⟩, hrs⟩

/-! ## 3. In-Register `i8x16.swizzle` 4-Bit LUT MatMul (T-MAC / E8P Style) -/

/-- Signed bipolar weight in `{-1, +1}` encoded by bit `j` of a 4-bit nibble `nib`:
    bit `0` → `+1`, bit `1` → `-1`. -/
def lut4WeightSign (nib j : Nat) : Int :=
  if bitAt nib j then -1 else 1

/-- Exact 4-element bipolar dot product `∑_{j=0}^3 s(nib, j) * a_j`. -/
def lut4SpecDot (a0 a1 a2 a3 : Int) (nib : Nat) : Int :=
  lut4WeightSign nib 0 * a0 + lut4WeightSign nib 1 * a1 +
  lut4WeightSign nib 2 * a2 + lut4WeightSign nib 3 * a3

/-- Build the 16-entry signed T-MAC partial-sum LUT for 4 activations `(a0, a1, a2, a3)`
    indexed by 4-bit nibble `m ∈ [0, 15]`. -/
def buildLut4Table (a0 a1 a2 a3 : Int) (m : Nat) : Int :=
  (if bitAt m 0 then -a0 else a0) +
  (if bitAt m 1 then -a1 else a1) +
  (if bitAt m 2 then -a2 else a2) +
  (if bitAt m 3 then -a3 else a3)

/-- **Exact 4-Bit T-MAC LUT Equivalence Theorem**:
    Looking up 4-bit nibble `nib < 16` in the precomputed 16-entry LUT computes
    the exact 4-term signed dot product with zero hardware multiplies. -/
theorem lut4_matmul_exact (a0 a1 a2 a3 : Int) (nib : Nat) :
    buildLut4Table a0 a1 a2 a3 nib = lut4SpecDot a0 a1 a2 a3 nib := by
  unfold buildLut4Table lut4SpecDot lut4WeightSign
  cases bitAt nib 0 <;> cases bitAt nib 1 <;> cases bitAt nib 2 <;> cases bitAt nib 3 <;>
    simp <;> omega

/-- **XOR Sign-Mask Pushdown Theorem for T-MAC LUTs**:
    Flipping all 4 sign bits via `nib ^^^ 15` (i.e. XOR with `0xF`) exactly negates
    the LUT entry: `LUT[nib ^^^ 15] = -LUT[nib]`. -/
theorem lut4_xor_sign_pushdown (a0 a1 a2 a3 : Int) (nib : Nat) :
    buildLut4Table a0 a1 a2 a3 (nib ^^^ 15) = - buildLut4Table a0 a1 a2 a3 nib := by
  have htb : ∀ n k, bitAt n k = n.testBit k := by
    intro n k
    unfold bitAt
    rw [Nat.testBit, Nat.and_comm, Nat.and_one_is_mod]
    have hmod : (n >>> k) % 2 = 0 ∨ (n >>> k) % 2 = 1 := by omega
    rcases hmod with h | h <;> simp [h]
  have hbit : ∀ j : Nat, j < 4 → bitAt (nib ^^^ 15) j = !bitAt nib j := by
    intro j hj
    rw [htb, htb, Nat.testBit_xor]
    have hj_cases : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 := by omega
    rcases hj_cases with rfl | rfl | rfl | rfl <;> cases nib.testBit _ <;> decide
  have b0 := hbit 0 (by omega)
  have b1 := hbit 1 (by omega)
  have b2 := hbit 2 (by omega)
  have b3 := hbit 3 (by omega)
  unfold buildLut4Table
  rw [b0, b1, b2, b3]
  cases bitAt nib 0 <;> cases bitAt nib 1 <;> cases bitAt nib 2 <;> cases bitAt nib 3 <;>
    simp <;> omega

/-- Pack the 16-entry signed `i8` T-MAC LUT into a single 128-bit `v128` register
    using two's-complement byte encoding `((val % 256 + 256) % 256)`. -/
def packLut4V128 (a0 a1 a2 a3 : Int) : BitVec 128 :=
  packBytes128 ((List.range 16).map (fun m =>
    (buildLut4Table a0 a1 a2 a3 m).toNat % 256))

/-- Signed `i8` byte packing for `Int` in `[-128, 127]`. -/
def intToU8 (z : Int) : Nat :=
  if z < 0 then (256 + z).toNat % 256 else z.toNat % 256

/-- Signed `i8` decoding from `u8 ∈ [0, 255]`. -/
def u8ToInt (b : Nat) : Int :=
  if b % 256 < 128 then (b % 256 : Int) else ((b % 256 : Int) - 256)

theorem u8ToInt_intToU8 (z : Int) (hlo : -128 ≤ z) (hhi : z ≤ 127) :
    u8ToInt (intToU8 z) = z := by
  unfold u8ToInt intToU8
  split <;> omega

/-- Pack signed 4-bit T-MAC LUT into a `v128` register (16 signed `i8` lanes). -/
def packSignedLut4V128 (a0 a1 a2 a3 : Int) : BitVec 128 :=
  packBytes128 ((List.range 16).map (fun m => intToU8 (buildLut4Table a0 a1 a2 a3 m)))

private theorem decodeLE_lt_256_pow : ∀ (l : List Nat),
    (∀ b ∈ l, b < 256) → decodeLE l < 256 ^ l.length
  | [], _ => by simp [decodeLE]
  | b :: bs, hall => by
      have hb : b < 256 := hall b (by simp)
      have ih := decodeLE_lt_256_pow bs (fun y hy => hall y (by simp [hy]))
      simp only [decodeLE, List.length_cons, Nat.pow_succ]
      omega

private theorem encodeLE_decodeLE_lt : ∀ (l : List Nat),
    (∀ b ∈ l, b < 256) → encodeLE l.length (decodeLE l) = l
  | [], _ => rfl
  | b :: bs, hall => by
      have hb : b < 256 := hall b (by simp)
      have ih := encodeLE_decodeLE_lt bs (fun y hy => hall y (by simp [hy]))
      simp only [List.length_cons, decodeLE, encodeLE]
      have hmod : (b + 256 * decodeLE bs) % 256 = b := by omega
      have hdiv : (b + 256 * decodeLE bs) / 256 = decodeLE bs := by omega
      rw [hmod, hdiv, ih]

private theorem bytesOf128_packBytes128_eq (l : List Nat) (hlen : l.length = 16)
    (hb : ∀ b ∈ l, b < 256) :
    bytesOf128 (packBytes128 l) = l := by
  unfold bytesOf128 packBytes128
  have hlt : decodeLE l < 2 ^ 128 := by
    have h1 := decodeLE_lt_256_pow l hb
    rw [hlen] at h1
    have hpow : (256 : Nat) ^ 16 = 2 ^ 128 := by decide
    omega
  rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt]
  have he := encodeLE_decodeLE_lt l hb
  rw [hlen] at he
  exact he

private theorem encodeLE_len (n v : Nat) : (encodeLE n v).length = n := by
  induction n generalizing v with
  | zero => rfl
  | succ n ih => simp [encodeLE, ih]

private theorem encodeLE_mem_lt256 (n v b : Nat) (hb : b ∈ encodeLE n v) : b < 256 := by
  induction n generalizing v with
  | zero => simp [encodeLE] at hb
  | succ n ih =>
      simp only [encodeLE, List.mem_cons] at hb
      rcases hb with rfl | hrest
      · exact Nat.mod_lt v (by decide)
      · exact ih (v / 256) hrest

/-- **Lane-Level `v128` `i8x16.swizzle` T-MAC MatMul Theorem**:
    When activations satisfy `|a_j| ≤ 31` (so every partial sum lies in `[-124, 124] ⊆ [-128, 127]`),
    executing Wasm SIMD128 `evalLane .swizzle (packSignedLut4V128 a0 a1 a2 a3) idx`
    computes the exact 4-term signed dot product `lut4SpecDot a0 a1 a2 a3 nib_i`
    in EVERY lane `i ∈ [0, 15]` whose index byte `nib_i < 16`! -/
theorem v128_swizzle_lut4_lane_exact (a0 a1 a2 a3 : Int)
    (ha0 : -31 ≤ a0 ∧ a0 ≤ 31) (ha1 : -31 ≤ a1 ∧ a1 ≤ 31)
    (ha2 : -31 ≤ a2 ∧ a2 ≤ 31) (ha3 : -31 ≤ a3 ∧ a3 ≤ 31)
    (idx : BitVec 128) (lane : Nat) (hlane : lane < 16)
    (hnib : (bytesOf128 idx).getD lane 0 < 16) :
    u8ToInt ((bytesOf128 (evalLane .swizzle (packSignedLut4V128 a0 a1 a2 a3) idx).1).getD lane 0) =
    lut4SpecDot a0 a1 a2 a3 ((bytesOf128 idx).getD lane 0) := by
  have hlut_lt : ∀ b ∈ ((List.range 16).map (fun m => intToU8 (buildLut4Table a0 a1 a2 a3 m))),
      b < 256 := by
    intro b hb
    rw [List.mem_map] at hb
    obtain ⟨m, _, rfl⟩ := hb
    unfold intToU8
    split <;> exact Nat.mod_lt _ (by decide)
  have hbyteAt : bytesOf128 (packSignedLut4V128 a0 a1 a2 a3) =
      (List.range 16).map (fun m => intToU8 (buildLut4Table a0 a1 a2 a3 m)) :=
    bytesOf128_packBytes128_eq _ (by simp) hlut_lt
  have hsw_lt : ∀ b ∈ ((bytesOf128 idx).map (fun i =>
      if i < 16 then (bytesOf128 (packSignedLut4V128 a0 a1 a2 a3)).getD i 0 else 0)), b < 256 := by
    intro b hb
    rw [List.mem_map] at hb
    obtain ⟨i, _, rfl⟩ := hb
    split
    · rw [hbyteAt, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range (by assumption)]
      simp only [Option.map_some, Option.getD_some]
      unfold intToU8; split <;> exact Nat.mod_lt _ (by decide)
    · omega
  have hidx_len : (bytesOf128 idx).length = 16 := encodeLE_len 16 idx.toNat
  simp only [evalLane, laneSwizzle]
  rw [bytesOf128_packBytes128_eq _ (by simp [hidx_len]) hsw_lt]
  rw [List.getD_eq_getElem?_getD, List.getElem?_map]
  have hgetIdx : (bytesOf128 idx)[lane]? = some ((bytesOf128 idx).getD lane 0) := by
    rw [List.getD_eq_getElem?_getD]
    have hlt : lane < (bytesOf128 idx).length := by omega
    rw [List.getElem?_eq_getElem hlt]; simp
  rw [hgetIdx]
  simp only [Option.map_some, Option.getD_some, hnib, ↓reduceIte, hbyteAt]
  rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hnib]
  simp only [Option.map_some, Option.getD_some]
  rw [← lut4_matmul_exact]
  apply u8ToInt_intToU8
  · unfold buildLut4Table
    cases bitAt ((bytesOf128 idx).getD lane 0) 0 <;>
    cases bitAt ((bytesOf128 idx).getD lane 0) 1 <;>
    cases bitAt ((bytesOf128 idx).getD lane 0) 2 <;>
    cases bitAt ((bytesOf128 idx).getD lane 0) 3 <;> simp <;> omega
  · unfold buildLut4Table
    cases bitAt ((bytesOf128 idx).getD lane 0) 0 <;>
    cases bitAt ((bytesOf128 idx).getD lane 0) 1 <;>
    cases bitAt ((bytesOf128 idx).getD lane 0) 2 <;>
    cases bitAt ((bytesOf128 idx).getD lane 0) 3 <;> simp <;> omega

/-- **Overflow-Free `i16` T-MAC Accumulation Theorem**:
    Accumulating `K` signed 4-bit LUT lookups (each in `[-124, 124]`) into a
    saturating `i16` accumulator (`clampI16`) never saturates whenever `K ≤ 264`,
    yielding bit-exact equality with unbounded `Int` accumulation! -/
def clampI16 (x : Int) : Int :=
  if x < -32768 then -32768 else if x > 32767 then 32767 else x

def satAccumI16 (terms : List Int) : Int :=
  terms.foldl (fun acc t => clampI16 (acc + t)) 0

def exactAccumInt (terms : List Int) : Int :=
  terms.foldl (fun acc t => acc + t) 0

private theorem satAccumI16_aux (terms : List Int) (init : Int)
    (hinit : -32768 + 124 * (terms.length : Int) ≤ init ∧
             init ≤ 32767 - 124 * (terms.length : Int))
    (hb : ∀ t ∈ terms, -124 ≤ t ∧ t ≤ 124) :
    terms.foldl (fun acc t => clampI16 (acc + t)) init =
    terms.foldl (fun acc t => acc + t) init := by
  induction terms generalizing init with
  | nil => rfl
  | cons hd tl ih =>
      simp only [List.foldl_cons, List.length_cons] at hinit ⊢
      have hhd := hb hd (by simp)
      have hclamp : clampI16 (init + hd) = init + hd := by
        unfold clampI16; omega
      rw [hclamp]
      apply ih (init + hd)
      · omega
      · intro t ht; exact hb t (by simp [ht])

theorem lut4_i16_accum_no_overflow (terms : List Int)
    (hlen : terms.length ≤ 264)
    (hb : ∀ t ∈ terms, -124 ≤ t ∧ t ≤ 124) :
    satAccumI16 terms = exactAccumInt terms := by
  unfold satAccumI16 exactAccumInt
  apply satAccumI16_aux terms 0 (by omega) hb

/-! ## 4. Fused tANS (Tabled Asymmetric Numeral Systems) Bijection & Pipeline -/

/-- A single tANS decode table entry for state offset `y ∈ [0, L - 1]`
    (representing active state `x = L + y ∈ [L, 2L)`):
    - `sym`: decoded symbol index
    - `nbBits`: number of bits `k` to read from the bitstream (`0 ≤ k ≤ R`)
    - `newBase`: base state `b` so `nextState = b + bits` lies in `[L, 2L)`. -/
structure TansDecodeEntry where
  sym : Nat
  nbBits : Nat
  newBase : Nat
  deriving DecidableEq, Repr, Inhabited

/-- A finite-state tANS table of size `L = 2^R` (`R ≥ 1`) with `numSyms` symbols:
    - `logL`: table exponent `R` (`L = 2^R`)
    - `freqs`: symbol frequency counts `f_s > 0` summing to `L`
    - `cumul`: cumulative frequencies `cumul[s] = ∑_{j < s} f_j`
    - `symSpread`: length-`L` spread mapping `slot ∈ [0, L)` to symbol `s`
    - `decodeTbl`: length-`L` decode table constructed deterministically from `freqs`/`symSpread`. -/
structure TansTable where
  logL : Nat
  freqs : List Nat
  symSpread : List Nat
  decodeTbl : List TansDecodeEntry
  deriving DecidableEq, Repr, Inhabited

/-- Table size `L = 2^logL`. -/
def TansTable.sizeL (tbl : TansTable) : Nat := 2 ^ tbl.logL

/-- Encode table entry: for symbol `s` and current state `x ∈ [L, 2L)`, find the
    number of bits `k` to emit and the unique target state `x' ∈ [L, 2L)` such that
    `decodeTbl[x' - L] = { sym := s, nbBits := k, newBase := ... }` reconstructs `(s, x)`.
    Specifically, in canonical tANS:
    - Each occurrence `occ ∈ [0, f_s)` of symbol `s` in `symSpread` corresponds to
      reduced state `u = f_s + occ ∈ [f_s, 2*f_s)`.
    - Let `k = logL - floor_log2(u)` so `u * 2^k ∈ [L, 2L)` and `nextState = u * 2^k + bits`
      covers the entire range `[L, 2L)` bijectively as `(occ, bits)` varies! -/
def floorLog2Nat (n : Nat) : Nat :=
  if n ≤ 1 then 0
  else 1 + floorLog2Nat (n / 2)
termination_by n

/-- Single tANS decode step on state `x ∈ [L, 2L)` and bit stream `bits : List Bool`
    (MSB-first for each `nbBits`-bit chunk, matching encoder emit order). -/
def readBitsNat : List Bool → Nat → Nat × List Bool
  | bs, 0 => (0, bs)
  | [], _ + 1 => (0, [])
  | b :: rest, k + 1 =>
      let (v, rem) := readBitsNat rest k
      ((if b then 1 else 0) * 2 ^ k + v, rem)

def writeBitsNat (val : Nat) : Nat → List Bool
  | 0 => []
  | k + 1 => ((val / 2 ^ k) % 2 == 1) :: writeBitsNat (val % 2 ^ k) k

theorem readBitsNat_writeBitsNat (val k : Nat) (hval : val < 2 ^ k) (tail : List Bool) :
    readBitsNat (writeBitsNat val k ++ tail) k = (val, tail) := by
  induction k generalizing val with
  | zero =>
      have hv0 : val = 0 := by simp at hval; omega
      subst hv0
      simp [writeBitsNat, readBitsNat]
  | succ k ih =>
      simp only [writeBitsNat, List.cons_append, readBitsNat]
      have hmod : val % 2 ^ k < 2 ^ k := Nat.mod_lt val (Nat.two_pow_pos k)
      rw [ih (val % 2 ^ k) hmod]
      have hq_lt : val / 2 ^ k < 2 := by
        rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos k)]
        rw [Nat.pow_succ] at hval
        omega
      have hdiv := Nat.div_add_mod val (2 ^ k)
      match hq : val / 2 ^ k with
      | 0 =>
          simp only [Nat.zero_mod, beq_iff_eq, Nat.zero_ne_one, ↓reduceIte, Nat.zero_mul,
            Nat.zero_add, Prod.mk.injEq, and_true]
          rw [hq] at hdiv; simp at hdiv; exact hdiv
      | 1 =>
          simp only [Nat.one_mod, beq_self_eq_true, ↓reduceIte, Nat.one_mul,
            Prod.mk.injEq, and_true]
          rw [hq] at hdiv; simp at hdiv; exact hdiv
      | _ + 2 => omega

/-- Decode one symbol from tANS state `x ∈ [L, 2L)` and bit stream `bs`. -/
def tansDecodeStep (tbl : TansTable) (x : Nat) (bs : List Bool) :
    Option (Nat × Nat × List Bool) :=
  let L := tbl.sizeL
  if x < L || x ≥ 2 * L then none
  else
    match tbl.decodeTbl[x - L]? with
    | none => none
    | some e =>
        if bs.length < e.nbBits then none
        else
          let (v, rest) := readBitsNat bs e.nbBits
          some (e.sym, e.newBase + v, rest)

/-- Encode one symbol `s` from state `x ∈ [L, 2L)` by searching `decodeTbl` for the
    unique slot `y ∈ [0, L)` whose entry covers `(s, x)`:
    `e.sym == s && e.newBase ≤ x && x < e.newBase + 2^e.nbBits`.
    (In runtime/Rust encoding this is an O(1) lookup table; in Lean defining the
    encoder via the same table makes the certificate check O(L * numSyms) and
    guarantees exact invertibility!) -/
def tansEncodeStep (tbl : TansTable) (s x : Nat) : Option (Nat × List Bool) :=
  let L := tbl.sizeL
  if x < L || x ≥ 2 * L then none
  else
    (List.range L).findSome? (fun y =>
      match tbl.decodeTbl[y]? with
      | some e =>
          if e.sym == s && decide (e.newBase ≤ x) && decide (x < e.newBase + 2 ^ e.nbBits) then
            some (L + y, writeBitsNat (x - e.newBase) e.nbBits)
          else none
      | none => none)

/-- **Finite-State tANS Table Validity & Frequency Certificate Checker** (`O(L^2)`):
    Checks that:
    1. `logL ≥ 1`, `decodeTbl.length = L = 2^logL`, `symSpread.length = L`, `freqs.sum = L`,
    2. `decodeTbl.map (·.sym) = symSpread` and every symbol `s` occurs exactly `freqs[s]`
       times in `symSpread` (tying `freqs`, `symSpread`, and `decodeTbl` together!),
    3. Every decode entry `e` has `e.sym < freqs.length`, `e.nbBits ≤ logL`,
       `L ≤ e.newBase`, and `e.newBase + 2^e.nbBits ≤ 2*L` (every decoded next state
       stays strictly inside `[L, 2L)`!),
    4. For every symbol `s < freqs.length` and every state `x ∈ [L, 2L)`,
       there is a unique slot covering `(s, x)` (exact bijective partition of `[L, 2L)`). -/
def checkTansTable (tbl : TansTable) : Bool :=
  let L := tbl.sizeL
  let nSyms := tbl.freqs.length
  decide (1 ≤ tbl.logL) &&
  decide (1 ≤ nSyms) &&
  (tbl.decodeTbl.length == L) &&
  (tbl.symSpread.length == L) &&
  (tbl.freqs.sum == L) &&
  (tbl.decodeTbl.map TansDecodeEntry.sym == tbl.symSpread) &&
  (List.range nSyms).all (fun s =>
    (tbl.symSpread.filter (fun x => x == s)).length == tbl.freqs.getD s 0) &&
  tbl.decodeTbl.all (fun e =>
    decide (e.sym < nSyms) &&
    decide (e.nbBits ≤ tbl.logL) &&
    decide (L ≤ e.newBase) &&
    decide (e.newBase + 2 ^ e.nbBits ≤ 2 * L)) &&
  (List.range nSyms).all (fun s =>
    let sRanges := (tbl.decodeTbl.filter (fun e => e.sym == s)).map
      (fun e => (e.newBase, e.newBase + 2 ^ e.nbBits))
    (List.range L).all (fun dx =>
      let x := L + dx
      let hits := (sRanges.filter (fun r => decide (r.1 ≤ x) && decide (x < r.2))).length
      hits == 1))

/-- **tANS Single-Step Bijection Theorem**:
    Whenever `tansEncodeStep tbl s x = some (x', emittedBits)`, decoding `(x', emittedBits ++ tail)`
    recovers `(s, x, tail)` bit-for-bit! -/
theorem tans_step_roundtrip (tbl : TansTable) (s x x' : Nat)
    (emitted tail : List Bool)
    (henc : tansEncodeStep tbl s x = some (x', emitted)) :
    tansDecodeStep tbl x' (emitted ++ tail) = some (s, x, tail) := by
  unfold tansEncodeStep at henc
  dsimp only at henc
  split at henc
  · simp at henc
  · rename_i hrange
    have hmem := List.exists_of_findSome?_eq_some henc
    obtain ⟨y, hy_mem, hy_eq⟩ := hmem
    rw [List.mem_range] at hy_mem
    cases hget : tbl.decodeTbl[y]? with
    | none => simp [hget] at hy_eq
    | some e =>
        simp only [hget] at hy_eq
        split at hy_eq
        · rename_i hcond
          simp only [Option.some.injEq, Prod.mk.injEq] at hy_eq
          obtain ⟨hx', hemit⟩ := hy_eq
          simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hcond
          obtain ⟨⟨hsym, hlo⟩, hhi⟩ := hcond
          subst hx' hemit hsym
          unfold tansDecodeStep
          have hnot_out : (tbl.sizeL + y < tbl.sizeL || tbl.sizeL + y ≥ 2 * tbl.sizeL) = false := by
            simp only [Bool.or_eq_false_iff, decide_eq_false_iff_not]; omega
          simp only [hnot_out, Bool.false_eq_true, ↓reduceIte, Nat.add_sub_cancel_left, hget]
          have hlen_w : ∀ v k, (writeBitsNat v k).length = k := by
            intro v k
            induction k generalizing v with
            | zero => rfl
            | succ k ih => simp [writeBitsNat, ih]
          have hlen_ge : ¬ ((writeBitsNat (x - e.newBase) e.nbBits ++ tail).length < e.nbBits) := by
            rw [List.length_append, hlen_w]; omega
          simp only [hlen_ge, ↓reduceIte]
          rw [readBitsNat_writeBitsNat (x - e.newBase) e.nbBits (by omega) tail]
          simp only [Option.some.injEq, Prod.mk.injEq, true_and, and_true]
          omega
        · simp at hy_eq

/-- Totality of `tansEncodeStep` for every certified tANS table:
    any symbol `s < freqs.length` and state `x ∈ [L, 2L)` ALWAYS encodes cleanly! -/
theorem tans_encode_total_of_check (tbl : TansTable) (hchk : checkTansTable tbl = true)
    (s x : Nat) (hs : s < tbl.freqs.length) (hxlo : tbl.sizeL ≤ x) (hxhi : x < 2 * tbl.sizeL) :
    ∃ x' bits, tansEncodeStep tbl s x = some (x', bits) ∧
      tbl.sizeL ≤ x' ∧ x' < 2 * tbl.sizeL := by
  unfold checkTansTable at hchk
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hchk
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨_, _⟩, hlen⟩, _⟩, _⟩, _⟩, _⟩, _⟩, hcov⟩ := hchk
  have hs_all := List.all_eq_true.mp hcov s (List.mem_range.mpr hs)
  have hx_eq := List.all_eq_true.mp hs_all (x - tbl.sizeL) (List.mem_range.mpr (by omega))
  simp only [beq_iff_eq] at hx_eq
  have hadd : tbl.sizeL + (x - tbl.sizeL) = x := by omega
  rw [hadd] at hx_eq
  -- Filter length = 1 implies there exists an element `e ∈ tbl.decodeTbl` matching `(s, x)`.
  let sRanges := (tbl.decodeTbl.filter (fun e => e.sym == s)).map
    (fun e => (e.newBase, e.newBase + 2 ^ e.nbBits))
  have hne : (sRanges.filter (fun r => decide (r.1 ≤ x) && decide (x < r.2))) ≠ [] := by
    intro hnil; rw [hnil] at hx_eq; simp at hx_eq
  obtain ⟨r, hr_mem⟩ := List.exists_mem_of_ne_nil _ hne
  rw [List.mem_filter] at hr_mem
  obtain ⟨hr_in, hr_pred⟩ := hr_mem
  rw [List.mem_map] at hr_in
  obtain ⟨e, he_filt, rfl⟩ := hr_in
  rw [List.mem_filter] at he_filt
  obtain ⟨he_in, he_sym⟩ := he_filt
  have he_pred : (e.sym == s && decide (e.newBase ≤ x) && decide (x < e.newBase + 2 ^ e.nbBits)) = true := by
    simp only [Bool.and_eq_true] at hr_pred ⊢
    exact ⟨⟨he_sym, hr_pred.1⟩, hr_pred.2⟩
  obtain ⟨y, hy_lt, hy_get⟩ := List.getElem_of_mem he_in
  have hy_ltL : y < tbl.sizeL := by omega
  -- Therefore `findSome?` on `List.range L` succeeds!
  let f : Nat → Option (Nat × List Bool) := fun idx =>
    match tbl.decodeTbl[idx]? with
    | some e =>
        if e.sym == s && decide (e.newBase ≤ x) && decide (x < e.newBase + 2 ^ e.nbBits) then
          some (tbl.sizeL + idx, writeBitsNat (x - e.newBase) e.nbBits)
        else none
    | none => none
  have hfy : f y = some (tbl.sizeL + y, writeBitsNat (x - e.newBase) e.nbBits) := by
    simp only [f, List.getElem?_eq_getElem hy_lt, hy_get, he_pred, ↓reduceIte]
  have hsome : ∃ r, (List.range tbl.sizeL).findSome? f = some r := by
    cases hres : (List.range tbl.sizeL).findSome? f with
    | none =>
        have hall := List.findSome?_eq_none_iff.mp hres
        have hnone := hall y (List.mem_range.mpr hy_ltL)
        rw [hfy] at hnone
        cases hnone
    | some r => exact ⟨r, rfl⟩
  obtain ⟨⟨x', bits⟩, hfind⟩ := hsome
  have hex := List.exists_of_findSome?_eq_some hfind
  obtain ⟨y', hy'_mem, hy'_eq⟩ := hex
  rw [List.mem_range] at hy'_mem
  have hx'_eq : x' = tbl.sizeL + y' := by
    simp only [f] at hy'_eq
    cases hgy' : tbl.decodeTbl[y']? with
    | none => simp [hgy'] at hy'_eq
    | some e' =>
        simp only [hgy'] at hy'_eq
        split at hy'_eq
        · simp only [Option.some.injEq, Prod.mk.injEq] at hy'_eq
          exact hy'_eq.1.symm
        · simp at hy'_eq
  refine ⟨x', bits, ?_, by omega, by omega⟩
  unfold tansEncodeStep
  have hnot_out : (x < tbl.sizeL || x ≥ 2 * tbl.sizeL) = false := by
    simp only [Bool.or_eq_false_iff, decide_eq_false_iff_not]; omega
  simp only [hnot_out, Bool.false_eq_true, ↓reduceIte]
  exact hfind

/-- Encode a full symbol stream `syms` in reverse (LIFO stack order of ANS) starting
    from initial state `initState ∈ [L, 2L)`, returning `(finalState, bitStream)`. -/
def tansEncodeStream (tbl : TansTable) : List Nat → Nat → Option (Nat × List Bool)
  | [], st => some (st, [])
  | s :: rest, st =>
      match tansEncodeStream tbl rest st with
      | none => none
      | some (st1, bs1) =>
          match tansEncodeStep tbl s st1 with
          | none => none
          | some (st2, b) => some (st2, b ++ bs1)

/-- Decode `n` symbols from `(state, bitStream)`. -/
def tansDecodeStream (tbl : TansTable) : Nat → Nat → List Bool → Option (List Nat × Nat × List Bool)
  | 0, st, bs => some ([], st, bs)
  | n + 1, st, bs =>
      match tansDecodeStep tbl st bs with
      | none => none
      | some (s, st1, bs1) =>
          match tansDecodeStream tbl n st1 bs1 with
          | none => none
          | some (rest, stEnd, bsEnd) => some (s :: rest, stEnd, bsEnd)

/-- **Full tANS Stream Bijection Theorem**:
    Decoding `syms.length` symbols from the output of `tansEncodeStream tbl syms initState`
    recovers `syms`, `initState`, and the exact residual bitstream bit-for-bit! -/
theorem tans_stream_roundtrip (tbl : TansTable) (syms : List Nat) (initState finalState : Nat)
    (bs tail : List Bool)
    (henc : tansEncodeStream tbl syms initState = some (finalState, bs)) :
    tansDecodeStream tbl syms.length finalState (bs ++ tail) = some (syms, initState, tail) := by
  induction syms generalizing finalState bs with
  | nil =>
      simp only [tansEncodeStream, Option.some.injEq, Prod.mk.injEq] at henc
      obtain ⟨hst, hbs⟩ := henc
      subst hst hbs
      simp [tansDecodeStream]
  | cons s rest ih =>
      simp only [tansEncodeStream] at henc
      cases hr : tansEncodeStream tbl rest initState with
      | none => simp [hr] at henc
      | some p1 =>
          rcases p1 with ⟨st1, bs1⟩
          simp only [hr] at henc
          cases hs : tansEncodeStep tbl s st1 with
          | none => simp [hs] at henc
          | some p2 =>
              rcases p2 with ⟨st2, b⟩
              simp only [hs, Option.some.injEq, Prod.mk.injEq] at henc
              obtain ⟨hf, hbs⟩ := henc
              subst hf hbs
              simp only [List.length_cons, tansDecodeStream, List.append_assoc]
              rw [tans_step_roundtrip tbl s st1 st2 b (bs1 ++ tail) hs]
              dsimp only
              rw [ih st1 bs1 hr]

/-- **Fused Register-Only `tANS Decode → Weyl E8 Unfold → Dot Product` Pipeline**:
    Instead of decompressing `syms` into a memory buffer and reading it back,
    `fusedTansWeylDot` decodes each symbol `s` directly into a register, unfolds
    its Weyl E8 vector `unfold s`, and accumulates its dot product with `acts[i]`. -/
def dot8Int (w a : Vec8Int) : Int :=
  w 0 * a 0 + w 1 * a 1 + w 2 * a 2 + w 3 * a 3 +
  w 4 * a 4 + w 5 * a 5 + w 6 * a 6 + w 7 * a 7

def denseWeylDot (unfold : Nat → Vec8Int) : List Nat → List Vec8Int → Int
  | [], _ => 0
  | _, [] => 0
  | s :: ss, a :: aa => dot8Int (unfold s) a + denseWeylDot unfold ss aa

def fusedTansWeylDot (tbl : TansTable) (unfold : Nat → Vec8Int) :
    Nat → Nat → List Bool → List Vec8Int → Int → Option Int
  | 0, _, _, _, acc => some acc
  | _, _, _, [], acc => some acc
  | n + 1, st, bs, a :: aa, acc =>
      match tansDecodeStep tbl st bs with
      | none => none
      | some (s, st1, bs1) =>
          fusedTansWeylDot tbl unfold n st1 bs1 aa (acc + dot8Int (unfold s) a)

private theorem fusedTansWeylDot_aux (tbl : TansTable) (unfold : Nat → Vec8Int)
    (syms : List Nat) (acts : List Vec8Int) (initState finalState : Nat)
    (bs tail : List Bool) (acc : Int)
    (hlen : syms.length = acts.length)
    (henc : tansEncodeStream tbl syms initState = some (finalState, bs)) :
    fusedTansWeylDot tbl unfold syms.length finalState (bs ++ tail) acts acc =
    some (acc + denseWeylDot unfold syms acts) := by
  induction syms generalizing acts finalState bs acc with
  | nil =>
      cases acts with
      | nil => simp [fusedTansWeylDot, denseWeylDot]
      | cons _ _ => simp at hlen
  | cons s rest ih =>
      cases acts with
      | nil => simp at hlen
      | cons a aa =>
          simp only [tansEncodeStream] at henc
          cases hr : tansEncodeStream tbl rest initState with
          | none => simp [hr] at henc
          | some p1 =>
              rcases p1 with ⟨st1, bs1⟩
              simp only [hr] at henc
              cases hs : tansEncodeStep tbl s st1 with
              | none => simp [hs] at henc
              | some p2 =>
                  rcases p2 with ⟨st2, b⟩
                  simp only [hs, Option.some.injEq, Prod.mk.injEq] at henc
                  obtain ⟨hf, hbs⟩ := henc
                  subst hf hbs
                  simp only [List.length_cons, fusedTansWeylDot, List.append_assoc, denseWeylDot]
                  rw [tans_step_roundtrip tbl s st1 st2 b (bs1 ++ tail) hs]
                  dsimp only
                  have hlen' : rest.length = aa.length := by simp at hlen; omega
                  rw [ih aa st1 bs1 (acc + dot8Int (unfold s) a) hlen' hr]
                  congr 1; omega

/-- **Fused tANS → Weyl E8 → Dot Soundness Theorem (Scalar Model)**:
    The register-only fused pipeline (`fusedTansWeylDot`) produces the exact same
    dot product as full decompression followed by dense matrix-vector dot product! -/
theorem fused_tans_weyl_dot_sound (tbl : TansTable) (unfold : Nat → Vec8Int)
    (syms : List Nat) (acts : List Vec8Int) (initState finalState : Nat) (bs : List Bool)
    (hlen : syms.length = acts.length)
    (henc : tansEncodeStream tbl syms initState = some (finalState, bs)) :
    fusedTansWeylDot tbl unfold syms.length finalState bs acts 0 =
    some (denseWeylDot unfold syms acts) := by
  have h := fusedTansWeylDot_aux tbl unfold syms acts initState finalState bs [] 0 hlen henc
  simpa using h

/-- Signed `i16` packing for `z ∈ [-32768, 32767]`. -/
def intToU16 (z : Int) : Nat :=
  if z < 0 then (65536 + z).toNat % 65536 else z.toNat % 65536

/-- Pack an 8D integer vector into a `v128` (`i16x8` lanes) matching Wasm `i16x8`. -/
def packVec8I16 (v : Vec8Int) : BitVec 128 :=
  packLanes16 ((List.finRange 8).map (fun i => intToU16 (v i)))

/-- Sum the 4 signed `i32` lanes of a `v128` result of `evalLane .dotI16` (`i32x4.dot_i16x8_s`). -/
def sumDotI16Lanes (dv : BitVec 128) : Int :=
  sNat 32 (dv.toNat % 2 ^ 32) +
  sNat 32 ((dv.toNat / 2 ^ 32) % 2 ^ 32) +
  sNat 32 ((dv.toNat / 2 ^ 64) % 2 ^ 32) +
  sNat 32 ((dv.toNat / 2 ^ 96) % 2 ^ 32)

private theorem sNat16_intToU16 (z : Int) (hlo : -32768 ≤ z) (hhi : z ≤ 32767) :
    sNat 16 (intToU16 z) = z := by
  unfold sNat intToU16
  split <;> split <;> omega

private theorem mod_add_mul_base (x y B : Nat) (hx : x < B) :
    (x + B * y) % B = x := by
  rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hx]

private theorem div_add_mul_base (x y B : Nat) (hB : 0 < B) (hx : x < B) :
    (x + B * y) / B = y := by
  rw [Nat.add_mul_div_left x y hB, Nat.div_eq_of_lt hx, Nat.zero_add]

private theorem lanes16Of128_packLanes16_getD (l : List Nat) (hlen : l.length = 8)
    (hb : ∀ x ∈ l, x < 65536) (k : Nat) (hk : k < 8) :
    (lanes16Of128 (packLanes16 l)).getD k 0 = l.getD k 0 := by
  match hl : l with
  | [x0, x1, x2, x3, x4, x5, x6, x7] =>
      have b0 : x0 < 65536 := hb x0 (by simp)
      have b1 : x1 < 65536 := hb x1 (by simp)
      have b2 : x2 < 65536 := hb x2 (by simp)
      have b3 : x3 < 65536 := hb x3 (by simp)
      have b4 : x4 < 65536 := hb x4 (by simp)
      have b5 : x5 < 65536 := hb x5 (by simp)
      have b6 : x6 < 65536 := hb x6 (by simp)
      have b7 : x7 < 65536 := hb x7 (by simp)
      have hle2 : ∀ x y : Nat, x < 65536 →
          x % 256 + 256 * (x / 256 % 256 + 256 * y) = x + 65536 * y := by
        intro x y hx; omega
      let N := x0 + 65536 * (x1 + 65536 * (x2 + 65536 * (x3 +
               65536 * (x4 + 65536 * (x5 + 65536 * (x6 + 65536 * x7))))))
      have hN_lt : N < 2 ^ 128 := by
        have hstep : ∀ a b M : Nat, a < 65536 → b < M → a + 65536 * b < 65536 * M := by
          intro a b M ha hb
          have h1 : b + 1 ≤ M := hb
          have h2 : 65536 * (b + 1) ≤ 65536 * M := Nat.mul_le_mul_left 65536 h1
          omega
        have h7 : x7 < 65536 := b7
        have h6 : x6 + 65536 * x7 < 65536 * 65536 := hstep _ _ _ b6 h7
        have h5 := hstep _ _ _ b5 h6
        have h4 := hstep _ _ _ b4 h5
        have h3 := hstep _ _ _ b3 h4
        have h2 := hstep _ _ _ b2 h3
        have h1 := hstep _ _ _ b1 h2
        have h0 := hstep _ _ _ b0 h1
        have hpow : 65536 * (65536 * (65536 * (65536 * (65536 * (65536 * (65536 * 65536)))))) = 2 ^ 128 := by decide
        exact hpow ▸ h0
      have hval : (packLanes16 [x0, x1, x2, x3, x4, x5, x6, x7]).toNat = N := by
        simp only [packLanes16, packBytes128, List.flatMap, List.map, List.flatten, encodeLE,
          decodeLE, List.append_eq, List.cons_append, List.nil_append, BitVec.toNat_ofNat]
        rw [hle2 x7 0 b7, hle2 x6 _ b6, hle2 x5 _ b5, hle2 x4 _ b4,
            hle2 x3 _ b3, hle2 x2 _ b2, hle2 x1 _ b1, hle2 x0 _ b0, Nat.mul_zero, Nat.add_zero]
        exact Nat.mod_eq_of_lt hN_lt
      have hB : 0 < 65536 := by decide
      have d1 : N / 65536 = x1 + 65536 * (x2 + 65536 * (x3 +
                65536 * (x4 + 65536 * (x5 + 65536 * (x6 + 65536 * x7))))) :=
        div_add_mul_base _ _ 65536 hB b0
      have d2 : N / 65536 ^ 2 = x2 + 65536 * (x3 +
                65536 * (x4 + 65536 * (x5 + 65536 * (x6 + 65536 * x7)))) := by
        rw [Nat.pow_succ, ← Nat.div_div_eq_div_mul, Nat.pow_one, d1]; exact div_add_mul_base _ _ 65536 hB b1
      have d3 : N / 65536 ^ 3 = x3 + 65536 * (x4 + 65536 * (x5 + 65536 * (x6 + 65536 * x7))) := by
        rw [Nat.pow_succ, ← Nat.div_div_eq_div_mul, d2]; exact div_add_mul_base _ _ 65536 hB b2
      have d4 : N / 65536 ^ 4 = x4 + 65536 * (x5 + 65536 * (x6 + 65536 * x7)) := by
        rw [Nat.pow_succ, ← Nat.div_div_eq_div_mul, d3]; exact div_add_mul_base _ _ 65536 hB b3
      have d5 : N / 65536 ^ 5 = x5 + 65536 * (x6 + 65536 * x7) := by
        rw [Nat.pow_succ, ← Nat.div_div_eq_div_mul, d4]; exact div_add_mul_base _ _ 65536 hB b4
      have d6 : N / 65536 ^ 6 = x6 + 65536 * x7 := by
        rw [Nat.pow_succ, ← Nat.div_div_eq_div_mul, d5]; exact div_add_mul_base _ _ 65536 hB b5
      have d7 : N / 65536 ^ 7 = x7 := by
        rw [Nat.pow_succ, ← Nat.div_div_eq_div_mul, d6]; exact div_add_mul_base _ _ 65536 hB b6
      have hk_cases : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨ k = 7 := by omega
      rcases hk_cases with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
      · simp only [lanes16Of128, List.range, List.range.loop, List.map, List.getD_eq_getElem?_getD,
          List.getElem?_cons_zero, Option.getD_some, hval, Nat.pow_zero, Nat.div_one]
        exact mod_add_mul_base _ _ 65536 b0
      · simp only [lanes16Of128, List.range, List.range.loop, List.map, List.getD_eq_getElem?_getD,
          List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some, hval, Nat.pow_one, d1]
        exact mod_add_mul_base _ _ 65536 b1
      · simp only [lanes16Of128, List.range, List.range.loop, List.map, List.getD_eq_getElem?_getD,
          List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some, hval, d2]
        exact mod_add_mul_base _ _ 65536 b2
      · simp only [lanes16Of128, List.range, List.range.loop, List.map, List.getD_eq_getElem?_getD,
          List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some, hval, d3]
        exact mod_add_mul_base _ _ 65536 b3
      · simp only [lanes16Of128, List.range, List.range.loop, List.map, List.getD_eq_getElem?_getD,
          List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some, hval, d4]
        exact mod_add_mul_base _ _ 65536 b4
      · simp only [lanes16Of128, List.range, List.range.loop, List.map, List.getD_eq_getElem?_getD,
          List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some, hval, d5]
        exact mod_add_mul_base _ _ 65536 b5
      · simp only [lanes16Of128, List.range, List.range.loop, List.map, List.getD_eq_getElem?_getD,
          List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some, hval, d6]
        exact mod_add_mul_base _ _ 65536 b6
      · simp only [lanes16Of128, List.range, List.range.loop, List.map, List.getD_eq_getElem?_getD,
          List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some, hval, d7]
        exact Nat.mod_eq_of_lt b7
  | [] | [_] | [_, _] | [_, _, _] | [_, _, _, _] | [_, _, _, _, _]
  | [_, _, _, _, _, _] | [_, _, _, _, _, _, _] | _::_::_::_::_::_::_::_::_::_ =>
      simp at hlen

private theorem int_mul_bound_256 (x y : Int)
    (hx : -256 ≤ x ∧ x ≤ 256) (hy : -256 ≤ y ∧ y ≤ 256) :
    -65536 ≤ x * y ∧ x * y ≤ 65536 := by
  by_cases hx0 : 0 ≤ x <;> by_cases hy0 : 0 ≤ y
  · have h1 : 0 ≤ x * y := Int.mul_nonneg hx0 hy0
    have h2 : x * y ≤ 256 * 256 := Int.mul_le_mul hx.2 hy.2 hy0 (by omega)
    omega
  · have hy' : 0 ≤ -y := by omega
    have h1 : 0 ≤ x * (-y) := Int.mul_nonneg hx0 hy'
    have h2 : x * (-y) ≤ 256 * 256 := Int.mul_le_mul hx.2 (by omega) hy' (by omega)
    have heq : x * (-y) = -(x * y) := Int.mul_neg x y
    omega
  · have hx' : 0 ≤ -x := by omega
    have h1 : 0 ≤ (-x) * y := Int.mul_nonneg hx' hy0
    have h2 : (-x) * y ≤ 256 * 256 := Int.mul_le_mul (by omega) hy.2 hy0 (by omega)
    have heq : (-x) * y = -(x * y) := Int.neg_mul x y
    omega
  · have hx' : 0 ≤ -x := by omega
    have hy' : 0 ≤ -y := by omega
    have h1 : 0 ≤ (-x) * (-y) := Int.mul_nonneg hx' hy'
    have h2 : (-x) * (-y) ≤ 256 * 256 := Int.mul_le_mul (by omega) (by omega) hy' (by omega)
    have heq : (-x) * (-y) = x * y := Int.neg_mul_neg x y
    omega

private theorem sNat32_emod (z : Int) (hlo : -(2 ^ 31 : Int) ≤ z) (hhi : z < 2 ^ 31) :
    sNat 32 (z % (2 ^ 32 : Int)).toNat = z := by
  unfold sNat
  split <;> omega

private theorem digit_extract_4 (d0 d1 d2 d3 B : Nat) (hB : 0 < B)
    (h0 : d0 < B) (h1 : d1 < B) (h2 : d2 < B) (h3 : d3 < B) :
    let T := 0 + d0 * B ^ 0 + d1 * B ^ 1 + d2 * B ^ 2 + d3 * B ^ 3
    T < B ^ 4 ∧
    T % B = d0 ∧
    (T / B) % B = d1 ∧
    (T / B ^ 2) % B = d2 ∧
    (T / B ^ 3) % B = d3 := by
  intro T
  have hT : T = d0 + B * (d1 + B * (d2 + B * d3)) := by
    simp only [T, Nat.pow_succ, Nat.pow_zero, Nat.mul_one, Nat.zero_add, Nat.mul_add]
    grind
  have hstep : ∀ x y U : Nat, x < B → y < U → x + B * y < B * U := by
    intro x y U hx hy
    have hmul : B * (y + 1) ≤ B * U := Nat.mul_le_mul_left B hy
    have hsucc : B * (y + 1) = B * y + B := Nat.mul_succ B y
    omega
  have hlt : d0 + B * (d1 + B * (d2 + B * d3)) < B ^ 4 := by
    have a2 := hstep _ _ _ h2 h3
    have a1 := hstep _ _ _ h1 a2
    have a0 := hstep _ _ _ h0 a1
    have hp : B * (B * (B * B)) = B ^ 4 := by simp [Nat.pow_succ]; grind
    exact hp ▸ a0
  have q1 : (d0 + B * (d1 + B * (d2 + B * d3))) / B = d1 + B * (d2 + B * d3) :=
    div_add_mul_base _ _ B hB h0
  have q2 : (d0 + B * (d1 + B * (d2 + B * d3))) / B ^ 2 = d2 + B * d3 := by
    rw [show B ^ 2 = B * B by simp [Nat.pow_succ], ← Nat.div_div_eq_div_mul, q1]
    exact div_add_mul_base _ _ B hB h1
  have q3 : (d0 + B * (d1 + B * (d2 + B * d3))) / B ^ 3 = d3 := by
    rw [show B ^ 3 = B ^ 2 * B by simp [Nat.pow_succ], ← Nat.div_div_eq_div_mul, q2]
    exact div_add_mul_base _ _ B hB h2
  rw [hT]
  refine ⟨hlt, mod_add_mul_base _ _ B h0, ?_, ?_, ?_⟩
  · rw [q1]; exact mod_add_mul_base _ _ B h1
  · rw [q2]; exact mod_add_mul_base _ _ B h2
  · rw [q3]; exact Nat.mod_eq_of_lt h3

private theorem foldl_range4 {α : Type} (f : α → Nat → α) (init : α) :
    (List.range 4).foldl f init = f (f (f (f init 0) 1) 2) 3 := rfl

private theorem laneDot_sumDotI16Lanes (va vb : BitVec 128) :
    let la := lanes16Of128 va
    let lb := lanes16Of128 vb
    let l (j : Nat) : Int :=
      sNat 16 (la.getD (2 * j) 0) * sNat 16 (lb.getD (2 * j) 0) +
      sNat 16 (la.getD (2 * j + 1) 0) * sNat 16 (lb.getD (2 * j + 1) 0)
    sumDotI16Lanes (laneDot va vb) =
      sNat 32 (l 0 % (2 ^ 32 : Int)).toNat +
      sNat 32 (l 1 % (2 ^ 32 : Int)).toNat +
      sNat 32 (l 2 % (2 ^ 32 : Int)).toNat +
      sNat 32 (l 3 % (2 ^ 32 : Int)).toNat := by
  dsimp only
  let la := lanes16Of128 va
  let lb := lanes16Of128 vb
  let l (j : Nat) : Int :=
    sNat 16 (la.getD (2 * j) 0) * sNat 16 (lb.getD (2 * j) 0) +
    sNat 16 (la.getD (2 * j + 1) 0) * sNat 16 (lb.getD (2 * j + 1) 0)
  have hlt : ∀ z : Int, (z % (2 ^ 32 : Int)).toNat < 2 ^ 32 := by
    intro z
    have h1 := Int.emod_lt_of_pos z (by omega : (0 : Int) < 2 ^ 32)
    omega
  have hB : 0 < (2 ^ 32 : Nat) := by omega
  have hpow2 : (2 ^ 32 : Nat) ^ 2 = 2 ^ 64 := by rw [← Nat.pow_mul]
  have hpow3 : (2 ^ 32 : Nat) ^ 3 = 2 ^ 96 := by rw [← Nat.pow_mul]
  have hpow4 : (2 ^ 32 : Nat) ^ 4 = 2 ^ 128 := by rw [← Nat.pow_mul]
  have hdig := digit_extract_4
    (l 0 % (2 ^ 32 : Int)).toNat
    (l 1 % (2 ^ 32 : Int)).toNat
    (l 2 % (2 ^ 32 : Int)).toNat
    (l 3 % (2 ^ 32 : Int)).toNat
    (2 ^ 32) hB (hlt (l 0)) (hlt (l 1)) (hlt (l 2)) (hlt (l 3))
  obtain ⟨hlt4, he0, he1, he2, he3⟩ := hdig
  rw [hpow4] at hlt4
  rw [hpow2] at he2
  rw [hpow3] at he3
  have htot : (laneDot va vb).toNat =
      0 + (l 0 % (2 ^ 32 : Int)).toNat * (2 ^ 32) ^ 0 +
          (l 1 % (2 ^ 32 : Int)).toNat * (2 ^ 32) ^ 1 +
          (l 2 % (2 ^ 32 : Int)).toNat * (2 ^ 32) ^ 2 +
          (l 3 % (2 ^ 32 : Int)).toNat * (2 ^ 32) ^ 3 := by
    unfold laneDot
    rw [BitVec.toNat_ofNat, foldl_range4]
    exact Nat.mod_eq_of_lt hlt4
  unfold sumDotI16Lanes
  rw [htot, he0, he1, he2, he3]

/-- **SIMD128 `i32x4.dot_i16x8_s` Exactness Theorem**:
    For any 8D integer vectors `w, a : Vec8Int` with `|w_i| ≤ 256, |a_i| ≤ 256`,
    executing Wasm SIMD128 `evalLane .dotI16 (packVec8I16 w) (packVec8I16 a)` and
    summing its 4 signed `i32` lanes equals the exact integer dot product `dot8Int w a`! -/
theorem evalLane_dotI16_exact (w a : Vec8Int)
    (hw : ∀ i : Fin 8, -256 ≤ w i ∧ w i ≤ 256)
    (ha : ∀ i : Fin 8, -256 ≤ a i ∧ a i ≤ 256) :
    sumDotI16Lanes (evalLane .dotI16 (packVec8I16 w) (packVec8I16 a)).1 = dot8Int w a := by
  have hlt_u16 : ∀ (f : Vec8Int), ∀ x ∈ (List.finRange 8).map (fun i => intToU16 (f i)), x < 65536 := by
    intro f x hx
    rw [List.mem_map] at hx
    obtain ⟨i, _, rfl⟩ := hx
    unfold intToU16; split <;> exact Nat.mod_lt _ (by decide)
  have hgetW : ∀ k : Nat, (hk : k < 8) →
      (lanes16Of128 (packVec8I16 w)).getD k 0 = intToU16 (w ⟨k, hk⟩) := by
    intro k hk
    unfold packVec8I16
    rw [lanes16Of128_packLanes16_getD _ (by simp) (hlt_u16 w) k hk]
    match k with
    | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 => rfl
  have hgetA : ∀ k : Nat, (hk : k < 8) →
      (lanes16Of128 (packVec8I16 a)).getD k 0 = intToU16 (a ⟨k, hk⟩) := by
    intro k hk
    unfold packVec8I16
    rw [lanes16Of128_packLanes16_getD _ (by simp) (hlt_u16 a) k hk]
    match k with
    | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 => rfl
  have hsW : ∀ i : Fin 8, sNat 16 (intToU16 (w i)) = w i := fun i =>
    sNat16_intToU16 (w i) (by have := hw i; omega) (by have := hw i; omega)
  have hsA : ∀ i : Fin 8, sNat 16 (intToU16 (a i)) = a i := fun i =>
    sNat16_intToU16 (a i) (by have := ha i; omega) (by have := ha i; omega)
  have heval : (evalLane .dotI16 (packVec8I16 w) (packVec8I16 a)).1 =
      laneDot (packVec8I16 w) (packVec8I16 a) := rfl
  rw [heval, laneDot_sumDotI16Lanes]
  dsimp only
  rw [show 2 * 0 = 0 from rfl, show 2 * 0 + 1 = 1 from rfl,
      show 2 * 1 = 2 from rfl, show 2 * 1 + 1 = 3 from rfl,
      show 2 * 2 = 4 from rfl, show 2 * 2 + 1 = 5 from rfl,
      show 2 * 3 = 6 from rfl, show 2 * 3 + 1 = 7 from rfl]
  rw [hgetW 0 (by omega), hgetA 0 (by omega), hgetW 1 (by omega), hgetA 1 (by omega),
      hgetW 2 (by omega), hgetA 2 (by omega), hgetW 3 (by omega), hgetA 3 (by omega),
      hgetW 4 (by omega), hgetA 4 (by omega), hgetW 5 (by omega), hgetA 5 (by omega),
      hgetW 6 (by omega), hgetA 6 (by omega), hgetW 7 (by omega), hgetA 7 (by omega)]
  simp only [hsW, hsA]
  have hb0 : -(2 ^ 31 : Int) ≤ w 0 * a 0 + w 1 * a 1 ∧ w 0 * a 0 + w 1 * a 1 < 2 ^ 31 := by
    have := int_mul_bound_256 (w 0) (a 0) (hw 0) (ha 0)
    have := int_mul_bound_256 (w 1) (a 1) (hw 1) (ha 1); omega
  have hb1 : -(2 ^ 31 : Int) ≤ w 2 * a 2 + w 3 * a 3 ∧ w 2 * a 2 + w 3 * a 3 < 2 ^ 31 := by
    have := int_mul_bound_256 (w 2) (a 2) (hw 2) (ha 2)
    have := int_mul_bound_256 (w 3) (a 3) (hw 3) (ha 3); omega
  have hb2 : -(2 ^ 31 : Int) ≤ w 4 * a 4 + w 5 * a 5 ∧ w 4 * a 4 + w 5 * a 5 < 2 ^ 31 := by
    have := int_mul_bound_256 (w 4) (a 4) (hw 4) (ha 4)
    have := int_mul_bound_256 (w 5) (a 5) (hw 5) (ha 5); omega
  have hb3 : -(2 ^ 31 : Int) ≤ w 6 * a 6 + w 7 * a 7 ∧ w 6 * a 6 + w 7 * a 7 < 2 ^ 31 := by
    have := int_mul_bound_256 (w 6) (a 6) (hw 6) (ha 6)
    have := int_mul_bound_256 (w 7) (a 7) (hw 7) (ha 7); omega
  change sNat 32 ((w 0 * a 0 + w 1 * a 1) % (2 ^ 32 : Int)).toNat +
      sNat 32 ((w 2 * a 2 + w 3 * a 3) % (2 ^ 32 : Int)).toNat +
      sNat 32 ((w 4 * a 4 + w 5 * a 5) % (2 ^ 32 : Int)).toNat +
      sNat 32 ((w 6 * a 6 + w 7 * a 7) % (2 ^ 32 : Int)).toNat = dot8Int w a
  rw [sNat32_emod _ hb0.1 hb0.2, sNat32_emod _ hb1.1 hb1.2,
      sNat32_emod _ hb2.1 hb2.2, sNat32_emod _ hb3.1 hb3.2]
  unfold dot8Int
  omega

/-- Fused register-only `tANS decode → Weyl E8 unfold → Wasm SIMD128 evalLane .dotI16` pipeline. -/
def fusedTansWeylDotV128 (tbl : TansTable) (unfold : Nat → Vec8Int) :
    Nat → Nat → List Bool → List Vec8Int → Int → Option Int
  | 0, _, _, _, acc => some acc
  | _, _, _, [], acc => some acc
  | n + 1, st, bs, a :: aa, acc =>
      match tansDecodeStep tbl st bs with
      | none => none
      | some (s, st1, bs1) =>
          let dv := (evalLane .dotI16 (packVec8I16 (unfold s)) (packVec8I16 a)).1
          fusedTansWeylDotV128 tbl unfold n st1 bs1 aa (acc + sumDotI16Lanes dv)

private theorem fusedTansWeylDotV128_aux (tbl : TansTable) (unfold : Nat → Vec8Int)
    (hw : ∀ s, ∀ i : Fin 8, -256 ≤ unfold s i ∧ unfold s i ≤ 256)
    (syms : List Nat) (acts : List Vec8Int)
    (ha : ∀ a ∈ acts, ∀ i : Fin 8, -256 ≤ a i ∧ a i ≤ 256)
    (initState finalState : Nat) (bs tail : List Bool) (acc : Int)
    (hlen : syms.length = acts.length)
    (henc : tansEncodeStream tbl syms initState = some (finalState, bs)) :
    fusedTansWeylDotV128 tbl unfold syms.length finalState (bs ++ tail) acts acc =
    some (acc + denseWeylDot unfold syms acts) := by
  induction syms generalizing acts finalState bs acc with
  | nil =>
      cases acts with
      | nil => simp [fusedTansWeylDotV128, denseWeylDot]
      | cons _ _ => simp at hlen
  | cons s rest ih =>
      cases acts with
      | nil => simp at hlen
      | cons a aa =>
          simp only [tansEncodeStream] at henc
          cases hr : tansEncodeStream tbl rest initState with
          | none => simp [hr] at henc
          | some p1 =>
              rcases p1 with ⟨st1, bs1⟩
              simp only [hr] at henc
              cases hs : tansEncodeStep tbl s st1 with
              | none => simp [hs] at henc
              | some p2 =>
                  rcases p2 with ⟨st2, b⟩
                  simp only [hs, Option.some.injEq, Prod.mk.injEq] at henc
                  obtain ⟨hf, hbs⟩ := henc
                  subst hf hbs
                  simp only [List.length_cons, fusedTansWeylDotV128, List.append_assoc, denseWeylDot]
                  rw [tans_step_roundtrip tbl s st1 st2 b (bs1 ++ tail) hs]
                  dsimp only
                  have ha0 : ∀ i : Fin 8, -256 ≤ a i ∧ a i ≤ 256 := ha a (by simp)
                  rw [evalLane_dotI16_exact (unfold s) a (hw s) ha0]
                  have hlen' : rest.length = aa.length := by simp at hlen; omega
                  have ha' : ∀ a' ∈ aa, ∀ i : Fin 8, -256 ≤ a' i ∧ a' i ≤ 256 :=
                    fun a' hm => ha a' (by simp [hm])
                  rw [ih aa ha' st1 bs1 (acc + dot8Int (unfold s) a) hlen' hr]
                  congr 1; omega

/-- **Fused tANS → Weyl E8 → SIMD128 `i32x4.dot_i16x8_s` Pipeline Soundness Theorem**:
    Executing the register-only fused pipeline directly over Wasm SIMD128 `evalLane .dotI16`
    produces the exact same result as decompressing the full weight stream and running
    dense dot products! -/
theorem fused_tans_weyl_dot_v128_sound (tbl : TansTable) (unfold : Nat → Vec8Int)
    (hw : ∀ s, ∀ i : Fin 8, -256 ≤ unfold s i ∧ unfold s i ≤ 256)
    (syms : List Nat) (acts : List Vec8Int)
    (ha : ∀ a ∈ acts, ∀ i : Fin 8, -256 ≤ a i ∧ a i ≤ 256)
    (initState finalState : Nat) (bs : List Bool)
    (hlen : syms.length = acts.length)
    (henc : tansEncodeStream tbl syms initState = some (finalState, bs)) :
    fusedTansWeylDotV128 tbl unfold syms.length finalState bs acts 0 =
    some (denseWeylDot unfold syms acts) := by
  have h := fusedTansWeylDotV128_aux tbl unfold hw syms acts ha initState finalState bs [] 0 hlen henc
  simpa using h

/-! ## 5. Concrete Phase 9 Certificates & Anti-Vacuity Positive + Negative Witnesses -/

/-- Concrete integral Cayley octonions witnessing non-trivial Degen 8-square norm. -/
def sampleOctA : Octonion := ⟨2, -1, 3, 0, -2, 1, 1, -1⟩
def sampleOctB : Octonion := ⟨1, 2, -1, 2, 0, -1, 2, 1⟩

/-- Concrete Weyl fundamental chamber representative in `2*E8` (`D8` even coset, sum = 8 ≡ 0 mod 4)
    and a valid signed-permutation cert with even popcount (`0b00110000`, popcnt = 2). -/
def revPerm8 : Fin 8 → Fin 8 := fun i => ⟨7 - i.val, by omega⟩

def goodWeylCert : WeylChamberCert :=
  { chamber := [2, 2, 2, 2, 0, 0, 0, 0]
    op := { perm := revPerm8, invPerm := revPerm8, signMask := 0b00110000 }
    applyH4x2 := false
    expected := [0, 0, 0, 0, -2, -2, 2, 2] }

/-- Concrete Weyl cert exercising the block-Hadamard involution `weylH4x2` in `W(E8)`:
    maps `D8+1` vector `[1,1,1,1,1,1,1,1]` (odd coset) → `D8` vector `[2,0,0,0,2,0,0,0]` (even coset)! -/
def goodWeylCertH4 : WeylChamberCert :=
  { chamber := [1, 1, 1, 1, 1, 1, 1, 1]
    op := { perm := id, invPerm := id, signMask := 0 }
    applyH4x2 := true
    expected := [2, 0, 0, 0, 2, 0, 0, 0] }

/-- Mutated Weyl cert with odd sign-flip popcount (`0b00010000`, popcnt = 1): MUST be rejected! -/
def badWeylCertOddSigns : WeylChamberCert :=
  { chamber := [2, 2, 2, 2, 0, 0, 0, 0]
    op := { perm := revPerm8, invPerm := revPerm8, signMask := 0b00010000 }
    applyH4x2 := false
    expected := [0, 0, 0, 0, -2, 2, 2, 2] }

/-- Mutated Weyl cert with non-E8 chamber (`sum = 2 mod 4`) + Hadamard flag: MUST be rejected! -/
def badWeylCertNonE8 : WeylChamberCert :=
  { chamber := [2, 0, 0, 0, 0, 0, 0, 0]
    op := { perm := revPerm8, invPerm := revPerm8, signMask := 0 }
    applyH4x2 := true
    expected := [0, 0, 0, 0, 1, -1, -1, 1] }

/-- Concrete 8-state (`L = 8, R = 3`) 3-symbol skewed tANS table:
    frequencies `[4, 2, 2]` (entropy `1.5` bits/sym vs `2` bits fixed-width!). -/
def sampleTans8Table : TansTable :=
  { logL := 3
    freqs := [4, 2, 2]
    symSpread := [0, 1, 0, 2, 0, 1, 0, 2]
    decodeTbl :=
      [ { sym := 0, nbBits := 1, newBase := 8 },
        { sym := 1, nbBits := 2, newBase := 8 },
        { sym := 0, nbBits := 1, newBase := 10 },
        { sym := 2, nbBits := 2, newBase := 8 },
        { sym := 0, nbBits := 1, newBase := 12 },
        { sym := 1, nbBits := 2, newBase := 12 },
        { sym := 0, nbBits := 1, newBase := 14 },
        { sym := 2, nbBits := 2, newBase := 12 } ] }

/-- Exact 16-state (`L = 16, R = 4`) 4-symbol skewed tANS table (`freqs = [9, 4, 2, 1]`,
    Shannon entropy `1.592` bits/sym) baked into `cartridges/bench/phase9_octonion_tans_bench.Wrela`. -/
def benchTans16Table : TansTable :=
  { logL := 4
    freqs := [9, 4, 2, 1]
    symSpread := [0, 0, 1, 3, 0, 1, 2, 0, 0, 2, 0, 0, 1, 0, 0, 1]
    decodeTbl :=
      [ { sym := 0, nbBits := 1, newBase := 18 },
        { sym := 0, nbBits := 1, newBase := 20 },
        { sym := 1, nbBits := 2, newBase := 16 },
        { sym := 3, nbBits := 4, newBase := 16 },
        { sym := 0, nbBits := 1, newBase := 22 },
        { sym := 1, nbBits := 2, newBase := 20 },
        { sym := 2, nbBits := 3, newBase := 16 },
        { sym := 0, nbBits := 1, newBase := 24 },
        { sym := 0, nbBits := 1, newBase := 26 },
        { sym := 2, nbBits := 3, newBase := 24 },
        { sym := 0, nbBits := 1, newBase := 28 },
        { sym := 0, nbBits := 1, newBase := 30 },
        { sym := 1, nbBits := 2, newBase := 24 },
        { sym := 0, nbBits := 0, newBase := 16 },
        { sym := 0, nbBits := 0, newBase := 17 },
        { sym := 1, nbBits := 2, newBase := 28 } ] }

/-- Mutated tANS table with overlapping decode ranges (missing state 14 for sym 0): MUST be rejected! -/
def badTans8TableOverlap : TansTable :=
  { sampleTans8Table with
    decodeTbl :=
      [ { sym := 0, nbBits := 1, newBase := 8 },
        { sym := 1, nbBits := 2, newBase := 8 },
        { sym := 0, nbBits := 1, newBase := 10 },
        { sym := 2, nbBits := 2, newBase := 8 },
        { sym := 0, nbBits := 1, newBase := 12 },
        { sym := 1, nbBits := 2, newBase := 12 },
        { sym := 0, nbBits := 1, newBase := 12 }, -- corrupted duplicate base 12 instead of 14
        { sym := 2, nbBits := 2, newBase := 12 } ] }

/-- Mutated tANS table with mismatched frequency table: MUST be rejected! -/
def badTans8TableFreqMismatch : TansTable :=
  { sampleTans8Table with freqs := [5, 2, 1] }

/-- **Phase 9 Anti-Vacuity Positive + Negative Witnesses** (proved by kernel reduction):
    Every Phase 9 certificate checker accepts valid mathematical certificates (including
    Hadamard `weylH4x2` and the exact 16-state `[9,4,2,1]` benchmark tANS table) and
    strictly rejects corrupted/mutated certificates. -/
theorem phase9_anti_vacuity_witnesses :
    (octNorm (octMul sampleOctA sampleOctB) == octNorm sampleOctA * octNorm sampleOctB) = true ∧
    (octNorm sampleOctA == 21) = true ∧
    (octNorm sampleOctB == 16) = true ∧
    checkWeylChamberCert goodWeylCert = true ∧
    checkWeylChamberCert goodWeylCertH4 = true ∧
    checkWeylChamberCert badWeylCertOddSigns = false ∧
    checkWeylChamberCert badWeylCertNonE8 = false ∧
    checkTansTable sampleTans8Table = true ∧
    checkTansTable benchTans16Table = true ∧
    checkTansTable badTans8TableOverlap = false ∧
    checkTansTable badTans8TableFreqMismatch = false ∧
    (match tansEncodeStream sampleTans8Table [0, 1, 0, 0, 2, 0, 1] 8 with
     | some (st, bs) =>
         bs.length == 10 &&
         (tansDecodeStream sampleTans8Table 7 st bs == some ([0, 1, 0, 0, 2, 0, 1], 8, []))
     | none => false) = true := by
  decide

end WrelaSpec
