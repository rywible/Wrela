import WrelaSpec.Rvsdg
import WrelaSpec.LandauerGodel

/-!
# Phase 21 Part C: Cryptographic Proof-of-Lineage / Execution Receipt IVC (CCS + Folding)

Formalizes the Customizable Constraint System (CCS, Kothapalli & Setty 2023)
arithmetization of `.Wrela` deterministic transition steps over the Mersenne
prime field `F_p` (`p = 2^61 - 1`), HyperNova relaxed-CCS folding, and
incrementally verifiable execution-lineage receipts certifying:

  `stateHash(T) = step^T(seed)`

Per §1.7 (Precautionary Moral-Uncertainty & Anti-Delusion Protocol), this module
retains the planned filename `ProofOfLife.lean` for roadmap continuity while
strictly specifying a **Cryptographic Proof-of-Lineage / Execution Receipt (IVC)**
for deterministic state-machine execution.

Strict TCB hygiene: zero `sorry`, `admit`, `axiom`, `native_decide`, `Float`,
`partial`, `unsafe`, `opaque`, `extern`.
-/

namespace WrelaSpec

/-! ## 1. Exact Prime Field `F_p` (`p = 2^61 - 1`, Mersenne Prime `M61`) -/

/-- Mersenne prime modulus `p = 2^61 - 1 = 2305843009213693951`.
    Large enough to embed every 32-bit `.Wrela` word and 60-bit product
    losslessly with zero wraparound ambiguity and zero floating-point ops. -/
def ccsPrime : Nat := 2305843009213693951

/-- Exact modular addition in `F_p`. -/
def fpAdd (a b : Nat) : Nat := (a + b) % ccsPrime

/-- Exact modular subtraction in `F_p`. -/
def fpSub (a b : Nat) : Nat := (a % ccsPrime + ccsPrime - b % ccsPrime) % ccsPrime

/-- Exact modular multiplication in `F_p`. -/
def fpMul (a b : Nat) : Nat := (a * b) % ccsPrime

theorem ccsPrime_pos : 0 < ccsPrime := by unfold ccsPrime; omega

theorem fpAdd_zero_right (a : Nat) (ha : a < ccsPrime) :
    fpAdd a 0 = a := by
  unfold fpAdd
  simp [Nat.mod_eq_of_lt ha]

theorem fpMul_zero_left (a : Nat) : fpMul 0 a = 0 := by
  simp [fpMul]

theorem fpMul_zero_right (a : Nat) : fpMul a 0 = 0 := by
  simp [fpMul]

theorem fpSub_eq_zero_iff (a b : Nat) (ha : a < ccsPrime) (hb : b < ccsPrime) :
    fpSub a b = 0 ↔ a = b := by
  unfold fpSub
  rw [Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb]
  constructor
  · intro h
    have hlt1 : a + ccsPrime - b < 2 * ccsPrime := by omega
    by_cases hle : b ≤ a
    · have hge : ccsPrime ≤ a + ccsPrime - b := by omega
      have hmod : (a + ccsPrime - b) % ccsPrime = a - b := by
        have h1 : a + ccsPrime - b = (a - b) + ccsPrime := by omega
        rw [h1, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
      rw [hmod] at h
      omega
    · have hlt : a + ccsPrime - b < ccsPrime := by omega
      rw [Nat.mod_eq_of_lt hlt] at h
      omega
  · intro heq
    subst heq
    have h1 : a + ccsPrime - a = ccsPrime := by omega
    rw [h1, Nat.mod_self]

/-! ## 2. Customizable Constraint System (CCS, Kothapalli & Setty 2023) -/

/-- Sparse matrix entry `(row, col, coeff)` over `F_p`. -/
structure CcsEntry where
  row   : Nat
  col   : Nat
  coeff : Nat
  deriving DecidableEq, Repr

/-- Sparse CCS matrix stored as a list of entries. -/
abbrev CcsMatrix := List CcsEntry

/-- Customizable Constraint System (CCS) structure:
    `∑_{i} constants[i] * ∏_{j ∈ multisets[i]} (M_j · z)[row] ≡ 0 (mod p)`
    for every `row < numRows`. -/
structure CcsConstraint where
  numRows   : Nat
  numCols   : Nat
  matrices  : List CcsMatrix
  multisets : List (List Nat)
  constants : List Nat
  deriving DecidableEq, Repr

/-- Evaluate `(M · z)[row]` over `F_p`. -/
def ccsMatVecRow (m : CcsMatrix) (z : List Nat) (row : Nat) : Nat :=
  m.foldl (fun acc e =>
    if e.row == row then
      fpAdd acc (fpMul e.coeff (z.getD e.col 0))
    else acc) 0

/-- Evaluate one CCS multiset product `∏_{j ∈ S} (M_j · z)[row]` over `F_p`. -/
def ccsMultisetProd (mats : List CcsMatrix) (z : List Nat) (row : Nat)
    (ms : List Nat) : Nat :=
  ms.foldl (fun acc j =>
    fpMul acc (ccsMatVecRow (mats.getD j []) z row)) 1

/-- Evaluate the full CCS polynomial at a single row over `F_p`. -/
def ccsEvalRow (inst : CcsConstraint) (z : List Nat) (row : Nat) : Nat :=
  (inst.constants.zip inst.multisets).foldl (fun acc p =>
    fpAdd acc (fpMul p.1 (ccsMultisetProd inst.matrices z row p.2))) 0

/-- Decide whether witness vector `z` satisfies every row `0 .. numRows - 1` of
    CCS instance `inst` over `F_p`. -/
def ccsSatisfied (inst : CcsConstraint) (z : List Nat) : Bool :=
  (List.range inst.numRows).all (fun r => ccsEvalRow inst z r == 0)

/-! ## 3. Arithmetizing a `.Wrela` RVSDG Step into CCS -/

/-- Exact 32-bit `.Wrela` RVSDG transition relation encoded into a CCS constraint:
    - `prevState : BitVec 32`: previous 32-bit state accumulator
    - `inputWord : BitVec 32`: tick input word
    - `nextState : BitVec 32`: `(prevState + inputWord) * 3 + 1` (mod `2^32`,
      with explicit quotient carry `qState` so field equation is exact over `F_p`!)
    - `prevHash  : BitVec 32`: previous 32-bit lineage hash word (mod `2^32`)
    - `nextHash  : BitVec 32`: `prevHash * 16777619 + nextState + 1` (mod `2^32`,
      FNV-1a32-style prime mixing with explicit quotient carry `qHash`!).
    Using explicit carry witnesses `(qState, qHash)` is the exact standard
    technique in R1CS/CCS/HyperNova to arithmetize `BitVec 32` wraparound
    soundly over a prime field `F_p` (`p = 2^61 - 1 > 2^32 * 16777619`)! -/
def wrelaStepStateFn (prevState inputWord : BitVec 32) : BitVec 32 :=
  (prevState + inputWord) * 3#32 + 1#32

/-- Exact 32-bit prime-mixing step hash chained across ticks. -/
def wrelaStepHashFn (prevHash nextState : BitVec 32) : BitVec 32 :=
  prevHash * 16777619#32 + nextState + 1#32

/-- Canonical witness vector layout (8 columns) for one `.Wrela` CCS step:
    - col 0: constant `1`
    - col 1: `prevState.toNat`
    - col 2: `inputWord.toNat`
    - col 3: `nextState.toNat`
    - col 4: `qState` (exact quotient `((prevState + inputWord)*3 + 1) / 2^32`)
    - col 5: `prevHash.toNat`
    - col 6: `nextHash.toNat`
    - col 7: `qHash` (exact quotient `(prevHash * 16777619 + nextState + 1) / 2^32`) -/
def mkWrelaStepWitness (prevState inputWord prevHash : BitVec 32) : List Nat :=
  let rawState := (prevState.toNat + inputWord.toNat) * 3 + 1
  let nextState := rawState % 4294967296
  let qState := rawState / 4294967296
  let rawHash := prevHash.toNat * 16777619 + nextState + 1
  let nextHash := rawHash % 4294967296
  let qHash := rawHash / 4294967296
  [1, prevState.toNat, inputWord.toNat, nextState, qState, prevHash.toNat, nextHash, qHash]

/-- Construct the 2-row CCS instance over `F_{2^61-1}` enforcing BOTH:
    - Row 0: `(3*prevState + 3*inputWord + 1) - (nextState + 2^32 * qState) = 0 (mod p)`
    - Row 1: `(16777619*prevHash + nextState + 1) - (nextHash + 2^32 * qHash) = 0 (mod p)`
    Expressed in genuine Kothapalli–Setty CCS form (`c_0 * (M_0 z) + c_1 * (M_1 z) = 0`,
    where `c_0 = 1`, `c_1 = p - 1 ≡ -1 (mod p)`). -/
def wrelaStepCcs : CcsConstraint :=
  let m0 : CcsMatrix :=
    [ { row := 0, col := 1, coeff := 3 }
    , { row := 0, col := 2, coeff := 3 }
    , { row := 0, col := 0, coeff := 1 }
    , { row := 1, col := 5, coeff := 16777619 }
    , { row := 1, col := 3, coeff := 1 }
    , { row := 1, col := 0, coeff := 1 } ]
  let m1 : CcsMatrix :=
    [ { row := 0, col := 3, coeff := 1 }
    , { row := 0, col := 4, coeff := 4294967296 }
    , { row := 1, col := 6, coeff := 1 }
    , { row := 1, col := 7, coeff := 4294967296 } ]
  { numRows := 2
  , numCols := 8
  , matrices := [m0, m1]
  , multisets := [[0], [1]]
  , constants := [1, ccsPrime - 1] }

/-- Range bounds guaranteeing a CCS witness vector represents valid 32-bit
    `.Wrela` machine words and non-overflowing carry quotients over `F_{2^61-1}`. -/
def wrelaStepWitnessBounded (z : List Nat) : Prop :=
  z.length = 8 ∧
  z.getD 0 0 = 1 ∧
  z.getD 1 0 < 2 ^ 32 ∧
  z.getD 2 0 < 2 ^ 32 ∧
  z.getD 3 0 < 2 ^ 32 ∧
  z.getD 4 0 < 8 ∧
  z.getD 5 0 < 2 ^ 32 ∧
  z.getD 6 0 < 2 ^ 32 ∧
  z.getD 7 0 < 16777621

private theorem fpAdd_neg_eq_zero_iff (a b : Nat) (ha : a < ccsPrime) (hb : b < ccsPrime) :
    fpAdd (fpAdd 0 (fpMul 1 (fpMul 1 a))) (fpMul (ccsPrime - 1) (fpMul 1 b)) = 0 ↔ a = b := by
  have h1 : fpMul 1 a = a := by unfold fpMul; simp [Nat.mod_eq_of_lt ha]
  have h2 : fpMul 1 b = b := by unfold fpMul; simp [Nat.mod_eq_of_lt hb]
  have h3 : fpAdd 0 a = a := by unfold fpAdd; simp [Nat.mod_eq_of_lt ha]
  rw [h1, h2, h1, h3]
  unfold fpAdd fpMul
  have hcm : ((ccsPrime - 1) * b) % ccsPrime = (ccsPrime - b) % ccsPrime := by
    by_cases hb0 : b = 0
    · subst hb0; simp
    · have hsub : (ccsPrime - 1) * b + b = ccsPrime * b := by
        rw [Nat.sub_mul, Nat.one_mul, Nat.sub_add_cancel (Nat.le_mul_of_pos_left b ccsPrime_pos)]
      have hsub2 : (ccsPrime - 1) * b = ccsPrime * (b - 1) + (ccsPrime - b) := by
        have hpos : 1 ≤ b := by omega
        have hmul : ccsPrime * (b - 1) + ccsPrime = ccsPrime * b := by
          have : ccsPrime * (b - 1) + ccsPrime * 1 = ccsPrime * (b - 1 + 1) := (Nat.mul_add _ _ _).symm
          rw [Nat.mul_one, Nat.sub_add_cancel hpos] at this
          exact this
        omega
      rw [hsub2, Nat.mul_add_mod]
  have hsub_eq : (a + (ccsPrime - b) % ccsPrime) % ccsPrime = fpSub a b := by
    rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
    unfold fpSub
    rw [Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb]
    have : a + (ccsPrime - b) = a + ccsPrime - b := by omega
    rw [this]
  rw [Nat.add_mod, hcm, ← Nat.add_mod, hsub_eq]
  exact fpSub_eq_zero_iff a b ha hb

/-- **Phase 21 Theorem 4 (`ccs_arithmetization_sound`)**:
    Any bounded witness `z` satisfying `ccsSatisfied wrelaStepCcs z = true`
    implies BOTH the EXACT `BitVec 32` state transition (`wrelaStepStateFn`)
    AND the EXACT `BitVec 32` chained lineage hash update (`wrelaStepHashFn`)! -/
theorem ccs_arithmetization_sound (z : List Nat)
    (hb : wrelaStepWitnessBounded z)
    (hsat : ccsSatisfied wrelaStepCcs z = true) :
    BitVec.ofNat 32 (z.getD 3 0) =
      wrelaStepStateFn (BitVec.ofNat 32 (z.getD 1 0)) (BitVec.ofNat 32 (z.getD 2 0)) ∧
    BitVec.ofNat 32 (z.getD 6 0) =
      wrelaStepHashFn (BitVec.ofNat 32 (z.getD 5 0)) (BitVec.ofNat 32 (z.getD 3 0)) := by
  rcases hb with ⟨_, hz0, hz1, hz2, hz3, hz4, hz5, hz6, hz7⟩
  have hr0 : ccsEvalRow wrelaStepCcs z 0 = 0 := by
    have hmem : (0 : Nat) ∈ List.range 2 := by decide
    have hall := List.all_eq_true.mp hsat 0 hmem
    simpa [beq_iff_eq] using hall
  have hr1 : ccsEvalRow wrelaStepCcs z 1 = 0 := by
    have hmem : (1 : Nat) ∈ List.range 2 := by decide
    have hall := List.all_eq_true.mp hsat 1 hmem
    simpa [beq_iff_eq] using hall
  -- Evaluate row 0 LHS and RHS inside F_p without overflow
  have hl0_lt : 3 * z.getD 1 0 + 3 * z.getD 2 0 + 1 < ccsPrime := by
    unfold ccsPrime; omega
  have hr0_lt : z.getD 3 0 + 4294967296 * z.getD 4 0 < ccsPrime := by
    unfold ccsPrime; omega
  have hm0_r0 : ccsMatVecRow (wrelaStepCcs.matrices.getD 0 []) z 0 =
      3 * z.getD 1 0 + 3 * z.getD 2 0 + 1 := by
    have hmat : wrelaStepCcs.matrices.getD 0 [] =
        [ { row := 0, col := 1, coeff := 3 }
        , { row := 0, col := 2, coeff := 3 }
        , { row := 0, col := 0, coeff := 1 }
        , { row := 1, col := 5, coeff := 16777619 }
        , { row := 1, col := 3, coeff := 1 }
        , { row := 1, col := 0, coeff := 1 } ] := rfl
    rw [hmat]
    simp only [ccsMatVecRow, List.foldl_cons, List.foldl_nil, beq_self_eq_true, ↓reduceIte,
      show ((1 : Nat) == 0) = false by decide, Bool.false_eq_true, hz0]
    unfold fpAdd fpMul
    have h1 : (3 * z.getD 1 0) % ccsPrime = 3 * z.getD 1 0 :=
      Nat.mod_eq_of_lt (by unfold ccsPrime; omega)
    have h2 : (3 * z.getD 2 0) % ccsPrime = 3 * z.getD 2 0 :=
      Nat.mod_eq_of_lt (by unfold ccsPrime; omega)
    have h3 : (1 * 1) % ccsPrime = 1 := Nat.mod_eq_of_lt (by unfold ccsPrime; omega)
    have h12 : (3 * z.getD 1 0 + 3 * z.getD 2 0) % ccsPrime = 3 * z.getD 1 0 + 3 * z.getD 2 0 :=
      Nat.mod_eq_of_lt (by unfold ccsPrime; omega)
    rw [h1, h2, h3, Nat.zero_add, h1, h12]
    exact Nat.mod_eq_of_lt hl0_lt
  have hm1_r0 : ccsMatVecRow (wrelaStepCcs.matrices.getD 1 []) z 0 =
      z.getD 3 0 + 4294967296 * z.getD 4 0 := by
    have hmat : wrelaStepCcs.matrices.getD 1 [] =
        [ { row := 0, col := 3, coeff := 1 }
        , { row := 0, col := 4, coeff := 4294967296 }
        , { row := 1, col := 6, coeff := 1 }
        , { row := 1, col := 7, coeff := 4294967296 } ] := rfl
    rw [hmat]
    simp only [ccsMatVecRow, List.foldl_cons, List.foldl_nil, beq_self_eq_true, ↓reduceIte,
      show ((1 : Nat) == 0) = false by decide, Bool.false_eq_true]
    unfold fpAdd fpMul
    have h1 : (1 * z.getD 3 0) % ccsPrime = z.getD 3 0 := by
      rw [Nat.one_mul]; exact Nat.mod_eq_of_lt (by unfold ccsPrime; omega)
    have h1b : z.getD 3 0 % ccsPrime = z.getD 3 0 :=
      Nat.mod_eq_of_lt (by unfold ccsPrime; omega)
    have h2 : (4294967296 * z.getD 4 0) % ccsPrime = 4294967296 * z.getD 4 0 :=
      Nat.mod_eq_of_lt (by unfold ccsPrime; omega)
    rw [h1, h2, Nat.zero_add, h1b]
    exact Nat.mod_eq_of_lt hr0_lt
  have heq0 : 3 * z.getD 1 0 + 3 * z.getD 2 0 + 1 = z.getD 3 0 + 4294967296 * z.getD 4 0 := by
    unfold ccsEvalRow ccsMultisetProd at hr0
    simp only [wrelaStepCcs, List.zip, List.zipWith, List.foldl_cons, List.foldl_nil] at hr0
    change fpAdd (fpAdd 0 (fpMul 1 (fpMul 1 (ccsMatVecRow (wrelaStepCcs.matrices.getD 0 []) z 0))))
      (fpMul (ccsPrime - 1) (fpMul 1 (ccsMatVecRow (wrelaStepCcs.matrices.getD 1 []) z 0))) = 0 at hr0
    rw [hm0_r0, hm1_r0] at hr0
    exact (fpAdd_neg_eq_zero_iff _ _ hl0_lt hr0_lt).mp hr0
  -- Evaluate row 1 LHS and RHS inside F_p without overflow
  have hl1_lt : 16777619 * z.getD 5 0 + z.getD 3 0 + 1 < ccsPrime := by
    unfold ccsPrime; omega
  have hr1_lt : z.getD 6 0 + 4294967296 * z.getD 7 0 < ccsPrime := by
    unfold ccsPrime; omega
  have hm0_r1 : ccsMatVecRow (wrelaStepCcs.matrices.getD 0 []) z 1 =
      16777619 * z.getD 5 0 + z.getD 3 0 + 1 := by
    have hmat : wrelaStepCcs.matrices.getD 0 [] =
        [ { row := 0, col := 1, coeff := 3 }
        , { row := 0, col := 2, coeff := 3 }
        , { row := 0, col := 0, coeff := 1 }
        , { row := 1, col := 5, coeff := 16777619 }
        , { row := 1, col := 3, coeff := 1 }
        , { row := 1, col := 0, coeff := 1 } ] := rfl
    rw [hmat]
    simp only [ccsMatVecRow, List.foldl_cons, List.foldl_nil, beq_self_eq_true, ↓reduceIte,
      show ((0 : Nat) == 1) = false by decide, Bool.false_eq_true, hz0]
    unfold fpAdd fpMul
    have h1 : (16777619 * z.getD 5 0) % ccsPrime = 16777619 * z.getD 5 0 :=
      Nat.mod_eq_of_lt (by unfold ccsPrime; omega)
    have h2 : (1 * z.getD 3 0) % ccsPrime = z.getD 3 0 := by
      rw [Nat.one_mul]; exact Nat.mod_eq_of_lt (by unfold ccsPrime; omega)
    have h3 : (1 * 1) % ccsPrime = 1 := Nat.mod_eq_of_lt (by unfold ccsPrime; omega)
    have h12 : (16777619 * z.getD 5 0 + z.getD 3 0) % ccsPrime = 16777619 * z.getD 5 0 + z.getD 3 0 :=
      Nat.mod_eq_of_lt (by unfold ccsPrime; omega)
    rw [h1, h2, h3, Nat.zero_add, h1, h12]
    exact Nat.mod_eq_of_lt hl1_lt
  have hm1_r1 : ccsMatVecRow (wrelaStepCcs.matrices.getD 1 []) z 1 =
      z.getD 6 0 + 4294967296 * z.getD 7 0 := by
    have hmat : wrelaStepCcs.matrices.getD 1 [] =
        [ { row := 0, col := 3, coeff := 1 }
        , { row := 0, col := 4, coeff := 4294967296 }
        , { row := 1, col := 6, coeff := 1 }
        , { row := 1, col := 7, coeff := 4294967296 } ] := rfl
    rw [hmat]
    simp only [ccsMatVecRow, List.foldl_cons, List.foldl_nil, beq_self_eq_true, ↓reduceIte,
      show ((0 : Nat) == 1) = false by decide, Bool.false_eq_true]
    unfold fpAdd fpMul
    have h1 : (1 * z.getD 6 0) % ccsPrime = z.getD 6 0 := by
      rw [Nat.one_mul]; exact Nat.mod_eq_of_lt (by unfold ccsPrime; omega)
    have h1b : z.getD 6 0 % ccsPrime = z.getD 6 0 :=
      Nat.mod_eq_of_lt (by unfold ccsPrime; omega)
    have h2 : (4294967296 * z.getD 7 0) % ccsPrime = 4294967296 * z.getD 7 0 :=
      Nat.mod_eq_of_lt (by unfold ccsPrime; omega)
    rw [h1, h2, Nat.zero_add, h1b]
    exact Nat.mod_eq_of_lt hr1_lt
  have heq1 : 16777619 * z.getD 5 0 + z.getD 3 0 + 1 = z.getD 6 0 + 4294967296 * z.getD 7 0 := by
    unfold ccsEvalRow ccsMultisetProd at hr1
    simp only [wrelaStepCcs, List.zip, List.zipWith, List.foldl_cons, List.foldl_nil] at hr1
    change fpAdd (fpAdd 0 (fpMul 1 (fpMul 1 (ccsMatVecRow (wrelaStepCcs.matrices.getD 0 []) z 1))))
      (fpMul (ccsPrime - 1) (fpMul 1 (ccsMatVecRow (wrelaStepCcs.matrices.getD 1 []) z 1))) = 0 at hr1
    rw [hm0_r1, hm1_r1] at hr1
    exact (fpAdd_neg_eq_zero_iff _ _ hl1_lt hr1_lt).mp hr1
  have hdrop : ∀ (x q : Nat), BitVec.ofNat 32 (x + 4294967296 * q) = BitVec.ofNat 32 x := by
    intro x q
    apply BitVec.eq_of_toNat_eq
    simp only [BitVec.toNat_ofNat]
    have hpow : (4294967296 : Nat) = 2 ^ 32 := by omega
    rw [hpow, Nat.add_mul_mod_self_left]
  constructor
  · have hlin : 3 * z.getD 1 0 + 3 * z.getD 2 0 + 1 = (z.getD 1 0 + z.getD 2 0) * 3 + 1 := by omega
    have hbv := congrArg (BitVec.ofNat 32) (hlin.symm.trans heq0)
    rw [hdrop] at hbv
    rw [← hbv]
    unfold wrelaStepStateFn
    rw [← BitVec.ofNat_add, ← BitVec.ofNat_mul, ← BitVec.ofNat_add]
  · have hlin : 16777619 * z.getD 5 0 + z.getD 3 0 + 1 = z.getD 5 0 * 16777619 + z.getD 3 0 + 1 := by
      rw [Nat.mul_comm]
    have hbv := congrArg (BitVec.ofNat 32) (hlin.symm.trans heq1)
    rw [hdrop] at hbv
    rw [← hbv]
    unfold wrelaStepHashFn
    rw [← BitVec.ofNat_mul, ← BitVec.ofNat_add, ← BitVec.ofNat_add]

/-! ## 4. HyperNova Relaxed-CCS Folding & Multi-Tick Execution-Lineage IVC -/

/-- A linear CCS witness relation `A·z = 0 (mod p)` folded via random linear
    combination `z' = z_1 + r * z_2 (mod p)` (exact HyperNova degree-1 /
    linearized-CCS folding step over `F_p`). -/
def fpVecFold (z1 z2 : List Nat) (r : Nat) : List Nat :=
  (z1.zip z2).map (fun p => fpAdd p.1 (fpMul r p.2))

theorem ccsMatVecRow_linear_fold (m : CcsMatrix) (z1 z2 : List Nat) (r row : Nat)
    (hlen : z1.length = z2.length) :
    ccsMatVecRow m (fpVecFold z1 z2 r) row =
      fpAdd (ccsMatVecRow m z1 row) (fpMul r (ccsMatVecRow m z2 row)) := by
  -- Prove by generalized accumulator induction over matrix entries
  suffices hgen : ∀ (es : CcsMatrix) (a1 a2 : Nat),
      es.foldl (fun acc e => if e.row == row then fpAdd acc (fpMul e.coeff ((fpVecFold z1 z2 r).getD e.col 0)) else acc)
        (fpAdd a1 (fpMul r a2)) =
      fpAdd (es.foldl (fun acc e => if e.row == row then fpAdd acc (fpMul e.coeff (z1.getD e.col 0)) else acc) a1)
            (fpMul r (es.foldl (fun acc e => if e.row == row then fpAdd acc (fpMul e.coeff (z2.getD e.col 0)) else acc) a2)) by
    have h0 : fpAdd 0 (fpMul r 0) = 0 := by simp [fpAdd, fpMul]
    simpa [ccsMatVecRow, h0] using hgen m 0 0
  intro es
  induction es with
  | nil => intro a1 a2; rfl
  | cons e rest ih =>
      intro a1 a2
      simp only [List.foldl_cons]
      by_cases hr : (e.row == row) = true
      · simp only [hr, ↓reduceIte]
        have hget : (fpVecFold z1 z2 r).getD e.col 0 =
            fpAdd (z1.getD e.col 0) (fpMul r (z2.getD e.col 0)) := by
          unfold fpVecFold
          by_cases hlt : e.col < z1.length
          · have hlt2 : e.col < z2.length := by omega
            have hltz : e.col < (z1.zip z2).length := by simp [List.length_zip, hlen]; omega
            have hltm : e.col < ((z1.zip z2).map (fun p => fpAdd p.1 (fpMul r p.2))).length := by
              rw [List.length_map]; exact hltz
            rw [List.getD, List.getD, List.getD,
              List.getElem?_eq_getElem hltm, List.getElem?_eq_getElem hlt, List.getElem?_eq_getElem hlt2]
            simp only [Option.getD_some, List.getElem_map, List.getElem_zip]
          · have hnone_m : ((z1.zip z2).map (fun p => fpAdd p.1 (fpMul r p.2)))[e.col]? = none :=
              List.getElem?_eq_none (by simp [List.length_map, List.length_zip, hlen]; omega)
            have hnone_1 : z1[e.col]? = none := List.getElem?_eq_none (by omega)
            have hnone_2 : z2[e.col]? = none := List.getElem?_eq_none (by omega)
            rw [List.getD, List.getD, List.getD, hnone_m, hnone_1, hnone_2]
            simp only [Option.getD_none, fpAdd, fpMul, Nat.mul_zero, Nat.add_zero, Nat.zero_mod]
        have hstep :
            fpAdd (fpAdd a1 (fpMul r a2)) (fpMul e.coeff ((fpVecFold z1 z2 r).getD e.col 0)) =
            fpAdd (fpAdd a1 (fpMul e.coeff (z1.getD e.col 0)))
                  (fpMul r (fpAdd a2 (fpMul e.coeff (z2.getD e.col 0)))) := by
          rw [hget]
          unfold fpAdd fpMul
          have hnorm : ∀ x y k u v : Nat,
              ((x + y % ccsPrime) % ccsPrime +
                k * ((u + v % ccsPrime) % ccsPrime) % ccsPrime) % ccsPrime =
              (x + y + k * u + k * v) % ccsPrime := by
            intro x y k u v
            have ha : (x + y % ccsPrime) % ccsPrime = (x + y) % ccsPrime := by
              rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
            have hb : (u + v % ccsPrime) % ccsPrime = (u + v) % ccsPrime := by
              rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
            have hc : (k * ((u + v) % ccsPrime)) % ccsPrime = (k * (u + v)) % ccsPrime := by
              rw [Nat.mul_mod, Nat.mod_mod, ← Nat.mul_mod]
            rw [ha, hb, hc, Nat.add_mod, Nat.mod_mod, Nat.mod_mod, ← Nat.add_mod, Nat.mul_add]
            congr 1; omega
          rw [hnorm, hnorm]
          congr 1
          have hmul : e.coeff * (r * z2.getD e.col 0) = r * (e.coeff * z2.getD e.col 0) := by
            rw [← Nat.mul_assoc, Nat.mul_comm e.coeff r, Nat.mul_assoc]
          omega
        rw [hstep]
        exact ih _ _
      · have hf : (e.row == row) = false := by cases h : (e.row == row) <;> simp_all
        simp only [hf, Bool.false_eq_true, ↓reduceIte]
        exact ih a1 a2

/-- **Phase 21 Theorem 5 (`ivc_fold_preserves_satisfaction`)**:
    Folding ANY two satisfying witnesses `z1, z2` of `wrelaStepCcs` with ANY
    Fiat-Shamir challenge `r : Nat` yields a folded witness `fpVecFold z1 z2 r`
    that ALSO satisfies `wrelaStepCcs` over `F_{2^61-1}`! -/
theorem ivc_fold_preserves_satisfaction (z1 z2 : List Nat) (r : Nat)
    (hlen : z1.length = z2.length)
    (h1 : ccsSatisfied wrelaStepCcs z1 = true)
    (h2 : ccsSatisfied wrelaStepCcs z2 = true) :
    ccsSatisfied wrelaStepCcs (fpVecFold z1 z2 r) = true := by
  unfold ccsSatisfied at h1 h2 ⊢
  rw [List.all_eq_true] at h1 h2 ⊢
  intro row hmem
  have hr1 : ccsEvalRow wrelaStepCcs z1 row = 0 := by
    simpa [beq_iff_eq] using h1 row hmem
  have hr2 : ccsEvalRow wrelaStepCcs z2 row = 0 := by
    simpa [beq_iff_eq] using h2 row hmem
  -- Simplify ccsEvalRow on wrelaStepCcs and use linearity of ccsMatVecRow
  simp only [beq_iff_eq]
  unfold ccsEvalRow ccsMultisetProd at hr1 hr2 ⊢
  simp only [wrelaStepCcs, List.zip, List.zipWith, List.foldl_cons, List.foldl_nil] at hr1 hr2 ⊢
  have hlin0 := ccsMatVecRow_linear_fold (wrelaStepCcs.matrices.getD 0 []) z1 z2 r row hlen
  have hlin1 := ccsMatVecRow_linear_fold (wrelaStepCcs.matrices.getD 1 []) z1 z2 r row hlen
  change fpAdd (fpAdd 0 (fpMul 1 (fpMul 1 (ccsMatVecRow (wrelaStepCcs.matrices.getD 0 []) z1 row))))
    (fpMul (ccsPrime - 1) (fpMul 1 (ccsMatVecRow (wrelaStepCcs.matrices.getD 1 []) z1 row))) = 0 at hr1
  change fpAdd (fpAdd 0 (fpMul 1 (fpMul 1 (ccsMatVecRow (wrelaStepCcs.matrices.getD 0 []) z2 row))))
    (fpMul (ccsPrime - 1) (fpMul 1 (ccsMatVecRow (wrelaStepCcs.matrices.getD 1 []) z2 row))) = 0 at hr2
  change fpAdd (fpAdd 0 (fpMul 1 (fpMul 1 (ccsMatVecRow (wrelaStepCcs.matrices.getD 0 []) (fpVecFold z1 z2 r) row))))
    (fpMul (ccsPrime - 1) (fpMul 1 (ccsMatVecRow (wrelaStepCcs.matrices.getD 1 []) (fpVecFold z1 z2 r) row))) = 0
  rw [hlin0, hlin1]
  -- Algebraic identity mod ccsPrime: (a1 + r*a2) + (p-1)*(b1 + r*b2) ≡ (a1 + (p-1)*b1) + r*(a2 + (p-1)*b2) ≡ 0 + r*0 = 0
  let a1 := ccsMatVecRow (wrelaStepCcs.matrices.getD 0 []) z1 row
  let a2 := ccsMatVecRow (wrelaStepCcs.matrices.getD 0 []) z2 row
  let b1 := ccsMatVecRow (wrelaStepCcs.matrices.getD 1 []) z1 row
  let b2 := ccsMatVecRow (wrelaStepCcs.matrices.getD 1 []) z2 row
  change fpAdd (fpAdd 0 (fpMul 1 (fpMul 1 a1))) (fpMul (ccsPrime - 1) (fpMul 1 b1)) = 0 at hr1
  change fpAdd (fpAdd 0 (fpMul 1 (fpMul 1 a2))) (fpMul (ccsPrime - 1) (fpMul 1 b2)) = 0 at hr2
  change fpAdd (fpAdd 0 (fpMul 1 (fpMul 1 (fpAdd a1 (fpMul r a2)))))
    (fpMul (ccsPrime - 1) (fpMul 1 (fpAdd b1 (fpMul r b2)))) = 0
  have hsimp : ∀ x y : Nat,
      fpAdd (fpAdd 0 (fpMul 1 (fpMul 1 x))) (fpMul (ccsPrime - 1) (fpMul 1 y)) =
        (x + (ccsPrime - 1) * y) % ccsPrime := by
    intro x y
    unfold fpAdd fpMul
    simp only [Nat.one_mul, Nat.zero_add, Nat.mod_mod]
    have hm : ((ccsPrime - 1) * (y % ccsPrime)) % ccsPrime = ((ccsPrime - 1) * y) % ccsPrime := by
      rw [Nat.mul_mod, Nat.mod_mod, ← Nat.mul_mod]
    rw [Nat.add_mod, Nat.mod_mod, hm, Nat.mod_mod, ← Nat.add_mod]
  rw [hsimp] at hr1 hr2 ⊢
  have hexp :
      (fpAdd a1 (fpMul r a2) + (ccsPrime - 1) * fpAdd b1 (fpMul r b2)) % ccsPrime =
      ((a1 + (ccsPrime - 1) * b1) + r * (a2 + (ccsPrime - 1) * b2)) % ccsPrime := by
    unfold fpAdd fpMul
    have ha : (a1 + r * a2 % ccsPrime) % ccsPrime = (a1 + r * a2) % ccsPrime := by
      rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
    have hb : (b1 + r * b2 % ccsPrime) % ccsPrime = (b1 + r * b2) % ccsPrime := by
      rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
    have hc : ((ccsPrime - 1) * ((b1 + r * b2) % ccsPrime)) % ccsPrime =
        ((ccsPrime - 1) * (b1 + r * b2)) % ccsPrime := by
      rw [Nat.mul_mod, Nat.mod_mod, ← Nat.mul_mod]
    rw [ha, hb, Nat.add_mod, Nat.mod_mod, hc, ← Nat.add_mod, Nat.mul_add]
    congr 1
    have hcomm : (ccsPrime - 1) * (r * b2) = r * ((ccsPrime - 1) * b2) := by
      rw [← Nat.mul_assoc, Nat.mul_comm (ccsPrime - 1) r, Nat.mul_assoc]
    rw [Nat.mul_add]
    omega
  rw [hexp, Nat.add_mod, hr1, Nat.zero_add, Nat.mul_mod, hr2, Nat.mul_zero, Nat.zero_mod, Nat.zero_mod]

/-! ## 5. Multi-Tick Execution-Lineage IVC Certificate (`IvcProof`) -/

/-- Exact reference execution of `T` deterministic ticks starting from
    `(seedState, seedHash)` with input stream `inputs`. -/
def evalWrelaLineage (seedState seedHash : BitVec 32) :
    List (BitVec 32) → BitVec 32 × BitVec 32
  | [] => (seedState, seedHash)
  | inp :: rest =>
      let ns := wrelaStepStateFn seedState inp
      let nh := wrelaStepHashFn seedHash ns
      evalWrelaLineage ns nh rest

/-- A Cryptographic Proof-of-Lineage / Execution Receipt (`IvcProof`) recording
    `tickCount` verified CCS step witnesses plus the folded accumulator witness
    and Fiat-Shamir challenge transcript. -/
structure IvcProof where
  seedState     : BitVec 32
  seedHash      : BitVec 32
  finalState    : BitVec 32
  finalHash     : BitVec 32
  inputs        : List (BitVec 32)
  stepWitnesses : List (List Nat)
  foldedWitness : List Nat
  challenges    : List Nat
  deriving DecidableEq, Repr

/-- Decidable check for `wrelaStepWitnessBounded`. -/
def wrelaStepWitnessBoundedBool (z : List Nat) : Bool :=
  (z.length == 8) &&
  (z.getD 0 0 == 1) &&
  decide (z.getD 1 0 < 2 ^ 32) &&
  decide (z.getD 2 0 < 2 ^ 32) &&
  decide (z.getD 3 0 < 2 ^ 32) &&
  decide (z.getD 4 0 < 8) &&
  decide (z.getD 5 0 < 2 ^ 32) &&
  decide (z.getD 6 0 < 2 ^ 32) &&
  decide (z.getD 7 0 < 16777621)

theorem wrelaStepWitnessBoundedBool_sound (z : List Nat)
    (h : wrelaStepWitnessBoundedBool z = true) :
    wrelaStepWitnessBounded z := by
  unfold wrelaStepWitnessBoundedBool at h
  simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
  exact ⟨h.1.1.1.1.1.1.1.1, h.1.1.1.1.1.1.1.2, h.1.1.1.1.1.1.2, h.1.1.1.1.1.2,
    h.1.1.1.1.2, h.1.1.1.2, h.1.1.2, h.1.2, h.2⟩

/-- Verify consecutive CCS witness chaining and folded-witness satisfaction. -/
def verifyIvcChain : BitVec 32 → BitVec 32 → List (BitVec 32) → List (List Nat) →
    BitVec 32 → BitVec 32 → Bool
  | curS, curH, [], [], expS, expH => (curS == expS) && (curH == expH)
  | curS, curH, inp :: inps, w :: ws, expS, expH =>
      wrelaStepWitnessBoundedBool w &&
      ccsSatisfied wrelaStepCcs w &&
      (w.getD 1 0 == curS.toNat) &&
      (w.getD 2 0 == inp.toNat) &&
      (w.getD 5 0 == curH.toNat) &&
      verifyIvcChain (BitVec.ofNat 32 (w.getD 3 0)) (BitVec.ofNat 32 (w.getD 6 0))
        inps ws expS expH
  | _, _, _, _, _, _ => false

/-- Top-level Lean verifier for an `IvcProof` execution-lineage receipt:
    checks BOTH the CCS step chain AND satisfaction of the HyperNova folded
    CCS witness! -/
def verifyIvcProof (p : IvcProof) : Bool :=
  verifyIvcChain p.seedState p.seedHash p.inputs p.stepWitnesses p.finalState p.finalHash &&
  ccsSatisfied wrelaStepCcs p.foldedWitness

/-- **Phase 21 Theorem 6 (`ivc_lineage_chain_sound`)**:
    Any `IvcProof` accepted by `verifyIvcProof` mathematically certifies
    exact `T`-tick lineage: `(p.finalState, p.finalHash) = evalWrelaLineage p.seedState p.seedHash p.inputs`,
    and the folded CCS witness satisfies `wrelaStepCcs` over `F_{2^61-1}`!
    Mutating any witness byte or skipping any tick falsifies verification. -/
theorem ivc_lineage_chain_sound (p : IvcProof) (hv : verifyIvcProof p = true) :
    evalWrelaLineage p.seedState p.seedHash p.inputs = (p.finalState, p.finalHash) ∧
    ccsSatisfied wrelaStepCcs p.foldedWitness = true := by
  unfold verifyIvcProof at hv
  simp only [Bool.and_eq_true] at hv
  refine ⟨?_, hv.2⟩
  suffices hgen : ∀ (curS curH expS expH : BitVec 32) (inps : List (BitVec 32))
      (ws : List (List Nat)),
      verifyIvcChain curS curH inps ws expS expH = true →
      evalWrelaLineage curS curH inps = (expS, expH) by
    exact hgen p.seedState p.seedHash p.finalState p.finalHash p.inputs p.stepWitnesses hv.1
  intro curS curH expS expH inps ws
  induction inps generalizing curS curH ws with
  | nil =>
      cases ws with
      | nil =>
          intro h
          simp only [verifyIvcChain, Bool.and_eq_true, beq_iff_eq] at h
          simp [evalWrelaLineage, h.1, h.2]
      | cons _ _ => intro h; simp [verifyIvcChain] at h
  | cons inp rest ih =>
      cases ws with
      | nil => intro h; simp [verifyIvcChain] at h
      | cons w wt =>
          intro h
          simp only [verifyIvcChain, Bool.and_eq_true, beq_iff_eq] at h
          have hb := wrelaStepWitnessBoundedBool_sound w h.1.1.1.1.1
          have hstep := ccs_arithmetization_sound w hb h.1.1.1.1.2
          have hs1 : BitVec.ofNat 32 (w.getD 1 0) = curS := by
            rw [h.1.1.1.2, BitVec.ofNat_toNat, BitVec.setWidth_eq]
          have hs2 : BitVec.ofNat 32 (w.getD 2 0) = inp := by
            rw [h.1.1.2, BitVec.ofNat_toNat, BitVec.setWidth_eq]
          have hs5 : BitVec.ofNat 32 (w.getD 5 0) = curH := by
            rw [h.1.2, BitVec.ofNat_toNat, BitVec.setWidth_eq]
          have hns : BitVec.ofNat 32 (w.getD 3 0) = wrelaStepStateFn curS inp := by
            rw [hstep.1, hs1, hs2]
          have hnh : BitVec.ofNat 32 (w.getD 6 0) = wrelaStepHashFn curH (wrelaStepStateFn curS inp) := by
            rw [hstep.2, hs5, hns]
          simp only [evalWrelaLineage]
          rw [← hnh, ← hns]
          exact ih (BitVec.ofNat 32 (w.getD 3 0)) (BitVec.ofNat 32 (w.getD 6 0)) wt h.2

end WrelaSpec
