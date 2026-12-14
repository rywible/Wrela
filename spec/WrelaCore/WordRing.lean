/-
  WrelaCore.WordRing — Unified Integer, BitVec, Fixed-Point, Byte-Order,
  List-Index, and Fold-Sum Algebra (Phase 33).

  Centralizes all low-level `BitVec 32` / `BitVec 64` ring rearrangements,
  `encodeLE`/`decodeLE` round-trip and indexing lemmas, `List.getD`/`List.set`
  lemmas, `foldl` sum commutativity, `dotBv32`/`vecAddBv32`/`vecSubBv32`,
  and `ArithMode` (`wrap`, `sat`, `fix`) once for every downstream library.

  ZERO forbidden TCB tokens (`sorry`, `admit`, `axiom`, `constant`,
  `native_decide`, `Float`, `Float32`, `FloatArray`, `unsafe`, `partial`,
  `opaque`, `extern`, `implemented_by`).
-/
namespace WrelaCore

/-! ## 1. ByteArray / List UInt8 Conversions -/

/-- Construct a `ByteArray` from a list of bytes. -/
def ofBytesList (l : List UInt8) : ByteArray := ⟨l.toArray⟩

/-- Extract the underlying byte list of a `ByteArray`. -/
def byteList (b : ByteArray) : List UInt8 := b.data.toList

@[simp] theorem byteList_ofBytesList (l : List UInt8) :
    byteList (ofBytesList l) = l := rfl

@[simp] theorem ofBytesList_byteList (b : ByteArray) :
    ofBytesList (byteList b) = b := by
  cases b with
  | mk arr =>
      cases arr with
      | mk l => rfl

theorem byteList_length (b : ByteArray) :
    (byteList b).length = b.size := by
  cases b with
  | mk arr =>
      cases arr with
      | mk l => rfl

@[simp] theorem size_ofBytesList (l : List UInt8) :
    (ofBytesList l).size = l.length := rfl

@[simp] theorem byteList_empty : byteList ByteArray.empty = [] := rfl

theorem byteList_append (a b : ByteArray) :
    byteList (a ++ b) = byteList a ++ byteList b := by
  cases a with
  | mk arrA =>
      cases arrA with
      | mk lA =>
          cases b with
          | mk arrB =>
              cases arrB with
              | mk lB =>
                  simp [byteList]

theorem byteList_extract (a : ByteArray) (s e : Nat) :
    byteList (a.extract s e) = ((byteList a).drop s).take (e - s) := by
  cases a with
  | mk arr =>
      cases arr with
      | mk l =>
          simp [byteList, ByteArray.extract, ByteArray.copySlice]

theorem byteArray_eq_of_byteList_eq {a b : ByteArray} (h : byteList a = byteList b) :
    a = b := by
  have h1 := congrArg ofBytesList h
  simpa [ofBytesList_byteList] using h1

/-! ## 2. Canonical Little-Endian Integer Encoding (`encodeLE` / `decodeLE`) -/

/-- Little-endian byte encoding of the low `n` bytes of `v` as `List Nat`. -/
def encodeLE : Nat → Nat → List Nat
  | 0, _ => []
  | n + 1, v => (v % 256) :: encodeLE n (v / 256)

/-- Little-endian byte decoding from `List Nat`. -/
def decodeLE : List Nat → Nat
  | [] => 0
  | b :: bs => b + 256 * decodeLE bs

@[simp] theorem encodeLE_length (n v : Nat) : (encodeLE n v).length = n := by
  induction n generalizing v with
  | zero => rfl
  | succ k ih => simp [encodeLE, ih]

theorem encodeLE_mem_lt (n v x : Nat) (h : x ∈ encodeLE n v) : x < 256 := by
  induction n generalizing v with
  | zero => simp [encodeLE] at h
  | succ k ih =>
      simp only [encodeLE, List.mem_cons] at h
      rcases h with rfl | h
      · exact Nat.mod_lt _ (by decide)
      · exact ih _ h

theorem decodeLE_encodeLE (n v : Nat) :
    decodeLE (encodeLE n v) = v % 256 ^ n := by
  induction n generalizing v with
  | zero =>
      show (0 : Nat) = v % 1
      rw [Nat.mod_one]
  | succ k ih =>
      simp only [encodeLE, decodeLE, ih]
      have h1 : (256 : Nat) ^ (k + 1) = 256 * 256 ^ k := by
        rw [Nat.pow_succ]; exact Nat.mul_comm _ _
      rw [h1]
      have hm : 0 < 256 ^ k := Nat.pow_pos (by decide)
      have hv : v % 256 + 256 * (v / 256) = v := Nat.mod_add_div v 256
      have hb : v / 256 % 256 ^ k + 256 ^ k * (v / 256 / 256 ^ k) = v / 256 :=
        Nat.mod_add_div _ _
      have h2 : 256 * (v / 256 % 256 ^ k) + (256 * 256 ^ k) * (v / 256 / 256 ^ k)
          = 256 * (v / 256) := by
        have h3 := congrArg (fun t => 256 * t) hb
        rw [Nat.mul_add, ← Nat.mul_assoc] at h3
        exact h3
      have hdecomp : v = (v % 256 + 256 * (v / 256 % 256 ^ k))
          + (256 * 256 ^ k) * (v / 256 / 256 ^ k) := by omega
      have hlt : v % 256 + 256 * (v / 256 % 256 ^ k) < 256 * 256 ^ k := by
        have ha : v % 256 < 256 := Nat.mod_lt _ (by decide)
        have hr : v / 256 % 256 ^ k < 256 ^ k := Nat.mod_lt _ hm
        omega
      have hmod := congrArg (fun t => t % (256 * 256 ^ k)) hdecomp
      rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hlt] at hmod
      exact hmod.symm

theorem encodeLE_decodeLE_bytes : ∀ (bs : List UInt8),
    (encodeLE bs.length (decodeLE (bs.map UInt8.toNat))).map UInt8.ofNat = bs
  | [] => rfl
  | b :: bs => by
      simp only [List.length_cons, List.map_cons, decodeLE, encodeLE]
      have hb : b.toNat < 256 := b.toFin.isLt
      have hmod : (b.toNat + 256 * decodeLE (bs.map UInt8.toNat)) % 256 = b.toNat := by
        omega
      have hdiv : (b.toNat + 256 * decodeLE (bs.map UInt8.toNat)) / 256 =
          decodeLE (bs.map UInt8.toNat) := by
        omega
      have hof : UInt8.ofNat b.toNat = b := UInt8.ofNat_toNat
      rw [hmod, hdiv, hof, encodeLE_decodeLE_bytes bs]

theorem encodeLE_getD_eq : ∀ (n v i : Nat), i < n →
    (encodeLE n v).getD i 0 = (v / 2 ^ (8 * i)) % 256
  | 0, _, _, h => by omega
  | n + 1, v, 0, _ => by simp [encodeLE]
  | n + 1, v, i + 1, h => by
      simp only [encodeLE, List.getD_cons_succ]
      rw [encodeLE_getD_eq n (v / 256) i (by omega)]
      have hpow : 2 ^ (8 * (i + 1)) = 256 * 2 ^ (8 * i) := by
        have : 8 * (i + 1) = 8 + 8 * i := by omega
        rw [this, Nat.pow_add]
      rw [hpow, Nat.div_div_eq_div_mul]

/-- Little-endian encode of a `Nat` value into exactly `w` `UInt8` bytes. -/
def encodeLEBytes : Nat → Nat → List UInt8
  | 0, _ => []
  | w + 1, v => UInt8.ofNat (v % 256) :: encodeLEBytes w (v / 256)

/-- Little-endian decode of a `List UInt8` into a `Nat`. -/
def decodeLEBytes : List UInt8 → Nat
  | [] => 0
  | b :: rest => b.toNat + 256 * decodeLEBytes rest

theorem encodeLEBytes_eq_encodeLE_map (w v : Nat) :
    encodeLEBytes w v = (encodeLE w v).map UInt8.ofNat := by
  induction w generalizing v with
  | zero => rfl
  | succ k ih => simp [encodeLEBytes, encodeLE, ih]

theorem decodeLEBytes_eq_decodeLE_map (bs : List UInt8) :
    decodeLEBytes bs = decodeLE (bs.map UInt8.toNat) := by
  induction bs with
  | nil => rfl
  | cons b rest ih => simp [decodeLEBytes, decodeLE, ih]

@[simp] theorem encodeLEBytes_length (w v : Nat) : (encodeLEBytes w v).length = w := by
  rw [encodeLEBytes_eq_encodeLE_map, List.length_map, encodeLE_length]

theorem decodeLEBytes_encodeLEBytes (w v : Nat) :
    decodeLEBytes (encodeLEBytes w v) = v % (256 ^ w) := by
  rw [decodeLEBytes_eq_decodeLE_map, encodeLEBytes_eq_encodeLE_map, List.map_map]
  have hmap : List.map (UInt8.toNat ∘ UInt8.ofNat) (encodeLE w v) = encodeLE w v := by
    have hcongr : List.map (UInt8.toNat ∘ UInt8.ofNat) (encodeLE w v) = List.map id (encodeLE w v) := by
      apply List.map_congr_left
      intro b hb
      simp only [Function.comp_apply, id_eq]
      exact UInt8.toNat_ofNat.trans (Nat.mod_eq_of_lt (encodeLE_mem_lt w v b hb))
    rw [hcongr, List.map_id]
  rw [hmap, decodeLE_encodeLE]

theorem encodeLEBytes_decodeLEBytes (bs : List UInt8) :
    encodeLEBytes bs.length (decodeLEBytes bs) = bs := by
  rw [encodeLEBytes_eq_encodeLE_map, decodeLEBytes_eq_decodeLE_map]
  exact encodeLE_decodeLE_bytes bs

/-! ## 3. Unified Arithmetic Modes (`ArithMode`) -/

/-- Unified integer and fixed-point arithmetic discipline across `.Wrela 2.0`. -/
inductive ArithMode where
  | wrap (bits : Nat)
  | sat (bits : Nat) (signed : Bool)
  | fix (bits frac : Nat)
  deriving DecidableEq, Repr, Inhabited

namespace ArithMode

def bits : ArithMode → Nat
  | .wrap w => w
  | .sat w _ => w
  | .fix w _ => w

def isSigned : ArithMode → Bool
  | .wrap _ => true
  | .sat _ s => s
  | .fix _ _ => true

def fracBits : ArithMode → Nat
  | .fix _ f => f
  | _ => 0

/-- Clamp an exact integer into signed/unsigned `w`-bit range and pack to `BitVec w`. -/
def clampTo (w : Nat) (signed : Bool) (x : Int) : BitVec w :=
  if w = 0 then 0
  else if signed then
    BitVec.ofInt w (max (-(2 ^ (w - 1) : Int)) (min (2 ^ (w - 1) - 1 : Int) x))
  else
    BitVec.ofInt w (max 0 (min (2 ^ w - 1 : Int) x))

/-- Interpret a `BitVec w` as signed or unsigned `Int`. -/
def toInt {w : Nat} (signed : Bool) (a : BitVec w) : Int :=
  if signed then a.toInt else (a.toNat : Int)

/-- Evaluate addition under `mode`. -/
def evalAdd (mode : ArithMode) (a b : BitVec mode.bits) : BitVec mode.bits :=
  match mode with
  | .wrap _ => a + b
  | .sat w s => clampTo w s (toInt s a + toInt s b)
  | .fix w _ => clampTo w true (a.toInt + b.toInt)

/-- Evaluate subtraction under `mode`. -/
def evalSub (mode : ArithMode) (a b : BitVec mode.bits) : BitVec mode.bits :=
  match mode with
  | .wrap _ => a - b
  | .sat w s => clampTo w s (toInt s a - toInt s b)
  | .fix w _ => clampTo w true (a.toInt - b.toInt)

/-- Evaluate multiplication under `mode` (with floor-shift `2^frac` for `fix`). -/
def evalMul (mode : ArithMode) (a b : BitVec mode.bits) : BitVec mode.bits :=
  match mode with
  | .wrap _ => a * b
  | .sat w s => clampTo w s (toInt s a * toInt s b)
  | .fix w f => clampTo w true ((a.toInt * b.toInt) / (2 ^ f : Int))

theorem evalAdd_comm (mode : ArithMode) (a b : BitVec mode.bits) :
    mode.evalAdd a b = mode.evalAdd b a := by
  cases mode with
  | wrap w => exact BitVec.add_comm a b
  | sat w s => simp only [evalAdd]; rw [Int.add_comm]
  | fix w f => simp only [evalAdd]; rw [Int.add_comm]

theorem evalMul_comm (mode : ArithMode) (a b : BitVec mode.bits) :
    mode.evalMul a b = mode.evalMul b a := by
  cases mode with
  | wrap w => exact BitVec.mul_comm a b
  | sat w s => simp only [evalMul]; rw [Int.mul_comm]
  | fix w f => simp only [evalMul]; rw [Int.mul_comm]

theorem wrap_add_assoc (w : Nat) (a b c : BitVec w) :
    (ArithMode.wrap w).evalAdd ((ArithMode.wrap w).evalAdd a b) c =
    (ArithMode.wrap w).evalAdd a ((ArithMode.wrap w).evalAdd b c) :=
  BitVec.add_assoc a b c

theorem wrap_add_sub_cancel (w : Nat) (a b : BitVec w) :
    (ArithMode.wrap w).evalSub ((ArithMode.wrap w).evalAdd a b) b = a := by
  change a + b - b = a
  rw [BitVec.sub_eq_add_neg, BitVec.add_assoc, ← BitVec.sub_eq_add_neg, BitVec.sub_self, BitVec.add_zero]

end ArithMode

/-! ## 4. Centralized `BitVec 32` & `BitVec 64` Ring Rearrangements & Sign Lemmas -/

@[simp] theorem bv32_add_zero (a : BitVec 32) : a + 0 = a := BitVec.add_zero a
@[simp] theorem bv32_zero_add (a : BitVec 32) : 0 + a = a := BitVec.zero_add a
@[simp] theorem bv32_add_sub_cancel (a b : BitVec 32) : (a + b) - b = a := by bv_omega
@[simp] theorem bv32_sub_add_cancel (a b : BitVec 32) : (a - b) + b = a := by bv_omega

theorem bv32_add_cancel_left (a b : BitVec 32) : a + b - a = b := by
  rw [BitVec.add_comm a b, bv32_add_sub_cancel]

theorem bv32_mul_add_dist (c a b : BitVec 32) : c * (a + b) = c * a + c * b :=
  BitVec.mul_add

theorem bv32_add_mul_dist (a b c : BitVec 32) : (a + b) * c = a * c + b * c :=
  BitVec.add_mul

theorem bv32_mul_sub_dist (c a b : BitVec 32) : c * (a - b) = c * a - c * b := by
  have h1 : c * (a - b) + c * b = c * ((a - b) + b) := (@BitVec.mul_add 32 c (a - b) b).symm
  rw [bv32_sub_add_cancel] at h1
  have h2 := congrArg (fun z => z - c * b) h1
  simpa [bv32_add_sub_cancel] using h2

theorem bv32_ring_add_left (x y z : BitVec 32) : x + (y + z) = (x + y) + z :=
  (BitVec.add_assoc x y z).symm

theorem bv32_add_mid (a b c : BitVec 32) : (a + b) + c = (a + c) + b := by
  rw [BitVec.add_assoc, BitVec.add_comm b c, ← BitVec.add_assoc]

theorem bv32_add_comm_r (a b c : BitVec 32) : a + (b + c) = (a + c) + b := by
  rw [BitVec.add_comm b c, ← BitVec.add_assoc]

theorem bv32_ring_rearr (a b c d : BitVec 32) :
    (a + b) + (c + d) = (a + c) + (b + d) := by
  rw [BitVec.add_assoc, ← BitVec.add_assoc b c d, BitVec.add_comm b c,
      BitVec.add_assoc c b d, ← BitVec.add_assoc]

theorem bv32_sub_eq_add_neg (a b : BitVec 32) : a - b = a + (0 - b) := by bv_omega

theorem bv32_add_sub_pair (a b _ : BitVec 32) : a + (0 - b) = a - b :=
  (bv32_sub_eq_add_neg a b).symm

theorem bv32_sub_add_pair (a b c d : BitVec 32) :
    (a + b) - (c + d) = (a - c) + (b - d) := by
  have h : (a - c) + (b - d) + (c + d) = a + b := by
    rw [bv32_ring_rearr, bv32_sub_add_cancel, bv32_sub_add_cancel]
  have h2 := congrArg (fun z => z - (c + d)) h
  simpa [bv32_add_sub_cancel] using h2.symm

theorem bv32_flux_adj (a b c d : BitVec 32) :
    (a - b + c) + d = a + (d + (c - b)) := by
  rw [BitVec.sub_eq_add_neg a b, BitVec.sub_eq_add_neg c b]
  rw [BitVec.add_assoc a (-b) c, BitVec.add_comm (-b) c,
      BitVec.add_assoc a (c + -b) d, BitVec.add_comm (c + -b) d]

-- `BitVec 64` mirror lemmas
@[simp] theorem bv64_add_zero (a : BitVec 64) : a + 0 = a := BitVec.add_zero a
@[simp] theorem bv64_zero_add (a : BitVec 64) : 0 + a = a := BitVec.zero_add a
@[simp] theorem bv64_add_sub_cancel (a b : BitVec 64) : (a + b) - b = a := by bv_omega
@[simp] theorem bv64_sub_add_cancel (a b : BitVec 64) : (a - b) + b = a := by bv_omega

theorem bv64_add_mid (a b c : BitVec 64) : (a + b) + c = (a + c) + b := by
  rw [BitVec.add_assoc, BitVec.add_comm b c, ← BitVec.add_assoc]

theorem bv64_ring_rearr (a b c d : BitVec 64) :
    (a + b) + (c + d) = (a + c) + (b + d) := by
  rw [BitVec.add_assoc, ← BitVec.add_assoc b c d, BitVec.add_comm b c,
      BitVec.add_assoc c b d, ← BitVec.add_assoc]

theorem bv64_mul_sub_dist (c a b : BitVec 64) : c * (a - b) = c * a - c * b := by
  have h1 : c * (a - b) + c * b = c * ((a - b) + b) := (@BitVec.mul_add 64 c (a - b) b).symm
  rw [bv64_sub_add_cancel] at h1
  have h2 := congrArg (fun z => z - c * b) h1
  simpa [bv64_add_sub_cancel] using h2

-- `sshiftRight` sign preservation lemmas for `BitVec 32` and `BitVec 64`
theorem bv32_sshiftRight_msb (x : BitVec 32) (n : Nat) :
    (x.sshiftRight n).msb = x.msb := by
  simp [BitVec.msb_sshiftRight]

theorem bv64_sshiftRight_msb (x : BitVec 64) (n : Nat) :
    (x.sshiftRight n).msb = x.msb := by
  simp [BitVec.msb_sshiftRight]

theorem bv32_sshiftRight_nonneg (x : BitVec 32) (n : Nat) (h : 0 ≤ x.toInt) :
    0 ≤ (x.sshiftRight n).toInt := by
  have h1 : x.msb = false := by
    rw [BitVec.toInt_eq_toNat_cond] at h
    exact BitVec.msb_eq_false_iff_two_mul_lt.mpr (by omega)
  have h2 : (x.sshiftRight n).msb = false := by rw [bv32_sshiftRight_msb, h1]
  have hlt2 : 2 * (x.sshiftRight n).toNat < 2 ^ 32 :=
    BitVec.msb_eq_false_iff_two_mul_lt.mp h2
  rw [BitVec.toInt_eq_toNat_cond]; omega

theorem bv32_sshiftRight_neg (x : BitVec 32) (n : Nat) (h : x.toInt < 0) :
    (x.sshiftRight n).toInt < 0 := by
  have h1 : x.msb = true := by
    rw [BitVec.toInt_eq_toNat_cond] at h
    exact BitVec.msb_eq_true_iff_two_mul_ge.mpr (by omega)
  have h2 : (x.sshiftRight n).msb = true := by rw [bv32_sshiftRight_msb, h1]
  have hge2 : 2 ^ 32 ≤ 2 * (x.sshiftRight n).toNat :=
    BitVec.msb_eq_true_iff_two_mul_ge.mp h2
  rw [BitVec.toInt_eq_toNat_cond]; omega

theorem bv64_sshiftRight_nonneg (x : BitVec 64) (n : Nat) (h : 0 ≤ x.toInt) :
    0 ≤ (x.sshiftRight n).toInt := by
  have h1 : x.msb = false := by
    rw [BitVec.toInt_eq_toNat_cond] at h
    exact BitVec.msb_eq_false_iff_two_mul_lt.mpr (by omega)
  have h2 : (x.sshiftRight n).msb = false := by rw [bv64_sshiftRight_msb, h1]
  have hlt2 : 2 * (x.sshiftRight n).toNat < 2 ^ 64 :=
    BitVec.msb_eq_false_iff_two_mul_lt.mp h2
  rw [BitVec.toInt_eq_toNat_cond]; omega

/-! ## 5. Centralized `List.getD` / `List.set` / `List.foldl` Algebra -/

theorem list_getD_eq_getElem_of_lt {α : Type} (xs : List α) (j : Nat) (d : α)
    (hj : j < xs.length) : xs.getD j d = xs[j] := by
  induction xs generalizing j with
  | nil => simp at hj
  | cons x xs ih =>
      cases j with
      | zero => rfl
      | succ j' =>
          simp only [List.length_cons] at hj
          exact ih j' (by omega)

@[simp] theorem list_getD_set_self {α : Type} (xs : List α) (i : Nat) (v d : α)
    (hi : i < xs.length) : (xs.set i v).getD i d = v := by
  induction xs generalizing i with
  | nil => simp at hi
  | cons x rest ih =>
      cases i with
      | zero => rfl
      | succ k =>
          simp only [List.set_cons_succ, List.getD_cons_succ]
          exact ih k (by simp at hi; omega)

theorem list_getD_set_ne {α : Type} (xs : List α) (i j : Nat) (v d : α)
    (hne : i ≠ j) : (xs.set i v).getD j d = xs.getD j d := by
  induction xs generalizing i j with
  | nil => rfl
  | cons x rest ih =>
      cases i with
      | zero =>
          cases j with
          | zero => exact absurd rfl hne
          | succ k => rfl
      | succ k =>
          cases j with
          | zero => rfl
          | succ m =>
              simp only [List.set_cons_succ, List.getD_cons_succ]
              exact ih k m (by omega)

@[simp] theorem list_set_set_self {α : Type} (xs : List α) (i : Nat) (v1 v2 : α) :
    (xs.set i v1).set i v2 = xs.set i v2 := by
  induction xs generalizing i with
  | nil => rfl
  | cons x rest ih =>
      cases i with
      | zero => rfl
      | succ k => simp only [List.set_cons_succ, ih]

theorem list_set_getD_self {α : Type} (xs : List α) (i : Nat) (d : α)
    (hi : i < xs.length) : xs.set i (xs.getD i d) = xs := by
  induction xs generalizing i with
  | nil => simp at hi
  | cons x rest ih =>
      cases i with
      | zero => rfl
      | succ k =>
          simp only [List.getD_cons_succ, List.set_cons_succ]
          rw [ih k (by simp at hi; omega)]

theorem list_getD_append_left {α : Type} (a b : List α) (i : Nat) (d : α) (hi : i < a.length) :
    (a ++ b).getD i d = a.getD i d := by
  simp [List.getD_eq_getElem?_getD, List.getElem?_append_left hi]

theorem list_getD_append_right {α : Type} (a b : List α) (i : Nat) (d : α) (hi : a.length ≤ i) :
    (a ++ b).getD i d = b.getD (i - a.length) d := by
  simp [List.getD_eq_getElem?_getD, List.getElem?_append_right hi]

def listSetAt {α : Type} : List α → Nat → α → List α
  | [], _, _ => []
  | _ :: tl, 0, v => v :: tl
  | hd :: tl, k + 1, v => hd :: listSetAt tl k v

@[simp] theorem listSetAt_length {α : Type} (xs : List α) (k : Nat) (v : α) :
    (listSetAt xs k v).length = xs.length := by
  induction xs generalizing k with
  | nil => rfl
  | cons _ tl ih => cases k with | zero => rfl | succ k' => simp [listSetAt, ih]

theorem listSetAt_getD {α : Type} (xs : List α) (k j : Nat) (v d : α) (hk : k < xs.length) :
    (listSetAt xs k v).getD j d = if j = k then v else xs.getD j d := by
  induction xs generalizing k j with
  | nil => simp at hk
  | cons hd tl ih =>
      cases k with
      | zero =>
          cases j with
          | zero => simp [listSetAt]
          | succ j' => simp [listSetAt]
      | succ k' =>
          cases j with
          | zero => simp [listSetAt]
          | succ j' =>
              simp only [listSetAt, List.getD_cons_succ, Nat.succ.injEq]
              exact ih k' j' (by simp at hk; omega)

def listMaxNat (xs : List Nat) : Nat :=
  xs.foldl max 0

theorem listMaxNat_ge (xs : List Nat) (k : Nat) : xs.getD k 0 ≤ listMaxNat xs := by
  have hfold : ∀ (ys : List Nat) (acc : Nat), acc ≤ ys.foldl max acc := by
    intro ys; induction ys with
    | nil => intro acc; exact Nat.le_refl _
    | cons y tl ih =>
        intro acc; simp only [List.foldl_cons]
        exact Nat.le_trans (Nat.le_max_left _ _) (ih _)
  have hmem : ∀ (ys : List Nat) (acc : Nat) (x : Nat), x ∈ ys → x ≤ ys.foldl max acc := by
    intro ys; induction ys with
    | nil => intro _ _ hx; simp at hx
    | cons y tl ih =>
        intro acc x hx; simp only [List.mem_cons] at hx; simp only [List.foldl_cons]
        rcases hx with rfl | htl
        · exact Nat.le_trans (Nat.le_max_right _ _) (hfold tl _)
        · exact ih _ x htl
  by_cases hk : k < xs.length
  · rw [list_getD_eq_getElem_of_lt xs k 0 hk]
    exact hmem xs 0 xs[k] (List.getElem_mem hk)
  · have hnone : xs[k]? = none := List.getElem?_eq_none (by omega)
    have : xs.getD k 0 = 0 := by rw [List.getD_eq_getElem?_getD, hnone]; rfl
    rw [this]; exact Nat.zero_le _

theorem foldl_add_acc (xs : List Int) (acc : Int) :
    xs.foldl (· + ·) acc = acc + xs.foldl (· + ·) 0 := by
  induction xs generalizing acc with
  | nil => simp
  | cons y ys ih =>
      simp only [List.foldl_cons, Int.zero_add]
      rw [ih (acc + y), ih y]; omega

theorem foldl_add_snoc (xs : List Int) (v : Int) :
    (xs ++ [v]).foldl (· + ·) 0 = xs.foldl (· + ·) 0 + v := by
  rw [List.foldl_append]; rfl

theorem foldl_add_zip_range (k : Nat) (g1 g2 : Nat → Int) :
    ((List.range k).map (fun j => g1 j + g2 j)).foldl (· + ·) 0 =
    ((List.range k).map g1).foldl (· + ·) 0 + ((List.range k).map g2).foldl (· + ·) 0 := by
  induction k with
  | zero => simp
  | succ k' ih =>
      rw [List.range_succ, List.map_append, List.map_append, List.map_append,
        List.map_singleton, List.map_singleton, List.map_singleton,
        foldl_add_snoc, foldl_add_snoc, foldl_add_snoc, ih]
      omega

theorem foldl_mul_left_range (k : Nat) (u : Int) (g : Nat → Int) :
    u * ((List.range k).map g).foldl (· + ·) 0 =
    ((List.range k).map (fun j => u * g j)).foldl (· + ·) 0 := by
  induction k with
  | zero => simp
  | succ k' ih =>
      rw [List.range_succ, List.map_append, List.map_singleton, foldl_add_snoc, Int.mul_add, ih,
        List.map_append, List.map_singleton, foldl_add_snoc]

theorem foldl_mul_right_range (k : Nat) (u : Int) (g : Nat → Int) :
    ((List.range k).map g).foldl (· + ·) 0 * u =
    ((List.range k).map (fun j => g j * u)).foldl (· + ·) 0 := by
  induction k with
  | zero => simp
  | succ k' ih =>
      rw [List.range_succ, List.map_append, List.map_singleton, foldl_add_snoc, Int.add_mul, ih,
        List.map_append, List.map_singleton, foldl_add_snoc]

theorem foldl_add_comm_range (m n : Nat) (f : Nat → Nat → Int) :
    ((List.range m).map (fun i => ((List.range n).map (fun j => f i j)).foldl (· + ·) 0)).foldl (· + ·) 0 =
    ((List.range n).map (fun j => ((List.range m).map (fun i => f i j)).foldl (· + ·) 0)).foldl (· + ·) 0 := by
  induction m with
  | zero =>
      simp only [List.range_zero, List.map_nil, List.foldl_nil]
      symm
      induction n with
      | zero => rfl
      | succ n' ihn =>
          rw [List.range_succ, List.map_append, List.map_singleton, foldl_add_snoc, ihn]; omega
  | succ m' ihm =>
      have hlhs :
          ((List.range (m' + 1)).map (fun i => ((List.range n).map (fun j => f i j)).foldl (· + ·) 0)).foldl (· + ·) 0 =
          ((List.range m').map (fun i => ((List.range n).map (fun j => f i j)).foldl (· + ·) 0)).foldl (· + ·) 0 +
          ((List.range n).map (fun j => f m' j)).foldl (· + ·) 0 := by
        rw [List.range_succ, List.map_append, List.map_singleton, foldl_add_snoc]
      have hrhs : ∀ j,
          ((List.range (m' + 1)).map (fun i => f i j)).foldl (· + ·) 0 =
          ((List.range m').map (fun i => f i j)).foldl (· + ·) 0 + f m' j := by
        intro j
        rw [List.range_succ, List.map_append, List.map_singleton, foldl_add_snoc]
      rw [hlhs, ihm]
      have hmap : (List.range n).map (fun j => ((List.range (m' + 1)).map (fun i => f i j)).foldl (· + ·) 0) =
          (List.range n).map (fun j => ((List.range m').map (fun i => f i j)).foldl (· + ·) 0 + f m' j) := by
        apply List.map_congr_left; intro j _; exact hrhs j
      rw [hmap, foldl_add_zip_range]

/-! ## 6. Exact `BitVec 32` Vector Algebra (`dotBv32`, `vecAddBv32`, `vecSubBv32`) -/

/-- Exact mod-`2^32` inner product of two `List (BitVec 32)` vectors. -/
def dotBv32 : List (BitVec 32) → List (BitVec 32) → BitVec 32
  | [], _ => 0
  | _, [] => 0
  | a :: as, b :: bs => a * b + dotBv32 as bs

/-- Componentwise mod-`2^32` vector addition. -/
def vecAddBv32 : List (BitVec 32) → List (BitVec 32) → List (BitVec 32)
  | [], _ => []
  | _, [] => []
  | a :: as, b :: bs => (a + b) :: vecAddBv32 as bs

/-- Componentwise mod-`2^32` vector subtraction. -/
def vecSubBv32 : List (BitVec 32) → List (BitVec 32) → List (BitVec 32)
  | [], _ => []
  | _, [] => []
  | a :: as, b :: bs => (a - b) :: vecSubBv32 as bs

theorem dotBv32_set_right (ys xs : List (BitVec 32)) (i : Nat) (delta : BitVec 32)
    (hlen : ys.length = xs.length) (hi : i < xs.length) :
    dotBv32 ys (xs.set i (xs.getD i 0 + delta)) = dotBv32 ys xs + ys.getD i 0 * delta := by
  induction ys generalizing xs i with
  | nil => cases xs <;> simp at hlen hi
  | cons y yr ih =>
      cases xs with
      | nil => simp at hlen
      | cons x xr =>
          simp only [List.length_cons, Nat.add_right_cancel_iff] at hlen
          cases i with
          | zero =>
              simp only [List.getD_cons_zero, List.set_cons_zero, dotBv32]
              rw [BitVec.mul_add]
              exact bv32_add_mid _ _ _
          | succ k =>
              simp only [List.getD_cons_succ, List.set_cons_succ, dotBv32]
              rw [ih xr k hlen (by simp at hi; omega)]
              exact bv32_ring_add_left _ _ _

theorem dotBv32_set_right_sub (ys xs : List (BitVec 32)) (i : Nat) (delta : BitVec 32)
    (hlen : ys.length = xs.length) (hi : i < xs.length) :
    dotBv32 ys (xs.set i (xs.getD i 0 - delta)) = dotBv32 ys xs - ys.getD i 0 * delta := by
  rw [bv32_sub_eq_add_neg (xs.getD i 0) delta, dotBv32_set_right ys xs i (0 - delta) hlen hi]
  rw [bv32_mul_sub_dist]
  have hz : ys.getD i 0 * (0 : BitVec 32) = 0 := BitVec.mul_zero
  rw [hz]; exact bv32_add_sub_pair _ _ 0

theorem dotBv32_set_left (ys xs : List (BitVec 32)) (i : Nat) (delta : BitVec 32)
    (hlen : ys.length = xs.length) (hi : i < ys.length) :
    dotBv32 (ys.set i (ys.getD i 0 + delta)) xs = dotBv32 ys xs + delta * xs.getD i 0 := by
  induction ys generalizing xs i with
  | nil => simp at hi
  | cons y yr ih =>
      cases xs with
      | nil => simp at hlen
      | cons x xr =>
          simp only [List.length_cons, Nat.add_right_cancel_iff] at hlen
          cases i with
          | zero =>
              simp only [List.getD_cons_zero, List.set_cons_zero, dotBv32]
              rw [BitVec.add_mul]
              exact bv32_add_mid _ _ _
          | succ k =>
              simp only [List.getD_cons_succ, List.set_cons_succ, dotBv32]
              rw [ih xr k hlen (by simp at hi; omega)]
              exact bv32_ring_add_left _ _ _

theorem dotBv32_zero_left (n : Nat) (v : List (BitVec 32)) :
    dotBv32 (List.replicate n 0) v = 0 := by
  induction n generalizing v with
  | zero => rfl
  | succ k ih =>
      cases v with
      | nil => rfl
      | cons x xs =>
          simp only [List.replicate_succ, dotBv32]
          have hzm : (0 : BitVec 32) * x = 0 := @BitVec.zero_mul 32 x
          rw [hzm, bv32_zero_add]
          exact ih xs

theorem vecAddBv32_length (a b : List (BitVec 32)) (h : a.length = b.length) :
    (vecAddBv32 a b).length = a.length := by
  induction a generalizing b with
  | nil => cases b <;> rfl
  | cons x xs ih =>
      cases b with
      | nil => simp at h
      | cons y ys =>
          simp only [vecAddBv32, List.length_cons]
          exact congrArg Nat.succ (ih ys (by simp at h; omega))

theorem vecSubBv32_length (a b : List (BitVec 32)) (h : a.length = b.length) :
    (vecSubBv32 a b).length = a.length := by
  induction a generalizing b with
  | nil => cases b <;> rfl
  | cons x xs ih =>
      cases b with
      | nil => simp at h
      | cons y ys =>
          simp only [vecSubBv32, List.length_cons]
          exact congrArg Nat.succ (ih ys (by simp at h; omega))

theorem vecAddBv32_getD (a b : List (BitVec 32)) (h : a.length = b.length) (i : Nat)
    (hi : i < a.length) :
    (vecAddBv32 a b).getD i 0 = a.getD i 0 + b.getD i 0 := by
  induction a generalizing b i with
  | nil => simp at hi
  | cons x xs ih =>
      cases b with
      | nil => simp at h
      | cons y ys =>
          cases i with
          | zero => rfl
          | succ k =>
              simp only [vecAddBv32, List.getD_cons_succ]
              exact ih ys (by simp at h; omega) k (by simp at hi; omega)

theorem vecAddBv32_set (a b : List (BitVec 32)) (h : a.length = b.length)
    (i : Nat) (va vb : BitVec 32) :
    vecAddBv32 (a.set i va) (b.set i vb) = (vecAddBv32 a b).set i (va + vb) := by
  induction a generalizing b i with
  | nil => cases b <;> rfl
  | cons x xs ih =>
      cases b with
      | nil => simp at h
      | cons y ys =>
          cases i with
          | zero => rfl
          | succ k =>
              simp only [List.set_cons_succ, vecAddBv32]
              exact congrArg (fun tl => (x + y) :: tl) (ih ys (by simp at h; omega) k)

theorem vecSubBv32_vecAddBv32_cancel (a b : List (BitVec 32)) (h : a.length = b.length) :
    vecSubBv32 (vecAddBv32 a b) a = b := by
  induction a generalizing b with
  | nil => cases b with | nil => rfl | cons _ _ => simp at h
  | cons x xs ih =>
      cases b with
      | nil => simp at h
      | cons y ys =>
          simp only [vecAddBv32, vecSubBv32, bv32_add_cancel_left]
          exact congrArg (fun tl => y :: tl) (ih ys (by simp at h; omega))

/-! ## 7. Bit-Arithmetic Utilities -/

theorem nat_is_pow2_of_and_sub_one : ∀ (n : Nat), 0 < n → (n &&& (n - 1)) = 0 → ∃ k, n = 2 ^ k := by
  intro n
  induction n using Nat.strongRecOn with
  | ind n ih =>
      intro hpos hand
      by_cases hn1 : n = 1
      · exact ⟨0, by omega⟩
      · have hge2 : 2 ≤ n := by omega
        by_cases hodd : n % 2 = 1
        · have hsub_even : (n - 1) % 2 = 0 := by omega
          have hbit : ((n &&& (n - 1)) % 2) = 0 := by rw [hand]
          -- If n is odd and n ≥ 3, bit 1 or higher of n and n-1 share bit ≥ 1:
          have hdiv : n / 2 = (n - 1) / 2 := by omega
          have hdiv_pos : 0 < n / 2 := by omega
          have hand_div : (n &&& (n - 1)) / 2 = (n / 2) &&& ((n - 1) / 2) := by
            simp [Nat.and_div_two_pow (n := 1)]
          rw [hand, Nat.zero_div, ← hdiv, Nat.and_self] at hand_div
          omega
        · have heven : n % 2 = 0 := by omega
          have hsub_div : (n - 1) / 2 = n / 2 - 1 := by omega
          have hand_div : (n &&& (n - 1)) / 2 = (n / 2) &&& ((n - 1) / 2) := by
            simp [Nat.and_div_two_pow (n := 1)]
          rw [hand, Nat.zero_div, hsub_div] at hand_div
          have ⟨k, hk⟩ := ih (n / 2) (by omega) (by omega) hand_div.symm
          exact ⟨k + 1, by rw [Nat.pow_succ]; omega⟩

end WrelaCore
