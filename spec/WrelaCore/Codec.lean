/-
  WrelaCore.Codec — Verified Bidirectional Binary Wire Codec (Phase 33).

  Provides `Codec α` with `encode`, `decode`, and kernel-checked `roundtrip`
  theorems (`roundtrip` and framed composition `roundtrip_framed`), plus
  combinators for `Nat` (LEB128), `Int` (ZigZag), `UInt8`, `Bool`, `UInt32`,
  `UInt64`, `ByteArray`, `String` (UTF-8), `List α`, `Option α`, products,
  and isomorphisms.

  ZERO forbidden TCB tokens.
-/
import WrelaCore.WordRing

namespace WrelaCore

/-! ## 1. ByteArray Framing Helpers -/

theorem byteArray_empty_append (a : ByteArray) : ByteArray.empty ++ a = a := by
  apply byteArray_eq_of_byteList_eq
  rw [byteList_append, byteList_empty, List.nil_append]

theorem byteArray_append_empty (a : ByteArray) : a ++ ByteArray.empty = a := by
  apply byteArray_eq_of_byteList_eq
  rw [byteList_append, byteList_empty, List.append_nil]

theorem byteArray_append_assoc (a b c : ByteArray) :
    (a ++ b) ++ c = a ++ (b ++ c) := by
  apply byteArray_eq_of_byteList_eq
  simp [byteList_append, List.append_assoc]

theorem byteList_getElem_append_mid (pre mid suf : ByteArray) (i : Nat) (hi : i < mid.size) :
    (byteList (pre ++ mid ++ suf))[pre.size + i]'(by
      simp only [byteList_length, ByteArray.size_append]; omega) =
    (byteList mid)[i]'(by rw [byteList_length]; exact hi) := by
  have hL : byteList (pre ++ mid ++ suf) = byteList pre ++ byteList mid ++ byteList suf := by
    simp [byteList_append]
  have hp : (byteList pre).length = pre.size := byteList_length pre
  have hm : (byteList mid).length = mid.size := byteList_length mid
  have h1 : pre.size + i < (byteList pre ++ byteList mid).length := by
    simp only [List.length_append, hp, hm]; omega
  have h2 : (byteList pre).length ≤ pre.size + i := by omega
  have hEq : (byteList (pre ++ mid ++ suf))[pre.size + i]'(by
        simp only [byteList_length, ByteArray.size_append]; omega) =
      (byteList pre ++ byteList mid ++ byteList suf)[pre.size + i]'(by
        simp only [List.length_append, hp, hm]; omega) := by
    congr 1
  rw [hEq, List.getElem_append_left h1, List.getElem_append_right h2]
  congr 1; omega

theorem byteArray_extract_append_mid (pre mid suf : ByteArray) :
    (pre ++ mid ++ suf).extract pre.size (pre.size + mid.size) = mid := by
  apply byteArray_eq_of_byteList_eq
  rw [byteList_extract, byteList_append, byteList_append]
  have hp : (byteList pre).length = pre.size := byteList_length pre
  have hm : (byteList mid).length = mid.size := byteList_length mid
  have hsub : pre.size + mid.size - pre.size = mid.size := by omega
  rw [hsub, List.append_assoc, List.drop_append_of_le_length (by omega)]
  have hd0 : (byteList pre).drop pre.size = [] := List.drop_eq_nil_of_le (by omega)
  rw [hd0, List.nil_append, List.take_append_of_le_length (by omega),
      List.take_of_length_le (by omega)]

/-! ## 2. `Codec` Interface -/

/-- Bidirectional binary wire encoder/decoder with proved framed round-trip. -/
structure Codec (α : Type) where
  encode : α → ByteArray
  decode : ByteArray → Nat → Option (α × Nat)
  roundtrip : ∀ a, decode (encode a) 0 = some (a, (encode a).size)
  roundtrip_framed : ∀ (a : α) (pre suf : ByteArray),
    decode (pre ++ encode a ++ suf) pre.size = some (a, pre.size + (encode a).size)

/-- Smart constructor that derives `roundtrip` from `roundtrip_framed`. -/
def Codec.mkFramed {α : Type}
    (encode : α → ByteArray)
    (decode : ByteArray → Nat → Option (α × Nat))
    (hframed : ∀ (a : α) (pre suf : ByteArray),
      decode (pre ++ encode a ++ suf) pre.size = some (a, pre.size + (encode a).size)) :
    Codec α where
  encode := encode
  decode := decode
  roundtrip := fun a => by
    have h := hframed a ByteArray.empty ByteArray.empty
    simpa [byteArray_empty_append, byteArray_append_empty] using h
  roundtrip_framed := hframed

/-! ## 3. Primitive Codecs (`unit`, `uint8`, `bool`, `uint32`, `uint64`) -/

def Codec.unit : Codec Unit :=
  Codec.mkFramed
    (fun _ => ByteArray.empty)
    (fun _ pos => some ((), pos))
    (fun _ pre _ => by simp)

def Codec.uint8 : Codec UInt8 :=
  Codec.mkFramed
    (fun b => ofBytesList [b])
    (fun bs pos =>
      if h : pos < (byteList bs).length then
        some ((byteList bs)[pos]'h, pos + 1)
      else none)
    (fun b pre suf => by
      have hlen : pre.size < (byteList (pre ++ ofBytesList [b] ++ suf)).length := by
        simp only [byteList_length, ByteArray.size_append, size_ofBytesList, List.length_singleton]
        omega
      rw [dite_eq_left hlen]
      have hget := byteList_getElem_append_mid pre (ofBytesList [b]) suf 0 (by simp)
      simp only [Nat.add_zero] at hget
      have hs : (ofBytesList [b]).size = 1 := rfl
      rw [hs, hget]
      rfl)

def Codec.bool : Codec Bool :=
  Codec.mkFramed
    (fun b => ofBytesList [if b then 1 else 0])
    (fun bs pos =>
      match Codec.uint8.decode bs pos with
      | some (0, p') => some (false, p')
      | some (1, p') => some (true, p')
      | _ => none)
    (fun b pre suf => by
      cases b
      · have h := Codec.uint8.roundtrip_framed 0 pre suf
        change (match Codec.uint8.decode (pre ++ Codec.uint8.encode 0 ++ suf) pre.size with
          | some (0, p') => some (false, p')
          | some (1, p') => some (true, p')
          | _ => none) = some (false, pre.size + (Codec.uint8.encode 0).size)
        rw [h]; rfl
      · have h := Codec.uint8.roundtrip_framed 1 pre suf
        change (match Codec.uint8.decode (pre ++ Codec.uint8.encode 1 ++ suf) pre.size with
          | some (0, p') => some (false, p')
          | some (1, p') => some (true, p')
          | _ => none) = some (true, pre.size + (Codec.uint8.encode 1).size)
        rw [h]; rfl)

/-- Fixed-width little-endian `w`-byte `Nat` codec (for `v < 256 ^ w`). -/
def decodeFixedLE (w : Nat) (bs : ByteArray) (pos : Nat) : Option (Nat × Nat) :=
  if pos + w ≤ bs.size then
    some (decodeLEBytes (byteList (bs.extract pos (pos + w))), pos + w)
  else none

theorem decodeFixedLE_framed (w v : Nat) (pre suf : ByteArray) :
    decodeFixedLE w (pre ++ ofBytesList (encodeLEBytes w v) ++ suf) pre.size =
    some (v % 256 ^ w, pre.size + w) := by
  unfold decodeFixedLE
  have hsz : (ofBytesList (encodeLEBytes w v)).size = w := by
    rw [size_ofBytesList, encodeLEBytes_length]
  have hle : pre.size + w ≤ (pre ++ ofBytesList (encodeLEBytes w v) ++ suf).size := by
    simp only [ByteArray.size_append, hsz]; omega
  rw [ite_eq_left hle]
  have hex : (pre ++ ofBytesList (encodeLEBytes w v) ++ suf).extract pre.size (pre.size + w) =
      ofBytesList (encodeLEBytes w v) := by
    have h := byteArray_extract_append_mid pre (ofBytesList (encodeLEBytes w v)) suf
    rwa [hsz] at h
  rw [hex, byteList_ofBytesList, decodeLEBytes_encodeLEBytes]

def Codec.uint32 : Codec UInt32 :=
  Codec.mkFramed
    (fun v => ofBytesList (encodeLEBytes 4 v.toNat))
    (fun bs pos =>
      match decodeFixedLE 4 bs pos with
      | some (n, p') => some (UInt32.ofNat n, p')
      | none => none)
    (fun v pre suf => by
      have h := decodeFixedLE_framed 4 v.toNat pre suf
      have hsz : (ofBytesList (encodeLEBytes 4 v.toNat)).size = 4 := by
        rw [size_ofBytesList, encodeLEBytes_length]
      rw [h, hsz]
      dsimp only
      have hpow : (256 : Nat) ^ 4 = 2 ^ 32 := by decide
      have hlt : v.toNat < 2 ^ 32 := v.toBitVec.isLt
      rw [hpow, Nat.mod_eq_of_lt hlt, UInt32.ofNat_toNat])

def Codec.uint64 : Codec UInt64 :=
  Codec.mkFramed
    (fun v => ofBytesList (encodeLEBytes 8 v.toNat))
    (fun bs pos =>
      match decodeFixedLE 8 bs pos with
      | some (n, p') => some (UInt64.ofNat n, p')
      | none => none)
    (fun v pre suf => by
      have h := decodeFixedLE_framed 8 v.toNat pre suf
      have hsz : (ofBytesList (encodeLEBytes 8 v.toNat)).size = 8 := by
        rw [size_ofBytesList, encodeLEBytes_length]
      rw [h, hsz]
      dsimp only
      have hpow : (256 : Nat) ^ 8 = 2 ^ 64 := by decide
      have hlt : v.toNat < 2 ^ 64 := v.toBitVec.isLt
      rw [hpow, Nat.mod_eq_of_lt hlt, UInt64.ofNat_toNat])

/-! ## 4. Unsigned LEB128 (`Codec.nat`) & ZigZag (`Codec.int`) -/

/-- Canonical unsigned LEB128 byte list encoding. -/
def encodeLeb128List (n : Nat) : List UInt8 :=
  if h : n < 128 then
    [UInt8.ofNat n]
  else
    have : n / 128 < n := Nat.div_lt_self (by omega) (by decide)
    UInt8.ofNat (128 + n % 128) :: encodeLeb128List (n / 128)
termination_by n

/-- Fuel-bounded LEB128 decoder (structural on `fuel`). -/
def decodeLeb128Go : Nat → ByteArray → Nat → Option (Nat × Nat)
  | 0, _, _ => none
  | fuel + 1, bs, pos =>
      if h : pos < (byteList bs).length then
        let b := ((byteList bs)[pos]'h).toNat
        if b < 128 then
          some (b, pos + 1)
        else
          match decodeLeb128Go fuel bs (pos + 1) with
          | some (rest, endPos) => some ((b - 128) + 128 * rest, endPos)
          | none => none
      else none

def decodeLeb128 (bs : ByteArray) (pos : Nat) : Option (Nat × Nat) :=
  decodeLeb128Go (bs.size - pos) bs pos

theorem decodeLeb128Go_framed (n : Nat) :
    ∀ (pre suf : ByteArray) (fuel : Nat),
      (encodeLeb128List n).length ≤ fuel →
      decodeLeb128Go fuel (pre ++ ofBytesList (encodeLeb128List n) ++ suf) pre.size =
      some (n, pre.size + (encodeLeb128List n).length) := by
  induction n using Nat.strongRecOn with
  | ind n ih =>
      intro pre suf fuel hfuel
      unfold encodeLeb128List at hfuel ⊢
      by_cases hlt : n < 128
      · rw [dite_eq_left hlt] at hfuel ⊢
        cases fuel with
        | zero => simp at hfuel
        | succ f' =>
            unfold decodeLeb128Go
            have hpos : pre.size < (byteList (pre ++ ofBytesList [UInt8.ofNat n] ++ suf)).length := by
              simp only [byteList_length, ByteArray.size_append, size_ofBytesList, List.length_singleton]
              omega
            rw [dite_eq_left hpos]
            have hget := byteList_getElem_append_mid pre (ofBytesList [UInt8.ofNat n]) suf 0 (by simp)
            simp only [Nat.add_zero] at hget
            dsimp only
            rw [hget]
            have hb : (UInt8.ofNat n).toNat = n := by
              simp [Nat.mod_eq_of_lt (by omega : n < 256)]
            simp [byteList_ofBytesList, hb, hlt]
      · rw [dite_eq_right hlt] at hfuel ⊢
        cases fuel with
        | zero => simp at hfuel
        | succ f' =>
            simp only [List.length_cons] at hfuel ⊢
            let hdByte : UInt8 := UInt8.ofNat (128 + n % 128)
            let tlList : List UInt8 := encodeLeb128List (n / 128)
            have hcat : ofBytesList (hdByte :: tlList) = ofBytesList [hdByte] ++ ofBytesList tlList := by
              apply byteArray_eq_of_byteList_eq
              simp [byteList_append]
            have hreassoc : pre ++ ofBytesList (hdByte :: tlList) ++ suf =
                (pre ++ ofBytesList [hdByte]) ++ ofBytesList tlList ++ suf := by
              rw [hcat, ← byteArray_append_assoc]
            have hpos : pre.size < (byteList (pre ++ ofBytesList (hdByte :: tlList) ++ suf)).length := by
              simp only [byteList_length, ByteArray.size_append, size_ofBytesList, List.length_cons]
              omega
            unfold decodeLeb128Go
            rw [dite_eq_left hpos]
            have hget := byteList_getElem_append_mid pre (ofBytesList (hdByte :: tlList)) suf 0 (by
              simp [size_ofBytesList])
            simp only [Nat.add_zero] at hget
            dsimp only
            rw [hget]
            have hbn : hdByte.toNat = 128 + n % 128 := by
              dsimp only [hdByte]
              simp [UInt8.toNat_ofNat, Nat.mod_eq_of_lt (by omega : 128 + n % 128 < 256)]
            have hge128 : ¬ (hdByte.toNat < 128) := by omega
            simp only [byteList_ofBytesList, List.getElem_cons_zero, hge128, ↓reduceIte]
            have hsub : pre.size + 1 = (pre ++ ofBytesList [hdByte]).size := by
              simp [ByteArray.size_append, size_ofBytesList]
            rw [hreassoc, hsub]
            have hdiv_lt : n / 128 < n := Nat.div_lt_self (by omega) (by decide)
            have hrec := ih (n / 128) hdiv_lt (pre ++ ofBytesList [hdByte]) suf f' (by omega)
            change (match decodeLeb128Go f' ((pre ++ ofBytesList [hdByte]) ++ ofBytesList tlList ++ suf)
                (pre ++ ofBytesList [hdByte]).size with
              | some (rest, endPos) => some (hdByte.toNat - 128 + 128 * rest, endPos)
              | none => none) = some (n, pre.size + (tlList.length + 1))
            rw [hrec]
            dsimp only
            simp only [Option.some.injEq, Prod.mk.injEq]
            constructor
            · rw [hbn]
              have hdm := Nat.mod_add_div n 128
              omega
            · have htl : (encodeLeb128List (n / 128)).length = tlList.length := rfl
              simp only [ByteArray.size_append, size_ofBytesList, List.length_singleton, htl]
              omega

def Codec.nat : Codec Nat :=
  Codec.mkFramed
    (fun n => ofBytesList (encodeLeb128List n))
    decodeLeb128
    (fun n pre suf => by
      unfold decodeLeb128
      have hsz : (ofBytesList (encodeLeb128List n)).size = (encodeLeb128List n).length :=
        size_ofBytesList _
      have hle : (encodeLeb128List n).length ≤
          (pre ++ ofBytesList (encodeLeb128List n) ++ suf).size - pre.size := by
        simp only [ByteArray.size_append, hsz]; omega
      rw [decodeLeb128Go_framed n pre suf _ hle, hsz])

/-- Standard ZigZag `Int → Nat` bijection (`0 ↦ 0, -1 ↦ 1, 1 ↦ 2, -2 ↦ 3, ...`). -/
def zigzagEncode (z : Int) : Nat :=
  if 0 ≤ z then 2 * z.toNat else 2 * (-z - 1).toNat + 1

def zigzagDecode (n : Nat) : Int :=
  if n % 2 = 0 then (n / 2 : Int) else -((n / 2 + 1 : Nat) : Int)

theorem zigzagDecode_encode (z : Int) : zigzagDecode (zigzagEncode z) = z := by
  unfold zigzagEncode zigzagDecode
  by_cases h : 0 ≤ z
  · rw [ite_eq_left h]
    have hmod : (2 * z.toNat) % 2 = 0 := by omega
    rw [ite_eq_left hmod]
    omega
  · rw [ite_eq_right h]
    have hmod : ¬ ((2 * (-z - 1).toNat + 1) % 2 = 0) := by omega
    rw [ite_eq_right hmod]
    omega

/-! ## 5. Combinators (`iso`, `prod`, `option`, `bytes`, `string`, `list`) -/

def Codec.iso {α β : Type} (c : Codec α) (to : α → β) (from_ : β → α)
    (hl : ∀ b, to (from_ b) = b) : Codec β :=
  Codec.mkFramed
    (fun b => c.encode (from_ b))
    (fun bs pos =>
      match c.decode bs pos with
      | some (a, p') => some (to a, p')
      | none => none)
    (fun b pre suf => by
      rw [c.roundtrip_framed (from_ b) pre suf]
      dsimp only
      rw [hl b])

def Codec.int : Codec Int :=
  Codec.iso Codec.nat zigzagDecode zigzagEncode zigzagDecode_encode

def Codec.prod {α β : Type} (ca : Codec α) (cb : Codec β) : Codec (α × β) :=
  Codec.mkFramed
    (fun p => ca.encode p.1 ++ cb.encode p.2)
    (fun bs pos =>
      match ca.decode bs pos with
      | some (a, p1) =>
          match cb.decode bs p1 with
          | some (b, p2) => some ((a, b), p2)
          | none => none
      | none => none)
    (fun p pre suf => by
      have h1 : pre ++ (ca.encode p.1 ++ cb.encode p.2) ++ suf =
          pre ++ ca.encode p.1 ++ (cb.encode p.2 ++ suf) := by
        simp [byteArray_append_assoc]
      have h2 : pre ++ (ca.encode p.1 ++ cb.encode p.2) ++ suf =
          (pre ++ ca.encode p.1) ++ cb.encode p.2 ++ suf := by
        simp [byteArray_append_assoc]
      rw [h1, ca.roundtrip_framed p.1 pre (cb.encode p.2 ++ suf)]
      dsimp only
      rw [← h1, h2]
      have hpos : pre.size + (ca.encode p.1).size = (pre ++ ca.encode p.1).size := by
        simp [ByteArray.size_append]
      rw [hpos, cb.roundtrip_framed p.2 (pre ++ ca.encode p.1) suf]
      simp [ByteArray.size_append, Nat.add_assoc])

def Codec.option {α : Type} (c : Codec α) : Codec (Option α) :=
  Codec.mkFramed
    (fun o => match o with
      | none => ofBytesList [0]
      | some a => ofBytesList [1] ++ c.encode a)
    (fun bs pos =>
      match Codec.uint8.decode bs pos with
      | some (0, p1) => some (none, p1)
      | some (1, p1) =>
          match c.decode bs p1 with
          | some (a, p2) => some (some a, p2)
          | none => none
      | _ => none)
    (fun o pre suf => by
      cases o with
      | none =>
          have h := Codec.uint8.roundtrip_framed 0 pre suf
          change (match Codec.uint8.decode (pre ++ Codec.uint8.encode 0 ++ suf) pre.size with
            | some (0, p1) => some (none, p1)
            | some (1, p1) =>
                match c.decode (pre ++ Codec.uint8.encode 0 ++ suf) p1 with
                | some (a, p2) => some (some a, p2)
                | none => none
            | _ => none) = some (none, pre.size + (Codec.uint8.encode 0).size)
          rw [h]; rfl
      | some a =>
          have h1 : pre ++ (Codec.uint8.encode 1 ++ c.encode a) ++ suf =
              pre ++ Codec.uint8.encode 1 ++ (c.encode a ++ suf) := by
            simp [byteArray_append_assoc]
          have h2 : pre ++ (Codec.uint8.encode 1 ++ c.encode a) ++ suf =
              (pre ++ Codec.uint8.encode 1) ++ c.encode a ++ suf := by
            simp [byteArray_append_assoc]
          change (match Codec.uint8.decode (pre ++ (Codec.uint8.encode 1 ++ c.encode a) ++ suf) pre.size with
            | some (0, p1) => some (none, p1)
            | some (1, p1) =>
                match c.decode (pre ++ (Codec.uint8.encode 1 ++ c.encode a) ++ suf) p1 with
                | some (a', p2) => some (some a', p2)
                | none => none
            | _ => none) = some (some a, pre.size + (Codec.uint8.encode 1 ++ c.encode a).size)
          rw [h1, Codec.uint8.roundtrip_framed 1 pre (c.encode a ++ suf)]
          change (match c.decode (pre ++ Codec.uint8.encode 1 ++ (c.encode a ++ suf))
              (pre.size + (Codec.uint8.encode 1).size) with
            | some (a', p2) => some (some a', p2)
            | none => none) = some (some a, pre.size + (Codec.uint8.encode 1 ++ c.encode a).size)
          rw [← h1, h2]
          have hpos : pre.size + (Codec.uint8.encode 1).size = (pre ++ Codec.uint8.encode 1).size := by
            simp [ByteArray.size_append]
          rw [hpos, c.roundtrip_framed a (pre ++ Codec.uint8.encode 1) suf]
          simp [ByteArray.size_append, Nat.add_assoc])

def Codec.bytes : Codec ByteArray :=
  Codec.mkFramed
    (fun bs => Codec.nat.encode bs.size ++ bs)
    (fun buf pos =>
      match Codec.nat.decode buf pos with
      | some (len, p1) =>
          if p1 + len ≤ buf.size then
            some (buf.extract p1 (p1 + len), p1 + len)
          else none
      | none => none)
    (fun bs pre suf => by
      have h1 : pre ++ (Codec.nat.encode bs.size ++ bs) ++ suf =
          pre ++ Codec.nat.encode bs.size ++ (bs ++ suf) := by
        simp [byteArray_append_assoc]
      have h2 : pre ++ (Codec.nat.encode bs.size ++ bs) ++ suf =
          (pre ++ Codec.nat.encode bs.size) ++ bs ++ suf := by
        simp [byteArray_append_assoc]
      rw [h1, Codec.nat.roundtrip_framed bs.size pre (bs ++ suf)]
      dsimp only
      rw [← h1, h2]
      have hpos : pre.size + (Codec.nat.encode bs.size).size = (pre ++ Codec.nat.encode bs.size).size := by
        simp [ByteArray.size_append]
      rw [hpos]
      have hle : (pre ++ Codec.nat.encode bs.size).size + bs.size ≤
          ((pre ++ Codec.nat.encode bs.size) ++ bs ++ suf).size := by
        simp only [ByteArray.size_append]; omega
      rw [ite_eq_left hle, byteArray_extract_append_mid (pre ++ Codec.nat.encode bs.size) bs suf]
      simp [ByteArray.size_append, Nat.add_assoc])

theorem string_fromUTF8_toUTF8 (s : String) : String.fromUTF8? s.toUTF8 = some s := by
  simp [String.fromUTF8?, String.toUTF8, String.fromUTF8, s.isValidUTF8]

def Codec.string : Codec String :=
  Codec.mkFramed
    (fun s => Codec.bytes.encode s.toUTF8)
    (fun buf pos =>
      match Codec.bytes.decode buf pos with
      | some (raw, p1) =>
          match String.fromUTF8? raw with
          | some s => some (s, p1)
          | none => none
      | none => none)
    (fun s pre suf => by
      rw [Codec.bytes.roundtrip_framed s.toUTF8 pre suf]
      dsimp only
      rw [string_fromUTF8_toUTF8])

def encodeListElems {α : Type} (c : Codec α) : List α → ByteArray
  | [] => ByteArray.empty
  | x :: xs => c.encode x ++ encodeListElems c xs

def decodeListElems {α : Type} (c : Codec α) : Nat → ByteArray → Nat → Option (List α × Nat)
  | 0, _, pos => some ([], pos)
  | n + 1, buf, pos =>
      match c.decode buf pos with
      | some (x, p1) =>
          match decodeListElems c n buf p1 with
          | some (xs, p2) => some (x :: xs, p2)
          | none => none
      | none => none

theorem decodeListElems_framed {α : Type} (c : Codec α) (xs : List α) :
    ∀ (pre suf : ByteArray),
      decodeListElems c xs.length (pre ++ encodeListElems c xs ++ suf) pre.size =
      some (xs, pre.size + (encodeListElems c xs).size) := by
  induction xs with
  | nil =>
      intro pre suf
      simp [encodeListElems, decodeListElems]
  | cons x rest ih =>
      intro pre suf
      simp only [List.length_cons, encodeListElems, decodeListElems]
      have h1 : pre ++ (c.encode x ++ encodeListElems c rest) ++ suf =
          pre ++ c.encode x ++ (encodeListElems c rest ++ suf) := by
        simp [byteArray_append_assoc]
      have h2 : pre ++ (c.encode x ++ encodeListElems c rest) ++ suf =
          (pre ++ c.encode x) ++ encodeListElems c rest ++ suf := by
        simp [byteArray_append_assoc]
      rw [h1, c.roundtrip_framed x pre (encodeListElems c rest ++ suf)]
      dsimp only
      rw [← h1, h2]
      have hpos : pre.size + (c.encode x).size = (pre ++ c.encode x).size := by
        simp [ByteArray.size_append]
      rw [hpos, ih (pre ++ c.encode x) suf]
      simp [ByteArray.size_append, Nat.add_assoc]

def Codec.list {α : Type} (c : Codec α) : Codec (List α) :=
  Codec.mkFramed
    (fun xs => Codec.nat.encode xs.length ++ encodeListElems c xs)
    (fun buf pos =>
      match Codec.nat.decode buf pos with
      | some (n, p1) => decodeListElems c n buf p1
      | none => none)
    (fun xs pre suf => by
      have h1 : pre ++ (Codec.nat.encode xs.length ++ encodeListElems c xs) ++ suf =
          pre ++ Codec.nat.encode xs.length ++ (encodeListElems c xs ++ suf) := by
        simp [byteArray_append_assoc]
      have h2 : pre ++ (Codec.nat.encode xs.length ++ encodeListElems c xs) ++ suf =
          (pre ++ Codec.nat.encode xs.length) ++ encodeListElems c xs ++ suf := by
        simp [byteArray_append_assoc]
      rw [h1, Codec.nat.roundtrip_framed xs.length pre (encodeListElems c xs ++ suf)]
      dsimp only
      rw [← h1, h2]
      have hpos : pre.size + (Codec.nat.encode xs.length).size =
          (pre ++ Codec.nat.encode xs.length).size := by
        simp [ByteArray.size_append]
      rw [hpos, decodeListElems_framed c xs (pre ++ Codec.nat.encode xs.length) suf]
      simp [ByteArray.size_append, Nat.add_assoc])

/-! ## 6. Top-Level Audited Codec Round-Trip Theorems -/

theorem codec_nat_roundtrip (n : Nat) :
    Codec.nat.decode (Codec.nat.encode n) 0 = some (n, (Codec.nat.encode n).size) :=
  Codec.nat.roundtrip n

theorem codec_int_roundtrip (z : Int) :
    Codec.int.decode (Codec.int.encode z) 0 = some (z, (Codec.int.encode z).size) :=
  Codec.int.roundtrip z

theorem codec_uint32_roundtrip (v : UInt32) :
    Codec.uint32.decode (Codec.uint32.encode v) 0 = some (v, (Codec.uint32.encode v).size) :=
  Codec.uint32.roundtrip v

theorem codec_uint64_roundtrip (v : UInt64) :
    Codec.uint64.decode (Codec.uint64.encode v) 0 = some (v, (Codec.uint64.encode v).size) :=
  Codec.uint64.roundtrip v

theorem codec_string_roundtrip (s : String) :
    Codec.string.decode (Codec.string.encode s) 0 = some (s, (Codec.string.encode s).size) :=
  Codec.string.roundtrip s

theorem codec_list_roundtrip {α : Type} (c : Codec α) (xs : List α) :
    (Codec.list c).decode ((Codec.list c).encode xs) 0 =
    some (xs, ((Codec.list c).encode xs).size) :=
  (Codec.list c).roundtrip xs

theorem codec_option_roundtrip {α : Type} (c : Codec α) (o : Option α) :
    (Codec.option c).decode ((Codec.option c).encode o) 0 =
    some (o, ((Codec.option c).encode o).size) :=
  (Codec.option c).roundtrip o

theorem codec_prod_roundtrip {α β : Type} (ca : Codec α) (cb : Codec β) (p : α × β) :
    (Codec.prod ca cb).decode ((Codec.prod ca cb).encode p) 0 =
    some (p, ((Codec.prod ca cb).encode p).size) :=
  (Codec.prod ca cb).roundtrip p

end WrelaCore
