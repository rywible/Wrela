/- Signed lane and lossless word boundaries of sensor packets. -/
import WrelaLang.DeclEval

namespace WrelaVerify.PacketCodec
open WrelaCore WrelaLang

theorem low16 (z : Int) :
    -32768 ≤ maskDeclInt .i16 z ∧ maskDeclInt .i16 z ≤ 32767 ∧
    maskDeclInt .i16 z % 65536 = z % 65536 := by
  have e : z.emod 65536 = z % 65536 := rfl
  simp only [maskDeclInt,e]
  split <;> omega

theorem recover_word (z : Int) (lo : -2147483648 ≤ z) (hi : z ≤ 2147483647) :
    maskDeclInt .i16 z % 65536 + 65536 * maskDeclInt .i16 (z / 65536) = z := by
  rw [(low16 z).2.2]
  have e : (z / 65536).emod 65536 = (z / 65536) % 65536 := rfl
  simp only [maskDeclInt,e]
  split <;> omega

private theorem decode_word (z : Int) (lo : -32768 ≤ z) (hi : z ≤ 32767) :
    fromTwosComp .i16 (z.emod 65536).toNat = z := by
  have e : z.emod 65536 = z % 65536 := rfl
  simp only [fromTwosComp,e]
  split <;> omega

theorem packet_roundtrip (xs : List Int) (size : xs.length = 24)
    (range : ∀ x ∈ xs, -32768 ≤ x ∧ x ≤ 32767) :
    let bytes := encodeLeafVal .leech24 (.leech24V xs)
    bytes.length = 48 ∧ decodeLeafVal .leech24 bytes = .leech24V xs := by
  let words := xs.map fun z => (z.emod 65536).toNat
  have len : words.length = 24 := by simp [words,size]
  have bound : ∀ v ∈ words, v < 256^2 := by
    intro v hv
    obtain ⟨x,_,rfl⟩ := List.mem_map.mp hv
    have e : x.emod 65536 = x % 65536 := rfl
    rw [e]
    change (x % 65536).toNat < 65536
    omega
  have dec := decodeLaneWords_encodeLaneWords 2 words bound
  rw [len] at dec
  have recov : words.map (fromTwosComp .i16) = xs := by
    rw [show words = xs.map (fun z => (z.emod 65536).toNat) from rfl, List.map_map]
    exact List.map_congr_left (g := id) (fun z hz => decode_word z (range z hz).1 (range z hz).2)
      |>.trans (List.map_id xs)
  have pad : (xs ++ List.replicate 24 0).take 24 = xs := List.take_left' size
  simp only [encodeLeafVal,pad]
  change (encodeLaneWords 2 words).length = 48 ∧ decodeLeafVal .leech24 (encodeLaneWords 2 words) = _
  simp only [encodeLaneWords_length,len,decodeLeafVal,dec,recov]
  decide

end WrelaVerify.PacketCodec
