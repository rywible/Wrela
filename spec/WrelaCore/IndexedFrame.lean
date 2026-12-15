/- Read only the requested header bytes. Preserve all framing, length,
   truncation, canonical encoding and transport limit checks. -/
import WrelaCore.OracleFrame

namespace WrelaCore.IndexedFrame

def byte (bs : ByteArray) (pos : Nat) : Option (UInt8 × Nat) :=
  if h : pos < bs.size then some (bs[pos],pos+1) else none

theorem index (bs : ByteArray) (pos : Nat) (ok : pos < bs.size) :
    (byteList bs)[pos]'(by rwa [byteList_length]) = bs[pos] := by
  simp [byteList]
  rfl

theorem byte_eq : Codec.uint8.decode = byte := by
  funext bs pos
  by_cases h : pos < bs.size
  · simp [Codec.uint8,Codec.mkFramed,byte,byteList_length,h,index]
  · simp [Codec.uint8,Codec.mkFramed,byte,byteList_length,h]

def leb : Nat → ByteArray → Nat → Option (Nat × Nat)
  | 0, _, _ => none
  | fuel+1, bs, pos =>
    if h : pos < bs.size then
      let b := bs[pos].toNat
      if b < 128 then some (b,pos+1)
      else
        match leb fuel bs (pos+1) with
        | some (rest,p) => some ((b-128)+128*rest,p)
        | none => none
    else none

theorem leb_eq : decodeLeb128Go = leb := by
  funext fuel bs pos
  induction fuel generalizing pos with
  | zero => rfl
  | succ fuel ih =>
    by_cases h : pos < bs.size
    · simp [decodeLeb128Go,leb,byteList_length,h,index,ih]
      split
      · rfl
      · cases leb fuel bs (pos+1) <;> rfl
    · simp [decodeLeb128Go,leb,byteList_length,h]

def payload (bs : ByteArray) (pos : Nat) : Option (ByteArray × Nat) :=
  match leb (bs.size-pos) bs pos with
  | some (len,next) =>
    if next+len ≤ bs.size then some (bs.extract next (next+len),next+len) else none
  | none => none

theorem payload_eq : Codec.bytes.decode = payload := by
  funext bs pos
  simp only [Codec.bytes,Codec.mkFramed,Codec.nat,decodeLeb128,leb_eq,payload]
  cases leb (bs.size-pos) bs pos <;> rfl

private def replaceDecoder {α : Type} (c : Codec α)
    (d : ByteArray → Nat → Option (α × Nat)) (eq : c.decode = d) : Codec α where
  encode := c.encode
  decode := d
  roundtrip a := eq ▸ c.roundtrip a
  roundtrip_framed a pre suf := eq ▸ c.roundtrip_framed a pre suf

private theorem replaced {α : Type} (c : Codec α) (d) (eq : c.decode = d) :
    replaceDecoder c d eq = c := by
  subst d
  rfl

def codec : Codec OracleFrame :=
  let tag := replaceDecoder Codec.uint8 byte byte_eq
  let blob := replaceDecoder Codec.bytes payload payload_eq
  tag.prod (blob.prod blob)

theorem codec_eq : oracleFrameCodec = codec := by
  simp [codec,oracleFrameCodec,replaced]

def decode := decodeWith codec leb

@[csimp] theorem decode_eq : decodeOracleFrame = decode := by
  simp only [decodeOracleFrame, decode, leb_eq, codec_eq]

end WrelaCore.IndexedFrame
