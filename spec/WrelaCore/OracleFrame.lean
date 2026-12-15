import WrelaCore.Codec

namespace WrelaCore

/-- A request carries an operation, raw source and options. A reply carries
    a status, metadata and a binary artifact. Each byte field uses ULEB128. -/
abbrev OracleFrame := UInt8 × ByteArray × ByteArray

def oracleFrameCodec : Codec OracleFrame :=
  Codec.uint8.prod (Codec.bytes.prod Codec.bytes)

theorem oracleFrame_roundtrip (f : OracleFrame) :
    oracleFrameCodec.decode (oracleFrameCodec.encode f) 0 =
      some (f, (oracleFrameCodec.encode f).size) :=
  oracleFrameCodec.roundtrip f

def frameLimit : Nat := 16 * 1024 * 1024

/-- Four length bytes suffice for both inner lengths under the transport cap.
    Reject oversized varints before invoking the general recursive decoder. -/
def decodeWith (code : Codec OracleFrame)
    (length : Nat → ByteArray → Nat → Option (Nat × Nat)) (bs : ByteArray) :
    Option OracleFrame := do
  guard (bs.size ≤ frameLimit)
  let (n, p) ← length 4 bs 1
  let _ ← length 4 bs (p + n)
  let (f, consumed) ← code.decode bs 0
  guard (consumed == bs.size && code.encode f == bs)
  return f

def decodeOracleFrame := decodeWith oracleFrameCodec decodeLeb128Go

end WrelaCore
