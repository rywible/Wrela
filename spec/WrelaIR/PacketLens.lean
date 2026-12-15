/- Read-only projection of a pair of signed WHT blocks. The forecast
   is from the entering state and the delivery from the next commit.
   One pair is 32 bytes and renders to one 16-pixel grayscale row. -/
import WrelaIR.OpticalKernel

namespace WrelaIR.PacketLens
open WrelaLang WrelaCore

def rows? (data : ByteArray) : Option Nat :=
  if data.size > 0 ∧ data.size % 32 = 0 ∧ data.size ≤ 8192 * 32 then
    some (data.size / 32)
  else none

def read (data : ByteArray) (j : Nat) : Int :=
  fromTwosComp .i16 (decodeLEBytes [data[2*j]!, data[2*j+1]!])

def pixel (f : Nat → Int) (lane : Nat) : UInt32 :=
  spectrumPixel (fun j => f (j%8)) 8 lane

def rgb (data : ByteArray) : Option ByteArray := do
  let rows ← rows? data
  let mut bytes := ByteArray.empty
  for b in [:rows*2] do
    let get := fun j => read data (8*b+j)
    for i in [:8] do
      for ch in unpackRgb8 (pixel get i) do bytes := bytes.push ch
  return bytes

end WrelaIR.PacketLens
