import WrelaIR.PacketLens
import WrelaVerify.ObserveSpectral

namespace WrelaVerify.Optics
open WrelaIR WrelaLang WrelaCore

theorem lens_input_size {data : ByteArray} {n : Nat} (h : PacketLens.rows? data = some n) :
    data.size = n * 32 ∧ 0 < n ∧ n ≤ 8192 := by
  unfold PacketLens.rows? at h
  split at h
  · injection h
    omega
  · contradiction

theorem lens_byte_range (data : ByteArray) (n b j : Nat)
    (h : PacketLens.rows? data = some n) (hb : b < n * 2) (hj : j < 8) :
    2 * (8*b+j) < data.size ∧ 2 * (8*b+j)+1 < data.size := by
  have := lens_input_size h
  omega

/-- Luma occupies all three channels. This is the display pixel kernel,
    including its clipping rule for arbitrary signed predictions. -/
theorem lens_pixel (f : Nat → Int) (i : Nat) (h : i < 8) :
    PacketLens.pixel f i =
      let y := recoverChannel (block f 0) i
      packRgba8 y y y := by
  unfold PacketLens.pixel spectrumPixel
  simp only [octetIndex, Nat.div_eq_of_lt h,Nat.mod_eq_of_lt h,Nat.zero_mul,
    Nat.add_zero,Nat.zero_add,Nat.mul_zero]
  rfl

/-- If the input block was a transform of eight measured bytes, no
    quantization, contributor from another row or lens value survives. -/
theorem lens_recovery (x : Nat → UInt8) (i : Nat) (h : i < 8) :
    let ys := fwht8 (block (fun j => (x j).toNat) 0)
    PacketLens.pixel (fun j => ys[j]?.getD 0) i = packRgba8 (x i) (x i) (x i) := by
  intro ys
  rw [lens_pixel _ _ h]
  have eq : block (fun j => ys[j]?.getD 0) 0 = ys := by
    rw [block_eight]
    rfl
  dsimp only
  rw [eq,recover_block x 0 i h,Nat.zero_add]

end WrelaVerify.Optics
