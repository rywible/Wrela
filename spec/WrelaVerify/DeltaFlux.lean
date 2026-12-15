/- Diffuse packet arithmetic for std/delta_flux.Wrela. Coefficients
   are dimensionless. The theorem compares radiance recurrences. It
   neither proves a calibrated transport model nor certifies emitters. -/
import WrelaVerify.History

namespace WrelaVerify.DeltaFlux

def face (light material : Nat) := min 159 ((light*material+1024)/2048)

/-- Includes the largest illumination following six saturated inputs. -/
theorem bounded_face {source incoming gain : Nat} (s : source ≤ 1023)
    (a : incoming ≤ 954) (m : gain ≤ 255) :
    face (source+incoming) gain ≤ 159 ∧
    (source+incoming)*gain + 1024 < 2^31 ∧
    6 * face (source+incoming) gain * 2048 ≤ 6 * ((source+incoming)*gain+1024) := by
  have mul := Nat.mul_le_mul (show source+incoming ≤ 1977 by omega) m
  unfold face
  omega

-- One quantum lost before rounding, and a saturated response whose
-- derivative must be zero despite a large change in the incident field.
theorem nonadditive :
    face 5 255 - face 4 255 = 1 ∧ face (5-4) 255 = 0 ∧
    face 1600 255 - face 1400 255 = 0 ∧ face (1600-1400) 255 > 0 := by decide

def pack (r g b : Int) : Int := r + 1024*g + 1048576*b

theorem packing {r g b : Int} (r0 : 0 ≤ r) (r1 : r ≤ 954)
    (g0 : 0 ≤ g) (g1 : g ≤ 954) (b0 : 0 ≤ b) (b1 : b ≤ 954) :
    pack r g b % 1024 = r ∧ (pack r g b / 1024) % 1024 = g ∧
    pack r g b / 1048576 = b ∧ 0 ≤ pack r g b ∧ pack r g b < 2^30 := by
  unfold pack
  omega

def peak : Int := pack 159 159 159

/-- All intermediate signed prefix sums fit. The actual old+delta
    equals the new sum, so carries cannot leak between ten-bit bands. -/
theorem signed_room {old change : Int} (h : 0 ≤ old ∧ old ≤ 6*peak)
    (d : -6*peak ≤ change ∧ change ≤ 6*peak) :
    -(2^31) ≤ old + change ∧ old + change < 2^31 := by
  unfold peak pack at *
  omega

variable {Cell : Type}
abbrev Field (Cell : Type) := Cell → Int
abbrev Faces (Cell : Type) := Cell → Fin 6 → Option Cell

def pull (g : Faces Cell) (out : Field Cell) (cell : Cell) (n : Fin 6) : Int :=
  match g cell n with
  | some i => out i
  | none => 0

def gather (g : Faces Cell) (out : Field Cell) : Field Cell := fun c =>
  let b := pull g out c
  b 0 + b 1 + b 2 + b 3 + b 4 + b 5

/-- Include geometry, colour, changing albedo and source terms inside
    the output. Only the six-neighbor graph itself is fixed. -/
theorem gather_exact (g : Faces Cell) (before after : Field Cell) :
    (fun c => gather g before c + gather g (fun i => after i - before i) c) =
      gather g after := by
  have sub (c : Cell) (n : Fin 6) :
      pull g (fun i => after i - before i) c n =
        pull g after c n - pull g before c n := by
    unfold pull
    cases g c n <;> simp
  funext c
  simp only [gather,sub]
  omega

structure Chart (Cell : Type) where
  packet : Field Cell
  light : Field Cell

variable (g : Faces Cell) (emit : Nat → Field Cell → Field Cell)

def advance (t : Nat) (prev : Chart Cell) : Chart Cell :=
  let next := emit t prev.light
  ⟨next,fun c => prev.light c + gather g (fun i => next i - prev.packet i) c⟩

def complete (out : Field Cell) : Chart Cell := ⟨out, gather g out⟩

/-- Independent full and incremental histories agree at every cut,
    provided they start at a consistent chart and every activation
    observes the same source history. The emitter may be nonlinear. -/
theorem prefix_exact (a : Nat → Chart Cell) (b : Nat → Field Cell)
    (initial : a 0 = complete g (b 0))
    (inc : ∀ t, a (t+1) = advance g emit t (a t))
    (full : ∀ t, b (t+1) = emit t (gather g (b t))) (n : Nat) :
    ∀ t ≤ n, a t = complete g (b t) := by
  apply History.prefixes a b (fun x y => x = complete g y) (fun _ => True)
    initial _ n (fun _ _ => trivial)
  intro t ih _
  rw [inc,full,ih]
  simp only [advance,complete,gather_exact]

end WrelaVerify.DeltaFlux
