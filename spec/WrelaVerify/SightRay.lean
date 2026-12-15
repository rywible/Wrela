import WrelaVerify.ObserveExact

/- A changed shape can have a different distance field even on rays
   which miss it entirely. Check the actual support of every hit,
   allowing the two traces of a pair of misses to differ. -/
namespace WrelaVerify.Sight
open WrelaCore WrelaLang WrelaIR

abbrev Scene := Int → Int → Int → Int
abbrev Point := Int × Int × Int

def atPoint (f : Scene) (p : Point) := f p.1 p.2.1 p.2.2

def normalize (dx dy dz : Int) : Point :=
  let d := max 1 (norm3D dx dy dz : Int)
  (dx * 256 / d,dy * 256 / d,dz * 256 / d)

def hit (f : Scene) (o d : Point) :=
  sdfRaymarch3D f o.1 o.2.1 o.2.2 d.1 d.2.1 d.2.2 32

def reads (f : Scene) (o d : Point) :=
  rayCone f o.1 o.2.1 o.2.2 d.1 d.2.1 d.2.2

def difference (f g : Scene) (o d : Point) : Option Point :=
  if hit f o d < 0 ∧ hit g o d < 0 then none
  else (reads f o d).find? fun p => atPoint f p != atPoint g p

variable {f g : Scene} {o d : Point}

theorem premise (ok : difference f g o d = none) :
    (hit f o d < 0 ∧ hit g o d < 0) ∨
      ∀ p ∈ reads f o d, atPoint f p = atPoint g p := by
  unfold difference at ok
  split at ok
  · exact Or.inl (by assumption)
  · right
    simpa [List.find?_eq_none] using ok

theorem depth (ok : difference f g o d = none) : hit f o d = hit g o d := by
  rcases premise ok with miss|agree
  · have eq (s : Scene) (neg : hit s o d < 0) : hit s o d = -1 :=
      (sdfRaymarch3D_range _ _ _ _ _ _ _ _).resolve_right (fun h => Int.not_le.mpr neg h.1)
    exact (eq _ miss.1).trans (eq _ miss.2).symm
  · apply sdfRaymarch3D_go_cone_congr
    intro p hp
    apply agree p
    unfold reads rayCone
    dsimp only
    split
    · exact hp
    · exact List.mem_append_left _ hp

def rayColor (f : Scene) (o d : Point) (h y : Nat) :=
  shadeRayExactRGB f o.1 o.2.1 o.2.2 d.1 d.2.1 d.2.2 h y

theorem color (h y : Nat) (ok : difference f g o (normalize d.1 d.2.1 d.2.2) = none) :
    rayColor f o d h y = rayColor g o d h y := by
  rcases premise ok with miss|agree
  · dsimp only [hit,normalize] at miss
    simp only [rayColor,shadeRayExactRGB,miss.1,miss.2,ite_true]
  · exact shadeDir_cone_congr f g _ _ _ _ _ _ h y agree

end WrelaVerify.Sight
