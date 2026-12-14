/-
  WrelaCore.Cert — Unified Proof-Carrying Certificate Interface (Phase 33).

  Provides `CertChecker Goal Cert` pairing a deterministic linear-time boolean
  checker with a kernel-checked soundness proof, plus `applyCertified` returning
  a `CheckM (PLift (CertChecker.Valid g))`.

  ZERO forbidden TCB tokens.
-/
import WrelaCore.Diag

namespace WrelaCore

/-- Generic proof-carrying certificate interface: pairs an untrusted-certificate
    boolean checker `check` with its formal soundness theorem `sound`. -/
class CertChecker (Goal Cert : Type) where
  check : Goal → Cert → Bool
  Valid : Goal → Prop
  sound : ∀ g c, check g c = true → Valid g

/-- Verify an untrusted certificate `c` against `g` and return a kernel-checked
    proof witness `PLift (Valid g)` or a structured `Diag`. -/
def applyCertified {Goal Cert : Type} [CertChecker Goal Cert]
    (g : Goal) (c : Cert) : Except Diag (PLift (CertChecker.Valid (Cert := Cert) g)) :=
  if h : CertChecker.check g c = true then
    .ok ⟨CertChecker.sound g c h⟩
  else
    .error {
      code := "E9001"
      span := Span.empty
      message := "certificate verification failed"
      hint := some "regenerate or inspect the untrusted certificate"
    }

/-- Verify an untrusted certificate with a caller-supplied diagnostic record. -/
def applyCertifiedWithDiag {Goal Cert : Type} [CertChecker Goal Cert]
    (diag : Diag) (g : Goal) (c : Cert) :
    Except Diag (PLift (CertChecker.Valid (Cert := Cert) g)) :=
  if h : CertChecker.check g c = true then
    .ok ⟨CertChecker.sound g c h⟩
  else
    .error diag

theorem applyCertified_ok_iff {Goal Cert : Type} [CertChecker Goal Cert]
    (g : Goal) (c : Cert) :
    (∃ w, applyCertified g c = .ok w) ↔ CertChecker.check g c = true := by
  unfold applyCertified
  by_cases h : CertChecker.check g c = true
  · simp only [h, ↓reduceDIte, iff_true]
    exact ⟨⟨CertChecker.sound g c h⟩, trivial⟩
  · simp [h]

theorem applyCertified_sound {Goal Cert : Type} [CertChecker Goal Cert]
    {g : Goal} {c : Cert} {w : PLift (CertChecker.Valid (Cert := Cert) g)}
    (_hok : applyCertified g c = .ok w) :
    CertChecker.Valid (Cert := Cert) g :=
  w.down

theorem applyCertifiedWithDiag_sound {Goal Cert : Type} [CertChecker Goal Cert]
    {diag : Diag} {g : Goal} {c : Cert}
    {w : PLift (CertChecker.Valid (Cert := Cert) g)}
    (_hok : applyCertifiedWithDiag diag g c = .ok w) :
    CertChecker.Valid (Cert := Cert) g :=
  w.down

end WrelaCore
