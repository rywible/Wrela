/-
  WrelaCore.Cert — Unified Proof-Carrying Certificate Interface (Phase 33).

  Provides `CertChecker Goal Cert` pairing a deterministic boolean
  checker with a kernel-checked soundness proof, plus `applyCertified` returning
  a `CheckM (PLift (CertGoal.Valid g))`.

  ZERO forbidden TCB tokens.
-/
import WrelaCore.Diag

namespace WrelaCore

/-- A goal fixes the proposition independently of evidence format.
    Alternative checkers for this goal must establish the same claim. -/
class CertGoal (Goal : Type) where
  Valid : Goal → Prop

class CertChecker (Goal Cert : Type) [CertGoal Goal] where
  check : Goal → Cert → Bool
  sound : ∀ g c, check g c = true → CertGoal.Valid g

/-- Verify an untrusted certificate `c` against `g` and return a kernel-checked
    proof witness `PLift (Valid g)` or a structured `Diag`. -/
def applyCertified {Goal Cert : Type} [CertGoal Goal] [CertChecker Goal Cert]
    (g : Goal) (c : Cert) : Except Diag (PLift (CertGoal.Valid g)) :=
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
def applyCertifiedWithDiag {Goal Cert : Type} [CertGoal Goal] [CertChecker Goal Cert]
    (diag : Diag) (g : Goal) (c : Cert) :
    Except Diag (PLift (CertGoal.Valid g)) :=
  if h : CertChecker.check g c = true then
    .ok ⟨CertChecker.sound g c h⟩
  else
    .error diag

theorem applyCertified_ok_iff {Goal Cert : Type} [CertGoal Goal] [CertChecker Goal Cert]
    (g : Goal) (c : Cert) :
    (∃ w, applyCertified g c = .ok w) ↔ CertChecker.check g c = true := by
  unfold applyCertified
  by_cases h : CertChecker.check g c = true
  · simp only [h, ↓reduceDIte, iff_true]
    exact ⟨⟨CertChecker.sound g c h⟩, trivial⟩
  · simp [h]

theorem applyCertified_sound {Goal Cert : Type} [CertGoal Goal] [CertChecker Goal Cert]
    {g : Goal} {c : Cert} {w : PLift (CertGoal.Valid g)}
    (_hok : applyCertified g c = .ok w) :
    CertGoal.Valid g :=
  w.down

theorem applyCertifiedWithDiag_sound {Goal Cert : Type} [CertGoal Goal] [CertChecker Goal Cert]
    {diag : Diag} {g : Goal} {c : Cert}
    {w : PLift (CertGoal.Valid g)}
    (_hok : applyCertifiedWithDiag diag g c = .ok w) :
    CertGoal.Valid g :=
  w.down

end WrelaCore
