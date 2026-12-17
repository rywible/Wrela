/-!
# Conditioned residual pullback

Pairing law for the affine part of the live conditioned fast branch. The
hypotheses state the two actual transpose relationships and additivity on the
unclipped slice. This does not claim that clipping is differentiable or that
the current trainer reverses the omitted DeltaNet/coarse-clock paths.
-/

namespace WrelaVerify.FastResidual

/-- Merge direct and transformed fanout contributions in original input space. -/
theorem conditioned_pullback {V : Type}
    (dot : V → V → Int) (add : V → V → V)
    (project projectT scan scanT : V → V)
    (addL : ∀ x y g, dot (add x y) g = dot x g + dot y g)
    (addR : ∀ x y g, dot x (add y g) = dot x y + dot x g)
    (projectPairing : ∀ x g, dot (project x) g = dot x (projectT g))
    (scanPairing : ∀ x g, dot (scan x) g = dot x (scanT g))
    (x g : V) :
    dot (add x (scan (project x))) g = dot x (add g (projectT (scanT g))) := by
  rw [addL, scanPairing, projectPairing, addR]

end WrelaVerify.FastResidual
