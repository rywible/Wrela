import WrelaVerify.PrimitiveRange

namespace WrelaVerify.OpticalRange
open WrelaIR.WordRegion WrelaLang

/-- Check every nested invocation at the actual transformed coordinates.
    The bound on a leaf norm deliberately covers squares that exceed
    one unsigned word. A signed SDF result can always be negated. -/
def SafeAt (e : ShapeExpr) (x y z : Int) : Prop :=
  Cube (x,y,z) 1048576 ∧ (evalShapeExpr3D e x y z).natAbs ≤ 2097152 ∧
  match e with
  | .sphereS _ r =>
    r ≤ 1048576 ∧ sumSquares x y z < 2^42 ∧ norm3D x y z < 2^21
  | .boxS _ a b c => max a (max b c) ≤ 1048576
  | .varS .. => False
  | .unionS _ a b | .interS _ a b | .diffS _ a b => SafeAt a x y z ∧ SafeAt b x y z
  | .moveS _ e a b c =>
    Cube (a,b,c) 1048576 ∧ SafeAt e (x-a) (y-b) (z-c)
  | .repS _ e a b c =>
    max a (max b c) ≤ 1048576 ∧ SafeAt e (foldAxis x a) (foldAxis y b) (foldAxis z c)
  | .rotorS _ e a b c d =>
    let q := conjugate (shapeRotor a b c d)
    let (u,v,w) := (sourceRotor a b c d).applyInvPoint x y z
    MatrixFits q ∧ DotPackFits q x y z ∧ SafeAt e u v w

def BoundedShape (e : ShapeExpr) (radius result : Nat) :=
  radius ≤ 1048576 ∧ result ≤ 2097152 ∧
  ∀ x y z, Cube (x,y,z) radius →
    (evalShapeExpr3D e x y z).natAbs ≤ result ∧ SafeAt e x y z

theorem Cube.grow {v : IntTriple} {b c : Nat} (a : Cube v b) (h : b ≤ c) : Cube v c :=
  ⟨Nat.le_trans a.1 h,Nat.le_trans a.2.1 h,Nat.le_trans a.2.2 h⟩

private theorem safe_box (sp : WrelaCore.Span) (a b c r : Nat)
    (h : max r (max a (max b c)) ≤ 1048576) :
    BoundedShape (.boxS sp a b c) r (max r (max a (max b c))) := by
  have hr : r ≤ 1048576 := by omega
  refine ⟨hr,by omega,?_⟩
  intro x y z point
  have cap := point.grow hr
  have result : (evalShapeExpr3D (.boxS sp a b c) x y z).natAbs ≤ max r (max a (max b c)) := by
    simp only [Cube] at point
    rw [evalShapeExpr3D,boxSdf3D]
    omega
  exact ⟨result,cap,Nat.le_trans result (by omega),by omega⟩

private theorem safe_sphere (sp : WrelaCore.Span) (r b : Nat) (p : b ≤ 1048576)
    (q : r ≤ 1048576) : BoundedShape (.sphereS sp r) b (max (2*b) r) := by
  refine ⟨p,by omega,?_⟩
  intro x y z point
  have cap := point.grow p
  have d := root_cube point
  have sum := square_bound cap
  have hi : sumSquares x y z ≤ 2097151*2097151 := by omega
  have norm : norm3D x y z ≤ 2097151 := sqrt_le hi
  have value : (evalShapeExpr3D (.sphereS sp r) x y z).natAbs ≤ max (2*b) r := by
    rw [evalShapeExpr3D,sphereSdf3D]
    omega
  exact ⟨value,cap,Nat.le_trans value (by omega),q,by omega,by omega⟩

private theorem safe_move {e : ShapeExpr} (sp : WrelaCore.Span) {r d : Nat} (a b c : Int)
    (range : BoundedShape e (r+max a.natAbs (max b.natAbs c.natAbs)) d) :
    BoundedShape (.moveS sp e a b c) r d := by
  obtain ⟨lim,hi,valid⟩ := range
  have top : r ≤ 1048576 := by omega
  refine ⟨top,hi,?_⟩
  intro x y z point
  have translated : Cube (x-a,y-b,z-c) (r+max a.natAbs (max b.natAbs c.natAbs)) := by
    simp only [Cube] at point ⊢
    exact ⟨by omega,by omega,by omega⟩
  obtain ⟨size,body⟩ := valid _ _ _ translated
  have shift : Cube (a,b,c) 1048576 := ⟨by dsimp; omega,by dsimp; omega,by dsimp; omega⟩
  exact ⟨size,point.grow top,Nat.le_trans size hi,shift,body⟩

private theorem safe_rep {e : ShapeExpr} (sp : WrelaCore.Span) {r d : Nat} (a b c : Nat)
    (lim : max a (max b c) ≤ 1048576) (range : BoundedShape e r d) :
    BoundedShape (.repS sp e a b c) r d := by
  obtain ⟨top,hi,valid⟩ := range
  refine ⟨top,hi,?_⟩
  intro x y z point
  obtain ⟨size,body⟩ := valid (foldAxis x a) (foldAxis y b) (foldAxis z c)
    ⟨Nat.le_trans (fold_contracts _ _) point.1,
     Nat.le_trans (fold_contracts _ _) point.2.1,
     Nat.le_trans (fold_contracts _ _) point.2.2⟩
  exact ⟨size,point.grow top,Nat.le_trans size hi,lim,body⟩

private theorem safe_rotor {e : ShapeExpr} (sp : WrelaCore.Span) {r d : Nat} (a b c s : Int)
    (n : (shapeRotor a b c s).rotNormSq.toNat ≤ 2147483647)
    (room : 3*max 1 (shapeRotor a b c s).rotNormSq.toNat*r ≤ 2147483647)
    (range : BoundedShape e (3*r) d) : BoundedShape (.rotorS sp e a b c s) r d := by
  obtain ⟨lim,hi,valid⟩ := range
  have top : r ≤ 1048576 := by omega
  refine ⟨top,hi,?_⟩
  intro x y z point
  have ⟨rotated,products⟩ := inverse_bounds a b c s x y z point room
  have matrix := matrix_fits (conjugate (shapeRotor a b c s)) (by rw [conjugate_norm]; exact n)
  let p := (sourceRotor a b c s).applyInvPoint x y z
  obtain ⟨size,body⟩ := valid p.1 p.2.1 p.2.2 rotated
  exact ⟨size,point.grow top,Nat.le_trans size hi,matrix,products,body⟩

private theorem safe_csg {a b : ShapeExpr} (sp : WrelaCore.Span) {r d f : Nat}
    (left : BoundedShape a r d) (right : BoundedShape b r f) :
    BoundedShape (.unionS sp a b) r (max d f) ∧
    BoundedShape (.interS sp a b) r (max d f) ∧
    BoundedShape (.diffS sp a b) r (max d f) := by
  obtain ⟨top,hi,valid⟩ := left
  obtain ⟨_,hi',valid'⟩ := right
  have cap : max d f ≤ 2097152 := by omega
  refine ⟨⟨top,cap,?_⟩,⟨top,cap,?_⟩,⟨top,cap,?_⟩⟩
  all_goals
    intro x y z point
    obtain ⟨u,aok⟩ := valid x y z point
    obtain ⟨v,bok⟩ := valid' x y z point
    refine ⟨?_,point.grow top,?_,aok,bok⟩
    all_goals rw [evalShapeExpr3D]; omega

theorem distanceBound_sound (e : ShapeExpr) {b d : Nat} (ok : distanceBound b e = some d) :
    BoundedShape e b d := by
  induction e generalizing b d with
  | varS => contradiction
  | boxS sp a c f =>
    simp [distanceBound,guard] at ok
    split at ok
    · cases Option.some.inj ok
      exact safe_box sp a c f b (by assumption)
    · contradiction
  | sphereS sp r =>
    simp [distanceBound,guard] at ok
    split at ok
    · rename_i h
      cases Option.some.inj ok
      exact safe_sphere sp r b h.1 h.2
    · contradiction
  | moveS sp e x y z ih => exact safe_move sp x y z (ih ok)
  | repS sp e x y z ih =>
    simp [distanceBound,guard] at ok
    split at ok
    · rename_i h
      exact safe_rep sp x y z h.2 (ih ok)
    · contradiction
  | rotorS sp e x y z s ih =>
    simp [distanceBound,guard] at ok
    split at ok
    · rename_i h
      exact safe_rotor sp x y z s (by omega) h.2 (ih ok)
    · contradiction
  | unionS sp a c ia ic | interS sp a c ia ic | diffS sp a c ia ic =>
    simp [distanceBound,Option.bind_eq_some_iff] at ok
    obtain ⟨_,la,_,lb,rfl⟩ := ok
    have h := safe_csg sp (ia la) (ic lb)
    first | exact h.1 | exact h.2.1 | exact h.2.2

end WrelaVerify.OpticalRange
