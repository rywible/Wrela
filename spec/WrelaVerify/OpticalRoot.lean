import WrelaVerify.CameraRange

namespace WrelaVerify.OpticalRange
open WrelaLang WrelaBackends

/-- High to low trial bits in the norm and normalization loops. -/
def greedy (accept : Nat → Prop) [DecidablePred accept] : Nat → Nat → Nat
  | 0, acc => acc
  | i+1, acc =>
    let trial := acc ||| 2^i
    greedy accept i (if accept trial then trial else acc)

private theorem greedy_invariant {test : Nat → Prop} [DecidablePred test] {cap target : Nat}
    (fits : ∀ q < cap, test q ↔ q ≤ target) (i acc : Nat)
    (round : 2^i ∣ acc) (lo : acc ≤ target) (hi : target < acc + 2^i)
    (room : acc + 2^i ≤ cap) : greedy test i acc = target := by
  induction i generalizing acc with
  | zero =>
    rw [greedy]
    omega
  | succ i ih =>
    have step : 2^i < (2:Nat)^(i+1) := Nat.pow_lt_pow_right (by decide) (by omega)
    have add : acc + 2^i = acc ||| 2^i := by
      obtain ⟨j,rfl⟩ := round
      exact Nat.two_pow_add_eq_or_of_lt step _
    rw [greedy,← add]
    rw [Nat.pow_succ] at hi room round
    have before := Nat.dvd_trans (Nat.dvd_mul_right (2^i) 2) round
    have pick := fits (acc+2^i) (by omega)
    split
    · apply ih _ (Nat.dvd_add before (Nat.dvd_refl _)) (pick.mp (by assumption))
      all_goals omega
    · rename_i denied
      exact ih _ before lo (Nat.lt_of_not_ge (fun le => denied (pick.mpr le))) (by omega)

theorem greedy_exact {test : Nat → Prop} [DecidablePred test] {bits target : Nat}
    (fits : ∀ q < 2^bits, test q ↔ q ≤ target) (h : target < 2^bits) :
    greedy test bits 0 = target :=
  greedy_invariant fits bits 0 (Nat.dvd_zero _) (Nat.zero_le _) (by omega) (by omega)

def wideTest (x y z q : Nat) : Prop :=
  let n := wideNormSquared x y z
  let t := wideSquare q
  t.2 < n.2 ∨ (t.2 = n.2 ∧ t.1 ≤ n.1)

instance wideDecidable (x y z : Nat) : DecidablePred (wideTest x y z) :=
  fun _ => by unfold wideTest; infer_instance

def rootLoop (x y z : Nat) : Nat :=
  if x ≤ 32767 ∧ y ≤ 32767 ∧ z ≤ 32767 then
    greedy (fun q => q*q ≤ x*x+y*y+z*z) 16 0
  else greedy (wideTest x y z) 23 0

theorem root_loop_exact {x y z : Int} (h : Cube (x,y,z) 4194304) :
    rootLoop x.natAbs y.natAbs z.natAbs = norm3D x y z := by
  unfold rootLoop
  split
  · rename_i small
    have lim := square_bound (x:=x) (y:=y) (z:=z) (b:=32767) small
    apply greedy_exact
    · intro q _
      exact ⟨below_root,fun v => Nat.le_trans (Nat.mul_self_le_mul_self v) (isqrt_spec _).1⟩
    · have : norm3D x y z ≤ 65535 := sqrt_le (show sumSquares x y z ≤ 65535*65535 by omega)
      omega
  · apply greedy_exact _ (root_word h).2
    intro q test
    exact (wideRoot_trial x.natAbs y.natAbs z.natAbs q h.1 h.2.1 h.2.2 test).2

theorem normal_lighting {x y z : Int} (c : Cube (x,y,z) 4194304) :
    let nx := x*148
    let ny := y*180
    let nz := z*108
    let dot := nx + ny - nz
    let d := max 1 (norm3D x y z : Int)
    let l := max 0 (dot/d/2)
    nx.natAbs ≤ 2147483647 ∧ ny.natAbs ≤ 2147483647 ∧ nz.natAbs ≤ 2147483647 ∧
    (nx+ny).natAbs ≤ 2147483647 ∧ dot.natAbs ≤ 2147483647 ∧
    0 < d ∧ d*511 < 4294967296 ∧ (dot/d).natAbs ≤ 436 ∧
    0 ≤ l ∧ l*5 ≤ 1090 := by
  have sum := square_bound c
  have maxRoot : norm3D x y z ≤ 7300000 :=
    sqrt_le (show sumSquares x y z ≤ 7300000*7300000 by omega)
  have within := axis_lengths x y z
  have scale : (x*148+y*180-z*108).natAbs ≤ 436*(max 1 (norm3D x y z : Int)).toNat := by
    simp only [Cube] at within
    omega
  have lambert := quotient_bound (by omega) scale
  simp only [Cube] at c
  dsimp only
  repeat' apply And.intro
  all_goals omega

theorem normal_queries {a b c d e f : Int}
    (plus : Cube (a,c,e) 2097152) (minus : Cube (b,d,f) 2097152) :
    Cube (a-b,c-d,e-f) 4194304 ∧
    rootLoop (a-b).natAbs (c-d).natAbs (e-f).natAbs = norm3D (a-b) (c-d) (e-f) := by
  suffices h : Cube (a-b,c-d,e-f) 4194304 from ⟨h,root_loop_exact h⟩
  simp only [Cube] at *
  exact ⟨by omega,by omega,by omega⟩

theorem positive_trial (num den : Nat) (pos : 0 < den) (small : num / den < 512)
    (lim : den ≤ 7300000) :
    greedy (fun q => (den*q)%4294967296 ≤ num) 9 0 = num / den := by
  apply greedy_exact _ small
  intro q narrow
  have room := Nat.mul_le_mul lim (show q ≤ 511 by omega)
  rw [Nat.mod_eq_of_lt (by omega : den*q < 4294967296),Nat.mul_comm,Nat.le_div_iff_mul_le pos]

theorem projection_axis {i w : Nat} (j : i < w) (cap : w ≤ 8192) :
    let nx := ((i : Int)*2 - w + 1)*256
    let ny := ((w : Int) - 1 - (i:Int)*2)*256
    nx.natAbs ≤ 2097152 ∧ ny.natAbs ≤ 2097152 ∧
    (nx / w).natAbs ≤ 256 ∧ (ny / w).natAbs ≤ 256 := by
  have pos : 0 < (w : Int) := by omega
  exact ⟨by omega,by omega,quotient_bound pos (by omega),quotient_bound pos (by omega)⟩

theorem camera_products {m : Pga16Motor} {radius : Nat}
    (ready : cameraFits m radius = true) {u v : Int}
    (hu : u.natAbs ≤ 256) (hv : v.natAbs ≤ 256) :
    MatrixFits m ∧ DotPackFits m u v 256 ∧
    Cube (m.rotateDir u v 256) 768 ∧
    let (x,y,z) := m.rotateDir u v 256
    rootLoop x.natAbs y.natAbs z.natAbs = norm3D x y z ∧ norm3D x y z < 2048 := by
  simp only [cameraFits,Bool.and_eq_true,decide_eq_true_eq,rotorLimit] at ready
  have n : m.rotNormSq.toNat ≤ 2097152 := of_decide_eq_true ready.1.2
  have pin : Cube (u,v,256) 256 := ⟨hu,hv,by dsimp; decide⟩
  have bound := rotate_bound m pin
  have root := root_cube bound
  exact ⟨matrix_fits m (Nat.le_trans n (by decide)),
    rotate_fits m pin (Nat.le_trans (Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ n)) (by decide)),
    bound, root_loop_exact (bound.grow (by decide)),Nat.lt_of_le_of_lt root (by decide)⟩

/-- The march checks the current parameter before sampling. The final
    advance can overshoot the limit, and that larger sum must still fit. -/
theorem last_advance {t d : Int} (pos : 0 ≤ t) (stop : t ≤ (rayLimit : Int))
    (value : d.natAbs ≤ 2097152) :
    -2097152 ≤ t+d ∧ t+d ≤ 2113536 ∧
    (d > 0 → t+1 ≤ t+d ∧ (d+t > rayLimit ↔ t+max 1 d > rayLimit)) := by
  unfold rayLimit at *
  omega

/-- Shader division truncates. Only a negative remainder costs a unit,
    even for the most negative signed numerator. -/
theorem div_e (x d : Int) (h : 0 < d) :
    x.tdiv d - (if x.tmod d < 0 then 1 else 0) = x / d := by
  have lo := Int.emod_nonneg x (by omega : d ≠ 0)
  have hi := Int.emod_lt_of_pos x h
  rw [Int.tdiv_eq_ediv,Int.tmod_eq_emod,Int.sign_eq_one_of_pos h]
  split <;> split <;> omega

theorem lit_truncate (dot len : Int) (h : 0 < len) :
    max 0 ((dot.tdiv len).tdiv 2) = max 0 ((dot/len)/2) := by
  by_cases a : 0 ≤ dot
  · have b := Int.tdiv_nonneg a (Int.le_of_lt h)
    rw [Int.tdiv_eq_ediv,ite_eq_left (Or.inl b),Int.tdiv_eq_ediv,ite_eq_left (Or.inl a)]
    simp
  · have neg : dot/len ≤ 0 := Int.ediv_le_of_le_mul h (by rw [Int.zero_mul]; omega)
    have neg' : dot.tdiv len ≤ 0 := by
      have u := Int.tdiv_nonneg (show 0 ≤ -dot by omega) (Int.le_of_lt h)
      rw [Int.neg_tdiv] at u
      omega
    have v := Int.tdiv_nonneg (show 0 ≤ -(dot.tdiv len) by omega) (by decide : (0:Int) ≤ 2)
    rw [Int.neg_tdiv] at v
    omega

end WrelaVerify.OpticalRange
