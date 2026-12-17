import WrelaBackends.Scanout
import WrelaVerify.SceneRange

namespace WrelaVerify.OpticalRange
open WrelaIR WrelaLang WrelaBackends

theorem below_root {a n : Nat} (h : a*a ≤ n) : a ≤ isqrt n := by
  apply Nat.le_of_not_lt
  intro larger
  have := Nat.mul_self_le_mul_self (show isqrt n + 1 ≤ a by omega)
  have := (isqrt_spec n).2
  omega

theorem axis_lengths (x y z : Int) : Cube (x,y,z) (norm3D x y z) := by
  unfold norm3D Cube
  refine ⟨below_root ?_,below_root ?_,below_root ?_⟩
  all_goals dsimp only; omega

theorem normalize_axis {v : Int} {len : Nat} (h : v.natAbs ≤ len) :
    ((v * 256) / max 1 (len:Int)).natAbs ≤ 256 := by
  apply quotient_bound (by omega)
  rw [Int.natAbs_mul, Nat.mul_comm]
  change 256*v.natAbs ≤ 256*(max 1 (len:Int)).toNat
  omega

theorem normalize_bound (x y z : Int) :
    let d := max 1 (norm3D x y z : Int)
    Cube ((x*256)/d,(y*256)/d,(z*256)/d) 256 := by
  have ⟨a,b,c⟩ := axis_lengths x y z
  exact ⟨normalize_axis a,normalize_axis b,normalize_axis c⟩

theorem march_axis {x d t : Int} {k : Nat}
    (ho : x.natAbs ≤ k) (hd : d.natAbs ≤ 256) (ht : 0 ≤ t ∧ t ≤ (rayLimit : Int)) :
    (x + d*t / 256).natAbs ≤ k+rayLimit ∧ (d*t).natAbs ≤ 4194304 := by
  have q := product_bound hd (show t.natAbs ≤ 16384 by unfold rayLimit at ht; omega)
  unfold rayLimit
  omega

theorem march_point {x y z dx dy dz t : Int} {k : Nat}
    (pos : Cube (x,y,z) k) (dir : Cube (dx,dy,dz) 256)
    (ht : 0 ≤ t ∧ t ≤ (rayLimit : Int)) :
    Cube (x + dx*t/256,y + dy*t/256,z + dz*t/256) (k+rayLimit) :=
  ⟨(march_axis pos.1 dir.1 ht).1, (march_axis pos.2.1 dir.2.1 ht).1,
    (march_axis pos.2.2 dir.2.2 ht).1⟩

theorem ray_trace_range (sdf : Int → Int → Int → Int) {x y z dx dy dz : Int} {k : Nat}
    (pos : Cube (x,y,z) k) (dir : Cube (dx,dy,dz) 256)
    (steps : Nat) (t : Int) (ht : 0 ≤ t) (p : IntTriple)
    (hit : p ∈ raymarchTracePoints sdf x y z dx dy dz steps t) :
    Cube p (k+rayLimit) := by
  induction steps generalizing t with
  | zero => contradiction
  | succ n ih =>
    rw [raymarchTracePoints] at hit
    split at hit
    · contradiction
    dsimp only at hit
    have bound := march_point pos dir (t:=t) ⟨ht,by omega⟩
    split at hit
    · rw [List.mem_singleton] at hit
      exact hit.symm ▸ bound
    · rcases List.mem_cons.mp hit with pt | later
      · rw [pt]; exact bound
      · exact ih _ (by omega) later

theorem six_offsets {x y z : Int} {k : Nat} (pos : Cube (x,y,z) k) (p : IntTriple)
    (h : p ∈ [(x+4,y,z),(x-4,y,z),(x,y+4,z),(x,y-4,z),(x,y,z+4),(x,y,z-4)]) :
    Cube p (k+4) := by
  simp only [List.mem_cons,List.not_mem_nil,or_false] at h
  simp only [Cube] at pos
  rcases h with rfl | rfl | rfl | rfl | rfl | rfl
  all_goals simp only [Cube]; exact ⟨by omega,by omega,by omega⟩

theorem pixel_range (sdf : Int → Int → Int → Int) (pose : Pga16Motor)
    {x y z : Int} {k : Nat} (pos : Cube (x,y,z) k)
    (w h i j : Nat) (p : IntTriple)
    (hit : p ∈ pixelCausalConePoints sdf pose x y z w h i j) :
    Cube p (k+rayLimit+4) := by
  simp only [pixelCausalConePoints,rayCone] at hit
  generalize pose.rotateDir _ _ 256 = v at hit
  obtain ⟨a,b,c⟩ := v
  dsimp only at hit
  split at hit
  · exact (ray_trace_range _ pos (normalize_bound _ _ _) 32 0 (by decide) p hit).grow (by omega)
  · rename_i surface
    rcases List.mem_append.mp hit with ray | normal
    · exact (ray_trace_range _ pos (normalize_bound _ _ _) 32 0 (by decide) p ray).grow (by omega)
    · apply six_offsets _ _ normal
      refine march_point pos (normalize_bound _ _ _) ⟨by omega,?_⟩
      exact (sdfRaymarch3D_range _ _ _ _ _ _ _ _).elim (fun h => by rw [h]; decide) (fun h => h.2)

theorem all_queries (sdf : Int → Int → Int → Int) {pose : Pga16Motor} {k : Nat}
    (ok : cameraFits pose k = true) (w h : Nat) (p : IntTriple)
    (hit : p ∈ observeCausalConePoints sdf pose w h) :
    Cube p (k+rayLimit+4) := by
  simp only [cameraFits,Bool.and_eq_true,decide_eq_true_eq] at ok
  obtain ⟨⟨⟨radius,_⟩,_⟩,_⟩ := ok
  have point : Cube (pose.applyPoint 0 0 (-1024)) k := by
    simpa only [Cube,Nat.max_le] using radius
  simp only [observeCausalConePoints,List.mem_flatMap] at hit
  obtain ⟨j,_,i,_,h⟩ := hit
  exact pixel_range sdf pose point w _ i j p h

/-- Uniform updates can change every ray, but every position sampled
    in the checked camera volume remains in the same arithmetic domain. -/
theorem scanout_queries_safe {p : ParProg} {t : ObserveTarget} {c : ScanoutCert}
    {view : Option Nat} {shader : String} (ok : emitScanout p t c view = some shader)
    (q : Pga16Motor) (fits : cameraFits q (eyeRadius t.pose view) = true) :
    ∃ sh, opticalShape p t = some sh ∧
      ∀ v ∈ observeCausalConePoints (evalShapeDecl3D sh) q c.width c.height,
        SafeAt (resolveShapeDecl sh) v.1 v.2.1 v.2.2 := by
  obtain ⟨sh,_,src,range⟩ := emitScanout_range ok
  have ⟨_,_,body⟩ := distanceBound_sound _ range
  refine ⟨sh,src,?_⟩
  intro v h
  exact (body _ _ _ (all_queries _ fits c.width c.height v h)).2

theorem emitted_queries_safe {p : ParProg} {t : ObserveTarget} {c : ScanoutCert}
    {view : Option Nat} {shader : String} (ok : emitScanout p t c view = some shader) :
    ∃ sh, opticalShape p t = some sh ∧
      ∀ v ∈ observeCausalConePoints (evalShapeDecl3D sh) t.pose c.width c.height,
        SafeAt (resolveShapeDecl sh) v.1 v.2.1 v.2.2 :=
  scanout_queries_safe ok t.pose (emitScanout_camera ok).2.2

/-- Authored wide scanout retains the same causal cone proof at the
    admitted envelope. A narrow eye alone cannot certify a wide view. -/
theorem bounded_film_queries_safe {p : ParProg} {t : ObserveTarget} {c : ScanoutCert}
    {view : Option Nat} {lowered : Option ((Nat × Nat × Nat) × WrelaIR.WordRegion.Graph)}
    {modular : Option String} {needText : Bool} {horizontal : Nat} {shader : String}
    (ok : emitScanoutWithFilm p t c view lowered modular needText horizontal = some shader)
    (q : Pga16Motor) (fits : checkedViewCamera q view horizontal = true)
    (uniform : view.isSome = true) :
    ∃ sh, opticalShape p t = some sh ∧
      ∀ v ∈ observeCausalConePoints (evalShapeDecl3D sh) q c.width c.height,
        SafeAt (resolveShapeDecl sh) v.1 v.2.1 v.2.2 := by
  obtain ⟨_,sh,_,src,range⟩ := emitScanoutWithFilm_view_range ok
  have cap := checkedViewCamera_cube fits
  simp only [checkedViewEyeRadius, uniform, ite_true] at cap range
  have ⟨_,_,body⟩ := distanceBound_sound _ range
  refine ⟨sh,src,?_⟩
  intro v h
  exact (body _ _ _ (all_queries _ cap c.width c.height v h)).2

/-- The motor translation is computed in exact Lean Int, not in the
    shader. It remains comfortably in a signed word, and reapplication
    to the canonical point recovers the original visitor eye. -/
theorem wide_eye_pose_rebase {x y z : Int} (a b c d : Int)
    (lim : Cube (x,y,z) horizontalEyeMax) :
    let p := eyePose x y z a b c d
    Cube (p.tx,p.ty,p.tz) (horizontalEyeMax+3072) ∧
      p.applyPoint 0 0 (-1024) = (x,y,z) := by
  let q : Pga16Motor := {s := d,b23 := a,b31 := b,b12 := c,tx := 0,ty := 0,tz := 0}
  have input : Cube (0,0,-1024) 1024 := ⟨by decide, by decide, by decide⟩
  have r := rotate_bound q input
  refine ⟨?_, eyePose_origin x y z a b c d⟩
  change Cube (x - (q.rotateDir 0 0 (-1024)).1,
    y - (q.rotateDir 0 0 (-1024)).2.1,
    z - (q.rotateDir 0 0 (-1024)).2.2) (horizontalEyeMax+3072)
  simp only [Cube] at lim r ⊢
  exact ⟨by omega,by omega,by omega⟩

end WrelaVerify.OpticalRange
