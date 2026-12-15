import WrelaIR.ObserveRows
import WrelaVerify.ObserveExact

namespace WrelaVerify.Optics
open WrelaIR WrelaLang WrelaCore WrelaIR.Observation.Rows

theorem following_exact {K : Type} [DecidableEq K] {key : Nat → K} {sample : Nat → List UInt8}
    (same : ∀ i j, key i = key j → sample i = sample j)
    (i : Nat) (xs : List Nat) :
    following key sample i (sample i) xs = xs.flatMap sample := by
  induction xs generalizing i with
  | nil => rfl
  | cons j js ih =>
    have step : (if key j = key i then sample i else sample j) = sample j := by
      split
      · exact (same _ _ (by assumption)).symm
      · rfl
    simp only [following,step,ih,List.flatMap_cons]

theorem reuse_exact {K : Type} [DecidableEq K] {key : Nat → K} {sample : Nat → List UInt8}
    (same : ∀ i j, key i = key j → sample i = sample j)
    (xs : List Nat) : reuse key sample xs = xs.flatMap sample := by
  cases xs <;> simp [reuse,following_exact same]

theorem row_exact (sdf : Int → Int → Int → Int) (pose : Pga16Motor)
    (w h y : Nat) :
    row sdf pose w h y =
    let (ox,oy,oz) := pose.applyPoint 0 0 (-1024)
    (List.range w).flatMap fun x => shadePixelExact sdf pose ox oy oz w h x y := by
  unfold row
  generalize pose.applyPoint 0 0 (-1024) = eye
  obtain ⟨ox,oy,oz⟩ := eye
  apply reuse_exact
  intro i j equal
  unfold horizontal at equal
  simp only [shadePixelExact,shadePixelExactRGB,equal]

theorem sky_equal (sdf : Int → Int → Int → Int) (ox oy oz dx dy dz : Int) (h i j : Nat)
    (equal : vertical h i = vertical h j) :
    shadeRayExactRGB sdf ox oy oz dx dy dz h i = shadeRayExactRGB sdf ox oy oz dx dy dz h j := by
  simp only [vertical,Prod.mk.injEq] at equal
  simp only [shadeRayExactRGB,equal.2.1,equal.2.2.1,equal.2.2.2]

theorem row_equal (sdf : Int → Int → Int → Int) (pose : Pga16Motor)
    (w h i j : Nat) (equal : vertical h i = vertical h j) :
    row sdf pose w h i = row sdf pose w h j := by
  rw [row_exact,row_exact]
  have dirs := congrArg Prod.fst equal
  simp only [vertical] at dirs
  simp only [shadePixelExact, shadePixelExactRGB, dirs, sky_equal _ _ _ _ _ _ _ _ _ _ equal]

theorem read_eq (p : ParProg) (t : ObserveTarget) (s n : Nat) :
    read p t s n = (List.range' s n).flatMap
      (row (resolveObserveSdf p.prog t.shapeName) t.pose t.width t.height) :=
  reuse_exact (row_equal _ _ _ _) _

theorem read_append (p : ParProg) (t : ObserveTarget) (s n m : Nat) :
    read p t s (n+m) = read p t s n ++ read p t (s+n) m := by
  have combined : List.range' s n ++ List.range' (s+n) m = List.range' s (n+m) := by
    simp
  simp only [read_eq,← combined,List.flatMap_append]

private theorem flat_length (l : List Nat) (k : Nat) (f : Nat → List UInt8)
    (size : ∀ i, (f i).length = k) :
    (l.flatMap f).length = l.length * k := by
  induction l with
  | nil => simp
  | cons i xs ih =>
    simp [size,ih,Nat.succ_mul,Nat.add_comm]

theorem read_length (p : ParProg) (t : ObserveTarget) (s n : Nat) :
    (read p t s n).length = n * (t.width * 3) := by
  rw [read_eq,flat_length _ (t.width * 3) _ _,List.length_range']
  intro i
  rw [row_exact]
  rw [flat_length _ 3 _ _,List.length_range]
  intro j
  rfl

theorem read_full (p : ParProg) (m : Mem) (t : ObserveTarget) (c : ScanoutCert)
    (mode : c.tolerance = 0) :
    read p t 0 t.height = (evalObservePipe p m t c).rgb := by
  unfold ScanoutCert.tolerance at mode
  simp only [read_eq,← List.range_eq_range',evalObservePipe,mode,evalObserveWithSdf,beq_self_eq_true,ite_true]
  exact congrArg (fun f => (List.range t.height).flatMap f)
    (funext (row_exact (resolveObserveSdf p.prog t.shapeName) t.pose t.width t.height))

theorem read_slice (p : ParProg) (t : ObserveTarget) (s n : Nat) (fits : s+n ≤ t.height) :
    read p t s n =
      ((read p t 0 t.height).drop (s*(t.width*3))).take (n*(t.width*3)) := by
  have split : read p t 0 t.height =
      read p t 0 s ++ (read p t s n ++ read p t (s+n) (t.height-(s+n))) := by
    have steps := read_append p t 0 s (n + (t.height-(s+n)))
    rw [show s+(n+(t.height-(s+n))) = t.height by omega, Nat.zero_add,
        read_append p t s n] at steps
    exact steps
  rw [split,← read_length p t 0 s,List.drop_left,← read_length p t s n,List.take_left]

theorem strip_exact (p : ParProg) (m : Mem) (t : ObserveTarget) (c : ScanoutCert)
    (s n : Nat) (b : ByteArray) (ok : strip p t c s n = some b) :
    ∃ out, Observation.execute p m t c = some (out,stateHash m) ∧ out.state = m.state ∧
      byteList b = ((byteList (Observation.readback p.layout out t)).drop
        (s*(t.width*3))).take (n*(t.width*3)) ∧
      fnv1a64 (read p t 0 t.height) = (evalObservePipe p m t c).frameHash := by
  cases t with
  | agentSensorium => contradiction
  | humanScanout name pose w h size delta =>
    let t := ObserveTarget.humanScanout name pose w h size delta
    simp [strip,guard] at ok
    split at ok
    · rename_i good
      obtain ⟨⟨⟨⟨checked,mode⟩,_⟩,fits⟩,_⟩ := good
      have height : c.height = t.height := by
        have bounds := (Bool.and_eq_true_iff.mp checked).1
        simp only [checkObservationBounds,Bool.and_eq_true,beq_iff_eq] at bounds
        exact by grind
      rw [height] at fits
      change some (ofBytesList (read p t s n)) = some b at ok
      cases Option.some.inj ok
      obtain ⟨out,exe,state,correct⟩ := observe_exact p m t c checked mode
      obtain ⟨payload,_,hash⟩ := correct
      change Observation.readback p.layout out t = ofBytesList (evalObservePipe p m t c).rgb at payload
      rw [← read_full p m t c mode] at payload
      refine ⟨out,exe,state,?_,?_⟩
      · rw [payload,byteList_ofBytesList,byteList_ofBytesList]
        exact read_slice p t s n fits
      · rw [payload,byteList_ofBytesList] at hash
        exact hash
    · contradiction

end WrelaVerify.Optics
