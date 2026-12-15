/- End-to-end statements about the scheduled execution selected by
   ScanoutCert. No differential comparison is a premise. -/
import WrelaVerify.ObservePass

namespace WrelaVerify.Optics
open WrelaIR WrelaLang WrelaCore

def schedule (p : ParProg) (f tick : Nat) (m : Mem) (t : ObserveTarget) (c : ScanoutCert) :=
  (observationStages t c).foldl (runStage p f tick m) m

theorem stage_sequence (p : ParProg) (f tick : Nat) (mp m : Mem) (stages : List ObserveStage) :
    ((stages.map ObserveStage.emit).foldl (fun (a,b) stmt =>
      evalParStmt (f+1) p tick a b stmt) (mp,m)).2 =
    stages.foldl (runStage p f tick mp) m := by
  induction stages generalizing m with
  | nil => rfl
  | cons stage stages ih =>
    rw [List.map_cons,List.foldl_cons,List.foldl_cons]
    cases stage <;> exact ih _

theorem eval_schedule (p : ParProg) (t : ObserveTarget) (c : ScanoutCert) (f : Nat) (m : Mem)
    (checked : checkScanoutCert p t c = true) :
    let tick := ((tickLens.read m).map BitVec.toNat).getD 0
    let frame := schedule p f tick m t c
    evalParIR p m (f+1) = some (frame,stateHash frame) := by
  have ops := (checkScanoutCert_program p t c checked).1
  have bounds := (Bool.and_eq_true_iff.mp checked).1
  simp only [checkObservationBounds,Bool.and_eq_true,Bool.not_eq_true'] at bounds
  have holds : p.refreshHolds = false := bounds.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have advance : p.advanceTick = false := bounds.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  simp only [evalParIR,ops,holds,advance,Bool.false_eq_true,ite_false]
  rw [stage_sequence]
  rfl

theorem schedule_sensor (p : ParProg) (m : Mem) (f tick : Nat) (c : ScanoutCert)
    (agent : Nat) (name : String) (pose : Pga16Motor) (w h tile : Nat)
    (checked : checkScanoutCert p (.agentSensorium agent name pose w h tile) c = true) :
    let t := ObserveTarget.agentSensorium agent name pose w h tile
    let frame := schedule p f tick (Observation.work p m) t c
    Observation.readback p.layout frame t = Observation.wht (evalObservePipe p m t c) := by
  intro t frame
  let sdf := resolveObserveSdf p.prog name
  have store := storage p t m (checkScanoutCert_program _ _ _ checked).2
  have valid : ∀ v ∈ (List.range t.samples).map (sensorChannel sdf pose w h), Sample v := by
    intro v hv
    obtain ⟨i,_,rfl⟩ := List.mem_map.mp hv
    exact sensor_range _ _ _ _ _
  have actual :
      byteList frame.scratch =
        (evalFwhtVec ((List.range (w*h)).map (sensorChannel sdf pose w h))).flatMap word :=
    (capture_exact p t f tick _ (.luma name pose w h) store (sensorChannel sdf pose w h)
      (fun _ _ => rfl) valid).1
  have wht : (evalObservePipe p m t c).whtTiles =
      evalFwhtVec ((List.range (w*h)).map (sensorChannel sdf pose w h)) := by
    change (evalObserveWithSdf sdf pose w h c.tolerance).whtTiles = _
    rw [(observe_display_sensor sdf pose w h c.tolerance).2.2.2,reference_wht]
  change frame.scratch = ofBytesList ((evalObservePipe p m t c).whtTiles.flatMap word)
  rw [wht,← actual,ofBytesList_byteList]

theorem schedule_color (p : ParProg) (m : Mem) (f tick : Nat) (c : ScanoutCert)
    (name : String) (pose : Pga16Motor) (w h tile delta : Nat)
    (checked : checkScanoutCert p (.humanScanout name pose w h tile delta) c = true)
    (exactMode : c.tolerance = 0) :
    let t := ObserveTarget.humanScanout name pose w h tile delta
    let frame := schedule p f tick (Observation.work p m) t c
    Observation.rgba p.layout frame t = (evalObservePipe p m t c).rgbaPacked := by
  intro t frame
  let sdf := resolveObserveSdf p.prog name
  let job := PixelJob.color name pose w h 0
  let sample := fun i => ((displayChannel sdf pose w h 0 i).toNat : Int)
  let first := Observation.work p m
  let image := capture p t f tick first job
  have lay := (checkScanoutCert_program p t c checked).2
  have store := storage p t m lay
  have display : WordColumn p.layout (displayCol t).colPrefix .output := by
    apply observation_column
    rw [lay]; rfl
  have valid : ∀ v ∈ (List.range t.samples).map sample, Sample v :=
    display_samples sdf pose w h _
  have bits := capture_exact p t f tick first job store sample (fun _ _ => rfl) valid
  have read := read_signed store.spectrum image _ (walsh_range _ valid) bits.1
  have fits : (raw image .output).length = t.displayPixels*4 := by
    unfold raw image
    rw [bits.2]
    exact store.outputFit
  have finish : frame = showImage p t f tick first image := by
    unfold frame schedule t
    simp only [observationStages,exactMode]
    rfl
  rw [finish,stage_readback p t f tick first image store.spectrum display rfl fits]
  change _ = (evalObserveWithSdf sdf pose w h c.tolerance).rgbaPacked
  rw [exactMode,reference_rgba]
  apply List.map_congr_left
  intro i hi
  exact spectrum_pixel_exact sdf pose w h i (List.mem_range.mp hi) _ read

def Correct (p : ParProg) (m : Mem) (t : ObserveTarget) (c : ScanoutCert) (out : Mem) : Prop :=
  let ref := evalObservePipe p m t c
  let bytes := Observation.readback p.layout out t
  bytes = Observation.expected ref t ∧
    match t with
    | .agentSensorium .. => True
    | .humanScanout .. =>
      Observation.rgba p.layout out t = ref.rgbaPacked ∧ fnv1a64 (byteList bytes) = ref.frameHash

theorem schedule_correct (p : ParProg) (m : Mem) (t : ObserveTarget) (c : ScanoutCert)
    (f tick : Nat) (checked : checkScanoutCert p t c = true) (exactMode : c.tolerance = 0) :
    Correct p m t c (schedule p f tick (Observation.work p m) t c) := by
  cases t with
  | agentSensorium agent n pose w h tile =>
    exact ⟨schedule_sensor p m f tick c agent n pose w h tile checked,trivial⟩
  | humanScanout name pose w h tile delta =>
    let t := ObserveTarget.humanScanout name pose w h tile delta
    let image := schedule p f tick (Observation.work p m) t c
    let ref := evalObservePipe p m t c
    have rgba : Observation.rgba p.layout image t = ref.rgbaPacked :=
      schedule_color p m f tick c name pose w h tile delta checked exactMode
    have inv := observe_display_sensor (resolveObserveSdf p.prog name) pose w h c.tolerance
    have unpacked : ref.rgbaPacked.flatMap unpackRgb8 = ref.rgb := inv.2.1
    have hash : ref.frameHash = fnv1a64 (ref.rgbaPacked.flatMap unpackRgb8) := inv.2.2.1
    have bytes : Observation.readback p.layout image t = ofBytesList ref.rgb := by
      change ofBytesList ((Observation.rgba p.layout image t).flatMap unpackRgb8) = _
      rw [rgba,unpacked]
    refine ⟨bytes,rgba,?_⟩
    change fnv1a64 (byteList (Observation.readback p.layout image t)) = ref.frameHash
    rw [bytes,byteList_ofBytesList,hash,unpacked]

/-- Totality and exact frame parity for the actual ParIR interpreter.
    The comparison made by the worker is redundant for this model. The
    claim does not assume a successful comparison or any GPU behavior. -/
theorem observe_exact (p : ParProg) (m : Mem) (t : ObserveTarget) (c : ScanoutCert)
    (checked : checkScanoutCert p t c = true) (exactMode : c.tolerance = 0) :
    ∃ out, Observation.execute p m t c = some (out,stateHash m) ∧
      out.state = m.state ∧ Correct p m t c out := by
  let first := Observation.work p m
  let tick := ((tickLens.read first).map BitVec.toNat).getD 0
  let image := schedule p 1023 tick first t c
  have ex : Observation.execute p m t c = some (image,stateHash image) := by
    rw [Observation.execute,ite_eq_left checked]
    exact eval_schedule p t c 1023 first checked
  have preserved := Observation.execute_preserves p m t c ex
  exact ⟨image,by rw [ex,preserved.2],preserved.1,
    schedule_correct p m t c 1023 tick checked exactMode⟩

theorem compare_exact (p : ParProg) (m : Mem) (t : ObserveTarget) (c : ScanoutCert)
    (checked : checkScanoutCert p t c = true) (exactMode : c.tolerance = 0) :
    let ref := evalObservePipe p m t c
    Observation.compare p m t c =
      some ⟨Observation.expected ref t,ref.frameHash,stateHash m⟩ := by
  obtain ⟨out,ex,state,correct⟩ := observe_exact p m t c checked exactMode
  obtain ⟨payload,extra⟩ := correct
  cases t with
  | agentSensorium =>
    simp [Observation.compare,ex,state,payload,guard]
  | humanScanout =>
    obtain ⟨packed,hash⟩ := extra
    rw [payload] at hash
    simp [Observation.compare,ex,state,payload,packed,hash,guard]

end WrelaVerify.Optics
