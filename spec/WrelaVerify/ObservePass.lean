/- Relate the ordered folds in evalParStmt to the contents of each
   observation segment. In particular the display reads the newly
   committed spectrum, never the entering snapshot. -/
import WrelaVerify.ObserveMemory

namespace WrelaVerify.Optics
open WrelaIR WrelaLang WrelaCore

def runStage (p : ParProg) (f tick : Nat) (mp : Mem) (m : Mem) (stage : ObserveStage) : Mem :=
  (evalParStmt (f+1) p tick mp m stage.emit).2

private theorem map_fold (p : ParProg) (m0 : Mem) (out : ColRef) (job : PixelJob)
    (s : Segment) (read : Nat → Int)
    (col : WordColumn p.layout out.colPrefix s)
    (ty : out.ty = .i32 ∨ out.ty = .u32)
    (different : Segment.scratch ≠ s)
    (locality : ∀ m, getSeg m .scratch = getSeg m0 .scratch →
      ∀ i, sampleJob p.prog p.layout m i job = read i)
    (m : Mem) (eq : getSeg m .scratch = getSeg m0 .scratch) (start len : Nat) :
    (List.range' start len).foldl (fun cm i =>
        writeSoaVal 16 p.types p.layout cm out.colPrefix out.ty i
          (.intV (sampleJob p.prog p.layout cm i job))) m =
      fill s ((List.range' start len).map read) m start := by
  induction len generalizing start m with
  | zero => rfl
  | succ len ih =>
    rw [List.range'_succ,List.foldl_cons,List.map_cons,fill_cons,locality _ eq,write_scalar _ col _ ty]
    exact ih _ ((put_other _ _ _ _ _ different).trans eq) _

theorem stage_map (p : ParProg) (f tick : Nat) (mp m : Mem) (dom : SpaceKind)
    (ins : List ColRef) (out : ColRef) (job : PixelJob) (s : Segment) (read : Nat → Int)
    (col : WordColumn p.layout out.colPrefix s)
    (ty : out.ty = .i32 ∨ out.ty = .u32)
    (different : Segment.scratch ≠ s)
    (locality : ∀ m', getSeg m' .scratch = getSeg m .scratch →
      ∀ i, sampleJob p.prog p.layout m' i job = read i) :
    runStage p f tick mp m (.map dom ins out job) =
      fill s ((List.range (spaceCard dom)).map read) m := by
  have eq := map_fold p m out job s read col ty different locality m rfl 0 (spaceCard dom)
  rw [← List.range_eq_range'] at eq
  exact eq

private theorem linear_fold (p : ParProg) (out : ColRef)
    (col : WordColumn p.layout out.colPrefix .scratch)
    (xs : List Int) (valid : ∀ v ∈ xs, Coeff v) (m : Mem) (start : Nat) :
    (xs.foldl (fun (cm,i) z =>
      (writeSoaVal 16 p.types p.layout cm out.colPrefix .i32 i
        (.intV (maskDeclInt .i32 z)),i+1)) (m,start)).1 =
      fill .scratch xs m start := by
  induction xs generalizing start m with
  | nil => rfl
  | cons x xs ih =>
    rw [List.foldl_cons,fill_cons,mask_coeff x (valid x (by simp))]
    simp only [write_scalar p.types col .i32 (Or.inl rfl) m start x]
    exact ih (fun v h => valid v (List.mem_cons_of_mem x h)) _ _

theorem stage_transform (p : ParProg) (f tick : Nat) (mp m : Mem)
    (target : ObserveTarget)
    (src : WordColumn p.layout (sampleCol target).colPrefix .evalSeg)
    (dst : WordColumn p.layout (spectrumCol target).colPrefix .scratch)
    (xs : List Int) (size : xs.length = target.samples) (valid : ∀ v ∈ xs, Sample v)
    (actual : raw m .evalSeg = xs.flatMap word) :
    runStage p f tick mp m (.transform (sampleCol target) (spectrumCol target)) =
      fill .scratch (evalFwhtVec xs) m := by
  have signed : ∀ v ∈ xs, Coeff v := by
    intro v h
    have ok := valid v h
    unfold Sample at ok
    unfold Coeff; omega
  have eq := read_values p.types src m _ xs size signed actual
  have step := linear_fold p (spectrumCol target) dst (evalFwhtVec xs) (walsh_range _ valid) m 0
  rw [← eq] at step
  rw [← eq]
  exact step

theorem stage_display (p : ParProg) (f tick : Nat) (mp m : Mem) (t : ObserveTarget)
    (w h : Nat) (src : WordColumn p.layout (spectrumCol t).colPrefix .scratch)
    (dst : WordColumn p.layout (displayCol t).colPrefix .output) :
    let read := fun i => fromTwosComp .i32 (readColU32 p.layout m (spectrumCol t).colPrefix i)
    runStage p f tick mp m (.map (.grid2d w h) [spectrumCol t] (displayCol t)
      (.decode (spectrumCol t).colPrefix w)) =
      fill .output ((List.range (w*h)).map fun i => (spectrumPixel read w i).toNat) m := by
  intro read
  apply stage_map p f tick mp m _ _ _ _ .output
    (fun i => (spectrumPixel read w i).toNat) dst (Or.inr rfl) (by decide)
  intro m' eq i
  simp only [sampleJob,read,read_current src m m' eq]

structure Storage (p : ParProg) (t : ObserveTarget) (m : Mem) : Prop where
  samples : WordColumn p.layout (sampleCol t).colPrefix .evalSeg
  spectrum : WordColumn p.layout (spectrumCol t).colPrefix .scratch
  samplesFit : (raw m .evalSeg).length = t.samples*4
  scratchFit : (raw m .scratch).length = t.samples*4
  outputFit : (raw m .output).length = t.displayPixels*4

theorem storage (p : ParProg) (t : ObserveTarget) (m : Mem)
    (eq : p.layout = observeLayout p.layout t) :
    Storage p t (Observation.work p m) := by
  constructor
  · apply observation_column
    rw [eq]; cases t <;> rfl
  · apply observation_column
    rw [eq]; cases t <;> rfl
  · change (byteList (zeroBytes p.layout.memLayout.evalBytes)).length = _
    rw [eq,zeroBytes,byteList_ofBytesList,List.length_replicate]; rfl
  · change (byteList (zeroBytes p.layout.memLayout.scratchBytes)).length = _
    rw [eq,zeroBytes,byteList_ofBytesList,List.length_replicate]; rfl
  · change (byteList (zeroBytes p.layout.memLayout.outputBytes)).length = _
    rw [eq,zeroBytes,byteList_ofBytesList,List.length_replicate]; rfl

def capture (p : ParProg) (t : ObserveTarget) (f tick : Nat) (m : Mem) (job : PixelJob) : Mem :=
  let sampled := runStage p f tick m m (.map (.grid2d t.rowSamples t.height) [] (sampleCol t) job)
  runStage p f tick m sampled (.transform (sampleCol t) (spectrumCol t))

theorem capture_exact (p : ParProg) (t : ObserveTarget) (f tick : Nat) (m : Mem)
    (job : PixelJob) (store : Storage p t m) (sample : Nat → Int)
    (independent : ∀ m' i, sampleJob p.prog p.layout m' i job = sample i)
    (valid : ∀ v ∈ (List.range t.samples).map sample, Sample v) :
    raw (capture p t f tick m job) .scratch =
      (evalFwhtVec ((List.range t.samples).map sample)).flatMap word ∧
    getSeg (capture p t f tick m job) .output = getSeg m .output := by
  let xs := (List.range t.samples).map sample
  have size : xs.length = t.samples := by simp [xs]
  have sampled := stage_map p f tick m m (.grid2d t.rowSamples t.height) [] (sampleCol t) job
    .evalSeg sample store.samples (Or.inl rfl) (by decide) (fun x _ => independent x)
  change _ = fill .evalSeg xs m at sampled
  have actual := fill_full .evalSeg xs m (size.symm ▸ store.samplesFit)
  rw [capture,sampled,stage_transform _ _ _ _ _ _ store.samples store.spectrum xs size valid actual]
  constructor
  · apply fill_full
    rw [length_evalFwhtVec,size,raw,fill_other _ _ _ _ _ (by decide)]
    exact store.scratchFit
  · rw [fill_other _ _ _ _ _ (by decide),fill_other _ _ _ _ _ (by decide)]

def showImage (p : ParProg) (t : ObserveTarget) (f tick : Nat) (mp m : Mem) : Mem :=
  runStage p f tick mp m (.map (.grid2d t.width t.height) [spectrumCol t] (displayCol t)
    (.decode (spectrumCol t).colPrefix t.width))

theorem stage_readback (p : ParProg) (t : ObserveTarget) (f tick : Nat) (mp m : Mem)
    (src : WordColumn p.layout (spectrumCol t).colPrefix .scratch)
    (dst : WordColumn p.layout (displayCol t).colPrefix .output)
    (display : t.displayPixels = t.width*t.height)
    (fits : (raw m .output).length = t.displayPixels*4) :
    let read := fun i => fromTwosComp .i32 (readColU32 p.layout m (spectrumCol t).colPrefix i)
    Observation.rgba p.layout (showImage p t f tick mp m) t =
      ((List.range (t.width*t.height)).map (spectrumPixel read t.width)) := by
  intro read
  let xs := (List.range (t.width*t.height)).map (spectrumPixel read t.width)
  have size : xs.length = t.displayPixels := by simp [xs,display]
  let bytes := xs.map (fun v => (v.toNat : Int))
  have packed := read_packed dst _ xs (fill_full .output bytes m
    (by simp only [bytes,List.length_map,size,fits]))
  rw [size] at packed
  rw [showImage,stage_display _ _ _ _ _ _ _ _ src dst,Observation.rgba]
  have eq : bytes = ((List.range (t.width*t.height)).map
      fun i => ((spectrumPixel read t.width i).toNat : Int)) := by
    unfold bytes xs
    rw [List.map_map]
    rfl
  rw [eq] at packed
  exact packed

end WrelaVerify.Optics
