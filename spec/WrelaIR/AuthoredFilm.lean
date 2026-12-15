/- A Wrela-authored first sample map. The public observation boundary,
   exact Walsh transform, padded octets and packer remain those of
   ObservePipe. Neither a color framebuffer nor a material selection
   may enter an agent's memory. -/
import WrelaIR.ObserveRows

namespace WrelaIR.AuthoredFilm
open WrelaLang WrelaCore

def isSensor : ObserveTarget → Bool
  | .agentSensorium .. => true
  | .humanScanout .. => false

def stateBytes (p : ParProg) (t : ObserveTarget) : Nat :=
  if (filmStep p.prog t.shapeName).any (·.snapshot) then p.layout.memLayout.stateBytes else 0

/-- The public row workspace retains its own page budget. The immutable
    state image, if needed, begins on the following page. -/
def rowPages (t : ObserveTarget) : Nat :=
  (8 * blocksPerRow t.width * (if isSensor t then 8 else 16) + 65535) / 65536

def stateOffset (p : ParProg) (t : ObserveTarget) : Nat :=
  if stateBytes p t == 0 then 0 else rowPages t * 65536

def stages (t : ObserveTarget) (c : ScanoutCert) :=
  let job := PixelJob.film t.shapeName t.pose t.width t.height (isSensor t)
  ObserveStage.map (.grid2d t.rowSamples t.height) [] (sampleCol t) job ::
    (observationStages t c).drop 1

def program (p : ParProg) (t : ObserveTarget) (c : ScanoutCert) : ParProg :=
  {p with stmts := (stages t c).map ObserveStage.emit}

-- The original plan is checked as well. This adds a new certificate
-- obligation for a concrete first-stage substitution, without changing
-- the pre-existing theorem about the fixed shape shader.
def check (base actual : ParProg) (t : ObserveTarget) (c : ScanoutCert) : Bool :=
  checkObservationBounds actual t c &&
  (checkScanoutCert base t c && c.defectEps == 0 && c.deltaLsb == 0 &&
   (filmStep actual.prog t.shapeName).any filmSignature &&
   decide (actual.layout = observeLayout actual.layout t) &&
   decide (actual.stmts.map observeStage? = (stages t c).map some) &&
   actual.prog == base.prog && decide (actual.layout = base.layout) &&
   (stateBytes actual t == 0 ||
    (buildSoaLayout actual.prog).any (fun lay => decide (actual.layout = observeLayout lay t))))

def accepted (p : ParProg) (t : ObserveTarget) (c : ScanoutCert) :=
  check p (program p t c) t c

def rgb (p : ParProg) (m : Mem) (t : ObserveTarget) (st : TypedStepDecl)
    (first count : Nat) : List UInt8 :=
  (List.range' first count).flatMap fun y =>
    (List.range t.width).flatMap fun x =>
      let word := filmWord p.prog p.layout m st t.pose t.width t.height x y
      [UInt8.ofNat word, UInt8.ofNat (word / 256), UInt8.ofNat (word / 65536)]

/-- Each contiguous strip owns its own closure tree. Its input
    snapshot stays immutable. The two reference traversals remain
    independent, and both produce the original row order. -/
@[noinline] private def batch {α : Type} (make : Unit → FilmPlan)
    (f : FilmPlan → Nat → α) (ys : List Nat) : List α :=
  let sheet := make ()
  ys.map (f sheet)

private def rows {α : Type} (make : Unit → FilmPlan)
    (f : FilmPlan → Nat → α) : Nat → List Nat → List α
  | 0, ys => batch make f ys
  | n+1, ys =>
    if ys.length < 4 then batch make f ys
    else
      let k := ys.length / 2
      let left := Task.spawn fun _ => rows make f n (ys.take k)
      let right := rows make f n (ys.drop k)
      left.get ++ right

private theorem rows_eq {α : Type} (make : Unit → FilmPlan) (f : FilmPlan → Nat → α)
    (n : Nat) (ys : List Nat) : rows make f n ys = ys.map (f (make ())) := by
  induction n generalizing ys with
  | zero => rfl
  | succ n ih =>
    rw [rows]
    split
    · rfl
    · dsimp only [Task.spawn]
      rw [ih, ih, ← List.map_append, List.take_append_drop]

private def rgbRows (p : ParProg) (m : Mem) (t : ObserveTarget) (st : TypedStepDecl)
    (first count : Nat) : List UInt8 :=
  let row := fun (plan : FilmPlan) y =>
    (List.range t.width).flatMap fun x =>
      let word := plan.read x y
      [UInt8.ofNat word, UInt8.ofNat (word / 256), UInt8.ofNat (word / 65536)]
  let make := fun _ : Unit => prepareFilm p.prog p.layout m st t.pose t.width t.height
  (rows make row 3 (List.range' first count)).flatten

@[csimp] theorem rgbRows_eq : rgb = rgbRows := by
  funext p m t st first count
  unfold rgbRows
  dsimp only
  simp only [rows_eq,prepareFilm_exact]
  rfl

/-- The authored first-stage substitution does not get a state effect.
    This establishes the memory invariant of the actual ParIR execution.
    It says nothing about an external shader implementation. -/
theorem readOnly (base p : ParProg) (t : ObserveTarget) (c : ScanoutCert)
    (h : check base p t c = true) (m out : Mem) (hash : BitVec 64)
    (run : evalParIR p m = some (out,hash)) :
    out.state = m.state ∧ hash = stateHash m :=
  observationBounds_readOnly_stateHash p m out hash t c (Bool.and_eq_true_iff.mp h).1 run

/-- Split on any row of the integer Wrela film with no boundary overlap. -/
theorem rgb_join (p : ParProg) (m : Mem) (t : ObserveTarget) (st : TypedStepDecl)
    (first left right : Nat) :
    rgb p m t st first (left+right) =
      rgb p m t st first left ++ rgb p m t st (first+left) right := by
  unfold rgb
  rw [← List.flatMap_append, List.range'_append_1]

def strip (p : ParProg) (m : Mem) (t : ObserveTarget) (c : ScanoutCert)
    (first count : Nat) : Option ByteArray := do
  guard (accepted p t c && !isSensor t && count > 0 &&
         first+count ≤ t.height && count*t.width ≤ 262144)
  let st ← filmStep p.prog t.shapeName
  return ofBytesList (rgb p m t st first count)

def reference (p : ParProg) (m : Mem) (t : ObserveTarget) (st : TypedStepDecl) :
    ObserveFrameResult :=
  let pixels := rgb p m t st 0 t.height
  let luma := mapRgb (fun r g b => ((r.toNat+2*g.toNat+b.toNat)/4 : Int)) pixels
  ⟨t.width,t.height,pixels,mapRgb packRgba8 pixels,evalFwhtVec luma,fnv1a64 pixels⟩

def compare (p : ParProg) (m : Mem) (t : ObserveTarget) (c : ScanoutCert) :
    Option Observation.Receipt := do
  let plan := program p t c
  guard (check p plan t c)
  let st ← filmStep p.prog t.shapeName
  let (out,digest) ← evalParIR plan (Observation.work plan m)
  let actual := Observation.readback plan.layout out t
  let ref := reference p m t st
  guard (out.state == m.state && digest == stateHash m && actual == Observation.expected ref t)
  if !isSensor t then
    guard (Observation.rgba plan.layout out t == ref.rgbaPacked &&
           fnv1a64 (byteList actual) == ref.frameHash)
  return ⟨actual,ref.frameHash,digest⟩

end WrelaIR.AuthoredFilm
