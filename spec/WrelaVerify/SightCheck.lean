import WrelaVerify.SightPages

/- A certificate is for two linked programs, one precise pose and
   aperture, and an actual geometry change. No output hashes enter
   the hypothesis. -/
namespace WrelaVerify.Sight
open WrelaLang WrelaIR WrelaCore

structure View where
  name : String
  pose : Pga16Motor
  width : Nat
  height : Nat
  lens : Lens
  witness : Point

def View.eye (v : View) := v.pose.applyPoint 0 0 (-1024)

def View.target (v : View) (sensor : Bool) :=
  if sensor then ObserveTarget.agentSensorium 0 v.name v.pose v.width v.height 8
  else ObserveTarget.humanScanout v.name v.pose v.width v.height 8 0

def View.cert (v : View) : ScanoutCert :=
  ⟨v.width,v.height,8,observeTileSramBytes 8,0,0,32,1⟩

def View.pipe (v : View) (p : ParProg) (sensor : Bool) :=
  buildObservePipe p (v.target sensor) v.cert

def View.surface (v : View) (p : ParProg) := resolveObserveSdf p.prog v.name

def View.valid (v : View) (p : ParProg) :=
  (shapeNamed p.prog v.name).isSome &&
  checkScanoutCert (v.pipe p false) (v.target false) v.cert &&
  checkScanoutCert (v.pipe p true) (v.target true) v.cert

def changed (v : View) (p q : ParProg) :=
  atPoint (v.surface p) v.witness != atPoint (v.surface q) v.witness

def certify (v : View) (p q : ParProg) : Bool :=
  let f := v.surface p
  let g := v.surface q
  v.valid p && v.valid q && changed v p q &&
    (difference f g v.eye v.lens.aim).isNone &&
    (pageFault f g v.eye v.lens).isNone &&
    (frameFault f g v.pose v.width v.height).isNone

variable {v : View} {p q : ParProg}

theorem distinct (ok : certify v p q) :
    atPoint (v.surface p) v.witness ≠ atPoint (v.surface q) v.witness := by
  simp only [certify,changed,Bool.and_eq_true,bne_iff_ne] at ok
  exact ok.1.1.1.2

theorem pair (ok : certify v p q) (sensor : Bool) :
    checkPair (v.pipe p sensor) (v.pipe q sensor) (v.target sensor) v.cert := by
  simp only [certify,View.valid,Bool.and_eq_true] at ok
  obtain ⟨⟨⟨⟨⟨⟨⟨_,left⟩,ls⟩,⟨⟨_,right⟩,rs⟩⟩,_⟩,_⟩,_⟩,same⟩ := ok
  simp only [checkPair,Bool.and_eq_true]
  cases sensor
  · exact ⟨⟨⟨left,right⟩,rfl⟩,same⟩
  · exact ⟨⟨⟨ls,rs⟩,rfl⟩,same⟩

theorem scanout (ok : certify v p q) (sensor : Bool) (a b : Mem) :
    let x := v.pipe p sensor
    let y := v.pipe q sensor
    let t := v.target sensor
    ∃ left right,
      Observation.execute x a t v.cert = some (left,stateHash a) ∧
      Observation.execute y b t v.cert = some (right,stateHash b) ∧
      left.state = a.state ∧ right.state = b.state ∧
      Observation.readback x.layout left t = Observation.readback y.layout right t ∧
      (evalObservePipe x a t v.cert).frameHash = (evalObservePipe y b t v.cert).frameHash ∧
      (evalObservePipe x a t v.cert).rgbaPacked = (evalObservePipe y b t v.cert).rgbaPacked ∧
      (evalObservePipe x a t v.cert).whtTiles = (evalObservePipe y b t v.cert).whtTiles :=
  executed (pair ok sensor) a b

theorem fovea (ok : certify v p q) :
    hit (v.surface p) v.eye v.lens.aim = hit (v.surface q) v.eye v.lens.aim ∧
    ∀ k : Int, sample (v.surface p) v.eye v.lens k = sample (v.surface q) v.eye v.lens k ∧
      bands (sample (v.surface p) v.eye v.lens k) = bands (sample (v.surface q) v.eye v.lens k) := by
  simp only [certify,Bool.and_eq_true,Option.isNone_iff_eq_none] at ok
  exact ⟨depth ok.1.1.2,fun k => ⟨pages ok.1.2 k,coefficients ok.1.2 k⟩⟩

theorem observation_step (ok : certify v p q)
    (sp : Span) (ty : DeclTy) (clk : ClockId) (sc : BlanketScope)
    (tail : List TypedExpr) (shape : DeclVal) (k : Int) :
    let args := TypedExpr.var sp ty clk sc v.name :: tail
    let vals := [shape,DeclVal.vec3V v.eye.1 v.eye.2.1 v.eye.2.2,
                 DeclVal.vec3V v.lens.yaw v.lens.pitch v.lens.spacing,DeclVal.intV k]
    ∃ xs, evalIntrinsic p.prog (.fiber8 .i16) "sdf_luma8" args vals = some (.fiber8V xs) ∧
          evalIntrinsic q.prog (.fiber8 .i16) "sdf_luma8" args vals = some (.fiber8V xs) ∧
          ∀ operands, evalIntrinsic p.prog (.fiber8 .i16) "walsh8" operands [.fiber8V xs] =
            evalIntrinsic q.prog (.fiber8 .i16) "walsh8" operands [.fiber8V xs] := by
  have same := (fovea ok).2 k
  simp only [certify,View.valid,Bool.and_eq_true,Option.isSome_iff_exists] at ok
  obtain ⟨_,left⟩ := ok.1.1.1.1.1.1.1
  obtain ⟨_,right⟩ := ok.1.1.1.1.2.1.1
  refine ⟨_,intrinsic left sp ty clk sc tail shape v.eye v.lens k,?_,fun operands => ?_⟩
  · exact (intrinsic right sp ty clk sc tail shape v.eye v.lens k).trans
      (congrArg (fun xs => some (DeclVal.fiber8V xs)) same.1.symm)
  · exact (transform p.prog operands _).trans (transform q.prog operands _).symm

end WrelaVerify.Sight
