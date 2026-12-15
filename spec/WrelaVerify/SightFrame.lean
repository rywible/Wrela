import WrelaVerify.SightRay

/- The comparison quantifies every pixel and uses the scene resolved
   by each actual observation schedule. Source states may differ. -/
namespace WrelaVerify.Sight
open WrelaCore WrelaLang WrelaIR

structure Conflict where
  index : Nat
  direction : Point
  point : Point

def checkRays (f g : Scene) (o : Point) (n : Nat) (dir : Nat → Point) : Option Conflict :=
  (List.range n).findSome? fun i =>
    let d := dir i
    let u := normalize d.1 d.2.1 d.2.2
    (difference f g o u).map fun p => ⟨i,u,p⟩

variable {f g : Scene} {o : Point} {n : Nat} {dir : Nat → Point}

theorem ray (ok : checkRays f g o n dir = none) (i : Nat) (hi : i < n)
    (h y : Nat) : rayColor f o (dir i) h y = rayColor g o (dir i) h y := by
  have a := List.findSome?_eq_none_iff.mp ok i (List.mem_range.mpr hi)
  apply color
  exact Option.map_eq_none_iff.mp a

def pixel (pose : Pga16Motor) (w h i : Nat) :=
  pose.rotateDir (Film.horizontal w (i%w)) (Film.vertical h (i/w)) 256

def frameFault (f g : Scene) (pose : Pga16Motor) (w h : Nat) :=
  checkRays f g (pose.applyPoint 0 0 (-1024)) (w*h) (pixel pose w h)

theorem pixel_exact (pose : Pga16Motor) (w h : Nat) (ok : frameFault f g pose w h = none)
    (i : Nat) (hi : i < w*h) :
    Optics.exactPoint f pose w h (i%w) (i/w) = Optics.exactPoint g pose w h (i%w) (i/w) := by
  exact ray ok i hi h (i/w)

def compose (w h : Nat) (bytes : List UInt8) : ObserveFrameResult :=
  ⟨w,h,bytes,mapRgb packRgba8 bytes,
   evalFwhtVec (mapRgb (fun r g b => ((r.toNat + 2 * g.toNat + b.toNat) / 4 : Int)) bytes),
   fnv1a64 bytes⟩

theorem frame (pose : Pga16Motor) (w h : Nat) (ok : frameFault f g pose w h = none) :
    evalObserveWithSdf f pose w h 0 = evalObserveWithSdf g pose w h 0 := by
  have pixels : Optics.exactColors f pose w h = Optics.exactColors g pose w h :=
    List.map_congr_left fun i hi => pixel_exact pose w h ok i (List.mem_range.mp hi)
  have rgb := (Optics.reference_rgb f pose w h).trans
    ((congrArg (List.flatMap Optics.triplet) pixels).trans (Optics.reference_rgb g pose w h).symm)
  exact congrArg (compose w h) rgb

def scene (p : ParProg) (t : ObserveTarget) := resolveObserveSdf p.prog t.shapeName

def checkPair (p q : ParProg) (t : ObserveTarget) (c : ScanoutCert) : Bool :=
  checkScanoutCert p t c && checkScanoutCert q t c && c.tolerance == 0 &&
    (frameFault (scene p t) (scene q t) t.pose t.width t.height).isNone

theorem equal_frames {p q : ParProg} {t : ObserveTarget} {c : ScanoutCert}
    (ok : checkPair p q t c) (a b : Mem) : evalObservePipe p a t c = evalObservePipe q b t c := by
  simp only [checkPair,Bool.and_eq_true,beq_iff_eq,Option.isNone_iff_eq_none] at ok
  change evalObserveWithSdf (scene p t) _ _ _ c.tolerance =
    evalObserveWithSdf (scene q t) _ _ _ c.tolerance
  rw [ok.1.2]
  exact frame _ _ _ ok.2

/-- Both certified programs actually execute. Their committed states
    remain unchanged even when the initial memories differ. -/
theorem executed {p q : ParProg} {t : ObserveTarget} {c : ScanoutCert}
    (ok : checkPair p q t c) (a b : Mem) :
    ∃ left right,
      Observation.execute p a t c = some (left,stateHash a) ∧
      Observation.execute q b t c = some (right,stateHash b) ∧
      left.state = a.state ∧ right.state = b.state ∧
      Observation.readback p.layout left t = Observation.readback q.layout right t ∧
      (evalObservePipe p a t c).frameHash = (evalObservePipe q b t c).frameHash ∧
      (evalObservePipe p a t c).rgbaPacked = (evalObservePipe q b t c).rgbaPacked ∧
      (evalObservePipe p a t c).whtTiles = (evalObservePipe q b t c).whtTiles := by
  have eq := equal_frames ok a b
  simp only [checkPair,Bool.and_eq_true,beq_iff_eq] at ok
  obtain ⟨⟨⟨first,second⟩,zero⟩,_⟩ := ok
  obtain ⟨left,le,ls,lc⟩ := Optics.observe_exact p a t c first zero
  obtain ⟨right,re,rs,rc⟩ := Optics.observe_exact q b t c second zero
  exact ⟨left,right,le,re,ls,rs,
    lc.1.trans ((congrArg (fun r => Observation.expected r t) eq).trans rc.1.symm),
    congrArg ObserveFrameResult.frameHash eq,congrArg ObserveFrameResult.rgbaPacked eq,
    congrArg ObserveFrameResult.whtTiles eq⟩

end WrelaVerify.Sight
