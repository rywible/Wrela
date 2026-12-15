import WrelaVerify.SightSensor

/- One accepted check covers every signed cursor. Different ordinals
   cannot mask a mismatched page by repeating another one. -/
namespace WrelaVerify.Sight
open WrelaCore WrelaLang WrelaIR

structure Lens where
  yaw : Int
  pitch : Int
  spacing : Int

def Lens.aim (l : Lens) : Point := (Film.gaze l.yaw,Film.gaze l.pitch,256)

def Lens.directions (l : Lens) (block : Int) : Nat → Point :=
  (Film.tile l.spacing block).direction l.yaw l.pitch

def pageFault (f g : Scene) (o : Point) (l : Lens) : Option (Nat × Conflict) :=
  (List.range (Film.pages l.spacing)).findSome? fun (k : Nat) =>
    (checkRays f g o 8 (l.directions k)).map (k,·)

def sample (f : Scene) (o : Point) (l : Lens) (k : Int) :=
  sensorLuma8 f o.1 o.2.1 o.2.2 l.yaw l.pitch l.spacing k

def bands (xs : List Int) := (fwht8 xs).map (maskDeclInt .i16)

variable {f g : Scene} {o : Point} {l : Lens}

theorem pages (ok : pageFault f g o l = none) (k : Int) :
    sample f o l k = sample g o l k := by
  have a := List.findSome?_eq_none_iff.mp ok _ (List.mem_range.mpr (page_range l.spacing k))
  have page := Option.map_eq_none_iff.mp a
  unfold Lens.directions at page
  rw [page_period] at page
  let tile := Film.tile l.spacing k
  let luma := fun (c : Optics.Color) => ((c.1.toNat + 2 * c.2.1.toNat + c.2.2.toNat) / 4 : Int)
  unfold sample sensorLuma8
  apply List.map_congr_left
  intro j hj
  exact congrArg luma (ray page j (List.mem_range.mp hj) tile.extent tile.y)

theorem coefficients (ok : pageFault f g o l = none) (k : Int) :
    bands (sample f o l k) = bands (sample g o l k) := congrArg bands (pages ok k)

theorem intrinsic {p : TypedDeclProg} {n : String} {sh : ShapeDecl}
    (found : shapeNamed p n = some sh)
    (sp : Span) (ty : DeclTy) (clk : ClockId) (sc : BlanketScope)
    (tail : List TypedExpr) (value : DeclVal) (o : Point) (l : Lens) (k : Int) :
    evalIntrinsic p (.fiber8 .i16) "sdf_luma8" (.var sp ty clk sc n :: tail)
      [value,.vec3V o.1 o.2.1 o.2.2,.vec3V l.yaw l.pitch l.spacing,.intV k] =
        some (.fiber8V (sample (resolveObserveSdf p n) o l k)) := by
  change (match shapeNamed p n with
    | some sh => some (DeclVal.fiber8V (sample (evalShapeDecl3D sh) o l k))
    | none => none) = _
  have choose : resolveObserveSdf p n = evalShapeDecl3D sh := by
    change (match shapeNamed p n with
      | some sd => evalShapeDecl3D sd
      | none => fun px py pz => min (py+256) (sphereSdf3D 128 px py pz)) = _
    rw [found]
  rw [found,choose]

theorem transform (p : TypedDeclProg) (args : List TypedExpr) (xs : List Int) :
    evalIntrinsic p (.fiber8 .i16) "walsh8" args [.fiber8V xs] = some (.fiber8V (bands xs)) := rfl

end WrelaVerify.Sight
