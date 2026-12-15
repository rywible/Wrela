import WrelaVerify.SightEnergy
import WrelaVerify.TwinTrack
import WrelaBackends.Scanout
import Lean.Data.Json

namespace WrelaSpec.SightReport
open Lean (Json toJson)
open WrelaVerify.Sight WrelaCore WrelaLang WrelaIR

def point (p : Point) := toJson [p.1,p.2.1,p.2.2]

def conflict (f g : Scene) (o : Point) (stage : String) (x y : Nat) (c : Conflict)
    (fields : List (String × Json) := []) : Json :=
  let d := c.direction
  let march := raymarchTracePoints f o.1 o.2.1 o.2.2 d.1 d.2.1 d.2.2 32 0
  Json.mkObj (fields ++ [
    ("stage",toJson stage),("pixel",toJson [x,y]),("direction",point d),("point",point c.point),
    ("read",toJson (if march.contains c.point then "march" else "normal")),
    ("distances",toJson [atPoint f c.point,atPoint g c.point]),
    ("depths",toJson [hit f o d,hit g o d])])

private def explain (v : View) (p q : ParProg) : Json := Id.run do
  let fail := fun (why : String) => Json.mkObj [("stage",toJson why)]
  if !v.valid p then return fail "first ScanoutCert"
  if !v.valid q then return fail "second ScanoutCert"
  if !changed v p q then return fail "unchanged witness"
  let f := v.surface p
  let g := v.surface q
  if let some z := difference f g v.eye v.lens.aim then
    return conflict f g v.eye "central depth" 0 0 ⟨0,v.lens.aim,z⟩
  if let some (k,m) := pageFault f g v.eye v.lens then
    let tile := Film.tile v.lens.spacing k
    return conflict f g v.eye "optical page" (tile.x+m.index) tile.y m
      [("page",toJson k),("lane",toJson m.index),("film",toJson tile.extent)]
  if let some m := frameFault f g v.pose v.width v.height then
    return conflict f g v.eye "scanout" (m.index%v.width) (m.index/v.width) m
  return fail "unresolved"

def hardwareRange (v : View) (p : ParProg) :=
  [false,true].all fun sensor =>
    (WrelaBackends.emitScanout (v.pipe p sensor) (v.target sensor) v.cert).isSome

open WrelaVerify.Projection (ownerCount)

structure Snapshot (n : Nat) where
  source : ByteArray
  program : ParProg
  ledger : Thunk Bool
  paid : ledger.get = physical program
  track : WrelaVerify.Twin.Track program.prog program.layout n

def snapshot (src : ByteArray) (p : ParProg) (n : Nat) : Snapshot n :=
  ⟨src,p,Thunk.mk (fun _ => physical p),rfl,WrelaVerify.Twin.trackAt p.prog p.layout n⟩

private def historyReport {n : Nat} (a b : Snapshot n) (paired : Bool) (owner : Option Nat) :
    Option Json × Json := Id.run do
  let p := a.program
  let some i := owner | return (none,Json.null)
  let fail := fun (why : String) => (some (Json.mkObj [("stage",toJson why)]),Json.null)
  if !paired then return fail "controller"
  if i ≥ ownerCount p.prog p.layout then return fail "owner"
  let k := WrelaVerify.Twin.compare a.track b.track i
  let fault := if k == n then none else
    some (Json.mkObj [("stage",toJson "delivery"),("tick",toJson (k+1))])
  return (fault,Json.mkObj [
    ("owner",toJson i),("requested",toJson n),("matched",toJson k),
    ("prefixTheorem",toJson (toString ``WrelaVerify.Twin.exact_prefix)),
    ("privateTheorem",toJson (toString ``WrelaVerify.Twin.replay)),
    ("comparisonTheorem",toJson (toString ``WrelaVerify.Twin.compare_exact)),
    ("scope",toJson "source schedules from initialization through matched deliveries, no external input")])

def report {n : Nat} (v : View) (a b : Snapshot n) (owner : Option Nat) : Json :=
  let p := a.program
  let q := b.program
  let req := owner.map (·,n)
  let supported := hardwareRange v p && hardwareRange v q
  let optical := supported && certify v p q
  let paired := (optical || req.isSome) && WrelaVerify.Twin.certify p.prog q.prog p.layout q.layout
  let (fault,history) := historyReport a b paired owner
  let proved := optical && fault.isNone
  let noDrift := optical && a.ledger.get && b.ledger.get
  let f := v.surface p
  let g := v.surface q
  let reason := if optical then fault.getD Json.null else if supported then explain v p q
    else Json.mkObj [("stage",toJson "shape, camera or exact scanout bounds")]
  Json.mkObj [
    ("ok",toJson proved), ("proved",toJson proved),("firstConflict",reason),
    ("sourceHashes",toJson [(stateHashBytes a.source).toNat,(stateHashBytes b.source).toNat]),
    ("shape",toJson v.name), ("width",toJson v.width),("height",toJson v.height),
    ("camera",toJson [v.pose.tx,v.pose.ty,v.pose.tz]),("eye",point v.eye), ("gaze",toJson [v.lens.yaw,v.lens.pitch,v.lens.spacing]),
    ("pages",toJson (Film.pages v.lens.spacing)),("aperture",toJson (gridSize v.lens.spacing)),
    ("witness",point v.witness),("distances",toJson [atPoint f v.witness,atPoint g v.witness]),
    ("centralDepths",toJson [hit f v.eye v.lens.aim,hit g v.eye v.lens.aim]),
    ("opticsProved",toJson optical),("history",history),("historyRequest",toJson req),
    ("owners",toJson (ownerCount p.prog p.layout)),
    ("controllerTheorem",if paired then toJson (toString ``WrelaVerify.Twin.history) else Json.null),
    ("scanoutSupported",toJson supported), ("hardwareExecuted",toJson false),
    ("ledgerTheorem",if noDrift then toJson (toString ``energy) else Json.null),
    ("ownerDriftMj",if noDrift then toJson (0 : Int) else Json.null),
    ("scope",toJson "two exact read-only schedules and all sensor pages at the stated pose"),
    ("theorems",if optical then toJson [toString ``distinct, toString ``scanout,
      toString ``fovea, toString ``observation_step] else Json.null)]

end WrelaSpec.SightReport
