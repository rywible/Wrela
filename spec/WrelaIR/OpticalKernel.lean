/- Read-only observation kernels. A display row is split into octets,
   each containing three contiguous channel blocks. Right padding is
   zero and never reaches the packed display. -/
import WrelaLang.DeclEval

namespace WrelaIR
open WrelaCore WrelaLang

/-- Pack an `(R, G, B)` triple + alpha `255` into one pure-integer `u32` `RGBA8` word
    for zero-float `copyBufferToTexture` GPU presentation. -/
def packRgba8 (r g b : UInt8) : UInt32 :=
  UInt32.ofNat (r.toNat + g.toNat * 256 + b.toNat * 65536 + 255 * 16777216)

/-- Unpack an `RGB8` byte list `[R, G, B]` from one packed `u32` `RGBA8` word. -/
def unpackRgb8 (w : UInt32) : List UInt8 :=
  let n := w.toNat
  [ UInt8.ofNat (n % 256), UInt8.ofNat ((n / 256) % 256), UInt8.ofNat ((n / 65536) % 256) ]

/-- Extract the 3D integer SDF closure for `shapeName` inside `p` (matching `evalExactFrame`). -/
def resolveObserveSdf (p : TypedDeclProg) (shapeName : String) : Int → Int → Int → Int :=
  let shapeOpt := shapeNamed p shapeName
  match shapeOpt with
  | some sd => evalShapeDecl3D sd
  | none => fun px py pz => min (py + 256) (sphereSdf3D 128 px py pz)

/-- Clamp a perceptual fast-path channel byte `cand` to within `±deltaLsb` of exact byte `ref`
    (verified by `DefectM` syndrome: if `|cand - ref| > deltaLsb`, syndrome fires and falls back
    to exact native resolution `ref`!). -/
def defectMSelectByte (ref cand : UInt8) (deltaLsb : Nat) : UInt8 :=
  let diff := Int.natAbs ((cand.toNat : Int) - (ref.toNat : Int))
  if diff ≤ deltaLsb then cand else ref


def blocksPerRow (width : Nat) := (width+7) / 8

def octetIndex (width x y : Nat) := y * blocksPerRow width + x/8

/-- Every display sample belongs to a channel and pixel. Each group of
    24 holds R[0..7], G[0..7], B[0..7] with no cross-row transform. -/
def channelAddress (width i : Nat) : Nat × Nat × Nat :=
  let group := i / 24
  ((group % blocksPerRow width) * 8 + i%8, group / blocksPerRow width, (i/8)%3)

def displayChannel (sdf : Int → Int → Int → Int) (pose : Pga16Motor)
    (w h delta i : Nat) : UInt8 :=
  let (x,y,c) := channelAddress w i
  if x ≥ w then 0 else
    let (ox,oy,oz) := pose.applyPoint 0 0 (-1024)
    let component := fun (x y : Nat) =>
      let (r,g,b) := shadePixelExactRGB sdf pose ox oy oz w h x y
      if c == 0 then r else if c == 1 then g else b
    let exactByte := component x y
    if delta == 0 then exactByte else defectMSelectByte exactByte (component (x/2*2) (y/2*2)) delta

def sensorChannel (sdf : Int → Int → Int → Int) (pose : Pga16Motor)
    (w h i : Nat) : Int :=
  let (ox,oy,oz) := pose.applyPoint 0 0 (-1024)
  let (r,g,b) := shadePixelExactRGB sdf pose ox oy oz w h (i%w) (i/w)
  ((r.toNat + 2 * g.toNat + b.toNat) / 4 : Int)

def recoverChannel (block : List Int) (lane : Nat) : UInt8 :=
  UInt8.ofNat ((max 0 (min 255 (((fwht8 block)[lane]?.getD 0) / 8))).toNat)

def spectrumPixel (read : Nat → Int) (w i : Nat) : UInt32 :=
  let x := i%w
  let base := 24 * octetIndex w x (i/w)
  let channel := fun (c : Nat) =>
    recoverChannel ((List.range 8).map fun j => read (base + c*8 + j)) (x%8)
  packRgba8 (channel 0) (channel 1) (channel 2)

/-- Authored film entry ABI. Origin, rotor, film position and extent
    are signed words. Wrela computes the projection and packs low-byte
    red, green and blue. No visual decision is delegated to a host. -/
def filmStep (p : TypedDeclProg) (s : String) :=
  p.steps.find? (·.name == s ++ "_pixel")

def filmSignature (st : TypedStepDecl) :=
  st.retTy == .i32 && st.params.length ≥ 11 &&
  (st.params.take 11).all (·.2 == .i32) &&
  (if st.snapshot then
    st.params.length > 11 && (st.params.drop 11).all (fun
      | (_, .idx _) => true
      | _ => false)
   else st.params.length == 11)

def filmArgs (pose : Pga16Motor) (w h x y : Nat) : List Int :=
  let (ox,oy,oz) := pose.applyPoint 0 0 (-1024)
  [ox,oy,oz,pose.b23,pose.b31,pose.b12,pose.s,x,y,w,h]

def filmWord (prog : TypedDeclProg) (layout : SoaLayout) (m : Mem)
    (st : TypedStepDecl) (pose : Pga16Motor) (w h x y : Nat) : Nat :=
  let types := prog.raw.items.filterMap fun | .typeDecl d => some d | _ => none
  -- The only extra arguments are zero-valued witnesses of nonempty
  -- index domains. A shader cannot select its own storage or see a
  -- sensor packet, live port, the previous display or the scratch area.
  let m : Mem := {state := m.state, input := .empty, output := .empty,
                  table := .empty, evalSeg := .empty, scratch := .empty}
  let args := (filmArgs pose w h x y).map DeclVal.intV ++
              List.replicate (st.params.length - 11) (.intV 0)
  let ctx : EvalCtx := {prog,types,lay := layout,mPrev := m,
                        locals := (st.params.map Prod.fst).zip args}
  ((evalTypedExpr 512 ctx m st.body).1.asInt % 16777216).toNat

def filmSample (prog : TypedDeclProg) (lay : SoaLayout) (m : Mem)
    (s : String) (pose : Pga16Motor) (w h i : Nat) (sensor : Bool) : Int :=
  let (x,y,c) := if sensor then (i%w,i/w,0) else channelAddress w i
  if x ≥ w then 0 else
  match filmStep prog s with
  | none => 0  -- rejected by the stage checker
  | some st =>
    let pixel := filmWord prog lay m st pose w h x y
    if sensor then ((pixel%256 + 2*(pixel/256%256) + pixel/65536%256)/4 : Nat)
    else ((pixel/(256^c))%256 : Nat)

inductive PixelJob where
  | film (shapeName : String) (pose : Pga16Motor) (w h : Nat) (sensor : Bool)
  | luma (shapeName : String) (pose : Pga16Motor) (w h : Nat)
  | color (shapeName : String) (pose : Pga16Motor) (w h delta : Nat)
  | decode (coefficients : String) (w : Nat)
  deriving Repr, DecidableEq

def sampleJob (prog : TypedDeclProg) (layout : SoaLayout)
    (m : Mem) (i : Nat) : PixelJob → Int
  | .film s pose w h sensor => filmSample prog layout m s pose w h i sensor
  | .luma s pose w h => sensorChannel (resolveObserveSdf prog s) pose w h i
  | .color s pose w h delta => (displayChannel (resolveObserveSdf prog s) pose w h delta i).toNat
  | .decode coeffs w =>
    let read := fun j => fromTwosComp .i32 (readColU32 layout m coeffs j)
    (spectrumPixel read w i).toNat

end WrelaIR
