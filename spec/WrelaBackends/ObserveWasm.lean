/- An exact row of an accepted observation. The exported parameter is
   the row number. The four planes are private linear memory, with no
   import or alias into a simulation. The shader and the Wasm instance
   consume the same pose and the same checked optical stages. -/
import WrelaBackends.WordRegion
import WrelaBackends.Scanout

namespace WrelaBackends.ObserveWasm
open WrelaIR WrelaCore WrelaLang WrelaIR.WordRegion

private def samples (sp : Span) (sh : ShapeDecl) (pose : Pga16Motor)
    (w h crop pitch : Nat) (sensor : Bool) : Build Unit := do
  let x ← emit .lane
  let y ← binary .add (← emit (.axis 0)) (← literal crop)
  let u ← quotient (← binary .mul (← binary .sub (← binary .add x x) (← literal (w-1)))
    (← literal 256)) w
  let v ← quotient (← binary .mul (← binary .sub (← literal (h-1)) (← binary .add y y))
    (← literal 256)) h
  let (dx,dy,dz) ← rotateWords pose u v (← literal 256)
  let (ox,oy,oz) := pose.applyPoint 0 0 (-1024)
  let origin := max ox.natAbs (max oy.natAbs oz.natAbs)
  let (miss,r,g,b) ← shadeRay sp sh (← litI ox) (← litI oy) (← litI oz) dx dy dz origin
  let channel := fun (base scale val : Nat) => do
    let gradient ← quotient (← binary .mul y (← literal scale)) h
    emit (.choose miss (← binary .add (← literal base) gradient) val)
  let red ← channel 24 32 r
  let green ← channel 36 48 g
  let blue ← channel 64 96 b
  let values ← if sensor then pure [← luma red green blue] else pure [red,green,blue]
  modify fun graph => {graph with writes := values.zipIdx.map fun (r,i) => (4*pitch*(i+1),r)}

/-- Scratch rows are padded to complete octets. Padding is zero in a
    fresh module and never belongs to a sample store. An output row
    occupies a separate plane, so a partial tail cannot feed a later row. -/
private def transform (pitch : Nat) (sensor : Bool) (fromSpectrum := false) : Build Unit := do
  let start ← binary .shl (← emit .lane) (← literal 3)
  let indices ← (List.range 8).mapM fun k => do binary .add start (← literal k)
  let mut packed := Array.replicate 8 (← literal 4278190080)
  for plane in [:if sensor then 1 else 3] do
    let src := if fromSpectrum then 1 else plane+1
    let input ← indices.mapM fun i => emit (.gather (4*pitch*src) i)
    let spectrum ← if fromSpectrum then pure input.toArray else walshRegisters input.toArray
    if sensor then packed := spectrum
    else
      let decoded ← walshRegisters spectrum
      for k in [:8] do
        let raw ← quotient decoded[k]! 8
        -- A measured image round trip already has byte range. An
        -- externally supplied prediction must be clipped after inversion.
        let sample ← if fromSpectrum then do
            extremum false (← literal 0) (← extremum true (← literal 255) raw)
          else pure raw
        let value ← binary .shl sample (← literal (plane*8))
        packed := packed.set! k (← binary .bor packed[k]! value)
  let stores := indices.zip packed.toList |>.map fun (i,r) => (0,i,r)
  modify fun g => {g with effect := {g.effect with stores}}

private def region (sp : Span) (name : String) (card axes : Nat)
    (body : Build Unit) : Option WordRegion := do
  let .ok ((), g) := body.run {} | none
  some {name,span := sp,card,period := 1,axes,ops := g.ops,writes := g.writes,
        requested := g.requested,effect := g.effect}

private def rowsModule (rows count pages : Nat) (code : List WasmInstrV2) : WasmModV2 :=
  -- An out-of-range row returns failure before touching the old image.
  let bounds := [WasmInstrV2.localGet 0, .i32Const rows, .i32GeU, .ifElse [.i32Const 1,.ret] []]
  { memPages := pages, funcName := "observe", params := [.i32], results := [.i32]
    locals := List.replicate (count+1) .i32
    body := bounds ++ code ++ [.i32Const 0] }

/-- The host supplies exactly sixteen signed coefficients at byte 64
    before each call. A separate 64-byte plane receives the RGBA row. -/
private def lensModule (rows : Nat) : Option WasmModV2 := do
  guard (0 < rows && rows ≤ 8192)
  let inv ← region Span.empty "packet spectrum" 2 0 (transform 16 false true)
  return rowsModule rows inv.ops.length 1 (← WordCode.wasmRowCode inv)

def packetLens (rows : Nat) : Option WasmModV2 := (lensModule rows).filter wfWasmV2

theorem lens_roundtrip {rows : Nat} {m : WasmModV2} (h : packetLens rows = some m) :
    decodeAuditWasmV2 (encodeWasmV2 m) = some m ∧
    passesBinaryAuditV2 (encodeWasmV2 m) = true :=
  decode_encode_wasmV2 m (Option.filter_eq_some_iff.mp h).2

/-- The native bounded camera occupies 28 bytes in the row page, disjoint
    from all row planes and the read-only committed state page. -/
def nativeCameraOffset : Nat := 4096

/-- Separate sealed still profile; the legacy aperture never changes slot. -/
def nativeStillCameraOffset : Nat := 8192

private def cameraWord (offset i : Nat) : List WasmInstrV2 :=
  [.i32Const 0, .i32Load 2 (offset + 4*i)]

private def nativeCameraGate (offset : Nat) : List WasmInstrV2 :=
  let reject := [WasmInstrV2.i32Const 2, .ret]
  let bounds := (List.range 7).flatMap fun i =>
    let limit : Int := Int.ofNat (if i < 3 then eyeLimit else Nat.sqrt rotorLimit)
    cameraWord offset i ++ [.i32Const (-limit), .i32LtS, .ifElse reject []] ++
      cameraWord offset i ++ [.i32Const limit, .i32GtS, .ifElse reject []]
  -- Each rotor component is bounded before multiplication. Their signed
  -- squares sum to at most 4*rotorLimit, checked below the i32 sign bit.
  let sq := fun i => cameraWord offset i ++ cameraWord offset i ++ [WasmInstrV2.i32Mul]
  let norm := sq 3 ++ (List.range 3).flatMap (fun i => sq (i+4) ++ [.i32Add])
  bounds ++ norm ++ [.i32Eqz, .ifElse reject []] ++
    norm ++ [.i32Const (Int.ofNat rotorLimit), .i32GtU, .ifElse reject []]

private def cameraSamples (p : ParProg) (st : TypedStepDecl) (w h crop pitch : Nat) :
    Build Unit := do
  let x ← emit .lane
  let y ← binary .add (← emit (.axis 0)) (← literal crop)
  -- Reserve axes 1..7 specifically for the compiler's own camera
  -- parameters. They are not source storage or dynamic index calls.
  let camera ← (List.range 7).mapM (fun i => emit (.axis (i+1)))
  let (r,g,b) ← FilmCode.lower p st (camera ++ [x,y,← literal w,← literal h])
  modify fun graph => {graph with writes := [r,g,b].zipIdx.map fun (v,i) => (4*pitch*(i+1),v)}

private def bindCamera (offset : Nat) (r : WordRegion) : Option WordRegion := do
  guard (r.axes == 8 && r.holds.isEmpty && r.effect.stores.isEmpty &&
    r.effect.ports.isEmpty && r.effect.stream.isNone && r.effect.guardReg.isNone)
  let rename := (List.range r.ops.length |>.map (·+1)).toArray
  let ops ← r.ops.mapM fun op =>
    match op with
    | .axis 0 => some (.axis 0)
    | .axis d => do
      guard (d ≤ 7)
      some (.gather (offset + 4*(d-1)) 0)
    | _ => WordSharing.remap rename op
  let writes ← r.writes.mapM fun (off,k) => do return (off, ← rename[k]?)
  return {r with axes := 1, ops := .literal 0 :: ops, writes}

private def rowModuleProfile (p : ParProg) (target : ObserveTarget) (cert : ScanoutCert)
    (rows : Nat) (camera : Option Nat) : Option WasmModV2 := do
  let nativeCamera := camera.isSome
  let w := cert.width
  let h := cert.height
  let q := target.pose
  let (x,y,z) := q.applyPoint 0 0 (-1024)
  guard (checkScanoutCert p target cert && cert.defectEps == 0 && cert.deltaLsb == 0 &&
    cert.losMaxSteps == 32 && cert.whtTileSize == 8 && w ≤ 8192 && h ≤ 8192 &&
    0 < rows && rows ≤ h && (h-rows)%2 == 0 && q.p == 0 &&
    0 < q.rotNormSq && q.rotNormSq.toNat ≤ rotorLimit &&
    max x.natAbs (max y.natAbs z.natAbs) ≤ 1048576)
  let sensor ← match target with
    | .humanScanout .. => some false
    | .agentSensorium .. => do
      guard (rows == h && w%8 == 0 && h%8 == 0)
      some true
  let sh ← opticalShape p target
  let pitch := 8 * blocksPerRow w
  let sp := p.prog.span
  let kernel ← match filmStep p.prog target.shapeName with
    | none => do
      guard (!nativeCamera)
      pure (samples sp sh q w h ((h-rows)/2) pitch sensor)
    | some st => do
      guard (AuthoredFilm.accepted p target cert)
      if let some slot := camera then do
        let allowed := (slot == nativeCameraOffset && w == 160 && h == 160 && rows == 90) ||
          (slot == nativeStillCameraOffset && w == 320 && h == 320 && rows == 180)
        guard (st.snapshot && !sensor && allowed && target.shapeName == "northlight_walled")
        pure (cameraSamples p st w h ((h-rows)/2) pitch)
      else pure (FilmCode.wasmSamples p st q w h ((h-rows)/2) pitch sensor)
  let rays ← region sp "optical samples" w (if nativeCamera then 8 else 1) kernel
  let state := AuthoredFilm.stateBytes p target
  let offset := AuthoredFilm.stateOffset p target
  guard (state % 65536 == 0 && state + offset ≤ 2^32)
  -- Relocate only the reads of the Wrela sample stage. The transform
  -- still reads the unrelocated row, never the world image.
  let rays := {rays with ops := rays.ops.map fun
    | .gather off i => WordOp.gather (offset + off) i
    | op => op}
  let rays ← if let some slot := camera then do
      guard (state == 65536 && offset == 65536 && 4*rotorLimit < 2^31 &&
        4*pitch*4 ≤ slot && slot + 28 ≤ offset)
      bindCamera slot rays
    else some rays
  let walsh ← region sp "optical spectrum" (pitch/8) 0 (transform pitch sensor)
  let (a, raysSlots) ← WordCode.wasmRowCodeCompact rays
  let (b, walshSlots) ← WordCode.wasmRowCodeCompact walsh
  let count := max raysSlots walshSlots
  let cameraGate := (camera.map nativeCameraGate).getD []
  return rowsModule rows count (AuthoredFilm.rowPages target + state / 65536) (cameraGate ++ a ++ b)

def rowModule (p : ParProg) (t : ObserveTarget) (c : ScanoutCert)
    (rows : Nat) (nativeCamera : Bool := false) : Option WasmModV2 :=
  rowModuleProfile p t c rows (if nativeCamera then some nativeCameraOffset else none)

def checked (p : ParProg) (t : ObserveTarget) (c : ScanoutCert)
    (rows : Nat) : Option WasmModV2 :=
  (rowModule p t c rows).filter wfWasmV2

def checkedNativeCamera (p : ParProg) (t : ObserveTarget) (c : ScanoutCert)
    (rows : Nat) : Option WasmModV2 :=
  (rowModule p t c rows true).filter wfWasmV2

def checkedNativeStillCamera (p : ParProg) (t : ObserveTarget) (c : ScanoutCert)
    (rows : Nat) : Option WasmModV2 :=
  (rowModuleProfile p t c rows (some nativeStillCameraOffset)).filter wfWasmV2

theorem checkedNativeStillCamera_roundtrip {p : ParProg} {t : ObserveTarget} {c : ScanoutCert}
    {rows : Nat} {m : WasmModV2} (h : checkedNativeStillCamera p t c rows = some m) :
    decodeAuditWasmV2 (encodeWasmV2 m) = some m ∧
    passesBinaryAuditV2 (encodeWasmV2 m) = true := by
  apply decode_encode_wasmV2
  exact (Option.filter_eq_some_iff.mp h).2

theorem checkedNativeCamera_roundtrip {p : ParProg} {t : ObserveTarget} {c : ScanoutCert}
    {rows : Nat} {m : WasmModV2} (h : checkedNativeCamera p t c rows = some m) :
    decodeAuditWasmV2 (encodeWasmV2 m) = some m ∧
    passesBinaryAuditV2 (encodeWasmV2 m) = true := by
  apply decode_encode_wasmV2
  exact (Option.filter_eq_some_iff.mp h).2

theorem checked_roundtrip {p : ParProg} {t : ObserveTarget} {c : ScanoutCert}
    {rows : Nat} {m : WasmModV2} (h : checked p t c rows = some m) :
    decodeAuditWasmV2 (encodeWasmV2 m) = some m ∧
    passesBinaryAuditV2 (encodeWasmV2 m) = true := by
  apply decode_encode_wasmV2
  exact (Option.filter_eq_some_iff.mp h).2

end WrelaBackends.ObserveWasm
