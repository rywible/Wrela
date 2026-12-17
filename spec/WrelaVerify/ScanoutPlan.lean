/- A checked optical program is independent of the image of the world.
   Retain at most one exact request inside the worker's current typed
   source. Never retain a snapshot, camera authorization or reply. -/
import WrelaBackends.ObserveWasm

namespace WrelaVerify.ScanoutPlan
open WrelaIR WrelaLang WrelaCore

/-- Every input to the static checks and lowering, not a digest. The
    target includes the complete pose, not just the image dimensions. -/
structure Key where
  target : ObserveTarget
  cert : ScanoutCert
  rows : Nat
  view : Bool
  liveAlcove : Bool
  nativeCamera : Bool
  still : Bool
  needWgsl : Bool
  deriving DecidableEq

structure RowImage where
  bytes : ByteArray
  artifactHash : Nat
  pages : Nat
  locals : Nat
  entry : String

structure Program where
  pipe : ParProg
  horizontal : Nat
  filmRegisters : Nat
  filmFunctions : Nat
  modular : Bool
  shader : String
  binary : Thunk (Option RowImage)

/-- Same admission path for cold and warm requests. Binary construction
    stays lazy: a strip, reference or shader request does not emit Wasm. -/
def prepare (tp : TypedDeclProg) (lay : SoaLayout) (key : Key) : CheckM Program := do
  let ⟨target,cert,rows,view,liveAlcove,nativeCamera,still,needWgsl⟩ := key
  let shape := target.shapeName
  let pipe := buildObservePipe (lowerToParIR tp lay) target cert
  let some horizontal := (if view && !liveAlcove then WrelaBackends.authoredViewEyeLimit pipe target
      else some WrelaBackends.eyeLimit) |
    throw {
      code := "E9104", span := tp.span,
      message := "Invalid authored horizontal view limit; require a bounded static integer for the film"}
  let mut filmRegisters := 0
  let mut filmFunctions := 0
  let mut loweredFilm : Option ((Nat × Nat × Nat) × WordRegion.Graph) := none
  let mut modularFilm : Option String := none
  if let some st := filmStep tp shape then
    unless filmSignature st do
      throw {
        code := "E9104", span := st.span,
        message := "Expected eleven i32 inputs (origin, rotor, film position, extent), trailing idx witnesses only on @snapshot, and packed i32 RGB"}
    match WrelaBackends.FilmModular.compile pipe st target (if view then some rows else none) with
    | .error d => throw d
    | .ok (some (modCode, fnCount)) =>
      modularFilm := some modCode
      filmFunctions := fnCount
    | .ok none =>
      match WrelaBackends.FilmCode.lowerFilm pipe st with
      | .error d => throw d
      | .ok pair =>
        filmRegisters := pair.2.ops.length
        if filmRegisters ≥ 65534 then
          throw {
            code := "E9101", span := st.span,
            message := s!"Film requires {filmRegisters} registers, exceeding the 65533-register limit"}
        loweredFilm := some pair
  let some shader := WrelaBackends.emitScanoutWithFilm pipe target cert (if view then some rows else none)
      loweredFilm modularFilm needWgsl horizontal |
    throw {
      code := "E9101", span := tp.span,
      message := "No exact shader for this shape, camera, arithmetic range or frame size"}
  let binary : Thunk (Option RowImage) := Thunk.mk fun _ => do
    let m ← (if nativeCamera && still then WrelaBackends.ObserveWasm.checkedNativeStillCamera
      else if nativeCamera then WrelaBackends.ObserveWasm.checkedNativeCamera
      else WrelaBackends.ObserveWasm.checked) pipe target cert rows
    let bytes := WrelaBackends.encodeWasmV2 m
    return RowImage.mk bytes (stateHashBytes bytes).toNat m.memPages m.locals.length m.funcName
  return ⟨pipe, horizontal, filmRegisters, filmFunctions, modularFilm.isSome, shader, binary⟩

/-- A cache entry cannot be transported to an unrelated checked program
    or layout. In particular the key never substitutes for source custody. -/
structure Memo (tp : TypedDeclProg) (layout : Option SoaLayout) where
  key : Key
  result : CheckM Program
  exactAt : ∀ lay, layout = some lay → result = prepare tp lay key

def resolve (tp : TypedDeclProg) {layout : Option SoaLayout} (lay : SoaLayout)
    (h : layout = some lay) (key : Key) (cache : Option (Memo tp layout)) :
    { result : CheckM Program // result = prepare tp lay key } :=
  match cache with
  | some m => if same : m.key = key then ⟨m.result, same ▸ m.exactAt lay h⟩
      else ⟨prepare tp lay key, rfl⟩
  | none => ⟨prepare tp lay key, rfl⟩

def remember (tp : TypedDeclProg) {layout : Option SoaLayout} (lay : SoaLayout)
    (h : layout = some lay) (key : Key) (cache : Option (Memo tp layout)) :
    Memo tp layout :=
  let result := resolve tp lay h key cache
  ⟨key, result.val, by
    intro actual ha
    have e := Option.some.inj (h.symm.trans ha)
    exact e ▸ result.property⟩

/-- A hit, a key change and a fresh worker all return precisely the
    ordinary compiler result, including refusal and the lazy row image. -/
theorem remember_exact (tp : TypedDeclProg) {layout : Option SoaLayout} (lay : SoaLayout)
    (h : layout = some lay) (key : Key) (cache : Option (Memo tp layout)) :
    (remember tp lay h key cache).result = prepare tp lay key :=
  (resolve tp lay h key cache).property

end WrelaVerify.ScanoutPlan
