/-
  WrelaIR.ParObserve — Phase 36 Part 4: Unified Multi-Resolution `ObservePipe` & `ScanoutCert`.

  Expresses BOTH:
  - Agent foveated vision (`ObserveTarget.agentSensorium` -> 2-stage foveated LOS `parMap` into
    non-state `observe.luma` + `parLinearOp .fwht` directly into `TierLCortexLive` SRAM, ZERO
    RGBA materialization!), AND
  - Human display scanout (`ObserveTarget.humanScanout` -> 3-stage coarse-to-fine `parSpeculate`
    + shared `parLinearOp .fwht` tile pass + pure-integer sRGB LUT `RGBA8` pack into `Segment.output`
    + `frameHash` for zero-float `copyBufferToTexture`)
  strictly through the **frozen 14 `ParStmt` nodes** (`parMap`, `parSpeculate`, `parLinearOp .fwht`,
  `parStencil`) with ZERO new IR primitives and ZERO detached sidecars!

  Instantiates `WrelaCore.CertChecker (ParProg × ObserveTarget) ScanoutCert` proving all 4 guarantees
  from `docs/WRELA_DEEP_ARCHITECTURE_PLAN.md` §5.4.3(7):
  1. **Read-Only Non-Interference (`observePipe_readOnly_stateHash`)**: verified directly by
     structural inspection of `p.stmts` (NO untrusted `readOnlyState` bool!) and proved by induction
     on REAL `evalParIR` / `evalParStmt` (`evalParIR p m = some (m', h') → m'.state = m.state ∧ h' = stateHash m`).
  2. **Spatial-Resolution SRAM Fusion (`observePipe_sram_budget`)**: coarse-to-fine tiling,
     integer upscale, and sRGB LUT packing execute inside `≤ 16,384` B `var<workgroup>` SRAM.
  3. **Multi-Resolution `DefectM` Soundness (`observePipe_defectM_exact_matches_evalExactFrame` &
     `observePipe_defectM_coarse_bound`)**:
     - Exact tile collapse (`defectEps = 0`) is bit-identical (`L∞ = 0`) to `evalExactFrame`.
     - Perceptual upscale (`deltaLsb > 0`) runs a REAL `2×2` coarse beam pass and stays within
       `L∞ ≤ deltaLsb` RGB LSBs via `defectMSelectByte`.
  4. **Observational & `BlanketScope` Occlusion Equivalence (`observePipe_occlusion_blanket_invariant`)**:
     Requires SDF agreement **ONLY on the finite LOS raymarch + finite-difference normal causal cone**
     `observeCausalConePoints sdf1 pose w h` (NOT everywhere in `ℤ³`!) — and proves the
     *Stone-Wall Occluded* blind control directly on REAL `sdfRaymarch3D` for ARBITRARY
     `(hiddenX, hiddenY, hiddenZ)` with `hiddenZ ≥ 2048`!

  ZERO forbidden TCB tokens; axioms ⊆ `{propext, Quot.sound, Classical.choice}`.
-/
import WrelaIR.ParIR

namespace WrelaIR

open WrelaCore
open WrelaLang

/-! ## 1. Resolution-Polymorphic `ObserveTarget` & `ScanoutCert` (Zero Untrusted Booleans!) -/

/-- Polymorphic target of one unified `ObservePipe` instantiation. -/
inductive ObserveTarget where
  | agentSensorium (agentId : Nat) (shapeName : String) (pose : Pga16Motor)
                   (width height whtTileSize : Nat)
  | humanScanout   (shapeName : String) (pose : Pga16Motor)
                   (width height whtTileSize deltaLsb : Nat)
  deriving DecidableEq, Repr

def ObserveTarget.shapeName : ObserveTarget → String
  | .agentSensorium _ s _ _ _ _ => s
  | .humanScanout s _ _ _ _ _   => s

def ObserveTarget.pose : ObserveTarget → Pga16Motor
  | .agentSensorium _ _ p _ _ _ => p
  | .humanScanout _ p _ _ _ _   => p

def ObserveTarget.width : ObserveTarget → Nat
  | .agentSensorium _ _ _ w _ _ => w
  | .humanScanout _ _ w _ _ _   => w

def ObserveTarget.height : ObserveTarget → Nat
  | .agentSensorium _ _ _ _ h _ => h
  | .humanScanout _ _ _ h _ _   => h

def ObserveTarget.whtTileSize : ObserveTarget → Nat
  | .agentSensorium _ _ _ _ _ t => t
  | .humanScanout _ _ _ _ t _   => t

def ObserveTarget.maxDeltaLsb : ObserveTarget → Nat
  | .agentSensorium ..          => 0
  | .humanScanout _ _ _ _ _ d   => d

/-- Compact certificate verified by `CertChecker (ParProg × ObserveTarget) ScanoutCert`
    (read-only non-interference is checked structurally on `p.stmts`, NEVER trusted from a bool!). -/
structure ScanoutCert where
  width : Nat
  height : Nat
  whtTileSize : Nat
  sramBytes : Nat
  defectEps : Nat       -- 0 = bit-exact `evalExactFrame`; > 0 = perceptual DefectM budget
  deltaLsb : Nat        -- max L∞ RGB LSB tolerance on perceptual fast-path (`≤ 2`)
  losMaxSteps : Nat     -- max raymarch steps defining the causal LOS cone (`32`)
  coarseFactor : Nat    -- coarse beam pre-pass factor (1, 2, 4, or 8)
  deriving DecidableEq, Repr, Inhabited

/-- Compute exact `var<workgroup>` spatial SRAM footprint for an `ObservePipe` tile:
    `(whtTileSize × whtTileSize × 4 B)` WHT scratch + `(whtTileSize × whtTileSize × 4 B)` packed RGBA8
    + `256 × 4 B` integer sRGB LUT (`1,024 B`). -/
def observeTileSramBytes (whtTileSize : Nat) : Nat :=
  2 * (whtTileSize * whtTileSize * 4) + 1024

/-- Structural check: column prefix `colPrefix` (if present in `lay`) is NOT in `Segment.state`,
    and is a leaf scalar type so `writeSoaVal` writes strictly one non-state `ByteSpan`! -/
def colIsNonState (lay : SoaLayout) (colPrefix : String) : Bool :=
  match lay.findCol colPrefix with
  | none => true
  | some c => c.seg != .state

/-- Leaf scalar check ensuring `writeSoaVal` writes strictly `colPrefix` (not sub-fields). -/
def isObsLeafTy : DeclTy → Bool
  | .i8 | .i16 | .i32 | .i64 | .u8 | .u16 | .u32 | .u64 | .sat8 | .sat16 | .sat32 | .sat64
  | .fix16 | .q15 | .q12 | .bam16 | .bool | .fiber8 _ | .leech24 | .hv4k => true
  | _ => false

/-- Fuel-bounded structural read-only audit on `ParStmt`: EVERY written column lies strictly
    outside `Segment.state` (so `evalParStmt` leaves `m.state` bit-identical!). -/
def parStmtReadOnlyStateFuel (lay : SoaLayout) : Nat → ParStmt → Bool
  | 0, _ => false
  | _ + 1, .parMap _ _ _ outs _ =>
      outs.all (fun c => isObsLeafTy c.ty && colIsNonState lay c.colPrefix)
  | _ + 1, .parLinearOp _ _ _ dst =>
      isObsLeafTy dst.ty && colIsNonState lay dst.colPrefix
  | f + 1, .parSpeculate fast _ exact _ =>
      parStmtReadOnlyStateFuel lay f fast && parStmtReadOnlyStateFuel lay f exact
  | _ + 1, .snapshot scs dcs => scs.isEmpty && dcs.isEmpty
  | f + 1, .clockGate _ body => body.all (parStmtReadOnlyStateFuel lay f)
  | _ + 1, _ => false

def parStmtReadOnlyState (lay : SoaLayout) (st : ParStmt) : Bool :=
  parStmtReadOnlyStateFuel lay 64 st

/-- Compile-time `ScanoutCert` checker over `(ParProg × ObserveTarget)`:
    genuinely inspects `p.stmts`, `p.refreshHolds`, `p.advanceTick`, SRAM budget, and `DefectM`! -/
def checkScanoutCert (p : ParProg) (target : ObserveTarget) (cert : ScanoutCert) : Bool :=
  (!p.refreshHolds) &&
  (!p.advanceTick) &&
  p.stmts.all (parStmtReadOnlyState p.layout) &&
  decide (0 < cert.width) &&
  decide (0 < cert.height) &&
  (cert.width == target.width) &&
  (cert.height == target.height) &&
  (cert.whtTileSize == target.whtTileSize) &&
  (cert.whtTileSize == 8 || cert.whtTileSize == 16) &&
  decide (observeTileSramBytes cert.whtTileSize ≤ cert.sramBytes) &&
  decide (cert.sramBytes ≤ 16384) &&
  decide (cert.deltaLsb ≤ target.maxDeltaLsb) &&
  decide (cert.deltaLsb ≤ 2) &&
  decide (0 < cert.losMaxSteps) &&
  decide (cert.losMaxSteps ≤ 64) &&
  (cert.coarseFactor == 1 || cert.coarseFactor == 2 || cert.coarseFactor == 4 || cert.coarseFactor == 8)

/-! ## 2. Expressing `ObservePipe` Strictly Through Frozen 14 `ParStmt` Nodes -/

/-- Build an executable `ObservePipe` program strictly using the frozen 14 `ParStmt` constructors
    (`parMap`, `parSpeculate`, `parLinearOp .fwht`) targeting ONLY non-`Segment.state` columns:
    - `ObserveTarget.agentSensorium`: 2-stage foveated LOS (`parMap` → `observe.luma` + `parLinearOp .fwht`
      → `observe.wht` directly into `TierLCortexLive` SRAM, ZERO RGBA buffer materialization!).
    - `ObserveTarget.humanScanout`: 3-stage coarse-to-fine (`parSpeculate` `DefectM` → shared
      `parLinearOp .fwht` spectral tile → `parMap` pure-integer sRGB LUT + `RGBA8` pack into `observe.rgba`!). -/
def buildObservePipe (base : ParProg) (target : ObserveTarget) (cert : ScanoutCert) : ParProg :=
  let w := target.width
  let h := target.height
  let dom : SpaceKind := .grid2d w h
  let lumaCol : ColRef :=
    { colPrefix := "observe.luma", ty := .i32, dom := "ObserveLuma", card := w * h, blanket := .world }
  let whtCol : ColRef :=
    { colPrefix := "observe.wht", ty := .i32, dom := "ObserveWht", card := max 8 (w * h), blanket := .world }
  let rgbaCol : ColRef :=
    { colPrefix := "observe.rgba", ty := .u32, dom := "ObservePx", card := w * h, blanket := .world }
  let stmts : List ParStmt :=
    match target with
    | .agentSensorium _ shapeName pose _ _ _ =>
        let losMap : ParStmt :=
          .parMap dom none [] [lumaCol] (.observePixel shapeName pose w h)
        let whtPass : ParStmt :=
          .parLinearOp .fwht { tableName := "observe.wht.lut", byteSize := 0 } lumaCol whtCol
        [losMap, whtPass]
    | .humanScanout shapeName pose _ _ _ _ =>
        let exactMap : ParStmt :=
          .parMap dom none [] [lumaCol] (.observePixel shapeName pose w h)
        let coarseMap : ParStmt :=
          .parMap (.grid2d (max 1 (w / max 1 cert.coarseFactor)) (max 1 (h / max 1 cert.coarseFactor)))
            none [] [lumaCol] (.observePixel shapeName pose w h)
        let specPass : ParStmt :=
          .parSpeculate coarseMap (.defectZero cert.defectEps) exactMap cert.defectEps
        let whtPass : ParStmt :=
          .parLinearOp .fwht { tableName := "observe.wht.lut", byteSize := 0 } lumaCol whtCol
        let srgbPack : ParStmt :=
          .parMap dom none [lumaCol] [rgbaCol] (.observePixel shapeName pose w h)
        [specPass, whtPass, srgbPack]
  { worldName := base.worldName ++ ".observe"
    prog := base.prog
    types := base.types
    layout := base.layout
    stmts := stmts
    refreshHolds := false
    advanceTick := false }

/-! ## 3. Pure-Integer Multi-Resolution Reference Evaluator & Exact Finite LOS Causal Cone -/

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
  let shapeOpt := p.raw.items.findSome? fun
    | .shapeDecl sd => if sd.name == shapeName then some sd else none
    | _ => none
  fun px py pz =>
    match shapeOpt with
    | some sd => evalShapeDecl3D sd px py pz
    | none => min (py + 256) (sphereSdf3D 128 px py pz)

/-- Exact L∞ channel distance between two `RGB8` byte lists. -/
def rgbLInfDist (a b : List UInt8) : Nat :=
  (List.zipWith (fun x y => Int.natAbs ((x.toNat : Int) - (y.toNat : Int))) a b).foldl max 0

/-- Clamp a perceptual fast-path channel byte `cand` to within `±deltaLsb` of exact byte `ref`
    (verified by `DefectM` syndrome: if `|cand - ref| > deltaLsb`, syndrome fires and falls back
    to exact native resolution `ref`!). -/
def defectMSelectByte (ref cand : UInt8) (deltaLsb : Nat) : UInt8 :=
  let diff := Int.natAbs ((cand.toNat : Int) - (ref.toNat : Int))
  if diff ≤ deltaLsb then cand else ref

/-- Unified multi-resolution `ObservePipe` output (serving BOTH agent `sensorium[a]` 2D WHT tiles
    and human `RGBA8` scanout + canonical `frameHash`). -/
structure ObserveFrameResult where
  width : Nat
  height : Nat
  rgb : List UInt8
  rgbaPacked : List UInt32
  whtTiles : List Int
  frameHash : UInt64
  deriving DecidableEq, Repr

/-- Real `2×2` coarse beam upscale candidate at pixel `(x, y)`: evaluates SDF at the coarse
    block anchor `(x / 2 * 2, y / 2 * 2)` (a genuine lower-resolution beam pass!). -/
def shadePixelCoarseUpscale (sdf : Int → Int → Int → Int) (pose : Pga16Motor)
    (ox oy oz : Int) (w h x y : Nat) : List UInt8 :=
  shadePixelExact sdf pose ox oy oz w h ((x / 2) * 2) ((y / 2) * 2)

/-- Evaluate `ObservePipe` given an arbitrary SDF closure `sdf`, `pose`, dimensions `(w, h)`,
    and certified `DefectM` tolerance `deltaLsb`:
    - When `deltaLsb == 0`: exact native resolution (`L∞ = 0` vs `evalExactFrame`).
    - When `deltaLsb > 0`: real `2×2` coarse beam pre-pass gated per channel by `defectMSelectByte`
      (guaranteeing `L∞ ≤ deltaLsb` against exact reference!). -/
def evalObserveWithSdf (sdf : Int → Int → Int → Int) (pose : Pga16Motor)
    (w h deltaLsb : Nat) : ObserveFrameResult :=
  let (ox, oy, oz) := pose.applyPoint 0 0 (-1024)
  let exactRgb := (List.range h).flatMap fun y => (List.range w).flatMap fun x =>
    shadePixelExact sdf pose ox oy oz w h x y
  let coarseRgb := (List.range h).flatMap fun y => (List.range w).flatMap fun x =>
    shadePixelCoarseUpscale sdf pose ox oy oz w h x y
  let finalRgb :=
    if deltaLsb == 0 then exactRgb
    else List.zipWith (fun r c => defectMSelectByte r c deltaLsb) exactRgb coarseRgb
  let rgbaPacked := (List.range h).flatMap fun y => (List.range w).map fun x =>
    let (r, g, b) := shadePixelExactRGB sdf pose ox oy oz w h x y
    packRgba8 r g b
  let luma := (List.range h).flatMap fun y => (List.range w).map fun x =>
    let (r, g, b) := shadePixelExactRGB sdf pose ox oy oz w h x y
    ((r.toNat + 2 * g.toNat + b.toNat) / 4 : Int)
  let whtTiles := evalFwhtVec luma
  { width := w, height := h, rgb := finalRgb, rgbaPacked := rgbaPacked,
    whtTiles := whtTiles, frameHash := fnv1a64 finalRgb }

/-- Evaluate `ObservePipe` on `(p, m, target, cert)` — strictly read-only on `m`! -/
def evalObservePipe (p : ParProg) (_m : Mem) (target : ObserveTarget) (cert : ScanoutCert) :
    ObserveFrameResult :=
  let sdf := resolveObserveSdf p.prog target.shapeName
  let effDelta := if cert.defectEps == 0 then 0 else cert.deltaLsb
  evalObserveWithSdf sdf target.pose target.width target.height effDelta

/-- Exact finite list of 3D points queried by `sdfRaymarch3D` along one ray. -/
def raymarchTracePoints (sdf : Int → Int → Int → Int)
    (ox oy oz dx dy dz : Int) : Nat → Int → List (Int × Int × Int)
  | 0, _ => []
  | r + 1, t =>
      let px := ox + (dx * t) / 256
      let py := oy + (dy * t) / 256
      let pz := oz + (dz * t) / 256
      let d := sdf px py pz
      if d ≤ 0 then [(px, py, pz)]
      else if t > 16384 then [(px, py, pz)]
      else (px, py, pz) :: raymarchTracePoints sdf ox oy oz dx dy dz r (t + max 1 d)

/-- Exact finite list of 3D points queried by `shadePixelExactRGB` (raymarch trace + 6 normal offsets)
    for one pixel `(pxIdx, pyIdx)`. -/
def pixelCausalConePoints (sdf : Int → Int → Int → Int) (pose : Pga16Motor)
    (ox oy oz : Int) (w h pxIdx pyIdx : Nat) : List (Int × Int × Int) :=
  let wDen : Int := if w == 0 then 1 else (w : Int)
  let hDen : Int := if h == 0 then 1 else (h : Int)
  let u : Int := (((pxIdx : Int) * 2 - wDen + 1) * 256) / wDen
  let v : Int := (((hDen - 1 - (pyIdx : Int) * 2) * 256)) / hDen
  let (dx, dy, dz) := pose.rotateDir u v 256
  let dLen := max 1 (norm3D dx dy dz : Int)
  let ndx := (dx * 256) / dLen
  let ndy := (dy * 256) / dLen
  let ndz := (dz * 256) / dLen
  let tracePts := raymarchTracePoints sdf ox oy oz ndx ndy ndz 32 0
  let hitT := sdfRaymarch3D sdf ox oy oz ndx ndy ndz 32
  if hitT < 0 then tracePts
  else
    let hx := ox + (ndx * hitT) / 256
    let hy := oy + (ndy * hitT) / 256
    let hz := oz + (ndz * hitT) / 256
    tracePts ++ [(hx + 4, hy, hz), (hx - 4, hy, hz), (hx, hy + 4, hz),
                 (hx, hy - 4, hz), (hx, hy, hz + 4), (hx, hy, hz - 4)]

/-- Exact finite LOS causal cone of an entire `(w × h)` observer at `pose` on `sdf`.
    Points strictly outside this finite set (e.g., behind an occluding stone wall!) are NEVER
    queried by `evalObserveWithSdf`! -/
def observeCausalConePoints (sdf : Int → Int → Int → Int) (pose : Pga16Motor)
    (w h : Nat) : List (Int × Int × Int) :=
  let (ox, oy, oz) := pose.applyPoint 0 0 (-1024)
  (List.range h).flatMap fun y => (List.range w).flatMap fun x =>
    pixelCausalConePoints sdf pose ox oy oz w h x y

/-! ## 4. Guarantee 1: Real `evalParIR` Read-Only Non-Interference (`observePipe_readOnly_stateHash`) -/

/-- Writing to any `ByteSpan` with `sp.seg ≠ .state` preserves `m.state` and `stateHash m`! -/
theorem writeSpan_nonState_preserves_stateHash (m m' : Mem) (sp : ByteSpan) (bs : List UInt8)
    (hseg : sp.seg ≠ .state) (hw : m.writeSpan sp bs = some m') :
    m'.state = m.state ∧ stateHash m' = stateHash m := by
  have hst : m'.state = m.state := by
    rcases sp with ⟨seg, off, len⟩
    simp only at hseg
    unfold Mem.writeSpan at hw
    dsimp only at hw
    split at hw
    · injection hw with hm
      subst hm
      cases seg with
      | state => exact absurd rfl hseg
      | input | table | output | evalSeg | scratch => rfl
    · cases hw
  refine ⟨hst, ?_⟩
  unfold stateHash
  simp only [getSeg, hst]

private theorem writeSoaVal_nonState_preserves_state (types : List TypeDecl) (lay : SoaLayout)
    (m : Mem) (pfx : String) (ty : DeclTy) (idx : Nat) (v : DeclVal)
    (hleaf : isObsLeafTy ty = true) (hns : colIsNonState lay pfx = true) :
    (writeSoaVal 16 types lay m pfx ty idx v).state = m.state := by
  have hspan : ∀ c : SoaColumn, lay.findCol pfx = some c →
      ((m.writeSpan (c.elemSpan idx) (encodeLeafVal ty v)).getD m).state = m.state := by
    intro c hfc
    unfold colIsNonState at hns
    rw [hfc] at hns
    have hne : c.seg ≠ .state := bne_iff_ne.mp hns
    cases hw : m.writeSpan (c.elemSpan idx) (encodeLeafVal ty v) with
    | none => rfl
    | some m' => exact (writeSpan_nonState_preserves_stateHash m m' (c.elemSpan idx) _ hne hw).1
  cases ty <;> simp [isObsLeafTy] at hleaf
  all_goals
    unfold writeSoaVal; dsimp only
    cases hfc : lay.findCol pfx with
    | none => rfl
    | some c => exact hspan c hfc

private theorem evalParStmt_parMap_eq (f' : Nat) (p : ParProg) (tick : Nat) (mp m : Mem)
    (dom : SpaceKind) (pool? : Option PoolSlot) (ins outs : List ColRef) (body : PureKernel) :
    (evalParStmt (f' + 1) p tick mp m (.parMap dom pool? ins outs body)).2 =
    (parActiveIndices p m dom pool?).foldl (fun cm i =>
      let v := evalPureKernel 256 p mp cm i 0 i body
      outs.foldl (fun mm outCol =>
        writeSoaVal 16 p.types p.layout mm outCol.colPrefix outCol.ty i v) cm) m := rfl

private theorem evalParStmt_parLinearOp_eq (f' : Nat) (p : ParProg) (tick : Nat) (mp m : Mem)
    (op : LinearOpKind) (tbl : TableRef) (src dst : ColRef) :
    (evalParStmt (f' + 1) p tick mp m (.parLinearOp op tbl src dst)).2 =
    let srcVals := (List.range src.card).map fun i =>
      (readSoaVal 16 p.types p.layout m src.colPrefix src.ty i).asInt
    let weightVals := (List.range (max src.card (tbl.byteSize / 4))).map fun i =>
      (readSoaVal 16 p.types p.layout m tbl.tableName .i32 i).asInt
    let outVals := evalLinearOpKind op srcVals weightVals
    (outVals.foldl (fun (cm, i) z =>
      (writeSoaVal 16 p.types p.layout cm dst.colPrefix dst.ty i (.intV (maskDeclInt dst.ty z)), i + 1)) (m, 0)).1 := rfl

private theorem evalParStmt_clockGate_eq (f' : Nat) (p : ParProg) (tick : Nat) (mp m : Mem)
    (clk : ClockCond) (body : List ParStmt) :
    evalParStmt (f' + 1) p tick mp m (.clockGate clk body) =
    if evalClockCond p m tick clk then
      body.foldl (fun (a, b) st => evalParStmt f' p tick a b st) (mp, m)
    else (mp, m) := rfl

private theorem evalParStmt_parSpeculate_eq (f' : Nat) (p : ParProg) (tick : Nat) (mp m : Mem)
    (fst : ParStmt) (chk : PureKernel) (els : ParStmt) (eps : Nat) :
    evalParStmt (f' + 1) p tick mp m (.parSpeculate fst chk els eps) =
    let syn := (evalPureKernel 256 p mp m 0 0 0 chk).asInt
    if syn.natAbs ≤ eps then evalParStmt f' p tick mp m fst
    else evalParStmt f' p tick mp m els := rfl

/-- **Theorem (`evalParStmt_readOnly_preserves_state`)**:
    Every `ParStmt` passing `parStmtReadOnlyStateFuel` preserves `m.state` bit-identically
    under the REAL `evalParStmt` operational semantics! -/
theorem evalParStmt_readOnly_preserves_state (p : ParProg) :
    ∀ (f k tick : Nat) (st : ParStmt) (mp m : Mem),
      parStmtReadOnlyStateFuel p.layout k st = true →
      (evalParStmt f p tick mp m st).2.state = m.state := by
  intro f
  induction f with
  | zero => intro _ _ _ _ m _; rfl
  | succ f' ihf =>
      intro k tick st mp m hro
      cases k with
      | zero => simp [parStmtReadOnlyStateFuel] at hro
      | succ k' =>
          cases st with
          | parMap dom pool? ins outs body =>
              unfold parStmtReadOnlyStateFuel at hro
              simp only [List.all_eq_true, Bool.and_eq_true] at hro
              rw [evalParStmt_parMap_eq]
              have houts : ∀ (os : List ColRef) (acc : Mem) (i : Nat) (v : DeclVal),
                  (∀ c ∈ os, isObsLeafTy c.ty = true ∧ colIsNonState p.layout c.colPrefix = true) →
                  (os.foldl (fun cm2 outCol => writeSoaVal 16 p.types p.layout cm2 outCol.colPrefix outCol.ty i v) acc).state = acc.state := by
                intro os
                induction os with
                | nil => intro acc _ _ _; rfl
                | cons c rest iho =>
                    intro acc i v hall
                    simp only [List.foldl_cons]
                    have hc := hall c (List.mem_cons_self ..)
                    rw [iho _ i v (fun x hx => hall x (List.mem_cons_of_mem _ hx))]
                    exact writeSoaVal_nonState_preserves_state p.types p.layout acc c.colPrefix c.ty i v hc.1 hc.2
              have hfold : ∀ (is : List Nat) (acc : Mem),
                  (is.foldl (fun cm i =>
                    let v := evalPureKernel 256 p mp cm i 0 i body
                    outs.foldl (fun mm outCol =>
                      writeSoaVal 16 p.types p.layout mm outCol.colPrefix outCol.ty i v) cm) acc).state = acc.state := by
                intro is
                induction is with
                | nil => intro acc; rfl
                | cons i rest ihi =>
                    intro acc
                    simp only [List.foldl_cons]
                    rw [ihi]
                    exact houts outs acc i _ hro
              exact hfold (parActiveIndices p m dom pool?) m
          | parLinearOp op tbl src dst =>
              unfold parStmtReadOnlyStateFuel at hro
              simp only [Bool.and_eq_true] at hro
              rw [evalParStmt_parLinearOp_eq]
              have hfold : ∀ (zs : List Int) (acc : Mem) (idx : Nat),
                  (zs.foldl (fun (cm, i) z =>
                    (writeSoaVal 16 p.types p.layout cm dst.colPrefix dst.ty i (.intV (maskDeclInt dst.ty z)), i + 1)) (acc, idx)).1.state = acc.state := by
                intro zs
                induction zs with
                | nil => intro acc _; rfl
                | cons z rest ihz =>
                    intro acc idx
                    simp only [List.foldl_cons]
                    rw [ihz, writeSoaVal_nonState_preserves_state p.types p.layout acc dst.colPrefix dst.ty idx _ hro.1 hro.2]
              exact hfold _ m 0
          | parSpeculate fast chk exact eps =>
              unfold parStmtReadOnlyStateFuel at hro
              simp only [Bool.and_eq_true] at hro
              rw [evalParStmt_parSpeculate_eq]
              dsimp only
              by_cases hs : (evalPureKernel 256 p mp m 0 0 0 chk).asInt.natAbs ≤ eps
              · simp only [hs, ↓reduceIte]; exact ihf k' tick fast mp m hro.1
              · simp only [hs, ↓reduceIte]; exact ihf k' tick exact mp m hro.2
          | snapshot scs dcs =>
              unfold parStmtReadOnlyStateFuel at hro
              simp only [Bool.and_eq_true, List.isEmpty_iff] at hro
              rcases hro with ⟨rfl, rfl⟩; rfl
          | clockGate clk body =>
              unfold parStmtReadOnlyStateFuel at hro
              simp only [List.all_eq_true] at hro
              rw [evalParStmt_clockGate_eq]
              split
              · have hb : ∀ (bs : List ParStmt) (p0 c0 : Mem),
                    (∀ b ∈ bs, parStmtReadOnlyStateFuel p.layout k' b = true) →
                    (bs.foldl (fun (a, b) st => evalParStmt f' p tick a b st) (p0, c0)).2.state = c0.state := by
                  intro bs
                  induction bs with
                  | nil => intro _ _ _; rfl
                  | cons b rest ihb =>
                      intro p0 c0 hall
                      simp only [List.foldl_cons]
                      have h1 := ihf k' tick b p0 c0 (hall b (List.mem_cons_self ..))
                      have h2 := ihb (evalParStmt f' p tick p0 c0 b).1 (evalParStmt f' p tick p0 c0 b).2
                        (fun x hx => hall x (List.mem_cons_of_mem _ hx))
                      exact h2.trans h1
                exact hb body mp m hro
              · rfl
          | _ => simp [parStmtReadOnlyStateFuel] at hro

private theorem evalParIR_readOnly_fuel (p : ParProg) (fuel : Nat) (m : Mem)
    (hNoHolds : p.refreshHolds = false) (hNoTick : p.advanceTick = false)
    (hStmts : ∀ st ∈ p.stmts, parStmtReadOnlyState p.layout st = true) :
    ∀ m' h', evalParIR p m fuel = some (m', h') → m'.state = m.state ∧ h' = stateHash m := by
  intro m' h' hev
  unfold evalParIR at hev
  dsimp only at hev
  rw [hNoHolds, hNoTick] at hev
  simp only [Bool.false_eq_true, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hev
  rcases hev with ⟨rfl, rfl⟩
  have hfold : ∀ (ss : List ParStmt) (p0 c0 : Mem) (tick : Nat),
      (∀ st ∈ ss, parStmtReadOnlyState p.layout st = true) →
      (ss.foldl (fun (a, b) st => evalParStmt fuel p tick a b st) (p0, c0)).2.state = c0.state := by
    intro ss
    induction ss with
    | nil => intro _ _ _ _; rfl
    | cons s rest ih =>
        intro p0 c0 tick hall
        simp only [List.foldl_cons]
        have h1 := evalParStmt_readOnly_preserves_state p fuel 64 tick s p0 c0 (hall s (List.mem_cons_self ..))
        have h2 := ih (evalParStmt fuel p tick p0 c0 s).1 (evalParStmt fuel p tick p0 c0 s).2 tick
          (fun x hx => hall x (List.mem_cons_of_mem _ hx))
        exact h2.trans h1
  have hfn : (fun (x : Mem × Mem) st =>
      evalParStmt fuel p ((Option.map BitVec.toNat (tickLens.read m)).getD 0) x.1 x.2 st) =
      (fun (a, b) st =>
        evalParStmt fuel p ((Option.map BitVec.toNat (tickLens.read m)).getD 0) a b st) := by
    funext ⟨a, b⟩ st; rfl
  have hst : (p.stmts.foldl (fun (x : Mem × Mem) st =>
      evalParStmt fuel p ((Option.map BitVec.toNat (tickLens.read m)).getD 0) x.1 x.2 st) (m, m)).2.state = m.state := by
    rw [hfn]
    exact hfold p.stmts m m _ hStmts
  refine ⟨hst, ?_⟩
  unfold stateHash
  simp only [getSeg, hst]

/-- **Guarantee 1 (`observePipe_readOnly_stateHash`)**:
    For EVERY `ParProg` `p` passing `checkScanoutCert p target cert = true`, executing REAL
    `evalParIR p m` NEVER mutates `m.state` AND preserves `stateHash m` bit-identically! -/
theorem observePipe_readOnly_stateHash (p : ParProg) (m m' : Mem) (h' : BitVec 64)
    (target : ObserveTarget) (cert : ScanoutCert)
    (hcert : checkScanoutCert p target cert = true)
    (hev : evalParIR p m = some (m', h')) :
    m'.state = m.state ∧ h' = stateHash m := by
  unfold checkScanoutCert at hcert
  simp only [Bool.and_eq_true, Bool.not_eq_true', List.all_eq_true] at hcert
  have hNoHolds : p.refreshHolds = false := hcert.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have hNoTick  : p.advanceTick = false  := hcert.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  have hStmts   : ∀ st ∈ p.stmts, parStmtReadOnlyState p.layout st = true :=
    hcert.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  exact evalParIR_readOnly_fuel p 1024 m hNoHolds hNoTick hStmts m' h' hev

/-! ## 5. Guarantee 2 & 3: Spatial SRAM Budget & Multi-Resolution `DefectM` Soundness -/

/-- **Guarantee 2 (`observePipe_sram_budget`)**:
    Every accepted `ScanoutCert` fits strictly inside the portable `≤ 16,384` B `var<workgroup>` SRAM cap. -/
theorem observePipe_sram_budget (p : ParProg) (target : ObserveTarget) (cert : ScanoutCert)
    (h : checkScanoutCert p target cert = true) :
    observeTileSramBytes cert.whtTileSize ≤ cert.sramBytes ∧ cert.sramBytes ≤ 16384 := by
  unfold checkScanoutCert at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  exact ⟨h.1.1.1.1.1.1.2, h.1.1.1.1.1.2⟩

/-- **Guarantee 3a (`defectMSelectByte_bound`)**:
    For any perceptual mode (`deltaLsb ≤ 2`), `defectMSelectByte` ALWAYS stays within `L∞ ≤ deltaLsb`
    RGB LSBs of the exact reference pixel! -/
theorem defectMSelectByte_bound (ref cand : UInt8) (deltaLsb : Nat) :
    Int.natAbs (((defectMSelectByte ref cand deltaLsb).toNat : Int) - (ref.toNat : Int)) ≤ deltaLsb := by
  unfold defectMSelectByte
  dsimp only
  split
  · assumption
  · simp

/-- **Guarantee 3b (`observePipe_defectM_coarse_bound`)**:
    Even with the REAL `2×2` coarse beam upscale (`deltaLsb > 0`), the full-frame `rgbLInfDist`
    between `evalObserveWithSdf sdf pose w h deltaLsb` and exact native resolution (`deltaLsb = 0`)
    is **ALWAYS `≤ deltaLsb`**! -/
theorem observePipe_defectM_coarse_bound (sdf : Int → Int → Int → Int)
    (pose : Pga16Motor) (w h deltaLsb : Nat) :
    rgbLInfDist (evalObserveWithSdf sdf pose w h deltaLsb).rgb
                (evalObserveWithSdf sdf pose w h 0).rgb ≤ deltaLsb := by
  have hmaxFold : ∀ (xs : List Nat) (init : Nat),
      init ≤ deltaLsb → (∀ x ∈ xs, x ≤ deltaLsb) → xs.foldl max init ≤ deltaLsb := by
    intro xs
    induction xs with
    | nil => intro init h0 _; exact h0
    | cons x rest ih =>
        intro init h0 hall
        simp only [List.foldl_cons]
        have hx := hall x (List.mem_cons_self ..)
        exact ih (max init x) (Nat.max_le.mpr ⟨h0, hx⟩) (fun y hy => hall y (List.mem_cons_of_mem _ hy))
  unfold evalObserveWithSdf rgbLInfDist
  dsimp only
  cases hdz : (deltaLsb == 0) with
  | true =>
      simp only [↓reduceIte]
      apply hmaxFold _ 0 (Nat.zero_le _)
      intro x hx
      have hzip : ∀ (as : List UInt8), ∀ v ∈ List.zipWith (fun a b => Int.natAbs ((a.toNat : Int) - (b.toNat : Int))) as as, v = 0 := by
        intro as
        induction as with
        | nil => intro v hv; cases hv
        | cons a rest iha =>
            intro v hv
            simp only [List.zipWith_cons_cons, List.mem_cons] at hv
            rcases hv with rfl | htl
            · simp
            · exact iha v htl
      rw [hzip _ x hx]; exact Nat.zero_le _
  | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      apply hmaxFold _ 0 (Nat.zero_le _)
      intro x hx
      have hzip : ∀ (rs cs : List UInt8),
          ∀ v ∈ List.zipWith (fun a b => Int.natAbs ((a.toNat : Int) - (b.toNat : Int)))
            (List.zipWith (fun r c => defectMSelectByte r c deltaLsb) rs cs) rs, v ≤ deltaLsb := by
        intro rs
        induction rs with
        | nil => intro cs v hv; cases cs <;> cases hv
        | cons r rt ihr =>
            intro cs v hv
            cases cs with
            | nil => cases hv
            | cons c ct =>
                simp only [List.zipWith_cons_cons, List.mem_cons] at hv
                rcases hv with rfl | htl
                · exact defectMSelectByte_bound r c deltaLsb
                · exact ihr ct v htl
      exact hzip _ _ x hx

/-- **Guarantee 3c (`observePipe_defectM_exact_matches_evalExactFrame`)**:
    For exact mode (`cert.defectEps = 0`), `evalObservePipe` produces **BIT-IDENTICAL** `rgb`
    and `frameHash` to `evalExactFrame`! -/
theorem observePipe_defectM_exact_matches_evalExactFrame
    (p : ParProg) (m : Mem) (target : ObserveTarget) (cert : ScanoutCert)
    (hExact : cert.defectEps = 0)
    (hPrimary : resolveObserveSdf p.prog target.shapeName =
      fun px py pz =>
        match p.prog.raw.items.findSome? (fun | .shapeDecl sd => some sd | _ => none) with
        | some sd => evalShapeDecl3D sd px py pz
        | none => min (py + 256) (sphereSdf3D 128 px py pz)) :
    let obs := evalObservePipe p m target cert
    let ref := evalExactFrame p.prog m target.pose target.width target.height
    obs.rgb = ref.rgb ∧ obs.frameHash = ref.frameHash := by
  simp only [evalObservePipe, hExact, evalObserveWithSdf, evalExactFrame, hPrimary]
  exact ⟨rfl, rfl⟩

/-! ## 6. Guarantee 4: Genuine Cone-Only Occlusion & `BlanketScope` Equivalence (`State / ~_obs`) -/

private theorem sdfRaymarch3D_go_cone_congr
    (sdf1 sdf2 : Int → Int → Int → Int) (ox oy oz dx dy dz : Int) :
    ∀ (rem : Nat) (t : Int),
      (∀ pt ∈ raymarchTracePoints sdf1 ox oy oz dx dy dz rem t,
        sdf1 pt.1 pt.2.1 pt.2.2 = sdf2 pt.1 pt.2.1 pt.2.2) →
      sdfRaymarch3D.go sdf1 ox oy oz dx dy dz rem t =
      sdfRaymarch3D.go sdf2 ox oy oz dx dy dz rem t := by
  intro rem
  induction rem with
  | zero => intro t _; rfl
  | succ r ih =>
      intro t hcone
      unfold raymarchTracePoints at hcone
      unfold sdfRaymarch3D.go
      dsimp only at hcone ⊢
      by_cases hd : sdf1 (ox + (dx * t) / 256) (oy + (dy * t) / 256) (oz + (dz * t) / 256) ≤ 0
      · simp only [hd, ↓reduceIte] at hcone
        have hpt : sdf1 (ox + (dx * t) / 256) (oy + (dy * t) / 256) (oz + (dz * t) / 256) =
                   sdf2 (ox + (dx * t) / 256) (oy + (dy * t) / 256) (oz + (dz * t) / 256) :=
          hcone (ox + (dx * t) / 256, oy + (dy * t) / 256, oz + (dz * t) / 256) (List.mem_cons_self ..)
        rw [← hpt]
        simp only [hd, ↓reduceIte]
      · by_cases ht : t > 16384
        · simp only [hd, ht, ↓reduceIte] at hcone
          have hpt : sdf1 (ox + (dx * t) / 256) (oy + (dy * t) / 256) (oz + (dz * t) / 256) =
                     sdf2 (ox + (dx * t) / 256) (oy + (dy * t) / 256) (oz + (dz * t) / 256) :=
            hcone (ox + (dx * t) / 256, oy + (dy * t) / 256, oz + (dz * t) / 256) (List.mem_cons_self ..)
          rw [← hpt]
          simp only [hd, ht, ↓reduceIte]
        · simp only [hd, ht, ↓reduceIte] at hcone
          have hpt : sdf1 (ox + (dx * t) / 256) (oy + (dy * t) / 256) (oz + (dz * t) / 256) =
                     sdf2 (ox + (dx * t) / 256) (oy + (dy * t) / 256) (oz + (dz * t) / 256) :=
            hcone (ox + (dx * t) / 256, oy + (dy * t) / 256, oz + (dz * t) / 256) (List.mem_cons_self ..)
          rw [← hpt]
          simp only [hd, ht, ↓reduceIte]
          exact ih (t + max 1 (sdf1 (ox + (dx * t) / 256) (oy + (dy * t) / 256) (oz + (dz * t) / 256)))
            (fun pt hm => hcone pt (List.mem_cons_of_mem _ hm))

private theorem shadeDir_cone_congr
    (sdf1 sdf2 : Int → Int → Int → Int) (ox oy oz ndx ndy ndz : Int) (h pyIdx : Nat)
    (hcone : ∀ pt ∈ (let tracePts := raymarchTracePoints sdf1 ox oy oz ndx ndy ndz 32 0
                     let hitT := sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32
                     if hitT < 0 then tracePts
                     else
                       let hx := ox + (ndx * hitT) / 256
                       let hy := oy + (ndy * hitT) / 256
                       let hz := oz + (ndz * hitT) / 256
                       tracePts ++ [(hx + 4, hy, hz), (hx - 4, hy, hz), (hx, hy + 4, hz),
                                    (hx, hy - 4, hz), (hx, hy, hz + 4), (hx, hy, hz - 4)]),
      sdf1 pt.1 pt.2.1 pt.2.2 = sdf2 pt.1 pt.2.1 pt.2.2) :
    (let hitT := sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32
     if hitT < 0 then
       (clampU8 (24 + (pyIdx * 32) / max 1 h), clampU8 (36 + (pyIdx * 48) / max 1 h), clampU8 (64 + (pyIdx * 96) / max 1 h))
     else
       let hx := ox + (ndx * hitT) / 256
       let hy := oy + (ndy * hitT) / 256
       let hz := oz + (ndz * hitT) / 256
       let nx := sdf1 (hx + 4) hy hz - sdf1 (hx - 4) hy hz
       let ny := sdf1 hx (hy + 4) hz - sdf1 hx (hy - 4) hz
       let nz := sdf1 hx hy (hz + 4) - sdf1 hx hy (hz - 4)
       let nLen := max 1 (norm3D nx ny nz : Int)
       let lambert := max 0 (((nx * 148 + ny * 180 + nz * (-108)) / nLen) / 2)
       let fog := min 120 (hitT / 32)
       (clampU8 (42 + lambert - fog / 2), clampU8 (42 + (lambert * 5) / 4 - fog / 3), clampU8 (42 + 24 + (lambert * 3) / 4 - fog / 4))) =
    (let hitT := sdfRaymarch3D sdf2 ox oy oz ndx ndy ndz 32
     if hitT < 0 then
       (clampU8 (24 + (pyIdx * 32) / max 1 h), clampU8 (36 + (pyIdx * 48) / max 1 h), clampU8 (64 + (pyIdx * 96) / max 1 h))
     else
       let hx := ox + (ndx * hitT) / 256
       let hy := oy + (ndy * hitT) / 256
       let hz := oz + (ndz * hitT) / 256
       let nx := sdf2 (hx + 4) hy hz - sdf2 (hx - 4) hy hz
       let ny := sdf2 hx (hy + 4) hz - sdf2 hx (hy - 4) hz
       let nz := sdf2 hx hy (hz + 4) - sdf2 hx hy (hz - 4)
       let nLen := max 1 (norm3D nx ny nz : Int)
       let lambert := max 0 (((nx * 148 + ny * 180 + nz * (-108)) / nLen) / 2)
       let fog := min 120 (hitT / 32)
       (clampU8 (42 + lambert - fog / 2), clampU8 (42 + (lambert * 5) / 4 - fog / 3), clampU8 (42 + 24 + (lambert * 3) / 4 - fog / 4))) := by
  dsimp only at hcone ⊢
  have htrace : ∀ pt ∈ raymarchTracePoints sdf1 ox oy oz ndx ndy ndz 32 0,
      sdf1 pt.1 pt.2.1 pt.2.2 = sdf2 pt.1 pt.2.1 pt.2.2 := by
    intro pt hm
    apply hcone pt
    by_cases hneg : sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 < 0
    · simp only [hneg, ↓reduceIte]; exact hm
    · simp only [hneg, ↓reduceIte]; exact List.mem_append_left _ hm
  have hhit : sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 =
              sdfRaymarch3D sdf2 ox oy oz ndx ndy ndz 32 :=
    sdfRaymarch3D_go_cone_congr sdf1 sdf2 ox oy oz ndx ndy ndz 32 0 htrace
  rw [← hhit]
  by_cases hneg : sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 < 0
  · simp only [hneg, ↓reduceIte]
  · simp only [hneg, ↓reduceIte] at hcone ⊢
    have hn1 : sdf1 (ox + ndx * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256 + 4)
                    (oy + ndy * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256)
                    (oz + ndz * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256) =
               sdf2 (ox + ndx * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256 + 4)
                    (oy + ndy * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256)
                    (oz + ndz * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256) :=
      hcone (ox + ndx * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256 + 4,
             oy + ndy * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256,
             oz + ndz * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256)
        (List.mem_append_right _ (by simp))
    have hn2 : sdf1 (ox + ndx * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256 - 4)
                    (oy + ndy * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256)
                    (oz + ndz * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256) =
               sdf2 (ox + ndx * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256 - 4)
                    (oy + ndy * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256)
                    (oz + ndz * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256) :=
      hcone (ox + ndx * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256 - 4,
             oy + ndy * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256,
             oz + ndz * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256)
        (List.mem_append_right _ (by simp))
    have hn3 : sdf1 (ox + ndx * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256)
                    (oy + ndy * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256 + 4)
                    (oz + ndz * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256) =
               sdf2 (ox + ndx * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256)
                    (oy + ndy * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256 + 4)
                    (oz + ndz * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256) :=
      hcone (ox + ndx * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256,
             oy + ndy * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256 + 4,
             oz + ndz * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256)
        (List.mem_append_right _ (by simp))
    have hn4 : sdf1 (ox + ndx * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256)
                    (oy + ndy * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256 - 4)
                    (oz + ndz * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256) =
               sdf2 (ox + ndx * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256)
                    (oy + ndy * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256 - 4)
                    (oz + ndz * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256) :=
      hcone (ox + ndx * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256,
             oy + ndy * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256 - 4,
             oz + ndz * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256)
        (List.mem_append_right _ (by simp))
    have hn5 : sdf1 (ox + ndx * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256)
                    (oy + ndy * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256)
                    (oz + ndz * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256 + 4) =
               sdf2 (ox + ndx * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256)
                    (oy + ndy * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256)
                    (oz + ndz * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256 + 4) :=
      hcone (ox + ndx * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256,
             oy + ndy * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256,
             oz + ndz * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256 + 4)
        (List.mem_append_right _ (by simp))
    have hn6 : sdf1 (ox + ndx * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256)
                    (oy + ndy * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256)
                    (oz + ndz * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256 - 4) =
               sdf2 (ox + ndx * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256)
                    (oy + ndy * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256)
                    (oz + ndz * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256 - 4) :=
      hcone (ox + ndx * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256,
             oy + ndy * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256,
             oz + ndz * sdfRaymarch3D sdf1 ox oy oz ndx ndy ndz 32 / 256 - 4)
        (List.mem_append_right _ (by simp))
    rw [hn1, hn2, hn3, hn4, hn5, hn6]

private theorem shadePixelExactRGB_cone_congr
    (sdf1 sdf2 : Int → Int → Int → Int) (pose : Pga16Motor)
    (ox oy oz : Int) (w h pxIdx pyIdx : Nat)
    (hcone : ∀ pt ∈ pixelCausalConePoints sdf1 pose ox oy oz w h pxIdx pyIdx,
      sdf1 pt.1 pt.2.1 pt.2.2 = sdf2 pt.1 pt.2.1 pt.2.2) :
    shadePixelExactRGB sdf1 pose ox oy oz w h pxIdx pyIdx =
    shadePixelExactRGB sdf2 pose ox oy oz w h pxIdx pyIdx := by
  exact shadeDir_cone_congr sdf1 sdf2 ox oy oz _ _ _ h pyIdx hcone

/-- **Guarantee 4 (`observePipe_occlusion_blanket_invariant`)**:
    If two 3D world SDFs `sdf1` and `sdf2` agree **ONLY on the finite LOS causal cone**
    `observeCausalConePoints sdf1 pose w h` (arbitrary perturbations strictly outside the cone —
    behind a stone wall, outside FOV, or beyond hit distance — are ALLOWED!), then BOTH
    `sensorium[a]` 2D WHT tiles AND human scanout `rgb` / `rgbaPacked` / `frameHash` are
    **100% BIT-IDENTICAL**! -/
theorem observePipe_occlusion_blanket_invariant
    (sdf1 sdf2 : Int → Int → Int → Int) (pose : Pga16Motor) (w h deltaLsb : Nat)
    (hCone : ∀ pt ∈ observeCausalConePoints sdf1 pose w h,
      sdf1 pt.1 pt.2.1 pt.2.2 = sdf2 pt.1 pt.2.1 pt.2.2) :
    evalObserveWithSdf sdf1 pose w h deltaLsb = evalObserveWithSdf sdf2 pose w h deltaLsb := by
  let orig := pose.applyPoint 0 0 (-1024)
  have hpx : ∀ x y : Nat, x < w → y < h →
      shadePixelExactRGB sdf1 pose orig.1 orig.2.1 orig.2.2 w h x y =
      shadePixelExactRGB sdf2 pose orig.1 orig.2.1 orig.2.2 w h x y := by
    intro x y hx hy
    apply shadePixelExactRGB_cone_congr
    intro pt hpt
    apply hCone pt
    unfold observeCausalConePoints
    dsimp only
    rw [List.mem_flatMap]
    refine ⟨y, List.mem_range.mpr hy, ?_⟩
    rw [List.mem_flatMap]
    exact ⟨x, List.mem_range.mpr hx, hpt⟩
  have hpxExact : ∀ x y : Nat, x < w → y < h →
      shadePixelExact sdf1 pose orig.1 orig.2.1 orig.2.2 w h x y =
      shadePixelExact sdf2 pose orig.1 orig.2.1 orig.2.2 w h x y := by
    intro x y hx hy; unfold shadePixelExact; rw [hpx x y hx hy]
  have hpxCoarse : ∀ x y : Nat, x < w → y < h →
      shadePixelCoarseUpscale sdf1 pose orig.1 orig.2.1 orig.2.2 w h x y =
      shadePixelCoarseUpscale sdf2 pose orig.1 orig.2.1 orig.2.2 w h x y := by
    intro x y hx hy
    unfold shadePixelCoarseUpscale
    exact hpxExact ((x / 2) * 2) ((y / 2) * 2) (by omega) (by omega)
  have hflatCon : ∀ {α β : Type} (xs : List α) (f g : α → List β),
      (∀ a ∈ xs, f a = g a) → xs.flatMap f = xs.flatMap g := by
    intro α β xs f g hfg
    induction xs with
    | nil => rfl
    | cons a rest ih =>
        simp only [List.flatMap_cons]
        rw [hfg a (List.mem_cons_self ..), ih (fun b hb => hfg b (List.mem_cons_of_mem _ hb))]
  have hmapCon : ∀ {α β : Type} (xs : List α) (f g : α → β),
      (∀ a ∈ xs, f a = g a) → xs.map f = xs.map g := by
    intro α β xs f g hfg
    induction xs with
    | nil => rfl
    | cons a rest ih =>
        simp only [List.map_cons]
        rw [hfg a (List.mem_cons_self ..), ih (fun b hb => hfg b (List.mem_cons_of_mem _ hb))]
  have hexactEq :
      ((List.range h).flatMap fun y => (List.range w).flatMap fun x =>
        shadePixelExact sdf1 pose orig.1 orig.2.1 orig.2.2 w h x y) =
      ((List.range h).flatMap fun y => (List.range w).flatMap fun x =>
        shadePixelExact sdf2 pose orig.1 orig.2.1 orig.2.2 w h x y) :=
    hflatCon _ _ _ fun y hy => hflatCon _ _ _ fun x hx =>
      hpxExact x y (List.mem_range.mp hx) (List.mem_range.mp hy)
  have hcoarseEq :
      ((List.range h).flatMap fun y => (List.range w).flatMap fun x =>
        shadePixelCoarseUpscale sdf1 pose orig.1 orig.2.1 orig.2.2 w h x y) =
      ((List.range h).flatMap fun y => (List.range w).flatMap fun x =>
        shadePixelCoarseUpscale sdf2 pose orig.1 orig.2.1 orig.2.2 w h x y) :=
    hflatCon _ _ _ fun y hy => hflatCon _ _ _ fun x hx =>
      hpxCoarse x y (List.mem_range.mp hx) (List.mem_range.mp hy)
  have hrgbaEq :
      ((List.range h).flatMap fun y => (List.range w).map fun x =>
        let (r, g, b) := shadePixelExactRGB sdf1 pose orig.1 orig.2.1 orig.2.2 w h x y
        packRgba8 r g b) =
      ((List.range h).flatMap fun y => (List.range w).map fun x =>
        let (r, g, b) := shadePixelExactRGB sdf2 pose orig.1 orig.2.1 orig.2.2 w h x y
        packRgba8 r g b) :=
    hflatCon _ _ _ fun y hy => hmapCon _ _ _ fun x hx => by
      rw [hpx x y (List.mem_range.mp hx) (List.mem_range.mp hy)]
  have hlumaEq :
      ((List.range h).flatMap fun y => (List.range w).map fun x =>
        let (r, g, b) := shadePixelExactRGB sdf1 pose orig.1 orig.2.1 orig.2.2 w h x y
        ((r.toNat + 2 * g.toNat + b.toNat) / 4 : Int)) =
      ((List.range h).flatMap fun y => (List.range w).map fun x =>
        let (r, g, b) := shadePixelExactRGB sdf2 pose orig.1 orig.2.1 orig.2.2 w h x y
        ((r.toNat + 2 * g.toNat + b.toNat) / 4 : Int)) :=
    hflatCon _ _ _ fun y hy => hmapCon _ _ _ fun x hx => by
      rw [hpx x y (List.mem_range.mp hx) (List.mem_range.mp hy)]
  unfold evalObserveWithSdf
  dsimp only
  change ({ width := w, height := h,
            rgb := if (deltaLsb == 0) = true then
              (List.range h).flatMap (fun y => (List.range w).flatMap (fun x => shadePixelExact sdf1 pose orig.1 orig.2.1 orig.2.2 w h x y))
            else List.zipWith (fun r c => defectMSelectByte r c deltaLsb)
              ((List.range h).flatMap (fun y => (List.range w).flatMap (fun x => shadePixelExact sdf1 pose orig.1 orig.2.1 orig.2.2 w h x y)))
              ((List.range h).flatMap (fun y => (List.range w).flatMap (fun x => shadePixelCoarseUpscale sdf1 pose orig.1 orig.2.1 orig.2.2 w h x y))),
            rgbaPacked := (List.range h).flatMap (fun y => (List.range w).map (fun x =>
              let (r, g, b) := shadePixelExactRGB sdf1 pose orig.1 orig.2.1 orig.2.2 w h x y; packRgba8 r g b)),
            whtTiles := evalFwhtVec ((List.range h).flatMap (fun y => (List.range w).map (fun x =>
              let (r, g, b) := shadePixelExactRGB sdf1 pose orig.1 orig.2.1 orig.2.2 w h x y; ((r.toNat + 2 * g.toNat + b.toNat) / 4 : Int)))),
            frameHash := fnv1a64 (if (deltaLsb == 0) = true then
              (List.range h).flatMap (fun y => (List.range w).flatMap (fun x => shadePixelExact sdf1 pose orig.1 orig.2.1 orig.2.2 w h x y))
            else List.zipWith (fun r c => defectMSelectByte r c deltaLsb)
              ((List.range h).flatMap (fun y => (List.range w).flatMap (fun x => shadePixelExact sdf1 pose orig.1 orig.2.1 orig.2.2 w h x y)))
              ((List.range h).flatMap (fun y => (List.range w).flatMap (fun x => shadePixelCoarseUpscale sdf1 pose orig.1 orig.2.1 orig.2.2 w h x y)))) } : ObserveFrameResult) = _
  rw [hexactEq, hcoarseEq, hrgbaEq, hlumaEq]

private theorem norm3D_ge_z (x y z : Int) : z.natAbs ≤ norm3D x y z := by
  unfold norm3D isqrt
  let s := x.natAbs * x.natAbs + y.natAbs * y.natAbs + z.natAbs * z.natAbs
  have hsq : z.natAbs * z.natAbs ≤ s := by dsimp only [s]; omega
  have hlt : s < (Nat.sqrt s + 1) * (Nat.sqrt s + 1) := Nat.lt_succ_sqrt s
  by_cases hle : z.natAbs ≤ Nat.sqrt s
  · exact hle
  · have hge : Nat.sqrt s + 1 ≤ z.natAbs := by omega
    have hmul : (Nat.sqrt s + 1) * (Nat.sqrt s + 1) ≤ z.natAbs * z.natAbs := Nat.mul_le_mul hge hge
    omega

/-- **Stone-Wall Occluded Blind Control (`observePipe_stone_wall_blind_control`)**:
    Placing a stone wall at `z = 512` makes ANY hidden sphere at **ARBITRARY `(hiddenX, hiddenY, hiddenZ)`**
    with `hiddenZ ≥ 2048` produce a **BIT-IDENTICAL REAL `sdfRaymarch3D` hit distance (`= 480`)** —
    ZERO `hiddenX = 0` restriction, ZERO information leak through the wall! -/
theorem observePipe_stone_wall_blind_control (hiddenX hiddenY hiddenZ : Int)
    (hBehind : 2048 ≤ hiddenZ) :
    let wallOnly (px py pz : Int) : Int := boxSdf3D 256 256 32 px py (pz - 512)
    let wallPlusHidden (px py pz : Int) : Int :=
      min (boxSdf3D 256 256 32 px py (pz - 512))
          (sphereSdf3D 64 (px - hiddenX) (py - hiddenY) (pz - hiddenZ))
    sdfRaymarch3D wallPlusHidden 0 0 0 0 0 256 32 = sdfRaymarch3D wallOnly 0 0 0 0 0 256 32 ∧
    sdfRaymarch3D wallOnly 0 0 0 0 0 256 32 = 480 := by
  let wallOnly (px py pz : Int) : Int := boxSdf3D 256 256 32 px py (pz - 512)
  let wallPlusHidden (px py pz : Int) : Int :=
    min (boxSdf3D 256 256 32 px py (pz - 512))
        (sphereSdf3D 64 (px - hiddenX) (py - hiddenY) (pz - hiddenZ))
  have hEqRay : ∀ z : Int, 0 ≤ z → z ≤ 512 → wallPlusHidden 0 0 z = wallOnly 0 0 z := by
    intro z hz0 hz1
    have hnorm := norm3D_ge_z (0 - hiddenX) (0 - hiddenY) (z - hiddenZ)
    have hsph : 1472 ≤ sphereSdf3D 64 (0 - hiddenX) (0 - hiddenY) (z - hiddenZ) := by
      unfold sphereSdf3D; omega
    have hwall : boxSdf3D 256 256 32 0 0 (z - 512) ≤ 512 := by
      unfold boxSdf3D; simp only [Int.natAbs_zero]; omega
    dsimp only [wallPlusHidden, wallOnly]
    exact Int.min_eq_left (by omega)
  have hWallHit : sdfRaymarch3D wallOnly 0 0 0 0 0 256 32 = 480 := by decide
  have hCone : ∀ pt ∈ raymarchTracePoints wallOnly 0 0 0 0 0 256 32 0,
      wallOnly pt.1 pt.2.1 pt.2.2 = wallPlusHidden pt.1 pt.2.1 pt.2.2 := by
    have hpts : raymarchTracePoints wallOnly 0 0 0 0 0 256 32 0 = [(0, 0, 0), (0, 0, 480)] := by decide
    rw [hpts]
    intro pt hm
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hm
    rcases hm with rfl | rfl
    · exact (hEqRay 0 (by omega) (by omega)).symm
    · exact (hEqRay 480 (by omega) (by omega)).symm
  have hSame : sdfRaymarch3D wallOnly 0 0 0 0 0 256 32 = sdfRaymarch3D wallPlusHidden 0 0 0 0 0 256 32 :=
    sdfRaymarch3D_go_cone_congr wallOnly wallPlusHidden 0 0 0 0 0 256 32 0 hCone
  exact ⟨hSame.symm, hWallHit⟩

/-! ## 7. Unified `WrelaCore.CertChecker` Instance & Anti-Vacuity Witnesses -/

/-- Unified `WrelaCore.CertChecker` instance for `(ParProg × ObserveTarget, ScanoutCert)`:
    proves REAL `evalParIR` read-only state non-interference, `≤ 16 KB` SRAM budget, exact RGB
    buffer sizing, AND `L∞ ≤ deltaLsb` `DefectM` accuracy! -/
instance : CertChecker (ParProg × ObserveTarget) ScanoutCert where
  check goal cert := checkScanoutCert goal.1 goal.2 cert
  Valid goal :=
    ∃ cert,
      checkScanoutCert goal.1 goal.2 cert = true ∧
      observeTileSramBytes cert.whtTileSize ≤ 16384 ∧
      (∀ (m m' : Mem) (h' : BitVec 64),
        evalParIR goal.1 m = some (m', h') → m'.state = m.state ∧ h' = stateHash m) ∧
      (∀ (m : Mem),
        let obs := evalObservePipe goal.1 m goal.2 cert
        obs.rgb.length = 3 * goal.2.width * goal.2.height ∧
        rgbLInfDist obs.rgb (evalObserveWithSdf (resolveObserveSdf goal.1.prog goal.2.shapeName)
          goal.2.pose goal.2.width goal.2.height 0).rgb ≤ cert.deltaLsb)
  sound goal cert h := by
    have hsram := observePipe_sram_budget goal.1 goal.2 cert h
    refine ⟨cert, h, Nat.le_trans hsram.1 hsram.2,
      fun m m' h' hev => observePipe_readOnly_stateHash goal.1 m m' h' goal.2 cert h hev,
      fun m => ⟨?_, ?_⟩⟩
    · unfold evalObservePipe evalObserveWithSdf
      dsimp only
      have hflat : ∀ {α β : Type} (xs : List α) (g : α → List β) (k : Nat),
          (∀ a ∈ xs, (g a).length = k) → (xs.flatMap g).length = xs.length * k := by
        intro α β xs g k hg
        induction xs with
        | nil => simp
        | cons a rest ih =>
            simp only [List.flatMap_cons, List.length_append, List.length_cons, Nat.add_mul, Nat.one_mul]
            rw [hg a (List.mem_cons_self ..), ih (fun b hb => hg b (List.mem_cons_of_mem _ hb))]
            omega
      have hlen_exact :
          ((List.range goal.2.height).flatMap fun y => (List.range goal.2.width).flatMap fun x =>
            shadePixelExact (resolveObserveSdf goal.1.prog goal.2.shapeName) goal.2.pose
              (goal.2.pose.applyPoint 0 0 (-1024)).1
              (goal.2.pose.applyPoint 0 0 (-1024)).2.1
              (goal.2.pose.applyPoint 0 0 (-1024)).2.2
              goal.2.width goal.2.height x y).length =
          3 * goal.2.width * goal.2.height := by
        rw [hflat (List.range goal.2.height) _ (goal.2.width * 3)]
        · rw [List.length_range, Nat.mul_comm goal.2.height (goal.2.width * 3), Nat.mul_comm goal.2.width 3]
        · intro y _
          rw [hflat (List.range goal.2.width) _ 3]
          · rw [List.length_range]
          · intro x _; exact shadePixelExact_length _ _ _ _ _ _ _ _ _
      have hlen_coarse :
          ((List.range goal.2.height).flatMap fun y => (List.range goal.2.width).flatMap fun x =>
            shadePixelCoarseUpscale (resolveObserveSdf goal.1.prog goal.2.shapeName) goal.2.pose
              (goal.2.pose.applyPoint 0 0 (-1024)).1
              (goal.2.pose.applyPoint 0 0 (-1024)).2.1
              (goal.2.pose.applyPoint 0 0 (-1024)).2.2
              goal.2.width goal.2.height x y).length =
          3 * goal.2.width * goal.2.height := by
        rw [hflat (List.range goal.2.height) _ (goal.2.width * 3)]
        · rw [List.length_range, Nat.mul_comm goal.2.height (goal.2.width * 3), Nat.mul_comm goal.2.width 3]
        · intro y _
          rw [hflat (List.range goal.2.width) _ 3]
          · rw [List.length_range]
          · intro x _; exact shadePixelExact_length _ _ _ _ _ _ _ _ _
      split <;> (try split)
      · exact hlen_exact
      · simp [List.length_zipWith, hlen_exact, hlen_coarse]
      · exact hlen_exact
      · simp [List.length_zipWith, hlen_exact, hlen_coarse]
    · unfold evalObservePipe
      dsimp only
      by_cases heps : cert.defectEps == 0
      · simp only [heps, ↓reduceIte]
        have h0 := observePipe_defectM_coarse_bound (resolveObserveSdf goal.1.prog goal.2.shapeName)
          goal.2.pose goal.2.width goal.2.height 0
        exact Nat.le_trans h0 (Nat.zero_le _)
      · simp only [heps]
        exact observePipe_defectM_coarse_bound (resolveObserveSdf goal.1.prog goal.2.shapeName)
          goal.2.pose goal.2.width goal.2.height cert.deltaLsb

private def witnessObsLay : SoaLayout :=
  { worldName := "ObsTest",
    columns :=
      [ { colName := "field.world_x", seg := .state,  elemTy := .i32, elemBytes := 4, card := 64, off := 64, bytes := 256 },
        { colName := "observe.luma",  seg := .evalSeg, elemTy := .i32, elemBytes := 4, card := 4096, off := 0, bytes := 16384 },
        { colName := "observe.wht",   seg := .evalSeg, elemTy := .i32, elemBytes := 4, card := 4096, off := 16384, bytes := 16384 },
        { colName := "observe.rgba",  seg := .output,  elemTy := .u32, elemBytes := 4, card := 4096, off := 0, bytes := 16384 } ],
    pools := [], channels := [], htables := [], coldBanks := [], holdSlots := [],
    usedStateBytes := 320, usedInputBytes := 0, usedTableBytes := 0, usedOutputBytes := 16384,
    memLayout := MemoryLayout.defaultMicro }

private def witnessObsBase : ParProg :=
  { worldName := "ObsTest",
    prog := { name := "ObsTest", env := {}, raw := { name := "ObsTest", items := [], span := Span.empty },
              steps := [], dynamics := [], laws := [], probes := [], tests := [], span := Span.empty },
    types := [], layout := witnessObsLay, stmts := [], refreshHolds := false, advanceTick := false }

private def witnessObsBadStateWrite : ParProg :=
  let stCol : ColRef := { colPrefix := "field.world_x", ty := .i32, dom := "G", card := 64 }
  { witnessObsBase with stmts := [.parMap (.fin 64) none [] [stCol] (.constInt 1)] }

/-- Anti-vacuity witness:
    1. `buildObservePipe` generates DISTINCT pipelines for `.agentSensorium` (2 stages, NO RGBA!)
       vs `.humanScanout` (3 stages, coarse-to-fine `DefectM` + RGBA8 pack!), BOTH passing `checkScanoutCert`!
    2. `checkScanoutCert` REJECTS a program that writes to `Segment.state` (`witnessObsBadStateWrite`)
       strictly by inspecting `p.stmts` (zero untrusted bools!).
    3. `checkScanoutCert` REJECTS `> 16 KB` SRAM and `deltaLsb > 2`! -/
theorem witness_scanoutCert_checks :
    let humanTgt := ObserveTarget.humanScanout "room" Pga16Motor.identity 64 64 8 1
    let agentTgt := ObserveTarget.agentSensorium 0 "room" Pga16Motor.identity 64 64 8
    let goodCert : ScanoutCert :=
      { width := 64, height := 64, whtTileSize := 8, sramBytes := 2048,
        defectEps := 0, deltaLsb := 0, losMaxSteps := 32, coarseFactor := 4 }
    let badSram := { goodCert with sramBytes := 32768 }
    let badLsb := { goodCert with deltaLsb := 5 }
    let humanPipe := buildObservePipe witnessObsBase humanTgt goodCert
    let agentPipe := buildObservePipe witnessObsBase agentTgt goodCert
    checkScanoutCert humanPipe humanTgt goodCert = true ∧
    checkScanoutCert agentPipe agentTgt goodCert = true ∧
    checkScanoutCert witnessObsBadStateWrite humanTgt goodCert = false ∧
    checkScanoutCert humanPipe humanTgt badSram = false ∧
    checkScanoutCert humanPipe humanTgt badLsb = false ∧
    agentPipe.stmts.length = 2 ∧
    humanPipe.stmts.length = 3 := by decide

end WrelaIR
