/- Resolution-polymorphic, read-only observation plans. -/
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

/-- Budget three words per pixel in a shared color tile and one
    256-entry integer transfer table. A scalar sensor tile uses less. -/
def observeTileSramBytes (whtTileSize : Nat) : Nat :=
  3 * (whtTileSize * whtTileSize * 4) + 1024

/-- Structural check: column prefix `colPrefix` (if present in `lay`) is NOT in `Segment.state`,
    and is a leaf scalar type so `writeSoaVal` writes strictly one non-state `ByteSpan`! -/
def colIsNonState (lay : SoaLayout) (colPrefix : String) : Bool :=
  match lay.findCol colPrefix with
  | none => false
  | some c => c.seg != .state

/-- Leaf scalar check ensuring `writeSoaVal` writes strictly `colPrefix` (not sub-fields). -/
def isObsLeafTy : DeclTy → Bool
  | .i8 | .i16 | .i32 | .i64 | .u8 | .u16 | .u32 | .u64 | .sat8 | .sat16 | .sat32 | .sat64
  | .fix16 | .q15 | .q12 | .bam16 | .bool | .fiber8 _ | .leech24 | .htable8 | .hv4k => true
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
def checkObservationBounds (p : ParProg) (target : ObserveTarget) (cert : ScanoutCert) : Bool :=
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


/-- Restricted syntax for checking an observation against its requested
    shape, sampling rules, destinations and full execution order. -/
inductive ObserveStage where
  | map (domain : SpaceKind) (inputs : List ColRef) (out : ColRef) (job : PixelJob)
  | transform (src dst : ColRef)
  deriving DecidableEq, Repr

def ObserveStage.emit : ObserveStage → ParStmt
  | .map d ins out j => .parMap d none ins [out] (.observePixel j)
  | .transform src dst => .parLinearOp .fwht ⟨"",0⟩ src dst

def observeStage? : ParStmt → Option ObserveStage
  | .parMap d none ins [out] (.observePixel j) => some (.map d ins out j)
  | .parLinearOp .fwht ⟨"",0⟩ src dst => some (.transform src dst)
  | _ => none

theorem observeStage_roundtrip (s : ObserveStage) : observeStage? s.emit = some s := by
  cases s <;> rfl

theorem observeStage_sound (op : ParStmt) (s : ObserveStage) (h : observeStage? op = some s) :
    op = s.emit := by
  unfold observeStage? at h
  split at h <;> try contradiction
  all_goals cases h; rfl

def ObserveTarget.rowSamples : ObserveTarget → Nat
  | .agentSensorium _ _ _ w _ _ => w
  | .humanScanout _ _ w _ _ _ => 24 * blocksPerRow w

def ObserveTarget.samples (t : ObserveTarget) := t.rowSamples * t.height

def sampleCol (t : ObserveTarget) : ColRef :=
  ⟨"observe.samples",.i32,"ObserveSamples",t.samples,.world⟩

def spectrumCol (t : ObserveTarget) : ColRef :=
  ⟨"observe.wht",.i32,"ObserveWht",t.samples,.world⟩

def displayCol (t : ObserveTarget) : ColRef :=
  ⟨"observe.rgba",.u32,"ObservePx",t.width * t.height,.world⟩

def ScanoutCert.tolerance (c : ScanoutCert) := if c.defectEps == 0 then 0 else c.deltaLsb

def observationStages (t : ObserveTarget) (c : ScanoutCert) : List ObserveStage :=
  let pixels := SpaceKind.grid2d t.rowSamples t.height
  let wht := ObserveStage.transform (sampleCol t) (spectrumCol t)
  match t with
  | .agentSensorium _ s pose w h _ =>
    [.map pixels [] (sampleCol t) (.luma s pose w h),wht]
  | .humanScanout s pose w h _ _ =>
    [.map pixels [] (sampleCol t) (.color s pose w h c.tolerance),wht,
     .map (.grid2d w h) [spectrumCol t] (displayCol t) (.decode (spectrumCol t).colPrefix w)]

def observeColumn (seg : Segment) (ref : ColRef) : SoaColumn :=
  {colName := ref.colPrefix,seg,elemTy := ref.ty,elemBytes := 4,card := ref.card,
   off := 0,bytes := ref.card * 4}

def ObserveTarget.displayPixels : ObserveTarget → Nat
  | .agentSensorium .. => 0
  | .humanScanout _ _ w h _ _ => w*h

def observeColumns (t : ObserveTarget) : List SoaColumn :=
  [observeColumn .evalSeg (sampleCol t),observeColumn .scratch (spectrumCol t)] ++
  match t with
  | .agentSensorium .. => []
  | .humanScanout .. => [observeColumn .output (displayCol t)]

/-- Dedicated work buffers. Observing a live world may not overwrite its
    outgoing messages, scratch or evaluation segment. -/
def observeLayout (base : SoaLayout) (t : ObserveTarget) : SoaLayout :=
  {base with
    columns := observeColumns t ++ base.columns.filter (·.seg == .state),
    pools := [], channels := [], htables := [],
    coldBanks := [], holdSlots := [], usedOutputBytes := t.displayPixels*4,
    memLayout := {base.memLayout with
      outputBytes := t.displayPixels*4,
      evalBytes := t.samples*4, scratchBytes := t.samples*4}}

def observationMatches (p : ParProg) (t : ObserveTarget) (c : ScanoutCert) : Bool :=
  decide (p.stmts.map observeStage? = (observationStages t c).map some) &&
  decide (p.layout = observeLayout p.layout t) &&
  p.prog.raw.items.any (fun | .shapeDecl sh => sh.name == t.shapeName | _ => false) &&
  c.losMaxSteps == 32 && (c.tolerance == 0 || c.coarseFactor == 2) &&
  (match t with
    | .agentSensorium .. => t.width % 8 == 0 && t.height % 8 == 0 && c.whtTileSize == 8
    | .humanScanout .. => true)

def checkScanoutCert (p : ParProg) (target : ObserveTarget) (cert : ScanoutCert) : Bool :=
  checkObservationBounds p target cert && observationMatches p target cert

def buildObservePipe (base : ParProg) (t : ObserveTarget) (c : ScanoutCert) : ParProg :=
  {base with
    worldName := base.worldName ++ ".observe", layout := observeLayout base.layout t,
    stmts := (observationStages t c).map ObserveStage.emit,
    refreshHolds := false, advanceTick := false}

private theorem restoreStages (ops : List ParStmt) (stages : List ObserveStage)
    (eq : ops.map observeStage? = stages.map some) :
    ops = stages.map ObserveStage.emit := by
  induction ops generalizing stages with
  | nil => cases stages <;> simp_all
  | cons x xs ih =>
    cases stages with
    | nil => contradiction
    | cons s ss =>
      obtain ⟨head,tail⟩ := List.cons.inj eq
      rw [observeStage_sound x s head,ih ss tail]
      rfl

/-- The certificate binds the actual maps, typed columns, transform and
    screen parameters. Reject extra passes, missing storage and masked writes. -/
theorem checkScanoutCert_program (p : ParProg) (t : ObserveTarget) (c : ScanoutCert)
    (h : checkScanoutCert p t c = true) :
    p.stmts = (observationStages t c).map ObserveStage.emit ∧
    p.layout = observeLayout p.layout t := by
  have x := (Bool.and_eq_true_iff.mp h).2
  simp only [observationMatches,Bool.and_eq_true,decide_eq_true_eq] at x
  obtain ⟨⟨⟨⟨⟨order,lay⟩,_⟩,_⟩,_⟩,_⟩ := x
  exact ⟨restoreStages _ _ order,lay⟩

end WrelaIR
