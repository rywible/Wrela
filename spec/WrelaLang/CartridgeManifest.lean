/-
  WrelaLang.CartridgeManifest — Phase 35 Part 3: Deterministic `CartridgeManifest` over `WrelaCore.Codec` + JSON.

  Emits a deterministic, self-describing ABI manifest for every elaborated `.Wrela 2.0` world:
  - `MemoryLayout` (`stateBytes`, `inputBytes`, `tableBytes`, `outputBytes`, `evalBytes`, `scratchBytes`)
  - Named `SoaColumn`s (`colName`, `seg`, `elemTy`, `elemBytes`, `elemMult`, `card`, `off`, `bytes`)
  - Named `PoolManifest` descriptors (`count`, `freeHead`, `activeMask`, `freeNext`, `gen` offsets)
  - Named `ChannelManifest` descriptors (`@input`/`@output`, `cap`, `head`, `tail`, `count`, `ringCols`)
  - Named `HTableManifest` descriptors (`cap`, `probeBound`, `occupied`, `keyCols`, `valCols`)
  - Named `ProbeManifest` descriptors (`name`, `tyTag`)
  - Named `ColdBankManifest` descriptors (`cortexName`, `bankName`, `slabBytes`, `lruBytes`, `delayTicks`)
  - Named `ObservePipeManifest` descriptors (`name`, `shapeName`, `width`, `height`, `rgbaBytes`,
    `whtTileSize`, `whtPyramidLevels`, `whtBytes`) for unified multi-resolution `ObservePipe` scanout
  - Named `LawManifest` entries (`name`, `status`)
  - Deterministic 64-bit `abiHash` (FNV-1a64 over the canonical `WrelaCore.Codec` byte stream)

  Kernel-checked theorems (zero `sorry`, axioms ⊆ `{propext, Quot.sound, Classical.choice}`):
  - `cartridgeManifest_codec_roundtrip`: exact lossless round-trip through `WrelaCore.Codec`.
  - `cartridgeManifest_codec_preserves_abiHash`: decoding an encoded manifest yields identical `abiHash`.
-/
import WrelaCore.Codec
import WrelaLang.SoaLayout
import WrelaLang.DeclEval

namespace WrelaLang

open WrelaCore

/-! ## 1. Manifest Data Model -/

/-- Verification status of a declared `law`. -/
inductive LawStatus where
  | pending
  | certified
  | refutable
  deriving DecidableEq, Repr, Inhabited

/-- Compact canonical manifest entry for one `SoaColumn`. -/
structure ColManifest where
  colName : String
  segTag : Nat     -- 0=state, 1=input, 2=table, 3=output, 4=evalSeg, 5=scratch
  tyTag : String   -- canonical type tag ("i32", "fix16", "fiber8<i16>", "leech24", "hv4k", ...)
  elemBytes : Nat
  elemMult : Nat := 1 -- per-element byte multiplier (> 1 for packed `enum.__payload` / `cortex` blobs)
  card : Nat
  off : Nat
  bytes : Nat
  deriving DecidableEq, Repr, Inhabited

structure PoolManifest where
  name : String
  maxCap : Nat
  countOff : Nat
  freeHeadOff : Nat
  activeMaskOff : Nat
  freeNextOff : Nat
  genOff : Nat
  deriving DecidableEq, Repr, Inhabited

structure ChannelManifest where
  name : String
  isInput : Nat    -- 1 = @input, 0 = @output
  cap : Nat
  tyTag : String
  headOff : Nat
  tailOff : Nat
  countOff : Nat
  ringCols : List String
  deriving DecidableEq, Repr, Inhabited

structure HTableManifest where
  name : String
  cap : Nat
  probeBound : Nat
  occupiedOff : Nat
  keyCols : List String
  valCols : List String
  deriving DecidableEq, Repr, Inhabited

structure ProbeManifest where
  name : String
  tyTag : String
  deriving DecidableEq, Repr, Inhabited

structure ColdBankManifest where
  cortexName : String
  bankName : String
  slabBytes : Nat
  lruBytes : Nat
  delayTicks : Nat
  deriving DecidableEq, Repr, Inhabited

/-- Descriptor for a compiled multi-resolution `ObservePipe` (packed `RGBA8` scanout + WHT pyramid). -/
structure ObservePipeManifest where
  name : String
  shapeName : String
  width : Nat
  height : Nat
  rgbaBytes : Nat
  whtTileSize : Nat
  whtPyramidLevels : Nat
  whtBytes : Nat
  deriving DecidableEq, Repr, Inhabited

structure LawManifest where
  name : String
  status : LawStatus
  deriving DecidableEq, Repr, Inhabited

/-- Complete deterministic `CartridgeManifest` emitted for an elaborated `.Wrela 2.0` world. -/
structure CartridgeManifest where
  version : Nat
  worldName : String
  layout : MemoryLayout
  columns : List ColManifest
  pools : List PoolManifest
  channels : List ChannelManifest
  htables : List HTableManifest
  probes : List ProbeManifest
  coldBanks : List ColdBankManifest
  observePipes : List ObservePipeManifest
  laws : List LawManifest
  abiHash : UInt64
  deriving DecidableEq, Repr

/-! ## 2. Canonical Type & Segment Tag Formatting -/

def segmentToTag : Segment → Nat
  | .state => 0
  | .input => 1
  | .table => 2
  | .output => 3
  | .evalSeg => 4
  | .scratch => 5

def declTyTag : DeclTy → String
  | .i8 => "i8"
  | .i16 => "i16"
  | .i32 => "i32"
  | .i64 => "i64"
  | .u8 => "u8"
  | .u16 => "u16"
  | .u32 => "u32"
  | .u64 => "u64"
  | .sat8 => "sat8"
  | .sat16 => "sat16"
  | .sat32 => "sat32"
  | .sat64 => "sat64"
  | .fix16 => "fix16"
  | .q15 => "q15"
  | .q12 => "q12"
  | .bam16 => "bam16"
  | .bool => "bool"
  | .hv4k => "hv4k"
  | .leech24 => "leech24"
  | .htable8 => "htable8"
  | .vec3 inner => s!"vec3<{declTyTag inner}>"
  | .fiber8 inner => s!"fiber8<{declTyTag inner}>"
  | .idx dom => s!"idx<{dom}>"
  | .named nm => nm

def lawStatusToNat : LawStatus → Nat
  | .pending => 0
  | .certified => 1
  | .refutable => 2

def natToLawStatus : Nat → LawStatus
  | 0 => .pending
  | 1 => .certified
  | _ => .refutable

theorem natToLawStatus_lawStatusToNat (s : LawStatus) :
    natToLawStatus (lawStatusToNat s) = s := by
  cases s <;> rfl

/-! ## 3. Canonical `WrelaCore.Codec` Instances With Proved Round-Trips -/

def lawStatusCodec : Codec LawStatus :=
  Codec.iso Codec.nat natToLawStatus lawStatusToNat natToLawStatus_lawStatusToNat

def memLayoutCodec : Codec MemoryLayout :=
  Codec.iso
    (Codec.prod Codec.nat
      (Codec.prod Codec.nat
        (Codec.prod Codec.nat
          (Codec.prod Codec.nat
            (Codec.prod Codec.nat
              (Codec.prod Codec.nat Codec.nat))))))
    (fun (sb, ib, tb, ob, eb, scb, man) =>
      { stateBytes := sb, inputBytes := ib, tableBytes := tb,
        outputBytes := ob, evalBytes := eb, scratchBytes := scb, maxAstNodes := man })
    (fun L => (L.stateBytes, L.inputBytes, L.tableBytes, L.outputBytes, L.evalBytes, L.scratchBytes, L.maxAstNodes))
    (fun L => by cases L; rfl)

def colManifestCodec : Codec ColManifest :=
  Codec.iso
    (Codec.prod Codec.string
      (Codec.prod Codec.nat
        (Codec.prod Codec.string
          (Codec.prod Codec.nat
            (Codec.prod Codec.nat
              (Codec.prod Codec.nat
                (Codec.prod Codec.nat Codec.nat)))))))
    (fun (cn, st, tt, eb, em, cd, of, by_) =>
      { colName := cn, segTag := st, tyTag := tt, elemBytes := eb, elemMult := em,
        card := cd, off := of, bytes := by_ })
    (fun c => (c.colName, c.segTag, c.tyTag, c.elemBytes, c.elemMult, c.card, c.off, c.bytes))
    (fun c => by cases c; rfl)

def poolManifestCodec : Codec PoolManifest :=
  Codec.iso
    (Codec.prod Codec.string
      (Codec.prod Codec.nat
        (Codec.prod Codec.nat
          (Codec.prod Codec.nat
            (Codec.prod Codec.nat
              (Codec.prod Codec.nat Codec.nat))))))
    (fun (nm, mc, co, fho, amo, fno, go) =>
      { name := nm, maxCap := mc, countOff := co, freeHeadOff := fho,
        activeMaskOff := amo, freeNextOff := fno, genOff := go })
    (fun p => (p.name, p.maxCap, p.countOff, p.freeHeadOff, p.activeMaskOff, p.freeNextOff, p.genOff))
    (fun p => by cases p; rfl)

def channelManifestCodec : Codec ChannelManifest :=
  Codec.iso
    (Codec.prod Codec.string
      (Codec.prod Codec.nat
        (Codec.prod Codec.nat
          (Codec.prod Codec.string
            (Codec.prod Codec.nat
              (Codec.prod Codec.nat
                (Codec.prod Codec.nat (Codec.list Codec.string))))))))
    (fun (nm, ii, cp, tt, ho, to_, co, rc) =>
      { name := nm, isInput := ii, cap := cp, tyTag := tt,
        headOff := ho, tailOff := to_, countOff := co, ringCols := rc })
    (fun c => (c.name, c.isInput, c.cap, c.tyTag, c.headOff, c.tailOff, c.countOff, c.ringCols))
    (fun c => by cases c; rfl)

def htableManifestCodec : Codec HTableManifest :=
  Codec.iso
    (Codec.prod Codec.string
      (Codec.prod Codec.nat
        (Codec.prod Codec.nat
          (Codec.prod Codec.nat
            (Codec.prod (Codec.list Codec.string) (Codec.list Codec.string))))))
    (fun (nm, cp, pb, oo, kc, vc) =>
      { name := nm, cap := cp, probeBound := pb, occupiedOff := oo, keyCols := kc, valCols := vc })
    (fun h => (h.name, h.cap, h.probeBound, h.occupiedOff, h.keyCols, h.valCols))
    (fun h => by cases h; rfl)

def probeManifestCodec : Codec ProbeManifest :=
  Codec.iso
    (Codec.prod Codec.string Codec.string)
    (fun (nm, tt) => { name := nm, tyTag := tt })
    (fun p => (p.name, p.tyTag))
    (fun p => by cases p; rfl)

def coldBankManifestCodec : Codec ColdBankManifest :=
  Codec.iso
    (Codec.prod Codec.string
      (Codec.prod Codec.string
        (Codec.prod Codec.nat
          (Codec.prod Codec.nat Codec.nat))))
    (fun (cx, bn, sb, lb, dt) =>
      { cortexName := cx, bankName := bn, slabBytes := sb, lruBytes := lb, delayTicks := dt })
    (fun b => (b.cortexName, b.bankName, b.slabBytes, b.lruBytes, b.delayTicks))
    (fun b => by cases b; rfl)

def observePipeManifestCodec : Codec ObservePipeManifest :=
  Codec.iso
    (Codec.prod Codec.string
      (Codec.prod Codec.string
        (Codec.prod Codec.nat
          (Codec.prod Codec.nat
            (Codec.prod Codec.nat
              (Codec.prod Codec.nat
                (Codec.prod Codec.nat Codec.nat)))))))
    (fun (nm, sn, w, h, rb, ts, lv, wb) =>
      { name := nm, shapeName := sn, width := w, height := h, rgbaBytes := rb,
        whtTileSize := ts, whtPyramidLevels := lv, whtBytes := wb })
    (fun o => (o.name, o.shapeName, o.width, o.height, o.rgbaBytes, o.whtTileSize, o.whtPyramidLevels, o.whtBytes))
    (fun o => by cases o; rfl)

def lawManifestCodec : Codec LawManifest :=
  Codec.iso
    (Codec.prod Codec.string lawStatusCodec)
    (fun (nm, st) => { name := nm, status := st })
    (fun l => (l.name, l.status))
    (fun l => by cases l; rfl)

/-- Canonical binary `WrelaCore.Codec` for `CartridgeManifest`. -/
def cartridgeManifestCodec : Codec CartridgeManifest :=
  Codec.iso
    (Codec.prod Codec.nat
      (Codec.prod Codec.string
        (Codec.prod memLayoutCodec
          (Codec.prod (Codec.list colManifestCodec)
            (Codec.prod (Codec.list poolManifestCodec)
              (Codec.prod (Codec.list channelManifestCodec)
                (Codec.prod (Codec.list htableManifestCodec)
                  (Codec.prod (Codec.list probeManifestCodec)
                    (Codec.prod (Codec.list coldBankManifestCodec)
                      (Codec.prod (Codec.list observePipeManifestCodec)
                        (Codec.prod (Codec.list lawManifestCodec) Codec.uint64)))))))))))
    (fun (ver, wn, lay, cols, pls, chs, hts, prs, cbs, obs, lws, ah) =>
      { version := ver, worldName := wn, layout := lay, columns := cols,
        pools := pls, channels := chs, htables := hts, probes := prs,
        coldBanks := cbs, observePipes := obs, laws := lws, abiHash := ah })
    (fun m =>
      (m.version, m.worldName, m.layout, m.columns, m.pools, m.channels, m.htables,
       m.probes, m.coldBanks, m.observePipes, m.laws, m.abiHash))
    (fun m => by cases m; rfl)

/-- **Theorem (`cartridgeManifest_codec_roundtrip`)**:
    Encoding any `CartridgeManifest` via `cartridgeManifestCodec` and decoding at offset `0`
    recovers the EXACT `CartridgeManifest` and exact consumed byte length! -/
theorem cartridgeManifest_codec_roundtrip (cm : CartridgeManifest) :
    cartridgeManifestCodec.decode (cartridgeManifestCodec.encode cm) 0 =
    some (cm, (cartridgeManifestCodec.encode cm).size) :=
  cartridgeManifestCodec.roundtrip cm

/-! ## 4. Synthesis From `(TypedDeclProg, SoaLayout)` & Deterministic `abiHash` -/

/-- Compute the deterministic 64-bit `abiHash` from the canonical `WrelaCore.Codec` encoding
    of a `CartridgeManifest` (with `abiHash := 0` before hashing). -/
def computeManifestAbiHash (cm : CartridgeManifest) : UInt64 :=
  let bytes := (cartridgeManifestCodec.encode { cm with abiHash := 0 }).data.toList
  fnv1a64 bytes

/-- **Theorem (`cartridgeManifest_codec_preserves_abiHash`)**:
    Round-tripping any `CartridgeManifest` through `cartridgeManifestCodec` recovers a manifest
    whose recomputed `computeManifestAbiHash` matches the original identically. -/
theorem cartridgeManifest_codec_preserves_abiHash (cm : CartridgeManifest) :
    (cartridgeManifestCodec.decode (cartridgeManifestCodec.encode cm) 0).map
      (fun p => computeManifestAbiHash p.1) = some (computeManifestAbiHash cm) := by
  rw [cartridgeManifest_codec_roundtrip]
  rfl

private def colOffOrZero (lay : SoaLayout) (nm : String) : Nat :=
  (lay.findCol nm).map (·.off) |>.getD 0

private def colsWithPrefix (lay : SoaLayout) (pfx : String) : List String :=
  lay.columns.filterMap fun c =>
    if c.colName == pfx || c.colName.startsWith (pfx ++ ".") then some c.colName else none

/-- Synthesize the complete deterministic `CartridgeManifest` for an elaborated `TypedDeclProg`
    and its authoritative `SoaLayout`. -/
def buildCartridgeManifest (p : TypedDeclProg) (lay : SoaLayout) : CartridgeManifest :=
  let cols : List ColManifest := lay.columns.map fun c =>
    { colName := c.colName, segTag := segmentToTag c.seg, tyTag := declTyTag c.elemTy,
      elemBytes := c.elemBytes, elemMult := c.elemMult, card := c.card, off := c.off, bytes := c.bytes }
  let pools : List PoolManifest := lay.pools.map fun pd =>
    { name := pd.poolName, maxCap := pd.maxCap,
      countOff := colOffOrZero lay pd.countCol,
      freeHeadOff := colOffOrZero lay pd.freeHeadCol,
      activeMaskOff := colOffOrZero lay pd.activeMaskCol,
      freeNextOff := colOffOrZero lay pd.freeNextCol,
      genOff := colOffOrZero lay pd.genCol }
  let channels : List ChannelManifest := lay.channels.map fun cd =>
    { name := cd.chanName,
      isInput := match cd.dir with | .input => 1 | .output => 0,
      cap := cd.cap, tyTag := declTyTag cd.ty,
      headOff := colOffOrZero lay cd.headCol,
      tailOff := colOffOrZero lay cd.tailCol,
      countOff := colOffOrZero lay cd.countCol,
      ringCols := colsWithPrefix lay cd.ringPrefix }
  let htables : List HTableManifest := lay.htables.map fun hd =>
    { name := hd.tableName, cap := hd.cap, probeBound := hd.probeBound,
      occupiedOff := colOffOrZero lay hd.occupiedCol,
      keyCols := colsWithPrefix lay hd.keyPrefix,
      valCols := colsWithPrefix lay hd.valPrefix }
  let probes : List ProbeManifest := p.probes.map fun pr =>
    { name := pr.name, tyTag := declTyTag pr.expr.ty }
  let coldBanks : List ColdBankManifest := lay.coldBanks.map fun cb =>
    { cortexName := cb.cortexName, bankName := cb.bankName,
      slabBytes := cb.slabBytes, lruBytes := cb.lruBytes, delayTicks := cb.delayTicks }
  -- Emit one multi-resolution `ObservePipeManifest` per declared `shape` (packed RGBA8 + 8×8 WHT pyramid)
  let observePipes : List ObservePipeManifest := p.raw.items.filterMap fun
    | .shapeDecl sd =>
        let w := 64; let h := 64; let tile := 8; let levels := 3
        -- WHT pyramid bytes: 8×8 tiles × 4 B per i32 coeff across 3 dyadic levels
        let tiles0 := (w / tile) * (h / tile)
        let whtB := (tiles0 + max 1 (tiles0 / 4) + max 1 (tiles0 / 16)) * (tile * tile * 4)
        some { name := s!"observe.{sd.name}", shapeName := sd.name,
               width := w, height := h, rgbaBytes := w * h * 4,
               whtTileSize := tile, whtPyramidLevels := levels, whtBytes := whtB }
    | _ => none
  let laws : List LawManifest := p.laws.map fun lw =>
    { name := lw.name, status := .pending }
  let draft : CartridgeManifest :=
    { version := 2, worldName := p.name, layout := lay.memLayout,
      columns := cols, pools := pools, channels := channels, htables := htables,
      probes := probes, coldBanks := coldBanks, observePipes := observePipes,
      laws := laws, abiHash := 0 }
  { draft with abiHash := computeManifestAbiHash draft }

/-! ## 5. Deterministic JSON Serialization -/

private def jsonEscapeStr (s : String) : String :=
  let rec go : List Char → List Char
    | [] => []
    | '"' :: cs => '\\' :: '"' :: go cs
    | '\\' :: cs => '\\' :: '\\' :: go cs
    | '\n' :: cs => '\\' :: 'n' :: go cs
    | '\r' :: cs => '\\' :: 'r' :: go cs
    | '\t' :: cs => '\\' :: 't' :: go cs
    | c :: cs => c :: go cs
  "\"" ++ String.ofList (go s.toList) ++ "\""

private def jsonArr (xs : List String) : String :=
  "[" ++ String.intercalate "," xs ++ "]"

private def segTagName : Nat → String
  | 0 => "state"
  | 1 => "input"
  | 2 => "table"
  | 3 => "output"
  | 4 => "evalSeg"
  | _ => "scratch"

private def lawStatusName : LawStatus → String
  | .pending => "pending"
  | .certified => "certified"
  | .refutable => "refutable"

/-- Deterministic JSON serializer for `CartridgeManifest`. -/
def CartridgeManifest.toJson (cm : CartridgeManifest) : String :=
  let layJson :=
    "{" ++
    s!"\"stateBytes\":{cm.layout.stateBytes}," ++
    s!"\"inputBytes\":{cm.layout.inputBytes}," ++
    s!"\"tableBytes\":{cm.layout.tableBytes}," ++
    s!"\"outputBytes\":{cm.layout.outputBytes}," ++
    s!"\"evalBytes\":{cm.layout.evalBytes}," ++
    s!"\"scratchBytes\":{cm.layout.scratchBytes}," ++
    s!"\"maxAstNodes\":{cm.layout.maxAstNodes}" ++
    "}"
  let colsJson := jsonArr <| cm.columns.map fun c =>
    "{" ++
    s!"\"name\":{jsonEscapeStr c.colName}," ++
    s!"\"seg\":{jsonEscapeStr (segTagName c.segTag)}," ++
    s!"\"ty\":{jsonEscapeStr c.tyTag}," ++
    s!"\"elemBytes\":{c.elemBytes}," ++
    s!"\"elemMult\":{c.elemMult}," ++
    s!"\"card\":{c.card}," ++
    s!"\"off\":{c.off}," ++
    s!"\"bytes\":{c.bytes}" ++
    "}"
  let poolsJson := jsonArr <| cm.pools.map fun p =>
    "{" ++
    s!"\"name\":{jsonEscapeStr p.name}," ++
    s!"\"maxCap\":{p.maxCap}," ++
    s!"\"countOff\":{p.countOff}," ++
    s!"\"freeHeadOff\":{p.freeHeadOff}," ++
    s!"\"activeMaskOff\":{p.activeMaskOff}," ++
    s!"\"freeNextOff\":{p.freeNextOff}," ++
    s!"\"genOff\":{p.genOff}" ++
    "}"
  let chansJson := jsonArr <| cm.channels.map fun c =>
    "{" ++
    s!"\"name\":{jsonEscapeStr c.name}," ++
    s!"\"dir\":{jsonEscapeStr (if c.isInput == 1 then "input" else "output")}," ++
    s!"\"cap\":{c.cap}," ++
    s!"\"ty\":{jsonEscapeStr c.tyTag}," ++
    s!"\"headOff\":{c.headOff}," ++
    s!"\"tailOff\":{c.tailOff}," ++
    s!"\"countOff\":{c.countOff}," ++
    s!"\"ringCols\":{jsonArr (c.ringCols.map jsonEscapeStr)}" ++
    "}"
  let htsJson := jsonArr <| cm.htables.map fun h =>
    "{" ++
    s!"\"name\":{jsonEscapeStr h.name}," ++
    s!"\"cap\":{h.cap}," ++
    s!"\"probeBound\":{h.probeBound}," ++
    s!"\"occupiedOff\":{h.occupiedOff}," ++
    s!"\"keyCols\":{jsonArr (h.keyCols.map jsonEscapeStr)}," ++
    s!"\"valCols\":{jsonArr (h.valCols.map jsonEscapeStr)}" ++
    "}"
  let probesJson := jsonArr <| cm.probes.map fun p =>
    "{" ++ s!"\"name\":{jsonEscapeStr p.name},\"ty\":{jsonEscapeStr p.tyTag}" ++ "}"
  let banksJson := jsonArr <| cm.coldBanks.map fun b =>
    "{" ++
    s!"\"cortex\":{jsonEscapeStr b.cortexName}," ++
    s!"\"bank\":{jsonEscapeStr b.bankName}," ++
    s!"\"slabBytes\":{b.slabBytes}," ++
    s!"\"lruBytes\":{b.lruBytes}," ++
    s!"\"delayTicks\":{b.delayTicks}" ++
    "}"
  let obsJson := jsonArr <| cm.observePipes.map fun o =>
    "{" ++
    s!"\"name\":{jsonEscapeStr o.name}," ++
    s!"\"shape\":{jsonEscapeStr o.shapeName}," ++
    s!"\"width\":{o.width}," ++
    s!"\"height\":{o.height}," ++
    s!"\"rgbaBytes\":{o.rgbaBytes}," ++
    s!"\"whtTileSize\":{o.whtTileSize}," ++
    s!"\"whtPyramidLevels\":{o.whtPyramidLevels}," ++
    s!"\"whtBytes\":{o.whtBytes}" ++
    "}"
  let lawsJson := jsonArr <| cm.laws.map fun l =>
    "{" ++ s!"\"name\":{jsonEscapeStr l.name},\"status\":{jsonEscapeStr (lawStatusName l.status)}" ++ "}"
  "{" ++
  s!"\"version\":{cm.version}," ++
  s!"\"world\":{jsonEscapeStr cm.worldName}," ++
  s!"\"abiHash\":{cm.abiHash.toNat}," ++
  s!"\"layout\":{layJson}," ++
  s!"\"columns\":{colsJson}," ++
  s!"\"pools\":{poolsJson}," ++
  s!"\"channels\":{chansJson}," ++
  s!"\"htables\":{htsJson}," ++
  s!"\"probes\":{probesJson}," ++
  s!"\"coldBanks\":{banksJson}," ++
  s!"\"observePipes\":{obsJson}," ++
  s!"\"laws\":{lawsJson}" ++
  "}"

end WrelaLang
