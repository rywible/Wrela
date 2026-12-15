/-
  WrelaLang.SoaLayout — Phase 35 Part 1: Single Authoritative Multi-Word SoA Layout Engine.

  Promotes multi-word rich-type SoA ABI allocation directly onto `WrelaCore.MemRegion`
  (`Mem`, `Segment`, `MemoryLayout`, `ByteSpan`, `MemLens`) for every elaborated
  `WrelaLang.TypedDeclProg`:
  - Scalars: `i8`/`u8`/`sat8`/`bool` (1 B), `i16`/`u16`/`sat16`/`fix16`/`q15`/`q12`/`bam16` (2 B),
    `i32`/`u32`/`sat32`/`idx<Dom>` (4 B), `i64`/`u64`/`sat64` (8 B);
  - `vec3<T>`: three 64-byte-aligned SoA columns (`.x`, `.y`, `.z`) of exact `T` width;
  - `fiber8<T>`: contiguous 8-lane vector (`fiber8<i16>` = 16 B = `1 × v128`,
    `fiber8<i32>` = 32 B = `2 × vec4<u32>`) — never split into 8 scalar columns;
  - `leech24`: contiguous 48-byte (`3 × fiber8<i16>`) block;
  - `hv4k`: contiguous 512-byte (`32 × v128` = `128 × u32`) hypervector slice;
  - `record { f1: T1; ... }`: one 64-byte-aligned SoA column per leaf field;
  - `enum`: `.__tag` (`u32`, 4 B) + exact-sized `.__payload` (`u8` × `maxPayloadBytes`);
  - `pool P = active(max: M)`: `[count: u32, freeHead: u32, activeMask: bitset(M),
    freeNext[M]: u32, gen[M]: u32]` for deterministic `O(1)` free-list `spawn` / `retire`;
  - `channel C[cap: K] : T @input/@output`: `[head: u32, tail: u32, count: u32]` +
    SoA leaf columns of length `K` in `Segment.input` or `Segment.output`;
  - `htable H[cap: N, probe: P] : K -> V`: `[occupied: bitset(N)]` + 64B-aligned SoA leaf
    key columns and value columns of length `N`;
  - `cold_bank` / `formula_slab`: external cold-storage bank descriptors (with `Segment.table`
    reserved for static ROM tables);
  - `cortex`: typed hot_state, weights, memory (`hv4k`), active mask, and cold-bank metadata;
  - `hold` shadow slots in `Segment.state` for clock-crossing reads.

  Kernel-checked theorems (zero `sorry`, axioms ⊆ `{propext, Quot.sound, Classical.choice}`):
  - `flattenDeclTyCols_elemBytes_exact`
  - `soaLayout_all_lenses_disjoint_and_inbounds`
  - `soaLayout_elemSpan_disjoint`
  - `soaLayout_scalar_roundtrip`
  - `soaLayout_vec3_roundtrip`
  - `soaLayout_fiber8_roundtrip`
  - `soaLayout_leech24_roundtrip`
  - `soaLayout_hv4k_roundtrip`
  - `soaLayout_record_roundtrip`
  - `soaLayout_enum_roundtrip`
-/
import WrelaCore.MemRegion
import WrelaLang.HTable
import WrelaLang.DeclElab

namespace WrelaLang

open WrelaCore

/-! ## 1. Exact Leaf Sizing & Recursive Type Flattening -/

/-- Exact byte size of a leaf `DeclTy` stored in a single SoA column.
    - `fiber8<T>` is stored contiguously as `8 * declLeafByteSize T` bytes
      (`fiber8<i16>` = 16 B, `fiber8<i32>` = 32 B).
    - `leech24` is stored contiguously as `48` bytes (`3 × fiber8<i16>`).
    - `hv4k` is stored contiguously as `512` bytes (`128 × u32`). -/
def declLeafByteSize : DeclTy → Nat
  | .i8 | .u8 | .sat8 | .bool => 1
  | .i16 | .u16 | .sat16 | .fix16 | .q15 | .q12 | .bam16 => 2
  | .i32 | .u32 | .sat32 | .idx _ => 4
  | .i64 | .u64 | .sat64 => 8
  | .fiber8 inner => 8 * declLeafByteSize inner
  | .leech24 => 48
  | .htable8 => 4 * HTable8.width
  | .hv4k => 512
  | .vec3 inner => 3 * declLeafByteSize inner
  | .named _ => 4

theorem declLeafByteSize_pos (ty : DeclTy) : 0 < declLeafByteSize ty := by
  induction ty with
  | fiber8 inner ih => simp only [declLeafByteSize]; omega
  | vec3 inner ih => simp only [declLeafByteSize]; omega
  | htable8 => decide
  | _ => simp [declLeafByteSize]

/-- Lookup a named type declaration (`record` or `enum`) by name. -/
def lookupTypeDeclSoa (types : List TypeDecl) (nm : String) : Option TypeBody :=
  (types.find? (fun td => td.name == nm)).map (·.body)

/-- Sum field byte sizes using a recursive sizer. -/
def sumFieldBytesSoa (f : DeclTy → Option Nat) : List (String × DeclTy) → Option Nat
  | [] => some 0
  | (_, fty) :: rest => do
      let a ← f fty
      let b ← sumFieldBytesSoa f rest
      some (a + b)

/-- Compute max enum variant payload byte size using a recursive sizer. -/
def maxEnumPayloadSoa (f : DeclTy → Option Nat) : List (String × Option DeclTy) → Option Nat
  | [] => some 0
  | (_, none) :: rest => maxEnumPayloadSoa f rest
  | (_, some pty) :: rest => do
      let a ← f pty
      let b ← maxEnumPayloadSoa f rest
      some (max a b)

/-- Exact recursive byte size of any `DeclTy` (returns `none` on cyclic/unknown named types). -/
def declTyByteSizeSoa : Nat → List TypeDecl → DeclTy → Option Nat
  | 0, _, _ => none
  | fuel + 1, types, ty =>
      match ty with
      | .i8 | .u8 | .sat8 | .bool
      | .i16 | .u16 | .sat16 | .fix16 | .q15 | .q12 | .bam16
      | .i32 | .u32 | .sat32 | .idx _
      | .i64 | .u64 | .sat64
      | .leech24 | .htable8 | .hv4k => some (declLeafByteSize ty)
      | .fiber8 inner =>
          if inner.isNumeric then some (8 * declLeafByteSize inner) else none
      | .vec3 inner =>
          (declTyByteSizeSoa fuel types inner).map (fun s => 3 * s)
      | .named nm =>
          match lookupTypeDeclSoa types nm with
          | none => none
          | some (.recordT fs) => sumFieldBytesSoa (declTyByteSizeSoa fuel types) fs
          | some (.enumT vs) => (maxEnumPayloadSoa (declTyByteSizeSoa fuel types) vs).map (fun m => 4 + m)

/-- Exact byte size of an enum's payload union (`0` when all variants are unit). -/
def enumMaxPayloadBytesSoa (fuel : Nat) (types : List TypeDecl)
    (vs : List (String × Option DeclTy)) : Option Nat :=
  maxEnumPayloadSoa (declTyByteSizeSoa fuel types) vs

/-- Number of 32-bit words required for a bitset of `n` bits (at least 1 word when `n > 0`). -/
def bitsetWords (n : Nat) : Nat :=
  (n + 31) / 32

/-- Round `n` up to the next 64-byte SIMD/cache-line boundary. -/
def alignUp64 (n : Nat) : Nat :=
  ((n + 63) / 64) * 64

theorem alignUp64_ge (n : Nat) : n ≤ alignUp64 n := by
  unfold alignUp64; omega

theorem alignUp64_mod64 (n : Nat) : alignUp64 n % 64 = 0 := by
  unfold alignUp64; omega

/-- Round `n` up to the next Wasm page (65,536 bytes), minimum 1 page. -/
def alignUpPage (n : Nat) : Nat :=
  let raw := ((n + 65535) / 65536) * 65536
  if raw == 0 then 65536 else raw

theorem alignUpPage_ge (n : Nat) : n ≤ alignUpPage n := by
  unfold alignUpPage
  dsimp only
  split
  · rename_i h0
    have : ((n + 65535) / 65536) * 65536 = 0 := beq_iff_eq.mp h0
    omega
  · omega

theorem alignUpPage_mod65536 (n : Nat) : alignUpPage n % 65536 = 0 := by
  unfold alignUpPage
  dsimp only
  split
  · decide
  · omega

theorem alignUpPage_pos (n : Nat) : 0 < alignUpPage n := by
  unfold alignUpPage
  dsimp only
  split
  · decide
  · rename_i hne
    have : ((n + 65535) / 65536) * 65536 ≠ 0 := fun h => hne (beq_iff_eq.mpr h)
    omega

/-! ## 2. Leaf Column Specification & Flattening -/

/-- A leaf column specification prior to byte-offset allocation. -/
structure LeafColSpec where
  colName : String
  elemTy : DeclTy
  elemBytes : Nat
  elemMult : Nat
  deriving DecidableEq, Repr

/-- Flatten record fields into leaf column specs. -/
def flattenFieldsSoa (f : DeclTy → String → Option (List LeafColSpec)) (pfx : String) :
    List (String × DeclTy) → Option (List LeafColSpec)
  | [] => some []
  | (fname, fty) :: rest => do
      let c1 ← f fty (pfx ++ "." ++ fname)
      let c2 ← flattenFieldsSoa f pfx rest
      some (c1 ++ c2)

/-- Recursively flatten any `DeclTy` into exact typed leaf SoA column specs.
    - `vec3<T>` splits into `.x`, `.y`, `.z` SoA columns.
    - `fiber8<T>` stays a single contiguous 8-lane column (`8 * declLeafByteSize T` B).
    - `leech24` stays a single contiguous 48-byte (`3 × fiber8<i16>`) column.
    - `hv4k` stays a single contiguous 512-byte column.
    - `record` splits into one leaf column per field.
    - `enum` emits `.__tag` (`u32`) and (if non-empty payload) `.__payload` (`u8 × maxPayload`). -/
def flattenDeclTyCols : Nat → List TypeDecl → DeclTy → String → Option (List LeafColSpec)
  | 0, _, _, _ => none
  | fuel + 1, types, ty, pfx =>
      match ty with
      | .i8 | .u8 | .sat8 | .bool
      | .i16 | .u16 | .sat16 | .fix16 | .q15 | .q12 | .bam16
      | .i32 | .u32 | .sat32 | .idx _
      | .i64 | .u64 | .sat64
      | .leech24 | .htable8 | .hv4k =>
          some [{ colName := pfx, elemTy := ty, elemBytes := declLeafByteSize ty, elemMult := 1 }]
      | .fiber8 inner =>
          if inner.isNumeric then
            some [{ colName := pfx, elemTy := .fiber8 inner,
                    elemBytes := declLeafByteSize (.fiber8 inner), elemMult := 1 }]
          else none
      | .vec3 inner => do
          let cx ← flattenDeclTyCols fuel types inner (pfx ++ ".x")
          let cy ← flattenDeclTyCols fuel types inner (pfx ++ ".y")
          let cz ← flattenDeclTyCols fuel types inner (pfx ++ ".z")
          some (cx ++ cy ++ cz)
      | .named nm =>
          match lookupTypeDeclSoa types nm with
          | none => none
          | some (.recordT fs) =>
              flattenFieldsSoa (flattenDeclTyCols fuel types) pfx fs
          | some (.enumT vs) => do
              let maxP ← enumMaxPayloadBytesSoa fuel types vs
              let tagSpec : LeafColSpec :=
                { colName := pfx ++ ".__tag", elemTy := .u32, elemBytes := 4, elemMult := 1 }
              if maxP == 0 then
                some [tagSpec]
              else
                let paySpec : LeafColSpec :=
                  { colName := pfx ++ ".__payload", elemTy := .u8, elemBytes := 1, elemMult := maxP }
                some [tagSpec, paySpec]

theorem flattenDeclTyCols_elemBytes_exact :
    ∀ fuel types ty pfx specs,
      flattenDeclTyCols fuel types ty pfx = some specs →
      ∀ s ∈ specs, s.elemBytes = declLeafByteSize s.elemTy := by
  intro fuel
  induction fuel with
  | zero =>
      intro types ty pfx specs h
      simp [flattenDeclTyCols] at h
  | succ fuel ih =>
      intro types ty pfx specs h
      cases ty with
      | i8 | u8 | sat8 | bool
      | i16 | u16 | sat16 | fix16 | q15 | q12 | bam16
      | i32 | u32 | sat32 | idx _
      | i64 | u64 | sat64
      | leech24 | htable8 | hv4k =>
          simp only [flattenDeclTyCols, Option.some.injEq] at h
          subst h; intro s hs
          simp only [List.mem_singleton] at hs; subst hs; rfl
      | fiber8 inner =>
          simp only [flattenDeclTyCols] at h
          split at h
          · injection h with hs; subst hs
            intro s hmem; simp only [List.mem_singleton] at hmem; subst hmem; rfl
          · cases h
      | vec3 inner =>
          simp only [flattenDeclTyCols, Option.bind_eq_bind] at h
          cases hx : flattenDeclTyCols fuel types inner (pfx ++ ".x") with
          | none => simp [hx] at h
          | some cx =>
              rw [hx] at h; dsimp only [Option.bind] at h
              cases hy : flattenDeclTyCols fuel types inner (pfx ++ ".y") with
              | none => simp [hy] at h
              | some cy =>
                  rw [hy] at h; dsimp only [Option.bind] at h
                  cases hz : flattenDeclTyCols fuel types inner (pfx ++ ".z") with
                  | none => simp [hz] at h
                  | some cz =>
                      rw [hz] at h
                      simp only [Option.bind, Option.some.injEq] at h
                      subst h; intro s hs
                      rcases List.mem_append.mp hs with hxy | hzMem
                      · rcases List.mem_append.mp hxy with hxMem | hyMem
                        · exact ih types inner _ cx hx s hxMem
                        · exact ih types inner _ cy hy s hyMem
                      · exact ih types inner _ cz hz s hzMem
      | named nm =>
          simp only [flattenDeclTyCols] at h
          cases hlu : lookupTypeDeclSoa types nm with
          | none => simp [hlu] at h
          | some body =>
              rw [hlu] at h
              cases body with
              | recordT fs =>
                  have hgo : ∀ (fs' : List (String × DeclTy)) (out : List LeafColSpec),
                      flattenFieldsSoa (flattenDeclTyCols fuel types) pfx fs' = some out →
                      ∀ s ∈ out, s.elemBytes = declLeafByteSize s.elemTy := by
                    intro fs'
                    induction fs' with
                    | nil =>
                        intro out ho
                        simp only [flattenFieldsSoa, Option.some.injEq] at ho
                        subst ho; intro s hs; cases hs
                    | cons hd tl ihf =>
                        rcases hd with ⟨fname, fty⟩
                        intro out ho
                        simp only [flattenFieldsSoa, Option.bind_eq_bind] at ho
                        cases h1 : flattenDeclTyCols fuel types fty (pfx ++ "." ++ fname) with
                        | none => simp [h1] at ho
                        | some c1 =>
                            rw [h1] at ho; dsimp only [Option.bind] at ho
                            cases h2 : flattenFieldsSoa (flattenDeclTyCols fuel types) pfx tl with
                            | none => simp [h2] at ho
                            | some c2 =>
                                rw [h2] at ho
                                simp only [Option.bind, Option.some.injEq] at ho
                                subst ho; intro s hs
                                rcases List.mem_append.mp hs with h1m | h2m
                                · exact ih types fty _ c1 h1 s h1m
                                · exact ihf c2 h2 s h2m
                  exact hgo fs specs h
              | enumT vs =>
                  simp only [Option.bind_eq_bind] at h
                  cases hm : enumMaxPayloadBytesSoa fuel types vs with
                  | none => simp [hm] at h
                  | some maxP =>
                      rw [hm] at h; dsimp only [Option.bind] at h
                      split at h
                      · injection h with hsp; subst hsp
                        intro s hs; simp only [List.mem_singleton] at hs; subst hs; rfl
                      · injection h with hsp; subst hsp
                        intro s hs
                        rcases List.mem_cons.mp hs with rfl | hs2
                        · rfl
                        · simp only [List.mem_singleton] at hs2; subst hs2; rfl

/-! ## 3. Allocated `SoaColumn` & `WrelaCore.MemRegion` Lenses -/

/-- One contiguous 64-byte-aligned SoA leaf column in a specific `WrelaCore.Segment`. -/
structure SoaColumn where
  colName : String
  seg : Segment
  elemTy : DeclTy
  elemBytes : Nat
  elemMult : Nat := 1
  card : Nat
  off : Nat
  bytes : Nat
  deriving DecidableEq, Repr

/-- Whole-column `ByteSpan` in `WrelaCore.MemRegion`. -/
def SoaColumn.toByteSpan (c : SoaColumn) : ByteSpan :=
  { seg := c.seg, off := c.off, len := c.bytes }

/-- Single-element `ByteSpan` at index `idx` within column `c`. -/
def SoaColumn.elemSpan (c : SoaColumn) (idx : Nat) : ByteSpan :=
  { seg := c.seg, off := c.off + idx * c.elemBytes, len := c.elemBytes }

/-- Multi-unit item `ByteSpan` (`elemMult * elemBytes` bytes) for packed columns (`enum.__payload`, `cortex.hotState`). -/
def SoaColumn.itemSpan (c : SoaColumn) (idx : Nat) : ByteSpan :=
  let stride := c.elemBytes * c.elemMult
  { seg := c.seg, off := c.off + idx * stride, len := stride }

/-- Raw exact-length byte-list `MemLens` for element `idx` of column `c`. -/
def SoaColumn.rawElemLens (c : SoaColumn) (idx : Nat) :
    MemLens { bs : List UInt8 // bs.length = c.elemBytes } where
  span := c.elemSpan idx
  encode := fun v => v.val
  decode := fun bs => if h : bs.length = c.elemBytes then some ⟨bs, h⟩ else none
  len_ok := fun v => v.property
  roundtrip := fun v => by
    simp only [v.property, ↓reduceDIte]

/-- Little-endian `Nat` (mod `256^k`) `MemLens` of exact byte width `k` at `(seg, off)`. -/
def natBytesLens (seg : Segment) (off k : Nat) : MemLens { n : Nat // n < 256 ^ k } where
  span := { seg := seg, off := off, len := k }
  encode := fun v => encodeLEBytes k v.val
  decode := fun bs =>
    if hlen : bs.length = k then
      if hlt : decodeLEBytes bs < 256 ^ k then
        some ⟨decodeLEBytes bs, hlt⟩
      else none
    else none
  len_ok := fun v => encodeLEBytes_length k v.val
  roundtrip := fun v => by
    have hlen : (encodeLEBytes k v.val).length = k := encodeLEBytes_length k v.val
    have hdec : decodeLEBytes (encodeLEBytes k v.val) = v.val := by
      rw [decodeLEBytes_encodeLEBytes, Nat.mod_eq_of_lt v.property]
    simp only [hlen, ↓reduceDIte, hdec, v.property]

/-- Encode a fixed-length vector of `k`-byte unsigned words into a contiguous byte list. -/
def encodeLaneWords (k : Nat) : List Nat → List UInt8
  | [] => []
  | w :: ws => encodeLEBytes k w ++ encodeLaneWords k ws

/-- Decode `cnt` fixed-length `k`-byte unsigned words from a contiguous byte list. -/
def decodeLaneWords (k : Nat) : Nat → List UInt8 → Option (List Nat)
  | 0, [] => some []
  | 0, _ :: _ => none
  | cnt + 1, bs =>
      if bs.length < k then none
      else
        let hd := bs.take k
        let tl := bs.drop k
        (decodeLaneWords k cnt tl).map (fun rest => decodeLEBytes hd :: rest)

theorem encodeLaneWords_length (k : Nat) (ws : List Nat) :
    (encodeLaneWords k ws).length = ws.length * k := by
  induction ws with
  | nil => simp [encodeLaneWords]
  | cons w rest ih =>
      simp only [encodeLaneWords, List.length_append, encodeLEBytes_length, ih, List.length_cons,
                 Nat.add_mul, Nat.one_mul]
      omega

theorem decodeLaneWords_encodeLaneWords (k : Nat) (ws : List Nat)
    (hbound : ∀ w ∈ ws, w < 256 ^ k) :
    decodeLaneWords k ws.length (encodeLaneWords k ws) = some ws := by
  induction ws with
  | nil => simp [encodeLaneWords, decodeLaneWords]
  | cons w rest ih =>
      have hw : w < 256 ^ k := hbound w (List.mem_cons_self ..)
      have hrest : ∀ u ∈ rest, u < 256 ^ k := fun u hu => hbound u (List.mem_cons_of_mem _ hu)
      simp only [List.length_cons, encodeLaneWords, decodeLaneWords]
      have hlen : (encodeLEBytes k w ++ encodeLaneWords k rest).length ≥ k := by
        rw [List.length_append, encodeLEBytes_length]; omega
      have hnotlt : ¬ ((encodeLEBytes k w ++ encodeLaneWords k rest).length < k) := by omega
      rw [if_neg hnotlt]
      have htake : (encodeLEBytes k w ++ encodeLaneWords k rest).take k = encodeLEBytes k w := by
        exact List.take_left' (encodeLEBytes_length k w)
      have hdrop : (encodeLEBytes k w ++ encodeLaneWords k rest).drop k = encodeLaneWords k rest := by
        exact List.drop_left' (encodeLEBytes_length k w)
      rw [htake, hdrop, ih hrest]
      simp only [Option.map_some, decodeLEBytes_encodeLEBytes, Nat.mod_eq_of_lt hw]

/-- Contiguous `cnt`-lane `MemLens` for `fiber8<T>` (`cnt = 8`), `leech24` (`cnt = 24, k = 2`),
    and `hv4k` (`cnt = 128, k = 4`)! -/
def laneVecLens (seg : Segment) (off cnt k : Nat) :
    MemLens { ws : List Nat // ws.length = cnt ∧ ∀ w ∈ ws, w < 256 ^ k } where
  span := { seg := seg, off := off, len := cnt * k }
  encode := fun v => encodeLaneWords k v.val
  decode := fun bs =>
    match decodeLaneWords k cnt bs with
    | none => none
    | some ws =>
        if hlen : ws.length = cnt then
          if hlt : ∀ w ∈ ws, w < 256 ^ k then
            some ⟨ws, hlen, hlt⟩
          else none
        else none
  len_ok := fun v => by rw [encodeLaneWords_length, v.property.1]
  roundtrip := fun v => by
    rcases v with ⟨ws, hlen, hlt⟩
    dsimp only
    have hdec : decodeLaneWords k cnt (encodeLaneWords k ws) = some ws := by
      rw [← hlen]
      exact decodeLaneWords_encodeLaneWords k ws hlt
    rw [hdec]; dsimp only
    rw [dite_eq_left hlen, dite_eq_left hlt]

/-- Dedicated canonical `tick : u32` lens at `Segment.state` offset 0 (`[0, 64)` header). -/
def tickLens : MemLens (BitVec 32) := MemLens.u32Lens .state 0

/-! ## 4. Complete World SoA Layout Synthesis (`SoaLayout`) -/

/-- Metadata descriptor for a `cortex`'s `cold_bank` (`flash_slab` / `formula_slab`). -/
structure ColdBankDesc where
  cortexName : String
  bankName : String
  slabBytes : Nat
  lruBytes : Nat
  delayTicks : Nat
  deriving DecidableEq, Repr

/-- Metadata descriptor for a `pool`'s `O(1)` free-list columns in `Segment.state`. -/
structure PoolLayoutDesc where
  poolName : String
  maxCap : Nat
  countCol : String
  freeHeadCol : String
  activeMaskCol : String
  freeNextCol : String
  genCol : String
  deriving DecidableEq, Repr

/-- Metadata descriptor for a bounded ring `channel` in `Segment.input` or `Segment.output`. -/
structure ChannelLayoutDesc where
  chanName : String
  dir : ChannelDir
  seg : Segment
  cap : Nat
  ty : DeclTy
  headCol : String
  tailCol : String
  countCol : String
  ringPrefix : String
  deriving DecidableEq, Repr

/-- Metadata descriptor for a bounded `htable` in `Segment.state`. -/
structure HTableLayoutDesc where
  tableName : String
  cap : Nat
  probeBound : Nat
  keyTy : DeclTy
  valTy : DeclTy
  occupiedCol : String
  keyPrefix : String
  valPrefix : String
  deriving DecidableEq, Repr

/-- Deterministic structural AST path extension for globally unique `hold` shadow slot keys
    (collision-free even under multi-instantiated modules or synthetic `Span.empty` ASTs). -/
def holdPathChild (base : String) (tag : String) : String :=
  if base.isEmpty then tag else base ++ "/" ++ tag

/-- Metadata descriptor for a `hold` clock-crossing shadow slot in `Segment.state`.
    Keyed statically by unique structural AST path `structKey` so untaken branches,
    skipped clocks, sequential loops, and multi-instantiated modules can NEVER alias. -/
structure HoldSlotDesc where
  slotId : Nat
  structKey : String
  span : Span
  colPrefix : String
  ty : DeclTy
  card : Nat
  deriving DecidableEq, Repr

/-- Complete, authoritative SoA layout synthesized from an elaborated `TypedDeclProg`. -/
structure SoaLayout where
  worldName : String
  columns : List SoaColumn
  pools : List PoolLayoutDesc
  channels : List ChannelLayoutDesc
  htables : List HTableLayoutDesc
  coldBanks : List ColdBankDesc
  holdSlots : List HoldSlotDesc
  usedStateBytes : Nat
  usedInputBytes : Nat
  usedTableBytes : Nat
  usedOutputBytes : Nat
  memLayout : MemoryLayout
  deriving DecidableEq, Repr

/-- Lookup a column by exact name. -/
def SoaLayout.findCol (lay : SoaLayout) (nm : String) : Option SoaColumn :=
  lay.columns.find? (fun c => c.colName == nm)

/-- Lookup a static `hold` shadow slot by its globally unique structural AST path `structKey`. -/
def SoaLayout.findHoldSlotByKey (lay : SoaLayout) (key : String) : Option HoldSlotDesc :=
  lay.holdSlots.find? (fun hs => hs.structKey == key)

/-- Lookup a static `hold` shadow slot by source `Span` (diagnostic helper). -/
def SoaLayout.findHoldSlot (lay : SoaLayout) (sp : Span) : Option HoldSlotDesc :=
  lay.holdSlots.find? (fun hs => hs.span == sp)

/-- Compute domain cardinality from an `ElabEnv` (handles `fin`, `morton2d`, `grid2d`,
    `morton3d`, `grid3d`, `prod`, and `pool`). -/
def domainCardOf (env : ElabEnv) (dom : String) : Option Nat :=
  match env.domCard? dom with
  | some c => if c == 0 then none else some c
  | none => none

/-- Compute exact `Topology` for an edge domain (preserving `boundary`!). -/
def edgeTopologyOf (env : ElabEnv) (edgeDom : String) : Option Topology :=
  match env.findEdgeDom edgeDom with
  | some ei =>
      match env.findTopo ei.baseDom with
      | some baseTopo => some { name := edgeDom, space := baseTopo.space, radius := ei.radius, boundary := ei.boundary }
      | none =>
          match env.findPool ei.baseDom with
          | some cap => some { name := edgeDom, space := .fin cap, radius := ei.radius, boundary := ei.boundary }
          | none => none
  | none => none

/-- Exact cardinality of an edge domain (`max 1 edgeList.length`). -/
def edgeCardOf (env : ElabEnv) (edgeDom : String) : Nat :=
  match edgeTopologyOf env edgeDom with
  | some topo => max 1 (edgeList topo.space topo.radius topo.boundary).length
  | none => 1

/- Collect all `(structKey, span, hold_expr_ty, domCard)` occurrences in a `TypedExpr` tree. -/
mutual
def collectHoldInExpr (env : ElabEnv) (path : String) (domCard : Nat) :
    TypedExpr → List (String × Span × DeclTy × Nat)
  | .lit _ _ _ _ _ | .boolLit _ _ _ _ | .strLit _ _ _ _ | .var _ _ _ _ _ | .sliceAll _ _ _ _ _ _ _ => []
  | .vec3Lit _ _ _ _ x y z =>
      collectHoldInExpr env (holdPathChild path "x") domCard x ++
      collectHoldInExpr env (holdPathChild path "y") domCard y ++
      collectHoldInExpr env (holdPathChild path "z") domCard z
  | .binop _ _ _ _ _ a b =>
      collectHoldInExpr env (holdPathChild path "l") domCard a ++
      collectHoldInExpr env (holdPathChild path "r") domCard b
  | .unop sp t _ _ .hold a =>
      (path, sp, t, domCard) :: collectHoldInExpr env (holdPathChild path "a") domCard a
  | .unop _ _ _ _ _ a =>
      collectHoldInExpr env (holdPathChild path "a") domCard a
  | .call _ _ _ _ _ args => collectHoldInExprList env path 0 domCard args
  | .indexGet _ _ _ _ _ _ i => collectHoldInExpr env (holdPathChild path "i") domCard i
  | .indexGet2 _ _ _ _ _ _ _ i1 i2 =>
      collectHoldInExpr env (holdPathChild path "i1") domCard i1 ++
      collectHoldInExpr env (holdPathChild path "i2") domCard i2
  | .entityField _ _ _ _ _ _ i _ => collectHoldInExpr env (holdPathChild path "i") domCard i
  | .entityField2 _ _ _ _ _ _ _ i1 i2 _ =>
      collectHoldInExpr env (holdPathChild path "i1") domCard i1 ++
      collectHoldInExpr env (holdPathChild path "i2") domCard i2
  | .fieldGet _ _ _ _ b _ => collectHoldInExpr env (holdPathChild path "i") domCard b
  | .letE _ _ _ _ _ v b =>
      collectHoldInExpr env (holdPathChild path "v") domCard v ++
      collectHoldInExpr env (holdPathChild path "b") domCard b
  | .ifE _ _ _ _ c t e =>
      collectHoldInExpr env (holdPathChild path "c") domCard c ++
      collectHoldInExpr env (holdPathChild path "t") domCard t ++
      collectHoldInExpr env (holdPathChild path "e") domCard e
  | .matchE _ _ _ _ s arms =>
      collectHoldInExpr env (holdPathChild path "s") domCard s ++
      collectHoldInArms env path 0 domCard arms
  | .repeatE _ _ _ _ _ _ i b =>
      collectHoldInExpr env (holdPathChild path "i") domCard i ++
      collectHoldInExpr env (holdPathChild path "b") domCard b
  | .foldE _ _ _ _ _ dom _ i b =>
      let c := (domainCardOf env dom).getD 1
      collectHoldInExpr env (holdPathChild path "i") domCard i ++
      collectHoldInExpr env (holdPathChild path "b") (domCard * c) b
  | .forExpr _ _ _ _ _ dom b | .soacMap _ _ _ _ _ dom b =>
      let c := (domainCardOf env dom).getD 1
      collectHoldInExpr env (holdPathChild path "b") (domCard * c) b
  | .soacReduce _ _ _ _ _ i s | .soacScan _ _ _ _ _ i s | .soacScatter _ _ _ _ _ _ i s =>
      collectHoldInExpr env (holdPathChild path "i") domCard i ++
      collectHoldInExpr env (holdPathChild path "s") domCard s

def collectHoldInExprList (env : ElabEnv) (path : String) (idx : Nat) (domCard : Nat) :
    List TypedExpr → List (String × Span × DeclTy × Nat)
  | [] => []
  | e :: es =>
      collectHoldInExpr env (holdPathChild path ("arg" ++ toString idx)) domCard e ++
      collectHoldInExprList env path (idx + 1) domCard es

def collectHoldInArms (env : ElabEnv) (path : String) (idx : Nat) (domCard : Nat) :
    List (DeclPat × TypedExpr) → List (String × Span × DeclTy × Nat)
  | [] => []
  | (_, e) :: rest =>
      collectHoldInExpr env (holdPathChild path ("arm" ++ toString idx)) domCard e ++
      collectHoldInArms env path (idx + 1) domCard rest
end

/- Collect all `hold` occurrences in a statement list, scaling `domCard` across both `forEach` and `forEdge`. -/
mutual
def collectHoldInStmt (env : ElabEnv) (path : String) (domCard : Nat) :
    TypedDynStmt → List (String × Span × DeclTy × Nat)
  | .letS _ _ _ _ rhs => collectHoldInExpr env (holdPathChild path "rhs") domCard rhs
  | .store _ _ _ _ _ _ rhs | .shear _ _ _ _ _ _ rhs => collectHoldInExpr env (holdPathChild path "rhs") domCard rhs
  | .flux _ _ _ _ _ _ _ _ amt => collectHoldInExpr env (holdPathChild path "rhs") domCard amt
  | .forEach _ _ _ _ dom body =>
      let c := (domainCardOf env dom).getD 1
      collectHoldInStmts env path 0 (domCard * c) body
  | .forEdge _ _ _ _ _ edgeDom _ _ body =>
      let ec := edgeCardOf env edgeDom
      collectHoldInStmts env path 0 (domCard * ec) body
  | .pushChan _ _ _ _ val => collectHoldInExpr env (holdPathChild path "rhs") domCard val
  | .popChan _ _ _ _ _ _ => []
  | .spawn _ _ _ _ init => collectHoldInExpr env (holdPathChild path "rhs") domCard init
  | .retire _ _ _ _ _ => []

def collectHoldInStmts (env : ElabEnv) (path : String) (idx : Nat) (domCard : Nat) :
    List TypedDynStmt → List (String × Span × DeclTy × Nat)
  | [] => []
  | s :: ss =>
      collectHoldInStmt env (holdPathChild path ("s" ++ toString idx)) domCard s ++
      collectHoldInStmts env path (idx + 1) domCard ss
end

/-- Collect all `(holdIdx, structKey, span, ty, card)` slots across `dynamics`, `laws`, and `probes` in `p`. -/
def collectProgramHolds (p : TypedDeclProg) : List HoldSlotDesc :=
  let (rawDyn, _) := p.dynamics.foldl (fun (acc, idx) d =>
    let root := "dyn:" ++ d.name ++ "#" ++ toString idx
    (acc ++ collectHoldInStmts p.env root 0 1 d.body, idx + 1)) ([], 0)
  let (rawLaws, _) := p.laws.foldl (fun (acc, idx) lw =>
    let root := "law:" ++ lw.name ++ "#" ++ toString idx
    (acc ++ collectHoldInExpr p.env root 1 lw.expr, idx + 1)) ([], 0)
  let (rawProbes, _) := p.probes.foldl (fun (acc, idx) pr =>
    let root := "probe:" ++ pr.name ++ "#" ++ toString idx
    (acc ++ collectHoldInExpr p.env root 1 pr.expr, idx + 1)) ([], 0)
  let raw := rawDyn ++ rawLaws ++ rawProbes
  let rec go (idx : Nat) : List (String × Span × DeclTy × Nat) → List HoldSlotDesc
    | [] => []
    | (sk, sp, ty, card) :: rest =>
        { slotId := idx
          structKey := sk
          span := sp
          colPrefix := s!"hold.{idx}"
          ty := ty
          card := if card == 0 then 1 else card } :: go (idx + 1) rest
  go 0 raw

/-- Collect leaf column specs for an entity's fields. -/
def collectEntityFieldsSoa (types : List TypeDecl) (entName : String) (c : Nat) :
    List (String × DeclTy) → Option (List (Segment × LeafColSpec × Nat))
  | [] => some []
  | (fnm, fty) :: tl => do
      let l1 ← flattenDeclTyCols 16 types fty ("entity." ++ entName ++ "." ++ fnm)
      let l2 ← collectEntityFieldsSoa types entName c tl
      some (l1.map (fun s => (.state, s, c)) ++ l2)

/-- Collect leaf column specs for a single `WorldItem`. -/
def collectWorldItemSoa (types : List TypeDecl) (cardOf : String → Option Nat)
    (it : WorldItem) : Option (List (Segment × LeafColSpec × Nat)) :=
  match it with
  | .fieldDecl f => do
      let c ← cardOf f.indexSet
      let leaves ← flattenDeclTyCols 16 types f.ty ("field." ++ f.name)
      some (leaves.map (fun s => (.state, s, c)))
  | .entityDecl e => do
      let c ← cardOf e.indexSet
      collectEntityFieldsSoa types e.name c e.fields
  | .poolDecl pl =>
      if pl.maxCap == 0 then none
      else some [
        (.state, { colName := "pool." ++ pl.name ++ ".count", elemTy := .u32, elemBytes := 4, elemMult := 1 }, 1),
        (.state, { colName := "pool." ++ pl.name ++ ".freeHead", elemTy := .u32, elemBytes := 4, elemMult := 1 }, 1),
        (.state, { colName := "pool." ++ pl.name ++ ".activeMask", elemTy := .u32, elemBytes := 4, elemMult := 1 }, bitsetWords pl.maxCap),
        (.state, { colName := "pool." ++ pl.name ++ ".freeNext", elemTy := .u32, elemBytes := 4, elemMult := 1 }, pl.maxCap),
        (.state, { colName := "pool." ++ pl.name ++ ".gen", elemTy := .u32, elemBytes := 4, elemMult := 1 }, pl.maxCap)
      ]
  | .channelDecl ch =>
      if ch.cap == 0 then none
      else
        let seg := match ch.dir with | .input => Segment.input | .output => Segment.output
        (flattenDeclTyCols 16 types ch.ty ("channel." ++ ch.name ++ ".ring")).map fun leaves =>
          (seg, { colName := "channel." ++ ch.name ++ ".head", elemTy := .u32, elemBytes := 4, elemMult := 1 }, 1) ::
          (seg, { colName := "channel." ++ ch.name ++ ".tail", elemTy := .u32, elemBytes := 4, elemMult := 1 }, 1) ::
          (seg, { colName := "channel." ++ ch.name ++ ".count", elemTy := .u32, elemBytes := 4, elemMult := 1 }, 1) ::
          leaves.map (fun s => (seg, s, ch.cap))
  | .htableDecl ht =>
      if ht.cap == 0 || ht.probe == 0 then none
      else do
        let kLeaves ← flattenDeclTyCols 16 types ht.keyTy ("htable." ++ ht.name ++ ".key")
        let vLeaves ← flattenDeclTyCols 16 types ht.valTy ("htable." ++ ht.name ++ ".val")
        some (
          (.state, { colName := "htable." ++ ht.name ++ ".occupied", elemTy := .u32, elemBytes := 4, elemMult := 1 }, bitsetWords ht.cap) ::
          (kLeaves.map (fun s => (.state, s, ht.cap)) ++ vLeaves.map (fun s => (.state, s, ht.cap)))
        )
  | .cortexDecl cx =>
      if cx.maxActive == 0 then none
      else
        let hotB := cx.entries.foldl (fun acc e => match e with | .hotState b => b | _ => acc) 64
        let hotB' := if hotB == 0 then 64 else hotB
        let wParam := cx.entries.foldl (fun acc e => match e with | .weights _ p _ => p | _ => acc) 0
        let base := [
          (.state, { colName := "cortex." ++ cx.name ++ ".activeMask", elemTy := .u32, elemBytes := 4, elemMult := 1 }, bitsetWords cx.maxActive),
          (.state, { colName := "cortex." ++ cx.name ++ ".hotState", elemTy := .u8, elemBytes := 1, elemMult := hotB' }, cx.maxActive),
          (.state, { colName := "cortex." ++ cx.name ++ ".memory", elemTy := .hv4k, elemBytes := 512, elemMult := 1 }, cx.maxActive)
        ]
        if wParam == 0 then some base
        else some (base ++ [(.state, { colName := "cortex." ++ cx.name ++ ".weights", elemTy := .u8, elemBytes := 1, elemMult := wParam }, cx.maxActive)])
  | _ => some []

def collectWorldItemsSoa (types : List TypeDecl) (cardOf : String → Option Nat) :
    List WorldItem → Option (List (Segment × LeafColSpec × Nat))
  | [] => some []
  | it :: rest => do
      let here ← collectWorldItemSoa types cardOf it
      let tail ← collectWorldItemsSoa types cardOf rest
      some (here ++ tail)

def collectHoldSlotsSoa (types : List TypeDecl) :
    List HoldSlotDesc → Option (List (Segment × LeafColSpec × Nat))
  | [] => some []
  | hs :: rest => do
      let leaves ← flattenDeclTyCols 16 types hs.ty hs.colPrefix
      let tail ← collectHoldSlotsSoa types rest
      some (leaves.map (fun s => (.state, s, hs.card)) ++ tail)

/-- Sequentially allocate 64-byte-aligned columns within a single `Segment`. -/
def allocSegCols (seg : Segment) (specs : List (LeafColSpec × Nat)) (cur : Nat) :
    List SoaColumn × Nat :=
  match specs with
  | [] => ([], cur)
  | (sp, domCard) :: rest =>
      let off := alignUp64 cur
      let card := domCard * sp.elemMult
      let bytes := card * sp.elemBytes
      let col : SoaColumn :=
        { colName := sp.colName, seg := seg, elemTy := sp.elemTy,
          elemBytes := sp.elemBytes, elemMult := sp.elemMult, card := card, off := off, bytes := bytes }
      let (cols, cur') := allocSegCols seg rest (off + bytes)
      (col :: cols, cur')

/-- Segment byte capacity in a `MemoryLayout`. -/
def segBytesOf (L : MemoryLayout) : Segment → Nat
  | .state => L.stateBytes
  | .input => L.inputBytes
  | .table => L.tableBytes
  | .output => L.outputBytes
  | .evalSeg => L.evalBytes
  | .scratch => L.scratchBytes

/-- Extract `PoolLayoutDesc`, `ChannelLayoutDesc`, `HTableLayoutDesc`, `ColdBankDesc` metadata. -/
def extractPoolDescs (items : List WorldItem) : List PoolLayoutDesc :=
  items.filterMap fun
    | .poolDecl pl => some {
        poolName := pl.name, maxCap := pl.maxCap,
        countCol := "pool." ++ pl.name ++ ".count",
        freeHeadCol := "pool." ++ pl.name ++ ".freeHead",
        activeMaskCol := "pool." ++ pl.name ++ ".activeMask",
        freeNextCol := "pool." ++ pl.name ++ ".freeNext",
        genCol := "pool." ++ pl.name ++ ".gen" }
    | _ => none

def extractChannelDescs (items : List WorldItem) : List ChannelLayoutDesc :=
  items.filterMap fun
    | .channelDecl ch =>
        let seg := match ch.dir with | .input => Segment.input | .output => Segment.output
        some {
          chanName := ch.name, dir := ch.dir, seg := seg, cap := ch.cap, ty := ch.ty,
          headCol := "channel." ++ ch.name ++ ".head",
          tailCol := "channel." ++ ch.name ++ ".tail",
          countCol := "channel." ++ ch.name ++ ".count",
          ringPrefix := "channel." ++ ch.name ++ ".ring" }
    | _ => none

def extractHTableDescs (items : List WorldItem) : List HTableLayoutDesc :=
  items.filterMap fun
    | .htableDecl ht => some {
        tableName := ht.name, cap := ht.cap, probeBound := ht.probe,
        keyTy := ht.keyTy, valTy := ht.valTy,
        occupiedCol := "htable." ++ ht.name ++ ".occupied",
        keyPrefix := "htable." ++ ht.name ++ ".key",
        valPrefix := "htable." ++ ht.name ++ ".val" }
    | _ => none

def extractColdBankDescs (items : List WorldItem) : List ColdBankDesc :=
  items.flatMap fun
    | .cortexDecl cx =>
        cx.entries.filterMap fun
          | .coldBank slabB lruB delay _ =>
              some { cortexName := cx.name, bankName := cx.name ++ ".cold_bank",
                     slabBytes := slabB, lruBytes := lruB, delayTicks := delay }
          | .formulaSlab basis metaKind lruB delay _ =>
              some { cortexName := cx.name, bankName := s!"{cx.name}.formula_slab({basis},{metaKind})",
                     slabBytes := lruB, lruBytes := lruB, delayTicks := delay }
          | _ => none
    | _ => []

/-- Build the authoritative `SoaLayout` for an elaborated `TypedDeclProg`. -/
def buildSoaLayout (p : TypedDeclProg) : Option SoaLayout := do
  let types : List TypeDecl := p.raw.items.filterMap fun
    | .typeDecl d => some d
    | _ => none
  let itemSpecs ← collectWorldItemsSoa types (domainCardOf p.env) p.raw.items
  let holds := collectProgramHolds p
  let holdSpecs ← collectHoldSlotsSoa types holds
  let allSpecs := itemSpecs ++ holdSpecs
  let stSpecs := allSpecs.filterMap (fun e => if e.1 == .state then some e.2 else none)
  let inSpecs := allSpecs.filterMap (fun e => if e.1 == .input then some e.2 else none)
  let tbSpecs := allSpecs.filterMap (fun e => if e.1 == .table then some e.2 else none)
  let outSpecs := allSpecs.filterMap (fun e => if e.1 == .output then some e.2 else none)
  -- Reserve `[0, 64)` in `Segment.state` for the canonical `tick : u32` header.
  let (stCols, stUsed) := allocSegCols .state stSpecs 64
  let (inCols, inUsed) := allocSegCols .input inSpecs 0
  let (tbCols, tbUsed) := allocSegCols .table tbSpecs 0
  let (outCols, outUsed) := allocSegCols .output outSpecs 0
  let stateBytes := alignUpPage stUsed
  let inputBytes := alignUpPage inUsed
  let tableBytes := alignUpPage tbUsed
  let outputBytes := alignUpPage outUsed
  let L : MemoryLayout :=
    { stateBytes := stateBytes
      inputBytes := inputBytes
      tableBytes := tableBytes
      outputBytes := outputBytes
      evalBytes := 65536
      scratchBytes := stateBytes }
  if L.valid then
    some {
      worldName := p.name
      columns := stCols ++ inCols ++ tbCols ++ outCols
      pools := extractPoolDescs p.raw.items
      channels := extractChannelDescs p.raw.items
      htables := extractHTableDescs p.raw.items
      coldBanks := extractColdBankDescs p.raw.items
      holdSlots := holds
      usedStateBytes := stUsed
      usedInputBytes := inUsed
      usedTableBytes := tbUsed
      usedOutputBytes := outUsed
      memLayout := L
    }
  else
    none

/-! ## 5. Kernel-Checked Disjointness & Containment Proofs -/

private theorem collectEntityFieldsSoa_exact (types : List TypeDecl) (entName : String) (c : Nat) :
    ∀ efs out, collectEntityFieldsSoa types entName c efs = some out →
      ∀ e ∈ out, e.2.1.elemBytes = declLeafByteSize e.2.1.elemTy := by
  intro efs
  induction efs with
  | nil => intro out ho; simp [collectEntityFieldsSoa] at ho; subst ho; intro _ he; cases he
  | cons ef tl ih =>
      rcases ef with ⟨fnm, fty⟩
      intro out ho
      simp only [collectEntityFieldsSoa, Option.bind_eq_bind] at ho
      cases h1 : flattenDeclTyCols 16 types fty ("entity." ++ entName ++ "." ++ fnm) with
      | none => simp [h1] at ho
      | some l1 =>
          rw [h1] at ho; dsimp only [Option.bind] at ho
          cases h2 : collectEntityFieldsSoa types entName c tl with
          | none => simp [h2] at ho
          | some l2 =>
              rw [h2] at ho; simp only [Option.bind, Option.some.injEq] at ho
              subst ho; intro e he
              rcases List.mem_append.mp he with hm1 | hm2
              · rcases List.mem_map.mp hm1 with ⟨s, hs, rfl⟩
                exact flattenDeclTyCols_elemBytes_exact 16 types fty _ l1 h1 s hs
              · exact ih l2 h2 e hm2

private theorem collectWorldItemSoa_exact (types : List TypeDecl) (cardOf : String → Option Nat)
    (it : WorldItem) (out : List (Segment × LeafColSpec × Nat))
    (h : collectWorldItemSoa types cardOf it = some out) :
    ∀ e ∈ out, e.2.1.elemBytes = declLeafByteSize e.2.1.elemTy := by
  cases it with
  | fieldDecl f =>
      simp only [collectWorldItemSoa, Option.bind_eq_bind] at h
      cases hc : cardOf f.indexSet with
      | none => simp [hc] at h
      | some c =>
          rw [hc] at h; dsimp only [Option.bind] at h
          cases hl : flattenDeclTyCols 16 types f.ty ("field." ++ f.name) with
          | none => simp [hl] at h
          | some ls =>
              rw [hl] at h; simp only [Option.bind, Option.some.injEq] at h
              subst h; intro e he
              rcases List.mem_map.mp he with ⟨s, hs, rfl⟩
              exact flattenDeclTyCols_elemBytes_exact 16 types f.ty _ ls hl s hs
  | entityDecl ent =>
      simp only [collectWorldItemSoa, Option.bind_eq_bind] at h
      cases hc : cardOf ent.indexSet with
      | none => simp [hc] at h
      | some c =>
          rw [hc] at h; dsimp only [Option.bind] at h
          exact collectEntityFieldsSoa_exact types ent.name c ent.fields out h
  | poolDecl pl =>
      simp only [collectWorldItemSoa] at h
      split at h
      · cases h
      · injection h with hh; subst hh; intro e he
        rcases List.mem_cons.mp he with rfl | he; · rfl
        rcases List.mem_cons.mp he with rfl | he; · rfl
        rcases List.mem_cons.mp he with rfl | he; · rfl
        rcases List.mem_cons.mp he with rfl | he; · rfl
        simp only [List.mem_singleton] at he; subst he; rfl
  | channelDecl ch =>
      simp only [collectWorldItemSoa] at h
      split at h
      · cases h
      · cases hl : flattenDeclTyCols 16 types ch.ty ("channel." ++ ch.name ++ ".ring") with
        | none => simp [hl] at h
        | some ls =>
            rw [hl] at h; simp only [Option.map_some, Option.some.injEq] at h
            subst h; intro e he
            rcases List.mem_cons.mp he with rfl | he; · rfl
            rcases List.mem_cons.mp he with rfl | he; · rfl
            rcases List.mem_cons.mp he with rfl | he; · rfl
            rcases List.mem_map.mp he with ⟨s, hs, rfl⟩
            exact flattenDeclTyCols_elemBytes_exact 16 types ch.ty _ ls hl s hs
  | htableDecl ht =>
      simp only [collectWorldItemSoa] at h
      split at h
      · cases h
      · simp only [Option.bind_eq_bind] at h
        cases hk : flattenDeclTyCols 16 types ht.keyTy ("htable." ++ ht.name ++ ".key") with
        | none => simp [hk] at h
        | some kl =>
            rw [hk] at h; dsimp only [Option.bind] at h
            cases hv : flattenDeclTyCols 16 types ht.valTy ("htable." ++ ht.name ++ ".val") with
            | none => simp [hv] at h
            | some vl =>
                rw [hv] at h; simp only [Option.bind, Option.some.injEq] at h
                subst h; intro e he
                rcases List.mem_cons.mp he with rfl | he; · rfl
                rcases List.mem_append.mp he with hkm | hvm
                · rcases List.mem_map.mp hkm with ⟨s, hs, rfl⟩
                  exact flattenDeclTyCols_elemBytes_exact 16 types ht.keyTy _ kl hk s hs
                · rcases List.mem_map.mp hvm with ⟨s, hs, rfl⟩
                  exact flattenDeclTyCols_elemBytes_exact 16 types ht.valTy _ vl hv s hs
  | cortexDecl cx =>
      simp only [collectWorldItemSoa] at h
      split at h
      · cases h
      · split at h
        · injection h with hh; subst hh; intro e he
          rcases List.mem_cons.mp he with rfl | he; · rfl
          rcases List.mem_cons.mp he with rfl | he; · rfl
          simp only [List.mem_singleton] at he; subst he; rfl
        · injection h with hh; subst hh; intro e he
          rcases List.mem_append.mp he with hb | hw
          · rcases List.mem_cons.mp hb with rfl | hb; · rfl
            rcases List.mem_cons.mp hb with rfl | hb; · rfl
            simp only [List.mem_singleton] at hb; subst hb; rfl
          · simp only [List.mem_singleton] at hw; subst hw; rfl
  | _ =>
      simp only [collectWorldItemSoa, Option.some.injEq] at h; subst h; intro _ he; cases he

private theorem collectWorldItemsSoa_exact (types : List TypeDecl) (cardOf : String → Option Nat) :
    ∀ items out, collectWorldItemsSoa types cardOf items = some out →
      ∀ e ∈ out, e.2.1.elemBytes = declLeafByteSize e.2.1.elemTy := by
  intro items
  induction items with
  | nil => intro out ho; simp [collectWorldItemsSoa] at ho; subst ho; intro _ he; cases he
  | cons it rest ih =>
      intro out ho
      simp only [collectWorldItemsSoa, Option.bind_eq_bind] at ho
      cases h1 : collectWorldItemSoa types cardOf it with
      | none => simp [h1] at ho
      | some l1 =>
          rw [h1] at ho; dsimp only [Option.bind] at ho
          cases h2 : collectWorldItemsSoa types cardOf rest with
          | none => simp [h2] at ho
          | some l2 =>
              rw [h2] at ho; simp only [Option.bind, Option.some.injEq] at ho
              subst ho; intro e he
              rcases List.mem_append.mp he with hm1 | hm2
              · exact collectWorldItemSoa_exact types cardOf it l1 h1 e hm1
              · exact ih l2 h2 e hm2

private theorem collectHoldSlotsSoa_exact (types : List TypeDecl) :
    ∀ holds out, collectHoldSlotsSoa types holds = some out →
      ∀ e ∈ out, e.2.1.elemBytes = declLeafByteSize e.2.1.elemTy := by
  intro holds
  induction holds with
  | nil => intro out ho; simp [collectHoldSlotsSoa] at ho; subst ho; intro _ he; cases he
  | cons hs rest ih =>
      intro out ho
      simp only [collectHoldSlotsSoa, Option.bind_eq_bind] at ho
      cases h1 : flattenDeclTyCols 16 types hs.ty hs.colPrefix with
      | none => simp [h1] at ho
      | some l1 =>
          rw [h1] at ho; dsimp only [Option.bind] at ho
          cases h2 : collectHoldSlotsSoa types rest with
          | none => simp [h2] at ho
          | some l2 =>
              rw [h2] at ho; simp only [Option.bind, Option.some.injEq] at ho
              subst ho; intro e he
              rcases List.mem_append.mp he with hm1 | hm2
              · rcases List.mem_map.mp hm1 with ⟨s, hs', rfl⟩
                exact flattenDeclTyCols_elemBytes_exact 16 types hs.ty _ l1 h1 s hs'
              · exact ih l2 h2 e hm2

private theorem byteSpan_disjoint_of_ne_seg {a b : ByteSpan} (hne : a.seg ≠ b.seg) :
    a.disjoint b = true := by
  unfold ByteSpan.disjoint
  have hb : (a.seg == b.seg) = false := beq_false_of_ne hne
  simp [hb]

private theorem byteSpan_disjoint_of_le {a b : ByteSpan} (hle : a.off + a.len ≤ b.off) :
    a.disjoint b = true := by
  unfold ByteSpan.disjoint
  have h1 : decide (a.off + a.len ≤ b.off) = true := decide_eq_true hle
  simp [h1]

private theorem allocSegCols_props (seg : Segment) (specs : List (LeafColSpec × Nat)) (cur : Nat)
    (helem : ∀ e ∈ specs, e.1.elemBytes = declLeafByteSize e.1.elemTy) :
    let r := allocSegCols seg specs cur
    cur ≤ r.2 ∧
    (∀ c ∈ r.1, c.seg = seg ∧ cur ≤ c.off ∧ c.off % 64 = 0 ∧
      c.off + c.bytes ≤ r.2 ∧ c.bytes = c.card * c.elemBytes ∧
      c.elemBytes = declLeafByteSize c.elemTy) ∧
    r.1.Pairwise (fun a b => a.toByteSpan.disjoint b.toByteSpan = true) := by
  induction specs generalizing cur with
  | nil =>
      simp only [allocSegCols]
      exact ⟨Nat.le_refl _, (fun _ hm => by cases hm), List.Pairwise.nil⟩
  | cons hd tl ih =>
      rcases hd with ⟨sp, domCard⟩
      have hsp : sp.elemBytes = declLeafByteSize sp.elemTy := helem _ (List.mem_cons_self ..)
      have htl : ∀ e ∈ tl, e.1.elemBytes = declLeafByteSize e.1.elemTy :=
        fun e he => helem e (List.mem_cons_of_mem _ he)
      simp only [allocSegCols]
      have hrec := ih (alignUp64 cur + domCard * sp.elemMult * sp.elemBytes) htl
      rcases hrec with ⟨hcur', hall', hpw'⟩
      have hge : cur ≤ alignUp64 cur := alignUp64_ge cur
      have hmod : alignUp64 cur % 64 = 0 := alignUp64_mod64 cur
      refine ⟨by omega, ?_, ?_⟩
      · intro c hc
        rcases List.mem_cons.mp hc with rfl | hcm
        · exact ⟨rfl, hge, hmod, by omega, rfl, hsp⟩
        · have ⟨h1, h2, h3, h4, h5, h6⟩ := hall' c hcm
          exact ⟨h1, by omega, h3, h4, h5, h6⟩
      · refine List.Pairwise.cons ?_ hpw'
        intro c hcm
        have ⟨_, h2, _, _, _, _⟩ := hall' c hcm
        exact byteSpan_disjoint_of_le (by simp only [SoaColumn.toByteSpan]; omega)

private theorem pairwise_append_of_disjoint {α : Type} {R : α → α → Prop} {l1 l2 : List α}
    (h1 : l1.Pairwise R) (h2 : l2.Pairwise R) (h12 : ∀ a ∈ l1, ∀ b ∈ l2, R a b) :
    (l1 ++ l2).Pairwise R := by
  rw [List.pairwise_append]
  exact ⟨h1, h2, h12⟩

private theorem filterMap_seg_exact (seg : Segment) (allSpecs : List (Segment × LeafColSpec × Nat))
    (hall : ∀ e ∈ allSpecs, e.2.1.elemBytes = declLeafByteSize e.2.1.elemTy) :
    ∀ e ∈ allSpecs.filterMap (fun x => if x.1 == seg then some x.2 else none),
      e.1.elemBytes = declLeafByteSize e.1.elemTy := by
  intro e he
  rcases List.mem_filterMap.mp he with ⟨x, hxm, hfx⟩
  split at hfx
  · injection hfx with heq; subst heq; exact hall x hxm
  · cases hfx

private theorem opt_bind_some {α β : Type} {x : Option α} {f : α → Option β} {y : β}
    (h : x.bind f = some y) : ∃ a, x = some a ∧ f a = some y := by
  cases x with
  | none => cases h
  | some a => exact ⟨a, rfl, h⟩

private theorem byteSpan_disjoint_comm (a b : ByteSpan) :
    a.disjoint b = b.disjoint a := by
  rcases a with ⟨sa, oa, la⟩
  rcases b with ⟨sb, ob, lb⟩
  unfold ByteSpan.disjoint
  dsimp only
  have h1 : ((la == 0) || (lb == 0)) = ((lb == 0) || (la == 0)) := Bool.or_comm _ _
  have h2 : (decide (oa + la ≤ ob) || decide (ob + lb ≤ oa)) =
            (decide (ob + lb ≤ oa) || decide (oa + la ≤ ob)) := Bool.or_comm _ _
  rw [h1, h2]
  cases sa <;> cases sb <;> rfl

/-- **Theorem (`soaLayout_all_lenses_disjoint_and_inbounds`)**:
    For every `SoaLayout` produced by `buildSoaLayout p`:
    1. `lay.memLayout.valid = true`;
    2. Every column `c ∈ lay.columns` is 64-byte aligned, has exact typed leaf byte size
       `c.elemBytes = declLeafByteSize c.elemTy`, has `c.bytes = c.card * c.elemBytes`,
       fits strictly within `segBytesOf lay.memLayout c.seg`, and is disjoint from the
       reserved `[0, 64)` `tickLens` header;
    3. Every pair of distinct columns in `lay.columns` has `ByteSpan.disjoint = true`! -/
theorem soaLayout_all_lenses_disjoint_and_inbounds (p : TypedDeclProg) (lay : SoaLayout)
    (h : buildSoaLayout p = some lay) :
    lay.memLayout.valid = true ∧
    (∀ c ∈ lay.columns,
      c.off % 64 = 0 ∧
      c.elemBytes = declLeafByteSize c.elemTy ∧
      c.bytes = c.card * c.elemBytes ∧
      c.off + c.bytes ≤ segBytesOf lay.memLayout c.seg ∧
      tickLens.span.disjoint c.toByteSpan = true) ∧
    lay.columns.Pairwise (fun a b => a.toByteSpan.disjoint b.toByteSpan = true) := by
  unfold buildSoaLayout at h
  simp only [Option.bind_eq_bind] at h
  obtain ⟨itemSpecs, h1, h⟩ := opt_bind_some h
  obtain ⟨holdSpecs, h2, h⟩ := opt_bind_some h
  have hallSpecs : ∀ e ∈ itemSpecs ++ holdSpecs, e.2.1.elemBytes = declLeafByteSize e.2.1.elemTy := by
    intro e he
    rcases List.mem_append.mp he with hm1 | hm2
    · exact collectWorldItemsSoa_exact _ _ _ _ h1 e hm1
    · exact collectHoldSlotsSoa_exact _ _ _ h2 e hm2
  have hst := allocSegCols_props .state _ 64 (filterMap_seg_exact .state _ hallSpecs)
  have hin := allocSegCols_props .input _ 0 (filterMap_seg_exact .input _ hallSpecs)
  have htb := allocSegCols_props .table _ 0 (filterMap_seg_exact .table _ hallSpecs)
  have hout := allocSegCols_props .output _ 0 (filterMap_seg_exact .output _ hallSpecs)
  split at h
  · rename_i hval
    injection h with hEq; subst hEq
    dsimp only
    rcases hst with ⟨_, hstA, hstP⟩
    rcases hin with ⟨_, hinA, hinP⟩
    rcases htb with ⟨_, htbA, htbP⟩
    rcases hout with ⟨_, houtA, houtP⟩
    refine ⟨hval, ?_, ?_⟩
    · intro c hc
      rcases List.mem_append.mp hc with h123 | h4
      · rcases List.mem_append.mp h123 with h12 | h3
        · rcases List.mem_append.mp h12 with h1' | h2'
          · have ⟨hs, hoff, hmod, hle, hby, hel⟩ := hstA c h1'
            have hpg := alignUpPage_ge (allocSegCols .state
              ((itemSpecs ++ holdSpecs).filterMap fun e => if e.1 == .state then some e.2 else none) 64).2
            refine ⟨hmod, hel, hby, by rw [hs]; simp only [segBytesOf]; omega, ?_⟩
            exact byteSpan_disjoint_of_le (by simp only [tickLens, MemLens.u32Lens, SoaColumn.toByteSpan]; omega)
          · have ⟨hs, _, hmod, hle, hby, hel⟩ := hinA c h2'
            have hpg := alignUpPage_ge (allocSegCols .input
              ((itemSpecs ++ holdSpecs).filterMap fun e => if e.1 == .input then some e.2 else none) 0).2
            refine ⟨hmod, hel, hby, by rw [hs]; simp only [segBytesOf]; omega, ?_⟩
            exact byteSpan_disjoint_of_ne_seg (by simp only [tickLens, MemLens.u32Lens, SoaColumn.toByteSpan, hs]; decide)
        · have ⟨hs, _, hmod, hle, hby, hel⟩ := htbA c h3
          have hpg := alignUpPage_ge (allocSegCols .table
            ((itemSpecs ++ holdSpecs).filterMap fun e => if e.1 == .table then some e.2 else none) 0).2
          refine ⟨hmod, hel, hby, by rw [hs]; simp only [segBytesOf]; omega, ?_⟩
          exact byteSpan_disjoint_of_ne_seg (by simp only [tickLens, MemLens.u32Lens, SoaColumn.toByteSpan, hs]; decide)
      · have ⟨hs, _, hmod, hle, hby, hel⟩ := houtA c h4
        have hpg := alignUpPage_ge (allocSegCols .output
          ((itemSpecs ++ holdSpecs).filterMap fun e => if e.1 == .output then some e.2 else none) 0).2
        refine ⟨hmod, hel, hby, by rw [hs]; simp only [segBytesOf]; omega, ?_⟩
        exact byteSpan_disjoint_of_ne_seg (by simp only [tickLens, MemLens.u32Lens, SoaColumn.toByteSpan, hs]; decide)
    · have h12 := pairwise_append_of_disjoint hstP hinP fun a ha b hb =>
        byteSpan_disjoint_of_ne_seg (by simp only [SoaColumn.toByteSpan, (hstA a ha).1, (hinA b hb).1]; decide)
      have h123 := pairwise_append_of_disjoint h12 htbP fun a ha b hb => by
        rcases List.mem_append.mp ha with ha1 | ha2
        · exact byteSpan_disjoint_of_ne_seg (by simp only [SoaColumn.toByteSpan, (hstA a ha1).1, (htbA b hb).1]; decide)
        · exact byteSpan_disjoint_of_ne_seg (by simp only [SoaColumn.toByteSpan, (hinA a ha2).1, (htbA b hb).1]; decide)
      exact pairwise_append_of_disjoint h123 houtP fun a ha b hb => by
        rcases List.mem_append.mp ha with ha12 | ha3
        · rcases List.mem_append.mp ha12 with ha1 | ha2
          · exact byteSpan_disjoint_of_ne_seg (by simp only [SoaColumn.toByteSpan, (hstA a ha1).1, (houtA b hb).1]; decide)
          · exact byteSpan_disjoint_of_ne_seg (by simp only [SoaColumn.toByteSpan, (hinA a ha2).1, (houtA b hb).1]; decide)
        · exact byteSpan_disjoint_of_ne_seg (by simp only [SoaColumn.toByteSpan, (htbA a ha3).1, (houtA b hb).1]; decide)
  · cases h

/-- Distinct indices `i ≠ j` in the same column yield disjoint `ByteSpan`s. -/
theorem soaLayout_elemSpan_disjoint (c : SoaColumn) {i j : Nat} (hne : i ≠ j) :
    (c.elemSpan i).disjoint (c.elemSpan j) = true := by
  unfold ByteSpan.disjoint SoaColumn.elemSpan
  dsimp only
  by_cases hlt : i < j
  · have hle : c.off + i * c.elemBytes + c.elemBytes ≤ c.off + j * c.elemBytes := by
      have h1 : (i + 1) * c.elemBytes ≤ j * c.elemBytes := Nat.mul_le_mul_right c.elemBytes hlt
      rw [Nat.add_mul, Nat.one_mul] at h1
      omega
    simp [decide_eq_true hle]
  · have hgt : j < i := by omega
    have hle : c.off + j * c.elemBytes + c.elemBytes ≤ c.off + i * c.elemBytes := by
      have h1 : (j + 1) * c.elemBytes ≤ i * c.elemBytes := Nat.mul_le_mul_right c.elemBytes hgt
      rw [Nat.add_mul, Nat.one_mul] at h1
      omega
    simp [decide_eq_true hle]

/-! ## 6. Lossless Round-Trip Theorems Over `WrelaCore.Mem` -/

/-- Scalar lossless round-trip over `WrelaCore.Mem` via `natBytesLens`. -/
theorem soaLayout_scalar_roundtrip (seg : Segment) (off k : Nat)
    (m m' : Mem) (v : { n : Nat // n < 256 ^ k })
    (hw : (natBytesLens seg off k).write m v = some m') :
    (natBytesLens seg off k).read m' = some v :=
  MemLens.read_write_same _ hw

/-- Componentwise `vec3<T>` lossless round-trip across three disjoint SoA columns (`.x`, `.y`, `.z`):
    writing `(vx, vy, vz)` and reading back each lane yields `(vx, vy, vz)` independently
    with zero cross-lane interference. -/
theorem soaLayout_vec3_roundtrip (seg : Segment) (offX offY offZ k : Nat)
    (hxy : ({ seg := seg, off := offX, len := k } : ByteSpan).disjoint { seg := seg, off := offY, len := k } = true)
    (hxz : ({ seg := seg, off := offX, len := k } : ByteSpan).disjoint { seg := seg, off := offZ, len := k } = true)
    (hyz : ({ seg := seg, off := offY, len := k } : ByteSpan).disjoint { seg := seg, off := offZ, len := k } = true)
    (m0 m1 m2 m3 : Mem) (vx vy vz : { n : Nat // n < 256 ^ k })
    (hwx : (natBytesLens seg offX k).write m0 vx = some m1)
    (hwy : (natBytesLens seg offY k).write m1 vy = some m2)
    (hwz : (natBytesLens seg offZ k).write m2 vz = some m3) :
    (natBytesLens seg offX k).read m3 = some vx ∧
    (natBytesLens seg offY k).read m3 = some vy ∧
    (natBytesLens seg offZ k).read m3 = some vz := by
  have hyx : (natBytesLens seg offY k).span.disjoint (natBytesLens seg offX k).span = true := by
    simp only [natBytesLens]; rw [byteSpan_disjoint_comm]; exact hxy
  have hzx : (natBytesLens seg offZ k).span.disjoint (natBytesLens seg offX k).span = true := by
    simp only [natBytesLens]; rw [byteSpan_disjoint_comm]; exact hxz
  have hzy : (natBytesLens seg offZ k).span.disjoint (natBytesLens seg offY k).span = true := by
    simp only [natBytesLens]; rw [byteSpan_disjoint_comm]; exact hyz
  refine ⟨?_, ?_, ?_⟩
  · rw [MemLens.read_write_disjoint (natBytesLens seg offZ k) (natBytesLens seg offX k) hwz hzx,
        MemLens.read_write_disjoint (natBytesLens seg offY k) (natBytesLens seg offX k) hwy hyx,
        MemLens.read_write_same (natBytesLens seg offX k) hwx]
  · rw [MemLens.read_write_disjoint (natBytesLens seg offZ k) (natBytesLens seg offY k) hwz hzy,
        MemLens.read_write_same (natBytesLens seg offY k) hwy]
  · exact MemLens.read_write_same (natBytesLens seg offZ k) hwz

/-- Contiguous 8-lane `fiber8<T>` lossless round-trip (`16 B` for `i16`, `32 B` for `i32`, etc.). -/
theorem soaLayout_fiber8_roundtrip (seg : Segment) (off k : Nat)
    (m m' : Mem) (v : { ws : List Nat // ws.length = 8 ∧ ∀ w ∈ ws, w < 256 ^ k })
    (hw : (laneVecLens seg off 8 k).write m v = some m') :
    (laneVecLens seg off 8 k).read m' = some v :=
  MemLens.read_write_same _ hw

/-- Contiguous 48-byte `leech24` (`3 × fiber8<i16>` = `24 × 2 B`) lossless round-trip. -/
theorem soaLayout_leech24_roundtrip (seg : Segment) (off : Nat)
    (m m' : Mem) (v : { ws : List Nat // ws.length = 24 ∧ ∀ w ∈ ws, w < 256 ^ 2 })
    (hw : (laneVecLens seg off 24 2).write m v = some m') :
    (laneVecLens seg off 24 2).read m' = some v :=
  MemLens.read_write_same _ hw

/-- Contiguous 512-byte `hv4k` (`128 × u32`) lossless round-trip. -/
theorem soaLayout_hv4k_roundtrip (seg : Segment) (off : Nat)
    (m m' : Mem) (v : { ws : List Nat // ws.length = 128 ∧ ∀ w ∈ ws, w < 256 ^ 4 })
    (hw : (laneVecLens seg off 128 4).write m v = some m') :
    (laneVecLens seg off 128 4).read m' = some v :=
  MemLens.read_write_same _ hw

/-- Record (2-column generic) lossless round-trip over disjoint SoA columns. -/
theorem soaLayout_record_roundtrip {α β : Type} (l1 : MemLens α) (l2 : MemLens β)
    (hdisj : l2.span.disjoint l1.span = true)
    (m0 m1 m2 : Mem) (a : α) (b : β)
    (hw1 : l1.write m0 a = some m1) (hw2 : l2.write m1 b = some m2) :
    l1.read m2 = some a ∧ l2.read m2 = some b :=
  ⟨by rw [MemLens.read_write_disjoint _ _ hw2 hdisj, MemLens.read_write_same _ hw1],
   MemLens.read_write_same _ hw2⟩

/-- Enum (`.__tag` `u32` + exact `.__payload` bytes) lossless round-trip over disjoint SoA columns. -/
theorem soaLayout_enum_roundtrip (seg : Segment) (tagOff payOff payLen : Nat)
    (hdisj : ({ seg := seg, off := payOff, len := payLen } : ByteSpan).disjoint
             { seg := seg, off := tagOff, len := 4 } = true)
    (m0 m1 m2 : Mem) (tag : BitVec 32) (pay : { bs : List UInt8 // bs.length = payLen })
    (hwTag : (MemLens.u32Lens seg tagOff).write m0 tag = some m1)
    (hwPay : ({ span := { seg := seg, off := payOff, len := payLen },
                encode := fun v => v.val,
                decode := fun bs => if h : bs.length = payLen then some ⟨bs, h⟩ else none,
                len_ok := fun v => v.property,
                roundtrip := fun v => by simp [v.property] } : MemLens { bs : List UInt8 // bs.length = payLen }).write m1 pay = some m2) :
    (MemLens.u32Lens seg tagOff).read m2 = some tag ∧
    ({ span := { seg := seg, off := payOff, len := payLen },
       encode := fun v => v.val,
       decode := fun bs => if h : bs.length = payLen then some ⟨bs, h⟩ else none,
       len_ok := fun v => v.property,
       roundtrip := fun v => by simp [v.property] } : MemLens { bs : List UInt8 // bs.length = payLen }).read m2 = some pay :=
  ⟨by rw [MemLens.read_write_disjoint _ _ hwPay hdisj, MemLens.read_write_same _ hwTag],
   MemLens.read_write_same _ hwPay⟩

end WrelaLang
