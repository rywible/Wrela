/-
  WrelaSpec.DeclAbi — Phase 30 Part 1: Full Multi-Word Rich-Type SoA ABI.

  Replaces 4-byte scalar approximations with exact typed SoA multi-lane layout for every
  `DeclTy` across true memory segments (`Segment.state`, `Segment.input`, `Segment.output`):
  - `u8`/`i8`/`bool` → 1-byte lane; `u16`/`i16`/`fix16` → 2-byte lane;
    `u32`/`i32` → 4-byte lane; `u64`/`i64` → 8-byte lane;
  - `vec3<T>` → 3 contiguous 64-byte-aligned SoA arrays (`.x`, `.y`, `.z`) of exact `T` lanes;
  - `record { f1: T1; ... }` → flat SoA column per field with exact typed sizes;
  - `enum { V0(T0), ... }` → contiguous 4-byte `u32` `.__tag` column + exact-sized `.__payload`
    column (`u8` array of `maxPayloadBytes`, never truncating compound payloads like `vec3`/`record`);
  - `hv4k` → contiguous 512-byte (128 × `u32` / 32 × `v128`) hypervector slice per element;
  - `@input` channels allocate in `Segment.input`, `@output` channels allocate in `Segment.output`,
    and `field`/`entity`/`pool`/`cortex` allocate in `Segment.state`.

  Kernel-checked theorems (zero `sorry`, axioms ⊆ `{propext, Quot.sound, Classical.choice}`):
  1. `declAbi_slots_disjoint_and_inbounds`: every synthesized SoA lane column is 64-byte
     aligned, satisfies `elemBytes = declScalarByteSize elemTy`, is pairwise disjoint within its
     segment (`.state`, `.input`, or `.output`), and fits strictly inside `MemoryLayout` bounds.
  2. `declAbi_roundtrip_exact`: encoding and decoding any well-formed `RichDeclVal`
     (`.scalarV`, `.vec3V`, `.recordV`, `.enumV`, `.hv4kV`) through the multi-word SoA byte layout
     is an exact lossless round-trip.
  3. `declAbi_vec3_roundtrip`: componentwise `.x`/`.y`/`.z` write-read round-trip preserves all
     3 lanes independently without scalar collapsing or cross-lane interference.
  4. `declAbi_hv4k_roundtrip` & `hv4k_xor_bind_self_inverse`: exact 512-byte `hv4k` round-trip
     and exact self-inverse XOR-bind law `(a ^ b) ^ b = a`.
-/
import WrelaSpec.DeclCheck
import WrelaSpec.DeclLower

namespace WrelaSpec

/-! ## 1. Exact Multi-Word Scalar & Compound Type Sizing -/

/-- Exact byte size of a primitive/leaf `DeclTy`. -/
def declScalarByteSize : DeclTy → Nat
  | .i8 | .u8 | .bool => 1
  | .i16 | .u16 | .fix16 => 2
  | .i32 | .u32 => 4
  | .i64 | .u64 => 8
  | .hv4k => 512
  | .vec3 _ => 4
  | .named _ => 4

/-- Lookup a named type declaration (`enum` or `record`) in a program's type table. -/
def lookupTypeDeclAbi (types : List TypeDecl) (name : String) : Option TypeBody :=
  (types.find? (fun td => td.name == name)).map (·.body)

/-- Sum field byte sizes using a provided recursive sizer `f`. -/
def sumFieldsWith (f : DeclTy → Option Nat) : List (String × DeclTy) → Option Nat
  | [] => some 0
  | (_, fty) :: rest => do
      let a ← f fty
      let b ← sumFieldsWith f rest
      some (a + b)

/-- Compute max enum variant payload byte size using a provided recursive sizer `f`. -/
def maxEnumWith (f : DeclTy → Option Nat) : List (String × Option DeclTy) → Option Nat
  | [] => some 0
  | (_, none) :: rest => maxEnumWith f rest
  | (_, some pty) :: rest => do
      let a ← f pty
      let b ← maxEnumWith f rest
      some (max a b)

/-- Exact recursive byte size of any `DeclTy` (returns `none` on cyclic/deeply nested or
    unknown named types rather than silently truncating to 4 bytes). -/
def declTyByteSize : Nat → List TypeDecl → DeclTy → Option Nat
  | 0, _, _ => none
  | fuel + 1, types, ty =>
      match ty with
      | .i8 | .u8 | .bool => some 1
      | .i16 | .u16 | .fix16 => some 2
      | .i32 | .u32 => some 4
      | .i64 | .u64 => some 8
      | .hv4k => some 512
      | .vec3 inner =>
          (declTyByteSize fuel types inner).map (fun s => 3 * s)
      | .named nm =>
          match lookupTypeDeclAbi types nm with
          | none => none
          | some (.recordT fs) => sumFieldsWith (declTyByteSize fuel types) fs
          | some (.enumT vs) => (maxEnumWith (declTyByteSize fuel types) vs).map (fun m => 4 + m)

/-- Exact byte size of an enum's payload union (0 if all variants are unit). -/
def enumMaxPayloadBytes (fuel : Nat) (types : List TypeDecl)
    (vs : List (String × Option DeclTy)) : Option Nat :=
  maxEnumWith (declTyByteSize fuel types) vs

/-- Round `n` up to the next 64-byte SIMD/cache-line boundary. -/
def alignUp64Abi (n : Nat) : Nat :=
  ((n + 63) / 64) * 64

theorem alignUp64Abi_ge (n : Nat) : n ≤ alignUp64Abi n := by
  unfold alignUp64Abi; omega

theorem alignUp64Abi_mod64 (n : Nat) : alignUp64Abi n % 64 = 0 := by
  unfold alignUp64Abi; omega

/-- Round `n` up to the next Wasm page (65,536 bytes), minimum 1 page. -/
def alignUpPageAbi (n : Nat) : Nat :=
  let raw := ((n + 65535) / 65536) * 65536
  if raw == 0 then 65536 else raw

theorem alignUpPageAbi_ge (n : Nat) : n ≤ alignUpPageAbi n := by
  unfold alignUpPageAbi
  dsimp only
  split
  · rename_i h0
    have : ((n + 65535) / 65536) * 65536 = 0 := beq_iff_eq.mp h0
    omega
  · omega

/-- One contiguous 64-byte-aligned SoA leaf column in a specific `Segment`
    (`.state`, `.input`, or `.output`). -/
structure SoaColumn where
  colName : String
  seg : Segment
  elemTy : DeclTy
  elemBytes : Nat
  card : Nat
  off : Nat
  bytes : Nat
  deriving DecidableEq, Repr

/-- A leaf column specification prior to byte-offset allocation:
    `(colName, elemTy, elemBytes, elemMultiplier)` where `elemBytes = declScalarByteSize elemTy`
    and `card_total = domCard * elemMultiplier`. -/
structure LeafColSpec where
  colName : String
  elemTy : DeclTy
  elemBytes : Nat
  elemMult : Nat
  deriving DecidableEq, Repr

/-- Flatten record fields using a provided recursive flattener `f`. -/
def flattenFieldsWith (f : DeclTy → String → Option (List LeafColSpec)) (pfx : String) :
    List (String × DeclTy) → Option (List LeafColSpec)
  | [] => some []
  | (fname, fty) :: rest => do
      let c1 ← f fty (pfx ++ "." ++ fname)
      let c2 ← flattenFieldsWith f pfx rest
      some (c1 ++ c2)

/-- Recursively flatten any `DeclTy` into exact typed leaf SoA column specs.
    Returns `none` if fuel is exhausted or an unknown named type is referenced.
    Every emitted leaf satisfies `spec.elemBytes = declScalarByteSize spec.elemTy`! -/
def flattenDeclTyCols : Nat → List TypeDecl → DeclTy → String → Option (List LeafColSpec)
  | 0, _, _, _ => none
  | fuel + 1, types, ty, pfx =>
      match ty with
      | .i8 | .u8 | .bool | .i16 | .u16 | .fix16 | .i32 | .u32 | .i64 | .u64 | .hv4k =>
          some [{ colName := pfx, elemTy := ty, elemBytes := declScalarByteSize ty, elemMult := 1 }]
      | .vec3 inner => do
          let cx ← flattenDeclTyCols fuel types inner (pfx ++ ".x")
          let cy ← flattenDeclTyCols fuel types inner (pfx ++ ".y")
          let cz ← flattenDeclTyCols fuel types inner (pfx ++ ".z")
          some (cx ++ cy ++ cz)
      | .named nm =>
          match lookupTypeDeclAbi types nm with
          | none => none
          | some (.recordT fs) =>
              flattenFieldsWith (flattenDeclTyCols fuel types) pfx fs
          | some (.enumT vs) => do
              let maxP ← enumMaxPayloadBytes fuel types vs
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
      ∀ s ∈ specs, s.elemBytes = declScalarByteSize s.elemTy := by
  intro fuel
  induction fuel with
  | zero =>
      intro types ty pfx specs h
      simp [flattenDeclTyCols] at h
  | succ fuel ih =>
      intro types ty pfx specs h
      cases ty with
      | i8 | u8 | bool | i16 | u16 | fix16 | i32 | u32 | i64 | u64 | hv4k =>
          simp only [flattenDeclTyCols, Option.some.injEq] at h
          subst h
          intro s hs
          simp only [List.mem_singleton] at hs
          subst hs; rfl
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
                      subst h
                      intro s hs
                      rcases List.mem_append.mp hs with hxy | hzMem
                      · rcases List.mem_append.mp hxy with hxMem | hyMem
                        · exact ih types inner _ cx hx s hxMem
                        · exact ih types inner _ cy hy s hyMem
                      · exact ih types inner _ cz hz s hzMem
      | named nm =>
          simp only [flattenDeclTyCols] at h
          cases hlu : lookupTypeDeclAbi types nm with
          | none => simp [hlu] at h
          | some body =>
              rw [hlu] at h
              cases body with
              | recordT fs =>
                  have hgo : ∀ (fs' : List (String × DeclTy)) (out : List LeafColSpec),
                      flattenFieldsWith (flattenDeclTyCols fuel types) pfx fs' = some out →
                      ∀ s ∈ out, s.elemBytes = declScalarByteSize s.elemTy := by
                    intro fs'
                    induction fs' with
                    | nil =>
                        intro out ho
                        simp only [flattenFieldsWith, Option.some.injEq] at ho
                        subst ho; intro s hs; cases hs
                    | cons hd tl ihf =>
                        rcases hd with ⟨fname, fty⟩
                        intro out ho
                        simp only [flattenFieldsWith, Option.bind_eq_bind] at ho
                        cases h1 : flattenDeclTyCols fuel types fty (pfx ++ "." ++ fname) with
                        | none => simp [h1] at ho
                        | some c1 =>
                            rw [h1] at ho; dsimp only [Option.bind] at ho
                            cases h2 : flattenFieldsWith (flattenDeclTyCols fuel types) pfx tl with
                            | none => simp [h2] at ho
                            | some c2 =>
                                rw [h2] at ho
                                simp only [Option.bind, Option.some.injEq] at ho
                                subst ho
                                intro s hs
                                rcases List.mem_append.mp hs with h1m | h2m
                                · exact ih types fty _ c1 h1 s h1m
                                · exact ihf c2 h2 s h2m
                  exact hgo fs specs h
              | enumT vs =>
                  simp only [Option.bind_eq_bind] at h
                  cases hm : enumMaxPayloadBytes fuel types vs with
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

/-- Complete rich-type SoA ABI layout synthesized from a `.Wrela 2.0` `DeclProg`. -/
structure RichAbiMap where
  columns : List SoaColumn
  usedStateBytes : Nat
  usedInputBytes : Nat
  usedOutputBytes : Nat
  deriving DecidableEq, Repr, Inhabited

/-- Top-level helper flattening one entity's fields into `.state` SoA leaf column specs. -/
def collectEntityFieldsAbi (types : List TypeDecl) (entName : String) (c : Nat) :
    List (String × DeclTy) → Option (List (Segment × LeafColSpec × Nat))
  | [] => some []
  | (fnm, fty) :: tl => do
      let l1 ← flattenDeclTyCols 16 types fty ("entity." ++ entName ++ "." ++ fnm)
      let l2 ← collectEntityFieldsAbi types entName c tl
      some (l1.map (fun s => (.state, s, c)) ++ l2)

/-- Top-level helper collecting `(seg, leafSpec, domCard)` for one `WorldItem`. -/
def collectWorldItemAbi (types : List TypeDecl) (cardOf : String → Option Nat)
    (it : WorldItem) : Option (List (Segment × LeafColSpec × Nat)) :=
  match it with
  | .fieldDecl f => do
      let c ← cardOf f.indexSet
      let leaves ← flattenDeclTyCols 16 types f.ty ("field." ++ f.name)
      some (leaves.map (fun s => (.state, s, c)))
  | .entityDecl e => do
      let c ← cardOf e.indexSet
      collectEntityFieldsAbi types e.name c e.fields
  | .poolDecl pl =>
      if pl.maxCap == 0 then none
      else some [
        (.state, { colName := "pool." ++ pl.name ++ ".count", elemTy := .i32, elemBytes := 4, elemMult := 1 }, 1),
        (.state, { colName := "pool." ++ pl.name ++ ".active", elemTy := .i32, elemBytes := 4, elemMult := 1 }, pl.maxCap),
        (.state, { colName := "pool." ++ pl.name ++ ".data", elemTy := .i32, elemBytes := 4, elemMult := 1 }, pl.maxCap)
      ]
  | .channelDecl ch =>
      if ch.cap == 0 then none
      else
        let seg := match ch.dir with | .input => Segment.input | .output => Segment.output
        (flattenDeclTyCols 16 types ch.ty ("channel." ++ ch.name ++ ".ring")).map fun leaves =>
          (seg, { colName := "channel." ++ ch.name ++ ".head", elemTy := .i32, elemBytes := 4, elemMult := 1 }, 1) ::
          leaves.map (fun s => (seg, s, ch.cap))
  | .cortexDecl cx =>
      if cx.maxActive == 0 then none
      else some [(.state, { colName := "cortex." ++ cx.name ++ ".state", elemTy := .i32, elemBytes := 4, elemMult := 1 }, cx.maxActive)]
  | _ => some []

/-- Top-level helper collecting all world items in order. -/
def collectWorldItemsAbi (types : List TypeDecl) (cardOf : String → Option Nat) :
    List WorldItem → Option (List (Segment × LeafColSpec × Nat))
  | [] => some []
  | it :: rest => do
      let here ← collectWorldItemAbi types cardOf it
      let tail ← collectWorldItemsAbi types cardOf rest
      some (here ++ tail)

/-- Collect all `(seg, leafSpec, domCard)` entries strictly from `p`, returning `none` if any
    index domain is missing/invalid or any type fails recursive flattening.
    `@input` channels target `Segment.input`; `@output` channels target `Segment.output`;
    all persistent world items target `Segment.state`. -/
def collectDeclAbiLeafSpecs (p : DeclProg) : Option (List (Segment × LeafColSpec × Nat)) :=
  let types : List TypeDecl := p.items.filterMap (fun it =>
    match it with | .typeDecl d => some d | _ => none)
  let doms : List (String × Nat) := p.items.filterMap (fun it =>
    match it with
    | .indexDecl d =>
        match d.kind with
        | .fin n => if n == 0 then none else some (d.name, n)
        | .morton3d n => if n == 0 then none else some (d.name, n * n * n)
        | .neighbors _ _ => none
    | .poolDecl pl => if pl.maxCap == 0 then none else some (pl.name, pl.maxCap)
    | _ => none)
  collectWorldItemsAbi types (fun nm => (doms.find? (fun d => d.1 == nm)).map (·.2)) p.items

private theorem collectEntityFieldsAbi_exact (types : List TypeDecl) (entName : String) (c : Nat) :
    ∀ efs out, collectEntityFieldsAbi types entName c efs = some out →
      ∀ e ∈ out, e.2.1.elemBytes = declScalarByteSize e.2.1.elemTy := by
  intro efs
  induction efs with
  | nil => intro out ho; simp [collectEntityFieldsAbi] at ho; subst ho; intro _ he; cases he
  | cons ef tl ih =>
      rcases ef with ⟨fnm, fty⟩
      intro out ho
      simp only [collectEntityFieldsAbi, Option.bind_eq_bind] at ho
      cases h1 : flattenDeclTyCols 16 types fty ("entity." ++ entName ++ "." ++ fnm) with
      | none => simp [h1] at ho
      | some l1 =>
          rw [h1] at ho; dsimp only [Option.bind] at ho
          cases h2 : collectEntityFieldsAbi types entName c tl with
          | none => simp [h2] at ho
          | some l2 =>
              rw [h2] at ho; simp only [Option.bind, Option.some.injEq] at ho
              subst ho
              intro e he
              rcases List.mem_append.mp he with hm1 | hm2
              · rcases List.mem_map.mp hm1 with ⟨s, hs, rfl⟩
                exact flattenDeclTyCols_elemBytes_exact 16 types fty _ l1 h1 s hs
              · exact ih l2 h2 e hm2

private theorem collectWorldItemAbi_exact (types : List TypeDecl) (cardOf : String → Option Nat)
    (it : WorldItem) (out : List (Segment × LeafColSpec × Nat))
    (h : collectWorldItemAbi types cardOf it = some out) :
    ∀ e ∈ out, e.2.1.elemBytes = declScalarByteSize e.2.1.elemTy := by
  cases it with
  | fieldDecl f =>
      simp only [collectWorldItemAbi, Option.bind_eq_bind] at h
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
      simp only [collectWorldItemAbi, Option.bind_eq_bind] at h
      cases hc : cardOf ent.indexSet with
      | none => simp [hc] at h
      | some c =>
          rw [hc] at h; dsimp only [Option.bind] at h
          exact collectEntityFieldsAbi_exact types ent.name c ent.fields out h
  | poolDecl pl =>
      simp only [collectWorldItemAbi] at h
      split at h
      · simp at h
      · injection h with hh; subst hh; intro e he
        rcases List.mem_cons.mp he with rfl | he
        · rfl
        · rcases List.mem_cons.mp he with rfl | he
          · rfl
          · simp only [List.mem_singleton] at he; subst he; rfl
  | channelDecl ch =>
      simp only [collectWorldItemAbi] at h
      split at h
      · simp at h
      · cases hl : flattenDeclTyCols 16 types ch.ty ("channel." ++ ch.name ++ ".ring") with
        | none => simp [hl] at h
        | some ls =>
            rw [hl] at h; simp only [Option.map_some, Option.some.injEq] at h
            subst h; intro e he
            rcases List.mem_cons.mp he with rfl | hm
            · rfl
            · rcases List.mem_map.mp hm with ⟨s, hs, rfl⟩
              exact flattenDeclTyCols_elemBytes_exact 16 types ch.ty _ ls hl s hs
  | cortexDecl cx =>
      simp only [collectWorldItemAbi] at h
      split at h
      · simp at h
      · injection h with hh; subst hh; intro e he
        simp only [List.mem_singleton] at he; subst he; rfl
  | _ =>
      simp only [collectWorldItemAbi, Option.some.injEq] at h; subst h; intro _ he; cases he

private theorem collectWorldItemsAbi_exact (types : List TypeDecl) (cardOf : String → Option Nat) :
    ∀ items out, collectWorldItemsAbi types cardOf items = some out →
      ∀ e ∈ out, e.2.1.elemBytes = declScalarByteSize e.2.1.elemTy := by
  intro items
  induction items with
  | nil => intro out ho; simp [collectWorldItemsAbi] at ho; subst ho; intro _ he; cases he
  | cons it rest ih =>
      intro out ho
      simp only [collectWorldItemsAbi, Option.bind_eq_bind] at ho
      cases h1 : collectWorldItemAbi types cardOf it with
      | none => simp [h1] at ho
      | some l1 =>
          rw [h1] at ho; dsimp only [Option.bind] at ho
          cases h2 : collectWorldItemsAbi types cardOf rest with
          | none => simp [h2] at ho
          | some l2 =>
              rw [h2] at ho; simp only [Option.bind, Option.some.injEq] at ho
              subst ho; intro e he
              rcases List.mem_append.mp he with hm1 | hm2
              · exact collectWorldItemAbi_exact types cardOf it l1 h1 e hm1
              · exact ih l2 h2 e hm2

theorem collectDeclAbiLeafSpecs_elemBytes_exact (p : DeclProg)
    (specs : List (Segment × LeafColSpec × Nat))
    (h : collectDeclAbiLeafSpecs p = some specs) :
    ∀ e ∈ specs, e.2.1.elemBytes = declScalarByteSize e.2.1.elemTy :=
  collectWorldItemsAbi_exact _ _ p.items specs h

/-- Sequentially allocate all columns belonging to one segment `seg` starting at byte cursor `cur`. -/
def allocSegCols (seg : Segment) (specs : List (LeafColSpec × Nat)) (cur : Nat) :
    List SoaColumn × Nat :=
  match specs with
  | [] => ([], cur)
  | (sp, domCard) :: rest =>
      let off := alignUp64Abi cur
      let card := domCard * sp.elemMult
      let bytes := card * sp.elemBytes
      let col : SoaColumn :=
        { colName := sp.colName, seg := seg, elemTy := sp.elemTy,
          elemBytes := sp.elemBytes, card := card, off := off, bytes := bytes }
      let (cols, cur') := allocSegCols seg rest (off + bytes)
      (col :: cols, cur')

/-- Segment byte capacity of `L` for a given `Segment`. -/
def segBytesOfAbi (L : MemoryLayout) : Segment → Nat
  | .state => L.stateBytes
  | .input => L.inputBytes
  | .table => L.tableBytes
  | .output => L.outputBytes
  | .evalSeg => L.evalBytes
  | .scratch => L.scratchBytes

/-- Synthesize the full multi-word rich-type `RichAbiMap` and valid Wasm32 `MemoryLayout` for `p`
    (checking `checkDeclProg p = true`, rejecting unknown/zero domains, deep recursive types,
    and programs whose segment footprint exceeds the 4 GiB Wasm32 ceiling). -/
def buildRichAbi (p : DeclProg) : Option (RichAbiMap × MemoryLayout) := do
  if !checkDeclProg p then none
  let allSpecs ← collectDeclAbiLeafSpecs p
  let stSpecs := allSpecs.filterMap (fun e => if e.1 == .state then some e.2 else none)
  let inSpecs := allSpecs.filterMap (fun e => if e.1 == .input then some e.2 else none)
  let outSpecs := allSpecs.filterMap (fun e => if e.1 == .output then some e.2 else none)
  -- Offset `[0, 64)` in `Segment.state` reserves the canonical `tick : i32` header.
  let (stCols, stUsed) := allocSegCols .state stSpecs 64
  let (inCols, inUsed) := allocSegCols .input inSpecs 0
  let (outCols, outUsed) := allocSegCols .output outSpecs 0
  let stateBytes := alignUpPageAbi stUsed
  let inputBytes := alignUpPageAbi inUsed
  let outputBytes := alignUpPageAbi outUsed
  let L : MemoryLayout :=
    { stateBytes := stateBytes
      inputBytes := inputBytes
      tableBytes := 65536
      outputBytes := outputBytes
      evalBytes := 65536
      scratchBytes := stateBytes }
  if L.valid then
    some ({ columns := stCols ++ inCols ++ outCols,
            usedStateBytes := stUsed,
            usedInputBytes := inUsed,
            usedOutputBytes := outUsed }, L)
  else
    none

/-! ## 2. Proof of Alignment, Exact Typing, Pairwise Disjointness, and Containment -/

/-- Two SoA columns are memory-disjoint: either in distinct segments or byte-range disjoint. -/
def soaColsDisjoint (a b : SoaColumn) : Prop :=
  a.seg ≠ b.seg ∨ a.off + a.bytes ≤ b.off ∨ b.off + b.bytes ≤ a.off

private theorem allocSegCols_props (seg : Segment) (specs : List (LeafColSpec × Nat)) (cur : Nat)
    (helem : ∀ e ∈ specs, e.1.elemBytes = declScalarByteSize e.1.elemTy) :
    let r := allocSegCols seg specs cur
    cur ≤ r.2 ∧
    (∀ c ∈ r.1, c.seg = seg ∧ cur ≤ c.off ∧ c.off % 64 = 0 ∧
      c.off + c.bytes ≤ r.2 ∧ c.bytes = c.card * c.elemBytes ∧
      c.elemBytes = declScalarByteSize c.elemTy) ∧
    r.1.Pairwise soaColsDisjoint := by
  induction specs generalizing cur with
  | nil =>
      simp [allocSegCols]
  | cons hd tl ih =>
      rcases hd with ⟨sp, domCard⟩
      dsimp only [allocSegCols]
      have hge := alignUp64Abi_ge cur
      have hmod := alignUp64Abi_mod64 cur
      have hsp_eq := helem (sp, domCard) (List.mem_cons_self ..)
      have htl := ih (alignUp64Abi cur + domCard * sp.elemMult * sp.elemBytes)
        (fun e he => helem e (List.mem_cons_of_mem _ he))
      rcases htl with ⟨htl_le, htl_mem, htl_pw⟩
      refine ⟨by omega, ?_, ?_⟩
      · intro c hc
        rcases List.mem_cons.mp hc with rfl | hmem
        · exact ⟨rfl, hge, hmod, htl_le, rfl, hsp_eq⟩
        · obtain ⟨hseg, h1, h2, h3, h4, h5⟩ := htl_mem c hmem
          exact ⟨hseg, by omega, h2, h3, h4, h5⟩
      · refine List.Pairwise.cons ?_ htl_pw
        intro c hc
        obtain ⟨_, h1, _, _, _, _⟩ := htl_mem c hc
        exact Or.inr (Or.inl h1)

private theorem pairwise_append_disj {α : Type} {R : α → α → Prop} {l1 l2 : List α}
    (h1 : l1.Pairwise R) (h2 : l2.Pairwise R) (h12 : ∀ a ∈ l1, ∀ b ∈ l2, R a b) :
    (l1 ++ l2).Pairwise R := by
  induction l1 with
  | nil => simpa using h2
  | cons x xs ih =>
      rcases List.pairwise_cons.mp h1 with ⟨hx, hxs⟩
      refine List.pairwise_cons.mpr ⟨?_, ih hxs (fun a ha b hb => h12 a (List.mem_cons_of_mem _ ha) b hb)⟩
      intro y hy
      rcases List.mem_append.mp hy with hy1 | hy2
      · exact hx y hy1
      · exact h12 x (List.mem_cons_self ..) y hy2

/-- **Theorem 1 (`declAbi_slots_disjoint_and_inbounds`)**:
    Every synthesized multi-word SoA column in `buildRichAbi p = some (abi, L)` is 64-byte
    aligned, satisfies `c.elemBytes = declScalarByteSize c.elemTy`, is pairwise disjoint across
    all columns in all segments (`.state`, `.input`, `.output`), fits strictly inside
    `segBytesOfAbi L c.seg` (with all `.state` columns `>= 64`, never overlapping `[0, 4)` `tick`),
    and produces a valid `MemoryLayout` (`L.valid = true` and `L.scratchBytes = L.stateBytes`). -/
theorem declAbi_slots_disjoint_and_inbounds (p : DeclProg) (abi : RichAbiMap) (L : MemoryLayout)
    (h : buildRichAbi p = some (abi, L)) :
    L.valid = true ∧
    L.scratchBytes = L.stateBytes ∧
    abi.columns.Pairwise soaColsDisjoint ∧
    (∀ c ∈ abi.columns,
      (c.seg = .state → 64 ≤ c.off) ∧
      c.off % 64 = 0 ∧
      c.off + c.bytes ≤ segBytesOfAbi L c.seg ∧
      c.bytes = c.card * c.elemBytes ∧
      c.elemBytes = declScalarByteSize c.elemTy) := by
  unfold buildRichAbi at h
  simp only [Option.bind_eq_bind] at h
  split at h
  · simp at h
  · cases hall : collectDeclAbiLeafSpecs p with
    | none => simp [hall] at h
    | some allSpecs =>
        rw [hall] at h; dsimp only [Option.bind] at h
        split at h
        · rename_i hval
          injection h with hpair
          injection hpair with habi hL
          subst habi; subst hL
          have helem_all := collectDeclAbiLeafSpecs_elemBytes_exact p allSpecs hall
          have hfm : ∀ seg, ∀ e ∈ allSpecs.filterMap (fun x => if x.1 == seg then some x.2 else none),
              e.1.elemBytes = declScalarByteSize e.1.elemTy := by
            intro seg e he
            rcases List.mem_filterMap.mp he with ⟨x, hx, hfx⟩
            split at hfx
            · injection hfx with hfx; subst hfx
              exact helem_all x hx
            · simp at hfx
          have hpSt := allocSegCols_props .state _ 64 (hfm .state)
          have hpIn := allocSegCols_props .input _ 0 (hfm .input)
          have hpOut := allocSegCols_props .output _ 0 (hfm .output)
          rcases hpSt with ⟨_, hStMem, hStPw⟩
          rcases hpIn with ⟨_, hInMem, hInPw⟩
          rcases hpOut with ⟨_, hOutMem, hOutPw⟩
          have hStIn : (allocSegCols .state (allSpecs.filterMap fun e => if e.1 == .state then some e.2 else none) 64).1.Pairwise soaColsDisjoint →
              (allocSegCols .input (allSpecs.filterMap fun e => if e.1 == .input then some e.2 else none) 0).1.Pairwise soaColsDisjoint →
              ((allocSegCols .state (allSpecs.filterMap fun e => if e.1 == .state then some e.2 else none) 64).1 ++
               (allocSegCols .input (allSpecs.filterMap fun e => if e.1 == .input then some e.2 else none) 0).1).Pairwise soaColsDisjoint := by
            intro p1 p2
            apply pairwise_append_disj p1 p2
            intro a ha b hb
            have h1 := (hStMem a ha).1
            have h2 := (hInMem b hb).1
            exact Or.inl (by rw [h1, h2]; decide)
          have hAllPw :
              ((allocSegCols .state (allSpecs.filterMap fun e => if e.1 == .state then some e.2 else none) 64).1 ++
               (allocSegCols .input (allSpecs.filterMap fun e => if e.1 == .input then some e.2 else none) 0).1 ++
               (allocSegCols .output (allSpecs.filterMap fun e => if e.1 == .output then some e.2 else none) 0).1).Pairwise soaColsDisjoint := by
            apply pairwise_append_disj (hStIn hStPw hInPw) hOutPw
            intro a ha b hb
            have h2 := (hOutMem b hb).1
            rcases List.mem_append.mp ha with ha1 | ha2
            · have h1 := (hStMem a ha1).1
              exact Or.inl (by rw [h1, h2]; decide)
            · have h1 := (hInMem a ha2).1
              exact Or.inl (by rw [h1, h2]; decide)
          refine ⟨hval, rfl, hAllPw, ?_⟩
          intro c hc
          have hpgSt := alignUpPageAbi_ge (allocSegCols .state (allSpecs.filterMap fun e => if e.1 == .state then some e.2 else none) 64).2
          have hpgIn := alignUpPageAbi_ge (allocSegCols .input (allSpecs.filterMap fun e => if e.1 == .input then some e.2 else none) 0).2
          have hpgOut := alignUpPageAbi_ge (allocSegCols .output (allSpecs.filterMap fun e => if e.1 == .output then some e.2 else none) 0).2
          rcases List.mem_append.mp hc with h12 | h3
          · rcases List.mem_append.mp h12 with h1 | h2
            · obtain ⟨hseg, hoff, hmod, hle, hby, hel⟩ := hStMem c h1
              refine ⟨fun _ => hoff, hmod, ?_, hby, hel⟩
              rw [hseg]; dsimp only [segBytesOfAbi]; omega
            · obtain ⟨hseg, _, hmod, hle, hby, hel⟩ := hInMem c h2
              refine ⟨(fun hst => by rw [hseg] at hst; cases hst), hmod, ?_, hby, hel⟩
              rw [hseg]; dsimp only [segBytesOfAbi]; omega
          · obtain ⟨hseg, _, hmod, hle, hby, hel⟩ := hOutMem c h3
            refine ⟨(fun hst => by rw [hseg] at hst; cases hst), hmod, ?_, hby, hel⟩
            rw [hseg]; dsimp only [segBytesOfAbi]; omega
        · simp at h

/-! ## 3. Exact Multi-Word SoA Byte Read/Write & Lossless `RichDeclVal` Codec -/

/-- Exact byte-level slice read from `Segment.state`. -/
def readStateBytes (m : Mem) (off len : Nat) : List UInt8 :=
  ((byteList m.state).drop off).take len

/-- Exact byte-level slice write into `Segment.state`. -/
def writeStateBytes (m : Mem) (off : Nat) (bs : List UInt8) : Mem :=
  writeSegBytes m { seg := .state, off := off, len := bs.length, isMut := true } bs

theorem writeStateBytes_state_length (m : Mem) (off : Nat) (bs : List UInt8)
    (h : off + bs.length ≤ (byteList m.state).length) :
    (byteList (writeStateBytes m off bs).state).length = (byteList m.state).length := by
  simpa [writeStateBytes, getSeg] using
    writeSegBytes_length (m := m) (s := { seg := .state, off := off, len := bs.length, isMut := true }) (bs := bs) h

theorem readStateBytes_writeStateBytes_same (m : Mem) (off : Nat) (bs : List UInt8)
    (h : off + bs.length ≤ (byteList m.state).length) :
    readStateBytes (writeStateBytes m off bs) off bs.length = bs := by
  unfold readStateBytes writeStateBytes writeSegBytes
  simp only [getSeg, setSeg, byteList_ofBytesList]
  have htake : ((byteList m.state).take off).length = off := by
    rw [List.length_take]; omega
  apply List.ext_getElem
  · simp only [List.length_take, List.length_drop, List.length_append, htake]
    omega
  · intro i hi1 hi2
    simp only [List.getElem_take, List.getElem_drop]
    have hlt1 : off + i < ((byteList m.state).take off ++ bs).length := by
      simp [htake]; omega
    rw [List.getElem_append_left hlt1]
    have hge : ((byteList m.state).take off).length ≤ off + i := by omega
    rw [List.getElem_append_right hge]
    congr 1; omega

theorem readStateBytes_writeStateBytes_disj (m : Mem) (off1 off2 len2 : Nat) (bs1 : List UInt8)
    (h1 : off1 + bs1.length ≤ (byteList m.state).length)
    (_h2 : off2 + len2 ≤ (byteList m.state).length)
    (hdisj : off1 + bs1.length ≤ off2 ∨ off2 + len2 ≤ off1) :
    readStateBytes (writeStateBytes m off1 bs1) off2 len2 = readStateBytes m off2 len2 := by
  unfold readStateBytes writeStateBytes writeSegBytes
  simp only [getSeg, setSeg, byteList_ofBytesList]
  have htake : ((byteList m.state).take off1).length = off1 := by
    rw [List.length_take]; omega
  have hlen : ((byteList m.state).take off1 ++ bs1 ++ (byteList m.state).drop (off1 + bs1.length)).length =
      (byteList m.state).length := by
    simp [htake, List.length_drop]; omega
  apply List.ext_getElem
  · simp only [List.length_take, List.length_drop, hlen]
  · intro i hi1 hi2
    simp only [List.getElem_take, List.getElem_drop]
    rcases hdisj with hle | hge
    · have hge_pre : ((byteList m.state).take off1 ++ bs1).length ≤ off2 + i := by
        simp [htake]; omega
      rw [List.getElem_append_right hge_pre, List.getElem_drop]
      congr 1; simp [htake]; omega
    · have hi_lt : i < len2 := by
        simp only [List.length_take, List.length_drop, hlen] at hi1; omega
      have hlt_pre : off2 + i < ((byteList m.state).take off1 ++ bs1).length := by
        simp [htake]; omega
      have hlt_t : off2 + i < ((byteList m.state).take off1).length := by omega
      rw [List.getElem_append_left hlt_pre, List.getElem_append_left hlt_t, List.getElem_take]

/-- Little-endian encode of a `Nat` value into exactly `w` bytes. -/
def encodeLEBytes : Nat → Nat → List UInt8
  | 0, _ => []
  | w + 1, v => UInt8.ofNat (v % 256) :: encodeLEBytes w (v / 256)

/-- Little-endian decode of a byte list into a `Nat`. -/
def decodeLEBytes : List UInt8 → Nat
  | [] => 0
  | b :: rest => b.toNat + 256 * decodeLEBytes rest

theorem encodeLEBytes_length (w v : Nat) : (encodeLEBytes w v).length = w := by
  induction w generalizing v with
  | zero => rfl
  | succ w ih => simp [encodeLEBytes, ih]

theorem decodeLEBytes_encodeLEBytes (w v : Nat) :
    decodeLEBytes (encodeLEBytes w v) = v % (256 ^ w) := by
  induction w generalizing v with
  | zero => simp [encodeLEBytes, decodeLEBytes, Nat.mod_one]
  | succ w ih =>
      simp only [encodeLEBytes, decodeLEBytes, ih]
      have hb : (UInt8.ofNat (v % 256)).toNat = v % 256 := by
        have hlt : v % 256 < 256 := Nat.mod_lt _ (by decide)
        simp [Nat.mod_eq_of_lt hlt]
      rw [hb]
      have hpow : 256 ^ (w + 1) = 256 * 256 ^ w := by
        rw [Nat.pow_succ, Nat.mul_comm]
      rw [hpow, ← Nat.mod_mul_right_div_self]
      have hdm := Nat.div_add_mod (v % (256 * 256 ^ w)) 256
      have hmod1 : v % (256 * 256 ^ w) % 256 = v % 256 := Nat.mod_mul_right_mod v 256 (256 ^ w)
      omega

/-- Structured multi-word value for all `.Wrela 2.0` types:
    - `scalarV w v` (`u8`/`i8`/`u16`/`i16`/`fix16`/`u32`/`i32`/`u64`/`i64`, `w ∈ {1,2,4,8}` bytes)
    - `vec3V w x y z` (3 independent component lanes)
    - `recordV fields` (arbitrary list of `(byteWidth, value)` leaf fields)
    - `enumV tag payloadBytes` (4-byte `u32` discriminant tag + exact raw payload bytes)
    - `hv4kV words` (128 × `u32` = 512 bytes) -/
inductive RichDeclVal where
  | scalarV (width : Nat) (val : Nat)
  | vec3V (width : Nat) (x y z : Nat)
  | recordV (fields : List (Nat × Nat))
  | enumV (tag : Nat) (payload : List UInt8)
  | hv4kV (words : List UInt32)
  deriving DecidableEq, Repr

/-- Well-formedness predicate for a `RichDeclVal` (all fields fit their exact byte widths). -/
def RichDeclVal.WF : RichDeclVal → Prop
  | .scalarV w v => v < 256 ^ w
  | .vec3V w x y z => x < 256 ^ w ∧ y < 256 ^ w ∧ z < 256 ^ w
  | .recordV fs => ∀ p ∈ fs, p.2 < 256 ^ p.1
  | .enumV tag _ => tag < 256 ^ 4
  | .hv4kV ws => ws.length = 128

/-- Encode a 128-word `hv4k` hypervector into exactly 512 little-endian bytes. -/
def encodeHv4kBytes (ws : List UInt32) : List UInt8 :=
  ws.flatMap (fun w => encodeLEBytes 4 w.toNat)

/-- Decode 512 little-endian bytes back into 128 `UInt32` words. -/
def decodeHv4kBytes : Nat → List UInt8 → List UInt32
  | 0, _ => []
  | n + 1, bs => UInt32.ofNat (decodeLEBytes (bs.take 4)) :: decodeHv4kBytes n (bs.drop 4)

theorem encodeHv4kBytes_length (ws : List UInt32) :
    (encodeHv4kBytes ws).length = 4 * ws.length := by
  unfold encodeHv4kBytes
  induction ws with
  | nil => simp
  | cons w tl ih =>
      simp [List.flatMap_cons, List.length_append, encodeLEBytes_length, ih]
      omega

theorem decodeHv4kBytes_encodeHv4kBytes (ws : List UInt32) :
    decodeHv4kBytes ws.length (encodeHv4kBytes ws) = ws := by
  induction ws with
  | nil => rfl
  | cons w tl ih =>
      simp only [List.length_cons, encodeHv4kBytes, List.flatMap_cons, decodeHv4kBytes]
      have hlen : (encodeLEBytes 4 w.toNat).length = 4 := encodeLEBytes_length 4 w.toNat
      have htake : (encodeLEBytes 4 w.toNat ++ tl.flatMap (fun x => encodeLEBytes 4 x.toNat)).take 4 =
          encodeLEBytes 4 w.toNat := by
        rw [List.take_left' hlen]
      have hdrop : (encodeLEBytes 4 w.toNat ++ tl.flatMap (fun x => encodeLEBytes 4 x.toNat)).drop 4 =
          tl.flatMap (fun x => encodeLEBytes 4 x.toNat) := by
        rw [List.drop_left' hlen]
      rw [htake, hdrop, decodeLEBytes_encodeLEBytes]
      have hlt : w.toNat < 256 ^ 4 := by
        have h1 : w.toBitVec.toNat < 2 ^ 32 := w.toBitVec.isLt
        change w.toBitVec.toNat < 256 ^ 4
        omega
      rw [Nat.mod_eq_of_lt hlt, UInt32.ofNat_toNat]
      exact congrArg (w :: ·) ih

/-- Layout schema specifying exact byte widths for decoding a `RichDeclVal` from SoA bytes. -/
inductive RichValSchema where
  | scalarS (w : Nat)
  | vec3S (w : Nat)
  | recordS (ws : List Nat)
  | enumS (payloadBytes : Nat)
  | hv4kS
  deriving DecidableEq, Repr

def RichDeclVal.schema : RichDeclVal → RichValSchema
  | .scalarV w _ => .scalarS w
  | .vec3V w _ _ _ => .vec3S w
  | .recordV fs => .recordS (fs.map Prod.fst)
  | .enumV _ bs => .enumS bs.length
  | .hv4kV _ => .hv4kS

/-- Encode any `RichDeclVal` into its canonical packed multi-word byte vector. -/
def encodeRichVal : RichDeclVal → List UInt8
  | .scalarV w v => encodeLEBytes w v
  | .vec3V w x y z => encodeLEBytes w x ++ encodeLEBytes w y ++ encodeLEBytes w z
  | .recordV fs => fs.flatMap (fun p => encodeLEBytes p.1 p.2)
  | .enumV tag bs => encodeLEBytes 4 tag ++ bs
  | .hv4kV ws => encodeHv4kBytes ws

/-- Decode packed multi-word bytes back into a `RichDeclVal` guided by `RichValSchema`. -/
def decodeRichVal : RichValSchema → List UInt8 → RichDeclVal
  | .scalarS w, bs => .scalarV w (decodeLEBytes (bs.take w))
  | .vec3S w, bs =>
      .vec3V w
        (decodeLEBytes (bs.take w))
        (decodeLEBytes ((bs.drop w).take w))
        (decodeLEBytes ((bs.drop (2 * w)).take w))
  | .recordS ws, bs =>
      let rec go : List Nat → List UInt8 → List (Nat × Nat)
        | [], _ => []
        | w :: rest, cur => (w, decodeLEBytes (cur.take w)) :: go rest (cur.drop w)
      .recordV (go ws bs)
  | .enumS plen, bs =>
      .enumV (decodeLEBytes (bs.take 4)) ((bs.drop 4).take plen)
  | .hv4kS, bs =>
      .hv4kV (decodeHv4kBytes 128 bs)

private theorem decodeRecord_encodeRecord (fs : List (Nat × Nat))
    (hwf : ∀ p ∈ fs, p.2 < 256 ^ p.1) :
    decodeRichVal.go (fs.map Prod.fst) (fs.flatMap (fun p => encodeLEBytes p.1 p.2)) = fs := by
  induction fs with
  | nil => rfl
  | cons hd tl ih =>
      rcases hd with ⟨w, v⟩
      simp only [List.map_cons, List.flatMap_cons, decodeRichVal.go]
      have hlen : (encodeLEBytes w v).length = w := encodeLEBytes_length w v
      rw [List.take_left' hlen, List.drop_left' hlen, decodeLEBytes_encodeLEBytes]
      have hv : v < 256 ^ w := hwf (w, v) (List.mem_cons_self ..)
      rw [Nat.mod_eq_of_lt hv]
      exact congrArg ((w, v) :: ·) (ih (fun p hp => hwf p (List.mem_cons_of_mem _ hp)))

theorem decodeRichVal_encodeRichVal (v : RichDeclVal) (hwf : v.WF) :
    decodeRichVal v.schema (encodeRichVal v) = v := by
  cases v with
  | scalarV w n =>
      simp only [RichDeclVal.schema, encodeRichVal, decodeRichVal]
      have hlen := encodeLEBytes_length w n
      rw [List.take_of_length_le (by omega), decodeLEBytes_encodeLEBytes, Nat.mod_eq_of_lt hwf]
  | vec3V w x y z =>
      rcases hwf with ⟨hx, hy, hz⟩
      simp only [RichDeclVal.schema, encodeRichVal, decodeRichVal]
      have hlx := encodeLEBytes_length w x
      have hly := encodeLEBytes_length w y
      have hlz := encodeLEBytes_length w z
      rw [List.append_assoc, List.take_left' hlx, List.drop_left' hlx, List.take_left' hly]
      have h2w : 2 * w = w + w := by omega
      rw [h2w, ← List.drop_drop, List.drop_left' hlx, List.drop_left' hly,
          List.take_of_length_le (by omega),
          decodeLEBytes_encodeLEBytes, decodeLEBytes_encodeLEBytes, decodeLEBytes_encodeLEBytes,
          Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy, Nat.mod_eq_of_lt hz]
  | recordV fs =>
      simp only [RichDeclVal.schema, encodeRichVal, decodeRichVal]
      exact congrArg RichDeclVal.recordV (decodeRecord_encodeRecord fs hwf)
  | enumV tag bs =>
      simp only [RichDeclVal.schema, encodeRichVal, decodeRichVal]
      have hlt := encodeLEBytes_length 4 tag
      rw [List.take_left' hlt, List.drop_left' hlt, List.take_of_length_le (Nat.le_refl _),
          decodeLEBytes_encodeLEBytes, Nat.mod_eq_of_lt hwf]
  | hv4kV ws =>
      simp only [RichDeclVal.schema, encodeRichVal, decodeRichVal]
      have hwf' : ws.length = 128 := hwf
      rw [← hwf', decodeHv4kBytes_encodeHv4kBytes]

/-- **Theorem 2 (`declAbi_roundtrip_exact`)**:
    Writing and reading ANY well-formed structured `RichDeclVal` (`.scalarV`, `.vec3V`,
    `.recordV`, `.enumV`, or `.hv4kV`) through `Segment.state` at an in-bounds byte offset `off`
    is an exact lossless round-trip AND leaves any disjoint SoA column untouched. -/
theorem declAbi_roundtrip_exact (m : Mem) (off : Nat) (v : RichDeclVal) (hwf : v.WF)
    (hfit : off + (encodeRichVal v).length ≤ (byteList m.state).length) :
    decodeRichVal v.schema (readStateBytes (writeStateBytes m off (encodeRichVal v)) off (encodeRichVal v).length) = v ∧
    ∀ (off2 len2 : Nat), off2 + len2 ≤ (byteList m.state).length →
      (off + (encodeRichVal v).length ≤ off2 ∨ off2 + len2 ≤ off) →
      readStateBytes (writeStateBytes m off (encodeRichVal v)) off2 len2 = readStateBytes m off2 len2 := by
  refine ⟨?_, ?_⟩
  · rw [readStateBytes_writeStateBytes_same m off (encodeRichVal v) hfit]
    exact decodeRichVal_encodeRichVal v hwf
  · intro off2 len2 h2 hdisj
    exact readStateBytes_writeStateBytes_disj m off off2 len2 (encodeRichVal v) hfit h2 hdisj

/-- **Theorem 3 (`declAbi_vec3_roundtrip`)**:
    Writing a 3D `vec3<T>` (`x, y, z` of width `w` bytes) into 3 pairwise-disjoint SoA columns
    (`offX`, `offY`, `offZ`) and reading each lane back recovers the exact independent `(x, y, z)`
    triple without summing or collapsing coordinates! -/
theorem declAbi_vec3_roundtrip (m : Mem) (w offX offY offZ x y z : Nat)
    (hx : x < 256 ^ w) (hy : y < 256 ^ w) (hz : z < 256 ^ w)
    (hfitX : offX + w ≤ (byteList m.state).length)
    (hfitY : offY + w ≤ (byteList m.state).length)
    (hfitZ : offZ + w ≤ (byteList m.state).length)
    (hXY : offX + w ≤ offY ∨ offY + w ≤ offX)
    (hXZ : offX + w ≤ offZ ∨ offZ + w ≤ offX)
    (hYZ : offY + w ≤ offZ ∨ offZ + w ≤ offY) :
    let m1 := writeStateBytes m offX (encodeLEBytes w x)
    let m2 := writeStateBytes m1 offY (encodeLEBytes w y)
    let m3 := writeStateBytes m2 offZ (encodeLEBytes w z)
    decodeLEBytes (readStateBytes m3 offX w) = x ∧
    decodeLEBytes (readStateBytes m3 offY w) = y ∧
    decodeLEBytes (readStateBytes m3 offZ w) = z := by
  have hbx : (encodeLEBytes w x).length = w := encodeLEBytes_length w x
  have hby : (encodeLEBytes w y).length = w := encodeLEBytes_length w y
  have hbz : (encodeLEBytes w z).length = w := encodeLEBytes_length w z
  let m1 := writeStateBytes m offX (encodeLEBytes w x)
  have hlen1 : (byteList m1.state).length = (byteList m.state).length :=
    writeStateBytes_state_length m offX _ (by omega)
  let m2 := writeStateBytes m1 offY (encodeLEBytes w y)
  have hlen2 : (byteList m2.state).length = (byteList m.state).length := by
    rw [writeStateBytes_state_length m1 offY _ (by omega), hlen1]
  have hsym : ∀ a b, (a + w ≤ b ∨ b + w ≤ a) → (b + w ≤ a ∨ a + w ≤ b) := by
    intro a b h; exact h.symm
  dsimp only
  refine ⟨?_, ?_, ?_⟩
  · rw [readStateBytes_writeStateBytes_disj m2 offZ offX w (encodeLEBytes w z) (by omega) (by omega) (by rw [hbz]; exact hsym _ _ hXZ),
        readStateBytes_writeStateBytes_disj m1 offY offX w (encodeLEBytes w y) (by omega) (by omega) (by rw [hby]; exact hsym _ _ hXY)]
    have hr := readStateBytes_writeStateBytes_same m offX (encodeLEBytes w x) (by omega)
    rw [hbx] at hr
    rw [hr, decodeLEBytes_encodeLEBytes, Nat.mod_eq_of_lt hx]
  · rw [readStateBytes_writeStateBytes_disj m2 offZ offY w (encodeLEBytes w z) (by omega) (by omega) (by rw [hbz]; exact hsym _ _ hYZ)]
    have hr := readStateBytes_writeStateBytes_same m1 offY (encodeLEBytes w y) (by omega)
    rw [hby] at hr
    rw [hr, decodeLEBytes_encodeLEBytes, Nat.mod_eq_of_lt hy]
  · have hr := readStateBytes_writeStateBytes_same m2 offZ (encodeLEBytes w z) (by omega)
    rw [hbz] at hr
    rw [hr, decodeLEBytes_encodeLEBytes, Nat.mod_eq_of_lt hz]

/-- **Theorem 4 (`declAbi_record_soa_roundtrip`)**:
    Writing a multi-field `record` across its separate pairwise-disjoint SoA columns
    (`off1` of width `w1`, `off2` of width `w2`) in `Segment.state` and reading each column
    back recovers both field values losslessly without cross-column interference. -/
theorem declAbi_record_soa_roundtrip (m : Mem) (w1 w2 off1 off2 v1 v2 : Nat)
    (hv1 : v1 < 256 ^ w1) (hv2 : v2 < 256 ^ w2)
    (hfit1 : off1 + w1 ≤ (byteList m.state).length)
    (hfit2 : off2 + w2 ≤ (byteList m.state).length)
    (hdisj : off1 + w1 ≤ off2 ∨ off2 + w2 ≤ off1) :
    let m1 := writeStateBytes m off1 (encodeLEBytes w1 v1)
    let m2 := writeStateBytes m1 off2 (encodeLEBytes w2 v2)
    decodeLEBytes (readStateBytes m2 off1 w1) = v1 ∧
    decodeLEBytes (readStateBytes m2 off2 w2) = v2 := by
  have hb1 : (encodeLEBytes w1 v1).length = w1 := encodeLEBytes_length w1 v1
  have hb2 : (encodeLEBytes w2 v2).length = w2 := encodeLEBytes_length w2 v2
  let m1 := writeStateBytes m off1 (encodeLEBytes w1 v1)
  have hlen1 : (byteList m1.state).length = (byteList m.state).length :=
    writeStateBytes_state_length m off1 _ (by omega)
  dsimp only
  refine ⟨?_, ?_⟩
  · rw [readStateBytes_writeStateBytes_disj m1 off2 off1 w1 (encodeLEBytes w2 v2) (by omega) (by omega) (by rw [hb2]; exact hdisj.symm)]
    have hr := readStateBytes_writeStateBytes_same m off1 (encodeLEBytes w1 v1) (by omega)
    rw [hb1] at hr
    rw [hr, decodeLEBytes_encodeLEBytes, Nat.mod_eq_of_lt hv1]
  · have hr := readStateBytes_writeStateBytes_same m1 off2 (encodeLEBytes w2 v2) (by omega)
    rw [hb2] at hr
    rw [hr, decodeLEBytes_encodeLEBytes, Nat.mod_eq_of_lt hv2]

/-- **Theorem 5 (`declAbi_enum_soa_roundtrip`)**:
    Writing a tagged `enum` across its separate `.__tag` (`4`-byte `u32` column at `offTag`) and
    `.__payload` (`maxP`-byte compound payload column at `offPay`, never truncated to 4 bytes)
    recovers both `tag` and the full compound `payload` bytes losslessly! -/
theorem declAbi_enum_soa_roundtrip (m : Mem) (offTag offPay tag : Nat) (payload : List UInt8)
    (htag : tag < 256 ^ 4)
    (hfitTag : offTag + 4 ≤ (byteList m.state).length)
    (hfitPay : offPay + payload.length ≤ (byteList m.state).length)
    (hdisj : offTag + 4 ≤ offPay ∨ offPay + payload.length ≤ offTag) :
    let m1 := writeStateBytes m offTag (encodeLEBytes 4 tag)
    let m2 := writeStateBytes m1 offPay payload
    decodeLEBytes (readStateBytes m2 offTag 4) = tag ∧
    readStateBytes m2 offPay payload.length = payload := by
  have hbt : (encodeLEBytes 4 tag).length = 4 := encodeLEBytes_length 4 tag
  let m1 := writeStateBytes m offTag (encodeLEBytes 4 tag)
  have hlen1 : (byteList m1.state).length = (byteList m.state).length :=
    writeStateBytes_state_length m offTag _ (by omega)
  dsimp only
  refine ⟨?_, ?_⟩
  · rw [readStateBytes_writeStateBytes_disj m1 offPay offTag 4 payload (by omega) (by omega) hdisj.symm]
    have hr := readStateBytes_writeStateBytes_same m offTag (encodeLEBytes 4 tag) (by omega)
    rw [hbt] at hr
    rw [hr, decodeLEBytes_encodeLEBytes, Nat.mod_eq_of_lt htag]
  · exact readStateBytes_writeStateBytes_same m1 offPay payload (by omega)

/-- **Theorem 6 (`declAbi_hv4k_roundtrip`)**:
    Writing a 512-byte (128 × `u32`) `hv4k` hypervector into `Segment.state` and reading it back
    recovers all 128 `UInt32` words bit-for-bit! -/
theorem declAbi_hv4k_roundtrip (m : Mem) (off : Nat) (ws : List UInt32) (hlen : ws.length = 128)
    (hfit : off + 512 ≤ (byteList m.state).length) :
    decodeHv4kBytes 128 (readStateBytes (writeStateBytes m off (encodeHv4kBytes ws)) off 512) = ws := by
  have henc : (encodeHv4kBytes ws).length = 512 := by
    rw [encodeHv4kBytes_length, hlen]
  have hr := readStateBytes_writeStateBytes_same m off (encodeHv4kBytes ws) (by omega)
  rw [henc] at hr
  rw [hr, ← hlen, decodeHv4kBytes_encodeHv4kBytes]

/-- Exact lane-wise `hv4k` XOR-bind over 128 × `u32` hypervectors. -/
def hv4kXorBind (a b : List UInt32) : List UInt32 :=
  List.zipWith (· ^^^ ·) a b

/-- **Theorem 5 (`hv4k_xor_bind_self_inverse`)**:
    `hv4k` XOR-bind is an exact self-inverse involution `(a ⊕ b) ⊕ b = a` across all 128 words! -/
theorem hv4k_xor_bind_self_inverse (a b : List UInt32) (h : a.length = b.length) :
    hv4kXorBind (hv4kXorBind a b) b = a := by
  unfold hv4kXorBind
  induction a generalizing b with
  | nil => cases b <;> simp at h ⊢
  | cons x xs ih =>
      cases b with
      | nil => simp at h
      | cons y ys =>
          simp only [List.length_cons, Nat.succ.injEq] at h
          simp only [List.zipWith_cons_cons]
          have hxy : (x ^^^ y) ^^^ y = x := by
            apply UInt32.eq_of_toBitVec_eq
            change (x.toBitVec ^^^ y.toBitVec) ^^^ y.toBitVec = x.toBitVec
            rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]
          rw [hxy, ih ys h]

end WrelaSpec
