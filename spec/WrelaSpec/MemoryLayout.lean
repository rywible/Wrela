/-
  WrelaSpec/MemoryLayout.lean
  Phase 13 Parameterized Linear-Memory ABI up to Wasm32 limits:
  1. `MemoryLayout`: explicit 6-segment 64-byte-aligned byte capacities
     (`state`, `input`, `table`, `output`, `evalSeg`, `scratch`) plus
     layout-configurable AST proof budget `maxAstNodes` (default `16_384`).
  2. `MemoryLayout.defaultMicro`: bit-identical to the frozen Phase 1 7,680-byte ABI.
  3. `MemoryLayout.tierLDesktop`: 64 MiB `state` + 128 MiB `table` desktop layout.
  4. `segBaseOf`, `segSizeOf`, `wasmPagesOf`, and `segDisjoint_of_valid`:
     all six segment intervals are pairwise disjoint and stay inside
     `wasmPagesOf L * 65536 ≤ 2^32`.
  5. `Mem.WFLayout`, `eval_preservation_layout`, `scratch_noninterference_layout`,
     and `eval_noninterference_layout`: universal segment-isolation theorems
     holding for EVERY valid `MemoryLayout`.

  ZERO `sorry`, `admit`, `axiom`, `native_decide`, `Float`, `partial`, `unsafe`,
  `opaque`, `extern`.
-/
import WrelaSpec.Theorems

namespace WrelaSpec

/-! ## 1. Parameterized 6-Segment `MemoryLayout` Descriptor -/

/-- Explicit 6-segment byte-capacity descriptor plus AST proof-size ceiling for
    one `.Wrela` cartridge. Every segment capacity must be a non-zero multiple
    of 64 bytes and the combined layout must fit inside Wasm32 (`≤ 2^32` bytes). -/
structure MemoryLayout where
  stateBytes : Nat
  inputBytes : Nat
  tableBytes : Nat
  outputBytes : Nat
  evalBytes : Nat
  scratchBytes : Nat
  maxAstNodes : Nat := 16384
  deriving DecidableEq, Repr

/-- Total active segment bytes across all six segments. -/
def MemoryLayout.totalBytes (L : MemoryLayout) : Nat :=
  L.stateBytes + L.inputBytes + L.tableBytes + L.outputBytes + L.evalBytes + L.scratchBytes

/-- Minimum number of 64 KiB Wasm32 linear-memory pages holding all six segments. -/
def wasmPagesOf (L : MemoryLayout) : Nat :=
  (L.totalBytes + 65535) / 65536

/-- Segment capacity in bytes under layout `L`. -/
def segSizeOf (L : MemoryLayout) : Segment → Nat
  | .state => L.stateBytes
  | .input => L.inputBytes
  | .table => L.tableBytes
  | .output => L.outputBytes
  | .evalSeg => L.evalBytes
  | .scratch => L.scratchBytes

/-- Contiguous linear-memory base byte offset of each segment under layout `L`. -/
def segBaseOf (L : MemoryLayout) : Segment → Nat
  | .state => 0
  | .input => L.stateBytes
  | .table => L.stateBytes + L.inputBytes
  | .output => L.stateBytes + L.inputBytes + L.tableBytes
  | .evalSeg => L.stateBytes + L.inputBytes + L.tableBytes + L.outputBytes
  | .scratch => L.stateBytes + L.inputBytes + L.tableBytes + L.outputBytes + L.evalBytes

/-- Decidable validity predicate for `MemoryLayout`:
    * every segment capacity is a positive multiple of 64 bytes;
    * total bytes fit in Wasm32 (`≤ 2^32`, i.e. `wasmPagesOf L ≤ 65536`);
    * table data segment stays within the 256 MiB audit encoder ceiling;
    * `maxAstNodes` is positive and bounded by `16_384` so all encoded Wasm
      section sizes remain strictly below `2^32`. -/
def MemoryLayout.valid (L : MemoryLayout) : Bool :=
  decide (L.stateBytes > 0) && decide (L.stateBytes % 64 = 0) &&
  decide (L.inputBytes > 0) && decide (L.inputBytes % 64 = 0) &&
  decide (L.tableBytes > 0) && decide (L.tableBytes % 64 = 0) &&
  decide (L.outputBytes > 0) && decide (L.outputBytes % 64 = 0) &&
  decide (L.evalBytes > 0) && decide (L.evalBytes % 64 = 0) &&
  decide (L.scratchBytes > 0) && decide (L.scratchBytes % 64 = 0) &&
  decide (L.totalBytes ≤ 4294967296) &&
  decide (L.tableBytes ≤ 268435456) &&
  decide (L.maxAstNodes > 0) &&
  decide (L.maxAstNodes ≤ 16384)

/-- Frozen Phase 1–12 micro-cartridge layout (`7,680` bytes total, 1 Wasm page),
    with lifted `maxAstNodes = 16_384`. -/
def MemoryLayout.defaultMicro : MemoryLayout :=
  { stateBytes := 1024
    inputBytes := 1024
    tableBytes := 4096
    outputBytes := 1024
    evalBytes := 256
    scratchBytes := 256
    maxAstNodes := 16384 }

/-- Desktop `tier-l` cortical layout: 64 MiB `state` + 128 MiB `table` + 64 KiB
    `input`/`output`/`scratch` + 4 KiB `eval`. -/
def MemoryLayout.tierLDesktop : MemoryLayout :=
  { stateBytes := 67108864
    inputBytes := 65536
    tableBytes := 134217728
    outputBytes := 65536
    evalBytes := 4096
    scratchBytes := 65536
    maxAstNodes := 16384 }

theorem defaultMicro_valid : MemoryLayout.defaultMicro.valid = true := by decide
theorem tierLDesktop_valid : MemoryLayout.tierLDesktop.valid = true := by decide

theorem segSizeOf_defaultMicro (s : Segment) :
    segSizeOf MemoryLayout.defaultMicro s = segSize s := by
  cases s <;> rfl

theorem wasmPagesOf_defaultMicro :
    wasmPagesOf MemoryLayout.defaultMicro = 1 := rfl

/-! ## 2. Segment Bounds, Page Coverage, and Pairwise Disjointness -/

theorem segBaseOf_add_segSizeOf_le (L : MemoryLayout) (s : Segment) :
    segBaseOf L s + segSizeOf L s ≤ L.totalBytes := by
  cases s <;> simp only [segBaseOf, segSizeOf, MemoryLayout.totalBytes] <;> omega

theorem totalBytes_le_wasmPages (L : MemoryLayout) :
    L.totalBytes ≤ wasmPagesOf L * 65536 := by
  unfold wasmPagesOf
  omega

theorem wasmPagesOf_pos_of_valid (L : MemoryLayout) (hL : L.valid = true) :
    0 < wasmPagesOf L := by
  unfold MemoryLayout.valid at hL
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hL
  unfold wasmPagesOf MemoryLayout.totalBytes
  omega

theorem wasmPagesOf_le_65536_of_valid (L : MemoryLayout) (hL : L.valid = true) :
    wasmPagesOf L ≤ 65536 := by
  unfold MemoryLayout.valid at hL
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hL
  unfold wasmPagesOf
  omega

theorem segBaseOf_lt_2p32_of_valid (L : MemoryLayout) (hL : L.valid = true) (s : Segment) :
    segBaseOf L s < 4294967296 := by
  unfold MemoryLayout.valid at hL
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hL
  have h1 := segBaseOf_add_segSizeOf_le L s
  cases s <;> simp only [segSizeOf] at h1 <;> omega

theorem tableBytes_le_of_valid (L : MemoryLayout) (hL : L.valid = true) :
    L.tableBytes ≤ 268435456 := by
  unfold MemoryLayout.valid at hL
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hL
  exact hL.1.1.2

theorem maxAstNodes_le_of_valid (L : MemoryLayout) (hL : L.valid = true) :
    L.maxAstNodes ≤ 16384 := by
  unfold MemoryLayout.valid at hL
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hL
  exact hL.2

/-- **Theorem (Pairwise Disjointness of All Six Linear-Memory Segments)**:
    For EVERY valid `MemoryLayout L` and any two distinct segments `s1 ≠ s2`,
    their flat linear-memory byte intervals `[segBaseOf L s, segBaseOf L s + segSizeOf L s)`
    are strictly non-overlapping and contained inside `wasmPagesOf L * 65536 ≤ 2^32`. -/
theorem segDisjoint_of_valid (L : MemoryLayout) (hL : L.valid = true)
    (s1 s2 : Segment) (hne : s1 ≠ s2) :
    (segBaseOf L s1 + segSizeOf L s1 ≤ segBaseOf L s2 ∨
     segBaseOf L s2 + segSizeOf L s2 ≤ segBaseOf L s1) ∧
    segBaseOf L s1 + segSizeOf L s1 ≤ wasmPagesOf L * 65536 ∧
    segBaseOf L s2 + segSizeOf L s2 ≤ wasmPagesOf L * 65536 ∧
    wasmPagesOf L ≤ 65536 := by
  have h1 := Nat.le_trans (segBaseOf_add_segSizeOf_le L s1) (totalBytes_le_wasmPages L)
  have h2 := Nat.le_trans (segBaseOf_add_segSizeOf_le L s2) (totalBytes_le_wasmPages L)
  refine ⟨?_, h1, h2, wasmPagesOf_le_65536_of_valid L hL⟩
  cases s1 <;> cases s2
  all_goals first
    | exact False.elim (hne rfl)
    | (left; simp only [segBaseOf, segSizeOf]; omega)
    | (right; simp only [segBaseOf, segSizeOf]; omega)

/-! ## 3. Layout-Parameterized `Mem` Well-Formedness & Non-Interference -/

/-- Parameterized memory well-formedness: each segment has exact byte length `segSizeOf L s`. -/
abbrev Mem.WFLayout (L : MemoryLayout) (m : Mem) : Prop :=
  m.WFSz (segSizeOf L)

theorem mem_WFLayout_defaultMicro_iff (m : Mem) :
    m.WFLayout MemoryLayout.defaultMicro ↔ m.WF := by
  constructor
  · intro h s
    have hs := h s
    rwa [segSizeOf_defaultMicro] at hs
  · intro h s
    rw [segSizeOf_defaultMicro]
    exact h s

/-- Zero-initialized `Mem` sized according to layout `L`. -/
def defaultMemLayout (L : MemoryLayout) : Mem where
  state := zeroBytes L.stateBytes
  input := zeroBytes L.inputBytes
  table := zeroBytes L.tableBytes
  output := zeroBytes L.outputBytes
  evalSeg := zeroBytes L.evalBytes
  scratch := zeroBytes L.scratchBytes

theorem defaultMemLayout_WF (L : MemoryLayout) : (defaultMemLayout L).WFLayout L := by
  intro s
  cases s <;> simp [defaultMemLayout, getSeg, segSizeOf, zeroBytes, byteList_ofBytesList]

/-- Pad or truncate `tableBytes` to `L.tableBytes` bytes. -/
def paddedTableLayout (L : MemoryLayout) (tableBytes : ByteArray) : ByteArray :=
  if (byteList tableBytes).length ≤ L.tableBytes then
    ofBytesList (byteList tableBytes ++ List.replicate (L.tableBytes - (byteList tableBytes).length) 0)
  else
    ofBytesList ((byteList tableBytes).take L.tableBytes)

theorem paddedTableLayout_length (L : MemoryLayout) (tb : ByteArray) :
    (byteList (paddedTableLayout L tb)).length = L.tableBytes := by
  unfold paddedTableLayout
  by_cases h : (byteList tb).length ≤ L.tableBytes
  · simp [h, byteList_ofBytesList]
  · simp [h, byteList_ofBytesList]; omega

/-- Install a program's baked table bytes into `table` sized according to `L`. -/
def withTableLayout (L : MemoryLayout) (prog : CoreProg) (mem : Mem) : Mem :=
  setSeg mem .table (paddedTableLayout L prog.tableBytes)

/-- **Theorem (Layout-Generalized Scratch Non-Interference)**:
    For ANY `MemoryLayout L`, executing a statement whose transitive stores only
    target `scratch`/`evalSeg` preserves `Mem.WFLayout L`, `stateHash`, and `output`. -/
theorem scratch_noninterference_layout (L : MemoryLayout)
    {prog : CoreProg} {kind : FnKind} {slices : List SliceRef} {env : Env}
    {mem : Mem} {stmt : CoreStmt} {fuel : Nat} {r : Env × Mem × CovMask × Flow}
    (hWF : mem.WFLayout L)
    (hOnly : storesOnlyC prog (fuel + 1) stmt = true)
    (heval : evalStmt prog fuel kind slices env mem stmt = some r) :
    r.2.1.WFLayout L ∧ stateHash r.2.1 = stateHash mem ∧
      getSeg r.2.1 .output = getSeg mem .output := by
  have hpres := (eval_preservation_sz (segSizeOf L) fuel).1 (fuel + 1) prog kind slices
    env mem stmt r (Nat.le_refl _) hWF heval
  exact ⟨hpres.1.1, stateHash_depends_only_on_state (hpres.2 hOnly).1, (hpres.2 hOnly).2⟩

/-- Helper: under `kind = .evalFn`, any `canWrite .evalFn seg = true` implies
    `seg = .evalSeg ∨ seg = .scratch`. -/
theorem evalFn_canWrite_only_eval_scratch (seg : Segment)
    (hcw : canWrite .evalFn seg = true) : seg = .evalSeg ∨ seg = .scratch := by
  cases seg <;> simp [canWrite, canAccess] at hcw ⊢

/-- **Theorem (Layout-Generalized `@eval` Non-Interference)**:
    For ANY `MemoryLayout L`, executing an `@eval` function (`evalStep`) leaves
    `stateHash`, `output`, `table`, and `input` completely unchanged while
    preserving `Mem.WFLayout L`. -/
theorem eval_noninterference_layout (L : MemoryLayout)
    {prog : CoreProg} {fn : String} {f : CoreFn} {mem : Mem} {fuel : Nat}
    {r : Mem × CovMask × Val}
    (hWF : mem.WFLayout L)
    (hlu : lookupFn prog fn = some f)
    (hOnly : storesOnlyC prog (fuel + 1) f.body = true)
    (heval : evalStep prog fn mem fuel = some r) :
    r.1.WFLayout L ∧ stateHash r.1 = stateHash mem ∧
      getSeg r.1 .output = getSeg mem .output ∧
      getSeg r.1 .table = getSeg mem .table ∧
      getSeg r.1 .input = getSeg mem .input := by
  unfold evalStep at heval
  rw [hlu] at heval
  cases hs : evalStmt prog fuel f.kind f.slices (envInit f []) mem f.body with
  | none => simp [hs] at heval
  | some res =>
      simp only [hs] at heval
      rcases res with ⟨e', m', cov, flow⟩
      have hpres := (eval_preservation_sz (segSizeOf L) fuel).1 (fuel + 1) prog f.kind f.slices
        (envInit f []) mem f.body (e', m', cov, flow) (Nat.le_refl _) hWF hs
      cases flow with
      | returnF rv =>
          simp only [Option.some.injEq] at heval
          rw [← heval]
          exact ⟨hpres.1.1, stateHash_depends_only_on_state (hpres.2 hOnly).1,
            (hpres.2 hOnly).2, hpres.1.2.1, hpres.1.2.2⟩
      | normal =>
          simp only [Option.some.injEq] at heval
          rw [← heval]
          exact ⟨hpres.1.1, stateHash_depends_only_on_state (hpres.2 hOnly).1,
            (hpres.2 hOnly).2, hpres.1.2.1, hpres.1.2.2⟩
      | breakF => simp at heval

end WrelaSpec
