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

export WrelaCore (
  MemoryLayout MemoryLayout.totalBytes MemoryLayout.valid
  MemoryLayout.defaultMicro MemoryLayout.tierLDesktop
  Mem.WFLayout
  wasmPagesOf segSizeOf segBaseOf
  defaultMicro_valid tierLDesktop_valid
  segSizeOf_defaultMicro wasmPagesOf_defaultMicro
  segBaseOf_add_segSizeOf_le totalBytes_le_wasmPages
  wasmPagesOf_pos_of_valid wasmPagesOf_le_65536_of_valid
  segBaseOf_lt_2p32_of_valid tableBytes_le_of_valid maxAstNodes_le_of_valid
  segDisjoint_of_valid mem_WFLayout_defaultMicro_iff defaultMemLayout
)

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
