# WrelaSpec — Lean 4 trusted core for .Wrela

Standalone Lake package (no Mathlib/Batteries dependency; Lean core only),
pinned to `leanprover/lean4:v4.36.0` in `lean-toolchain`.

Build: `cd spec && lake build`
(Builds the `WrelaSpec` library plus native `wrela-oracle` and `wrela-dst` executables.)

## Layout

| Module | Contents |
|---|---|
| `WrelaSpec/Types.lean` | `Ty` (i8…i64, fix16=Q8.8, q15, q12, bam16, v128, struct/enum/slice/void), `Val`, saturating/fixed-point arithmetic on `BitVec`, frozen C-style ABI (`sizeOf`/`alignOf`/`offsetOf`), little-endian scalar encode/decode |
| `WrelaSpec/Memory.lean` | 6 segments, 5 function kinds, 5×6 permission matrix, permission/bounds/aliasing-checked load/store, FNV-1a-64 `stateHash` |
| `WrelaSpec/CoreAST.lean` | Desugared core IR (no optimization attributes) |
| `WrelaSpec/Eval.lean` | Fuel-bounded operational semantics, v128 lane ops, `CovMask` |
| `WrelaSpec/Comptime.lean` | Staged comptime elaboration (`comptimeFuel`, `elaborateComptime`) |
| `WrelaSpec/SurfaceAST.lean`, `Lex.lean`, `Parse.lean`, `Desugar.lean`, `Render.lean` | Surface grammar, maximal-munch lexer, Pratt parser, desugarer, hostile unparser + round-trip proofs |
| `WrelaSpec/Theorems.lean` | Determinism, segment non-interference, type/bounds safety |
| `WrelaSpec/Gen.lean` | Verified program generator (soundness/completeness), edge-biased buffers, rejection oracle |
| `WrelaSpec/Contracts.lean` | `@reversible`/`@bounds_fn` laws, E8/Hamming/Morton/SDF kernel proofs |
| `WrelaSpec/WasmAudit.lean`, `WrelaSpec/Validate.lean` | Audited-Wasm decoder/semantics; kernel-checked translation validation of four kernels |
| `WrelaSpec/WasmEncode.lean` | Binary `.wasm` wire encoder (`encodeWasm`), determinism audit (`passesBinaryAudit`), structural validity (`wellFormedAudit`), and `decode_encode_audit` round-trip proof |
| `WrelaSpec/CompileDevCore.lean`, `CompileDevArith.lean`, `CompileDev.lean`, `CompileDevSteps.lean`, `CompileDevSound.lean` | Universal certified baseline `Dev` compiler (`CoreProg → AuditModule → ByteArray`), `compileDev_total`, and forward-simulation proofs (`compileDev_sound_mem`, `compileDev_sound`, `compileDev_sound_step_mem`, `compileDev_sound_step`) |
| `WrelaSpec/AntiVacuity.lean` | Phase 2 anti-vacuity proof suite & raw-byte end-to-end compilation theorems (`compile_end_to_end`, `compileSourceToWasm_valid_wire`, 9-program corpus totality/wire-format, fuel-independent determinism, Core feature inhabitation + surface-lock rejection, Wasm discrimination witnesses, raw-byte non-interference, and zero-hypothesis live Wasm execution witnesses) |
| `WrelaSpec/Audit.lean` | Phase 2 axiom audit module (`#print axioms` across all top-level theorems in `AntiVacuity`, `WasmEncode`, `CompileDev*`, `Theorems`, `Render`, `Gen`; checked by `spec/check-axioms.sh`) |
| `WrelaSpec/Dst.lean` | Phase 3 Lean 4 compiler DST orchestrator (`wrela-dst` executable): multi-core persistent `wrela-exec` workers, hostile valid/mutated source generation, differential Core-vs-Wasmtime verification, mandatory semantic + grammar `CovMask` gates, AST shrinking, and 25-mutant compiler sabotage suite |
| `WrelaSpec/Cli.lean` | `wrela-oracle` native executable (`gen`/`eval`/`parse-check`/`verify`/`worker`), hex codec with roundtrip proof |

Foundational Phases 1–8 and Certified Compiler Phases 1–3 are present.

## TCB rules

Zero `sorry`; only Lean core axioms (`propext`, `Quot.sound`, `Classical.choice`)
— check with `#print axioms` on key theorems in each module.
No `Float`, no `native_decide`. Manual optimization hints that do not affect
observable semantics (`@unroll`, `@slice`, `@bitslice`, `@incremental`,
`@fuse_ticks`) are rejected at parse time in `Parse.lean`; observable API/ABI
constructs (`@reversible`, `@bounds_fn`, `@comptime`, `@bake_lut4`, `@morton`)
are retained. Solver-style goals are discharged by kernel-checked
extensionality/order lemmas instead of `bv_decide`: in this toolchain nontrivial
`bv_decide` goals depend on generated `_native.bv_decide.ax_*` axioms, which
would break the axiom rule above (verified in Phase 6; see the Phase 6/7 notes).

## References (facts consulted; no code copied)

- E8 lattice: Γ₈ = {integer or half-integer coordinates with even sum};
  the D₈ coset description and the extended Hamming [8,4,4] codewords
  {00,0F,33,3C,55,5A,66,69,96,99,A5,AA,C3,CC,F0,FF} are from
  https://en.wikipedia.org/wiki/E8_lattice (Conway & Sloane,
  *Sphere Packings, Lattices and Groups*, 1998, Construction A).
- Extended Hamming [8,4,4] minimum distance 4 (SECDED): overall parity bit
  added to [7,4] Hamming — https://en.wikipedia.org/wiki/Hamming_code
- Morton/Z-order bit interleaving encode/decode:
  https://en.wikipedia.org/wiki/Z-order_curve (Morton 1966).
- Lean 4 `BitVec` and `bv_decide`: Lean core documentation/source shipped
  with the pinned toolchain (`Init/Data/BitVec`, `Lean/Elab/Tactic/BVDecide`).

## Frozen spec decisions (Phase 1)

`fix16` is 16-bit Q8.8, `q15` Q1.15, `q12` Q4.12, `bam16` 16-bit binary
angle. These are this spec's canonical choices; aligning any pre-existing
Rust compiler layouts to them is integration work for Phase 8.

Phase 4 notes:

- The store checker requires `ty.sizeOf ≤ slice.len` (not equality):
  desugared stores use full-segment windows, which are larger than the
  stored element type. Bounds safety is the offset+width check in the
  evaluator (`eval_bounds_preservation`), so the checker only requires
  that one element fits in the window.
- The hostile renderer's round-trip fragment (`fnRoundTripOk`,
  `coreStmtOk`, `surfStmtOk`, `exprOk`, `exprTyped`) excludes
  `catchBreak` (rendered as a `while`+`break` block, which desugars to
  a `whileStmt`, not back to `catchBreak`), non-canonical store
  windows (the desugarer always emits full-segment `&mut` windows),
  and call results other than `__call_void`. A concrete inhabitant is
  proved in `Render.lean` (`fnRoundTripOk_example`).
- Separator elision, comment/CRLF insertion, and rendering via the
  `render` printable string are covered by the join/render lemmas in
  `Render.lean` (`lex_renderTokensJoin`, `lex_render`).
- `surfStmtOfCore` renders every `seq` as a surface `block`; it never
  produces the `.decl` or `.forLoop` surface sugar forms. Those forms
  still parse and desugar (`forLoop` desugars to a `whileStmt`), but
  the renderer emits the desugared block form, so surface sugar is
  not preserved by a render/parse round trip.

Phase 4 deviations from the plan (formally re-scoped; the round-trip
theorems below quantify over exactly the fragment that is supported):

- Parentheses: binary-operator cores are always parenthesized, and
  the seed-parity redundant outer pair (`toksParen`) is the only
  optional-paren dropping implemented. Precedence-based dropping of
  binop-core parentheses is deferred; nested binops still produce
  multi-level redundant depth.
- Sugar alternation: the renderer does not alternate equivalent
  surface sugars (`for`/`while`, `decl`/assignment). It emits the
  canonical desugared forms; both sugars parse and desugar to the
  same core, so compiler front ends still see both shapes from
  generated surface programs, just not from the unparser.
- Round-trip fragment exclusions beyond the bullets above:
  `p.tableBytes = ofBytesList []` is required (the desugarer always
  emits empty table bytes, so baked-table programs cannot
  round-trip), and `offsetOfE`/`enumMk`/`structMk` expressions have
  no surface form (`surfOfCore = none`).
- Lexer numerals: a `0x`/`0b` prefix is recognized after any single
  leading digit, not only after `0` (so `1x34` lexes as 52). This is
  a frozen lexer convention; the renderer's elision predicate
  guards `x`/`b` after single-digit numerals accordingly.
- CovMask: `parseWithCov` computes the mask from the parsed AST
  (`surfCovMask`) rather than instrumenting productions as they are
  matched. It therefore reports productions present in the final
  AST, not productions that were parsed and discarded mid-parse.
- `render` is total: bodies outside the round-trip fragment render
  through an `invalid;` placeholder token stream rather than
  failing. All round-trip theorems quantify over `fnRoundTripOk`.
- Seeds are modeled as plain `Nat`, not a distinct `Seed` type.
- TCB size: the spec is ~23,100 lines, above the plan's
  1,500–3,000-line target. The excess is proof mass from the
  hostile-renderer round trip; accepted for these phases.

Phase 5 notes:

- The generator is a universal seed decoder (`decodeProg`) plus an
  explicit encoding (`encProg`) of every core program, with
  `decodeProg_encProg` proving the round trip. `genCoreProg` keeps
  the decoded candidate iff `checkProg` accepts it, else emits a
  fixed default program; `gen_sound` is the filter and
  `gen_complete` (`checkProg p = true → depthProg p ≤ n →
  ∃ seed, genCoreProg n seed = p`) is the encoding. Depth measures
  are sums, so fuel side conditions close by `omega`. This is a
  deliberate deviation from a typing-rule-directed generator
  monad: CoreAST's typing relation is the boolean `checkProg`
  itself (there is no separate inductive judgment), and the
  decoder+filter shape gives stronger support (every checked
  program) than a template generator.
- The comptime tier is `genComptimeCoreProg`: it splits the seed
  into a base-program seed and a wrapped-expression seed, wraps
  the generated pure expression in a `@comptime` function with a
  constant-bound `comptimeFor`, a `@bake_lut4`, and
  `size_of`/`offset_of` queries, kept iff the checker accepts
  (else the comptime probe program). `genComptime_sound` and
  `genComptime_content` (every output contains a comptime function
  with a `comptimeFor`) are proved, and `genComptime_tier_exhibits`
  exhibits a seed where the tier emits a wrapped candidate (not
  the fallback) containing `@bake_lut4` and both queries.
- `genBuffers` cycles an edge-biased pool (boundary bytes,
  fix16/q15/q12 fractional boundaries, and the 16 Hamming
  codewords); `genBuffers_edge_mem_all` proves every pool byte
  occurs at any seed in any buffer at least one pool cycle long,
  `edgePool_contains_boundaries` enumerates the claimed edge
  values, and `hamming_codewords_min_dist` proves pairwise
  distance ≥ 4 for the codewords.
- CovMask activation: `gen_covMask_activation` proves 21 of the 23
  grammar buckets through the renderer, and
  `gen_covMask_activation_surf` proves the remaining `decl` and
  `forLoop` buckets via surface witnesses whose desugarings are
  generated (`decl`/`forLoop` are unreachable through the renderer
  itself — see Phase 4 deviations). `gen_semantic_cov_activation`
  proves all 13 semantic buckets (saturation min/max per width,
  fix carry, loop 0/≥1/≥9, match, match-default, scratch) by
  evaluating generated witness programs; separate theorems cover
  the lane (`satAdd8`/`satAdd16`), q15/q12 carry, exhaustive-match,
  and `evalSeg`-write events.
- Known checker weakness (inherited from Phase 2): `checkProg`
  does not check call argument types against parameters, result
  variable types against callee returns, `unop` operand types,
  `laneE` operand types or indices, `structMk` field types, or
  `Ty.WF` of parameter/local/return types. Generator soundness is
  therefore `checkProg`-acceptance, not an independent judgment.
- `depthProg` is a size measure (sums of component depths, string
  lengths, slice offsets/lengths, and table-byte count), not pure
  AST depth; completeness is exact reachability of checked
  programs within that measure (no probability space; seeds are
  plain `Nat`).
- `genRenderableCoreProg` additionally filters for the
  round-trip fragment (`renderableBool`), so its outputs never hit
  the renderer's `invalid;` fallback; `genRenderable_complete`
  covers exactly the checked, renderable, empty-table programs.
- Single-byte mutations (`mutateByte`) that fail at the lex,
  parse, or desugar stage are mandatory oracle rejects
  (`mutateByte_rejects_of_*`).
- The rejection oracle is the pipeline `lex → parse → desugar →
  elaborateComptime`; failure at any stage is a mandatory reject
  (`oracle_rejects_of_*`, `oracle_rejects_sound`).

Phase 6 notes:

- Contracts: `Reversible` (xor involution, wrapping add/sub) and
  `BoundsFn` (clamp) are proved for concrete witnesses.
  `DiffBound`/`AdjointPair` are stated as predicates only
  (kept outside the core kernel subset, per plan).
- E8 snap (`snap` on scaled integer 8-vectors) rounds to the
  nearer coset with a cheapest ±2 parity fix;
  `snap_mem` proves the result is always a scaled E8 point and
  `snap_optimal` proves it minimizes squared distance over the
  whole lattice. `cosetMargin_eq_zero_iff` characterizes the
  cliff edge, and `snap2_mono` proves residual refinement never
  increases quantization error.
- Hamming/E8P: the 16 codewords are pairwise at distance ≥ 4
  (`hamming_codewords_min_dist`, in `Gen.lean`), each gives a
  scaled E8 point, and even-weight sign-mask decoding stays in
  the lattice (`e8pDecodeVec_mem`).
- SDF: `sdf_step_safe` proves sphere-tracing steps bounded by a
  conservative estimate never overshoot; the fix16/q15/bam16
  instances (`sdf_step_safe_fix16` etc.) step by the
  grid-truncated estimate (`truncToGrid`), derived via
  `sdf_step_safe_trunc`. The i16x8 snap is implemented in
  `BitVec 16` lane arithmetic (`snapBv16`: clear/set low bit
  rounding, ±2 lane adjustments, argmin over candidates).
  `snapBv16_mem_all` proves the reinterpreted result is a scaled
  E8 point for every i16 input (wrapping ±2 adjustments preserve
  coordinate parity and the sum mod 4); `snapBv16_spec` proves
  it equals the mathematical snap for inputs bounded by 32764
  (no wrapping), and `snapBv16_optimal_on_domain` derives
  optimality there from `snap_optimal`. At the i16 extremes the
  lane fix is not distance-optimal (the true nearest lattice
  point may lie outside i16), so optimality is stated only on
  the non-wrapping domain. `snapBv` remains as the Int
  reference model.
- Phase 7 (WasmAudit/Validate): `AuditInstr` has 127
  constructors (structured control, locals/immutable globals,
  fixed-memory load/store, full i32/i64 integer ops minus
  div/rem, and the confidently encoded v128 subset including
  saturating i8x16/i16x8 lane add/sub, i16x8 mul, i32x4
  add/sub/mul and i32x4 dot). `decodeAuditWasm` parses the
  binary module
  format (sections in spec order, LEB128, fuel-bounded) and
  rejects floats (valtypes and opcodes), div/rem,
  `memory.grow`, imports, mutable globals, start sections,
  tables/elements, multiple memories, and unbounded memarg
  alignments. `evalWasmCall` is a fuel-bounded pc machine
  over one fixed byte array (block jump targets recomputed per step);
  type errors trap dynamically rather than being statically
  rejected. `Validate` proves core/Wasm kernel equivalence
  with no `bv_decide`: reversible-xor (including a
  hand-assembled byte module with a decode theorem),
  signed clamp with the `@bounds_fn` range theorem,
  baked-table lookup with offset-exact `verifyTableBytesAt`
  equality and full-range (4096-byte) equivalence on both
  sides, the SDF truncated step (total equivalence: the
  Wasm kernel reproduces the core's saturating subtraction
  via i64 widening and select-based clamping), a
  structured-control kernel exercising
  `if`/`else`/`block`/`br`/`call`/`return` symbolically
  plus concrete loop and `br_table` execution tests, and
  an E8P sign-mask kernel over
  the Hamming codeword table (byte-level mask application
  proved against both semantics, with the Vec8 lattice
  membership tied in via `Contracts.e8pDecodeVec_mem`).
  Every kernel module has a hand-assembled byte encoding
  with a decode theorem. Deviations: the plan's 50–70
  figure describes wrelac's emitted subset, while the audit
  model is a 127-opcode superset (everything outside the
  table is rejected); passive data segments are dropped
  (no `memory.init` in the audit set); SIMD arithmetic
  beyond the listed subset is rejected at decode. The
  decoder is permissive in places (non-canonical LEB128
  accepted, no static stack typing, typed `select`'s type
  discarded) and the validated modules are hand-assembled
  byte encodings,since no compiler output exists in this
  repository (the Rust compiler is outside the Lean scope);
  the same decoder is the Phase 8 `verify` entry point for
  compiler-emitted modules.
- Phase 8 (CLI): `wrela-oracle` (Lake `lean_exe`) with
  `gen` (checker-sound `genCoreProg` programs, derived
  odd seeds with non-empty retry, `coreCode` = hex of a
  structural `serProg` serialization since `encProg`'s
  `pairN` recursion is infeasibly deep on decoded
  programs; depth capped at 10000, seeds < 10^18;
  rendered source parses back only inside the Phase 4
  round-trip fragment, and at most seeds the decoded
  program is trivial or the checker fallback — a Phase 5
  generator-distribution limitation), `eval` (full
  pipeline + FNV-1a `stateHash` from `Memory`,
  output segment, both coverage masks, optional
  `--fuel`), `parse-check` (the rejection oracle),
  `verify` (audit decode + offset-exact table segment
  check; exit 0 only on the proof-recognition path for
  the six `Validate` kernels — structural `CoreFn`
  equality modulo desugarer-added locals — while the
  32-case differential suite is testing only and exits
  nonzero; `sel` is currently unreachable by recognition
  from surface source because the desugarer drops call
  results to `__call_void`), and `worker` (line-based
  stdin protocol: `gen`/`eval`/`parse-check`/`verify`
  with hex arguments, `quit`/EOF exits). Exit codes:
  0 ok, 1 rejection/mismatch, 2 usage. The optional C
  FFI wrappers are not implemented (no profiling shows a
  pipe bottleneck; the worker mode addresses startup
  overhead). No Rust-side sabotage suite exists in this
  repository (the Rust compiler/host are outside the Lean
  scope); `spec/test-cli.sh` is the checked-in end-to-end
  CLI test (gen/parse-check/eval determinism, verify
  proof + sabotage paths, worker protocol).
- Phase 6 known limitations (round-3 review): (a) i16 snap
  optimality is stated only on the non-wrapping domain —
  over the full i16 range the nearest lattice point can lie
  outside i16, so full-domain in-range optimality is
  impossible as literally stated; full-domain lattice
  membership holds (`snapBv16_mem_all`). (b) `snap2` is a
  degenerate 2-stage model: since `snap` is already globally
  optimal the residual stage can only tie; the plan's
  coarse-table + fine-residual scheme is not modeled.
  (c) The E8P tables are `Int`-point lists, not a 2048-byte
  table; exclusive decoding is proved on even-weight masks
  over the codeword table. (d) SDF instances are pure-`Int`
  grid theorems with each format's ULP grid
  (`sdf_grids_are_ulps`); they are not connected to the
  `BitVec` fixed-point operations of `Types.lean`, and the
  model is 1-D.
- Morton: proved by bit extensionality (`getLsbD` generic fuel
  lemmas), not `bv_decide` — this toolchain's `bv_decide`
  introduces `_native.bv_decide.ax_*` axioms on nontrivial
  goals, which would break the TCB axiom rule. No `bv_decide`
  is used anywhere in the spec so far. Phase 7 followed the
  same avoidance route (see Phase 7 notes); the Phase 8
  `verify` subcommand must either do the same or explicitly
  re-scope that rule.
- E8P tables: `e8pTable` is the 16-entry Hamming codeword-point
  table (`e8pTable_mem`: every entry is a scaled E8 point) and
  `e8pSnapTable` is a concrete 256-entry list of snapped base
  points (`e8pSnapTable_mem`). Sign-mask decoding is proved for
  even-weight masks (`e8pDecodeVec_mem`, and on table entries
  via `e8pDecodePoint_mem_table`); odd masks genuinely leave
  the lattice for ±1 codeword points, so decoding is
  exclusively lattice-valued only on the even-weight submask
  set.

## Certified Dev compiler plan, Phase 1 (WasmEncode + CompileDev*)

- Surface syntax lock (`Parse.lean`, `Desugar.lean`, `Render.lean`):
  rejects manual tuning hints (`@unroll`, `@slice`, `@bitslice`,
  `@incremental`, `@fuse_ticks`) at parse time while retaining
  observable ABI attributes (`@comptime`, `@reversible`,
  `@bounds_fn`, `@bake_lut4`, `@morton`).
- `WasmEncode.lean`: canonical binary encoder (`encodeWasm`),
  linear-memory export `(export "memory" (memory 0))` emitted when
  `memPages > 0`, determinism / opcode-subset audit predicate
  (`passesBinaryAudit`), structural validity predicate
  (`wellFormedAudit`: reference validity, decoder size caps, strict
  ASCII/UTF-8 unique export names, `"memory"` reservation when
  `memPages > 0`, active data segments requiring memory 0 and
  staying within `memPages * 65536`, valid local/func/global/memory
  instruction indices, label-depth validity, and encoded section
  sizes below `2^32`), `wellFormedAudit_initialMem_some`, and
  `decode_encode_audit`.
- `CompileDevCore.lean`, `CompileDevArith.lean`, `CompileDev.lean`,
  `CompileDevSteps.lean`, `CompileDevSound.lean`:
  - `compileDev : CoreProg → AuditModule` and `compileDevBytes :
    CoreProg → ByteArray` lower the full post-comptime `CoreAST`:
    all scalar & fixed-point types (`i8`, `u8`, `i16`, `u16`, `i32`,
    `i64`, `fix16`, `q15`, `q12`, `bam16`) with exact saturating
    arithmetic (incl. 32×32-split saturating `i64` multiply) and
    software 64-iteration binary restoring Euclidean `div`/`rem`
    (zero Wasm `div`/`rem` opcodes), all 23 `v128` SIMD `laneE`
    operations, all 6 linear-memory segments (`state@0`,
    `input@1024`, `table@2048`, `output@6144`, `evalSeg@7168`,
    `scratch@7424`) with active data segment for baked `tableBytes`,
    and all structured control-flow & expression forms (`skip`,
    `seq`, `assign`, `store`, `ifStmt`, `whileStmt`, `breakStmt`,
    `matchStmt`, `callStmt`, `catchBreak`, `returnStmt`, `bakeLut`,
    `loadE`, `castE`, `enumMk`, `structMk`, `sizeOfE`, `alignOfE`,
    `offsetOfE`).
  - `compileDev_total`: for every `prog` with `progSize prog ≤ 1000`
    and `ExportNamesOk prog` (distinct non-`"memory"` ASCII-sanitized
    export names), `compileDev prog` satisfies `wellFormedAudit`,
    round-trips identically through `decodeAuditWasm`, and passes
    `passesBinaryAudit`.
  - `compileDev_sound_mem` / `compileDev_sound` (pure return-value
    soundness for `evalPure`: `compileDev_sound_mem` quantifies over
    arbitrary well-formed initial memory `mem` (`mem.WF`) via
    `evalWasmCallMem`, and `compileDev_sound` instantiates it on
    `withTable prog defaultMem` via `evalWasmCall`) and
    `compileDev_sound_step_mem` / `compileDev_sound_step` (step
    soundness for `evalStep`: `compileDev_sound_step_mem` quantifies
    over arbitrary `mem` (`mem.WF`) and proves exact return-value
    equality, byte-for-byte linear-memory equality `wasmMemOf m2`,
    and FNV-1a-64 `stateHash` equality
    `stateHashBytes (ofBytesList ((wasmMemOf m2).take 1024)) =
    stateHash m2`; `compileDev_sound_step` instantiates it on
    `withTable prog defaultMem`). Soundness is one-directional on
    defined (in-bounds, non-trapping) executions and is bounded by
    the explicit `progSize prog ≤ 1000` proof ceiling.
  - Non-vacuity witness (`runtimeProgOk_witness`,
    `runtimeWitness_helper_compiled`): `runtimeProgOk_witness` proves
    `RuntimeProgOk` for a multi-function program (`helper` + `step`)
    exercising loops, calls, `match`, `catchBreak`, `v128` SIMD,
    `fix16`, and `input`/`state`/`output` segments;
    `runtimeWitness_helper_compiled` instantiates
    `compileDev_sound_mem` on `helper` with non-zero `input` memory
    (`runtimeWitnessMem`) to prove concrete return-value agreement.

## Certified Dev compiler plan, Phase 2 (`AntiVacuity.lean` + `Audit.lean` + `check-axioms.sh`)

- `compileSourceToWasm : ByteArray → Option ByteArray`: full
  end-to-end raw-source certified `Dev` pipeline (`lex → parse →
  desugar → elaborateComptime → checkProg + progSize ≤ 1000 +
  ExportNamesOk → compileDevBytes`), with universal wire-format
  soundness proved by `compileSourceToWasm_valid_wire`.
- `compile_end_to_end`: end-to-end soundness theorem stated directly
  over raw source `ByteArray` inputs and raw linear-memory
  `ByteArray` outputs (`wasmStateBytes`, `wasmOutputBytes`,
  `stateHashBytes`), without custom equivalence predicates.
- `av_totality_and_wire_format`: zero-hypothesis 9-program corpus
  witness proving all 9 concrete `.Wrela` feature snippets compile
  end-to-end from raw source bytes to `passesBinaryAudit` +
  `wellFormedAudit` Wasm modules.
- `av_termination_and_determinism`: for any pair of successful
  `evalStep` runs at arbitrary fuels `fuel1, fuel2`, proves exact
  Core agreement (`m1 = m2`, `c1 = c2`, `v1 = v2`,
  `stateHash m1 = stateHash m2`) plus finite-fuel non-trapping Wasm
  execution agreement.
- `av_inhabitation_all_features` & `av_surface_lock_rejects_hints`:
  zero-hypothesis Core-evaluation inhabitation witnesses for `v128`
  saturation (`sadd8`/`splat8`/`extract8`), `fix16` Q8.8 multiply,
  `@morton` attribute acceptance, `@comptime`, `bake_lut4`, `match`,
  `while`, and Core `scratch` isolation (`witness_scratch_isolation`),
  plus parse-time rejection (`compileSourceToWasm = none`) of all 5
  banned manual tuning hints (`@unroll`, `@slice`, `@bitslice`,
  `@incremental`, `@fuse_ticks`).
- `av_discrimination_witnesses`: zero-hypothesis compiled-Wasm
  witness proving distinct raw inputs (`1` vs `2`) yield distinct
  return values (`14` vs `15`), distinct `wasmOutputBytes`, and
  distinct FNV-1a-64 `stateHashBytes` (using symbolic invertibility
  of the FNV-1a-64 prime mod `2^64`).
- `av_noninterference_raw` & `av_noninterference_observe_witness`:
  universal raw-byte non-interference proving `table`/`input`
  immutability for all functions and `state`/`stateHashBytes`
  preservation for all `@pure`/`@observe`/`@evalFn` functions in
  compiled Wasm linear memory, plus a zero-hypothesis Wasm witness
  for `@observe fn obs_out()`.
- `av_end_to_end_live_witness`: zero-hypothesis end-to-end witness
  compiling raw `.Wrela` source `srcLiveStep` and executing it in
  Wasm on `input[0] = 29` to produce return value `42`, non-zero
  `state[0] = output[0] = 42`, and a `stateHashBytes` strictly
  distinct from the zero-state hash.
- `WrelaSpec/Audit.lean` & `spec/check-axioms.sh`: CI axiom gate
  verifying zero forbidden TCB constructs across all
  `WrelaSpec/*.lean` files and that the 35 curated top-level theorems
  depend solely on `{propext, Quot.sound, Classical.choice}`.

## Certified Dev compiler plan, Phase 3 (Rust Wasmtime host + `wrela-exec` + Lean `Dst.lean`)

- Root Cargo workspace (`Cargo.toml`):
  - `crates/wrela-host`: deterministic Wasmtime 49.0.7 host library
    configured with `PoolingAllocationConfig` (default 4 pooled
    instances, `table_elements(0)`, synchronous `total_stacks(0)`),
    4 GiB virtual address reservation + 4 GiB virtual guard pages,
    SIMD128, NaN canonicalization, and deterministic fuel metering.
    Exposes zero-copy linear-memory handles matching
    `CompileDevCore.lean` (`state@0`, `input@1024`, `table@2048`,
    `output@6144`, `eval@7168`, `scratch@7424`), `StateSnapshot`
    microsecond snapshot/restore helpers, typed `ReturnVal`, and
    canonical FNV-1a-64 `fnv1a_64`.
  - `crates/wrela-exec`: persistent framed binary stdin/stdout
    worker binary on top of `wrela-host` validating all frame sizes
    before allocation, checking `input`/`table` immutability, and
    returning `(status, fuel_used, state_hash, eval_hash,
    scratch_hash, ret_type, return_bits, state_bytes, output_bytes)`,
    with single-entry compiled-module caching and explicit
    `0xFFFF_FFFF` shutdown sentinel for clean child-process reaping.
- `spec/WrelaSpec/Dst.lean` (`wrela-dst` executable in
  `spec/lakefile.lean`, zero `partial`/`unsafe`/`Float`/`sorry`):
  - Spawns persistent `wrela-exec` workers across CPU cores via
    `IO.asTask (prio := .dedicated)` and guarantees reaping via
    `withExecWorker`.
  - Drives both a constructive random well-typed `CoreProg`
    generator (`genRandomRenderableProg`) rendered through hostile
    `Render.render` (enforcing a distinct-program non-vacuity gate)
    and seed-parameterized edge/all-23-`v128`-SIMD/comptime/table
    templates, plus `mutateByte` invalid byte strings and banned-hint
    rejection checks.
  - Compiles valid sources with `compileDevBytes`, checks
    `passesBinaryAudit` + `decodeAuditWasm` + `wellFormedAudit`,
    runs Lean `evalStep` vs physical-silicon Wasmtime (`wrela-exec`),
    and asserts exact equality across all 6 segments (`state`,
    `output`, `evalSeg`, `scratch`, immutable `input`/`table`),
    FNV-1a-64 `stateHash`, and typed Wasm return value.
  - Enforces mandatory 13-bit semantic `CovMask` (`0x1fff`),
    23-bit grammar `surfCovMask` (`0x7fffff`), and random-generator
    non-vacuity gates; strict CLI argument validation (exit code 2
    on malformed args).
  - Includes failure-category-preserving greedy AST shrinking
    (`shrinkCounterexample`, self-tested via `selfTestShrink`
    verifying both strict shrinkage and continued failure
    reproduction) and a 25-mutant compiler sabotage suite
    (`sabotageMutants_count : sabotageMutants.length = 25`)
    requiring 100% (25/25) kill rate within a fixed seed budget.
