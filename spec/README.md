# WrelaSpec — Lean 4 trusted core for .Wrela

Standalone Lake package (no Mathlib/Batteries dependency; Lean core only),
pinned to `leanprover/lean4:v4.36.0` in `lean-toolchain`.

Build: `cd spec && lake build`
(The native `wrela-oracle` executable arrives in Phase 8.)

## Layout

| Module | Contents |
|---|---|
| `WrelaSpec/Types.lean` | `Ty` (i8…i64, fix16=Q8.8, q15, q12, bam16, v128, struct/enum/slice/void), `Val`, saturating/fixed-point arithmetic on `BitVec`, frozen C-style ABI (`sizeOf`/`alignOf`/`offsetOf`), little-endian scalar encode/decode |
| `WrelaSpec/Memory.lean` | 6 segments, 5 function kinds, 5×6 permission matrix, permission/bounds/aliasing-checked load/store, FNV-1a-64 `stateHash` |
The modules below marked *(planned)* are built in Phases 2–8 and do not
exist yet; only `Types` and `Memory` are present so far.

| `WrelaSpec/CoreAST.lean` *(planned)* | Desugared core IR (no optimization attributes) |
| `WrelaSpec/Eval.lean` *(planned)* | Fuel-bounded operational semantics, v128 lane ops, `CovMask` |
| `WrelaSpec/Comptime.lean` *(planned)* | Staged comptime elaboration (`comptimeFuel`, `elaborateComptime`) |
| `WrelaSpec/SurfaceAST.lean`, `Lex.lean`, `Parse.lean`, `Desugar.lean`, `Render.lean` *(planned)* | Surface grammar, maximal-munch lexer, Pratt parser, desugarer, hostile unparser + round-trip proofs |
| `WrelaSpec/Theorems.lean` *(planned)* | Determinism, segment non-interference, type/bounds safety |
| `WrelaSpec/Gen.lean` *(planned)* | Verified program generator (soundness/completeness) |
| `WrelaSpec/Contracts.lean` *(planned)* | `@reversible`/`@bounds_fn` laws, E8/Hamming/Morton/SDF kernel proofs |
| `WrelaSpec/WasmAudit.lean`, `Validate.lean` *(planned)* | Audited-Wasm decoder/semantics; `bv_decide` translation validation |
| `WrelaSpec/Cli.lean` *(planned)* | `wrela-oracle` native executable (`gen`/`eval`/`parse-check`/`verify`/`worker`) |

## TCB rules

Zero `sorry`; only Lean core axioms (`propext`, `Quot.sound`, `Classical.choice`)
— check with `#print axioms` on the theorems in `Types`/`Memory`.
No `Float`, no `native_decide`. Optimization attributes
(`@unroll`, `@bitslice`, `@fuse_ticks`, `@incremental`, `@slice`, `@morton`)
will be parsed as surface no-ops and never enter the core IR. Solver proofs will use
Lean's `bv_decide` (LRAT certificates checked in-kernel); no external SMT trust.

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
