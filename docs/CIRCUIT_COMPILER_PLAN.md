# Wrela Pure-Circuit, Comptime Reflection & Reversible Compiler Plan

## 1. Scope and Integrity Rules

This document specifies the next architectural roadmap for the Stage 0 Rust compiler in [`crates/wrelac/src/`](../crates/wrelac/src/) and the quantizer in [`crates/wrela-train/src/quant.rs`](../crates/wrela-train/src/quant.rs).

It builds directly on the existing Region-SSA IR (`ir.rs`), interval analyzer (`ir.rs`), `egg` e-graph optimizer (`egraph.rs`), `par_for` SPMD vectorizer (`ir_opt.rs`), forward-mode `@diff` (`diff.rs`), Janus `@reversible` checker (`reversible.rs`), `state soa` layouts (`layout.rs`), and dual-tier `Wrela-Micro` synthesis ISA (`micro.rs`).

Every phase strictly obeys [`AGENTS.md`](../AGENTS.md):
1. **Hard hermeticism:** Every compiled `.wasm` binary must pass `audit.rs` with **0 floats, 0 divisions/remainders, 0 imports, 0 `memory.grow`, 0 mutable globals, and 0 `call_indirect`**.
2. **Bit-exact parity:** Verify `0 LSB` parity across `ir::Interpreter`, `-O0` WebAssembly, and `-O2` WebAssembly after every phase (`cargo test --workspace` + differential fuzzing + `wrelac verify`).
3. **Mandatory baselines:** Benchmark every quantizer (`E8S`, `E8P`) and SIMD lowering (`i8x16.swizzle` LUT4 vs. `i32x4.dot_i16x8_s`, `i16x8` narrowing) head-to-head against a matched **FP32 baseline** (and `Ternary` / scalar baselines) on identical seeds.
4. **Honest reporting:** Report ties and losses verbatim; keep only lowerings that win on real Wrela workloads.
5. **Plain CS/ML terminology & clean boundaries:** Use standard compiler, hardware-circuit, and ML terms (no invented category-theory/physics branding for ordinary ops), and keep `crates/wrelac` free of runtime and ML dependencies.

---

## 2. Verified Mathematical & Compiler Specification

### 2.1 Pure Circuit IR & Orthogonal Capability Properties

A **pure circuit** in Wrela is either:
- a **combinational DAG** of fixed-width deterministic integer/bit operations (predicated via `IrOp::Select`, statically unrolled, no state writes), or
- a **bounded synchronous sequential circuit** (`S_{t+1} = F(S_t, input_t)`) operating over fixed static linear-memory segments (`state`, `input`, `table`, `output`, `scratch`) with a statically bounded worst-case execution time (`compute_wcet`).

Rather than forcing functions into a false total chain (`LinearE8 ⊂ Tropical ⊂ Lut4 ⊂ Circuit` is invalid because `Linear` uses ring subtraction/`fwht8` outside `Tropical`, and `Tropical` uses 32-bit `min`/`max` outside 4-bit `Lut4`), algebraic restrictions are modeled as **orthogonal, opt-in capability properties** verified on `IrFn`:

| Property | Allowed Ops / Structure | What It Unlocks |
| :--- | :--- | :--- |
| `@comb` | Acyclic, branchless (`Select`), no `state` writes | Constant-time WCET, trivial bit-bounds, SIMD/LUT lowering |
| `@linear` | `+`, `-`, `*const`, `fwht8`, constant shifts (no `min`/`max`/data branches) | Exact linear/Hadamard fusion, linear adjoints |
| `@tropical` | `min`, `max`, `abs`, `clamp`, `+` (non-overflowing), compare | Tropical `egg` rewrites (`min(a+c, b+c) -> min(a,b)+c`) |
| `@lut4` | Pure sub-DAG with $\le 4$ unknown input bits and 8-bit output | Single-cycle `i8x16.swizzle` table lookup |
| `@reversible` | Strictly 0-garbage bijective state updates (`reversible.rs`) | Exact `inv_<fn>` with 0 history bits |
| `@reversible_step` | Total reversibility on `(S, H)` via Feistel + minimal bit-stack `H` | Exact `inv_step` for arbitrary 3D worlds (incl. drag & bounces) |

**Memory semantics (plain CS lowering):**
- Constant-index array accesses lower to direct scalar/SSA wires.
- Pure read-only table lookups with $N \le 16$ and width $\le 8$ bits lower to `i8x16.swizzle`.
- All larger dynamic reads/writes lower directly to linear-memory `load` and `store` ports. (Under reverse-mode AD, the adjoint of gather `y = M[i]` is scatter-add `dM[i] += dy` with `dy/di = 0`.)

---

### 2.2 Sound Bit-Level Abstract Domain (`Tnum` + Interval Product Domain)

Each SSA value in `ir.rs` carries a product abstract state `(tnum, interval)`:
- **`Tnum` (`value: u64, mask: u64`)** with invariant `(value & mask) == 0`: a `0` bit in `mask` means the corresponding bit in `value` is statically known; a `1` bit means unknown.
- **Exact Linux eBPF transfer equations (Vishwanathan et al. 2022):**

```rust
// Exact sound tnum_add (Vishwanathan et al. 2022)
pub fn tnum_add(a: Tnum, b: Tnum) -> Tnum {
    let sm = a.mask.wrapping_add(b.mask);
    let sv = a.value.wrapping_add(b.value);
    let sigma = sm.wrapping_add(sv);
    let chi = sigma ^ sv;
    let mu = chi | a.mask | b.mask;
    Tnum { value: sv & !mu, mask: mu }
}

// Exact sound tnum_sub (Linux kernel/bpf/tnum.c)
pub fn tnum_sub(a: Tnum, b: Tnum) -> Tnum {
    let dv = a.value.wrapping_sub(b.value);
    let alpha = dv.wrapping_add(a.mask);
    let beta = dv.wrapping_sub(b.mask);
    let chi = alpha ^ beta;
    let mu = chi | a.mask | b.mask;
    Tnum { value: dv & !mu, mask: mu }
}
```

**Soundness boundaries (enforced mechanically):**
1. **`i16x8` SIMD narrowing** of a `par_for` region is sound iff every live value's interval fits strictly inside `[-32768, 32767]`.
2. **`i8x16` SIMD narrowing** is sound iff every live value's interval fits strictly inside `[-128, 127]`.
3. **Ring laws vs. saturation:** Wrapping `Add` is associative `(a + b) + c == a + (b + c)`; saturating `SatAdd` is **not**. `egraph.rs` may rewrite `SatAdd` with ring or tropical distributive laws *only* when interval bounds prove zero overflow.
4. **`@lut4` swizzle lowering** is sound iff $\sum_k \text{popcnt}(\text{mask}_k) \le 4$ across inputs and the output interval fits in `[-128, 127]` or `[0, 255]`.

---

### 2.3 Comptime Reflection & Staged Circuit Evaluation

All reflection executes **at compile time** inside `wrelac` (powered directly by the existing deterministic `ir::Interpreter` in `ir.rs` and layout tables in `layout.rs`), leaving **zero runtime overhead** and **100% static pure-circuit `.wasm` output**:

1. **Compile-time evaluation (`comptime { ... }` / `comptime fn`):**
   - Execute `@pure` Wrela functions at compile time via `ir::Interpreter` (with fuel limit) to bake trig/exp/reciprocal tables, $E_8$ codebooks, stencil weights, or `@bake_lut4(f)` 16-byte `v128` swizzle constants directly into the compiled circuit.
2. **Data & `state soa` layout reflection:**
   - `@fields(T)`, `@size_of(T)`, `@offset_of(T, field)`, `@len(buf)`, and unrolled `comptime for f in @fields(T)`.
   - Eliminates manual boilerplate for state hashing, AoS↔SoA copies, observation packers, and per-field integration loops.
3. **Circuit / IR introspection & static contracts:**
   - `@wcet(f)`, `@op_count(f)`, `@bounds(f)`, `@is_reversible(f)`, `@max_erased_bits(f)`, `@state_bytes()`.
   - `comptime_assert(cond, "msg")` fails compilation immediately if a tick budget, bit-width bound, or reversibility invariant is violated.
4. **Composable comptime circuit transforms:**
   - Unify `@diff(f)` (existing `diff.rs`), `@inv(f)` (existing `reversible.rs`), `@bake_lut4(f)`, and `@bounds_fn(f)` (single-step interval kernel for CCD / 4-ray frustum pruning) as clean, separate IR passes sharing small IR builder helpers — avoiding a leaky generic trait over divergent loop semantics.

---

### 2.4 Total Reversibility `(S, H)`: Zero-Garbage Feistel + Minimal Static Entropy Stack

Reversibility forms three nested tiers:

```
General Pure Circuit  ⊃  Total Reversible (S, H)  ⊃  Zero-Garbage Reversible (S)  ⊃  Symplectic (q, p)
```

Because realistic 3D simulations (`world3d.Wrela`) include dissipative operations (air drag, wall clamping, inelastic bounces `vy = -(vy >> 1)`, one-way switches), **strict zero-garbage reversibility on `S` alone cannot express general 3D worlds** (by the pigeonhole principle). Instead, Wrela supports **compiler-enforced total reversibility on `(S, H)`**:

- **`S`:** Normal persistent simulation `state` segment.
- **`H`:** A fixed-capacity static **entropy / history bit-stack** buffer in linear memory (no `memory.grow`).
- **Lowering rules:**
  1. **Bijective / Feistel updates** (`x += f(y)`, `x -= f(y)`, `x ^= f(y)`, `x *= odd_const` mod $2^w$, non-aliasing target, no `SatAdd`): push **0 bits** to `H`. Inverse is exact (`x -= f(y)`, etc.).
  2. **Information-erasing updates:** Compiler pushes **only the erased bits** onto `H`:
     - Arithmetic right shift `x = x >> k` pushes only the low `k` bits (`x & ((1 << k) - 1)`).
     - Branching clamps / inelastic bounces push **0 bits** on non-colliding ticks and log only the overwritten bits when a collision actually occurs.
     - General overwrites `x = expr` push `old_x` (or `old_x ^ expr`) to `H`.
  3. **Read-only `@observe` / `@eval` functions:** Never mutate `S` → **0 bits** in `H`.
- **Dual entry points from one IR:**
  - `step`: fast forward rollout with zero `H` writes.
  - `step_rev` + `inv_step`: bit-exact reversible forward/backward pair (`inv_step(step_rev(S, H)) == (S, H)`).
- **Comptime sizing & verification:**
  - `@max_erased_bits(step)` computes the exact worst-case bits pushed per tick so `H` is sized statically for any planning horizon `T` (e.g., `T = 256` ticks for in-place inner-simulator tree search / `make_move`–`unmake_move` without `memcpy`ing world RAM).
  - When `@max_erased_bits(f) == 0`, `f` is proven strictly zero-garbage reversible (including pure `@symplectic` Hamiltonian kernels, whose reverse-mode adjoint accumulates gradients in `i64` / `Q32` to prevent `Q16` underflow).

---

### 2.5 True 8D $E_8$ Lattice Quantization & Overflow-Guarded Integer `fwht8`

Replaces the PRNG/strided 16D brute-force 1,024-search tiles in [`quant.rs:41-138`](../crates/wrela-train/src/quant.rs#L41-L138) with an exact algebraic lattice and $O(8)$ decoder:

- **Exact distortion gain (Conway & Sloane 1982):**
  $G(E_8) = \frac{929}{12960} \approx 0.0716821$ vs. $G(\mathbb{Z}) = \frac{1}{12} \approx 0.0833333$ ($\approx 0.654\text{ dB}$ lower distortion at equal rate).
- **Pure-integer scaled lattice:**
  $2E_8 = \{x \in \mathbb{Z}^8 : \text{all } x_i \equiv p \pmod 2 \text{ and } \sum_{i=0}^{7} x_i \equiv 0 \pmod 4\}$.
- **Exact $O(8)$ Conway–Sloane nearest-point decoder ($E_8 = D_8 \cup (D_8 + \frac{1}{2}\mathbf{1})$):**
  1. $f_0 = \text{round}(x) \in \mathbb{Z}^8$.
  2. $k = \arg\max_i |x_i - f_{0,i}|$ (deterministic tie-break on smallest index).
  3. If $\sum_i f_{0,i}$ is odd, step $f_{0,k}$ by `+1` if $x_k \ge f_{0,k}$ else `-1`. Set $c_0 = f_0$.
  4. Repeat steps 1–3 on $y = x - \frac{1}{2}\mathbf{1}$ to get $g$, set $c_1 = g + \frac{1}{2}\mathbf{1}$.
  5. Return $c_0$ if $\|x - c_0\|_2^2 \le \|x - c_1\|_2^2$, else $c_1$.
- **Two Wrela $E_8$ formats:**
  - **`E8S` (1.0 b/e, `u8` index, 0-multiply):** 240 roots of $2E_8$ + 16 zero/axis vectors in 256 byte codes (entries in $\{-2, -1, 0, +1, +2\}$).
  - **`E8P` (2.0 b/e, `u16` index, QuIP# design):** 8-bit index into a 256-entry positive `abs_grid` (1 KiB L1-resident) + 7 sign bits + 1 parity/coset bit (8th sign derived from $E_8$ even parity).
- **Integer `fwht8` & mandatory overflow guard:**
  - Three `+`/`-` butterfly stages obey $H_8^2 = 8 I_8$, so $(H_8 w)\cdot(H_8 x) = 8(w \cdot x)$ with exact `>> 3` normalization and zero floats.
  - **Overflow trap:** Three unnormalized butterfly stages amplify worst-case magnitude by **$8\times$ (3 bits)**. `IrOp::Fwht8` on `i16x8` is valid **only** when `Tnum`/interval bounds prove inputs lie in `[-4096, 4095]` (otherwise widen intermediate butterflies to `i32` or apply explicit per-stage `>> 1` scaling with documented rounding).
- **T-MAC `i8x16.swizzle` LUT4 vs. `i32x4.dot_i16x8_s`:**
  - Because `i8x16.swizzle` saturates/wraps at `[-128, 127]`, exact 16-bit parity requires a 2-swizzle (lo/hi byte) lookup.
  - Benchmark both paths on Wrela hidden sizes (`H = 64, 128, 256`) and retain only the winner.

---

### 2.6 Whole-Program Structural Circuit Reductions (Hardened Soundness Spec)

Because a Wrela module is a **closed, zero-alias, float-free, fixed-memory program**, `wrelac` can execute three whole-program structural reductions that open-world C/Rust compilers cannot. Every reduction below is **fail-closed**: if any precondition cannot be statically proven, the pass skips that region and preserves the original IR unchanged.

#### A. Cone-of-Influence (COI) Output Slicing (`@slice`)
Slices a closed module down to the minimal sub-circuit required to compute an explicitly requested subset of outputs (e.g., an inner-simulator query that checks only `[goal_reached, ball_y]` without rendering pixels or updating unrelated rooms/telemetry).

**Hardened soundness invariants:**
1. **Inter-tick transitive fixpoint (no dropped feedback):** Build the whole-program dependence graph across `@init`, `@step`, `@observe`, and `@eval`, including **cross-tick state edges** (`state` read in tick $t+1$ pulls in every write to that state buffer in tick $t$ and `@init`). Iterate backward from the requested output roots to a complete fixed point (capped at `MAX_FIXPOINT_ITERS = 64`; fail closed to unsliced if exceeded).
2. **Aliasing granularity:** Track dependencies per `BufId` by default. Refine to `(BufId, field)` **only** for `state soa` fields (which are statically disjoint buffers) or constant, bounds-proven non-overlapping byte intervals. Any dynamic-index write `buf[idx] = v` conservatively marks the entire `BufId` live whenever *any* read of `buf` is live.
3. **Control dependence:** Every live store or side effect inside an `If`, `For`, or `While` region marks the enclosing condition, loop bounds, and all values feeding them live.
4. **Explicit opt-in entry points (preserve `state_hash()`):** COI slicing **never** silently alters default cartridge exports (`step`, `observe`, `state_hash`). It only emits explicitly requested query entry points (`@slice(fn_name, outputs = [...])` or `wrelac --slice <fn>:<outputs>`) with a dedicated sliced output contract.
5. **`--checked` trap preservation:** Under `--checked` mode, no bounds-check `Trap` may be sliced away unless `Tnum` + Interval analysis proves it statically unreachable.

#### B. Zero-Alias Cross-Subsystem Buffer Fusion (Scratch Elimination)
Eliminates intermediate `scratch` buffers between producer and consumer loops across subsystems (e.g., physics → SDF → observation encoder) so data flows directly in SSA registers instead of round-tripping through linear memory.

**Hardened soundness invariants:**
1. **Segment lifecycle gate:** Applies **only** to `scratch` (and private internal) buffers proven dead on exit from the entry point. Never eliminates or reorders writes to `state` or `output`, and never violates `input`/`table` read-only invariants.
2. **Exact iteration & dependence proof:** Producer and consumer loops must have identical static `for i in start..end` bounds (constant or provably equal SSA bounds) and either:
   - strict pointwise index equality (`write[i]` → `read[i]`, zero loop-carried distance), or
   - a constant stencil window (`read[i - r ..= i + r]`) lowered to an explicit bounded SSA shift register proven free of write-after-read hazards.
3. **Code-size budget:** Enforce `MAX_FUSED_NODES = 4096` per entry point; if fusion would exceed the budget, fail closed and keep the buffer.

#### C. Multi-Tick Temporal Fusion (`@fuse_ticks(substep, K)`)
Unrolls $K$ consecutive fixed sub-steps into a single DAG so SSA store-to-load forwarding, `Tnum`, and `egg` cancel intermediate state traffic and simplify algebra across timesteps.

**Hardened soundness invariants:**
1. **I/O synchronization gate:** Applies **only** to explicit fixed-substep regions where `input` is invariant across the $K$ sub-steps (or supplied as a static `K`-element schedule) and `output` is read only after sub-step $K$.
2. **Hard unroll & node cap:** Require $2 \le K \le 8$ and $K \cdot \text{nodes}(\text{substep}) \le \text{MAX\_FUSED\_NODES}$ (`4096`). Longer horizons $N > K$ execute a counted loop of $N / K$ fused super-steps plus a scalar tail of $N \bmod K$ single steps.
3. **Dynamic-alias flush rule:** Intermediate `state` stores between sub-step $t$ and $t+1$ are promoted to SSA values and committed to memory once after sub-step $K$ **only** while no dynamic-index store may alias the same `BufId` (reusing the conservative byte-interval alias barrier hardened in `ir_opt.rs`).

#### D. Global Compiler Hardening & Verification Contract
Every optimization pass in `wrelac` (existing and new) must obey four mechanical hardening rules:
1. **Per-pass isolation flags:** Every pass has a disable flag (`--no-coi`, `--no-fuse-buf`, `--no-fuse-ticks`, `--no-lut4`, `--no-narrow-i16`, `--no-tropical-egg`) for instant automatic bisection on any discrepancy.
2. **Post-pass structural verification:** Run `verify_module` (SSA/type/region validity), `effects::verify_effects` (segment & oracle barrier), and `compute_wcet` (bounded termination) immediately after every pass in test builds.
3. **Hard compile-time termination caps:** Every fixed-point loop (`Tnum` + Interval, COI backward fixpoint, `egg` saturation, inlining/fusion) enforces explicit iteration and node caps so `wrelac` is guaranteed deterministic and fast (never hangs or OOMs).
4. **3-way differential oracle:** Every pass must preserve `0 LSB` parity across `ir::Interpreter(unopt) == wasm(-O0) == wasm(-O2) == specialized(sliced/fused)` on 1,000+ grammar-fuzzed programs covering dynamic-index aliasing stress cases, `±32768` / `±128` overflow boundaries, `--checked` trap equivalence, and `worlds/world3d.Wrela`.

---

## 3. Prioritized Phased Implementation Plan (Realistic LOC Budgets)

Ordered by **ROI per LOC**. Run `cargo test --workspace` and `wrelac verify` after every phase.

### Phase 1: Dimensional `(L, T, M)` Typing, Redundancy Pruning & `Param(u8)` Fitting in `Wrela-Micro` (~300–400 LOC)
**Target files:** [`crates/wrelac/src/micro.rs`](../crates/wrelac/src/micro.rs), `crates/wrelac/tests/compiler_tests.rs`.
1. Attach a physical dimension tag `Dim(i8, i8, i8)` for `(L, T, M)` to every stack slot and register in `micro.rs`.
2. Update `is_valid_next_op` to mask dimension mismatches on `Add`, `Sub`, `Min`, `Max`, `StepGt`, and effect sinks.
3. Add canonical redundancy masks (`Neg` after `Neg`, self-subtraction, non-canonical commutative order).
4. Add 4-probe Tier-0 fingerprinting (~80 ns) to deduplicate functionally equivalent candidate programs before rollout.
5. Add scalar parameter slots `Param(u8)` and fit them with existing `@diff` gradients on observed trajectories.
6. **Gate:** Measure valid-branching reduction and law-discovery sample efficiency vs. unmasked `Wrela-Micro` on identical seeds.

### Phase 2: True 8D $E_8$ Quantizer (`E8S`/`E8P`) & Overflow-Guarded Integer `fwht8` (~550–700 LOC)
**Target files:** [`crates/wrela-train/src/quant.rs`](../crates/wrela-train/src/quant.rs), [`crates/wrelac/src/ir.rs`](../crates/wrelac/src/ir.rs), [`crates/wrelac/src/emit_wasm.rs`](../crates/wrelac/src/emit_wasm.rs), `crates/wrela-train/src/benchmarks.rs`.
1. Implement `QuantMode::E8S` (1.0 b/e) and `QuantMode::E8P` (2.0 b/e) in `quant.rs` using the exact $O(8)$ Conway–Sloane decoder.
2. Add `IrOp::Fwht8` to `ir.rs` and emit the 3-stage butterfly in `emit_wasm.rs` with explicit `i32` widening or interval-proven `i16x8` bounds (`[-4096, 4095]`).
3. Implement both `i32x4.dot_i16x8_s` and 2-swizzle `i8x16.swizzle` LUT4 compiled `E8S` matvec kernels; benchmark at `H = 64, 128, 256` and keep the faster kernel.
4. **Gate:** Benchmark `E8S`, `E8P`, `Ternary`, legacy `WF4`, and matched `Fp32` head-to-head on identical seeds (training speed + accuracy + frozen `.wasm` throughput); report ties/losses honestly.

### Phase 3: `Tnum` + Interval Product Domain, `i16x8` Narrowing, `@lut4` Swizzle & Tropical `egg` (~850–1,100 LOC)
**Target files:** [`crates/wrelac/src/ir.rs`](../crates/wrelac/src/ir.rs), [`crates/wrelac/src/egraph.rs`](../crates/wrelac/src/egraph.rs), [`crates/wrelac/src/ir_opt.rs`](../crates/wrelac/src/ir_opt.rs), [`crates/wrelac/src/emit_wasm.rs`](../crates/wrelac/src/emit_wasm.rs).
1. Implement `Tnum` (`and`, `or`, `xor`, `shl`, `shr_u`, `tnum_add`, `tnum_sub`) and fuse it with `analyze_intervals` into one fixed-point product analysis in `ir.rs`.
2. Add opt-in orthogonal capability checkers (`@comb`, `@linear`, `@tropical`, `@lut4`) with actionable diagnostics naming the exact offending op and line.
3. Add `MinS`, `MaxS`, `Abs`, `Clamp`, `Select`, and `Q16Mul` to `WrelaLang` in `egraph.rs`, plus overflow-guarded tropical rewrites (`min(a+c, b+c) -> min(a,b)+c`, `min(a, max(a,b)) -> a`, `min(a, a) -> a`).
4. Add `@lut4` pass lowering eligible pure sub-DAGs ($\le 4$ unknown input bits, 8-bit output) to `i8x16.swizzle`.
5. Add `i16x8` narrowing pass in `ir_opt.rs` for `par_for` loops whose live intervals fit in `[-32768, 32767]`.
6. **Gate:** `0 LSB` parity across `ir::Interpreter`, `-O0`, and `-O2` on 1,000 fuzzed programs and `worlds/world3d.Wrela`.

### Phase 4: Hardened Whole-Program Structural Reductions — COI Slicing, Buffer Fusion & Temporal Fusion (~700–950 LOC)
**Target files:** new `crates/wrelac/src/slice.rs`, [`crates/wrelac/src/ir_opt.rs`](../crates/wrelac/src/ir_opt.rs), [`crates/wrelac/src/parser.rs`](../crates/wrelac/src/parser.rs), [`crates/wrelac/src/ast.rs`](../crates/wrelac/src/ast.rs), [`crates/wrelac/src/lib.rs`](../crates/wrelac/src/lib.rs), `crates/wrelac/tests/compiler_tests.rs`.
1. Implement per-pass isolation toggles (`--no-coi`, `--no-fuse-buf`, `--no-fuse-ticks`, `--no-lut4`, `--no-narrow-i16`, `--no-tropical-egg`) and post-pass `verify_module` + `effects` + `compute_wcet` assertions in test mode.
2. Implement whole-program **Cone-of-Influence (COI) output slicing** in `slice.rs` (`@slice(fn, outputs = [...])` + `wrelac --slice`) with inter-tick `state` read←write fixpoint, `BufId`/`state soa` aliasing rules, control-dependence edges, and `--checked` trap preservation.
3. Implement **zero-alias `scratch` buffer fusion** in `ir_opt.rs` for matching static `for` loops with proven pointwise `i -> i` or bounded-halo dependencies under `MAX_FUSED_NODES = 4096`.
4. Implement **multi-tick temporal fusion** (`@fuse_ticks(substep, K)`, $K \le 8$) with conservative dynamic-alias flush barriers, SSA state promotion, and counted super-step + tail lowering.
5. **Gate:** `0 LSB` parity across `ir::Interpreter`, `-O0`, `-O2`, and sliced/fused entry points on 1,000+ fuzzed programs (including dynamic-index aliasing & `--checked` trap stress tests) plus `worlds/world3d.Wrela`; measure actual IR node reduction and wall-clock speedup on a sliced inner-sim query and fused substep loop.

### Phase 5: Comptime Reflection & Staged Circuit Evaluation (~500–700 LOC)
**Target files:** [`crates/wrelac/src/parser.rs`](../crates/wrelac/src/parser.rs), [`crates/wrelac/src/ast.rs`](../crates/wrelac/src/ast.rs), [`crates/wrelac/src/desugar.rs`](../crates/wrelac/src/desugar.rs), [`crates/wrelac/src/layout.rs`](../crates/wrelac/src/layout.rs), [`crates/wrelac/src/ir.rs`](../crates/wrelac/src/ir.rs).
1. Wire `comptime { ... }` blocks and `comptime fn` calls to execute directly through `ir::Interpreter` during compilation (fuel-bounded, pure only).
2. Add layout reflection builtins: `@fields(T)`, `@size_of(T)`, `@offset_of(T, field)`, `@len(buf)`, and unrolled `comptime for`.
3. Add IR introspection builtins: `@wcet(f)`, `@op_count(f)`, `@bounds(f)`, `@is_reversible(f)`, `@state_bytes()`, and `comptime_assert(cond, msg)`.
4. Add `@bake_lut4(f)` to evaluate a pure 4-bit function at comptime and emit a constant `v128` + `i8x16.swizzle`.
5. **Gate:** Compile-time baked LUTs, layout-reflected state hashing, and `comptime_assert` negative tests pass with 0 runtime reflection bytes in emitted `.wasm`.

### Phase 6: Total Reversibility `(S, H)`, `@max_erased_bits` & Optional Adjoint/Interval Kernels (~800–1,100 LOC)
**Target files:** [`crates/wrelac/src/reversible.rs`](../crates/wrelac/src/reversible.rs), [`crates/wrelac/src/ir.rs`](../crates/wrelac/src/ir.rs), [`crates/wrelac/src/ir_opt.rs`](../crates/wrelac/src/ir_opt.rs), [`crates/wrelac/src/emit_wasm.rs`](../crates/wrelac/src/emit_wasm.rs), [`crates/wrelac/src/diff.rs`](../crates/wrelac/src/diff.rs).
1. Extend `reversible.rs` + `ir.rs` with `@reversible_step`: automatically detect zero-garbage Feistel ops (0 bits logged) vs. dissipative ops (minimal erased bits pushed to static `H` buffer).
2. Emit dual entry points (`step` fast forward, `step_rev` + `inv_step`) and expose `@max_erased_bits(f)` to comptime reflection so `H` is statically bounded.
3. Verify bit-exact `inv_step(step_rev(S, H)) == (S, H)` over 200-step rollouts on physics with gravity, drag, clamping, and inelastic bounces — plus benchmark in-place `step_rev`/`inv_step` tree search vs. full-state `memcpy` snapshotting.
4. *(Phase 6b, optional)* Add single-step `IntervalLift` (`@bounds_fn`) for 1-step CCD / 4-ray frustum pruning and reverse-mode `@adjoint` over `(S, H)` with `i64` (`Q32`) gradient accumulators, verified against finite differences and forward `@diff`.

### Phase 7: Stage 1 Self-Bootstrap (`std/microc.Wrela`) (~500–650 LOC `.Wrela`)
**Target files:** new `std/microc.Wrela`, `crates/wrelac/tests/bootstrap_tests.rs`.
1. Implement `std/microc.Wrela` using fixed static arenas (`in_ops[256]`, `stack_dims[64]`, `wasm_out[8192]`) to validate dimensional typing and emit audited `.wasm` bytes directly from `Wrela-Micro` programs.
2. Compile `std/microc.Wrela` with Rust Stage 0 `wrelac` into `microc.wasm` and pass `audit.rs`.
3. **Gate:** Run `microc.wasm` on 1,000 random valid `Wrela-Micro` programs; verify every emitted `.wasm` passes `audit.rs` and matches Rust `micro.rs` bit-for-bit on all test inputs.

### Explicitly Deferred (Opt-In Only When Needed)
- **BCC ($D_3^*$) 3D Lattice Layout:** 29.29% fewer samples is mathematically exact for spherically band-limited bulk fields ($32^3+$), but adds boundary complexity with minimal absolute gain on tiny axis-aligned room grids (`16×4×16`). Add only when benchmarking large 3D diffusion/field workloads.
- **Full Surface `wrelac.Wrela` Bootstrap:** Defer until Phases 1–6 syntax and IR stabilize.

---

## 4. Reality Checks and Delusion Guards

Every claim must survive these empirical checks before merging:

1. **T-MAC LUT4 vs. `i32x4.dot_i16x8_s`:** At `H <= 128` with `i16` activations, `i32x4.dot_i16x8_s` often beats 2-swizzle T-MAC. Keep only the measured winner.
2. **Integer `fwht8` overflow:** Never emit unguarded `i16x8` `fwht8`; require proven `[-4096, 4095]` input bounds or widen butterflies to `i32`.
3. **$E_8$ on small hidden layers:** Hadamard incoherence needs sufficient width to average outliers. Benchmark `E8S` (1.0 b/e) and `E8P` (2.0 b/e) against `Ternary` (1.58 b/e) and `Fp32` at `H = 64, 128, 256` and report any losses honestly.
4. **Reversible `(S, H)` vs. snapshot `memcpy`:** Benchmark `step_rev`/`inv_step` tree search against `state_ptr`/`state_len` snapshots; `inv_step` wins when world state `S` is large and per-tick dissipation `H` is small (bytes/tick vs. KiB/tick).
5. **Single-step intervals only:** Never apply plain `IntervalLift` across multi-step chaotic rollouts (dependency blowup); restrict it to 1-step CCD and spatial ray packets.
6. **Whole-program fusion & slicing bloat guard:** Track compile time and emitted `.wasm` byte size alongside runtime speedup; never allow temporal unrolling (`K <= 8`) or buffer fusion to blow past `MAX_FUSED_NODES = 4096` or regress instruction-cache footprint on large worlds.
7. **Aliasing & trap soundness regression fuzzing:** Every optimization pass (COI slicing, buffer fusion, temporal fusion, `Tnum` narrowing, `@lut4`) must pass adversarial dynamic-index aliasing tests (like `F9`) and `--checked` trap-preservation tests with `0 LSB` divergence from `-O0` and `ir::Interpreter`.
