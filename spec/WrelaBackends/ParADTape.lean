/- Checked ParAD clock-tape ABI. The phase transition and mean are provided
   by checked MindTrainer .Wrela steps. No frame capacity selects a phase. -/
import WrelaBackends.WasmMulti

namespace WrelaBackends.ParADTape
open WrelaBackends.WasmMulti

/-- Shared lowered guard for a previous completed same-epoch hold. The
    provider lanes are range-checked before either backend applies it. -/
def routeGuard {α : Type} (both : α → α → α) (present : α → α) (visible count : α) : α :=
  both (present visible) (present count)

/-- The held row already precedes the currently committing row. -/
def routeIndex {α : Type} (sub : α → α → α) (one count : α) : α :=
  sub count one

private def transfers : List (String × Nat) :=
  [("pool",0),("broadcast",1),("pullback",2),("pool_pullback",3)]

def wgsl (idStep idMean : Nat) : String :=
let template := r#"
fn clock_tape4_empty(base: u32, t_len: u32) {
  bptt_scratch[base] = -1i;
  for (var i = 0u; i < 10u * t_len; i += 1u) {
    bptt_scratch[base + 1u + i] = select(-1i, 512i, i >= t_len && i < 2u * t_len);
  }
}
@compute @workgroup_size(64, 1, 1)
fn clock_tape4_plan_main(
  @builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,
  @builtin(local_invocation_id) lane: vec3<u32>) {
  let b = (wg.y * grid.x + wg.x) * 64u + lane.x;
  let t_len = cfg.seq_len;
  if (b >= cfg.batch_size) { return; }
  if (t_len == 0u || t_len > 65536u || cfg.batch_size > 65536u / t_len) { return; }
  let base = b * (1u + 10u * t_len);
  clock_tape4_empty(base, t_len);
  var phase = 0u;
  var ready = 0u;
  var cold = true;
  var count = 0u;
  for (var t = 0u; t < t_len; t += 1u) {
    let control = bitcast<u32>(seq_inputs[b * t_len + t]);
    if ((control & 1023u) != control) { clock_tape4_empty(base, t_len); return; }
    let reset = (control >> 8u) & 1u;
    let sample_ok = 1u - ((control >> 9u) & 1u);
    let slot_tap = select(phase, 0u, reset != 0u);
    if (reset != 0u) { cold = true; }
    let next = CLOCK_STEP(phase, 0u, 0u, ready, 0u, sample_ok, reset);
    if (next.e7 != 1u || next.e0 > 3u || next.e3 > 1u || next.e5 > 1u || next.e6 > 1u ||
        (next.e5 == 1u && count == 0u)) { clock_tape4_empty(base, t_len); return; }
    if (CLOCK_ROUTE_GUARD) {
      let slot = CLOCK_ROUTE_INDEX;
      bptt_scratch[base + 1u + t] = bitcast<i32>(slot);
      bptt_scratch[base + 1u + 6u * t_len + 4u * slot + slot_tap] = bitcast<i32>(t);
    }
    if (sample_ok != 0u) {
      bptt_scratch[base + 1u + 2u * t_len + 4u * count + slot_tap] = bitcast<i32>(t);
    }
    if (next.e6 == 1u) {
      bptt_scratch[base + 1u + t_len + count] = select(0i, 256i, cold);
      cold = false;
      count += 1u;
    }
    phase = next.e0;
    ready = next.e3;
  }
  bptt_scratch[base] = bitcast<i32>(count);
}

// Linearized plane reader. Compact upper slots are always local to a batch.
// 0=pool 1=broadcast 2=broadcast transpose 3=pool transpose.
fn clock_tape4_transfer(idx: u32, mode: u32) {
  let t = cfg.seq_len;
  let u = cfg.in_dim;
  let d = cfg.out_dim;
  let n = select(u, t, (mode & 1u) != 0u);
  if (n == 0u || d == 0u || idx >= cfg.batch_size * n * d) { return; }
  bptt_scratch[idx] = 0i;
  let p = idx / d;
  let col = idx % d;
  let b = p / n;
  let k = p % n;
  let base = b * (1u + 10u * t);
  let count = bitcast<u32>(seq_targets[base]);
  if (count > u || count > t / 4u) { return; }
  let sh = min(cfg.loss_mode, 15u);
  if (mode == 1u) {
    let parent = bitcast<u32>(seq_targets[base + 1u + k]);
    if (parent < count) { bptt_scratch[idx] = seq_inputs[(b * u + parent) * d + col] >> sh; }
  } else if (mode == 3u) {
    // The child belongs to at most one completed group, not the held slot.
    // It can be used by the next group before/without reading a held value.
    // Resolve using the monotone four-child slots, bounded by actual count.
    var lo = 0u;
    var hi = count;
    while (lo < hi) {
      let mid = (lo + hi) / 2u;
      let last = bitcast<u32>(seq_targets[base + 1u + 2u * t + 4u * mid + 3u]);
      if (last < k) { lo = mid + 1u; } else { hi = mid; }
    }
    if (lo >= count) { return; }
    let group = base + 1u + 2u * t + 4u * lo;
    for (var i = 0u; i < 4u; i += 1u) {
      if (bitcast<u32>(seq_targets[group + i]) == k) {
        // Declared pool STE: 1/4 then the power-of-two output shift.
        bptt_scratch[idx] = (seq_inputs[(b * u + lo) * d + col] / 4i) >> sh;
        return;
      }
    }
  } else {
    if (k >= count) { return; }
    let group = base + 1u + select(2u, 6u, mode == 2u) * t + 4u * k;
    if (mode == 0u) {
      let a = bitcast<u32>(seq_targets[group]);
      let b1 = bitcast<u32>(seq_targets[group + 1u]);
      let c = bitcast<u32>(seq_targets[group + 2u]);
      let e = bitcast<u32>(seq_targets[group + 3u]);
      if (e >= t || c >= e || b1 >= c || a >= b1) { return; }
      let v = CLOCK_MEAN(bitcast<u32>(seq_inputs[(b*t+a)*d+col]),
        bitcast<u32>(seq_inputs[(b*t+b1)*d+col]), bitcast<u32>(seq_inputs[(b*t+c)*d+col]),
        bitcast<u32>(seq_inputs[(b*t+e)*d+col]));
      bptt_scratch[idx] = bitcast<i32>(v) >> sh;
    } else {
      var acc = i64_zero();
      for (var i = 0u; i < 4u; i += 1u) {
        let lower = bitcast<u32>(seq_targets[group + i]);
        if (lower < t) { acc = i64_add(acc, i64_from_i32(seq_inputs[(b*t+lower)*d+col])); }
      }
      bptt_scratch[idx] = i64_shr_clamp(acc, sh, -2147483647i, 2147483647i);
    }
  }
}
"#
let live := routeGuard (fun a b => s!"{a} && {b}") (fun a => s!"({a} != 0u)") "next.e5" "count"
let prior := routeIndex (fun a b => s!"{a} - {b}") "1u" "count"
let stepCode := template.replace "CLOCK_STEP" s!"w_step_{idStep}"
let meanCode := stepCode.replace "CLOCK_MEAN" s!"w_step_{idMean}"
let guardCode := meanCode.replace "CLOCK_ROUTE_GUARD" live
let source := guardCode.replace "CLOCK_ROUTE_INDEX" prior
let wrappers := transfers.map fun (name, mode) =>
    s!"\n@compute @workgroup_size(64, 1, 1)\nfn clock_tape4_{name}_main(\n" ++
    "  @builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,\n" ++
    "  @builtin(local_invocation_id) lane: vec3<u32>) {\n" ++
    s!"  clock_tape4_transfer((wg.y * grid.x + wg.x) * 64u + lane.x, {mode}u);\n" ++ "}\n"
source ++ String.join wrappers

private abbrev Code := List Op
private def k (v : Int) : Code := [.i32Const v]
private def g (v : Nat) : Code := [.localGet v]
private def put (v : Nat) (x : Code) : Code := x ++ [.localSet v]
private def get (offset : Int) (v : Nat) : Code := put v [ .i32Const offset, .i32Load 2 0 ]
private def bin (op : Op) (a b : Code) : Code := a ++ b ++ [op]
private def add := bin .i32Add
private def mul := bin .i32Mul
private def sub := bin .i32Sub
private def div := bin .i32DivU
private def rem := bin .i32RemU
private def bitAnd := bin .i32And
private def shift := bin .i32ShrS
private def lt := bin .i32LtU
private def eq := bin .i32Eq
private def zero (x : Code) : Code := x ++ [.i32Eqz]
private def idx (base word : Code) : Code := add base (mul word (k 4))
private def load (base word : Code) : Code := idx base word ++ [.i32Load 2 0]
private def store (base word val : Code) : Code := idx base word ++ val ++ [.i32Store 2 0]
private def branch (condition yes : Code) (no : Code := []) : Code :=
  condition ++ [.ifElse .empty yes no]
private def result (condition yes no : Code) : Code :=
  condition ++ [.ifElse (.val .i32) yes no]
private def finish (v : Int) : Code := k v ++ [.ret]
private def fromZero (v : Nat) (bound body : Code) : Code :=
  put v (k 0) ++ [.block .empty [.loop .empty
    (zero (lt (g v) bound) ++ [.brIf 1] ++ body ++ put v (add (g v) (k 1)) ++ [.br 0])]]

/-- The plan returns a signed count followed by route, upper metadata,
    ordered input groups and the exact inverse group for hold consumers. -/
def wasmPlan (idStep : Nat) (fiberArena : Int) : FuncDef :=
  -- 0:T 1:B 2:in 3:out 4:b 5:batchOutPtr 6:i 7:t 8:phase 9:ready
  -- 10:cold 11:count 12:metadata 13:reset 14:sample 15:pre-phase 16:resultPtr 17:bad
  let t := g 0
  let lowerTick := g 7
  let base := g 5
  let count := g 11
  let useMeta := fun (l : Int) => load (g 16) (k l)
  let format := fun (p : Int) (offset : Code) => add (k 1) (add (mul (k p) t) offset)
  let slot := fun (s : Code) => add (mul (k 4) s) (g 15)
  let live := routeGuard (bin .i32And) (fun a => zero (zero a)) (useMeta 5) count
  let prior := routeIndex sub (k 1) count
  let empty := store base (k 0) (k (-1)) ++
    fromZero 6 (mul (k 10) t)
      (store base (add (k 1) (g 6))
        (result (bin .i32And (zero (lt (g 6) t)) (lt (g 6) (mul (k 2) t))) (k 512) (k (-1))))
  let eligible :=
    bin .i32And (eq (useMeta 7) (k 1)) (bin .i32And (lt (useMeta 0) (k 4))
      (bin .i32And (lt (useMeta 3) (k 2)) (bin .i32And (lt (useMeta 5) (k 2))
        (bin .i32And (lt (useMeta 6) (k 2))
          (zero (bin .i32And (eq (useMeta 5) (k 1)) (zero count)))))))
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 18 .i32
    body := get 12 0 ++ get 8 1 ++ get 64 2 ++ get 76 3 ++
      branch (bin .i32Or (zero t) (lt (k 65536) t)) (finish 0) ++
      branch (lt (div (k 65536) t) (g 1)) (finish 0) ++
      fromZero 4 (g 1) (
        put 5 (idx (g 3) (mul (g 4) (add (k 1) (mul (k 10) t)))) ++ empty ++
        put 8 (k 0) ++ put 9 (k 0) ++ put 10 (k 1) ++ put 11 (k 0) ++ put 17 (k 0) ++
        fromZero 7 t (branch (zero (g 17)) (
          put 12 (load (g 2) (add (mul (g 4) t) lowerTick)) ++
          branch (lt (g 12) (k 1024)) (
            put 13 (zero (zero (bitAnd (g 12) (k 256)))) ++
            put 14 (zero (bitAnd (g 12) (k 512))) ++
            put 15 (result (g 13) (k 0) (g 8)) ++
            branch (g 13) (put 10 (k 1)) ++
            k fiberArena ++ [.globalSet 0] ++ g 8 ++ k 0 ++ k 0 ++ g 9 ++ k 0 ++ g 14 ++ g 13 ++
            [.call idStep, .localSet 16] ++
            branch eligible (
              branch live (
                store base (format 0 lowerTick) prior ++
                store base (format 6 (slot prior)) lowerTick) ++
              branch (g 14) (store base (format 2 (slot count)) lowerTick) ++
              branch (eq (useMeta 6) (k 1)) (
                store base (format 1 count) (mul (g 10) (k 256)) ++
                put 10 (k 0) ++ put 11 (add count (k 1))) ++
              put 8 (useMeta 0) ++ put 9 (useMeta 3)) (put 17 (k 1))) (put 17 (k 1)))) ++
        branch (zero (g 17)) (store base (k 0) count) empty) ++ k 0 }

/-- Same descriptor/rails as WGSL. Mode selection happens at emission,
    so ordinary operations do not pay for the other transfers. -/
def wasmTransfer (mode idMean : Nat) : FuncDef :=
  -- 0:D 1:U 2:B 3:T 4:shift 5:input 6:tape 7:out 8:n 9:idx
  -- 10:slot 11:column 12:b 13:k 14:record 15:count 16:group
  -- 17:tap/a 18:child/b 19:lo/c 20:hi/e 21:mid 24..25:i64
  let d := g 0
  let u := g 1
  let t := g 3
  let sh := g 4
  let n := g 8
  let col := g 11
  let batch := g 12
  let row := g 13
  let base := g 14
  let count := g 15
  let group := g 16
  let input := fun (width r : Code) => load (g 5) (add (mul (add (mul batch width) r) d) col)
  let output := fun (val : Code) => store (g 7) (g 9) val
  let groupStart := fun (plane : Int) (slot : Code) =>
    add (k 1) (add (mul (k plane) t) (mul (k 4) slot))
  let tapLoad := fun (offset : Int) => load base (add group (k offset))
  let pool :=
    put 16 (groupStart 2 row) ++
    put 17 (tapLoad 0) ++ put 18 (tapLoad 1) ++ put 19 (tapLoad 2) ++ put 20 (tapLoad 3) ++
    branch (bin .i32And (lt (g 20) t) (bin .i32And (lt (g 19) (g 20))
      (bin .i32And (lt (g 18) (g 19)) (lt (g 17) (g 18)))))
      (output (shift (input t (g 17) ++ input t (g 18) ++ input t (g 19) ++ input t (g 20) ++
        [.call idMean]) sh))
  let broadcast :=
    put 18 (load base (add (k 1) row)) ++
    branch (lt (g 18) count) (output (shift (input u (g 18)) sh))
  let pullback :=
    put 16 (groupStart 6 row) ++ [.i64Const 0, .localSet 24] ++
    fromZero 17 (k 4) (
      put 18 (load base (add group (g 17))) ++
      branch (lt (g 18) t) (input t (g 18) ++ [.i64ExtendI32S, .localGet 24, .i64Add, .localSet 24])) ++
    [.localGet 24] ++ sh ++ [.i64ExtendI32U, .i64ShrS, .localSet 25] ++
    branch ([.localGet 25, .i64Const (-2147483647), .i64LtS]) [.i64Const (-2147483647), .localSet 25] ++
    branch ([.localGet 25, .i64Const 2147483647, .i64GtS]) [.i64Const 2147483647, .localSet 25] ++
    output [.localGet 25, .i32WrapI64]
  let poolPullback :=
    put 19 (k 0) ++ put 20 count ++
    [.block .empty [.loop .empty (
      zero (lt (g 19) (g 20)) ++ [.brIf 1] ++ put 21 (div (add (g 19) (g 20)) (k 2)) ++
      put 16 (groupStart 2 (g 21)) ++
      branch (lt (tapLoad 3) row) (put 19 (add (g 21) (k 1))) (put 20 (g 21)) ++ [.br 0])]] ++
    branch (lt (g 19) count) (
      put 16 (groupStart 2 (g 19)) ++
      fromZero 17 (k 4) (branch (eq (load base (add group (g 17))) row)
        (output (shift (bin .i32DivS (input u (g 19)) (k 4)) sh))))
  let action :=
    if mode == 1 then broadcast else if mode == 3 then poolPullback
    else branch (lt row count) (if mode == 0 then pool else pullback)
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 24 .i32 ++ [.i64, .i64]
    body := get 0 0 ++ get 4 1 ++ get 8 2 ++ get 12 3 ++ get 44 4 ++
      get 64 5 ++ get 68 6 ++ get 76 7 ++ put 8 (if mode % 2 == 0 then u else t) ++
      branch (lt (k 15) sh) (put 4 (k 15)) ++
      fromZero 9 (mul (mul (g 2) n) d) (
        output (k 0) ++
        put 10 (div (g 9) d) ++ put 11 (rem (g 9) d) ++
        put 12 (div (g 10) n) ++ put 13 (rem (g 10) n) ++
        put 14 (idx (g 6) (mul batch (add (k 1) (mul (k 10) t)))) ++
        put 15 (load base (k 0)) ++
        branch (zero (bin .i32Or (lt u count) (lt (div t (k 4)) count))) action) ++ k 0 }

def wasmEntries (idStep idMean : Nat) (fiberArena : Int) : List (String × FuncDef) :=
  let rest := transfers.map fun (name, mode) =>
    ("parad_clock_tape4_" ++ name, wasmTransfer mode idMean)
  ("parad_clock_tape4_plan", wasmPlan idStep fiberArena) :: rest

end WrelaBackends.ParADTape
