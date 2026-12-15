//! Phase 19: Online tANS-compressed `LandauerTape`, Levine–Sherman Recursive
//! Checkpoint Pebbling, and Proof-Carrying Executable Gödel Machine (`godel_propose_swap`).
//!
//! Architecture boundary:
//! - Rust remains 100% syntax-blind and semantics-blind on `.Wrela` source.
//! - Every self-modification proposed via `WrelaInstance::godel_propose_swap` is
//!   first checked and compiled by Lean's certified `wrela-oracle godel-check`
//!   (`LandauerGodel.godelSwitchCheck`), then verified bit-exact and strictly
//!   lower-fuel across `bench_inputs` before hot-swapping the live instance.

use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use wasmtime::{Instance, Module, Store};

use crate::{fnv1a_64, ExecResult, HostError, MemoryLayout, ReturnVal, WrelaInstance, INPUT_SIZE};

/* -------------------------------------------------------------------------- */
/* 1. Online Nibble tANS Codec (L = 64, 16-symbol exact bijective tANS)       */
/* -------------------------------------------------------------------------- */

const TANS_LOG2_L: u32 = 6;
const TANS_L: usize = 1 << TANS_LOG2_L; // 64

/// Skewed 16-nibble frequency table summing to `64`: favors `0`, small deltas,
/// and compact run headers typical of sparse Landauer state diffs.
const NIBBLE_FREQS: [usize; 16] = [24, 8, 5, 4, 3, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2];

#[derive(Clone, Debug)]
pub struct TansNibbleCodec {
    spread_sym: [u8; TANS_L],
    spread_rank: [usize; TANS_L],
    slots_of: [Vec<usize>; 16],
}

impl Default for TansNibbleCodec {
    fn default() -> Self {
        Self::new()
    }
}

impl TansNibbleCodec {
    pub fn new() -> Self {
        let sum: usize = NIBBLE_FREQS.iter().sum();
        assert_eq!(sum, TANS_L);
        let mut spread_sym = [0u8; TANS_L];
        let mut spread_rank = [0usize; TANS_L];
        let mut slots_of: [Vec<usize>; 16] = std::array::from_fn(|_| Vec::new());

        // Step 23 is coprime to 64 -> uniform bijection over 0..64.
        let mut pos = 0usize;
        for (sym, &freq) in NIBBLE_FREQS.iter().enumerate() {
            for rank in 0..freq {
                spread_sym[pos] = sym as u8;
                spread_rank[pos] = rank;
                slots_of[sym].push(pos);
                pos = (pos + 23) & (TANS_L - 1);
            }
        }
        Self {
            spread_sym,
            spread_rank,
            slots_of,
        }
    }

    /// Encode a slice of nibbles (`0..16`) into a compact byte buffer + bit count + final state.
    pub fn encode_nibbles(&self, nibbles: &[u8]) -> (Vec<u8>, usize, u16) {
        let mut state: usize = TANS_L; // initial normalized state in [64, 128)
        let mut bits: Vec<u8> = Vec::new();
        let mut bit_len: usize = 0;

        for &sym in nibbles {
            let s = (sym & 0x0f) as usize;
            let freq = NIBBLE_FREQS[s];
            let mut nbits = 0u32;
            while (state >> nbits) >= 2 * freq {
                nbits += 1;
            }
            debug_assert!((state >> nbits) >= freq && (state >> nbits) < 2 * freq);
            // Push `nbits` bits LSB-first onto bitstack.
            for b in 0..nbits {
                let bit = ((state >> b) & 1) as u8;
                let byte_idx = bit_len >> 3;
                if byte_idx == bits.len() {
                    bits.push(0);
                }
                bits[byte_idx] |= bit << (bit_len & 7);
                bit_len += 1;
            }
            let k = (state >> nbits) - freq;
            state = TANS_L + self.slots_of[s][k];
        }
        (bits, bit_len, state as u16)
    }

    /// Decode `count` nibbles in reverse (LIFO) order back to the original nibble slice.
    pub fn decode_nibbles(
        &self,
        bits: &[u8],
        mut bit_len: usize,
        final_state: u16,
        count: usize,
    ) -> Result<Vec<u8>, HostError> {
        let mut state = final_state as usize;
        if state < TANS_L || state >= 2 * TANS_L {
            return Err(HostError::GodelRejected(format!(
                "corrupted tANS final state {state}"
            )));
        }
        let mut rev_out = Vec::with_capacity(count);
        for _ in 0..count {
            let slot = state - TANS_L;
            let sym = self.spread_sym[slot];
            let rank = self.spread_rank[slot];
            let base = NIBBLE_FREQS[sym as usize] + rank;
            let mut nbits = 0u32;
            while (base << nbits) < TANS_L {
                nbits += 1;
            }
            if bit_len < nbits as usize {
                return Err(HostError::GodelRejected(
                    "truncated tANS bitstream during Landauer unwind".to_string(),
                ));
            }
            // Pop `nbits` bits in exact reverse of push order (MSB-first reconstruction).
            let mut rem = 0usize;
            for _ in 0..nbits {
                bit_len -= 1;
                let bit = ((bits[bit_len >> 3] >> (bit_len & 7)) & 1) as usize;
                rem = (rem << 1) | bit;
            }
            state = (base << nbits) | rem;
            rev_out.push(sym);
        }
        rev_out.reverse();
        Ok(rev_out)
    }
}

/* -------------------------------------------------------------------------- */
/* 2. Sparse Landauer XOR-Delta Tape + Online tANS Compression                */
/* -------------------------------------------------------------------------- */

/// Compact tANS-compressed tick delta frame (reverses `next_state` -> `prev_state`
/// via exact bitwise XOR on only the modified byte runs).
#[derive(Clone, Debug)]
struct CompressedTickFrame {
    tans_bytes: Vec<u8>,
    bit_len: u32,
    final_state: u16,
    nibble_count: u32,
}

impl CompressedTickFrame {
    fn heap_bytes(&self) -> usize {
        self.tans_bytes.len() + 10
    }
}

/// Encode an arbitrary `usize` using a 3-bit-payload + 1-bit-continuation nibble varint
/// (zero silent truncation for offsets up to 64-bit / tier-l 64 MiB layouts and arbitrary run counts).
fn push_nibble_varint(out: &mut Vec<u8>, mut val: usize) {
    loop {
        let mut nib = (val & 0x07) as u8;
        val >>= 3;
        if val != 0 {
            nib |= 0x08;
        }
        out.push(nib);
        if val == 0 {
            break;
        }
    }
}

fn read_nibble_varint(nibbles: &[u8], idx: &mut usize) -> Result<usize, HostError> {
    let mut val = 0usize;
    let mut shift = 0u32;
    loop {
        if *idx >= nibbles.len() {
            return Err(HostError::GodelRejected(
                "truncated varint in sparse Landauer delta".to_string(),
            ));
        }
        let nib = nibbles[*idx];
        *idx += 1;
        let payload = (nib & 0x07) as usize;
        if shift >= usize::BITS || (payload << shift) >> shift != payload {
            return Err(HostError::GodelRejected(
                "varint overflow in sparse Landauer delta".to_string(),
            ));
        }
        val |= payload << shift;
        if (nib & 0x08) == 0 {
            return Ok(val);
        }
        shift += 3;
    }
}

/// Encode sparse changed byte runs between `prev_state` and `next_state` into
/// lossless nibble-varint deltas (`[varint(run_count), (varint(delta_off), varint(len), xor_nibbles...)...]`).
fn encode_sparse_xor_nibbles(prev_state: &[u8], next_state: &[u8]) -> Vec<u8> {
    debug_assert_eq!(prev_state.len(), next_state.len());
    let mut runs: Vec<(usize, Vec<u8>)> = Vec::new();
    let mut i = 0usize;
    let n = prev_state.len();
    while i < n {
        if prev_state[i] != next_state[i] {
            let start = i;
            let mut xors = Vec::new();
            while i < n && prev_state[i] != next_state[i] {
                xors.push(prev_state[i] ^ next_state[i]);
                i += 1;
            }
            runs.push((start, xors));
        } else {
            i += 1;
        }
    }
    if runs.is_empty() {
        return Vec::new();
    }
    let mut nibbles = Vec::new();
    push_nibble_varint(&mut nibbles, runs.len());
    let mut prev_end = 0usize;
    for (off, xors) in runs {
        // Delta-encode offsets relative to previous run end for tight varints even at large offsets.
        push_nibble_varint(&mut nibbles, off - prev_end);
        push_nibble_varint(&mut nibbles, xors.len());
        prev_end = off + xors.len();
        for b in xors {
            nibbles.push(b & 0x0f);
            nibbles.push((b >> 4) & 0x0f);
        }
    }
    nibbles
}

fn apply_sparse_xor_nibbles(state: &mut [u8], nibbles: &[u8]) -> Result<(), HostError> {
    if nibbles.is_empty() {
        return Ok(());
    }
    let mut idx = 0usize;
    let rc = read_nibble_varint(nibbles, &mut idx)?;
    let mut prev_end = 0usize;
    for _ in 0..rc {
        let delta_off = read_nibble_varint(nibbles, &mut idx)?;
        let len = read_nibble_varint(nibbles, &mut idx)?;
        let off = prev_end.checked_add(delta_off).ok_or_else(|| {
            HostError::GodelRejected("offset overflow in sparse Landauer delta".to_string())
        })?;
        let end = off.checked_add(len).ok_or_else(|| {
            HostError::GodelRejected("run end overflow in sparse Landauer delta".to_string())
        })?;
        let need_nibbles = len.checked_mul(2).ok_or_else(|| {
            HostError::GodelRejected("run payload size overflow".to_string())
        })?;
        if idx + need_nibbles > nibbles.len() || end > state.len() {
            return Err(HostError::GodelRejected(
                "out-of-bounds sparse Landauer delta payload".to_string(),
            ));
        }
        for k in 0..len {
            let b = nibbles[idx] | (nibbles[idx + 1] << 4);
            state[off + k] ^= b;
            idx += 2;
        }
        prev_end = end;
    }
    if idx != nibbles.len() {
        return Err(HostError::GodelRejected(format!(
            "trailing garbage nibbles in Landauer delta: consumed {idx}, total {}",
            nibbles.len()
        )));
    }
    Ok(())
}

/// Online tANS-compressed `LandauerTape` recording minimal overwritten state bits
/// across `T` irreversible ticks with exact reverse uncomputation to Tick 0.
#[derive(Clone, Debug)]
pub struct LandauerRewindLog {
    codec: TansNibbleCodec,
    state_bytes: usize,
    frames: Vec<CompressedTickFrame>,
    raw_delta_bytes_total: usize,
}

impl LandauerRewindLog {
    pub fn new(state_bytes: usize) -> Self {
        Self {
            codec: TansNibbleCodec::new(),
            state_bytes,
            frames: Vec::new(),
            raw_delta_bytes_total: 0,
        }
    }

    /// Record one tick transition `prev_state -> next_state` onto the online tANS tape.
    /// Zero bytes are emitted when `prev_state == next_state` (bijective / no-op tick!).
    pub fn record_tick(&mut self, prev_state: &[u8], next_state: &[u8]) {
        assert_eq!(prev_state.len(), self.state_bytes);
        assert_eq!(next_state.len(), self.state_bytes);
        let nibbles = encode_sparse_xor_nibbles(prev_state, next_state);
        self.raw_delta_bytes_total += (nibbles.len() + 1) / 2;
        if nibbles.is_empty() {
            self.frames.push(CompressedTickFrame {
                tans_bytes: Vec::new(),
                bit_len: 0,
                final_state: TANS_L as u16,
                nibble_count: 0,
            });
            return;
        }
        let (tans_bytes, bit_len, final_state) = self.codec.encode_nibbles(&nibbles);
        let nibble_count = u32::try_from(nibbles.len())
            .expect("Landauer tick delta exceeds u32 nibble limit");
        let bit_len = u32::try_from(bit_len).expect("Landauer tANS bitstream exceeds u32 bit limit");
        self.frames.push(CompressedTickFrame {
            tans_bytes,
            bit_len,
            final_state,
            nibble_count,
        });
    }

    pub fn num_ticks(&self) -> usize {
        self.frames.len()
    }

    /// Total compressed tape memory (bytes) stored across all recorded ticks.
    pub fn compressed_memory_bytes(&self) -> usize {
        self.frames.iter().map(|f| f.heap_bytes()).sum()
    }

    /// Uncompressed naive full-snapshot memory (`T * state_bytes`) for comparison.
    pub fn naive_snapshot_bytes(&self) -> usize {
        self.frames.len() * self.state_bytes
    }

    /// Compression ratio `naive_snapshot_bytes / compressed_memory_bytes`.
    pub fn memory_savings_ratio(&self) -> f64 {
        let comp = self.compressed_memory_bytes().max(1);
        (self.naive_snapshot_bytes() as f64) / (comp as f64)
    }

    pub fn raw_delta_bytes(&self) -> usize {
        self.raw_delta_bytes_total
    }

    /// Uncompute `steps` ticks in reverse from `cur_state`, returning the resulting `state_hash`.
    pub fn rewind_steps(&self, cur_state: &mut [u8], steps: usize) -> Result<u64, HostError> {
        let take = steps.min(self.frames.len());
        for frame in self.frames.iter().rev().take(take) {
            if frame.nibble_count == 0 {
                continue;
            }
            let nibbles = self.codec.decode_nibbles(
                &frame.tans_bytes,
                frame.bit_len as usize,
                frame.final_state,
                frame.nibble_count as usize,
            )?;
            apply_sparse_xor_nibbles(cur_state, &nibbles)?;
        }
        Ok(fnv1a_64(cur_state))
    }

    /// Uncompute ALL recorded ticks back to Tick 0, returning the restored Tick-0 `state_hash`.
    pub fn rewind_to_tick_zero(&self, cur_state: &mut [u8]) -> Result<u64, HostError> {
        self.rewind_steps(cur_state, self.frames.len())
    }
}

/* -------------------------------------------------------------------------- */
/* 3. Levine–Sherman Recursive Checkpoint Pebbling (`O(S log T)` space)       */
/* -------------------------------------------------------------------------- */

/// Sparse checkpoint entry stored by Levine–Sherman recursive pebbling (`O(log T)` active pebbles).
#[derive(Clone, Debug)]
pub struct CheckpointPebble {
    pub tick: usize,
    pub state_bytes: Vec<u8>,
}

/// Levine–Sherman / Bennett recursive pebbling store maintaining at most
/// `max_pebbles = O(log T)` checkpoints spaced exponentially over a `T`-tick horizon.
#[derive(Clone, Debug)]
pub struct LevineShermanPebbler {
    max_pebbles: usize,
    pebbles: Vec<CheckpointPebble>,
    total_ticks: usize,
}

impl LevineShermanPebbler {
    /// Create a pebbler bounded to `max_pebbles` checkpoints (e.g., `ceil(log2(T)) + 2`).
    pub fn new(max_pebbles: usize) -> Self {
        Self {
            max_pebbles: max_pebbles.max(2),
            pebbles: Vec::new(),
            total_ticks: 0,
        }
    }

    /// Observe state at `tick`. Maintains Tick-0 anchor + logarithmically thinned
    /// checkpoints never exceeding `max_pebbles` (exact `O(S log T)` space bound!).
    pub fn observe(&mut self, tick: usize, state: &[u8]) {
        self.total_ticks = self.total_ticks.max(tick);
        if tick == 0 || self.pebbles.is_empty() {
            if self.pebbles.is_empty() {
                self.pebbles.push(CheckpointPebble {
                    tick,
                    state_bytes: state.to_vec(),
                });
            }
            return;
        }
        // Check power-of-two / Bennett stride eligibility before adding.
        let last_tick = self.pebbles.last().map(|p| p.tick).unwrap_or(0);
        let stride = (1usize << (self.pebbles.len().saturating_sub(1) / 2)).max(1);
        if tick - last_tick >= stride {
            self.pebbles.push(CheckpointPebble {
                tick,
                state_bytes: state.to_vec(),
            });
            // Thin interior pebbles whenever count exceeds `max_pebbles`, keeping Tick-0 & latest.
            while self.pebbles.len() > self.max_pebbles {
                // Drop the interior pebble with smallest gap to its neighbors.
                let mut best_drop = 1usize;
                let mut best_gap = usize::MAX;
                for i in 1..(self.pebbles.len() - 1) {
                    let gap = self.pebbles[i + 1].tick - self.pebbles[i - 1].tick;
                    if gap < best_gap {
                        best_gap = gap;
                        best_drop = i;
                    }
                }
                self.pebbles.remove(best_drop);
            }
        }
    }

    pub fn pebble_count(&self) -> usize {
        self.pebbles.len()
    }

    pub fn memory_bytes(&self) -> usize {
        self.pebbles.iter().map(|p| p.state_bytes.len() + 16).sum()
    }

    /// Return the nearest checkpoint at or before `target_tick` (always exists if Tick 0 observed).
    pub fn nearest_checkpoint_le(&self, target_tick: usize) -> Option<&CheckpointPebble> {
        self.pebbles
            .iter()
            .rev()
            .find(|p| p.tick <= target_tick)
    }

    /// Reconstruct exact state at `target_tick` by starting from the nearest checkpoint `<= target_tick`
    /// and re-executing `target_tick - ckpt.tick` forward steps on `inst`.
    pub fn seek_to_tick(
        &self,
        inst: &mut WrelaInstance,
        fn_name: &str,
        target_tick: usize,
        inputs: &[[u8; INPUT_SIZE]],
        fuel_limit: u64,
    ) -> Result<u64, HostError> {
        if target_tick > inputs.len() {
            return Err(HostError::GodelRejected(format!(
                "seek target_tick {target_tick} exceeds available input trace length {}",
                inputs.len()
            )));
        }
        let ckpt = self.nearest_checkpoint_le(target_tick).ok_or_else(|| {
            HostError::GodelRejected(format!("no checkpoint <= tick {target_tick}"))
        })?;
        inst.state_mut().copy_from_slice(&ckpt.state_bytes);
        inst.output_mut().fill(0);
        inst.eval_seg_mut().fill(0);
        inst.scratch_mut().fill(0);
        for t in ckpt.tick..target_tick {
            inst.input_mut().copy_from_slice(&inputs[t]);
            inst.call_zero_args(fn_name, fuel_limit)?;
        }
        Ok(inst.state_hash())
    }
}

/* -------------------------------------------------------------------------- */
/* 4. Executable Gödel Machine (`WrelaInstance::godel_propose_swap`)          */
/* -------------------------------------------------------------------------- */

/// Layer-A constitutional supremacy configuration forwarded verbatim to
/// Lean's `wrela-oracle godel-check` (`LandauerGodel.godelSwitchCheck`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerAConfig {
    pub floor_guard_fn: String,
    pub entry_fn: String,
    pub energy_fn: String,
    pub max_erased_bits: usize,
}

impl Default for LayerAConfig {
    fn default() -> Self {
        Self {
            floor_guard_fn: String::new(),
            entry_fn: String::new(),
            energy_fn: String::new(),
            max_erased_bits: 0,
        }
    }
}

/// Telemetry returned by `WrelaInstance::godel_propose_swap`.
#[derive(Clone, Debug)]
pub struct GodelSwapReport {
    pub swapped: bool,
    pub old_total_fuel: u64,
    pub new_total_fuel: u64,
    pub fuel_speedup: f64,
    pub wasm_bytes: usize,
    pub live_state_hash: u64,
}

/// Telemetry returned by `WrelaInstance::godel_propose_decl_swap` (Phase 26).
#[derive(Clone, Debug)]
pub struct DeclGodelSwapReport {
    pub swapped: bool,
    pub mode: String,
    pub layout_preserved: bool,
    pub laws_preserved: bool,
    pub tune_only_mutation: bool,
    pub wgsl_zero_float_audit: bool,
    pub old_total_fuel: u64,
    pub new_total_fuel: u64,
    pub fuel_speedup: f64,
    pub wasm_bytes: usize,
    pub wgsl_bytes: usize,
    pub live_state_hash: u64,
}

static TMP_DECL_GODEL_COUNTER: AtomicU64 = AtomicU64::new(0);

fn extract_json_bool_field(json: &str, key: &str) -> Option<bool> {
    let needle = format!("\"{key}\":");
    let start = json.find(&needle)? + needle.len();
    let rest = &json[start..];
    if rest.starts_with("true") {
        Some(true)
    } else if rest.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

fn extract_json_usize_field(json: &str, key: &str) -> Option<usize> {
    let needle = format!("\"{key}\":");
    let start = json.find(&needle)? + needle.len();
    let rest = &json[start..];
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        None
    } else {
        digits.parse().ok()
    }
}

fn extract_json_layout(json: &str, max_ast_nodes: usize) -> Option<MemoryLayout> {
    let start = json.find("\"layout\":{")?;
    let sub = &json[start..];
    Some(MemoryLayout {
        state_bytes: extract_json_usize_field(sub, "stateBytes")?,
        input_bytes: extract_json_usize_field(sub, "inputBytes")?,
        table_bytes: extract_json_usize_field(sub, "tableBytes")?,
        output_bytes: extract_json_usize_field(sub, "outputBytes")?,
        eval_bytes: extract_json_usize_field(sub, "evalBytes")?,
        scratch_bytes: extract_json_usize_field(sub, "scratchBytes")?,
        max_ast_nodes,
    })
}

fn extract_json_str_array(json: &str, key: &str) -> Option<Vec<String>> {
    let needle = format!("\"{key}\":[");
    let start = json.find(&needle)? + needle.len();
    let rest = &json[start..];
    let end = rest.find(']')?;
    let body = rest[..end].trim();
    if body.is_empty() {
        return Some(Vec::new());
    }
    let mut out = Vec::new();
    let mut cur = body;
    while let Some(q1) = cur.find('"') {
        let after = &cur[q1 + 1..];
        let q2 = after.find('"')?;
        out.push(after[..q2].to_string());
        cur = &after[q2 + 1..];
    }
    Some(out)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn decode_hex_str(s: &str) -> Result<Vec<u8>, HostError> {
    let bs = s.as_bytes();
    if bs.len() % 2 != 0 {
        return Err(HostError::GodelRejected("odd hex length from oracle".to_string()));
    }
    let mut out = Vec::with_capacity(bs.len() / 2);
    for chunk in bs.chunks_exact(2) {
        let hi = hex_nibble(chunk[0])
            .ok_or_else(|| HostError::GodelRejected("invalid hex nibble".to_string()))?;
        let lo = hex_nibble(chunk[1])
            .ok_or_else(|| HostError::GodelRejected("invalid hex nibble".to_string()))?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn extract_json_str_field<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\":\"");
    let start = json.find(&needle)? + needle.len();
    let rest = &json[start..];
    let end = rest.find('"')?;
    Some(&rest[..end])
}

impl WrelaInstance {
    /// Execute one tick of `fn_name` while recording minimal state delta onto
    /// an online tANS-compressed `LandauerRewindLog`.
    pub fn step_logged_landauer(
        &mut self,
        fn_name: &str,
        fuel_limit: u64,
        log: &mut LandauerRewindLog,
    ) -> Result<ExecResult, HostError> {
        let prev_state = self.state().to_vec();
        let res = self.call_zero_args(fn_name, fuel_limit)?;
        let next_state = self.state();
        log.record_tick(&prev_state, next_state);
        Ok(res)
    }

    /// **Executable Gödel Machine (`godel_propose_swap`)**:
    /// Proposes a candidate RVSDG rewrite trace `trace` on `source_path` under
    /// constitutional `layer_a` invariants and benchmarks it across `bench_inputs`.
    ///
    /// Commits the hot-swap into `self` **if and only if**:
    /// 1. Lean's `wrela-oracle godel-check` (`LandauerGodel.godelSwitchCheck`)
    ///    proves `ProgRefines`, `RuntimeProgOk`, and `preservesLayerA`,
    /// 2. The certified candidate matches `self` bit-for-bit on `return_val`,
    ///    `state_hash`, and `output` across every input in `bench_inputs`, AND
    /// 3. `new_total_fuel < old_total_fuel` (strict measurable utility gain!).
    ///
    /// On ANY rejection, `self` is left completely untouched.
    pub fn godel_propose_swap(
        &mut self,
        oracle_bin: &Path,
        source_path: &Path,
        trace: &str,
        layer_a: &LayerAConfig,
        fn_name: &str,
        bench_inputs: &[[u8; INPUT_SIZE]],
        fuel_limit: u64,
    ) -> Result<GodelSwapReport, HostError> {
        if bench_inputs.is_empty() {
            return Err(HostError::GodelRejected(
                "bench_inputs must be non-empty".to_string(),
            ));
        }

        // 1. Invoke Lean's certified `godelSwitchCheck` oracle (`wrela-oracle godel-check`).
        let mut cmd = Command::new(oracle_bin);
        cmd.arg("godel-check")
            .arg("--source")
            .arg(source_path)
            .arg("--trace")
            .arg(trace);
        if !layer_a.floor_guard_fn.is_empty() {
            cmd.arg("--floor-guard").arg(&layer_a.floor_guard_fn);
        }
        if !layer_a.entry_fn.is_empty() {
            cmd.arg("--entry").arg(&layer_a.entry_fn);
        }
        if !layer_a.energy_fn.is_empty() {
            cmd.arg("--energy-fn").arg(&layer_a.energy_fn);
        }
        if layer_a.max_erased_bits > 0 {
            cmd.arg("--max-erased")
                .arg(layer_a.max_erased_bits.to_string());
        }

        let output = cmd.output().map_err(|e| {
            HostError::GodelRejected(format!("failed to execute wrela-oracle godel-check: {e}"))
        })?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        if !output.status.success() || !stdout.contains("\"ok\":true") {
            return Err(HostError::GodelRejected(format!(
                "Lean godelSwitchCheck rejected self-modification: {}",
                stdout.trim()
            )));
        }

        let wasm_hex = extract_json_str_field(&stdout, "wasmHex").ok_or_else(|| {
            HostError::GodelRejected(format!("missing wasmHex in oracle response: {stdout}"))
        })?;
        let cand_wasm = decode_hex_str(wasm_hex)?;

        // 2. Compile certified candidate module on the same Wasmtime Engine.
        let cand_mod = Module::new(&self.engine, &cand_wasm)
            .map_err(|e| HostError::Compile(e.to_string()))?;

        // Snapshot live memory so benchmarking leaves `self` untouched until atomic commit.
        let live_mem_backup = self.linear_memory()[..self.layout.total_bytes()].to_vec();
        let live_state_backup = self.state().to_vec();
        let live_state_hash = self.state_hash();

        // Instantiate candidate for side-by-side differential benchmark.
        let mut cand_store = Store::new(&self.engine, ());
        cand_store
            .set_fuel(1_000_000)
            .map_err(|e| HostError::Instantiate(e.to_string()))?;
        let cand_inst = Instance::new(&mut cand_store, &cand_mod, &[])
            .map_err(|e| HostError::Instantiate(e.to_string()))?;
        let cand_mem = cand_inst
            .get_memory(&mut cand_store, "memory")
            .ok_or(HostError::MissingMemory)?;
        let actual_mem = cand_mem.data_size(&cand_store);
        let needed_mem = self.layout.total_bytes();
        if actual_mem < needed_mem {
            return Err(HostError::MemoryTooSmall {
                actual: actual_mem,
                needed: needed_mem,
            });
        }
        let mut cand_runner = WrelaInstance {
            manifest: None,
            engine: self.engine.clone(),
            store: cand_store,
            instance: cand_inst,
            memory: cand_mem,
            layout: self.layout,
        };

        let mut old_total_fuel = 0u64;
        let mut new_total_fuel = 0u64;
        let mut bench_err: Option<HostError> = None;

        for (i, inp) in bench_inputs.iter().enumerate() {
            // Reset both to the same live state before each benchmark input.
            self.state_mut().copy_from_slice(&live_state_backup);
            self.input_mut().copy_from_slice(inp);
            self.output_mut().fill(0);
            self.scratch_mut().fill(0);

            cand_runner.state_mut().copy_from_slice(&live_state_backup);
            cand_runner.input_mut().copy_from_slice(inp);
            cand_runner.output_mut().fill(0);
            cand_runner.scratch_mut().fill(0);

            let r_old = match self.call_zero_args(fn_name, fuel_limit) {
                Ok(r) => r,
                Err(e) => {
                    bench_err = Some(e);
                    break;
                }
            };
            let r_new = match cand_runner.call_zero_args(fn_name, fuel_limit) {
                Ok(r) => r,
                Err(e) => {
                    bench_err = Some(e);
                    break;
                }
            };

            if r_new.return_val != r_old.return_val
                || r_new.state_hash != r_old.state_hash
                || cand_runner.output() != self.output()
            {
                bench_err = Some(HostError::GodelRejected(format!(
                    "differential mismatch on bench input #{i}: old={:?}/0x{:x}, new={:?}/0x{:x}",
                    r_old.return_val, r_old.state_hash, r_new.return_val, r_new.state_hash
                )));
                break;
            }
            old_total_fuel += r_old.fuel_used;
            new_total_fuel += r_new.fuel_used;
        }

        // Always restore live memory before deciding whether to commit.
        self.linear_memory_mut()[..live_mem_backup.len()].copy_from_slice(&live_mem_backup);
        if let Some(e) = bench_err {
            return Err(e);
        }

        // 3. Enforce strict utility improvement (`measuredFuel newWasm < measuredFuel curWasm`).
        if new_total_fuel >= old_total_fuel {
            return Ok(GodelSwapReport {
                swapped: false,
                old_total_fuel,
                new_total_fuel,
                fuel_speedup: (old_total_fuel as f64) / (new_total_fuel.max(1) as f64),
                wasm_bytes: cand_wasm.len(),
                live_state_hash,
            });
        }

        // 4. Atomic hot-swap: preserve live state/input/output/eval/scratch verbatim!
        //    (Note: `table` segment comes from the certified candidate, verified identical by Lean.)
        cand_runner.linear_memory_mut()[..live_mem_backup.len()].copy_from_slice(&live_mem_backup);
        debug_assert_eq!(cand_runner.state_hash(), live_state_hash);
        self.store = cand_runner.store;
        self.manifest = cand_runner.manifest;
        self.instance = cand_runner.instance;
        self.memory = cand_runner.memory;

        Ok(GodelSwapReport {
            swapped: true,
            old_total_fuel,
            new_total_fuel,
            fuel_speedup: (old_total_fuel as f64) / (new_total_fuel.max(1) as f64),
            wasm_bytes: cand_wasm.len(),
            live_state_hash: self.state_hash(),
        })
    }

    /// **Phase 26 Declarative Proof-Carrying Gödel Machine (`godel_propose_decl_swap`)**:
    /// Validates a live self-modification from `cur_source_path` to `cand_source_path`
    /// (plus optional certified RVSDG `trace` and `strict_prod`), gated by Lean's
    /// `wrela-oracle decl-godel-check` (`WrelaSpec.DeclGodel.declGodelSwitchCheck`):
    /// 1. Proves constitutional & `law` preservation, exact `MemoryLayout`/`DeclSlotMap`
    ///    compatibility, Layer-A supremacy, `AuditWasm` binary audit, and zero-float `AuditWGSL`.
    /// 2. Differential benchmarks candidate vs. live instance across `bench_inputs` (sized to
    ///    `self.layout.input_bytes`), enforcing every declared `law_fn` returns nonzero (`1`)
    ///    with zero state mutation (and full bit-exact parity when `require_bit_exact` is true).
    /// 3. Commits atomic hot-swap into `self` ONLY when `new_total_fuel < old_total_fuel`,
    ///    preserving live linear memory (`state`/`input`/`output`/`eval`/`scratch`) verbatim.
    #[allow(clippy::too_many_arguments)]
    pub fn godel_propose_decl_swap(
        &mut self,
        oracle_bin: &Path,
        cur_source_path: &Path,
        cand_source_path: &Path,
        trace: Option<&str>,
        strict_prod: bool,
        layer_a: &LayerAConfig,
        fn_name: &str,
        law_fns: &[&str],
        bench_inputs: &[Vec<u8>],
        require_bit_exact: bool,
        fuel_limit: u64,
    ) -> Result<DeclGodelSwapReport, HostError> {
        if bench_inputs.is_empty() {
            return Err(HostError::GodelRejected(
                "bench_inputs must be non-empty".to_string(),
            ));
        }

        let seq = TMP_DECL_GODEL_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let tmp_dir = std::env::temp_dir();
        let tmp_wasm = tmp_dir.join(format!("wrela_decl_godel_{pid}_{seq}.wasm"));
        let tmp_wgsl = tmp_dir.join(format!("wrela_decl_godel_{pid}_{seq}.wgsl"));

        let mut cmd = Command::new(oracle_bin);
        cmd.arg("decl-godel-check")
            .arg("--source")
            .arg(cur_source_path)
            .arg("--cand")
            .arg(cand_source_path)
            .arg("--out")
            .arg(&tmp_wasm)
            .arg("--wgsl-out")
            .arg(&tmp_wgsl);
        if let Some(tr) = trace {
            if !tr.is_empty() {
                cmd.arg("--trace").arg(tr);
            }
        }
        if strict_prod {
            cmd.arg("--strict-prod");
        }
        if !layer_a.floor_guard_fn.is_empty() {
            cmd.arg("--floor-guard").arg(&layer_a.floor_guard_fn);
        }
        if !layer_a.entry_fn.is_empty() {
            cmd.arg("--entry").arg(&layer_a.entry_fn);
        }
        if !layer_a.energy_fn.is_empty() {
            cmd.arg("--energy-fn").arg(&layer_a.energy_fn);
        }
        if layer_a.max_erased_bits > 0 {
            cmd.arg("--max-erased")
                .arg(layer_a.max_erased_bits.to_string());
        }

        let output = cmd.output().map_err(|e| {
            HostError::GodelRejected(format!(
                "failed to execute wrela-oracle decl-godel-check: {e}"
            ))
        })?;
        let stdout = String::from_utf8_lossy(&output.stdout).to_string();
        let cand_wasm = if output.status.success() {
            std::fs::read(&tmp_wasm).ok()
        } else {
            None
        };
        let wgsl_bytes = if output.status.success() {
            std::fs::metadata(&tmp_wgsl)
                .map(|m| m.len() as usize)
                .unwrap_or(0)
        } else {
            0
        };
        let _ = std::fs::remove_file(&tmp_wasm);
        let _ = std::fs::remove_file(&tmp_wgsl);

        if !output.status.success() || !stdout.contains("\"ok\":true") {
            return Err(HostError::GodelRejected(format!(
                "Lean declGodelSwitchCheck rejected declarative self-modification: {}",
                stdout.trim()
            )));
        }

        let cand_wasm = cand_wasm.ok_or_else(|| {
            HostError::GodelRejected("oracle did not emit candidate .wasm".to_string())
        })?;
        let cand_layout = extract_json_layout(&stdout, self.layout.max_ast_nodes).ok_or_else(|| {
            HostError::GodelRejected(format!("missing layout in oracle response: {stdout}"))
        })?;
        if cand_layout != self.layout {
            return Err(HostError::GodelRejected(format!(
                "candidate layout {:?} != live layout {:?}",
                cand_layout, self.layout
            )));
        }

        let mode = extract_json_str_field(&stdout, "mode")
            .unwrap_or("unknown")
            .to_string();
        let layout_preserved = extract_json_bool_field(&stdout, "layoutPreserved").unwrap_or(false);
        let laws_preserved = extract_json_bool_field(&stdout, "lawsPreserved").unwrap_or(false);
        let tune_only_mutation =
            extract_json_bool_field(&stdout, "tuneOnlyMutation").unwrap_or(false);
        let wgsl_zero_float_audit =
            extract_json_bool_field(&stdout, "wgslZeroFloatAudit").unwrap_or(false);
        if !layout_preserved || !laws_preserved || !wgsl_zero_float_audit {
            return Err(HostError::GodelRejected(format!(
                "candidate failed required declarative invariants: {stdout}"
            )));
        }

        // Merge all Lean-authoritative `tags.laws` (`law_<name>`) with any caller-supplied
        // `law_fns` so no declared law can be skipped during live Gödel evaluation.
        let mut effective_law_fns: Vec<String> = Vec::new();
        if let Some(tags_pos) = stdout.find("\"tags\":{") {
            if let Some(tag_laws) = extract_json_str_array(&stdout[tags_pos..], "laws") {
                for ln in tag_laws {
                    let full = if ln.starts_with("law_") {
                        ln
                    } else {
                        format!("law_{ln}")
                    };
                    if !effective_law_fns.contains(&full) {
                        effective_law_fns.push(full);
                    }
                }
            }
        }
        for &lf in law_fns {
            let s = lf.to_string();
            if !effective_law_fns.contains(&s) {
                effective_law_fns.push(s);
            }
        }

        let cand_mod = Module::new(&self.engine, &cand_wasm)
            .map_err(|e| HostError::Compile(e.to_string()))?;

        let live_mem_backup = self.linear_memory()[..self.layout.total_bytes()].to_vec();
        let live_state_backup = self.state().to_vec();
        let live_input_backup = self.input().to_vec();
        let live_output_backup = self.output().to_vec();
        let live_eval_backup = self.eval_seg().to_vec();
        let live_scratch_backup = self.scratch().to_vec();
        let live_state_hash = self.state_hash();

        let mut cand_store = Store::new(&self.engine, ());
        cand_store
            .set_fuel(1_000_000)
            .map_err(|e| HostError::Instantiate(e.to_string()))?;
        let cand_inst = Instance::new(&mut cand_store, &cand_mod, &[])
            .map_err(|e| HostError::Instantiate(e.to_string()))?;
        let cand_mem = cand_inst
            .get_memory(&mut cand_store, "memory")
            .ok_or(HostError::MissingMemory)?;
        let actual_mem = cand_mem.data_size(&cand_store);
        let needed_mem = self.layout.total_bytes();
        if actual_mem < needed_mem {
            return Err(HostError::MemoryTooSmall {
                actual: actual_mem,
                needed: needed_mem,
            });
        }
        let mut cand_runner = WrelaInstance {
            manifest: None,
            engine: self.engine.clone(),
            store: cand_store,
            instance: cand_inst,
            memory: cand_mem,
            layout: self.layout,
        };

        let mut old_total_fuel = 0u64;
        let mut new_total_fuel = 0u64;
        let mut bench_err: Option<HostError> = None;

        for (i, inp) in bench_inputs.iter().enumerate() {
            let mut padded_in = vec![0u8; self.layout.input_bytes];
            let copy_len = inp.len().min(padded_in.len());
            padded_in[..copy_len].copy_from_slice(&inp[..copy_len]);

            self.state_mut().copy_from_slice(&live_state_backup);
            self.input_mut().copy_from_slice(&padded_in);
            self.output_mut().fill(0);
            self.scratch_mut().fill(0);

            cand_runner.state_mut().copy_from_slice(&live_state_backup);
            cand_runner.input_mut().copy_from_slice(&padded_in);
            cand_runner.output_mut().fill(0);
            cand_runner.scratch_mut().fill(0);

            let r_old = match self.call_zero_args(fn_name, fuel_limit) {
                Ok(r) => r,
                Err(e) => {
                    bench_err = Some(e);
                    break;
                }
            };
            let r_new = match cand_runner.call_zero_args(fn_name, fuel_limit) {
                Ok(r) => r,
                Err(e) => {
                    bench_err = Some(e);
                    break;
                }
            };

            if require_bit_exact
                && (r_new.return_val != r_old.return_val
                    || r_new.state_hash != r_old.state_hash
                    || cand_runner.output() != self.output())
            {
                bench_err = Some(HostError::GodelRejected(format!(
                    "differential mismatch on bench input #{i}: old={:?}/0x{:x}, new={:?}/0x{:x}",
                    r_old.return_val, r_old.state_hash, r_new.return_val, r_new.state_hash
                )));
                break;
            }

            // Verify every declared `law_*` holds (returns nonzero) and mutates neither
            // `state_hash` nor `output`!
            let hash_before_laws = cand_runner.state_hash();
            let output_before_laws = cand_runner.output().to_vec();
            let mut law_failed = false;
            for law_fn in &effective_law_fns {
                match cand_runner.call_zero_args(law_fn, fuel_limit) {
                    Ok(lr) => {
                        let passed = match lr.return_val {
                            Some(ReturnVal::I32(v)) => v != 0,
                            Some(ReturnVal::I64(v)) => v != 0,
                            _ => false,
                        };
                        if !passed
                            || cand_runner.state_hash() != hash_before_laws
                            || cand_runner.output() != output_before_laws.as_slice()
                        {
                            bench_err = Some(HostError::GodelRejected(format!(
                                "law '{law_fn}' failed or interfered on bench input #{i}: ret={:?}",
                                lr.return_val
                            )));
                            law_failed = true;
                            break;
                        }
                    }
                    Err(e) => {
                        bench_err = Some(e);
                        law_failed = true;
                        break;
                    }
                }
            }
            if law_failed {
                break;
            }

            old_total_fuel += r_old.fuel_used;
            new_total_fuel += r_new.fuel_used;
        }

        // Always restore live memory before deciding whether to commit.
        self.linear_memory_mut()[..live_mem_backup.len()].copy_from_slice(&live_mem_backup);
        if let Some(e) = bench_err {
            return Err(e);
        }

        if new_total_fuel >= old_total_fuel {
            return Ok(DeclGodelSwapReport {
                swapped: false,
                mode,
                layout_preserved,
                laws_preserved,
                tune_only_mutation,
                wgsl_zero_float_audit,
                old_total_fuel,
                new_total_fuel,
                fuel_speedup: (old_total_fuel as f64) / (new_total_fuel.max(1) as f64),
                wasm_bytes: cand_wasm.len(),
                wgsl_bytes,
                live_state_hash,
            });
        }

        // Atomic hot-swap: copy ONLY mutable runtime segments (`state`, `input`, `output`,
        // `eval`, `scratch`) from the live instance into `cand_runner`, leaving `cand_runner`'s
        // newly certified `table` ROM segment (including updated `cortex` parameters!) intact!
        cand_runner.state_mut().copy_from_slice(&live_state_backup);
        cand_runner.input_mut().copy_from_slice(&live_input_backup);
        cand_runner.output_mut().copy_from_slice(&live_output_backup);
        cand_runner.eval_seg_mut().copy_from_slice(&live_eval_backup);
        cand_runner.scratch_mut().copy_from_slice(&live_scratch_backup);
        debug_assert_eq!(cand_runner.state_hash(), live_state_hash);
        self.store = cand_runner.store;
        self.manifest = cand_runner.manifest;
        self.instance = cand_runner.instance;
        self.memory = cand_runner.memory;

        Ok(DeclGodelSwapReport {
            swapped: true,
            mode,
            layout_preserved,
            laws_preserved,
            tune_only_mutation,
            wgsl_zero_float_audit,
            old_total_fuel,
            new_total_fuel,
            fuel_speedup: (old_total_fuel as f64) / (new_total_fuel.max(1) as f64),
            wasm_bytes: cand_wasm.len(),
            wgsl_bytes,
            live_state_hash: self.state_hash(),
        })
    }

    /// Convenience helper to check typed equality of `ReturnVal` (used by tests).
    #[inline]
    pub fn last_return_matches(a: Option<ReturnVal>, b: Option<ReturnVal>) -> bool {
        a == b
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tans_nibble_codec_is_exact_bijection() {
        let codec = TansNibbleCodec::new();
        // Verify exact round-trip across diverse sequences including all 16 symbols.
        let mut seq = Vec::new();
        for i in 0..512u32 {
            let sym = if i % 3 == 0 {
                0
            } else {
                ((i.wrapping_mul(7) ^ (i >> 2)) & 15) as u8
            };
            seq.push(sym);
        }
        let (bits, bit_len, final_state) = codec.encode_nibbles(&seq);
        let decoded = codec
            .decode_nibbles(&bits, bit_len, final_state, seq.len())
            .unwrap();
        assert_eq!(decoded, seq);
        // Skewed sequences compress well below raw 4 bits/nibble.
        assert!(bit_len < seq.len() * 4);
    }

    #[test]
    fn landauer_rewind_log_reverses_1000_irreversible_ticks_with_over_20x_savings() {
        let mut state = vec![0u8; 1024];
        for (i, b) in state.iter_mut().enumerate() {
            *b = ((i * 13 + 7) & 0xff) as u8;
        }
        let tick0 = state.clone();
        let tick0_hash = fnv1a_64(&tick0);

        let mut log = LandauerRewindLog::new(1024);
        let mut pebbler = LevineShermanPebbler::new(12);
        pebbler.observe(0, &state);

        // Simulate 1,000 irreversible dissipative updates modifying 8 bytes per tick.
        for t in 1usize..=1000 {
            let prev = state.clone();
            // Irreversible saturating/clamped update on 8 state bytes
            for k in 0..8 {
                let v = state[k] as u32;
                let next = ((v * 3 + (t as u32) + (k as u32)) & 0x7f) as u8;
                state[k] = next;
            }
            log.record_tick(&prev, &state);
            pebbler.observe(t, &state);
        }

        assert_ne!(fnv1a_64(&state), tick0_hash);
        assert!(
            log.memory_savings_ratio() >= 20.0,
            "expected >= 20x savings, got {:.2}x (comp={} naive={})",
            log.memory_savings_ratio(),
            log.compressed_memory_bytes(),
            log.naive_snapshot_bytes()
        );
        assert!(pebbler.pebble_count() <= 12);

        let rewound_hash = log.rewind_to_tick_zero(&mut state).unwrap();
        assert_eq!(rewound_hash, tick0_hash);
        assert_eq!(state, tick0);
    }

    #[test]
    fn sparse_delta_handles_large_offsets_dense_runs_and_rejects_trailing_garbage() {
        // 1. Offset > 4095 (8 KiB and 128 KiB states) must rewind bit-exact without truncation.
        for &(sz, off) in &[(8192usize, 5000usize), (131_072usize, 100_000usize)] {
            let mut state = vec![0x2au8; sz];
            let tick0 = state.clone();
            let mut log = LandauerRewindLog::new(sz);
            let prev = state.clone();
            state[off] ^= 0xff;
            log.record_tick(&prev, &state);
            assert_ne!(state, tick0);
            let h = log.rewind_to_tick_zero(&mut state).unwrap();
            assert_eq!(h, fnv1a_64(&tick0));
            assert_eq!(state, tick0);
        }

        // 2. > 255 alternating single-byte runs (300 and 512 runs in 1 KiB state) must rewind bit-exact.
        for &num_runs in &[300usize, 512usize] {
            let mut state = vec![0x11u8; 1024];
            let tick0 = state.clone();
            let mut log = LandauerRewindLog::new(1024);
            let prev = state.clone();
            for r in 0..num_runs {
                state[r * 2] ^= ((r * 17 + 3) & 0xff) as u8 | 1;
            }
            log.record_tick(&prev, &state);
            assert_ne!(state, tick0);
            let h = log.rewind_to_tick_zero(&mut state).unwrap();
            assert_eq!(h, fnv1a_64(&tick0));
            assert_eq!(state, tick0);
        }

        // 3. > 65,535 nibbles in a single tick (40,000 changed bytes in 64 KiB state = > 80,000 nibbles)
        //    proves `u32` nibble_count and bit_len avoid u16 truncation.
        {
            let mut state = vec![0x33u8; 65_536];
            let tick0 = state.clone();
            let mut log = LandauerRewindLog::new(65_536);
            let prev = state.clone();
            for i in 0..40_000usize {
                state[i] ^= ((i.wrapping_mul(31) + 5) & 0xff) as u8 | 1;
            }
            let raw_nibs = encode_sparse_xor_nibbles(&prev, &state);
            assert!(
                raw_nibs.len() > u16::MAX as usize,
                "regression test must exceed u16::MAX nibbles, got {}",
                raw_nibs.len()
            );
            log.record_tick(&prev, &state);
            let h = log.rewind_to_tick_zero(&mut state).unwrap();
            assert_eq!(h, fnv1a_64(&tick0));
            assert_eq!(state, tick0);
        }

        // 4. Trailing garbage nibbles must be rejected with Err(HostError::GodelRejected(_)).
        let prev = vec![0u8; 64];
        let mut next = prev.clone();
        next[4] = 0x5a;
        let mut nibs = encode_sparse_xor_nibbles(&prev, &next);
        nibs.push(0x03); // trailing garbage nibble
        let res = apply_sparse_xor_nibbles(&mut next, &nibs);
        assert!(matches!(res, Err(HostError::GodelRejected(_))));
    }
}
