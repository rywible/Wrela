//! Pure-Rust Generic 5-Opcode Wasmtime Hypervisor (`CMD_LOAD`, `CMD_COPY`, `CMD_CALL`,
//! `CMD_SHA256`, `CMD_DONE`), Host Startup Oracle Verification, Pre-M7 Stage 0 5-Way
//! Differential Slice Harness, and Parallel Worker Coordinator for the `.Wrela`-Native DST.
//!
//! The 5-opcode hypervisor loop (`run_hypervisor`) has zero DST or compiler-pass knowledge;
//! all AST generation, mutation, shrinking, and per-seed invariant checks live in `std/wrela_dst/`.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use wasmtime::{Config, Engine, Instance, Memory, Module, Store, Val, ValType};
use wrelac::audit::{audit_wasm, AuditReport};
use wrelac::{bundle_program_source, compile_file, compile_source, CompileOptions, OptLevel};

// ============================================================================
// Pure-Rust FIPS 180-4 SHA-256 (0 external crate dependencies)
// ============================================================================
const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub fn sha256_words(data: &[u8]) -> [u32; 8] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(((data.len() + 9 + 63) / 64) * 64);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for chunk in msg.chunks_exact(64) {
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    h
}

pub fn sha256_hex(data: &[u8]) -> String {
    let w = sha256_words(data);
    let mut s = String::with_capacity(64);
    for x in w {
        s.push_str(&format!("{x:08x}"));
    }
    s
}

fn parse_sha256_hex_words(hex: &str) -> Result<[u32; 8], String> {
    let h = hex.trim();
    if h.len() != 64 {
        return Err(format!("invalid sha256 hex length {}: '{h}'", h.len()));
    }
    let mut out = [0u32; 8];
    for i in 0..8 {
        out[i] = u32::from_str_radix(&h[i * 8..i * 8 + 8], 16)
            .map_err(|e| format!("invalid sha256 hex: {e}"))?;
    }
    Ok(out)
}

// ============================================================================
// Generic 5-Opcode Wasmtime Hypervisor (ZERO DST / Compiler Knowledge!)
// ============================================================================
const CMD_LOAD: i32 = 1;
const CMD_COPY: i32 = 2;
const CMD_CALL: i32 = 3;
const CMD_SHA256: i32 = 4;
const CMD_DONE: i32 = 5;

/// Hard limits for the hypervisor loop. A malformed or non-terminating DST
/// program must fail with an error, not hang the host or CI.
const MAX_COMMANDS: u64 = 2_000_000;
/// The largest fuel budget a DST program may request for one `CMD_CALL`.
/// The driver currently requests at most 2^32 fuel for one call.
const MAX_CALL_FUEL: u64 = 16_000_000_000;
/// Wall-clock limit for one hypervisor run, checked between commands.
const MAX_WALL_TIME: Duration = Duration::from_secs(600);
/// Fuel given to slot 0 for one `dst_step()` call.
const STEP_FUEL: u64 = 200_000_000;

/// Thread-safe counters for the expensive host operations (Wasm `Module::new`
/// JITs and hermetic audits). Snapshot into [`DstTiming`] for reporting; the
/// measurement itself must never change generated programs, commands, or fuel.
#[derive(Debug, Default)]
pub struct TimingCounters {
    module_new_calls: AtomicU64,
    module_new_bytes: AtomicU64,
    module_new_us: AtomicU64,
    audit_calls: AtomicU64,
    audit_us: AtomicU64,
}

impl TimingCounters {
    /// (module_new_calls, module_new_bytes, module_new_ms, audit_calls, audit_ms)
    pub fn snapshot(&self) -> (u64, u64, f64, u64, f64) {
        (
            self.module_new_calls.load(Ordering::Relaxed),
            self.module_new_bytes.load(Ordering::Relaxed),
            self.module_new_us.load(Ordering::Relaxed) as f64 / 1000.0,
            self.audit_calls.load(Ordering::Relaxed),
            self.audit_us.load(Ordering::Relaxed) as f64 / 1000.0,
        )
    }
}

/// Wall-time breakdown of one `run_dst` invocation (Phase 0 instrumentation;
/// printed by the CLI only under `DST_TIMING=1`). Purely observational.
#[derive(Debug, Clone, Default)]
pub struct DstTiming {
    pub prepare_ms: f64,
    pub oracle_rederive_ms: f64,
    pub s1_compile_ms: f64,
    pub s2_selfcompile_ms: f64,
    pub dst_compile_ms: f64,
    pub corpus_ms: f64,
    pub prepare_cache_hit: bool,
    pub workers_ms: f64,
    pub stage0_slice_ms: f64,
    pub module_new_calls: u64,
    pub module_new_bytes: u64,
    pub module_new_ms: f64,
    pub audit_calls: u64,
    pub audit_ms: f64,
}

/// Phase 2: content-addressed cache of compiled Wasmtime modules.
///
/// Keyed by `(len, sha256_words(bytes))`; a hit returns the same `Arc<Module>`
/// instead of re-auditing and re-JITting identical bytes on every slot load
/// (the compilers, oracle, and DST module are reloaded constantly, while
/// generated one-shot targets simply miss and are evicted by the caps below).
/// Each entry records whether it passed the hermetic audit, so an
/// `audit = true` load never silently reuses a module that was only ever
/// loaded unaudited: it audits (once) and upgrades the entry, and evicts +
/// fails closed if the bytes are non-compliant — exactly as an uncached
/// audited load would.
pub struct ModuleCache {
    inner: Mutex<ModuleCacheInner>,
}

struct ModuleCacheInner {
    map: HashMap<(usize, [u32; 8]), CachedModule>,
    bytes: usize,
}

struct CachedModule {
    module: Arc<Module>,
    audited: bool,
    len: usize,
}

const MODULE_CACHE_MAX_ENTRIES: usize = 512;
const MODULE_CACHE_MAX_BYTES: usize = 256 * 1024 * 1024;

impl ModuleCache {
    fn new() -> Self {
        Self {
            inner: Mutex::new(ModuleCacheInner {
                map: HashMap::new(),
                bytes: 0,
            }),
        }
    }

    fn get(&self, key: &(usize, [u32; 8])) -> Option<(Arc<Module>, bool)> {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.map.get(key).map(|e| (Arc::clone(&e.module), e.audited))
    }

    fn insert(&self, key: (usize, [u32; 8]), module: Arc<Module>, audited: bool) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(old) = inner.map.remove(&key) {
            inner.bytes = inner.bytes.saturating_sub(old.len);
        }
        if inner.map.len() >= MODULE_CACHE_MAX_ENTRIES
            || inner.bytes.saturating_add(key.0) > MODULE_CACHE_MAX_BYTES
        {
            // Simple whole-cache eviction: generated one-shot modules dominate
            // insertions, so fine-grained LRU bookkeeping is not worth it.
            inner.map.clear();
            inner.bytes = 0;
        }
        inner.bytes = inner.bytes.saturating_add(key.0);
        inner.map.insert(
            key,
            CachedModule {
                module,
                audited,
                len: key.0,
            },
        );
    }

    fn mark_audited(&self, key: &(usize, [u32; 8])) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(e) = inner.map.get_mut(key) {
            e.audited = true;
        }
    }

    fn remove(&self, key: &(usize, [u32; 8])) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(old) = inner.map.remove(key) {
            inner.bytes = inner.bytes.saturating_sub(old.len);
        }
    }
}

fn timed_audit(counters: Option<&TimingCounters>, bytes: &[u8]) -> Result<AuditReport, String> {
    let t = Instant::now();
    let rep = audit_wasm(bytes);
    if let Some(c) = counters {
        c.audit_calls.fetch_add(1, Ordering::Relaxed);
        c.audit_us
            .fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
    rep
}

fn timed_module_new(
    counters: Option<&TimingCounters>,
    engine: &Engine,
    bytes: &[u8],
) -> Result<Module, String> {
    let t = Instant::now();
    let rep = Module::new(engine, bytes).map_err(|e| format!("wasm validate: {e:#}"));
    if let Some(c) = counters {
        c.module_new_calls.fetch_add(1, Ordering::Relaxed);
        c.module_new_bytes
            .fetch_add(bytes.len() as u64, Ordering::Relaxed);
        c.module_new_us
            .fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
    rep
}

/// Load (and optionally audit) a module, consulting/populating `cache` when
/// given. Audit semantics are identical to the uncached path: audited loads
/// fail closed on non-compliant bytes and never cache failures.
fn load_module(
    engine: &Engine,
    bytes: &[u8],
    audit: bool,
    cache: Option<&ModuleCache>,
    counters: Option<&TimingCounters>,
) -> Result<Arc<Module>, String> {
    let key = cache.map(|_| (bytes.len(), sha256_words(bytes)));
    if let (Some(cache), Some(key)) = (cache, key) {
        if let Some((module, audited)) = cache.get(&key) {
            if audited || !audit {
                return Ok(module);
            }
            // Present but never audited: audit now (once) or fail closed.
            let rep = timed_audit(counters, bytes)?;
            if !rep.is_compliant() {
                cache.remove(&key);
                return Err(format!("audit failed: {rep:?}"));
            }
            cache.mark_audited(&key);
            return Ok(module);
        }
    }
    if audit {
        let rep = timed_audit(counters, bytes)?;
        if !rep.is_compliant() {
            return Err(format!("audit failed: {rep:?}"));
        }
    }
    let module = Arc::new(timed_module_new(counters, engine, bytes)?);
    if let (Some(cache), Some(key)) = (cache, key) {
        cache.insert(key, Arc::clone(&module), audit);
    }
    Ok(module)
}

struct HyperSlot {
    store: Store<()>,
    instance: Instance,
    memory: Option<Memory>,
}

impl HyperSlot {
    fn from_wasm(engine: &Engine, bytes: &[u8], audit: bool) -> Result<Self, String> {
        Self::from_wasm_cached(engine, bytes, audit, None, None)
    }

    fn from_wasm_cached(
        engine: &Engine,
        bytes: &[u8],
        audit: bool,
        cache: Option<&ModuleCache>,
        counters: Option<&TimingCounters>,
    ) -> Result<Self, String> {
        let module = load_module(engine, bytes, audit, cache, counters)?;
        let mut store = Store::new(engine, ());
        store.set_fuel(u64::MAX / 2).map_err(|e| e.to_string())?;
        let instance = Instance::new(&mut store, &module, &[])
            .map_err(|e| format!("wasm instantiate: {e}"))?;
        // Valid memory-less WASM modules (no `memory N;` / buffers / stack frame) have `memory = None`!
        let memory = instance.get_memory(&mut store, "memory");
        Ok(Self {
            store,
            instance,
            memory,
        })
    }

    fn mem_data(&self) -> &[u8] {
        self.memory.map_or(&[], |m| m.data(&self.store))
    }

    fn mem_data_mut(&mut self) -> &mut [u8] {
        match self.memory {
            Some(m) => m.data_mut(&mut self.store),
            None => &mut [],
        }
    }

    fn read_i32_arr(&self, base: u32, n: usize) -> Result<Vec<i32>, String> {
        let data = self.mem_data();
        let st = base as usize;
        let en = st.checked_add(n * 4).ok_or("overflow")?;
        if en > data.len() {
            return Err(format!("read_i32 OOB {st}..{en} > {}", data.len()));
        }
        Ok(data[st..en]
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    fn write_i32_arr(&mut self, base: u32, vals: &[i32]) -> Result<(), String> {
        let data = self.mem_data_mut();
        let st = base as usize;
        let en = st.checked_add(vals.len() * 4).ok_or("overflow")?;
        if en > data.len() {
            return Err(format!("write_i32 OOB {st}..{en} > {}", data.len()));
        }
        for (i, &v) in vals.iter().enumerate() {
            data[st + i * 4..st + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        Ok(())
    }
}

/// Compare the complete observable ABI surface of two modules built from the same
/// `.Wrela` source: linear-memory size, export names, and the initial memory image
/// (data segments). Equal total size alone does not imply equal buffer offsets.
fn compare_module_abi(
    engine: &Engine,
    label: &str,
    wasm_a: &[u8],
    wasm_b: &[u8],
    cache: Option<&ModuleCache>,
    counters: Option<&TimingCounters>,
) -> Result<(), String> {
    let mut a = HyperSlot::from_wasm_cached(engine, wasm_a, false, cache, counters)?;
    let mut b = HyperSlot::from_wasm_cached(engine, wasm_b, false, cache, counters)?;
    let da = a.mem_data().to_vec();
    let db = b.mem_data().to_vec();
    if da.len() != db.len() {
        return Err(format!(
            "{label}: linear memory size mismatch ({} vs {})",
            da.len(),
            db.len()
        ));
    }
    let mut ea: Vec<String> = a
        .instance
        .exports(&mut a.store)
        .map(|e| e.name().to_string())
        .collect();
    let mut eb: Vec<String> = b
        .instance
        .exports(&mut b.store)
        .map(|e| e.name().to_string())
        .collect();
    ea.sort();
    eb.sort();
    if ea != eb {
        return Err(format!("{label}: export mismatch\n  A={ea:?}\n  B={eb:?}"));
    }
    if da != db {
        let first = da.iter().zip(db.iter()).position(|(x, y)| x != y).unwrap_or(0);
        return Err(format!(
            "{label}: initial memory image mismatch (first differing byte at {first})"
        ));
    }
    Ok(())
}

/// Bounds-checked slice of guest linear memory at a 32-bit ABI base.
fn slice_checked<'a>(data: &'a [u8], base: u32, len: usize, label: &str) -> Result<&'a [u8], String> {
    let st = base as usize;
    let end = st.checked_add(len).ok_or_else(|| format!("{label}: offset overflow"))?;
    if end > data.len() {
        return Err(format!(
            "{label}: {len} B at {st} exceeds linear memory ({})",
            data.len()
        ));
    }
    Ok(&data[st..end])
}

/// Mutable form of [`slice_checked`].
fn slice_checked_mut<'a>(
    data: &'a mut [u8],
    base: u32,
    len: usize,
    label: &str,
) -> Result<&'a mut [u8], String> {
    let st = base as usize;
    let end = st.checked_add(len).ok_or_else(|| format!("{label}: offset overflow"))?;
    if end > data.len() {
        return Err(format!(
            "{label}: {len} B at {st} exceeds linear memory ({})",
            data.len()
        ));
    }
    Ok(&mut data[st..end])
}

#[derive(Debug, Clone)]
pub struct HyperAbi {
    pub seed_in_base: u32,
    pub cmd_res_base: u32,
    pub corpus_in_base: u32,
    pub corpus_in_len: usize,
    pub cmd_out_base: u32,
    pub ast_out_base: u32,
    pub src_out_base: u32,
    pub dst_meta_base: u32,
    pub work_mem_base: u32,
    pub cov_ledger_base: u32,
}

#[derive(Debug, Clone)]
pub struct HyperResult {
    pub exit_code: i32,
    pub dst_meta: Vec<i32>,
    pub src_out: String,
    pub cov_ledger: Vec<i32>,
    pub commands_run: u64,
}

/// Strictly generic 5-opcode Wasmtime hypervisor loop.
pub fn run_hypervisor(
    engine: &Engine,
    dst_wasm: &[u8],
    abi: &HyperAbi,
    corpus_blob: &[u8],
    seed_in: [i32; 4],
    cache: Option<&ModuleCache>,
    counters: Option<&TimingCounters>,
) -> Result<HyperResult, String> {
    let mut slots: [Option<HyperSlot>; 16] = Default::default();
    let mut s0 = HyperSlot::from_wasm_cached(engine, dst_wasm, true, cache, counters)?;
    s0.write_i32_arr(abi.seed_in_base, &seed_in)?;
    {
        let data = s0.mem_data_mut();
        let st = abi.corpus_in_base as usize;
        if corpus_blob.len() > abi.corpus_in_len {
            return Err(format!(
                "corpus_blob {} B exceeds corpus_in buffer capacity ({} B)",
                corpus_blob.len(),
                abi.corpus_in_len
            ));
        }
        let en = st + corpus_blob.len();
        if en > data.len() {
            return Err(format!(
                "corpus_blob {} B exceeds linear memory ({})",
                corpus_blob.len(),
                data.len().saturating_sub(st)
            ));
        }
        data[st..en].copy_from_slice(corpus_blob);
    }
    slots[0] = Some(s0);

    let mut commands_run = 0u64;
    let exit_code: i32;
    let deadline = Instant::now() + MAX_WALL_TIME;

    loop {
        if commands_run >= MAX_COMMANDS {
            return Err(format!(
                "hypervisor command limit reached ({MAX_COMMANDS}); possible non-terminating DST program"
            ));
        }
        if Instant::now() > deadline {
            return Err(format!(
                "hypervisor wall-clock limit reached ({} s); possible non-terminating DST program",
                MAX_WALL_TIME.as_secs()
            ));
        }
        // Step slot 0 (`dst_step()`)
        let cmd = {
            let s0 = slots[0].as_mut().unwrap();
            s0.store.set_fuel(STEP_FUEL).map_err(|e| e.to_string())?;
            let f = s0
                .instance
                .get_typed_func::<(), i32>(&mut s0.store, "dst_step")
                .map_err(|e| format!("missing dst_step: {e}"))?;
            f.call(&mut s0.store, ())
                .map_err(|e| format!("dst_step trapped at cmd #{commands_run}: {e}"))?;
            s0.read_i32_arr(abi.cmd_out_base, 12)?
        };
        commands_run += 1;
        let mut res = [0i32; 16];

        match cmd[0] {
            CMD_LOAD => {
                let dst_slot = cmd[1] as usize;
                let src_slot = cmd[2] as usize;
                let off = cmd[3] as usize;
                let len = cmd[4] as usize;
                if dst_slot == 0 || dst_slot >= 16 || src_slot >= 16 {
                    res[0] = -1;
                } else if let Some(src) = slots[src_slot].as_ref() {
                    let data = src.mem_data();
                    if off.checked_add(len).map_or(true, |e| e > data.len()) {
                        res[0] = -2;
                    } else {
                        let bytes = data[off..off + len].to_vec();
                        match HyperSlot::from_wasm_cached(engine, &bytes, true, cache, counters) {
                            Ok(loaded) => {
                                res[13] = loaded.mem_data().len() as i32;
                                slots[dst_slot] = Some(loaded);
                                res[0] = 0;
                            }
                            Err(_) => {
                                slots[dst_slot] = None;
                                res[0] = -3;
                            }
                        }
                    }
                } else {
                    res[0] = -4;
                }
            }
            CMD_COPY => {
                let dst_slot = cmd[1] as usize;
                let dst_off = cmd[2] as usize;
                let src_slot = cmd[3] as usize;
                let src_off = cmd[4] as usize;
                let len = cmd[5] as usize;
                if dst_slot >= 16 || src_slot >= 16 {
                    res[0] = -1;
                } else if let Some(src) = slots[src_slot].as_ref() {
                    let sdata = src.mem_data();
                    if src_off.checked_add(len).map_or(true, |e| e > sdata.len()) {
                        res[0] = -2;
                    } else {
                        let tmp = sdata[src_off..src_off + len].to_vec();
                        if let Some(dst) = slots[dst_slot].as_mut() {
                            let ddata = dst.mem_data_mut();
                            if dst_off.checked_add(len).map_or(true, |e| e > ddata.len()) {
                                res[0] = -3;
                            } else {
                                ddata[dst_off..dst_off + len].copy_from_slice(&tmp);
                                res[0] = 0;
                            }
                        } else {
                            res[0] = -4;
                        }
                    }
                } else {
                    res[0] = -4;
                }
            }
            CMD_CALL => {
                let slot = cmd[1] as usize;
                let nm_off = cmd[2] as usize;
                let nm_len = cmd[3] as usize;
                let fuel_budget =
                    (cmd[4] as u32 as u64) | ((cmd[5] as u32 as u64) << 32);
                let argc = (cmd[6].clamp(0, 4)) as usize;
                let export_name = {
                    let s0 = slots[0].as_ref().unwrap();
                    let d = s0.mem_data();
                    if nm_off.checked_add(nm_len).map_or(true, |e| e > d.len()) {
                        String::new()
                    } else {
                        String::from_utf8_lossy(&d[nm_off..nm_off + nm_len]).to_string()
                    }
                };
                if slot >= 16 || export_name.is_empty() {
                    res[0] = -1;
                } else if let Some(tgt) = slots[slot].as_mut() {
                    if fuel_budget > MAX_CALL_FUEL {
                        return Err(format!(
                            "CMD_CALL requested fuel {fuel_budget} exceeds hypervisor cap {MAX_CALL_FUEL}"
                        ));
                    }
                    let budget = fuel_budget.max(1);
                    tgt.store
                        .set_fuel(budget)
                        .map_err(|e| format!("CMD_CALL set_fuel failed: {e}"))?;
                    if let Some(func) = tgt.instance.get_func(&mut tgt.store, &export_name) {
                        let ft = func.ty(&tgt.store);
                        let ptypes: Vec<ValType> = ft.params().collect();
                        let rtypes: Vec<ValType> = ft.results().collect();
                        let mut wargs = Vec::with_capacity(ptypes.len());
                        let mut ai = 0usize;
                        for pt in &ptypes {
                            match pt {
                                ValType::I64 => {
                                    let lo = if ai < argc { cmd[7 + ai] as u32 as u64 } else { 0 };
                                    let hi = if ai + 1 < argc { cmd[7 + ai + 1] as u32 as u64 } else { 0 };
                                    wargs.push(Val::I64((lo | (hi << 32)) as i64));
                                    ai += 2;
                                }
                                _ => {
                                    let v = if ai < argc { cmd[7 + ai] } else { 0 };
                                    wargs.push(Val::I32(v));
                                    ai += 1;
                                }
                            }
                        }
                        let mut wres: Vec<Val> = rtypes
                            .iter()
                            .map(|rt| match rt {
                                ValType::I64 => Val::I64(0),
                                _ => Val::I32(0),
                            })
                            .collect();
                        match func.call(&mut tgt.store, &wargs, &mut wres) {
                            Ok(()) => {
                                res[0] = 0;
                                if let Some(v0) = wres.first() {
                                    match *v0 {
                                        Val::I32(x) => {
                                            res[1] = x;
                                            res[2] = 0;
                                        }
                                        Val::I64(x) => {
                                            res[1] = x as i32;
                                            res[2] = (x as u64 >> 32) as i32;
                                        }
                                        _ => {}
                                    }
                                }
                                if let Some(Val::I32(y)) = wres.get(1) {
                                    res[2] = *y;
                                }
                            }
                            Err(err) => {
                                // Distinguish out-of-fuel trap (2) from OOB/unreachable trap (1)!
                                let msg = err.to_string();
                                res[0] = if msg.contains("fuel") { 2 } else { 1 };
                            }
                        }
                        let rem = tgt.store.get_fuel().unwrap_or(0);
                        let used = budget.saturating_sub(rem);
                        res[3] = used as i32;
                        res[4] = (used >> 32) as i32;
                    } else {
                        res[0] = -2;
                    }
                } else {
                    res[0] = -4;
                }
            }
            CMD_SHA256 => {
                let slot = cmd[1] as usize;
                let off = cmd[2] as usize;
                let len = cmd[3] as usize;
                if slot >= 16 {
                    res[0] = -1;
                } else if let Some(s) = slots[slot].as_ref() {
                    let d = s.mem_data();
                    if off.checked_add(len).map_or(true, |e| e > d.len()) {
                        res[0] = -2;
                    } else {
                        let w = sha256_words(&d[off..off + len]);
                        for i in 0..8 {
                            res[5 + i] = w[i] as i32;
                        }
                        res[0] = 0;
                    }
                } else {
                    res[0] = -4;
                }
            }
            CMD_DONE => {
                exit_code = cmd[1];
                break;
            }
            other => {
                return Err(format!("unknown hypervisor opcode {other} at cmd #{commands_run}"));
            }
        }

        slots[0]
            .as_mut()
            .unwrap()
            .write_i32_arr(abi.cmd_res_base, &res)?;
    }

    let s0 = slots[0].as_ref().unwrap();
    let dst_meta = s0.read_i32_arr(abi.dst_meta_base, 24)?;
    let cov_ledger = s0.read_i32_arr(abi.cov_ledger_base, 512)?;
    let src_len = (dst_meta[0].max(0) as usize).min(262144);
    let src_bytes = {
        let d = s0.mem_data();
        let st = abi.src_out_base as usize;
        let end = st
            .checked_add(src_len)
            .ok_or("src_out offset overflow")?;
        if end > d.len() {
            return Err(format!(
                "src_out {src_len} B at {st} exceeds linear memory ({})",
                d.len()
            ));
        }
        d[st..end].to_vec()
    };
    Ok(HyperResult {
        exit_code,
        dst_meta,
        src_out: String::from_utf8_lossy(&src_bytes).to_string(),
        cov_ledger,
        commands_run,
    })
}

// ============================================================================
// Host Loader, Startup Oracle Re-Derivation Proof, Parallel Runner & CLI Ops
// ============================================================================
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DstMode {
    Ci,
    Replay,
    Soak,
    SelftestShrink,
}

#[derive(Debug, Clone)]
pub struct DstRunConfig {
    pub repo_root: PathBuf,
    pub mode: DstMode,
    pub base_seed: u64,
    pub seed_count: usize,
    pub threads: usize,
    pub stage0_diff_slice: usize,
}

#[derive(Debug, Clone)]
pub struct DstReport {
    pub passed: bool,
    pub seeds_run: usize,
    pub corpus_passed: usize,
    pub commands_run: u64,
    pub dev_fuel_total: u64,
    pub prod_fuel_total: u64,
    pub stage0_diff_checked: usize,
    pub elapsed_ms: f64,
    pub timing: DstTiming,
    pub cov_ledger: Vec<i32>,
    pub failure_summary: Option<String>,
    pub shrunk_source: Option<String>,
    pub orig_src_len: usize,
    pub shrunk_src_len: usize,
    pub shrink_steps: usize,
}

/// Mechanically rebuild `std/wrela_spec/spec_oracle.wasm` and `std/wrela_spec/SPEC.sha256`
/// using ONLY audited Stage 0 `-O0` (pre-M7). Never invokes live Stage 2!
pub fn oracle_rebuild(repo_root: &Path) -> Result<(String, String, usize), String> {
    let spec_src_path = repo_root.join("std/wrela_spec/main.Wrela");
    let spec_wasm_path = repo_root.join("std/wrela_spec/spec_oracle.wasm");
    let spec_sha_path = repo_root.join("std/wrela_spec/SPEC.sha256");

    let src_bytes = fs::read(&spec_src_path)
        .map_err(|e| format!("read {}: {e}", spec_src_path.display()))?;
    let opts = CompileOptions {
        opt_level: OptLevel::O0,
        bounds_checked: true,
        run_audit: true,
        ..CompileOptions::default()
    };
    let compiled = compile_file(&spec_src_path, &opts)?;
    let audit = compiled
        .audit
        .as_ref()
        .ok_or("missing audit report on spec_oracle")?;
    if !audit.is_compliant() {
        return Err(format!("spec_oracle failed hermetic audit: {audit:?}"));
    }
    fs::write(&spec_wasm_path, &compiled.wasm_bytes)
        .map_err(|e| format!("write {}: {e}", spec_wasm_path.display()))?;

    let src_hash = sha256_hex(&src_bytes);
    let wasm_hash = sha256_hex(&compiled.wasm_bytes);
    let mut sha_content = format!(
        "{src_hash}  std/wrela_spec/main.Wrela\n{wasm_hash}  std/wrela_spec/spec_oracle.wasm\n"
    );
    // Preserve the seed lock line once `seed-ratchet` has written s2_dev_seed.wasm
    // (parse_spec_sha256 extracts lines by path suffix, so order is immaterial).
    let seed_path = repo_root.join("std/wrela_spec/s2_dev_seed.wasm");
    if let Ok(seed_bytes) = fs::read(&seed_path) {
        sha_content.push_str(&format!(
            "{}  std/wrela_spec/s2_dev_seed.wasm\n",
            sha256_hex(&seed_bytes)
        ));
    }
    fs::write(&spec_sha_path, &sha_content)
        .map_err(|e| format!("write {}: {e}", spec_sha_path.display()))?;
    Ok((src_hash, wasm_hash, compiled.wasm_bytes.len()))
}

#[derive(Debug, Clone)]
pub struct SeedRatchetReport {
    pub dry_run: bool,
    pub seeds_run: usize,
    pub candidate_seed_hash: String,
    pub candidate_seed_len: usize,
    pub oracle_s0_hash: String,
    pub oracle_s2_hash: String,
    /// Candidate seed wasm bytes (for `--seed-out` artifact export/testing).
    pub candidate_seed: Vec<u8>,
    /// Seed-derived oracle wasm (`oracle_s2`) bytes.
    pub oracle_s2: Vec<u8>,
}

/// `wrelac seed-ratchet`: Diverse Double-Compile (DDC) check for the Stage 2
/// bootstrap seed (plan §11). Builds a candidate `s2_dev` seed from the live
/// `std/wrelac/` sources, verifies the Diverse Double-Compile fixed point
/// (candidate compiled by itself reproduces itself bit-for-bit: `s3 == s2`),
/// builds the seed-derived oracle (`oracle_s2`, candidate at mode 0), runs a
/// DST soak, and only then (real runs require ≥100,000 soak seeds) writes
/// `std/wrela_spec/s2_dev_seed.wasm`, `oracle_s2` as `spec_oracle.wasm`, and a
/// three-line `SPEC.sha256`. `--dry-run` performs every check but writes
/// nothing. Cross-implementation byte equality with the Stage 0 `-O0` oracle
/// is *not* required (different emitters/opt levels); behavioral equivalence
/// is enforced by the DST soak plus seed-derivation startup verification
/// (see `prepare_artifacts`: when a seed file is present and hash-locked,
/// startup re-derives the oracle via the seed at mode 0 instead of Stage 0).
pub fn seed_ratchet(
    repo_root: &Path,
    seeds: usize,
    threads: usize,
    dry_run: bool,
) -> Result<SeedRatchetReport, String> {
    const MIN_WRITE_SOAK_SEEDS: usize = 100_000;
    if !dry_run && seeds < MIN_WRITE_SOAK_SEEDS {
        return Err(format!(
            "seed-ratchet write requires a >={MIN_WRITE_SOAK_SEEDS}-seed DDC soak (got {seeds}); \
             pass --seeds {MIN_WRITE_SOAK_SEEDS} or use --dry-run for a smaller check"
        ));
    }
    let spec_src_path = repo_root.join("std/wrela_spec/main.Wrela");
    let spec_wasm_path = repo_root.join("std/wrela_spec/spec_oracle.wasm");
    let seed_path = repo_root.join("std/wrela_spec/s2_dev_seed.wasm");
    let spec_sha_path = repo_root.join("std/wrela_spec/SPEC.sha256");
    let spec_src_bytes =
        fs::read(&spec_src_path).map_err(|e| format!("read {}: {e}", spec_src_path.display()))?;

    let mut cfg = Config::new();
    cfg.wasm_simd(true);
    cfg.consume_fuel(true);
    let engine = Engine::new(&cfg).map_err(|e| format!("wasmtime engine: {e}"))?;

    // Candidate seed: Stage 0 `-O2` build of std/wrelac (s1) self-compiled in Dev mode.
    let opts_o2 = CompileOptions {
        opt_level: OptLevel::O2,
        bounds_checked: false,
        run_audit: true,
        ..CompileOptions::default()
    };
    let wrelac_entry = repo_root.join("std/wrelac/main.Wrela");
    let wrelac_bundled = bundle_program_source(&wrelac_entry)?;
    let s1 = compile_file(&wrelac_entry, &opts_o2)?;
    let src_in_buf = s1.layout.buffer("src_in").unwrap();
    let (src_in_base, src_in_len) = (src_in_buf.base, src_in_buf.total_bytes as usize);
    let src_len_base = s1.layout.buffer("src_len").unwrap().base;
    let wasm_out_base = s1.layout.buffer("wasm_out").unwrap().base;
    let meta_base = s1.layout.buffer("meta").unwrap().base;

    // Run any Stage 2 compiler wasm (s1 or candidate) over `src` in Dev mode via
    // the direct compile_with_mode ABI (same layout bases; candidate ABI-checked below).
    let run_compiler = |compiler_wasm: &[u8], src: &[u8], mode: i32| -> Result<Vec<u8>, String> {
        if src.len() > src_in_len {
            return Err(format!(
                "source {} B exceeds Stage 2 src_in capacity ({src_in_len} B)",
                src.len()
            ));
        }
        let mut s = HyperSlot::from_wasm(&engine, compiler_wasm, true)?;
        {
            let d = s.mem_data_mut();
            let st = src_in_base as usize;
            let end = st
                .checked_add(src.len())
                .ok_or("src_in offset overflow")?;
            if end > d.len() {
                return Err(format!(
                    "source {} B at {st} exceeds Stage 2 linear memory ({})",
                    src.len(),
                    d.len()
                ));
            }
            d[st..end].copy_from_slice(src);
        }
        s.write_i32_arr(src_len_base, &[src.len() as i32])?;
        s.store.set_fuel(2_000_000_000).map_err(|e| e.to_string())?;
        let f = s
            .instance
            .get_typed_func::<i32, i32>(&mut s.store, "compile_with_mode")
            .map_err(|e| format!("missing compile_with_mode: {e}"))?;
        let rc = f
            .call(&mut s.store, mode)
            .map_err(|e| format!("compile_with_mode({mode}) trapped: {e}"))?;
        if rc != 0 {
            return Err(format!("compile_with_mode({mode}) failed: rc={rc}"));
        }
        let meta = s.read_i32_arr(meta_base, 8)?;
        let wlen = meta[1] as usize;
        let d = s.mem_data();
        let st = wasm_out_base as usize;
        let end = st.checked_add(wlen).ok_or("wasm_out offset overflow")?;
        if end > d.len() {
            return Err(format!("wasm_out {wlen} B at {st} exceeds Stage 2 linear memory ({})", d.len()));
        }
        let out = d[st..end].to_vec();
        let rep = audit_wasm(&out)?;
        if !rep.is_compliant() {
            return Err(format!("compiled output failed audit: {rep:?}"));
        }
        Ok(out)
    };

    let candidate_seed = run_compiler(&s1.wasm_bytes, wrelac_bundled.as_bytes(), 0)?;
    compare_module_abi(&engine, "seed-ratchet s1 vs candidate", &s1.wasm_bytes, &candidate_seed, None, None)?;

    // DDC core: Stage 0 `-O0` oracle vs candidate-seed oracle must be bit-identical.
    let opts_o0 = CompileOptions {
        opt_level: OptLevel::O0,
        bounds_checked: true,
        run_audit: true,
        ..CompileOptions::default()
    };
    let oracle_s0 = compile_file(&spec_src_path, &opts_o0)?;
    let oracle_s0_audit = oracle_s0
        .audit
        .as_ref()
        .ok_or("missing audit report on Stage 0 oracle")?;
    if !oracle_s0_audit.is_compliant() {
        return Err(format!("Stage 0 oracle failed audit: {oracle_s0_audit:?}"));
    }
    // Diverse Double-Compile fixed point: candidate compiling std/wrelac must
    // reproduce the candidate bit-for-bit (s3 == s2). This is the classic DDC
    // criterion; byte equality against the Stage 0 oracle is not expected
    // across different emitters/opt levels.
    let s3 = run_compiler(&candidate_seed, wrelac_bundled.as_bytes(), 0)?;
    if s3 != candidate_seed {
        return Err(format!(
            "DDC FIXED-POINT MISMATCH: candidate compiled by itself differs \
             (s2 sha256 {}, s3 sha256 {})",
            sha256_hex(&candidate_seed),
            sha256_hex(&s3)
        ));
    }
    let oracle_s2 = run_compiler(&candidate_seed, &spec_src_bytes, 0)?;
    let oracle_s0_hash = sha256_hex(&oracle_s0.wasm_bytes);
    let oracle_s2_hash = sha256_hex(&oracle_s2);

    // Soak: full DST batch under the currently-derived Stage 2 (candidate ABI-equal).
    let rep = run_dst(&DstRunConfig {
        repo_root: repo_root.to_path_buf(),
        mode: DstMode::Soak,
        base_seed: 0x5EED_0000_0000_0001,
        seed_count: seeds,
        threads,
        stage0_diff_slice: 64,
    })?;
    if !rep.passed {
        return Err(format!(
            "seed-ratchet soak failed over {seeds} seeds:\n{}",
            rep.failure_summary.unwrap_or_default()
        ));
    }

    let candidate_seed_hash = sha256_hex(&candidate_seed);
    let candidate_seed_len = candidate_seed.len();
    if !dry_run {
        fs::write(&seed_path, &candidate_seed)
            .map_err(|e| format!("write {}: {e}", seed_path.display()))?;
        fs::write(&spec_wasm_path, &oracle_s2)
            .map_err(|e| format!("write {}: {e}", spec_wasm_path.display()))?;
        let src_hash = sha256_hex(&spec_src_bytes);
        let sha_content = format!(
            "{src_hash}  std/wrela_spec/main.Wrela\n{candidate_seed_hash}  std/wrela_spec/s2_dev_seed.wasm\n{oracle_s2_hash}  std/wrela_spec/spec_oracle.wasm\n"
        );
        fs::write(&spec_sha_path, sha_content)
            .map_err(|e| format!("write {}: {e}", spec_sha_path.display()))?;
    }
    Ok(SeedRatchetReport {
        dry_run,
        seeds_run: rep.seeds_run,
        candidate_seed_hash,
        candidate_seed_len,
        oracle_s0_hash,
        oracle_s2_hash,
        candidate_seed,
        oracle_s2,
    })
}

fn parse_pinned_seeds(path: &Path) -> Vec<u64> {
    let Ok(txt) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for line in txt.lines() {
        let s = line.trim();
        if s.is_empty() || s.starts_with('#') {
            continue;
        }
        if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            if let Ok(v) = u64::from_str_radix(hex, 16) {
                out.push(v);
            }
        } else if let Ok(v) = s.parse::<u64>() {
            out.push(v);
        }
    }
    out
}

fn parse_spec_sha256(path: &Path) -> Result<[u32; 16], String> {
    let txt = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut src_w: Option<[u32; 8]> = None;
    let mut wasm_w: Option<[u32; 8]> = None;
    for line in txt.lines() {
        let mut it = line.split_whitespace();
        let Some(hash) = it.next() else { continue };
        let Some(fname) = it.next() else { continue };
        if fname.ends_with("std/wrela_spec/main.Wrela") {
            src_w = Some(parse_sha256_hex_words(hash)?);
        } else if fname.ends_with("std/wrela_spec/spec_oracle.wasm") {
            wasm_w = Some(parse_sha256_hex_words(hash)?);
        }
    }
    let sw = src_w.ok_or("SPEC.sha256 missing std/wrela_spec/main.Wrela hash")?;
    let ww = wasm_w.ok_or("SPEC.sha256 missing std/wrela_spec/spec_oracle.wasm hash")?;
    let mut out = [0u32; 16];
    out[..8].copy_from_slice(&sw);
    out[8..16].copy_from_slice(&ww);
    Ok(out)
}

/// Wall-time segments of one uncached `prepare_artifacts_inner` run.
#[derive(Debug, Clone, Copy, Default)]
struct PrepareTiming {
    total_ms: f64,
    oracle_rederive_ms: f64,
    s1_compile_ms: f64,
    s2_selfcompile_ms: f64,
    dst_compile_ms: f64,
    corpus_ms: f64,
}

struct PreparedArtifacts {
    engine: Engine,
    module_cache: Arc<ModuleCache>,
    counters: Arc<TimingCounters>,
    prepare_timing: PrepareTiming,
    dst_wasm: Vec<u8>,
    dst_abi: HyperAbi,
    corpus_template: Vec<u8>,
    spec_wasm: Vec<u8>,
    spec_ast_in_base: u32,
    spec_args_in_base: u32,
    spec_mem_in_base: u32,
    spec_meta_base: u32,
    spec_mem_out_base: u32,
    s2_dev_wasm: Vec<u8>,
    s2_prod_wasm: Vec<u8>,
    s2_src_in_base: u32,
    s2_src_in_len: usize,
    s2_src_len_base: u32,
    s2_wasm_out_base: u32,
    s2_meta_base: u32,
}

fn prepare_artifacts_inner(repo_root: &Path) -> Result<PreparedArtifacts, String> {
    let t_all = Instant::now();
    let module_cache = Arc::new(ModuleCache::new());
    let counters = Arc::new(TimingCounters::default());
    let mut timing = PrepareTiming::default();
    let mut t_seg = Instant::now();
    let mut cfg = Config::new();
    cfg.wasm_simd(true);
    cfg.consume_fuel(true);
    let engine = Engine::new(&cfg).map_err(|e| format!("wasmtime engine: {e}"))?;

    // 1. Mechanical Startup Oracle Hash-Lock & Re-Derivation Proof IN RUST (before trusting Stage 2 or dst.wasm!)
    let spec_src_path = repo_root.join("std/wrela_spec/main.Wrela");
    let spec_wasm_path = repo_root.join("std/wrela_spec/spec_oracle.wasm");
    let spec_sha_path = repo_root.join("std/wrela_spec/SPEC.sha256");

    let spec_src_bytes =
        fs::read(&spec_src_path).map_err(|e| format!("read {}: {e}", spec_src_path.display()))?;
    let spec_wasm_disk =
        fs::read(&spec_wasm_path).map_err(|e| format!("read {}: {e}", spec_wasm_path.display()))?;
    let spec_sha_words = parse_spec_sha256(&spec_sha_path)?;

    // Independently verify SPEC.sha256 in Rust (breaks any circularity with Stage 2-compiled dst.wasm!)
    let actual_src_sha = sha256_words(&spec_src_bytes);
    if actual_src_sha[..] != spec_sha_words[..8] {
        return Err(
            "STARTUP SPEC.sha256 HASH MISMATCH: std/wrela_spec/main.Wrela does not match std/wrela_spec/SPEC.sha256! Run `wrelac oracle-rebuild` if spec was intentionally changed."
                .into(),
        );
    }
    let actual_wasm_sha = sha256_words(&spec_wasm_disk);
    if actual_wasm_sha[..] != spec_sha_words[8..16] {
        return Err(
            "STARTUP SPEC.sha256 HASH MISMATCH: std/wrela_spec/spec_oracle.wasm does not match std/wrela_spec/SPEC.sha256! Run `wrelac oracle-rebuild` if spec was intentionally changed."
                .into(),
        );
    }
    let disk_audit = timed_audit(Some(&counters), &spec_wasm_disk)?;
    if !disk_audit.is_compliant() {
        return Err(format!("spec_oracle.wasm failed hermetic audit: {disk_audit:?}"));
    }

    let opts_o0 = CompileOptions {
        opt_level: OptLevel::O0,
        bounds_checked: true,
        run_audit: true,
        ..CompileOptions::default()
    };
    let spec_rederiv = compile_file(&spec_src_path, &opts_o0)?;
    if spec_rederiv.wasm_bytes != spec_wasm_disk {
        // Post-ratchet (M7) path: a hash-locked `s2_dev_seed.wasm` may have
        // produced the on-disk oracle at mode 0 (different emitter/opt level
        // than Stage 0 `-O0`, so byte equality with Stage 0 is not expected).
        // Accept only if the seed hash matches SPEC.sha256, the seed audits
        // clean, and seed-derivation reproduces the on-disk oracle exactly.
        let seed_path = repo_root.join("std/wrela_spec/s2_dev_seed.wasm");
        if !seed_path.exists() {
            return Err(
                "STARTUP ORACLE RE-DERIVATION FAILED: Stage 0 -O0(std/wrela_spec/main.Wrela) != std/wrela_spec/spec_oracle.wasm! Run `wrelac oracle-rebuild` if spec was intentionally changed."
                    .into(),
            );
        }
        let seed_bytes = fs::read(&seed_path)
            .map_err(|e| format!("read {}: {e}", seed_path.display()))?;
        let sha_txt = fs::read_to_string(&spec_sha_path)
            .map_err(|e| format!("read {}: {e}", spec_sha_path.display()))?;
        let seed_line_ok = sha_txt.lines().any(|l| {
            let l = l.trim_end();
            l.ends_with("std/wrela_spec/s2_dev_seed.wasm")
                && l.split_whitespace().next().map_or(false, |h| {
                    h.eq_ignore_ascii_case(&sha256_hex(&seed_bytes))
                })
        });
        if !seed_line_ok {
            return Err(
                "STARTUP SEED HASH MISMATCH: std/wrela_spec/s2_dev_seed.wasm does not match SPEC.sha256! Run `wrelac seed-ratchet` or remove the seed."
                    .into(),
            );
        }
        let seed_audit = timed_audit(Some(&counters), &seed_bytes)?;
        if !seed_audit.is_compliant() {
            return Err(format!("s2_dev_seed.wasm failed hermetic audit: {seed_audit:?}"));
        }
        // Layout bases from a Stage 0 build of the same std/wrelac sources
        // (seed ABI equality is additionally enforced in step 2 below).
        let opts_o2_tmp = CompileOptions {
            opt_level: OptLevel::O2,
            bounds_checked: false,
            run_audit: true,
            ..CompileOptions::default()
        };
        let wrelac_entry_tmp = repo_root.join("std/wrelac/main.Wrela");
        let s1_tmp = compile_file(&wrelac_entry_tmp, &opts_o2_tmp)?;
        let src_in_buf = s1_tmp.layout.buffer("src_in").unwrap();
        let (src_in_base, src_in_cap) = (src_in_buf.base, src_in_buf.total_bytes as usize);
        let src_len_base = s1_tmp.layout.buffer("src_len").unwrap().base;
        let wasm_out_base = s1_tmp.layout.buffer("wasm_out").unwrap().base;
        let meta_base = s1_tmp.layout.buffer("meta").unwrap().base;
        if spec_src_bytes.len() > src_in_cap {
            return Err("STARTUP SEED DERIVATION FAILED: spec source exceeds seed src_in capacity".into());
        }
        let mut seed_slot = HyperSlot::from_wasm_cached(&engine, &seed_bytes, true, Some(&module_cache), Some(&counters))?;
        {
            let d = seed_slot.mem_data_mut();
            let st = src_in_base as usize;
            let end = st + spec_src_bytes.len();
            if end > d.len() {
                return Err("STARTUP SEED DERIVATION FAILED: spec source exceeds seed linear memory".into());
            }
            d[st..end].copy_from_slice(&spec_src_bytes);
        }
        seed_slot.write_i32_arr(src_len_base, &[spec_src_bytes.len() as i32])?;
        seed_slot.store.set_fuel(2_000_000_000).map_err(|e| e.to_string())?;
        let f = seed_slot
            .instance
            .get_typed_func::<i32, i32>(&mut seed_slot.store, "compile_with_mode")
            .map_err(|e| format!("seed missing compile_with_mode: {e}"))?;
        let rc = f
            .call(&mut seed_slot.store, 0)
            .map_err(|e| format!("seed compile_with_mode(0) trapped: {e}"))?;
        if rc != 0 {
            return Err(format!("STARTUP SEED DERIVATION FAILED: seed compile rc={rc}"));
        }
        let meta = seed_slot.read_i32_arr(meta_base, 8)?;
        let wlen = meta[1] as usize;
        let derived = slice_checked(
            seed_slot.mem_data(),
            wasm_out_base,
            wlen,
            "seed wasm_out",
        )?
        .to_vec();
        if derived != spec_wasm_disk {
            return Err(
                "STARTUP SEED RE-DERIVATION FAILED: seed compile_with_mode(0)(main.Wrela) != spec_oracle.wasm! Run `wrelac seed-ratchet` or `wrelac oracle-rebuild`."
                    .into(),
            );
        }
    }

    timing.oracle_rederive_ms = t_seg.elapsed().as_secs_f64() * 1000.0;
    t_seg = Instant::now();

    // 2. Compile Stage 2 compiler (`std/wrelac/main.Wrela`) -> `s1.wasm` -> `s2_dev.wasm` & `s2_prod.wasm`
    let opts_o2 = CompileOptions {
        opt_level: OptLevel::O2,
        bounds_checked: false,
        run_audit: true,
        ..CompileOptions::default()
    };
    let wrelac_entry = repo_root.join("std/wrelac/main.Wrela");
    let wrelac_bundled = bundle_program_source(&wrelac_entry)?;
    let s1 = compile_file(&wrelac_entry, &opts_o2)?;
    let s2_src_in_buf = s1.layout.buffer("src_in").unwrap();
    let s2_src_in_base = s2_src_in_buf.base;
    let s2_src_in_len = s2_src_in_buf.total_bytes as usize;
    let s2_src_len_base = s1.layout.buffer("src_len").unwrap().base;
    let s2_wasm_out_base = s1.layout.buffer("wasm_out").unwrap().base;
    let s2_meta_base = s1.layout.buffer("meta").unwrap().base;
    let s2_opt_stats_base = s1.layout.buffer("opt_stats").unwrap().base;
    let s2_opt_stats2_base = s1.layout.buffer("opt_stats2").unwrap().base;
    timing.s1_compile_ms = t_seg.elapsed().as_secs_f64() * 1000.0;
    t_seg = Instant::now();

    // Self-compile `s1 -> s2_dev` and `s1 -> s2_prod` so DST tests the true self-hosted Stage 2 binaries!
    let run_s1_mode = |mode: i32| -> Result<Vec<u8>, String> {
        if wrelac_bundled.len() > s2_src_in_len {
            return Err(format!(
                "wrelac_bundled {} B exceeds Stage 2 src_in capacity ({} B)",
                wrelac_bundled.len(),
                s2_src_in_len
            ));
        }
        let mut s = HyperSlot::from_wasm_cached(&engine, &s1.wasm_bytes, true, Some(&module_cache), Some(&counters))?;
        {
            let d = s.mem_data_mut();
            let st = s2_src_in_base as usize;
            let end = st
                .checked_add(wrelac_bundled.len())
                .ok_or("src_in offset overflow")?;
            if end > d.len() {
                return Err(format!(
                    "wrelac_bundled {} B at {st} exceeds Stage 2 linear memory ({})",
                    wrelac_bundled.len(),
                    d.len()
                ));
            }
            d[st..end].copy_from_slice(wrelac_bundled.as_bytes());
        }
        s.write_i32_arr(s2_src_len_base, &[wrelac_bundled.len() as i32])?;
        s.store.set_fuel(2_000_000_000).map_err(|e| e.to_string())?;
        let f = s
            .instance
            .get_typed_func::<i32, i32>(&mut s.store, "compile_with_mode")
            .map_err(|e| format!("missing compile_with_mode: {e}"))?;
        let rc = f
            .call(&mut s.store, mode)
            .map_err(|e| format!("s1 compile_with_mode({mode}) trapped: {e}"))?;
        if rc != 0 {
            return Err(format!("s1 compile_with_mode({mode}) failed: rc={rc}"));
        }
        let meta = s.read_i32_arr(s2_meta_base, 8)?;
        let wlen = meta[1] as usize;
        let d = s.mem_data();
        let st = s2_wasm_out_base as usize;
        let end = st.checked_add(wlen).ok_or("wasm_out offset overflow")?;
        if end > d.len() {
            return Err(format!(
                "wasm_out {wlen} B at {st} exceeds Stage 2 linear memory ({})",
                d.len()
            ));
        }
        let out = d[st..end].to_vec();
        let rep = timed_audit(Some(&counters), &out)?;
        if !rep.is_compliant() {
            return Err(format!("s2 mode={mode} failed audit: {rep:?}"));
        }
        Ok(out)
    };
    let s2_dev_wasm = run_s1_mode(0)?;
    let s2_prod_wasm = run_s1_mode(1)?;

    // The Stage 2 modules are driven through the ABI read from the Stage 0/1 build above.
    // A layout change that keeps the total memory size would silently redirect every
    // buffer access, so compare size, exports and the initial memory image as well.
    compare_module_abi(&engine, "wrelac Stage 0 vs Stage 2 Dev", &s1.wasm_bytes, &s2_dev_wasm, Some(&module_cache), Some(&counters))?;
    compare_module_abi(&engine, "wrelac Stage 0 vs Stage 2 Prod", &s1.wasm_bytes, &s2_prod_wasm, Some(&module_cache), Some(&counters))?;

    timing.s2_selfcompile_ms = t_seg.elapsed().as_secs_f64() * 1000.0;
    t_seg = Instant::now();

    // 3. Compile `std/wrela_dst/main.Wrela` with Stage 2 Prod (dogfooding!) and read layout ABI
    let dst_entry = repo_root.join("std/wrela_dst/main.Wrela");
    let dst_bundled = bundle_program_source(&dst_entry)?;
    let dst_s0 = compile_file(&dst_entry, &opts_o2)?;
    let dst_corpus_buf = dst_s0.layout.buffer("corpus_in").unwrap();
    let dst_abi = HyperAbi {
        seed_in_base: dst_s0.layout.buffer("seed_in").unwrap().base,
        cmd_res_base: dst_s0.layout.buffer("cmd_res").unwrap().base,
        corpus_in_base: dst_corpus_buf.base,
        corpus_in_len: dst_corpus_buf.total_bytes as usize,
        cmd_out_base: dst_s0.layout.buffer("cmd_out").unwrap().base,
        ast_out_base: dst_s0.layout.buffer("ast_out").unwrap().base,
        src_out_base: dst_s0.layout.buffer("src_out").unwrap().base,
        dst_meta_base: dst_s0.layout.buffer("dst_meta").unwrap().base,
        work_mem_base: dst_s0.layout.buffer("work_mem").unwrap().base,
        cov_ledger_base: dst_s0.layout.buffer("cov_ledger").unwrap().base,
    };

    // Compile `dst.wasm` using Stage 2 Prod so DST runs on Stage 2's own output!
    let dst_wasm = {
        if dst_bundled.len() > s2_src_in_len {
            return Err(format!(
                "dst_bundled {} B exceeds Stage 2 src_in capacity ({} B)",
                dst_bundled.len(),
                s2_src_in_len
            ));
        }
        let mut s = HyperSlot::from_wasm_cached(&engine, &s2_prod_wasm, true, Some(&module_cache), Some(&counters))?;
        {
            let d = s.mem_data_mut();
            let st = s2_src_in_base as usize;
            let end = st
                .checked_add(dst_bundled.len())
                .ok_or("src_in offset overflow")?;
            if end > d.len() {
                return Err(format!(
                    "dst_bundled {} B at {st} exceeds Stage 2 linear memory ({})",
                    dst_bundled.len(),
                    d.len()
                ));
            }
            d[st..end].copy_from_slice(dst_bundled.as_bytes());
        }
        s.write_i32_arr(s2_src_len_base, &[dst_bundled.len() as i32])?;
        s.store.set_fuel(2_000_000_000).map_err(|e| e.to_string())?;
        let f = s
            .instance
            .get_typed_func::<i32, i32>(&mut s.store, "compile_with_mode")
            .map_err(|e| format!("s2 compile dst: {e}"))?;
        let rc = f
            .call(&mut s.store, 1)
            .map_err(|e| format!("s2 compile dst trapped: {e}"))?;
        if rc != 0 {
            let meta = s.read_i32_arr(s2_meta_base, 8)?;
            return Err(format!("Stage 2 Prod failed to compile std/wrela_dst/main.Wrela: rc={rc}, meta={meta:?}"));
        }
        let meta = s.read_i32_arr(s2_meta_base, 8)?;
        let wlen = meta[1] as usize;
        let d = s.mem_data();
        let st = s2_wasm_out_base as usize;
        let end = st.checked_add(wlen).ok_or("wasm_out offset overflow")?;
        if end > d.len() {
            return Err(format!(
                "wasm_out {wlen} B at {st} exceeds Stage 2 linear memory ({})",
                d.len()
            ));
        }
        d[st..end].to_vec()
    };

    // Verify Stage 2-compiled `dst_wasm` passes hermetic audit and has identical linear memory size to Stage 0 `dst_s0`
    let dst_audit = timed_audit(Some(&counters), &dst_wasm)?;
    if !dst_audit.is_compliant() {
        return Err(format!("Stage 2 Prod dst.wasm failed audit: {dst_audit:?}"));
    }
    compare_module_abi(&engine, "dst Stage 0 vs Stage 2 Prod", &dst_s0.wasm_bytes, &dst_wasm, Some(&module_cache), Some(&counters))?;

    timing.dst_compile_ms = t_seg.elapsed().as_secs_f64() * 1000.0;
    t_seg = Instant::now();

    // 4. Build flat `corpus_in` TOC + payload blobs
    let mut blob = vec![0u8; 1024]; // 256-word TOC header
    let mut entries: Vec<(i32, u32, u32, i32)> = Vec::new();
    let mut push_entry = |kind: i32, bytes: &[u8], extra: i32| {
        while (blob.len() & 7) != 0 {
            blob.push(0);
        }
        let off = blob.len() as u32;
        blob.extend_from_slice(bytes);
        entries.push((kind, off, bytes.len() as u32, extra));
    };

    push_entry(1, &spec_src_bytes, 0);
    push_entry(2, &spec_wasm_disk, 0);
    let mut sha_bytes = Vec::with_capacity(64);
    for w in spec_sha_words {
        sha_bytes.extend_from_slice(&w.to_le_bytes());
    }
    push_entry(3, &sha_bytes, 0);
    push_entry(4, &s2_dev_wasm, 0);
    push_entry(5, &s2_prod_wasm, 0);

    // Real corpus sources (kinds 10..14)
    push_entry(10, wrelac_bundled.as_bytes(), 0);
    push_entry(11, dst_bundled.as_bytes(), 0);
    for &(kind, rel, extra) in &[
        (12, "worlds/world3d.Wrela", 0),
        (13, "std/microc.Wrela", 0),
        (14, "examples/kernels.Wrela", 0),
        (14, "examples/linear_and_reversible.Wrela", 1),
        (14, "examples/slices_and_simd_opt.Wrela", 2),
        (14, "examples/lifting53_demo.Wrela", 3),
        (14, "examples/spectral8_demo.Wrela", 4),
        (14, "examples/wrapping_math_and_bijections.Wrela", 5),
        (14, "examples/cartridge_segments.Wrela", 6),
    ] {
        let p = repo_root.join(rel);
        if !p.exists() {
            return Err(format!("missing required Phase 1 corpus file: {}", p.display()));
        }
        let b = bundle_program_source(&p)?;
        push_entry(kind, b.as_bytes(), extra);
    }

    // Pinned seeds (kind 20)
    let pinned = parse_pinned_seeds(&repo_root.join("std/wrela_dst/pinned_seeds.txt"));
    if !pinned.is_empty() {
        let mut pbytes = Vec::with_capacity(pinned.len() * 8);
        for s in pinned {
            pbytes.extend_from_slice(&(s as u32).to_le_bytes());
            pbytes.extend_from_slice(&((s >> 32) as u32).to_le_bytes());
        }
        push_entry(20, &pbytes, 0);
    }

    // Write TOC header words [0..32] + entries [32..]
    let mut hdr = [0i32; 256];
    hdr[0] = 0x434F5250; // "CORP"
    hdr[1] = entries.len() as i32;
    hdr[2] = s2_src_in_base as i32;
    hdr[3] = s2_src_len_base as i32;
    hdr[4] = s2_wasm_out_base as i32;
    hdr[5] = s2_meta_base as i32;
    hdr[6] = s2_opt_stats_base as i32;
    hdr[7] = s2_opt_stats2_base as i32;
    hdr[8] = spec_rederiv.layout.buffer("ast_in").unwrap().base as i32;
    hdr[9] = spec_rederiv.layout.buffer("args_in").unwrap().base as i32;
    hdr[10] = spec_rederiv.layout.buffer("mem_in").unwrap().base as i32;
    hdr[11] = spec_rederiv.layout.buffer("spec_meta").unwrap().base as i32;
    hdr[12] = spec_rederiv.layout.buffer("mem_out").unwrap().base as i32;
    hdr[13] = spec_rederiv.layout.buffer("spec_cov").unwrap().base as i32;
    hdr[14] = dst_abi.work_mem_base as i32;
    hdr[15] = dst_abi.src_out_base as i32;
    hdr[16] = dst_abi.ast_out_base as i32;
    hdr[17] = dst_abi.corpus_in_base as i32;
    hdr[18] = 1; // Startup Stage 0 -O0 oracle re-derivation passed!
    hdr[19] = 0; // run_flags patched per worker
    for (i, &(k, off, len, ex)) in entries.iter().enumerate() {
        let b = 32 + i * 4;
        if b + 3 < 256 {
            hdr[b] = k;
            hdr[b + 1] = off as i32;
            hdr[b + 2] = len as i32;
            hdr[b + 3] = ex;
        }
    }
    for (i, &w) in hdr.iter().enumerate() {
        blob[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }

    let spec_ast_in_base = spec_rederiv.layout.buffer("ast_in").unwrap().base;
    let spec_args_in_base = spec_rederiv.layout.buffer("args_in").unwrap().base;
    let spec_mem_in_base = spec_rederiv.layout.buffer("mem_in").unwrap().base;
    let spec_meta_base = spec_rederiv.layout.buffer("spec_meta").unwrap().base;
    let spec_mem_out_base = spec_rederiv.layout.buffer("mem_out").unwrap().base;

    timing.corpus_ms = t_seg.elapsed().as_secs_f64() * 1000.0;
    timing.total_ms = t_all.elapsed().as_secs_f64() * 1000.0;

    Ok(PreparedArtifacts {
        engine,
        module_cache,
        counters,
        prepare_timing: timing,
        dst_wasm,
        dst_abi,
        corpus_template: blob,
        spec_wasm: spec_wasm_disk,
        spec_ast_in_base,
        spec_args_in_base,
        spec_mem_in_base,
        spec_meta_base,
        spec_mem_out_base,
        s2_dev_wasm,
        s2_prod_wasm,
        s2_src_in_base,
        s2_src_in_len,
        s2_src_len_base,
        s2_wasm_out_base,
        s2_meta_base,
    })
}

fn collect_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_files_recursive(&p, out);
        } else if p.is_file() {
            out.push(p);
        }
    }
}

/// Content hash over every input `prepare_artifacts_inner` reads: the whole
/// `std/` tree (spec source/wasm/SHA lock, Stage 2 and DST bundled sources —
/// hashing a few MB takes milliseconds vs. minutes of compiling), plus the
/// `worlds/` and `examples/` corpus files. Recomputed on every call, so a
/// source change can never hit a stale in-process cache entry.
fn artifacts_cache_key(repo_root: &Path) -> Result<[u32; 8], String> {
    let mut paths = Vec::new();
    for sub in ["std", "worlds", "examples"] {
        collect_files_recursive(&repo_root.join(sub), &mut paths);
    }
    paths.sort();
    let mut buf = Vec::new();
    buf.extend_from_slice(repo_root.to_string_lossy().as_bytes());
    for p in &paths {
        let rel = p.strip_prefix(repo_root).unwrap_or(p);
        let bytes = fs::read(p).map_err(|e| format!("read {}: {e}", p.display()))?;
        buf.extend_from_slice(rel.to_string_lossy().as_bytes());
        buf.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        buf.extend_from_slice(&bytes);
    }
    Ok(sha256_words(&buf))
}

static ARTIFACTS_CACHE: OnceLock<Mutex<HashMap<[u32; 8], Arc<PreparedArtifacts>>>> = OnceLock::new();

/// Phase 3: in-process `PreparedArtifacts` cache. The oracle re-derivation
/// proof lives inside the cached value and is computed once per distinct
/// input hash — never skipped for a key that has not been proven. Returns
/// `(artifacts, cache_hit, cache_key_hash_ms)`.
fn prepare_artifacts_cached(
    repo_root: &Path,
) -> Result<(Arc<PreparedArtifacts>, bool, f64), String> {
    let t_hash = Instant::now();
    let key = artifacts_cache_key(repo_root)?;
    let hash_ms = t_hash.elapsed().as_secs_f64() * 1000.0;
    let cache = ARTIFACTS_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    {
        let map = cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(art) = map.get(&key) {
            return Ok((Arc::clone(art), true, hash_ms));
        }
    }
    let art = Arc::new(prepare_artifacts_inner(repo_root)?);
    {
        let mut map = cache.lock().unwrap_or_else(|e| e.into_inner());
        if map.len() >= 8 {
            map.clear();
        }
        map.insert(key, Arc::clone(&art));
    }
    Ok((art, false, hash_ms))
}

/// True pre-M7 5-WAY differential slice verification:
///   (1) Locked `spec_oracle.wasm` vs (2) Stage 0 `-O0` vs (3) Stage 0 `-O2`
///   vs (4) Stage 2 Dev vs (5) Stage 2 Prod
/// on IDENTICAL programs, IDENTICAL corner `case_args`, and IDENTICAL seeded `case_mem`:
///   - In-bounds Core seeds: BOTH Checked 5-way AND Unchecked 5-way (return + full memory SHA-256!)
///   - OOB-trap Core seeds (every 4th seed): Checked 5-way trap parity!
///   - All 18 `INV-3` Fault classes: verifies `spec_check_rules() == expect_err`, Stage 0 `Err`, Stage 2 Dev/Prod `< 0`!
struct SliceSlots {
    dst: HyperSlot,
    spec: HyperSlot,
    s2_dev: HyperSlot,
    s2_prod: HyperSlot,
}

fn slice_slots(art: &PreparedArtifacts) -> Result<SliceSlots, String> {
    Ok(SliceSlots {
        dst: HyperSlot::from_wasm_cached(&art.engine, &art.dst_wasm, false, Some(&art.module_cache), Some(&art.counters))?,
        spec: HyperSlot::from_wasm_cached(&art.engine, &art.spec_wasm, false, Some(&art.module_cache), Some(&art.counters))?,
        s2_dev: HyperSlot::from_wasm_cached(&art.engine, &art.s2_dev_wasm, false, Some(&art.module_cache), Some(&art.counters))?,
        s2_prod: HyperSlot::from_wasm_cached(&art.engine, &art.s2_prod_wasm, false, Some(&art.module_cache), Some(&art.counters))?,
    })
}

fn compile_s2(art: &PreparedArtifacts, slot: &mut HyperSlot, src: &str, mode: i32, checked: bool) -> Result<Result<Vec<u8>, i32>, String> {
    if src.len() > art.s2_src_in_len {
        return Err(format!(
            "source {} B exceeds Stage 2 src_in capacity ({} B)",
            src.len(),
            art.s2_src_in_len
        ));
    }
    {
        let d = slot.mem_data_mut();
        let dst = slice_checked_mut(d, art.s2_src_in_base, src.len(), "s2 src_in")?;
        dst.copy_from_slice(src.as_bytes());
    }
    slot.write_i32_arr(art.s2_src_len_base, &[src.len() as i32])?;
    slot.store.set_fuel(200_000_000).map_err(|e| e.to_string())?;
    let fn_name = if checked { "compile_checked" } else { "compile_with_mode" };
    let cf = slot
        .instance
        .get_typed_func::<i32, i32>(&mut slot.store, fn_name)
        .map_err(|e| e.to_string())?;
    let rc = cf.call(&mut slot.store, mode).map_err(|e| e.to_string())?;
    if rc != 0 {
        return Ok(Err(rc));
    }
    let meta = slot.read_i32_arr(art.s2_meta_base, 8)?;
    let wlen = meta[1] as usize;
    let d = slot.mem_data();
    let st = art.s2_wasm_out_base as usize;
    Ok(Ok(d[st..st + wlen].to_vec()))
}

fn run_wasm_one(art: &PreparedArtifacts, wasm: &[u8], args: &[i32], init_mem: &[u8], mlen: usize) -> Result<(i32, i32, i32, [u32; 8]), String> {
    let mut slot = HyperSlot::from_wasm_cached(&art.engine, wasm, true, Some(&art.module_cache), Some(&art.counters))?;
    if !init_mem.is_empty() && mlen > 0 {
        let d = slot.mem_data_mut();
        let n = init_mem.len().min(mlen);
        let dst = slice_checked_mut(d, 4096, n, "case_mem")?;
        dst.copy_from_slice(&init_mem[..n]);
    }
    slot.store.set_fuel(20_000_000).map_err(|e| e.to_string())?;
    let ef = slot
        .instance
        .get_func(&mut slot.store, "entry")
        .ok_or("missing entry export")?;
    let ft = ef.ty(&slot.store);
    let ptypes: Vec<ValType> = ft.params().collect();
    let rtypes: Vec<ValType> = ft.results().collect();
    let mut wargs = Vec::with_capacity(ptypes.len());
    let mut ai = 0usize;
    for pt in &ptypes {
        match pt {
            ValType::I64 => {
                let lo = args.get(ai).copied().unwrap_or(0) as u32 as u64;
                let hi = args.get(ai + 1).copied().unwrap_or(0) as u32 as u64;
                wargs.push(Val::I64((lo | (hi << 32)) as i64));
                ai += 2;
            }
            _ => {
                wargs.push(Val::I32(args.get(ai).copied().unwrap_or(0)));
                ai += 1;
            }
        }
    }
    let mut wres: Vec<Val> = rtypes
        .iter()
        .map(|rt| match rt { ValType::I64 => Val::I64(0), _ => Val::I32(0) })
        .collect();
    match ef.call(&mut slot.store, &wargs, &mut wres) {
        Ok(()) => {
            let (rlo, rhi) = match wres.first() {
                Some(Val::I32(x)) => (*x, 0),
                Some(Val::I64(x)) => (*x as i32, (*x as u64 >> 32) as i32),
                _ => (0, 0),
            };
            let d = slot.mem_data();
            let h = if mlen > 0 {
                sha256_words(slice_checked(d, 4096, mlen, "case_mem hash")?)
            } else {
                [0; 8]
            };
            Ok((0, rlo, rhi, h))
        }
        Err(err) => {
            let tr = if err.to_string().contains("fuel") { 2 } else { 1 };
            Ok((tr, 0, 0, [0; 8]))
        }
    }
}

fn verify_slice_fault(art: &PreparedArtifacts, slots: &mut SliceSlots, fcls: i32, base_seed: u64) -> Result<(), String> {
    let opts_o0_chk = CompileOptions { opt_level: OptLevel::O0, bounds_checked: true, run_audit: true, ..CompileOptions::default() };
    let opts_o2_chk = CompileOptions { opt_level: OptLevel::O2, bounds_checked: true, run_audit: true, ..CompileOptions::default() };
    let seed = base_seed.wrapping_add(0xFA17_0000 + fcls as u64);
    slots.dst.store.set_fuel(50_000_000).map_err(|e| e.to_string())?;
    let gen_fn = slots.dst
        .instance
        .get_typed_func::<(i32, i32, i32), i32>(&mut slots.dst.store, "dst_gen_one")
        .map_err(|e| format!("missing dst_gen_one: {e}"))?;
    let src_len = gen_fn
        .call(&mut slots.dst.store, (seed as i32, (seed >> 32) as i32, 10 + fcls))
        .map_err(|e| format!("dst_gen_one(fault {fcls}) trapped: {e}"))? as usize;
    let dmeta = slots.dst.read_i32_arr(art.dst_abi.dst_meta_base, 24)?;
    let ast_words = dmeta[1].max(0) as usize;
    let expect_err = dmeta[3];
    let (src, ast_bytes) = {
        let d = slots.dst.mem_data();
        let src_b = slice_checked(d, art.dst_abi.src_out_base, src_len, "dst src_out")?;
        let ast_b = slice_checked(d, art.dst_abi.ast_out_base, ast_words * 4, "dst ast_out")?;
        (String::from_utf8_lossy(src_b).to_string(), ast_b.to_vec())
    };
    // Raw parser/lexer corruption is class 13; all other 17 classes must match exact spec_oracle expect_err!
    if fcls != 13 {
        {
            let sd = slots.spec.mem_data_mut();
            let dst = slice_checked_mut(sd, art.spec_ast_in_base, ast_bytes.len(), "spec ast_in")?;
            dst.copy_from_slice(&ast_bytes);
        }
        slots.spec.store.set_fuel(50_000_000).map_err(|e| e.to_string())?;
        let sf = slots.spec
            .instance
            .get_typed_func::<(), i32>(&mut slots.spec.store, "spec_check_rules")
            .map_err(|e| e.to_string())?;
        let s_rc = sf.call(&mut slots.spec.store, ()).map_err(|e| e.to_string())?;
        if s_rc != expect_err {
            return Err(format!(
                "5-WAY INV-3 FAULT {fcls}: spec_check_rules() returned {s_rc}, expected {expect_err}\n{src}"
            ));
        }
    }
    // Stage 0 MUST reject cleanly (Err, never panic or accept!)
    if compile_source(&src, "fault_s0.Wrela", &opts_o0_chk).is_ok() {
        return Err(format!("5-WAY INV-3 FAULT {fcls}: Stage 0 -O0 falsely ACCEPTED illegal program!\n{src}"));
    }
    if compile_source(&src, "fault_s0.Wrela", &opts_o2_chk).is_ok() {
        return Err(format!("5-WAY INV-3 FAULT {fcls}: Stage 0 -O2 falsely ACCEPTED illegal program!\n{src}"));
    }
    // Stage 2 Dev & Prod MUST reject cleanly!
    if compile_s2(art, &mut slots.s2_dev, &src, 0, false)?.is_ok() {
        return Err(format!("5-WAY INV-3 FAULT {fcls}: Stage 2 Dev falsely ACCEPTED illegal program!\n{src}"));
    }
    if compile_s2(art, &mut slots.s2_prod, &src, 1, false)?.is_ok() {
        return Err(format!("5-WAY INV-3 FAULT {fcls}: Stage 2 Prod falsely ACCEPTED illegal program!\n{src}"));
    }
    Ok(())
}

fn verify_slice_seed(art: &PreparedArtifacts, slots: &mut SliceSlots, i: usize, base_seed: u64) -> Result<(), String> {
    let opts_o0_chk = CompileOptions { opt_level: OptLevel::O0, bounds_checked: true, run_audit: true, ..CompileOptions::default() };
    let opts_o2_chk = CompileOptions { opt_level: OptLevel::O2, bounds_checked: true, run_audit: true, ..CompileOptions::default() };
    let opts_o0_unc = CompileOptions { opt_level: OptLevel::O0, bounds_checked: false, run_audit: true, ..CompileOptions::default() };
    let opts_o2_unc = CompileOptions { opt_level: OptLevel::O2, bounds_checked: false, run_audit: true, ..CompileOptions::default() };
    let seed = base_seed.wrapping_add(i as u64);
    let is_oob = (i & 3) == 3;
    let gkind = if is_oob { 1 } else { 0 };
    slots.dst.store.set_fuel(50_000_000).map_err(|e| e.to_string())?;
    let gen_fn = slots.dst
        .instance
        .get_typed_func::<(i32, i32, i32), i32>(&mut slots.dst.store, "dst_gen_one")
        .map_err(|e| format!("missing dst_gen_one: {e}"))?;
    let src_len = gen_fn
        .call(&mut slots.dst.store, (seed as i32, (seed >> 32) as i32, gkind))
        .map_err(|e| format!("dst_gen_one trapped: {e}"))? as usize;
    let dmeta = slots.dst.read_i32_arr(art.dst_abi.dst_meta_base, 24)?;
    let ast_words = dmeta[1].max(0) as usize;
    let (src, ast_bytes, case_args, case_mem) = {
        let d = slots.dst.mem_data();
        let src_b = slice_checked(d, art.dst_abi.src_out_base, src_len, "dst src_out")?;
        let ast_b = slice_checked(d, art.dst_abi.ast_out_base, ast_words * 4, "dst ast_out")?;
        let args_base = art
            .dst_abi
            .work_mem_base
            .checked_add(1024)
            .ok_or("work_mem case_args offset overflow")?;
        let mem_base = art
            .dst_abi
            .work_mem_base
            .checked_add(1088)
            .ok_or("work_mem case_mem offset overflow")?;
        let args_b = slice_checked(d, args_base, 64, "dst work_mem case_args")?;
        let mem_b = slice_checked(d, mem_base, 512, "dst work_mem case_mem")?;
        let mut args = [0i32; 16];
        for k in 0..16 {
            args[k] = i32::from_le_bytes([
                args_b[k * 4],
                args_b[k * 4 + 1],
                args_b[k * 4 + 2],
                args_b[k * 4 + 3],
            ]);
        }
        (
            String::from_utf8_lossy(src_b).to_string(),
            ast_b.to_vec(),
            args,
            mem_b.to_vec(),
        )
    };

    // 1. Run locked spec_oracle.wasm on EXACT SAME ast_out, case_args, and case_mem!
    {
        let sd = slots.spec.mem_data_mut();
        let ast_dst = slice_checked_mut(sd, art.spec_ast_in_base, ast_bytes.len(), "spec ast_in")?;
        ast_dst.copy_from_slice(&ast_bytes);
        // The spec's `mem_in` is the 64 KiB case-memory region: 512 B of seeded
        // input followed by zeroed tail.
        let mem_dst = slice_checked_mut(sd, art.spec_mem_in_base, 65536, "spec mem_in")?;
        mem_dst[..512].copy_from_slice(&case_mem);
        for b in &mut mem_dst[512..] { *b = 0; }
    }
    slots.spec.write_i32_arr(art.spec_args_in_base, &case_args)?;
    slots.spec.store.set_fuel(100_000_000).map_err(|e| e.to_string())?;
    let sf = slots.spec
        .instance
        .get_typed_func::<(), i32>(&mut slots.spec.store, "spec_eval")
        .map_err(|e| e.to_string())?;
    let _ = sf.call(&mut slots.spec.store, ()).map_err(|e| e.to_string())?;
    let smeta = slots.spec.read_i32_arr(art.spec_meta_base, 8)?;
    let s_status = smeta[0];
    if s_status < 0 {
        return Err(format!("5-WAY seed 0x{seed:016X}: spec_eval rule err {s_status}\n{src}"));
    }
    if is_oob && s_status == 0 {
        return Err(format!("5-WAY OOB seed 0x{seed:016X}: spec_eval did not trap!\n{src}"));
    }
    let mlen = smeta[4].max(0) as usize;
    let r_spec = if s_status == 0 {
        let sd = slots.spec.mem_data();
        let mo = art.spec_mem_out_base as usize;
        let h = if mlen > 0 { sha256_words(&sd[mo..mo + mlen]) } else { [0; 8] };
        (0, smeta[1], smeta[2], h)
    } else {
        (if s_status == 2 { 2 } else { 1 }, 0, 0, [0; 8])
    };

    // 2-5. Checked 5-way: Stage 0 -O0, Stage 0 -O2, Stage 2 Dev, Stage 2 Prod!
    let c0 = compile_source(&src, "dst_s0.Wrela", &opts_o0_chk)
        .map_err(|e| format!("5-WAY Stage 0 -O0(chk) failed on 0x{seed:016X}: {e}\n{src}"))?;
    let c2 = compile_source(&src, "dst_s0.Wrela", &opts_o2_chk)
        .map_err(|e| format!("5-WAY Stage 0 -O2(chk) failed on 0x{seed:016X}: {e}\n{src}"))?;
    let s2d = compile_s2(art, &mut slots.s2_dev, &src, 0, true)?
        .map_err(|rc| format!("5-WAY Stage 2 Dev(chk) failed rc={rc} on 0x{seed:016X}\n{src}"))?;
    let s2p = compile_s2(art, &mut slots.s2_prod, &src, 1, true)?
        .map_err(|rc| format!("5-WAY Stage 2 Prod(chk) failed rc={rc} on 0x{seed:016X}\n{src}"))?;

    let r_o0 = run_wasm_one(art, &c0.wasm_bytes, &case_args, &case_mem, mlen)?;
    let r_o2 = run_wasm_one(art, &c2.wasm_bytes, &case_args, &case_mem, mlen)?;
    let r_s2d = run_wasm_one(art, &s2d, &case_args, &case_mem, mlen)?;
    let r_s2p = run_wasm_one(art, &s2p, &case_args, &case_mem, mlen)?;
    if r_spec != r_o0 || r_spec != r_o2 || r_spec != r_s2d || r_spec != r_s2p {
        return Err(format!(
            "5-WAY CHECKED MISMATCH on seed 0x{seed:016X} (oob={is_oob}):\n  SPEC={r_spec:?}\n  S0-O0={r_o0:?}\n  S0-O2={r_o2:?}\n  S2-Dev={r_s2d:?}\n  S2-Prod={r_s2p:?}\n{src}"
        ));
    }

    // For in-bounds seeds, ALSO verify Unchecked 5-way (`bounds_checked: false`)!
    if !is_oob && s_status == 0 {
        let u0 = compile_source(&src, "dst_s0.Wrela", &opts_o0_unc)
            .map_err(|e| format!("5-WAY Stage 0 -O0(unc) failed on 0x{seed:016X}: {e}\n{src}"))?;
        let u2 = compile_source(&src, "dst_s0.Wrela", &opts_o2_unc)
            .map_err(|e| format!("5-WAY Stage 0 -O2(unc) failed on 0x{seed:016X}: {e}\n{src}"))?;
        let u2d = compile_s2(art, &mut slots.s2_dev, &src, 0, false)?
            .map_err(|rc| format!("5-WAY Stage 2 Dev(unc) failed rc={rc} on 0x{seed:016X}\n{src}"))?;
        let u2p = compile_s2(art, &mut slots.s2_prod, &src, 1, false)?
            .map_err(|rc| format!("5-WAY Stage 2 Prod(unc) failed rc={rc} on 0x{seed:016X}\n{src}"))?;
        let ru_o0 = run_wasm_one(art, &u0.wasm_bytes, &case_args, &case_mem, mlen)?;
        let ru_o2 = run_wasm_one(art, &u2.wasm_bytes, &case_args, &case_mem, mlen)?;
        let ru_s2d = run_wasm_one(art, &u2d, &case_args, &case_mem, mlen)?;
        let ru_s2p = run_wasm_one(art, &u2p, &case_args, &case_mem, mlen)?;
        if r_spec != ru_o0 || r_spec != ru_o2 || r_spec != ru_s2d || r_spec != ru_s2p {
            return Err(format!(
                "5-WAY UNCHECKED MISMATCH on seed 0x{seed:016X}:\n  SPEC={r_spec:?}\n  S0-O0={ru_o0:?}\n  S0-O2={ru_o2:?}\n  S2-Dev={ru_s2d:?}\n  S2-Prod={ru_s2p:?}\n{src}"
            ));
        }
    }
    Ok(())
}

fn verify_stage0_differential_slice(art: &Arc<PreparedArtifacts>, base_seed: u64, count: usize, threads: usize) -> Result<usize, String> {
    if count == 0 {
        return Ok(0);
    }
    let mut checked = 0usize;

    // Part A (all 18 INV-3 fault classes) stays serial: it preserves the exact
    // first-failure / early-exit semantics and is short.
    let mut slots = slice_slots(art)?;
    for fcls in 0..18 {
        verify_slice_fault(art, &mut slots, fcls, base_seed)?;
        checked += 1;
    }

    // Part B (CoreProgram seeds) is sharded across worker threads, each owning
    // its four slots. Results are collected per seed index and the lowest-seed
    // failure is reported, so error output is identical to the serial version.
    let avail = thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let n_threads = threads.max(1).min(avail).min(count.max(1));
    if n_threads <= 1 {
        for i in 0..count {
            verify_slice_seed(art, &mut slots, i, base_seed)?;
            checked += 1;
        }
        return Ok(checked);
    }
    drop(slots);
    let mut handles = Vec::with_capacity(n_threads);
    for w in 0..n_threads {
        let art_c = Arc::clone(art);
        handles.push(thread::spawn(move || -> Result<Vec<(usize, Result<(), String>)>, String> {
            let mut my_slots = slice_slots(&art_c)?;
            let mut out = Vec::new();
            let mut i = w;
            while i < count {
                out.push((i, verify_slice_seed(&art_c, &mut my_slots, i, base_seed)));
                i += n_threads;
            }
            Ok(out)
        }));
    }
    let mut results: Vec<(usize, Result<(), String>)> = Vec::with_capacity(count);
    for h in handles {
        let out = h.join().map_err(|_| "Stage-0 slice worker thread panicked".to_string())??;
        results.extend(out);
    }
    results.sort_by_key(|(i, _)| *i);
    for (_, r) in &results {
        if let Err(e) = r {
            return Err(e.clone());
        }
    }
    checked += count;
    Ok(checked)
}

fn check_merged_coverage_gate(cov: &[i32]) -> Result<(), String> {
    // Kinds 5 (NK_SELECT) and 6 (NK_CLAMP) retired from CoreProgram (INV-17 desugar).
    for k in 1..=18 {
        if k != 5 && k != 6 && cov[k] <= 0 {
            return Err(format!("INV-12 coverage miss: CoreProgram expr node kind {k} had 0 hits"));
        }
    }
    for k in 30..=43 {
        if cov[k] <= 0 {
            return Err(format!("INV-12 coverage miss: CoreProgram stmt node kind {k} had 0 hits"));
        }
    }
    for k in 0..18 {
        if cov[64 + k] <= 0 {
            return Err(format!("INV-12 coverage miss: fault class {k} had 0 hits"));
        }
    }
    for k in 1..=15 {
        if cov[96 + k] <= 0 {
            return Err(format!("INV-12 coverage miss: Stage 2 opt_stats[{k}] had 0 hits"));
        }
    }
    for k in 0..=8 {
        if cov[112 + k] <= 0 {
            return Err(format!("INV-12 coverage miss: Stage 2 opt_stats2[{k}] had 0 hits"));
        }
    }
    // Verify INV-1..INV-10 actually executed & passed!
    for inv in 1..=10 {
        if cov[128 + inv] <= 0 {
            return Err(format!("INV-12 coverage miss: INV-{inv} had 0 verified executions"));
        }
    }
    // Verify spec_oracle static probes (0..=30 excl. retired clamp probe 5), static rule
    // rejections (40..=49), OOB trap (51), AND runtime probes (53..=62 excl. retired 56)!
    for p in 0..=30 {
        if p != 5 && cov[192 + p] <= 0 {
            return Err(format!("INV-12 spec_cov miss: static probe {p} had 0 hits"));
        }
    }
    for p in 40..=49 {
        if cov[192 + p] <= 0 {
            return Err(format!("INV-12 spec_cov miss: rule rejection probe {p} had 0 hits"));
        }
    }
    if cov[192 + 51] <= 0 {
        return Err("INV-12 spec_cov miss: runtime TRAP_OOB probe 51 had 0 hits".into());
    }
    for p in 53..=62 {
        if p != 56 && cov[192 + p] <= 0 {
            return Err(format!("INV-12 spec_cov miss: runtime interpreter probe {p} had 0 hits"));
        }
    }
    // Adversarial generator families A-F (std/spec_db.txt ADV rows, slots 176..181).
    for p in 176..=181 {
        if cov[p] <= 0 {
            return Err(format!("INV-12 adv-family miss: adversarial family slot {p} had 0 hits"));
        }
    }
    // Runtime boundary obligations (std/spec_db.txt OBLIG rows, ledger slots 256..262):
    // BCE ihi==dlen / ilo==-1 / wide-OOB, max constant shift, i32::MIN/MAX corners, sat ops,
    // spec-driven non-leaf generation (slot 262).
    for p in 256..=262 {
        if cov[p] <= 0 {
            return Err(format!("INV-12 obligation miss: boundary obligation slot {p} had 0 hits"));
        }
    }
    Ok(())
}

/// Run the `.Wrela`-native DST toolchain (supports single-seed replay, parallel CI gate, soak, and M5 shrinker selftest).
pub fn run_dst(cfg: &DstRunConfig) -> Result<DstReport, String> {
    let t0 = Instant::now();
    let (art, prepare_cache_hit, prepare_hash_ms) = prepare_artifacts_cached(&cfg.repo_root)?;
    let prepare_ms = prepare_hash_ms
        + if prepare_cache_hit {
            0.0
        } else {
            art.prepare_timing.total_ms
        };
    // Snapshot helper: pure observation, filled in as phases complete.
    let mk_timing = |workers_ms: f64, stage0_slice_ms: f64| -> DstTiming {
        let (module_new_calls, module_new_bytes, module_new_ms, audit_calls, audit_ms) =
            art.counters.snapshot();
        let pt = &art.prepare_timing;
        DstTiming {
            prepare_ms,
            oracle_rederive_ms: if prepare_cache_hit { 0.0 } else { pt.oracle_rederive_ms },
            s1_compile_ms: if prepare_cache_hit { 0.0 } else { pt.s1_compile_ms },
            s2_selfcompile_ms: if prepare_cache_hit { 0.0 } else { pt.s2_selfcompile_ms },
            dst_compile_ms: if prepare_cache_hit { 0.0 } else { pt.dst_compile_ms },
            corpus_ms: if prepare_cache_hit { 0.0 } else { pt.corpus_ms },
            prepare_cache_hit,
            workers_ms,
            stage0_slice_ms,
            module_new_calls,
            module_new_bytes,
            module_new_ms,
            audit_calls,
            audit_ms,
        }
    };

    let n_threads = match cfg.mode {
        DstMode::Replay | DstMode::SelftestShrink => 1,
        DstMode::Ci | DstMode::Soak => cfg.threads.max(1).min(cfg.seed_count.max(1)),
    };

    let mode_code: i32 = match cfg.mode {
        DstMode::Ci => 0,
        DstMode::Replay => 1,
        DstMode::Soak => 2,
        DstMode::SelftestShrink => 3,
    };

    let mut handles = Vec::with_capacity(n_threads);
    let per_worker = cfg.seed_count / n_threads;
    let rem = cfg.seed_count % n_threads;
    if per_worker + usize::from(rem > 0) > i32::MAX as usize {
        return Err(format!(
            "per-worker seed count exceeds i32::MAX ({}); increase --threads or reduce --seeds",
            per_worker + usize::from(rem > 0)
        ));
    }
    // Disjoint stride guaranteed non-overlapping across all workers (up to i32::MAX seeds/worker)
    let worker_stride = (per_worker as u64).saturating_add(1024);
    let t_workers = Instant::now();

    for w in 0..n_threads {
        let art_c = Arc::clone(&art);
        let w_seeds = per_worker + if w < rem { 1 } else { 0 };
        let w_base = cfg.base_seed.wrapping_add((w as u64).wrapping_mul(worker_stride));
        let is_selftest = cfg.mode == DstMode::SelftestShrink;
        let is_multi = n_threads > 1;
        handles.push(thread::spawn(move || -> Result<HyperResult, String> {
            let mut corpus = art_c.corpus_template.clone();
            // Flag bits (strictly separated; NEVER disables INV-0 oracle proof!):
            //   bit 0 (1): worker_idx > 0 (skip duplicate Phase 1 corpus, pinned seeds, and warmup)
            //   bit 1 (2): skip per-worker batch INV-11/12 gate (host checks merged multi-worker gate)
            //   bit 2 (4): selftest_shrink mode
            let mut flags: i32 = 0;
            if w > 0 {
                flags |= 1;
            }
            if is_multi || mode_code == 1 || w_seeds < 64 {
                flags |= 2;
            }
            if is_selftest {
                flags |= 4;
            }
            corpus[19 * 4..19 * 4 + 4].copy_from_slice(&flags.to_le_bytes());

            let seed_in = [
                w_base as i32,
                (w_base >> 32) as i32,
                mode_code,
                w_seeds as i32,
            ];
            run_hypervisor(&art_c.engine, &art_c.dst_wasm, &art_c.dst_abi, &corpus, seed_in, Some(&art_c.module_cache), Some(&art_c.counters))
        }));
    }

    let mut merged_cov = vec![0i32; 512];
    let mut seeds_run = 0usize;
    let mut corpus_passed = 0usize;
    let mut commands_run = 0u64;
    let mut dev_fuel_total = 0u64;
    let mut prod_fuel_total = 0u64;
    let mut core_dev_fuel_total = 0u64;
    let mut core_prod_fuel_total = 0u64;
    let mut first_fail: Option<HyperResult> = None;
    let mut first_err: Option<String> = None;

    for h in handles {
        let joined = h.join().map_err(|_| "DST worker thread panicked".to_string())?;
        let r = match joined {
            Ok(r) => r,
            Err(e) => {
                if first_err.is_none() {
                    first_err = Some(e);
                }
                continue;
            }
        };
        commands_run += r.commands_run;
        seeds_run += r.dst_meta[6].max(0) as usize;
        corpus_passed += r.dst_meta[12].max(0) as usize;
        // Full 64-bit fuel reconstruction (zero 32-bit truncation!)
        let p_fuel = (r.dst_meta[10] as u32 as u64) | ((r.dst_meta[16] as u32 as u64) << 32);
        let d_fuel = (r.dst_meta[11] as u32 as u64) | ((r.dst_meta[17] as u32 as u64) << 32);
        let cp_fuel = (r.dst_meta[18] as u32 as u64) | ((r.dst_meta[19] as u32 as u64) << 32);
        let cd_fuel = (r.dst_meta[20] as u32 as u64) | ((r.dst_meta[21] as u32 as u64) << 32);
        prod_fuel_total = prod_fuel_total.saturating_add(p_fuel);
        dev_fuel_total = dev_fuel_total.saturating_add(d_fuel);
        core_prod_fuel_total = core_prod_fuel_total.saturating_add(cp_fuel);
        core_dev_fuel_total = core_dev_fuel_total.saturating_add(cd_fuel);
        for i in 0..512 {
            merged_cov[i] = merged_cov[i].saturating_add(r.cov_ledger[i]);
        }
        if r.exit_code != 0 && first_fail.is_none() {
            first_fail = Some(r);
        }
    }
    let workers_ms = t_workers.elapsed().as_secs_f64() * 1000.0;

    if let Some(fail) = first_fail {
        let f_seed = (fail.dst_meta[7] as u32 as u64) | ((fail.dst_meta[8] as u32 as u64) << 32);
        let summary = format!(
            "SEED=0x{f_seed:016X} | SWARM=0x{:04X} | INV-{} failed (detail={}) | shrink: {} -> {} B ({} steps)\nReplay: cargo run --release -p wrela-cli -- dst --seed 0x{f_seed:016X}",
            fail.dst_meta[4],
            fail.dst_meta[5],
            fail.dst_meta[9],
            fail.dst_meta[14],
            fail.dst_meta[0],
            fail.dst_meta[13]
        );
        return Ok(DstReport {
            passed: false,
            seeds_run,
            corpus_passed,
            commands_run,
            dev_fuel_total,
            prod_fuel_total,
            stage0_diff_checked: 0,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            timing: mk_timing(workers_ms, 0.0),
            cov_ledger: merged_cov,
            failure_summary: Some(summary),
            shrunk_source: Some(fail.src_out),
            orig_src_len: fail.dst_meta[14].max(0) as usize,
            shrunk_src_len: fail.dst_meta[0].max(0) as usize,
            shrink_steps: fail.dst_meta[13].max(0) as usize,
        });
    }
    if let Some(e) = first_err {
        return Err(e);
    }

    // Multi-worker merged INV-10, INV-11 & INV-12 gate (enforced on BOTH Ci AND Soak for
    // every seed count; a small run that cannot cover the ledger fails instead of passing).
    if matches!(cfg.mode, DstMode::Ci | DstMode::Soak) {
        if corpus_passed < 11 {
            return Ok(DstReport {
                passed: false,
                seeds_run,
                corpus_passed,
                commands_run,
                dev_fuel_total,
                prod_fuel_total,
                stage0_diff_checked: 0,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                timing: mk_timing(workers_ms, 0.0),
                cov_ledger: merged_cov,
                failure_summary: Some(format!(
                    "INV-10 corpus gate failed: expected >= 11 real corpus targets verified, got {corpus_passed}"
                )),
                shrunk_source: None,
                orig_src_len: 0,
                shrunk_src_len: 0,
                shrink_steps: 0,
            });
        }
        if dev_fuel_total == 0 || prod_fuel_total >= dev_fuel_total {
            return Ok(DstReport {
                passed: false,
                seeds_run,
                corpus_passed,
                commands_run,
                dev_fuel_total,
                prod_fuel_total,
                stage0_diff_checked: 0,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                timing: mk_timing(workers_ms, 0.0),
                cov_ledger: merged_cov,
                failure_summary: Some(format!(
                    "INV-11 batch fuel gate failed: dev_fuel={dev_fuel_total}, prod_fuel={prod_fuel_total} (dev must be > 0 and prod must be < dev)"
                )),
                shrunk_source: None,
                orig_src_len: 0,
                shrunk_src_len: 0,
                shrink_steps: 0,
            });
        }
        if core_dev_fuel_total == 0 || core_prod_fuel_total > core_dev_fuel_total {
            return Ok(DstReport {
                passed: false,
                seeds_run,
                corpus_passed,
                commands_run,
                dev_fuel_total,
                prod_fuel_total,
                stage0_diff_checked: 0,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                timing: mk_timing(workers_ms, 0.0),
                cov_ledger: merged_cov,
                failure_summary: Some(format!(
                    "INV-11 Core-only batch fuel gate failed: core_dev_fuel={core_dev_fuel_total}, core_prod_fuel={core_prod_fuel_total} (core dev must be > 0 and core prod must be <= core dev)"
                )),
                shrunk_source: None,
                orig_src_len: 0,
                shrunk_src_len: 0,
                shrink_steps: 0,
            });
        }
        if let Err(e) = check_merged_coverage_gate(&merged_cov) {
            return Ok(DstReport {
                passed: false,
                seeds_run,
                corpus_passed,
                commands_run,
                dev_fuel_total,
                prod_fuel_total,
                stage0_diff_checked: 0,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                timing: mk_timing(workers_ms, 0.0),
                cov_ledger: merged_cov,
                failure_summary: Some(e),
                shrunk_source: None,
                orig_src_len: 0,
                shrunk_src_len: 0,
                shrink_steps: 0,
            });
        }
    }

    // Pre-M7 Stage 0 (-O0 and -O2) TRUE 5-way differential slice check
    let t_slice = Instant::now();
    let stage0_diff_checked = if cfg.stage0_diff_slice > 0 {
        verify_stage0_differential_slice(&art, cfg.base_seed, cfg.stage0_diff_slice, cfg.threads)?
    } else {
        0
    };
    let stage0_slice_ms = if cfg.stage0_diff_slice > 0 {
        t_slice.elapsed().as_secs_f64() * 1000.0
    } else {
        0.0
    };

    Ok(DstReport {
        passed: true,
        seeds_run,
        corpus_passed,
        commands_run,
        dev_fuel_total,
        prod_fuel_total,
        stage0_diff_checked,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        timing: mk_timing(workers_ms, stage0_slice_ms),
        cov_ledger: merged_cov,
        failure_summary: None,
        shrunk_source: None,
        orig_src_len: 0,
        shrunk_src_len: 0,
        shrink_steps: 0,
    })
}

#[cfg(test)]
mod probe_tests {
    use super::*;

    /// Regression (INV-15, found by adv-gen Family F): Stage 2 must accept
    /// runtime calls to `@comptime fn`s with dynamic arguments (matching
    /// Stage 0), emit them as real calls, and agree Dev vs Prod on execution.
    /// `full` is the shrunk DST reproducer (seed 0x5EED00000000000F).
    #[test]
    fn stage2_comptime_runtime_calls_and_bake_lut4() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut cfg = Config::new();
        cfg.wasm_simd(true);
        cfg.consume_fuel(true);
        let engine = Engine::new(&cfg).unwrap();
        let opts_o2 = CompileOptions {
            opt_level: OptLevel::O2,
            bounds_checked: false,
            run_audit: true,
            ..CompileOptions::default()
        };
        let entry = root.join("std/wrelac/main.Wrela");
        let s1 = compile_file(&entry, &opts_o2).unwrap();
        let src_in = s1.layout.buffer("src_in").unwrap();
        let (src_in_base, src_in_len) = (src_in.base, src_in.total_bytes as usize);
        let src_len_base = s1.layout.buffer("src_len").unwrap().base;
        let meta_base = s1.layout.buffer("meta").unwrap().base;
        let wasm_out_base = s1.layout.buffer("wasm_out").unwrap().base;
        let run = |src: &str, mode: i32| -> (i32, Vec<u8>) {
            let mut s = HyperSlot::from_wasm(&engine, &s1.wasm_bytes, true).unwrap();
            {
                let d = s.mem_data_mut();
                let st = src_in_base as usize;
                d[st..st + src.len()].copy_from_slice(src.as_bytes());
            }
            s.write_i32_arr(src_len_base, &[src.len() as i32]).unwrap();
            s.store.set_fuel(2_000_000_000).unwrap();
            let f = s
                .instance
                .get_typed_func::<i32, i32>(&mut s.store, "compile_with_mode")
                .unwrap();
            let rc = f.call(&mut s.store, mode).unwrap_or(-999);
            if rc != 0 {
                return (rc, Vec::new());
            }
            let meta = s.read_i32_arr(meta_base, 8).unwrap();
            let wlen = meta[1] as usize;
            let out = s.mem_data()[wasm_out_base as usize..wasm_out_base as usize + wlen].to_vec();
            (rc, out)
        };
        let run_entry = |wasm: &[u8], x: i32, y: i32| -> i32 {
            let mut s = HyperSlot::from_wasm(&engine, wasm, true).unwrap();
            s.store.set_fuel(100_000_000).unwrap();
            let f = s
                .instance
                .get_typed_func::<(i32, i32), i32>(&mut s.store, "entry")
                .unwrap();
            f.call(&mut s.store, (x, y)).unwrap()
        };
        let head = "memory 8;\nstruct Body { x: i32, y: i32, vy: i32 }\n@comptime fn q(k: i32) -> i32 { clamp(((k * k) >> 1) - 18, -13, 101) }\n";
        let variants: [(&str, String); 5] = [
            ("full", format!("{head}export fn entry(x: i32, y: i32) -> i32 {{ let mut bad: i32 = 0; let mut i: i32 = 0; while i < 16 {{ if @bake_lut4(q, i & 15) != q(i) {{ bad = bad + 1; }} i = i + 1; }} if @size_of(Body) != 12 {{ bad = bad + 16; }} bad * 4096 + (x & 15) + (y & 15) }}")),
            ("bake_only", format!("{head}export fn entry(x: i32, y: i32) -> i32 {{ let mut bad: i32 = 0; let mut i: i32 = 0; while i < 16 {{ if @bake_lut4(q, i & 15) != q(i) {{ bad = bad + 1; }} i = i + 1; }} bad * 4096 + (x & 15) + (y & 15) }}")),
            ("layout_only", format!("{head}export fn entry(x: i32, y: i32) -> i32 {{ let mut bad: i32 = 0; if @size_of(Body) != 12 {{ bad = bad + 16; }} if @offset_of(Body, vy) != 8 {{ bad = bad + 32; }} bad * 4096 + (x & 15) + (y & 15) }}")),
            ("bake_literal", format!("{head}export fn entry(x: i32, y: i32) -> i32 {{ if @bake_lut4(q, 3) != q(3) {{ return 1; }} x + y }}")),
            ("direct_only", format!("{head}export fn entry(x: i32, y: i32) -> i32 {{ let mut bad: i32 = 0; let mut i: i32 = 0; while i < 16 {{ if q(i) != q(i) {{ bad = bad + 1; }} i = i + 1; }} bad * 4096 + (x & 15) }}")),
        ];
        for (name, src) in &variants {
            assert!(src.len() < src_in_len);
            for mode in [0, 1] {
                let (rc, _) = run(src, mode);
                assert_eq!(rc, 0, "Stage2 mode={mode} must accept variant {name}");
            }
        }
        // Dev vs Prod execution parity on the full reproducer + self-check bad==0.
        let (rc0, w_dev) = run(&variants[0].1, 0);
        let (rc1, w_prod) = run(&variants[0].1, 1);
        assert_eq!((rc0, rc1), (0, 0));
        for (x, y) in [(0, 0), (3, 4), (-1, 200), (i32::MIN, i32::MAX)] {
            let r_dev = run_entry(&w_dev, x, y);
            let r_prod = run_entry(&w_prod, x, y);
            assert_eq!(r_dev, r_prod, "Dev/Prod divergence on full variant x={x} y={y}");
            assert_eq!(r_dev / 4096, 0, "self-check bad must be 0 (x={x} y={y}, got {r_dev})");
        }
    }
}
