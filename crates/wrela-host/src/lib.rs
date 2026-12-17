//! Deterministic Wasmtime host runtime for `.Wrela` certified WebAssembly modules.
//!
//! Enforces the frozen `.Wrela` linear-memory ABI (`CompileDevCore.lean` / `Memory.lean`):
//! - `state`   @ `0..1024`    (1024 B, persistent, FNV-1a-64 hashed)
//! - `input`   @ `1024..2048` (1024 B, host-written per tick)
//! - `table`   @ `2048..6144` (4096 B, immutable baked LUT data segment)
//! - `output`  @ `6144..7168` (1024 B, host-readable output segment)
//! - `eval`    @ `7168..7424` (256 B, evaluator-only segment)
//! - `scratch` @ `7424..7680` (256 B, ephemeral scratchpad)
//!
//! Uses Wasmtime's pooling allocator, 4 GiB virtual address reservation + guard pages,
//! SIMD128, NaN canonicalization, and deterministic fuel metering.

use std::fmt;
use wasmtime::{
    Config, Engine, Instance, InstanceAllocationStrategy, Memory, Module, OptLevel,
    PoolingAllocationConfig,
    Store, Val, ValType,
};

pub use wrela_abi as abi;
pub use wrela_abi::{CartridgeManifest, Field, ProbeEvaluator, Vec3Fix16};
mod cartridge;
pub use cartridge::ModuleCache;
pub mod archipelago;
pub mod bitslice_exec;
pub mod cache_verdict;
pub mod hashlife_dag;
pub mod landauer_godel;
pub mod lightcone_sched;
pub mod parareal_sched;
pub mod spatial_os;
pub mod time_bridge;
pub mod time_schedule;
pub mod wmind04_io;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod raw_clock;
pub use landauer_godel::{
    CheckpointPebble, DeclGodelSwapReport, GodelSwapReport, LandauerRewindLog, LayerAConfig,
    LevineShermanPebbler, TansNibbleCodec,
};

/// Canonical segment offsets and sizes matching `spec/WrelaSpec/Memory.lean`
/// and `spec/WrelaSpec/CompileDevCore.lean`.
pub const STATE_OFFSET: usize = 0;
pub const STATE_SIZE: usize = 1024;
pub const INPUT_OFFSET: usize = 1024;
pub const INPUT_SIZE: usize = 1024;
pub const TABLE_OFFSET: usize = 2048;
pub const TABLE_SIZE: usize = 4096;
pub const OUTPUT_OFFSET: usize = 6144;
pub const OUTPUT_SIZE: usize = 1024;
pub const EVAL_OFFSET: usize = 7168;
pub const EVAL_SIZE: usize = 256;
pub const SCRATCH_OFFSET: usize = 7424;
pub const SCRATCH_SIZE: usize = 256;
pub const TOTAL_SEGMENT_BYTES: usize = 7680;
pub const WASM_PAGE_BYTES: usize = 65_536;

/// 4 GiB virtual memory reservation / guard page constant.
pub const GUARD_4GIB: u64 = 4 * 1024 * 1024 * 1024;

/// Parameterized 6-segment linear-memory ABI descriptor matching
/// `spec/WrelaSpec/MemoryLayout.lean`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryLayout {
    pub state_bytes: usize,
    pub input_bytes: usize,
    pub table_bytes: usize,
    pub output_bytes: usize,
    pub eval_bytes: usize,
    pub scratch_bytes: usize,
    pub max_ast_nodes: usize,
}

impl MemoryLayout {
    /// Frozen Phase 1–12 micro-cartridge layout (`7,680` active bytes, 1 Wasm page).
    pub const fn default_micro() -> Self {
        Self {
            state_bytes: STATE_SIZE,
            input_bytes: INPUT_SIZE,
            table_bytes: TABLE_SIZE,
            output_bytes: OUTPUT_SIZE,
            eval_bytes: EVAL_SIZE,
            scratch_bytes: SCRATCH_SIZE,
            max_ast_nodes: 16_384,
        }
    }

    /// Desktop `tier-l` cortical layout: 64 MiB `state` + 128 MiB `table` +
    /// 64 KiB `input`/`output`/`scratch` + 4 KiB `eval`.
    pub const fn tier_l_desktop() -> Self {
        Self {
            state_bytes: 67_108_864,
            input_bytes: 65_536,
            table_bytes: 134_217_728,
            output_bytes: 65_536,
            eval_bytes: 4_096,
            scratch_bytes: 65_536,
            max_ast_nodes: 16_384,
        }
    }

    #[inline]
    pub const fn total_bytes(&self) -> usize {
        self.state_bytes
            .saturating_add(self.input_bytes)
            .saturating_add(self.table_bytes)
            .saturating_add(self.output_bytes)
            .saturating_add(self.eval_bytes)
            .saturating_add(self.scratch_bytes)
    }

    #[inline]
    pub const fn wasm_pages(&self) -> usize {
        (self.total_bytes() + WASM_PAGE_BYTES - 1) / WASM_PAGE_BYTES
    }

    /// Matches `MemoryLayout.valid` in `spec/WrelaSpec/MemoryLayout.lean`.
    #[inline]
    pub const fn valid(&self) -> bool {
        let sizes_ok = self.state_bytes > 0
            && self.state_bytes % 64 == 0
            && self.input_bytes > 0
            && self.input_bytes % 64 == 0
            && self.table_bytes > 0
            && self.table_bytes % 64 == 0
            && self.output_bytes > 0
            && self.output_bytes % 64 == 0
            && self.eval_bytes > 0
            && self.eval_bytes % 64 == 0
            && self.scratch_bytes > 0
            && self.scratch_bytes % 64 == 0;
        let sum_u64 = (self.state_bytes as u64)
            + (self.input_bytes as u64)
            + (self.table_bytes as u64)
            + (self.output_bytes as u64)
            + (self.eval_bytes as u64)
            + (self.scratch_bytes as u64);
        sizes_ok
            && sum_u64 <= 4_294_967_296
            && self.table_bytes <= 268_435_456
            && self.max_ast_nodes > 0
            && self.max_ast_nodes <= 16_384
    }

    #[inline]
    pub const fn state_offset(&self) -> usize {
        0
    }
    #[inline]
    pub const fn input_offset(&self) -> usize {
        self.state_bytes
    }
    #[inline]
    pub const fn table_offset(&self) -> usize {
        self.state_bytes + self.input_bytes
    }
    #[inline]
    pub const fn output_offset(&self) -> usize {
        self.state_bytes + self.input_bytes + self.table_bytes
    }
    #[inline]
    pub const fn eval_offset(&self) -> usize {
        self.state_bytes + self.input_bytes + self.table_bytes + self.output_bytes
    }
    #[inline]
    pub const fn scratch_offset(&self) -> usize {
        self.state_bytes
            + self.input_bytes
            + self.table_bytes
            + self.output_bytes
            + self.eval_bytes
    }

    /// Encode this layout descriptor into a 32-byte little-endian cartridge header
    /// (`"WRLM"` magic + 7 × `u32`).
    pub fn to_header_bytes(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[0..4].copy_from_slice(b"WRLM");
        out[4..8].copy_from_slice(&(self.state_bytes as u32).to_le_bytes());
        out[8..12].copy_from_slice(&(self.input_bytes as u32).to_le_bytes());
        out[12..16].copy_from_slice(&(self.table_bytes as u32).to_le_bytes());
        out[16..20].copy_from_slice(&(self.output_bytes as u32).to_le_bytes());
        out[20..24].copy_from_slice(&(self.eval_bytes as u32).to_le_bytes());
        out[24..28].copy_from_slice(&(self.scratch_bytes as u32).to_le_bytes());
        out[28..32].copy_from_slice(&(self.max_ast_nodes as u32).to_le_bytes());
        out
    }

    /// Parse and validate a 32-byte cartridge `MemoryLayout` header descriptor.
    pub fn from_header_bytes(bytes: &[u8]) -> Result<Self, HostError> {
        if bytes.len() < 32 || &bytes[0..4] != b"WRLM" {
            return Err(HostError::InvalidLayout(
                "missing or truncated WRLM layout header".to_string(),
            ));
        }
        let rd = |off: usize| -> usize {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
                as usize
        };
        let layout = Self {
            state_bytes: rd(4),
            input_bytes: rd(8),
            table_bytes: rd(12),
            output_bytes: rd(16),
            eval_bytes: rd(20),
            scratch_bytes: rd(24),
            max_ast_nodes: rd(28),
        };
        if !layout.valid() {
            return Err(HostError::InvalidLayout(format!(
                "invalid MemoryLayout descriptor: {layout:?}"
            )));
        }
        Ok(layout)
    }
}

impl Default for MemoryLayout {
    fn default() -> Self {
        Self::default_micro()
    }
}

/// Canonical FNV-1a-64 hash over a byte slice, matching `stateHashBytes` in
/// `spec/WrelaSpec/Memory.lean` (offset basis `14695981039346656037`, prime `1099511628211`).
#[inline]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 14_695_981_039_346_656_037;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(1_099_511_628_211);
    }
    h
}

/// Fixed-size 1024-byte `state` snapshot for microsecond rollback/branching.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct StateSnapshot {
    pub bytes: [u8; STATE_SIZE],
}

impl StateSnapshot {
    #[inline]
    pub const fn zeroed() -> Self {
        Self {
            bytes: [0u8; STATE_SIZE],
        }
    }

    #[inline]
    pub fn from_slice(slice: &[u8]) -> Result<Self, HostError> {
        if slice.len() != STATE_SIZE {
            return Err(HostError::InvalidBufferLength {
                segment: "state",
                expected: STATE_SIZE,
                actual: slice.len(),
            });
        }
        let mut bytes = [0u8; STATE_SIZE];
        bytes.copy_from_slice(slice);
        Ok(Self { bytes })
    }

    #[inline]
    pub fn state_hash(&self) -> u64 {
        fnv1a_64(&self.bytes)
    }
}

impl fmt::Debug for StateSnapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "StateSnapshot(hash=0x{:016x})", self.state_hash())
    }
}

/// Configuration for [`WrelaHost`].
#[derive(Clone, Debug)]
pub struct HostConfig {
    /// Maximum concurrent pooled instances per engine.
    pub max_instances: u32,
    /// Maximum linear memory size per instance (default: 64 KiB = 1 Wasm page).
    pub max_memory_bytes: usize,
    /// Virtual address reservation per linear memory (default: 4 GiB).
    pub memory_reservation_bytes: u64,
    /// Virtual guard page size after each linear memory (default: 4 GiB).
    pub memory_guard_bytes: u64,
}

impl Default for HostConfig {
    fn default() -> Self {
        Self {
            // 4 pooled slots × (4 GiB reservation + 4 GiB guard) = 32 GiB virtual space per host;
            // callers running more concurrent instances in one Engine can raise `max_instances`.
            max_instances: 4,
            max_memory_bytes: WASM_PAGE_BYTES,
            memory_reservation_bytes: GUARD_4GIB,
            memory_guard_bytes: GUARD_4GIB,
        }
    }
}

/// Errors produced by [`WrelaHost`], [`WrelaModule`], and [`WrelaInstance`].
#[derive(Debug)]
pub enum HostError {
    EngineInit(String),
    Compile(String),
    Instantiate(String),
    MissingMemory,
    MemoryTooSmall { actual: usize, needed: usize },
    MissingExport(String),
    Trap { message: String, fuel_used: u64 },
    InvalidBufferLength {
        segment: &'static str,
        expected: usize,
        actual: usize,
    },
    UnsupportedValType(String),
    InvalidLayout(String),
    GodelRejected(String),
}

impl fmt::Display for HostError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EngineInit(e) => write!(f, "engine init failed: {e}"),
            Self::Compile(e) => write!(f, "wasm compile/validation failed: {e}"),
            Self::Instantiate(e) => write!(f, "wasm instantiate failed: {e}"),
            Self::MissingMemory => write!(f, "module does not export linear memory \"memory\""),
            Self::MemoryTooSmall { actual, needed } => {
                write!(f, "linear memory too small: {actual} < {needed}")
            }
            Self::MissingExport(name) => write!(f, "missing exported function {name:?}"),
            Self::Trap { message, fuel_used } => {
                write!(f, "wasm trap after {fuel_used} fuel: {message}")
            }
            Self::InvalidBufferLength {
                segment,
                expected,
                actual,
            } => write!(
                f,
                "invalid {segment} buffer length: expected {expected}, got {actual}"
            ),
            Self::UnsupportedValType(t) => write!(f, "unsupported wasm value type: {t}"),
            Self::InvalidLayout(msg) => write!(f, "invalid memory layout: {msg}"),
            Self::GodelRejected(msg) => write!(f, "godel switch rejected: {msg}"),
        }
    }
}

impl std::error::Error for HostError {}

/// Typed WebAssembly return value (preserving Wasm value type alongside raw bits).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReturnVal {
    I32(u32),
    I64(u64),
    V128(u128),
}

impl ReturnVal {
    /// Wire tag for the binary `wrela-exec` protocol (`1=i32, 2=i64, 3=v128`).
    #[inline]
    pub const fn type_tag(&self) -> u8 {
        match self {
            Self::I32(_) => 1,
            Self::I64(_) => 2,
            Self::V128(_) => 3,
        }
    }

    /// Zero-extended raw bits.
    #[inline]
    pub const fn raw_bits(&self) -> u128 {
        match *self {
            Self::I32(x) => x as u128,
            Self::I64(x) => x as u128,
            Self::V128(x) => x,
        }
    }
}

/// Outcome of a single deterministic function invocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecResult {
    pub fuel_used: u64,
    pub state_hash: u64,
    pub return_val: Option<ReturnVal>,
}

/// Shared deterministic Wasmtime engine configured with pooling allocator,
/// 4 GiB virtual guard pages, SIMD128, and deterministic fuel metering.
#[derive(Clone)]
pub struct WrelaHost {
    engine: Engine,
}

impl WrelaHost {
    pub fn new(host_cfg: HostConfig) -> Result<Self, HostError> {
        Self::with_compile_profile(host_cfg, false)
    }

    /// Limit cold JIT work for interactive, deadline-bound observation.
    /// Memory, validation and deterministic guest fuel remain identical.
    pub fn new_low_latency(host_cfg: HostConfig) -> Result<Self, HostError> {
        Self::with_compile_profile(host_cfg, true)
    }

    fn with_compile_profile(host_cfg: HostConfig, low_latency: bool) -> Result<Self, HostError> {
        let mut config = Config::new();
        if low_latency {
            config.cranelift_opt_level(OptLevel::None);
        }
        config.consume_fuel(true);
        config.wasm_simd(true);
        config.wasm_relaxed_simd(false);
        config.wasm_threads(false);
        config.wasm_multi_memory(false);
        config.cranelift_nan_canonicalization(true);
        config.memory_reservation(host_cfg.memory_reservation_bytes);
        config.memory_guard_size(host_cfg.memory_guard_bytes);

        let mut pooling = PoolingAllocationConfig::default();
        pooling.total_core_instances(host_cfg.max_instances);
        pooling.total_memories(host_cfg.max_instances);
        pooling.max_memories_per_module(1);
        pooling.max_memory_size(host_cfg.max_memory_bytes);
        pooling.total_tables(host_cfg.max_instances);
        pooling.max_tables_per_module(1);
        pooling.table_elements(0);
        // Synchronous host execution only (no async/fiber stacks needed).
        pooling.total_stacks(0);
        config.allocation_strategy(InstanceAllocationStrategy::Pooling(pooling));

        let engine = Engine::new(&config).map_err(|e| HostError::EngineInit(e.to_string()))?;
        Ok(Self { engine })
    }

    pub fn new_default() -> Result<Self, HostError> {
        Self::new(HostConfig::default())
    }

    /// Construct a pooled host configured for a specific validated [`MemoryLayout`].
    pub fn with_layout(layout: MemoryLayout) -> Result<Self, HostError> {
        if !layout.valid() {
            return Err(HostError::InvalidLayout(format!(
                "invalid MemoryLayout: {layout:?}"
            )));
        }
        let mut cfg = HostConfig::default();
        cfg.max_memory_bytes = layout.wasm_pages() * WASM_PAGE_BYTES;
        Self::new(cfg)
    }

    /// Validate and compile a `.wasm` binary into a reusable [`WrelaModule`].
    pub fn compile(&self, wasm_bytes: &[u8]) -> Result<WrelaModule, HostError> {
        let module = Module::from_binary(&self.engine, wasm_bytes)
            .map_err(|e| HostError::Compile(e.to_string()))?;
        Ok(WrelaModule {
            engine: self.engine.clone(),
            module,
        })
    }
}

/// Validated, compiled `.Wrela` WebAssembly module ready for pooled instantiation.
#[derive(Clone)]
pub struct WrelaModule {
    engine: Engine,
    module: Module,
}

impl WrelaModule {
    /// Return the names of all exported functions in deterministic module order
    /// (used by `wrela test` to discover `test_*`, `eval_*`, and `*_inv` exports
    /// directly from compiled Wasm without parsing `.Wrela` syntax).
    pub fn exported_functions(&self) -> Vec<String> {
        self.module
            .exports()
            .filter_map(|e| {
                if matches!(e.ty(), wasmtime::ExternType::Func(_)) {
                    Some(e.name().to_string())
                } else {
                    None
                }
            })
            .collect()
    }

    /// Return the names of all exported functions with 0 parameters in deterministic
    /// module order (useful for `wrela bench` default entry selection).
    pub fn exported_zero_arg_functions(&self) -> Vec<String> {
        self.module
            .exports()
            .filter_map(|e| match e.ty() {
                wasmtime::ExternType::Func(ft) if ft.params().len() == 0 => {
                    Some(e.name().to_string())
                }
                _ => None,
            })
            .collect()
    }

    /// Instantiate the module from the pooling allocator with the default Phase 1–12
    /// micro-cartridge layout (`MemoryLayout::default_micro()`).
    pub fn instantiate(&self) -> Result<WrelaInstance, HostError> {
        self.instantiate_with_layout(MemoryLayout::default_micro())
    }

    /// Instantiate the module from the pooling allocator using an explicit
    /// validated [`MemoryLayout`] descriptor (e.g. read from a cartridge header).
    pub fn instantiate_with_layout(
        &self,
        layout: MemoryLayout,
    ) -> Result<WrelaInstance, HostError> {
        if !layout.valid() {
            return Err(HostError::InvalidLayout(format!(
                "invalid MemoryLayout: {layout:?}"
            )));
        }
        let mut store = Store::new(&self.engine, ());
        // Provide minimal fuel for start/init if ever needed; callers reset fuel per invocation.
        store
            .set_fuel(1_000_000)
            .map_err(|e| HostError::Instantiate(e.to_string()))?;
        let instance = Instance::new(&mut store, &self.module, &[])
            .map_err(|e| HostError::Instantiate(e.to_string()))?;
        let memory = instance
            .get_memory(&mut store, "memory")
            .ok_or(HostError::MissingMemory)?;
        let actual = memory.data_size(&store);
        let needed = layout.total_bytes();
        if actual < needed {
            return Err(HostError::MemoryTooSmall { actual, needed });
        }
        Ok(WrelaInstance {
            manifest: None,
            engine: self.engine.clone(),
            store,
            instance,
            memory,
            layout,
        })
    }
}

/// Live pooled `.Wrela` cartridge instance with zero-copy segment handles and
/// microsecond state snapshot/restore helpers.
pub struct WrelaInstance {
    manifest: Option<(std::sync::Arc<CartridgeManifest>, wasmtime::TypedFunc<i32, i32>)>,
    engine: Engine,
    store: Store<()>,
    instance: Instance,
    memory: Memory,
    layout: MemoryLayout,
}

impl WrelaInstance {
    /// Active [`MemoryLayout`] for this instance.
    #[inline]
    pub const fn layout(&self) -> MemoryLayout {
        self.layout
    }

    /// Zero-copy read-only view of the full linear memory.
    #[inline]
    pub fn linear_memory(&self) -> &[u8] {
        self.memory.data(&self.store)
    }

    /// Zero-copy mutable view of the full linear memory.
    #[inline]
    pub fn linear_memory_mut(&mut self) -> &mut [u8] {
        self.memory.data_mut(&mut self.store)
    }

    /// Zero-copy read-only view of `state` using the instance's `MemoryLayout`.
    #[inline]
    pub fn state_slice(&self) -> &[u8] {
        let off = self.layout.state_offset();
        let len = self.layout.state_bytes;
        &self.linear_memory()[off..off + len]
    }

    /// Zero-copy read-only view of `state`.
    #[inline]
    pub fn state(&self) -> &[u8] {
        self.state_slice()
    }

    /// Zero-copy mutable view of `state`.
    #[inline]
    pub fn state_mut(&mut self) -> &mut [u8] {
        let off = self.layout.state_offset();
        let len = self.layout.state_bytes;
        &mut self.linear_memory_mut()[off..off + len]
    }

    /// Zero-copy read-only view of `input` using the instance's `MemoryLayout`.
    #[inline]
    pub fn input_slice(&self) -> &[u8] {
        let off = self.layout.input_offset();
        let len = self.layout.input_bytes;
        &self.linear_memory()[off..off + len]
    }

    /// Zero-copy read-only view of `input`.
    #[inline]
    pub fn input(&self) -> &[u8] {
        self.input_slice()
    }

    /// Zero-copy mutable view of `input`.
    #[inline]
    pub fn input_mut(&mut self) -> &mut [u8] {
        let off = self.layout.input_offset();
        let len = self.layout.input_bytes;
        &mut self.linear_memory_mut()[off..off + len]
    }

    /// Zero-copy read-only view of immutable baked `table` using the instance's `MemoryLayout`.
    #[inline]
    pub fn table_slice(&self) -> &[u8] {
        let off = self.layout.table_offset();
        let len = self.layout.table_bytes;
        &self.linear_memory()[off..off + len]
    }

    /// Zero-copy read-only view of immutable baked `table`.
    #[inline]
    pub fn table(&self) -> &[u8] {
        self.table_slice()
    }

    /// Zero-copy read-only view of `output` using the instance's `MemoryLayout`.
    #[inline]
    pub fn output_slice(&self) -> &[u8] {
        let off = self.layout.output_offset();
        let len = self.layout.output_bytes;
        &self.linear_memory()[off..off + len]
    }

    /// Zero-copy read-only view of `output`.
    #[inline]
    pub fn output(&self) -> &[u8] {
        self.output_slice()
    }

    /// Zero-copy mutable view of `output`.
    #[inline]
    pub fn output_mut(&mut self) -> &mut [u8] {
        let off = self.layout.output_offset();
        let len = self.layout.output_bytes;
        &mut self.linear_memory_mut()[off..off + len]
    }

    /// Zero-copy read-only view of `eval` using the instance's `MemoryLayout`.
    #[inline]
    pub fn eval_slice(&self) -> &[u8] {
        let off = self.layout.eval_offset();
        let len = self.layout.eval_bytes;
        &self.linear_memory()[off..off + len]
    }

    /// Zero-copy read-only view of `eval`.
    #[inline]
    pub fn eval_seg(&self) -> &[u8] {
        self.eval_slice()
    }

    /// Zero-copy mutable view of `eval`.
    #[inline]
    pub fn eval_seg_mut(&mut self) -> &mut [u8] {
        let off = self.layout.eval_offset();
        let len = self.layout.eval_bytes;
        &mut self.linear_memory_mut()[off..off + len]
    }

    /// Zero-copy read-only view of `scratch` using the instance's `MemoryLayout`.
    #[inline]
    pub fn scratch_slice(&self) -> &[u8] {
        let off = self.layout.scratch_offset();
        let len = self.layout.scratch_bytes;
        &self.linear_memory()[off..off + len]
    }

    /// Zero-copy read-only view of `scratch`.
    #[inline]
    pub fn scratch(&self) -> &[u8] {
        self.scratch_slice()
    }

    /// Zero-copy mutable view of `scratch`.
    #[inline]
    pub fn scratch_mut(&mut self) -> &mut [u8] {
        let off = self.layout.scratch_offset();
        let len = self.layout.scratch_bytes;
        &mut self.linear_memory_mut()[off..off + len]
    }

    /// Microsecond copy of the leading `min(STATE_SIZE, layout.state_bytes)` bytes of `state`.
    #[inline]
    pub fn snapshot_state(&self) -> StateSnapshot {
        let mut bytes = [0u8; STATE_SIZE];
        let n = STATE_SIZE.min(self.layout.state_bytes);
        bytes[..n].copy_from_slice(&self.state()[..n]);
        StateSnapshot { bytes }
    }

    /// Microsecond restore of a previously captured [`StateSnapshot`].
    #[inline]
    pub fn restore_state(&mut self, snap: &StateSnapshot) {
        let n = STATE_SIZE.min(self.layout.state_bytes);
        self.state_mut()[..n].copy_from_slice(&snap.bytes[..n]);
    }

    /// Current linear-memory size in bytes.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.linear_memory().len()
    }

    /// Copy the leading `dst.len()` bytes of linear memory (`0..dst.len()`) into
    /// a caller-provided buffer (for benchmarking/snapshotting large 256 KB–2 MB
    /// cartridge state buffers without per-op heap allocation).
    #[inline]
    pub fn clone_state_region_into(&self, dst: &mut [u8]) -> Result<(), HostError> {
        let mem = self.linear_memory();
        if dst.len() > mem.len() {
            return Err(HostError::MemoryTooSmall {
                actual: mem.len(),
                needed: dst.len(),
            });
        }
        dst.copy_from_slice(&mem[..dst.len()]);
        Ok(())
    }

    /// Allocate and return a copy of the leading `len` bytes of linear memory.
    pub fn clone_state_region(&self, len: usize) -> Result<Vec<u8>, HostError> {
        let mut buf = vec![0u8; len];
        self.clone_state_region_into(&mut buf)?;
        Ok(buf)
    }

    /// Restore a previously cloned leading state region (`0..src.len()`) into
    /// linear memory.
    #[inline]
    pub fn restore_state_region(&mut self, src: &[u8]) -> Result<(), HostError> {
        let mem = self.linear_memory_mut();
        if src.len() > mem.len() {
            return Err(HostError::MemoryTooSmall {
                actual: mem.len(),
                needed: src.len(),
            });
        }
        mem[..src.len()].copy_from_slice(src);
        Ok(())
    }

    /// FNV-1a-64 hash of the current `state` segment.
    #[inline]
    pub fn state_hash(&self) -> u64 {
        fnv1a_64(self.state())
    }

    /// Write raw `state` and `input` bytes (matching the active `MemoryLayout`)
    /// and zero ephemeral segments (`output`, `eval`, `scratch`).
    pub fn load_buffers(&mut self, state_bytes: &[u8], input_bytes: &[u8]) -> Result<(), HostError> {
        let expected_state = self.layout.state_bytes;
        let expected_input = self.layout.input_bytes;
        if state_bytes.len() != expected_state {
            return Err(HostError::InvalidBufferLength {
                segment: "state",
                expected: expected_state,
                actual: state_bytes.len(),
            });
        }
        if input_bytes.len() != expected_input {
            return Err(HostError::InvalidBufferLength {
                segment: "input",
                expected: expected_input,
                actual: input_bytes.len(),
            });
        }
        self.state_mut().copy_from_slice(state_bytes);
        self.input_mut().copy_from_slice(input_bytes);
        self.output_mut().fill(0);
        self.eval_seg_mut().fill(0);
        self.scratch_mut().fill(0);
        Ok(())
    }

    /// Call an exported function with zero-initialized arguments matching its
    /// Wasm signature (matching `evalStep` in `spec/WrelaSpec/Eval.lean`) under
    /// a deterministic `fuel_limit`.
    pub fn call_zero_args(
        &mut self,
        fn_name: &str,
        fuel_limit: u64,
    ) -> Result<ExecResult, HostError> {
        let func = self
            .instance
            .get_func(&mut self.store, fn_name)
            .ok_or_else(|| HostError::MissingExport(fn_name.to_string()))?;
        let ty = func.ty(&self.store);
        let mut args = Vec::with_capacity(ty.params().len());
        for p in ty.params() {
            let v = match p {
                ValType::I32 => Val::I32(0),
                ValType::I64 => Val::I64(0),
                ValType::V128 => Val::V128(0u128.into()),
                other => return Err(HostError::UnsupportedValType(format!("{other:?}"))),
            };
            args.push(v);
        }
        let mut results = Vec::with_capacity(ty.results().len());
        for r in ty.results() {
            let v = match r {
                ValType::I32 => Val::I32(0),
                ValType::I64 => Val::I64(0),
                ValType::V128 => Val::V128(0u128.into()),
                other => return Err(HostError::UnsupportedValType(format!("{other:?}"))),
            };
            results.push(v);
        }
        self.store
            .set_fuel(fuel_limit)
            .map_err(|e| HostError::EngineInit(e.to_string()))?;

        if let Err(err) = func.call(&mut self.store, &args, &mut results) {
            let rem = self.store.get_fuel().unwrap_or(0);
            let fuel_used = fuel_limit.saturating_sub(rem);
            return Err(HostError::Trap {
                message: err.to_string(),
                fuel_used,
            });
        }

        let rem = self.store.get_fuel().unwrap_or(0);
        let fuel_used = fuel_limit.saturating_sub(rem);
        let return_val = results.first().and_then(|v| match *v {
            Val::I32(x) => Some(ReturnVal::I32(x as u32)),
            Val::I64(x) => Some(ReturnVal::I64(x as u64)),
            Val::V128(x) => Some(ReturnVal::V128(x.as_u128())),
            _ => None,
        });

        Ok(ExecResult {
            fuel_used,
            state_hash: self.state_hash(),
            return_val,
        })
    }

    /// Call an exported function with explicit typed arguments (`i32`/`i64`/`v128`)
    /// under a deterministic `fuel_limit`.
    pub fn call_args(
        &mut self,
        fn_name: &str,
        arg_vals: &[ReturnVal],
        fuel_limit: u64,
    ) -> Result<ExecResult, HostError> {
        let func = self
            .instance
            .get_func(&mut self.store, fn_name)
            .ok_or_else(|| HostError::MissingExport(fn_name.to_string()))?;
        let ty = func.ty(&self.store);
        let param_tys: Vec<ValType> = ty.params().collect();
        if param_tys.len() != arg_vals.len() {
            return Err(HostError::UnsupportedValType(format!(
                "function {fn_name:?} expects {} args, got {}",
                param_tys.len(),
                arg_vals.len()
            )));
        }
        let mut args = Vec::with_capacity(arg_vals.len());
        for (idx, (expected_ty, a)) in param_tys.iter().zip(arg_vals.iter()).enumerate() {
            let v = match (expected_ty, *a) {
                (ValType::I32, ReturnVal::I32(x)) => Val::I32(x as i32),
                (ValType::I64, ReturnVal::I64(x)) => Val::I64(x as i64),
                (ValType::V128, ReturnVal::V128(x)) => Val::V128(x.into()),
                (et, got) => {
                    return Err(HostError::UnsupportedValType(format!(
                        "arg #{idx} of {fn_name:?}: expected {et:?}, got {got:?}"
                    )));
                }
            };
            args.push(v);
        }
        let mut results = Vec::with_capacity(ty.results().len());
        for r in ty.results() {
            let v = match r {
                ValType::I32 => Val::I32(0),
                ValType::I64 => Val::I64(0),
                ValType::V128 => Val::V128(0u128.into()),
                other => return Err(HostError::UnsupportedValType(format!("{other:?}"))),
            };
            results.push(v);
        }
        self.store
            .set_fuel(fuel_limit)
            .map_err(|e| HostError::EngineInit(e.to_string()))?;

        if let Err(err) = func.call(&mut self.store, &args, &mut results) {
            let rem = self.store.get_fuel().unwrap_or(0);
            return Err(HostError::Trap {
                message: err.to_string(),
                fuel_used: fuel_limit.saturating_sub(rem),
            });
        }
        let rem = self.store.get_fuel().unwrap_or(0);
        let return_val = results.first().and_then(|v| match *v {
            Val::I32(x) => Some(ReturnVal::I32(x as u32)),
            Val::I64(x) => Some(ReturnVal::I64(x as u64)),
            Val::V128(x) => Some(ReturnVal::V128(x.as_u128())),
            _ => None,
        });
        Ok(ExecResult {
            fuel_used: fuel_limit.saturating_sub(rem),
            state_hash: self.state_hash(),
            return_val,
        })
    }

    /// Execute an exported function `iterations` times with zero per-call
    /// lookup or heap-allocation overhead, returning `(elapsed_ns, total_fuel)`.
    /// Used by `wrela-tune` and `wrela bench` for low-jitter in-process timing.
    pub fn bench_zero_args(
        &mut self,
        fn_name: &str,
        fuel_per_call: u64,
        iterations: u32,
    ) -> Result<(u64, u64), HostError> {
        let func = self
            .instance
            .get_func(&mut self.store, fn_name)
            .ok_or_else(|| HostError::MissingExport(fn_name.to_string()))?;
        let ty = func.ty(&self.store);
        let mut args = Vec::with_capacity(ty.params().len());
        for p in ty.params() {
            let v = match p {
                ValType::I32 => Val::I32(0),
                ValType::I64 => Val::I64(0),
                ValType::V128 => Val::V128(0u128.into()),
                other => return Err(HostError::UnsupportedValType(format!("{other:?}"))),
            };
            args.push(v);
        }
        let mut results = Vec::with_capacity(ty.results().len());
        for r in ty.results() {
            let v = match r {
                ValType::I32 => Val::I32(0),
                ValType::I64 => Val::I64(0),
                ValType::V128 => Val::V128(0u128.into()),
                other => return Err(HostError::UnsupportedValType(format!("{other:?}"))),
            };
            results.push(v);
        }
        let total_budget = fuel_per_call.saturating_mul(u64::from(iterations.max(1)));
        self.store
            .set_fuel(total_budget)
            .map_err(|e| HostError::EngineInit(e.to_string()))?;

        // Fast zero-marshaling `TypedFunc` paths for common 0-arg kernel signatures
        // so wall-clock benchmarks measure JITed Wasm execution rather than dynamic
        // `Val` slice validation overhead.
        let t0 = std::time::Instant::now();
        if args.is_empty() {
            if let Ok(tf) = func.typed::<(), i32>(&self.store) {
                for _ in 0..iterations {
                    if let Err(err) = tf.call(&mut self.store, ()) {
                        let rem = self.store.get_fuel().unwrap_or(0);
                        return Err(HostError::Trap {
                            message: err.to_string(),
                            fuel_used: total_budget.saturating_sub(rem),
                        });
                    }
                }
                let elapsed_ns = t0.elapsed().as_nanos() as u64;
                let rem = self.store.get_fuel().unwrap_or(0);
                return Ok((elapsed_ns, total_budget.saturating_sub(rem)));
            }
            if let Ok(tf) = func.typed::<(), i64>(&self.store) {
                for _ in 0..iterations {
                    if let Err(err) = tf.call(&mut self.store, ()) {
                        let rem = self.store.get_fuel().unwrap_or(0);
                        return Err(HostError::Trap {
                            message: err.to_string(),
                            fuel_used: total_budget.saturating_sub(rem),
                        });
                    }
                }
                let elapsed_ns = t0.elapsed().as_nanos() as u64;
                let rem = self.store.get_fuel().unwrap_or(0);
                return Ok((elapsed_ns, total_budget.saturating_sub(rem)));
            }
            if let Ok(tf) = func.typed::<(), ()>(&self.store) {
                for _ in 0..iterations {
                    if let Err(err) = tf.call(&mut self.store, ()) {
                        let rem = self.store.get_fuel().unwrap_or(0);
                        return Err(HostError::Trap {
                            message: err.to_string(),
                            fuel_used: total_budget.saturating_sub(rem),
                        });
                    }
                }
                let elapsed_ns = t0.elapsed().as_nanos() as u64;
                let rem = self.store.get_fuel().unwrap_or(0);
                return Ok((elapsed_ns, total_budget.saturating_sub(rem)));
            }
        }

        for _ in 0..iterations {
            if let Err(err) = func.call(&mut self.store, &args, &mut results) {
                let rem = self.store.get_fuel().unwrap_or(0);
                let fuel_used = total_budget.saturating_sub(rem);
                return Err(HostError::Trap {
                    message: err.to_string(),
                    fuel_used,
                });
            }
        }
        let elapsed_ns = t0.elapsed().as_nanos() as u64;
        let rem = self.store.get_fuel().unwrap_or(0);
        let fuel_used = total_budget.saturating_sub(rem);
        Ok((elapsed_ns, fuel_used))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnv1a_matches_lean_spec() {
        // Matches `stateHashBytes (zeroBytes 1024)` and head-byte test vector.
        let mut z = [0u8; STATE_SIZE];
        let h0 = fnv1a_64(&z);
        z[0] = 42;
        let h42 = fnv1a_64(&z);
        assert_ne!(h0, h42);
        // Empty slice = FNV offset basis
        assert_eq!(fnv1a_64(&[]), 14_695_981_039_346_656_037);
        // Single byte 0 = (offset_basis ^ 0) * prime mod 2^64
        assert_eq!(
            fnv1a_64(&[0]),
            14_695_981_039_346_656_037u64.wrapping_mul(1_099_511_628_211)
        );
    }

    #[test]
    fn pooling_host_snapshot_and_fuel_metering() {
        // Minimal valid Wasm module: 1 memory page exported as "memory",
        // exported `step() -> i32` reading input[0] (i32 @ 1024), adding 13,
        // writing to state[0] (@ 0) and output[0] (@ 6144), and returning it.
        // Hand-encoded canonical Wasm binary:
        let wasm: Vec<u8> = vec![
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + version
            // Type section: 1 type: () -> i32
            0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f,
            // Function section: 1 func of type 0
            0x03, 0x02, 0x01, 0x00,
            // Memory section: 1 memory min=1 max=1
            0x05, 0x04, 0x01, 0x01, 0x01, 0x01,
            // Export section: "memory" (mem 0), "step" (func 0)
            0x07, 0x11, 0x02,
            0x06, b'm', b'e', b'm', b'o', b'r', b'y', 0x02, 0x00,
            0x04, b's', b't', b'e', b'p', 0x00, 0x00,
            // Code section: 1 body of 33 bytes (total section payload = 35 = 0x23)
            0x0a, 0x23, 0x01, 0x21,
            0x01, 0x01, 0x7f, // 1 local of i32
            0x41, 0x80, 0x08, // i32.const 1024
            0x28, 0x02, 0x00, // i32.load align=4 offset=0
            0x41, 0x0d,       // i32.const 13
            0x6a,             // i32.add
            0x22, 0x00,       // local.tee 0
            0x41, 0x00,       // i32.const 0
            0x20, 0x00,       // local.get 0
            0x36, 0x02, 0x00, // i32.store
            0x41, 0x80, 0x30, // i32.const 6144
            0x20, 0x00,       // local.get 0
            0x36, 0x02, 0x00, // i32.store
            0x1a,             // drop tee value
            0x20, 0x00,       // local.get 0
            0x0b,             // end
        ];

        let host = WrelaHost::new_default().expect("init host");
        let module = host.compile(&wasm).expect("compile wasm");
        let mut inst = module.instantiate().expect("instantiate");

        let mut init_in = [0u8; INPUT_SIZE];
        init_in[0] = 29;
        inst.load_buffers(&[0u8; STATE_SIZE], &init_in).unwrap();

        let snap0 = inst.snapshot_state();
        let res = inst.call_zero_args("step", 10_000).expect("exec step");
        assert_eq!(res.return_val, Some(ReturnVal::I32(42)));
        assert!(res.fuel_used > 0 && res.fuel_used < 10_000);
        assert_eq!(inst.state()[0], 42);
        assert_eq!(inst.output()[0], 42);
        assert_eq!(res.state_hash, inst.state_hash());
        assert_ne!(res.state_hash, snap0.state_hash());

        // Snapshot rollback restores exact state hash, and re-running is fuel-deterministic
        inst.restore_state(&snap0);
        assert_eq!(inst.state()[0], 0);
        assert_eq!(inst.state_hash(), snap0.state_hash());
        let res2 = inst.call_zero_args("step", 10_000).expect("exec step replay");
        assert_eq!(res2, res);

        // Exhausting fuel traps deterministically
        let trap = inst.call_zero_args("step", 1).unwrap_err();
        assert!(matches!(trap, HostError::Trap { .. }));
    }

    #[test]
    fn simd_v128_and_active_table_segment() {
        // Wasm module with:
        // - 1 memory page exported as "memory"
        // - active data segment at TABLE_OFFSET (2048) with bytes [33, 67]
        // - exported `step() -> i32`: computes i8x16.add_sat_s(splat(100), splat(100))[0] + table[0]
        //   = 127 + 33 = 160, stores to state[0] and output[0], returns 160.
        let mut body: Vec<u8> = vec![
            0x01, 0x01, 0x7f, // 1 i32 local (0)
            0x41, 0xe4, 0x00, // i32.const 100
            0xfd, 0x0f,       // i8x16.splat
            0x41, 0xe4, 0x00, // i32.const 100
            0xfd, 0x0f,       // i8x16.splat
            0xfd, 0x6f,       // i8x16.add_sat_s
            0xfd, 0x15, 0x00, // i8x16.extract_lane_s 0
            0x41, 0x80, 0x10, // i32.const 2048 (TABLE_OFFSET)
            0x2d, 0x00, 0x00, // i32.load8_u align=1 offset=0
            0x6a,             // i32.add
            0x21, 0x00,       // local.set 0
            0x41, 0x00,       // i32.const 0
            0x20, 0x00,       // local.get 0
            0x36, 0x02, 0x00, // i32.store (state[0])
            0x41, 0x80, 0x30, // i32.const 6144 (OUTPUT_OFFSET)
            0x20, 0x00,       // local.get 0
            0x36, 0x02, 0x00, // i32.store (output[0])
            0x20, 0x00,       // local.get 0
            0x0b,             // end
        ];
        let body_len = body.len() as u8;
        let code_sec_len = body_len + 2;
        let mut wasm: Vec<u8> = vec![
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
            0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f,
            0x03, 0x02, 0x01, 0x00,
            0x05, 0x04, 0x01, 0x01, 0x01, 0x01,
            0x07, 0x11, 0x02,
              0x06, b'm', b'e', b'm', b'o', b'r', b'y', 0x02, 0x00,
              0x04, b's', b't', b'e', b'p', 0x00, 0x00,
            0x0a, code_sec_len, 0x01, body_len,
        ];
        wasm.append(&mut body);
        // Active data section: 1 segment, mem 0, offset i32.const 2048, len 2, bytes [33, 67]
        wasm.extend_from_slice(&[
            0x0b, 0x09, 0x01, 0x00, 0x41, 0x80, 0x10, 0x0b, 0x02, 33, 67,
        ]);

        let host = WrelaHost::new_default().expect("init host");
        let module = host.compile(&wasm).expect("compile simd+table wasm");
        let mut inst = module.instantiate().expect("instantiate");
        assert_eq!(&inst.table()[0..2], &[33, 67]);

        inst.load_buffers(&[0u8; STATE_SIZE], &[0u8; INPUT_SIZE]).unwrap();
        // load_buffers preserves immutable baked table
        assert_eq!(&inst.table()[0..2], &[33, 67]);

        let res = inst.call_zero_args("step", 10_000).expect("exec simd+table");
        assert_eq!(res.return_val, Some(ReturnVal::I32(160)));
        assert_eq!(inst.state()[0], 160);
        assert_eq!(inst.output()[0], 160);
        // Zero-copy eval and scratch handles remain valid and zeroed
        assert_eq!(inst.eval_seg().len(), EVAL_SIZE);
        assert_eq!(inst.scratch().len(), SCRATCH_SIZE);
        assert!(inst.eval_seg().iter().all(|&b| b == 0));
        assert!(inst.scratch().iter().all(|&b| b == 0));
    }
}
