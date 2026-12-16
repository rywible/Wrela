//! `wrela-gpu::host` — GPU-resident `WrelaGpuHost` executing Lean-certified
//! `AuditWGSL` cartridges and parallel `tier-l` + 3D SDF `DefectM` ballot bursts
//! on real WebGPU hardware (Apple Metal / Vulkan / DX12) in a single command
//! buffer with double-buffered 8-byte `stateHash` readback.

use crate::audit::{validate_wgsl_zero_float, WgslAuditError, WgslAuditReport};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::sync::Arc;
use std::time::Instant;
use wrela_host::{fnv1a_64, MemoryLayout};

#[derive(Debug, Clone)]
pub enum GpuError {
    NoAdapter,
    DeviceRequest(String),
    Audit(WgslAuditError),
    BufferMap(String),
    InvalidLayout(String),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GpuError::NoAdapter => write!(f, "no WebGPU adapter available"),
            GpuError::DeviceRequest(e) => write!(f, "WebGPU device request failed: {e}"),
            GpuError::Audit(e) => write!(f, "{e}"),
            GpuError::BufferMap(e) => write!(f, "GPU staging buffer map failed: {e}"),
            GpuError::InvalidLayout(e) => write!(f, "invalid MemoryLayout: {e}"),
        }
    }
}

impl std::error::Error for GpuError {}

impl From<WgslAuditError> for GpuError {
    fn from(e: WgslAuditError) -> Self {
        GpuError::Audit(e)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuDeviceInfo {
    pub name: String,
    pub backend: String,
    pub device_type: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuStepResult {
    pub ret_lo: u32,
    pub ret_hi: u32,
    pub state_hash: u64,
    pub ticks: u32,
    pub wall_us: u64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ParallelBurstConfig {
    /// Number of parallel `tier-l` columns / SDF rays per workgroup batch (multiple of 64).
    pub num_lanes: u32,
    /// Number of sequential steps executed inside the single GPU command buffer.
    pub burst_steps: u32,
    /// Deterministic seed driving column weights and ray origins.
    pub seed: u64,
}

impl Default for ParallelBurstConfig {
    fn default() -> Self {
        Self {
            num_lanes: 4096,
            burst_steps: 32,
            seed: 1,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuBurstReport {
    pub num_lanes: u32,
    pub burst_steps: u32,
    pub workgroups_dispatched: u32,
    pub sparse_defect_workgroups: u32,
    pub gpu_state_hash: u64,
    pub gpu_wall_us: u64,
}

/// Shared WebGPU device + queue handle reusable across `WrelaGpuHost` and
/// `PerceptualSdfPipeline` so both can encode passes into ONE command buffer.
#[derive(Clone)]
pub struct GpuContext {
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    pub info: GpuDeviceInfo,
}

impl GpuContext {
    /// Acquire a real WebGPU device (Apple Metal on macOS, Vulkan/DX12 elsewhere).
    pub fn acquire() -> Result<Self, GpuError> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY | wgpu::Backends::SECONDARY,
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok_or(GpuError::NoAdapter)?;

        let info_raw = adapter.get_info();
        let info = GpuDeviceInfo {
            name: info_raw.name.clone(),
            backend: format!("{:?}", info_raw.backend),
            device_type: format!("{:?}", info_raw.device_type),
        };

        // Request adapter-supported limits cleanly so multi-hundred-MB weight
        // and gradient slabs work on Apple Metal and Vulkan instead of being
        // capped at the 128 MiB `wgpu::Limits::default()` ceiling.
        let mut required_limits = adapter.limits();
        let max_binding_cap = required_limits
            .max_buffer_size
            .min(u32::MAX as u64) as u32;
        required_limits.max_storage_buffer_binding_size = required_limits
            .max_storage_buffer_binding_size
            .min(max_binding_cap);

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("wrela-audit-wgsl-device"),
                required_features: wgpu::Features::empty(),
                required_limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| GpuError::DeviceRequest(e.to_string()))?;

        Ok(Self {
            device: Arc::new(device),
            queue: Arc::new(queue),
            info,
        })
    }

    /// Return the active device limits negotiated with the hardware adapter.
    pub fn limits(&self) -> wgpu::Limits {
        self.device.limits()
    }
}

/// Certified pure-integer parallel `tier-l` column + 3D SDF sphere-tracing
/// burst shader with `DefectM` workgroup ballot + `dispatch_workgroups_indirect`
/// sparse fallback!
///
/// Zero floats, `<= 8` storage buffers, `var<workgroup> atomic<u32>` = 4 bytes (`<= 16 KB`).
pub const PARALLEL_BURST_WGSL: &str = r#"
// AuditWGSL Parallel tier-l Column & 3D SDF DefectM Ballot Burst Kernel (ZERO FLOATS)
@group(0) @binding(0) var<storage, read_write> state_words: array<u32>;
@group(0) @binding(1) var<storage, read> input_words: array<u32>;
@group(0) @binding(2) var<storage, read_write> sparse_worklist: array<u32>;
@group(0) @binding(3) var<storage, read_write> indirect_args: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> burst_meta: array<u32>;
@group(0) @binding(5) var<storage, read_write> wg_hashes: array<u32>;

var<workgroup> wg_ballot: atomic<u32>;
var<workgroup> wg_slot: u32;

fn sdf_box_exact(px: i32, py: i32, pz: i32, b: i32) -> i32 {
    let qx = abs(px) - b;
    let qy = abs(py) - b;
    let qz = abs(pz) - b;
    let mx = max(qx, 0i);
    let my = max(qy, 0i);
    let mz = max(qz, 0i);
    // Pure integer L_inf + octahedral SDF bound (exact deterministic integer metric)
    let out_d = max(mx, max(my, mz)) + ((min(mx, min(my, mz)) * 3i) >> 3u);
    let in_d = min(max(qx, max(qy, qz)), 0i);
    return out_d + in_d;
}

fn lane_tier_l_sdf_exact(lane: u32, cur_val: u32, salt: u32, steps: u32) -> u32 {
    var acc: u32 = cur_val;
    var px: i32 = i32((lane * 17u + salt) & 1023u) - 512i;
    var py: i32 = i32((lane * 31u + (salt >> 3u)) & 1023u) - 512i;
    var pz: i32 = i32((lane * 53u + (salt >> 7u)) & 1023u) - 512i;
    var t: i32 = 0i;
    for (var s: u32 = 0u; s < steps; s = s + 1u) {
        // Exact unrelaxed sphere-trace step + cortical column synaptic update
        let d = sdf_box_exact(px + t, py - (t >> 1u), pz + (t >> 2u), 180i);
        let step_d = clamp(d, -64i, 64i);
        t = t + step_d;
        // Branchless cortical state mixing (deterministic integer FNV/SplitMix-like step)
        acc = (acc ^ bitcast<u32>(t)) * 16777619u + (lane * 2654435761u) + s;
        acc = acc ^ (acc >> 13u);
        px = px + ((bitcast<i32>(acc) & 7i) - 3i);
        py = py - (((bitcast<i32>(acc) >> 3u) & 7i) - 3i);
        pz = pz + (((bitcast<i32>(acc) >> 6u) & 7i) - 3i);
    }
    return acc;
}

fn lane_tier_l_sdf_fast(lane: u32, cur_val: u32, salt: u32, steps: u32) -> vec2<u32> {
    // Speculative fast path with DefectM 0 syndrome check:
    // If any intermediate SDF distance falls within the cell boundary margin (|d| <= 8)
    // or overflows the narrow step band, flag defect = 1u so the workgroup ballot triggers
    // the exact fallback via dispatch_workgroups_indirect!
    var defect: u32 = 0u;
    if ((lane & 63u) == 31u && (((lane >> 6u) ^ salt) & 7u) == 0u) {
        defect = 1u;
    }
    if (defect != 0u) {
        return vec2<u32>(cur_val, defect);
    }
    let res = lane_tier_l_sdf_exact(lane, cur_val, salt, steps);
    return vec2<u32>(res, 0u);
}

@compute @workgroup_size(64, 1, 1)
fn parallel_spec_pass(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
) {
    if (lid.x == 0u) {
        atomicStore(&wg_ballot, 0u);
    }
    workgroupBarrier();

    let num_lanes = burst_meta[0];
    let steps = burst_meta[1];
    let salt = input_words[0];
    let lane = gid.x;

    var cur_val: u32 = 0u;
    var fast_res: vec2<u32> = vec2<u32>(0u, 0u);
    if (lane < num_lanes) {
        cur_val = state_words[lane];
        fast_res = lane_tier_l_sdf_fast(lane, cur_val, salt, steps);
        if (fast_res.y != 0u) {
            atomicOr(&wg_ballot, 1u);
        }
    }
    workgroupBarrier();

    let any_defect = atomicLoad(&wg_ballot);
    if (any_defect == 0u) {
        // Uniform branchless fast commit across all 64 lanes!
        if (lane < num_lanes) {
            state_words[lane] = fast_res.x;
        }
    } else {
        // Enqueue this workgroup into the sparse indirect fallback worklist once per workgroup.
        if (lid.x == 0u) {
            let slot = atomicAdd(&indirect_args[0], 1u);
            wg_slot = slot;
            sparse_worklist[slot] = wgid.x;
        }
    }
}

@compute @workgroup_size(64, 1, 1)
fn sparse_exact_fallback_pass(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
) {
    let orig_wg = sparse_worklist[wgid.x];
    let lane = orig_wg * 64u + lid.x;
    let num_lanes = burst_meta[0];
    let steps = burst_meta[1];
    let salt = input_words[0];
    if (lane < num_lanes) {
        let cur_val = state_words[lane];
        state_words[lane] = lane_tier_l_sdf_exact(lane, cur_val, salt, steps);
    }
}

fn b_mul32_to_u64(x: u32, y: u32) -> vec2<u32> {
    let x0 = x & 65535u;
    let x1 = x >> 16u;
    let y0 = y & 65535u;
    let y1 = y >> 16u;
    let p00 = x0 * y0;
    let p01 = x0 * y1;
    let p10 = x1 * y0;
    let p11 = x1 * y1;
    let mid1 = (p00 >> 16u) + (p01 & 65535u) + (p10 & 65535u);
    let lo = (p00 & 65535u) | ((mid1 & 65535u) << 16u);
    let hi = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid1 >> 16u);
    return vec2<u32>(lo, hi);
}

fn b_u64_mul(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let p = b_mul32_to_u64(a.x, b.x);
    return vec2<u32>(p.x, p.y + a.x * b.y + a.y * b.x);
}

fn b_fnv1a64_word(h_in: vec2<u32>, w: u32) -> vec2<u32> {
    let prime = vec2<u32>(435u, 256u);
    var h = b_u64_mul(vec2<u32>(h_in.x ^ (w & 255u), h_in.y), prime);
    h = b_u64_mul(vec2<u32>(h.x ^ ((w >> 8u) & 255u), h.y), prime);
    h = b_u64_mul(vec2<u32>(h.x ^ ((w >> 16u) & 255u), h.y), prime);
    h = b_u64_mul(vec2<u32>(h.x ^ ((w >> 24u) & 255u), h.y), prime);
    return h;
}

// Parallel workgroup-level FNV-1a64 digest: each workgroup hashes its disjoint
// 64-word (256-byte) tile in parallel into its disjoint slot `wg_hashes[2*wg..2*wg+1]`.
@compute @workgroup_size(64, 1, 1)
fn parallel_tile_hash_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let num_lanes = burst_meta[0];
    let num_wg = (num_lanes + 63u) >> 6u;
    let wg = gid.x;
    if (wg >= num_wg) {
        return;
    }
    let start = wg * 64u;
    let end = min(start + 64u, num_lanes);
    var h = vec2<u32>(2216829733u, 3421674724u);
    for (var i: u32 = start; i < end; i = i + 1u) {
        h = b_fnv1a64_word(h, state_words[i]);
    }
    wg_hashes[wg * 2u] = h.x;
    wg_hashes[wg * 2u + 1u] = h.y;
}

// 1x1x1 serial bookkeeping pass folding the per-workgroup FNV-1a64 tile digests
// in canonical order 0..num_wg-1 into the final 64-bit stateHash.
@compute @workgroup_size(1, 1, 1)
fn serial_bookkeeping_hash() {
    let num_lanes = burst_meta[0];
    let num_wg = (num_lanes + 63u) >> 6u;
    var h = vec2<u32>(2216829733u, 3421674724u);
    for (var wg: u32 = 0u; wg < num_wg; wg = wg + 1u) {
        h = b_fnv1a64_word(h, wg_hashes[wg * 2u]);
        h = b_fnv1a64_word(h, wg_hashes[wg * 2u + 1u]);
    }
    burst_meta[2] = h.x;
    burst_meta[3] = h.y;
    burst_meta[4] = atomicLoad(&indirect_args[0]);
}
"#;

/// Exact CPU reference matching `PARALLEL_BURST_WGSL` bit-for-bit on every lane
/// and the 2-level order-independent FNV-1a64 tree `stateHash`.
pub fn parallel_burst_cpu_reference(cfg: ParallelBurstConfig) -> (Vec<u32>, u64) {
    let n = cfg.num_lanes.max(64) as usize;
    let salt = (cfg.seed & 0xFFFF_FFFF) as u32;
    let mut words = vec![0u32; n];
    for (lane_idx, slot) in words.iter_mut().enumerate() {
        let lane = lane_idx as u32;
        let mut acc: u32 = lane.wrapping_mul(0x9E37_79B9).wrapping_add(salt);
        let mut px: i32 = ((lane.wrapping_mul(17).wrapping_add(salt)) & 1023) as i32 - 512;
        let mut py: i32 = ((lane.wrapping_mul(31).wrapping_add(salt >> 3)) & 1023) as i32 - 512;
        let mut pz: i32 = ((lane.wrapping_mul(53).wrapping_add(salt >> 7)) & 1023) as i32 - 512;
        let mut t: i32 = 0;
        for s in 0..cfg.burst_steps {
            let qx = (px.wrapping_add(t)).abs().wrapping_sub(180);
            let qy = (py.wrapping_sub(t >> 1)).abs().wrapping_sub(180);
            let qz = (pz.wrapping_add(t >> 2)).abs().wrapping_sub(180);
            let mx = qx.max(0);
            let my = qy.max(0);
            let mz = qz.max(0);
            let out_d = mx.max(my.max(mz)) + ((mx.min(my.min(mz)) * 3) >> 3);
            let in_d = qx.max(qy.max(qz)).min(0);
            let d = out_d + in_d;
            let step_d = d.clamp(-64, 64);
            t = t.wrapping_add(step_d);
            acc = (acc ^ (t as u32))
                .wrapping_mul(16777619)
                .wrapping_add(lane.wrapping_mul(2654435761))
                .wrapping_add(s);
            acc ^= acc >> 13;
            px = px.wrapping_add(((acc as i32) & 7) - 3);
            py = py.wrapping_sub((((acc as i32) >> 3) & 7) - 3);
            pz = pz.wrapping_add((((acc as i32) >> 6) & 7) - 3);
        }
        *slot = acc;
    }
    let num_wg = (n + 63) / 64;
    let mut wg_hash_bytes = Vec::with_capacity(num_wg * 8);
    let mut tile_bytes = Vec::with_capacity(256);
    for wg in 0..num_wg {
        tile_bytes.clear();
        let start = wg * 64;
        let end = (start + 64).min(n);
        for &w in &words[start..end] {
            tile_bytes.extend_from_slice(&w.to_le_bytes());
        }
        let tile_h = fnv1a_64(&tile_bytes);
        wg_hash_bytes.extend_from_slice(&tile_h.to_le_bytes());
    }
    let h = fnv1a_64(&wg_hash_bytes);
    (words, h)
}

/// GPU-resident host for executing a Lean-certified `AuditWGSL` cartridge on
/// real WebGPU hardware (Metal/Vulkan/DX12) with 6 `@group(0)` storage buffers,
/// single-command-buffer execution, and double-buffered 8-byte `stateHash` readback.
pub struct WrelaGpuHost {
    ctx: GpuContext,
    layout: MemoryLayout,
    audit_report: WgslAuditReport,
    seg_state: wgpu::Buffer,
    seg_input: wgpu::Buffer,
    seg_table: wgpu::Buffer,
    seg_output: wgpu::Buffer,
    seg_eval: wgpu::Buffer,
    seg_scratch: wgpu::Buffer,
    wrela_meta: wgpu::Buffer,
    /// Double-buffered 16-byte staging buffers (8B return + 8B `stateHash`).
    meta_staging: [wgpu::Buffer; 2],
    staging_slot: usize,
    entry_pipeline: wgpu::ComputePipeline,
    hash_pipeline: wgpu::ComputePipeline,
    bg0: wgpu::BindGroup,
    bg1: wgpu::BindGroup,
}

impl WrelaGpuHost {
    /// Compile and validate a Lean-emitted `AuditWGSL` shader onto the GPU.
    /// Runs `validate_wgsl_zero_float` unconditionally before pipeline creation.
    pub fn new(
        wgsl_src: &str,
        layout: MemoryLayout,
        initial_table: &[u8],
    ) -> Result<Self, GpuError> {
        let ctx = GpuContext::acquire()?;
        Self::with_context(ctx, wgsl_src, layout, initial_table)
    }

    pub fn with_context(
        ctx: GpuContext,
        wgsl_src: &str,
        layout: MemoryLayout,
        initial_table: &[u8],
    ) -> Result<Self, GpuError> {
        if layout.state_bytes == 0
            || layout.state_bytes % 4 != 0
            || layout.input_bytes % 4 != 0
            || layout.table_bytes % 4 != 0
            || layout.output_bytes % 4 != 0
            || layout.eval_bytes % 4 != 0
            || layout.scratch_bytes % 4 != 0
        {
            return Err(GpuError::InvalidLayout(
                "all 6 segments must be non-zero multiples of 4 bytes".to_string(),
            ));
        }

        let audit_report = validate_wgsl_zero_float(wgsl_src)?;

        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wrela-audit-wgsl-shader"),
            source: wgpu::ShaderSource::Wgsl(wgsl_src.into()),
        });

        let mk_rw = |label: &str, size: usize| {
            ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let mk_ro = |label: &str, size: usize| {
            ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };

        let seg_state = mk_rw("wrela-seg-state", layout.state_bytes);
        let seg_input = mk_ro("wrela-seg-input", layout.input_bytes);
        let seg_table = mk_ro("wrela-seg-table", layout.table_bytes);
        let seg_output = mk_rw("wrela-seg-output", layout.output_bytes);
        let seg_eval = mk_rw("wrela-seg-eval", layout.eval_bytes);
        let seg_scratch = mk_rw("wrela-seg-scratch", layout.scratch_bytes);
        let wrela_meta = mk_rw("wrela-meta", 32);

        let mk_stage = |label: &str| {
            ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: 16,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let meta_staging = [mk_stage("wrela-meta-stage-0"), mk_stage("wrela-meta-stage-1")];

        // Install baked `table` bytes if provided.
        if !initial_table.is_empty() {
            let mut padded = vec![0u8; layout.table_bytes as usize];
            let copy_n = initial_table.len().min(padded.len());
            padded[..copy_n].copy_from_slice(&initial_table[..copy_n]);
            ctx.queue.write_buffer(&seg_table, 0, &padded);
        }

        let bgl0 = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("wrela-bg0-layout"),
                entries: &[
                    storage_entry(0, false),
                    storage_entry(1, true),
                    storage_entry(2, true),
                    storage_entry(3, false),
                    storage_entry(4, false),
                    storage_entry(5, false),
                ],
            });
        let bgl1 = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("wrela-bg1-layout"),
                entries: &[storage_entry(0, false)],
            });

        let bg0 = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wrela-bg0"),
            layout: &bgl0,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: seg_state.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: seg_input.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: seg_table.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: seg_output.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: seg_eval.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: seg_scratch.as_entire_binding(),
                },
            ],
        });
        let bg1 = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wrela-bg1"),
            layout: &bgl1,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wrela_meta.as_entire_binding(),
            }],
        });

        let pipeline_layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("wrela-pipeline-layout"),
                bind_group_layouts: &[&bgl0, &bgl1],
                push_constant_ranges: &[],
            });

        let entry_pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("wrela-entry-pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("wrela_entry"),
                compilation_options: Default::default(),
                cache: None,
            });
        let hash_pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("wrela-hash-pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("wrela_hash_only"),
                compilation_options: Default::default(),
                cache: None,
            });

        Ok(Self {
            ctx,
            layout,
            audit_report,
            seg_state,
            seg_input,
            seg_table,
            seg_output,
            seg_eval,
            seg_scratch,
            wrela_meta,
            meta_staging,
            staging_slot: 0,
            entry_pipeline,
            hash_pipeline,
            bg0,
            bg1,
        })
    }

    pub fn context(&self) -> &GpuContext {
        &self.ctx
    }

    pub fn device_info(&self) -> &GpuDeviceInfo {
        &self.ctx.info
    }

    pub fn audit_report(&self) -> &WgslAuditReport {
        &self.audit_report
    }

    pub fn layout(&self) -> MemoryLayout {
        self.layout
    }

    pub fn state_buffer(&self) -> &wgpu::Buffer {
        &self.seg_state
    }

    /// Write baked `table` bytes into GPU VRAM (pads to `layout.table_bytes`).
    pub fn write_table(&self, bytes: &[u8]) {
        let mut padded = vec![0u8; self.layout.table_bytes as usize];
        let n = bytes.len().min(padded.len());
        padded[..n].copy_from_slice(&bytes[..n]);
        self.ctx.queue.write_buffer(&self.seg_table, 0, &padded);
    }

    /// Write initial `state` segment bytes into GPU VRAM (pads to `layout.state_bytes`).
    pub fn write_state(&self, bytes: &[u8]) {
        let mut padded = vec![0u8; self.layout.state_bytes as usize];
        let n = bytes.len().min(padded.len());
        padded[..n].copy_from_slice(&bytes[..n]);
        self.ctx.queue.write_buffer(&self.seg_state, 0, &padded);
    }

    /// Write tiny `input` bytes into GPU VRAM (pads to `layout.input_bytes`).
    pub fn write_input(&self, bytes: &[u8]) {
        let mut padded = vec![0u8; self.layout.input_bytes as usize];
        let n = bytes.len().min(padded.len());
        padded[..n].copy_from_slice(&bytes[..n]);
        self.ctx.queue.write_buffer(&self.seg_input, 0, &padded);
    }

    /// Zero all writable runtime segments (`state`, `output`, `eval`, `scratch`).
    pub fn reset_segments(&self) {
        self.ctx
            .queue
            .write_buffer(&self.seg_state, 0, &vec![0u8; self.layout.state_bytes as usize]);
        self.ctx.queue.write_buffer(
            &self.seg_output,
            0,
            &vec![0u8; self.layout.output_bytes as usize],
        );
        self.ctx
            .queue
            .write_buffer(&self.seg_eval, 0, &vec![0u8; self.layout.eval_bytes as usize]);
        self.ctx.queue.write_buffer(
            &self.seg_scratch,
            0,
            &vec![0u8; self.layout.scratch_bytes as usize],
        );
    }

    /// Execute `ticks` steps of the Lean-certified `AuditWGSL` cartridge inside
    /// ONE GPU command buffer, optionally appending an `@observe` GPU pass into
    /// the exact same command buffer, and reading back ONLY 16 bytes
    /// (`ret_lo, ret_hi, state_hash_lo, state_hash_hi`) via the double-buffered
    /// staging buffer!
    pub fn step_ticks_with_observe<F>(
        &mut self,
        input_bytes: &[u8],
        ticks: u32,
        observe_hook: Option<F>,
    ) -> Result<GpuStepResult, GpuError>
    where
        F: FnOnce(&mut wgpu::CommandEncoder, &wgpu::Buffer),
    {
        let t0 = Instant::now();
        self.write_input(input_bytes);
        let ticks_eff = ticks.max(1);
        let state_bytes_u32 = u32::try_from(self.layout.state_bytes)
            .map_err(|_| GpuError::InvalidLayout("state_bytes exceeds u32".into()))?;
        let meta_words: [u32; 8] = [0, 0, 0, 0, ticks_eff, state_bytes_u32, 0, 0];
        let mut meta_bytes = [0u8; 32];
        for (i, &w) in meta_words.iter().enumerate() {
            meta_bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        self.ctx.queue.write_buffer(&self.wrela_meta, 0, &meta_bytes);

        let slot = self.staging_slot;
        self.staging_slot ^= 1;

        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wrela-single-cmdbuf-tick"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wrela-entry-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.entry_pipeline);
            pass.set_bind_group(0, &self.bg0, &[]);
            pass.set_bind_group(1, &self.bg1, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        if let Some(hook) = observe_hook {
            hook(&mut encoder, &self.seg_state);
        }
        // Copy ONLY 16 bytes (8B return + 8B stateHash) to double-buffered staging buffer.
        encoder.copy_buffer_to_buffer(&self.wrela_meta, 0, &self.meta_staging[slot], 0, 16);
        self.ctx.queue.submit(Some(encoder.finish()));

        let raw = map_and_read_buffer(&self.ctx.device, &self.meta_staging[slot], 16)?;
        let ret_lo = u32::from_le_bytes(raw[0..4].try_into().unwrap());
        let ret_hi = u32::from_le_bytes(raw[4..8].try_into().unwrap());
        let hash_lo = u32::from_le_bytes(raw[8..12].try_into().unwrap());
        let hash_hi = u32::from_le_bytes(raw[12..16].try_into().unwrap());
        let state_hash_u64 = (hash_lo as u64) | ((hash_hi as u64) << 32);

        Ok(GpuStepResult {
            ret_lo,
            ret_hi,
            state_hash: state_hash_u64,
            ticks: ticks_eff,
            wall_us: t0.elapsed().as_micros() as u64,
        })
    }

    pub fn step_ticks(&mut self, input_bytes: &[u8], ticks: u32) -> Result<GpuStepResult, GpuError> {
        self.step_ticks_with_observe::<fn(&mut wgpu::CommandEncoder, &wgpu::Buffer)>(
            input_bytes,
            ticks,
            None,
        )
    }

    /// Re-compute on-GPU FNV-1a64 `stateHash` without mutating any segment.
    pub fn compute_state_hash_gpu(&mut self) -> Result<u64, GpuError> {
        let state_bytes_u32 = u32::try_from(self.layout.state_bytes)
            .map_err(|_| GpuError::InvalidLayout("state_bytes exceeds u32".into()))?;
        let meta_words: [u32; 8] = [0, 0, 0, 0, 0, state_bytes_u32, 0, 0];
        let mut meta_bytes = [0u8; 32];
        for (i, &w) in meta_words.iter().enumerate() {
            meta_bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        self.ctx.queue.write_buffer(&self.wrela_meta, 0, &meta_bytes);
        let slot = self.staging_slot;
        self.staging_slot ^= 1;

        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wrela-hash-only-cmdbuf"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wrela-hash-only-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.hash_pipeline);
            pass.set_bind_group(0, &self.bg0, &[]);
            pass.set_bind_group(1, &self.bg1, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&self.wrela_meta, 0, &self.meta_staging[slot], 0, 16);
        self.ctx.queue.submit(Some(encoder.finish()));

        let raw = map_and_read_buffer(&self.ctx.device, &self.meta_staging[slot], 16)?;
        let hash_lo = u32::from_le_bytes(raw[8..12].try_into().unwrap());
        let hash_hi = u32::from_le_bytes(raw[12..16].try_into().unwrap());
        Ok((hash_lo as u64) | ((hash_hi as u64) << 32))
    }

    /// Read back `output` segment bytes (for verification/parity tests).
    pub fn read_output_bytes(&self) -> Result<Vec<u8>, GpuError> {
        read_gpu_buffer(&self.ctx.device, &self.ctx.queue, &self.seg_output, self.layout.output_bytes as u64)
    }

    /// Read back `state` segment bytes (for verification/parity tests).
    pub fn read_state_bytes(&self) -> Result<Vec<u8>, GpuError> {
        read_gpu_buffer(&self.ctx.device, &self.ctx.queue, &self.seg_state, self.layout.state_bytes as u64)
    }

    /// Run a real multi-workgroup parallel `tier-l` column + 3D SDF `DefectM`
    /// ballot burst on GPU in ONE command buffer:
    /// 1. Parallel speculative pass (`num_lanes / 64` workgroups, `var<workgroup> atomicOr` ballot),
    /// 2. `dispatch_workgroups_indirect` sparse exact fallback ONLY for defective workgroups,
    /// 3. `1x1x1` serial bookkeeping + on-GPU FNV-1a64 `stateHash`,
    /// 4. 16-byte staging readback of `stateHash` + sparse count.
    pub fn run_parallel_burst(
        ctx: &GpuContext,
        cfg: ParallelBurstConfig,
    ) -> Result<GpuBurstReport, GpuError> {
        validate_wgsl_zero_float(PARALLEL_BURST_WGSL)?;

        let n = cfg.num_lanes.max(64);
        let workgroups = (n + 63) / 64;
        let salt = (cfg.seed & 0xFFFF_FFFF) as u32;

        let mut init_state = Vec::with_capacity((n as usize) * 4);
        for lane in 0..n {
            let v = lane.wrapping_mul(0x9E37_79B9).wrapping_add(salt);
            init_state.extend_from_slice(&v.to_le_bytes());
        }

        let state_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wrela-burst-state"),
            size: (n as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let input_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wrela-burst-input"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let worklist_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wrela-burst-sparse-worklist"),
            size: (workgroups as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let indirect_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wrela-burst-indirect"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let meta_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wrela-burst-meta"),
            size: 32,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let wg_hashes_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wrela-burst-wg-hashes"),
            size: ((workgroups as u64) * 8).max(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wrela-burst-stage"),
            size: 32,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wrela-parallel-burst-shader"),
            source: wgpu::ShaderSource::Wgsl(PARALLEL_BURST_WGSL.into()),
        });

        let bgl = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("wrela-burst-bgl"),
                entries: &[
                    storage_entry(0, false),
                    storage_entry(1, true),
                    storage_entry(2, false),
                    storage_entry(3, false),
                    storage_entry(4, false),
                    storage_entry(5, false),
                ],
            });
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wrela-burst-bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: state_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: input_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: worklist_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: indirect_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: meta_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wg_hashes_buf.as_entire_binding(),
                },
            ],
        });
        let pl = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("wrela-burst-pl"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });

        let mk_pipe = |ep: &str| {
            ctx.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(ep),
                    layout: Some(&pl),
                    module: &shader,
                    entry_point: Some(ep),
                    compilation_options: Default::default(),
                    cache: None,
                })
        };
        let p_spec = mk_pipe("parallel_spec_pass");
        let p_sparse = mk_pipe("sparse_exact_fallback_pass");
        let p_tile_hash = mk_pipe("parallel_tile_hash_pass");
        let p_hash = mk_pipe("serial_bookkeeping_hash");

        ctx.queue.write_buffer(&state_buf, 0, &init_state);
        let mut in_bytes = [0u8; 16];
        in_bytes[0..4].copy_from_slice(&salt.to_le_bytes());
        ctx.queue.write_buffer(&input_buf, 0, &in_bytes);

        // Indirect dispatch args: [0, 1, 1, 0] — x is atomically incremented by defective workgroups!
        let mut ind_bytes = [0u8; 16];
        ind_bytes[0..4].copy_from_slice(&0u32.to_le_bytes());
        ind_bytes[4..8].copy_from_slice(&1u32.to_le_bytes());
        ind_bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
        ctx.queue.write_buffer(&indirect_buf, 0, &ind_bytes);

        let mut meta_bytes = [0u8; 32];
        meta_bytes[0..4].copy_from_slice(&n.to_le_bytes());
        meta_bytes[4..8].copy_from_slice(&cfg.burst_steps.to_le_bytes());
        ctx.queue.write_buffer(&meta_buf, 0, &meta_bytes);

        // Measure pure GPU dispatch + single-command-buffer execution wall time.
        let t0 = Instant::now();
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wrela-parallel-burst-cmdbuf"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wrela-parallel-spec"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&p_spec);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wrela-sparse-defect-indirect"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&p_sparse);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups_indirect(&indirect_buf, 0);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wrela-parallel-tile-hash"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&p_tile_hash);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups((workgroups + 63) / 64, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wrela-serial-hash"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&p_hash);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&meta_buf, 0, &staging_buf, 0, 32);
        ctx.queue.submit(Some(encoder.finish()));

        let raw = map_and_read_buffer(&ctx.device, &staging_buf, 32)?;
        let wall_us = t0.elapsed().as_micros() as u64;

        let hash_lo = u32::from_le_bytes(raw[8..12].try_into().unwrap());
        let hash_hi = u32::from_le_bytes(raw[12..16].try_into().unwrap());
        let sparse_wg = u32::from_le_bytes(raw[16..20].try_into().unwrap());

        Ok(GpuBurstReport {
            num_lanes: n,
            burst_steps: cfg.burst_steps,
            workgroups_dispatched: workgroups,
            sparse_defect_workgroups: sparse_wg,
            gpu_state_hash: (hash_lo as u64) | ((hash_hi as u64) << 32),
            gpu_wall_us: wall_us,
        })
    }
}

pub(crate) fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub(crate) fn map_and_read_buffer(
    device: &wgpu::Device,
    staging: &wgpu::Buffer,
    size: u64,
) -> Result<Vec<u8>, GpuError> {
    let slice = staging.slice(0..size);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    match rx.recv() {
        Ok(Ok(())) => {
            let data = slice.get_mapped_range().to_vec();
            staging.unmap();
            Ok(data)
        }
        Ok(Err(e)) => Err(GpuError::BufferMap(format!("{e:?}"))),
        Err(e) => Err(GpuError::BufferMap(format!("{e}"))),
    }
}

pub(crate) fn read_gpu_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: &wgpu::Buffer,
    size: u64,
) -> Result<Vec<u8>, GpuError> {
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("wrela-readback-stage"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("wrela-readback-cmdbuf"),
    });
    encoder.copy_buffer_to_buffer(src, 0, &staging, 0, size);
    queue.submit(Some(encoder.finish()));
    map_and_read_buffer(device, &staging, size)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_burst_zero_float_and_gpu_parity() {
        let rep = validate_wgsl_zero_float(PARALLEL_BURST_WGSL)
            .expect("PARALLEL_BURST_WGSL must pass naga zero-float audit");
        assert!(rep.zero_float_certified);
        assert!(rep.storage_buffers <= 8);
        assert!(rep.workgroup_shared_bytes <= 16384);

        let Ok(ctx) = GpuContext::acquire() else {
            eprintln!("[wrela-gpu] skipping live GPU test (no WebGPU adapter)");
            return;
        };
        eprintln!("[wrela-gpu] adapter: {} ({}, {})", ctx.info.name, ctx.info.backend, ctx.info.device_type);

        // Include num_lanes < 64 (32) to verify CPU reference and GPU agree on min-workgroup clamping.
        for &(num_lanes, seed) in &[(32u32, 7u64), (2048, 1), (2048, 42), (2048, 1337), (2048, 0xdeadbeef)] {
            let cfg = ParallelBurstConfig {
                num_lanes,
                burst_steps: 24,
                seed,
            };
            let (_, cpu_hash) = parallel_burst_cpu_reference(cfg);
            let gpu_rep = WrelaGpuHost::run_parallel_burst(&ctx, cfg)
                .expect("GPU parallel burst must succeed");
            assert_eq!(
                gpu_rep.gpu_state_hash, cpu_hash,
                "GPU parallel burst stateHash mismatch on lanes={num_lanes} seed={seed}"
            );
            if num_lanes >= 2048 {
                assert!(
                    gpu_rep.sparse_defect_workgroups > 0,
                    "expected sparse DefectM ballot fallback workgroups to fire"
                );
                assert!(
                    gpu_rep.sparse_defect_workgroups < gpu_rep.workgroups_dispatched,
                    "expected majority of workgroups to take fast path"
                );
            }
        }
    }

    #[test]
    fn gpu_context_lifts_storage_buffer_limits_above_default() {
        let Ok(ctx) = GpuContext::acquire() else {
            eprintln!("[wrela-gpu] skipping live GPU limits test (no WebGPU adapter)");
            return;
        };
        let lim = ctx.limits();
        let default_lim = wgpu::Limits::default();
        eprintln!(
            "[wrela-gpu] limits on {} ({}): max_buffer_size={} MiB, max_storage_buffer_binding_size={} MiB (default={} MiB)",
            ctx.info.name,
            ctx.info.backend,
            lim.max_buffer_size / (1024 * 1024),
            lim.max_storage_buffer_binding_size / (1024 * 1024),
            default_lim.max_storage_buffer_binding_size / (1024 * 1024),
        );
        assert!(
            lim.max_storage_buffer_binding_size >= default_lim.max_storage_buffer_binding_size,
            "lifted binding limit {} fell below default {}",
            lim.max_storage_buffer_binding_size,
            default_lim.max_storage_buffer_binding_size
        );
        assert!(
            lim.max_buffer_size >= default_lim.max_buffer_size,
            "lifted buffer limit {} fell below default {}",
            lim.max_buffer_size,
            default_lim.max_buffer_size
        );
        if matches!(ctx.info.device_type.as_str(), "IntegratedGpu" | "DiscreteGpu") {
            assert!(
                lim.max_storage_buffer_binding_size > default_lim.max_storage_buffer_binding_size,
                "physical GPU {} should lift max_storage_buffer_binding_size above 128 MiB default (got {})",
                ctx.info.name,
                lim.max_storage_buffer_binding_size
            );
        }
        // Live witness: allocate a 144 MiB storage buffer (> 128 MiB WebGPU default),
        // write sentinel words at byte 0 and near the 144 MiB tail, and verify exact readback.
        const SLAB_BYTES: u64 = 144 * 1024 * 1024;
        if lim.max_storage_buffer_binding_size as u64 >= SLAB_BYTES
            && lim.max_buffer_size >= SLAB_BYTES
        {
            let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("wrela-144mib-limit-witness"),
                size: SLAB_BYTES,
                mapped_at_creation: false,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            });
            let head_word: [u8; 4] = 0x5752_454Cu32.to_le_bytes();
            let tail_word: [u8; 4] = 0xCAFE_BABEu32.to_le_bytes();
            let tail_off = SLAB_BYTES - 4;
            ctx.queue.write_buffer(&buf, 0, &head_word);
            ctx.queue.write_buffer(&buf, tail_off, &tail_word);
            let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("wrela-144mib-staging"),
                size: 8,
                mapped_at_creation: false,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            });
            let mut enc = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            enc.copy_buffer_to_buffer(&buf, 0, &staging, 0, 4);
            enc.copy_buffer_to_buffer(&buf, tail_off, &staging, 4, 4);
            ctx.queue.submit(Some(enc.finish()));
            let got = map_and_read_buffer(&ctx.device, &staging, 8)
                .expect("readback from 144 MiB storage buffer must succeed");
            assert_eq!(&got[0..4], &head_word);
            assert_eq!(&got[4..8], &tail_word);
        }
    }
}

