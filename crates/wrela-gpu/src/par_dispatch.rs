//! Phase 30: Parallel `@workgroup_size(256)` Multi-Dispatch & Polyhedral Time-Skewed
//! `var<workgroup>` Stencil Execution Engine on Real WebGPU Hardware (Apple Metal / Vulkan / DX12).
//!
//! Strictly syntax-blind on `.Wrela` source: executes only Lean-certified pure-integer
//! `AuditWGSL` shaders (checked by `validate_wgsl_zero_float` before pipeline creation)
//! inside a single `wgpu::CommandEncoder` with automatic pass barriers and deterministic
//! FNV-1a `stateHash` verification.

use crate::audit::validate_wgsl_zero_float;
use crate::host::{GpuContext, GpuDeviceInfo, GpuError};
use std::time::Instant;
use wrela_host::fnv1a_64;

/// A single barrier-separated parallel `@workgroup_size(256)` pass to execute in a
/// single command encoder.
#[derive(Debug, Clone)]
pub enum ParPassSpec {
    /// Per-element disjoint `forEachShear` reading frozen `seg_scratch` and writing `seg_state`.
    Shear {
        wgsl: String,
        card: u32,
    },
    /// Per-edge conserving `atomicAdd` `forEdgeFlux` reading frozen `seg_scratch` and `edges_uv`.
    Flux {
        wgsl: String,
        edges_uv: Vec<u32>,
    },
    /// Single-level `@workgroup_size(256)` tree reduction reading `seg_state` into `wg_partials`.
    Reduce {
        wgsl: String,
        card: u32,
        out_word_off: u32,
    },
    /// Two-level on-GPU `@workgroup_size(256)` tree reduction: Level-1 writes workgroup partials
    /// to `wg_partials`, and Level-2 collapses them to a single scalar at `wg_out[out_word_off]`
    /// inside the SAME `wgpu::CommandEncoder` (zero CPU summation!).
    ReduceTwoLevel {
        wgsl_level1: String,
        wgsl_level2: String,
        card: u32,
        out_word_off: u32,
    },
}

/// Output of executing a multi-pass `@workgroup_size(256)` schedule on real WebGPU.
#[derive(Debug, Clone)]
pub struct ParScheduleResult {
    pub device: GpuDeviceInfo,
    pub state_words: Vec<u32>,
    pub partials_words: Vec<u32>,
    pub reduced_words: Vec<u32>,
    pub state_hash: u64,
    pub wall_us: u64,
    pub passes_executed: usize,
}

/// Output of running a 3D stencil burst on real WebGPU.
#[derive(Debug, Clone)]
pub struct StencilRunResult {
    pub device: GpuDeviceInfo,
    pub grid: Vec<i32>,
    pub state_hash: u64,
    pub wall_us: u64,
    pub dispatches: u32,
    pub total_ticks: u32,
}

/// 3-way real-hardware GPU stencil benchmark comparing:
/// 1. `@workgroup_size(1)` 1-thread baseline (`baseline_1t_us`)
/// 2. Untiled `@workgroup_size(256)` parallel GPU (`untiled_256_us`)
/// 3. Lean-certified `K`-step time-skewed `var<workgroup>` polyhedral tiled GPU (`poly_tiled_us`)
#[derive(Debug, Clone)]
pub struct StencilBenchReport {
    pub device: GpuDeviceInfo,
    pub grid_dims: (u32, u32, u32),
    pub total_ticks: u32,
    pub temporal_depth_k: u32,
    pub baseline_1t_us: u64,
    pub untiled_256_us: u64,
    pub poly_tiled_us: u64,
    pub speedup_vs_1t: f64,
    pub speedup_vs_untiled: f64,
    pub cpu_state_hash: u64,
    pub gpu_1t_state_hash: u64,
    pub gpu_untiled_state_hash: u64,
    pub gpu_poly_tiled_state_hash: u64,
}

/// Exact little-endian FNV-1a 64-bit hash over `u32` words.
pub fn hash_u32_words(words: &[u32]) -> u64 {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    fnv1a_64(&bytes)
}

/// Exact little-endian FNV-1a 64-bit hash over `i32` grid cells.
pub fn hash_i32_grid(grid: &[i32]) -> u64 {
    let mut bytes = Vec::with_capacity(grid.len() * 4);
    for &v in grid {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fnv1a_64(&bytes)
}

fn read_storage_buffer_bytes(
    ctx: &GpuContext,
    src: &wgpu::Buffer,
    byte_len: u64,
) -> Result<Vec<u8>, GpuError> {
    let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("wrela-par-readback-staging"),
        size: byte_len,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wrela-par-readback-enc"),
        });
    enc.copy_buffer_to_buffer(src, 0, &staging, 0, byte_len);
    ctx.queue.submit(Some(enc.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = ctx.device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|e| GpuError::BufferMap(format!("channel recv error: {e}")))?
        .map_err(|e| GpuError::BufferMap(format!("map_async error: {e:?}")))?;
    let data = slice.get_mapped_range().to_vec();
    staging.unmap();
    Ok(data)
}

fn bytes_to_u32_vec(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn bytes_to_i32_vec(bytes: &[u8]) -> Vec<i32> {
    bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn u32_slice_as_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn i32_slice_as_bytes(grid: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(grid.len() * 4);
    for &v in grid {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Execute a multi-pass `@workgroup_size(256)` schedule in ONE `wgpu::CommandEncoder`
/// with automatic `seg_state -> seg_scratch` snapshot copies between passes so every
/// `forEachShear` and `forEdgeFlux` reads frozen `prev` state with zero data races!
pub fn execute_par_schedule(
    ctx: &GpuContext,
    initial_state_words: &[u32],
    passes: &[ParPassSpec],
) -> Result<ParScheduleResult, GpuError> {
    let state_bytes_len = (initial_state_words.len().max(1) * 4) as u64;
    let init_bytes = u32_slice_as_bytes(initial_state_words);

    let seg_state = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("wrela-par-seg-state"),
        size: state_bytes_len,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let seg_scratch = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("wrela-par-seg-scratch"),
        size: state_bytes_len,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let mut partials_words_len = initial_state_words.len().max(256);
    let mut reduced_words_len = 256usize;
    for pass in passes {
        match pass {
            ParPassSpec::Reduce { card, out_word_off, .. } => {
                let need = (*out_word_off as usize) + (card.div_ceil(256).max(1) as usize);
                partials_words_len = partials_words_len.max(need);
            }
            ParPassSpec::ReduceTwoLevel { card, out_word_off, .. } => {
                let wgs = card.div_ceil(256).max(1) as usize;
                partials_words_len = partials_words_len.max((*out_word_off as usize) + wgs);
                reduced_words_len = reduced_words_len.max((*out_word_off as usize) + 1);
            }
            _ => {}
        }
    }
    let partials_bytes_len = (partials_words_len * 4) as u64;
    let reduced_bytes_len = (reduced_words_len * 4) as u64;
    let wg_partials = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("wrela-par-wg-partials"),
        size: partials_bytes_len,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let wg_out = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("wrela-par-wg-out"),
        size: reduced_bytes_len,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    ctx.queue.write_buffer(&seg_state, 0, &init_bytes);
    ctx.queue.write_buffer(&seg_scratch, 0, &init_bytes);

    // Pre-audit and compile all pipelines outside the timed command-encoder submission.
    enum PreparedPass {
        Shear {
            pipeline: wgpu::ComputePipeline,
            bind_group: wgpu::BindGroup,
            wgs: u32,
        },
        Flux {
            pipeline: wgpu::ComputePipeline,
            bind_group: wgpu::BindGroup,
            wgs: u32,
        },
        Reduce {
            pipeline: wgpu::ComputePipeline,
            bind_group: wgpu::BindGroup,
            wgs: u32,
        },
        ReduceTwoLevel {
            pipe1: wgpu::ComputePipeline,
            bg1: wgpu::BindGroup,
            wgs1: u32,
            pipe2: wgpu::ComputePipeline,
            bg2: wgpu::BindGroup,
        },
    }

    let mut prepared = Vec::with_capacity(passes.len());
    for pass in passes {
        match pass {
            ParPassSpec::Shear { wgsl, card } => {
                validate_wgsl_zero_float(wgsl)?;
                let module = ctx
                    .device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("wrela-par-shear-wgsl"),
                        source: wgpu::ShaderSource::Wgsl(wgsl.as_str().into()),
                    });
                let pipeline =
                    ctx.device
                        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: Some("wrela-par-shear-pipe"),
                            layout: None,
                            module: &module,
                            entry_point: Some("main"),
                            compilation_options: Default::default(),
                            cache: None,
                        });
                let bgl = pipeline.get_bind_group_layout(0);
                let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("wrela-par-shear-bg"),
                    layout: &bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: seg_state.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: seg_scratch.as_entire_binding(),
                        },
                    ],
                });
                prepared.push(PreparedPass::Shear {
                    pipeline,
                    bind_group: bg,
                    wgs: card.div_ceil(256).max(1),
                });
            }
            ParPassSpec::Flux { wgsl, edges_uv } => {
                validate_wgsl_zero_float(wgsl)?;
                let edge_bytes = u32_slice_as_bytes(edges_uv);
                let edge_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("wrela-par-edges-uv"),
                    size: (edge_bytes.len().max(4)) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                if !edge_bytes.is_empty() {
                    ctx.queue.write_buffer(&edge_buf, 0, &edge_bytes);
                }
                let module = ctx
                    .device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("wrela-par-flux-wgsl"),
                        source: wgpu::ShaderSource::Wgsl(wgsl.as_str().into()),
                    });
                let pipeline =
                    ctx.device
                        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: Some("wrela-par-flux-pipe"),
                            layout: None,
                            module: &module,
                            entry_point: Some("main"),
                            compilation_options: Default::default(),
                            cache: None,
                        });
                let bgl = pipeline.get_bind_group_layout(0);
                let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("wrela-par-flux-bg"),
                    layout: &bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: seg_state.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: seg_scratch.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: edge_buf.as_entire_binding(),
                        },
                    ],
                });
                let num_edges = (edges_uv.len() / 2) as u32;
                prepared.push(PreparedPass::Flux {
                    pipeline,
                    bind_group: bg,
                    wgs: num_edges.div_ceil(256).max(1),
                });
            }
            ParPassSpec::Reduce {
                wgsl,
                card,
                out_word_off: _,
            } => {
                validate_wgsl_zero_float(wgsl)?;
                let module = ctx
                    .device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("wrela-par-reduce-wgsl"),
                        source: wgpu::ShaderSource::Wgsl(wgsl.as_str().into()),
                    });
                let pipeline =
                    ctx.device
                        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: Some("wrela-par-reduce-pipe"),
                            layout: None,
                            module: &module,
                            entry_point: Some("main"),
                            compilation_options: Default::default(),
                            cache: None,
                        });
                let bgl = pipeline.get_bind_group_layout(0);
                let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("wrela-par-reduce-bg"),
                    layout: &bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: seg_state.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wg_partials.as_entire_binding(),
                        },
                    ],
                });
                prepared.push(PreparedPass::Reduce {
                    pipeline,
                    bind_group: bg,
                    wgs: card.div_ceil(256).max(1),
                });
            }
            ParPassSpec::ReduceTwoLevel {
                wgsl_level1,
                wgsl_level2,
                card,
                out_word_off: _,
            } => {
                validate_wgsl_zero_float(wgsl_level1)?;
                validate_wgsl_zero_float(wgsl_level2)?;
                let mod1 = ctx
                    .device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("wrela-par-reduce-l1-wgsl"),
                        source: wgpu::ShaderSource::Wgsl(wgsl_level1.as_str().into()),
                    });
                let pipe1 =
                    ctx.device
                        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: Some("wrela-par-reduce-l1-pipe"),
                            layout: None,
                            module: &mod1,
                            entry_point: Some("main"),
                            compilation_options: Default::default(),
                            cache: None,
                        });
                let bgl1 = pipe1.get_bind_group_layout(0);
                let bg1 = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("wrela-par-reduce-l1-bg"),
                    layout: &bgl1,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: seg_state.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wg_partials.as_entire_binding(),
                        },
                    ],
                });
                let mod2 = ctx
                    .device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("wrela-par-reduce-l2-wgsl"),
                        source: wgpu::ShaderSource::Wgsl(wgsl_level2.as_str().into()),
                    });
                let pipe2 =
                    ctx.device
                        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: Some("wrela-par-reduce-l2-pipe"),
                            layout: None,
                            module: &mod2,
                            entry_point: Some("main"),
                            compilation_options: Default::default(),
                            cache: None,
                        });
                let bgl2 = pipe2.get_bind_group_layout(0);
                let bg2 = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("wrela-par-reduce-l2-bg"),
                    layout: &bgl2,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wg_partials.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wg_out.as_entire_binding(),
                        },
                    ],
                });
                prepared.push(PreparedPass::ReduceTwoLevel {
                    pipe1,
                    bg1,
                    wgs1: card.div_ceil(256).max(1),
                    pipe2,
                    bg2,
                });
            }
        }
    }

    let t0 = Instant::now();
    let mut enc = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wrela-par-schedule-single-enc"),
        });

    for p in &prepared {
        match p {
            PreparedPass::Shear {
                pipeline,
                bind_group,
                wgs,
            } => {
                enc.copy_buffer_to_buffer(&seg_state, 0, &seg_scratch, 0, state_bytes_len);
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("wrela-par-shear-pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(pipeline);
                cpass.set_bind_group(0, bind_group, &[]);
                cpass.dispatch_workgroups(*wgs, 1, 1);
            }
            PreparedPass::Flux {
                pipeline,
                bind_group,
                wgs,
            } => {
                enc.copy_buffer_to_buffer(&seg_state, 0, &seg_scratch, 0, state_bytes_len);
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("wrela-par-flux-pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(pipeline);
                cpass.set_bind_group(0, bind_group, &[]);
                cpass.dispatch_workgroups(*wgs, 1, 1);
            }
            PreparedPass::Reduce {
                pipeline,
                bind_group,
                wgs,
            } => {
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("wrela-par-reduce-pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(pipeline);
                cpass.set_bind_group(0, bind_group, &[]);
                cpass.dispatch_workgroups(*wgs, 1, 1);
            }
            PreparedPass::ReduceTwoLevel {
                pipe1,
                bg1,
                wgs1,
                pipe2,
                bg2,
            } => {
                {
                    let mut cpass1 = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("wrela-par-reduce-l1-pass"),
                        timestamp_writes: None,
                    });
                    cpass1.set_pipeline(pipe1);
                    cpass1.set_bind_group(0, bg1, &[]);
                    cpass1.dispatch_workgroups(*wgs1, 1, 1);
                }
                {
                    let mut cpass2 = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("wrela-par-reduce-l2-pass"),
                        timestamp_writes: None,
                    });
                    cpass2.set_pipeline(pipe2);
                    cpass2.set_bind_group(0, bg2, &[]);
                    cpass2.dispatch_workgroups(1, 1, 1);
                }
            }
        }
    }

    ctx.queue.submit(Some(enc.finish()));
    let _ = ctx.device.poll(wgpu::Maintain::Wait);
    let wall_us = t0.elapsed().as_micros() as u64;

    let state_bytes = read_storage_buffer_bytes(ctx, &seg_state, state_bytes_len)?;
    let partials_bytes = read_storage_buffer_bytes(ctx, &wg_partials, partials_bytes_len)?;
    let reduced_bytes = read_storage_buffer_bytes(ctx, &wg_out, reduced_bytes_len)?;
    let state_words = bytes_to_u32_vec(&state_bytes);
    let partials_words = bytes_to_u32_vec(&partials_bytes);
    let reduced_words = bytes_to_u32_vec(&reduced_bytes);
    let state_hash = fnv1a_64(&state_bytes);

    Ok(ParScheduleResult {
        device: ctx.info.clone(),
        state_words,
        partials_words,
        reduced_words,
        state_hash,
        wall_us,
        passes_executed: passes.len(),
    })
}

/// Exact CPU sequential 3D stencil reference matching `WrelaSpec.evalStencilSeq` bit-for-bit.
pub fn eval_stencil_seq_cpu(
    gx: u32,
    gy: u32,
    gz: u32,
    halo_radius: u32,
    weight_center: i32,
    weight_nbr: i32,
    shift: u32,
    ticks: u32,
    initial: &[i32],
) -> Vec<i32> {
    let total = (gx * gy * gz) as usize;
    assert_eq!(initial.len(), total);
    let mut cur = initial.to_vec();
    let mut next = vec![0i32; total];
    let clamp = |v: i32, dim: u32| -> u32 {
        if v <= 0 {
            0
        } else if v >= dim as i32 {
            dim - 1
        } else {
            v as u32
        }
    };
    let idx = |x: u32, y: u32, z: u32| -> usize { (x + gx * (y + gy * z)) as usize };

    for _ in 0..ticks {
        for z in 0..gz {
            for y in 0..gy {
                for x in 0..gx {
                    let center = cur[idx(x, y, z)];
                    let mut nsum: i32 = 0;
                    for d in 1..=halo_radius {
                        let di = d as i32;
                        let xm = clamp(x as i32 - di, gx);
                        let xp = clamp(x as i32 + di, gx);
                        let ym = clamp(y as i32 - di, gy);
                        let yp = clamp(y as i32 + di, gy);
                        let zm = clamp(z as i32 - di, gz);
                        let zp = clamp(z as i32 + di, gz);
                        nsum = nsum
                            .wrapping_add(cur[idx(xm, y, z)])
                            .wrapping_add(cur[idx(xp, y, z)])
                            .wrapping_add(cur[idx(x, ym, z)])
                            .wrapping_add(cur[idx(x, yp, z)])
                            .wrapping_add(cur[idx(x, y, zm)])
                            .wrapping_add(cur[idx(x, y, zp)]);
                    }
                    let acc = weight_center
                        .wrapping_mul(center)
                        .wrapping_add(weight_nbr.wrapping_mul(nsum));
                    next[idx(x, y, z)] = acc >> shift;
                }
            }
        }
        std::mem::swap(&mut cur, &mut next);
    }
    cur
}

/// Emit pure-integer untiled 3D stencil WGSL shader (`@workgroup_size(256, 1, 1)` or
/// `@workgroup_size(1, 1, 1)` baseline) matching `evalStencilSeq` bit-for-bit.
pub fn emit_untiled_stencil_wgsl(
    gx: u32,
    gy: u32,
    gz: u32,
    halo_radius: u32,
    weight_center: i32,
    weight_nbr: i32,
    shift: u32,
    single_thread_baseline: bool,
) -> String {
    let total = gx * gy * gz;
    let body = if single_thread_baseline {
        format!(
            r#"@compute @workgroup_size(1, 1, 1)
fn main() {{
    for (var i: u32 = 0u; i < {total}u; i = i + 1u) {{
        let x: u32 = i % {gx}u;
        let rem: u32 = i / {gx}u;
        let y: u32 = rem % {gy}u;
        let z: u32 = rem / {gy}u;
        let center: i32 = grid_in[i];
        var nsum: i32 = 0i;
        for (var d: u32 = 1u; d <= {halo_radius}u; d = d + 1u) {{
            let di: i32 = i32(d);
            let xm: u32 = clamp_coord(i32(x) - di, {gx}i);
            let xp: u32 = clamp_coord(i32(x) + di, {gx}i);
            let ym: u32 = clamp_coord(i32(y) - di, {gy}i);
            let yp: u32 = clamp_coord(i32(y) + di, {gy}i);
            let zm: u32 = clamp_coord(i32(z) - di, {gz}i);
            let zp: u32 = clamp_coord(i32(z) + di, {gz}i);
            nsum = nsum + grid_in[gidx(xm, y, z)] + grid_in[gidx(xp, y, z)] + grid_in[gidx(x, ym, z)] + grid_in[gidx(x, yp, z)] + grid_in[gidx(x, y, zm)] + grid_in[gidx(x, y, zp)];
        }}
        let acc: i32 = {weight_center}i * center + {weight_nbr}i * nsum;
        grid_out[i] = acc >> {shift}u;
    }}
}}"#
        )
    } else {
        format!(
            r#"@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i: u32 = gid.x;
    if (i >= {total}u) {{ return; }}
    let x: u32 = i % {gx}u;
    let rem: u32 = i / {gx}u;
    let y: u32 = rem % {gy}u;
    let z: u32 = rem / {gy}u;
    let center: i32 = grid_in[i];
    var nsum: i32 = 0i;
    for (var d: u32 = 1u; d <= {halo_radius}u; d = d + 1u) {{
        let di: i32 = i32(d);
        let xm: u32 = clamp_coord(i32(x) - di, {gx}i);
        let xp: u32 = clamp_coord(i32(x) + di, {gx}i);
        let ym: u32 = clamp_coord(i32(y) - di, {gy}i);
        let yp: u32 = clamp_coord(i32(y) + di, {gy}i);
        let zm: u32 = clamp_coord(i32(z) - di, {gz}i);
        let zp: u32 = clamp_coord(i32(z) + di, {gz}i);
        nsum = nsum + grid_in[gidx(xm, y, z)] + grid_in[gidx(xp, y, z)] + grid_in[gidx(x, ym, z)] + grid_in[gidx(x, yp, z)] + grid_in[gidx(x, y, zm)] + grid_in[gidx(x, y, zp)];
    }}
    let acc: i32 = {weight_center}i * center + {weight_nbr}i * nsum;
    grid_out[i] = acc >> {shift}u;
}}"#
        )
    };
    format!(
        r#"// Wrela Phase 30 AuditWGSL: Pure-Integer 3D Stencil (ZERO FLOATS)
@group(0) @binding(0) var<storage, read> grid_in: array<i32>;
@group(0) @binding(1) var<storage, read_write> grid_out: array<i32>;
fn clamp_coord(v: i32, dim: i32) -> u32 {{
    if (v <= 0i) {{ return 0u; }}
    if (v >= dim) {{ return u32(dim - 1i); }}
    return u32(v);
}}
fn gidx(x: u32, y: u32, z: u32) -> u32 {{
    return x + {gx}u * (y + {gy}u * z);
}}
{body}
"#
    )
}

/// Execute `num_dispatches` ping-pong passes of a 2-binding `(grid_in, grid_out)` pure-integer
/// WGSL stencil shader in ONE single `wgpu::CommandEncoder` using true 3D workgroup dispatch
/// `(wg_x, wg_y, wg_z)` (no 65,535 packed workgroup limit) and measure median-of-3 GPU time
/// after a P-state warmup dispatch.
#[allow(clippy::too_many_arguments)]
pub fn run_pingpong_stencil_wgsl_3d(
    ctx: &GpuContext,
    wgsl: &str,
    initial_grid: &[i32],
    workgroups: (u32, u32, u32),
    num_dispatches: u32,
    ticks_per_dispatch: u32,
    timed_runs: usize,
) -> Result<StencilRunResult, GpuError> {
    validate_wgsl_zero_float(wgsl)?;
    let byte_len = (initial_grid.len() * 4) as u64;
    let init_bytes = i32_slice_as_bytes(initial_grid);

    let buf_a = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("wrela-stencil-grid-a"),
        size: byte_len,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let buf_b = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("wrela-stencil-grid-b"),
        size: byte_len,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let module = ctx
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wrela-stencil-wgsl"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
    let pipeline = ctx
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("wrela-stencil-pipe"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
    let bgl = pipeline.get_bind_group_layout(0);
    let bg_a_to_b = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("wrela-stencil-bg-ab"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: buf_a.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: buf_b.as_entire_binding(),
            },
        ],
    });
    let bg_b_to_a = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("wrela-stencil-bg-ba"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: buf_b.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: buf_a.as_entire_binding(),
            },
        ],
    });

    let execute_once = || -> u64 {
        ctx.queue.write_buffer(&buf_a, 0, &init_bytes);
        // write_buffer stages the upload until the next submit. Finish it
        // before timing either the tiled or the untiled compute dispatch.
        ctx.queue.submit(std::iter::empty());
        let _ = ctx.device.poll(wgpu::Maintain::Wait);
        let t0 = Instant::now();
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wrela-stencil-burst-enc"),
            });
        for d in 0..num_dispatches {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wrela-stencil-pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&pipeline);
            cpass.set_bind_group(0, if d % 2 == 0 { &bg_a_to_b } else { &bg_b_to_a }, &[]);
            cpass.dispatch_workgroups(workgroups.0, workgroups.1, workgroups.2);
        }
        ctx.queue.submit(Some(enc.finish()));
        let _ = ctx.device.poll(wgpu::Maintain::Wait);
        t0.elapsed().as_micros() as u64
    };

    // P-state warmup dispatch before timed measurement.
    let _ = execute_once();

    let n_runs = timed_runs.max(1);
    let mut times = Vec::with_capacity(n_runs);
    for _ in 0..n_runs {
        times.push(execute_once());
    }
    times.sort_unstable();
    let median_us = times[times.len() / 2];

    let final_buf = if num_dispatches % 2 == 1 { &buf_b } else { &buf_a };
    let out_bytes = read_storage_buffer_bytes(ctx, final_buf, byte_len)?;
    let state_hash = fnv1a_64(&out_bytes);
    let grid = bytes_to_i32_vec(&out_bytes);

    Ok(StencilRunResult {
        device: ctx.info.clone(),
        grid,
        state_hash,
        wall_us: median_us,
        dispatches: num_dispatches,
        total_ticks: num_dispatches * ticks_per_dispatch,
    })
}

/// 1D-dispatch wrapper around `run_pingpong_stencil_wgsl_3d`.
pub fn run_pingpong_stencil_wgsl(
    ctx: &GpuContext,
    wgsl: &str,
    initial_grid: &[i32],
    workgroups_x: u32,
    num_dispatches: u32,
    ticks_per_dispatch: u32,
    timed_runs: usize,
) -> Result<StencilRunResult, GpuError> {
    run_pingpong_stencil_wgsl_3d(
        ctx,
        wgsl,
        initial_grid,
        (workgroups_x, 1, 1),
        num_dispatches,
        ticks_per_dispatch,
        timed_runs,
    )
}

/// Run the full 3-way real-hardware Apple Metal / WebGPU stencil benchmark + CPU parity check
/// for a Lean-certified `emitPolyTiledWgsl` shader on a `gx × gy × gz` 3D stencil using true
/// 3D workgroup dispatch `poly_workgroups = (wgX, wgY, wgZ)`.
#[allow(clippy::too_many_arguments)]
pub fn benchmark_3d_stencil_gpu(
    ctx: &GpuContext,
    gx: u32,
    gy: u32,
    gz: u32,
    halo_radius: u32,
    weight_center: i32,
    weight_nbr: i32,
    shift: u32,
    temporal_depth_k: u32,
    poly_workgroups: (u32, u32, u32),
    poly_tiled_wgsl: &str,
    total_ticks: u32,
    initial_grid: &[i32],
) -> Result<StencilBenchReport, GpuError> {
    assert_eq!(total_ticks % temporal_depth_k, 0);
    let total_cells = gx * gy * gz;

    let cpu_grid = eval_stencil_seq_cpu(
        gx,
        gy,
        gz,
        halo_radius,
        weight_center,
        weight_nbr,
        shift,
        total_ticks,
        initial_grid,
    );
    let cpu_hash = hash_i32_grid(&cpu_grid);

    // 1. `@workgroup_size(1)` 1-thread GPU baseline.
    let wgsl_1t = emit_untiled_stencil_wgsl(gx, gy, gz, halo_radius, weight_center, weight_nbr, shift, true);
    let res_1t = run_pingpong_stencil_wgsl(ctx, &wgsl_1t, initial_grid, 1, total_ticks, 1, 1)?;

    // 2. Untiled `@workgroup_size(256)` GPU (`total_ticks` dispatches, 1 tick per VRAM round-trip).
    let wgsl_256 = emit_untiled_stencil_wgsl(gx, gy, gz, halo_radius, weight_center, weight_nbr, shift, false);
    let res_256 = run_pingpong_stencil_wgsl(
        ctx,
        &wgsl_256,
        initial_grid,
        total_cells.div_ceil(256),
        total_ticks,
        1,
        3,
    )?;

    // 3. Lean-certified `K`-step polyhedral time-skewed `var<workgroup>` GPU (`total_ticks / K` dispatches!).
    let res_poly = run_pingpong_stencil_wgsl_3d(
        ctx,
        poly_tiled_wgsl,
        initial_grid,
        poly_workgroups,
        total_ticks / temporal_depth_k,
        temporal_depth_k,
        3,
    )?;

    let speedup_vs_1t = (res_1t.wall_us as f64) / (res_poly.wall_us.max(1) as f64);
    let speedup_vs_untiled = (res_256.wall_us as f64) / (res_poly.wall_us.max(1) as f64);

    Ok(StencilBenchReport {
        device: ctx.info.clone(),
        grid_dims: (gx, gy, gz),
        total_ticks,
        temporal_depth_k,
        baseline_1t_us: res_1t.wall_us,
        untiled_256_us: res_256.wall_us,
        poly_tiled_us: res_poly.wall_us,
        speedup_vs_1t,
        speedup_vs_untiled,
        cpu_state_hash: cpu_hash,
        gpu_1t_state_hash: res_1t.state_hash,
        gpu_untiled_state_hash: res_256.state_hash,
        gpu_poly_tiled_state_hash: res_poly.state_hash,
    })
}
