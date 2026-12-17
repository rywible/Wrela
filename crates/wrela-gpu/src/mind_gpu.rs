//! `wrela-gpu::mind_gpu` — Thin Generic Pure-Integer `wgpu` + `Wasmtime` Runner for
//! Lean-Compiled Checked-`.Wrela` (`WrelaBackends.ParADCode`) Kernels (Irreducible TCB).
//!
//! ZERO hand-written WGSL shaders. ZERO hand-written Rust neural math.
//! Every single compute kernel executed on GPU (Apple M4 Metal / Vulkan) or CPU (Wasmtime)
//! is emitted 1:1 from checked `.Wrela` (`cartridges/std/byte_latent_mind.Wrela` +
//! `cartridges/std/mind_trainer.Wrela`) by `wrela-oracle` (`ParADCode.lean`), audited
//! zero-float via `naga`, and dispatched with 2D `@builtin(num_workgroups)` indexing
//! (`gx <= 32768`) so WebGPU's `65,535` 1D workgroup cap is never exceeded.

use crate::audit::{validate_wgsl_zero_float, WgslAuditReport};
use crate::host::{map_and_read_buffer, GpuContext, GpuDeviceInfo, GpuError};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::time::Instant;
use wgpu::util::DeviceExt;
use wrela_host::wmind04_io::{
    Cascade4Slab, Wmind04Checkpoint, BYTE_VOCAB, DELTANET_KV_DIM, FAST_CONV_IN_DIM,
};
use wrela_host::{HostConfig, ReturnVal, WrelaHost, WrelaInstance};

/// Split flat 64-thread workgroup counts across 2D `(gx, gy)` with `gx <= 32768`,
/// permanently eliminating WebGPU's `max_compute_workgroups_per_dimension = 65535` cap
/// (handles up to `32768 * 65535 * 64 = 137B` elements while preserving `gy == 1` when small!).
#[inline]
pub fn dispatch_2d_wg64(total_elems: usize) -> (u32, u32) {
    let wg = (total_elems as u64).div_ceil(64).max(1);
    if wg <= 32_768 {
        (wg as u32, 1)
    } else {
        (32_768, wg.div_ceil(32_768) as u32)
    }
}

/// Split flat 1-workgroup-per-item counts (e.g. `softmax_ce_salient`) across 2D `(gx, gy)`.
#[inline]
pub fn dispatch_2d_wg1(total_wg: usize) -> (u32, u32) {
    let wg = (total_wg as u64).max(1);
    if wg <= 32_768 {
        (wg as u32, 1)
    } else {
        (32_768, wg.div_ceil(32_768) as u32)
    }
}

/// Exact integer muP hidden forward scale in Q12 (`4096 * sqrt(128 / max(128, fan_in))`).
/// Matches `ByteLatentMind.mup_hidden_fwd_scale_q12` bit-for-bit (`4096/2896/2364/2048/1024`).
#[inline]
pub fn mup_hidden_fwd_scale_q12(fan_in: usize) -> i32 {
    let fi = (fan_in as i32).max(128);
    let ratio = (134_217_728i32 / fi).max(1) as u32;
    let mut r = 0u32;
    for k in 0..16u32 {
        let cand = r | (1u32 << (15 - k));
        if cand.saturating_mul(cand) <= ratio {
            r = cand;
        }
    }
    ((r as i32) * 4).clamp(1, 4096)
}

/// Exact integer muP readout forward scale in Q12 (`524288 / max(128, d_fast)`).
/// Matches `ByteLatentMind.mup_readout_fwd_scale_q12` bit-for-bit (`4096/2048/1365/1024/256`).
#[inline]
pub fn mup_readout_fwd_scale_q12(d_fast: usize) -> i32 {
    (524_288i32 / (d_fast as i32).max(128)).max(1)
}

/// Exact integer muP hidden radius (`(base_r * mup_hidden_fwd_scale_q12(fan_in)) >> 12`).
#[inline]
pub fn mup_hidden_radius(base_r: i32, fan_in: usize) -> i16 {
    ((base_r.clamp(64, 4096) * mup_hidden_fwd_scale_q12(fan_in)) >> 12).clamp(64, 4096) as i16
}

/// Exact integer muP readout radius (`(base_r * 128) / max(128, d_fast)`).
#[inline]
pub fn mup_readout_radius(base_r: i32, d_fast: usize) -> i16 {
    ((base_r.clamp(64, 4096) * 128) / (d_fast as i32).max(128)).clamp(64, 4096) as i16
}

fn u32_slice_to_le_bytes(xs: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn i32_slice_to_le_bytes(xs: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn le_bytes_to_i32_vec(raw: &[u8], len: usize) -> Vec<i32> {
    raw.chunks_exact(4)
        .take(len)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn le_bytes_to_u32_vec(raw: &[u8], len: usize) -> Vec<u32> {
    raw.chunks_exact(4)
        .take(len)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Pack a `Cascade4Slab` into the 5-plane SoA `[u0, u1, u2, u3, packed_rem]` layout
/// consumed by Lean-compiled `benna_fusi_*_main` / `mup_benna_fusi_momentum_main`.
pub fn pack_cascade4_soa(c: &Cascade4Slab) -> Vec<i32> {
    let n = c.len();
    let mut out = vec![0i32; 5 * n];
    for i in 0..n {
        out[i] = c.u0[i] as i32;
        out[n + i] = c.u1[i] as i32;
        out[2 * n + i] = c.u2[i] as i32;
        out[3 * n + i] = c.u3[i] as i32;
        let rp = ((c.rem0[i] as u8) as u32)
            | (((c.rem1[i] as u8) as u32) << 8)
            | (((c.rem2[i] as u8) as u32) << 16);
        out[4 * n + i] = rp as i32;
    }
    out
}

/// Unpack the 5-plane SoA back into `Cascade4Slab` (`0-LSB`).
pub fn unpack_cascade4_soa(vals: &[i32], c: &mut Cascade4Slab) {
    let n = c.len();
    assert!(vals.len() >= 5 * n);
    for i in 0..n {
        c.u0[i] = vals[i].clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        c.u1[i] = vals[n + i].clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        c.u2[i] = vals[2 * n + i].clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        c.u3[i] = vals[3 * n + i].clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        let rp = vals[4 * n + i] as u32;
        c.rem0[i] = (rp & 0xFF) as u8 as i8;
        c.rem1[i] = ((rp >> 8) & 0xFF) as u8 as i8;
        c.rem2[i] = ((rp >> 16) & 0xFF) as u8 as i8;
    }
}

/// Uniform configuration matching `struct TrainerCfg` in `spec/WrelaBackends/ParADCode.lean`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParADTrainerConfig {
    pub agent_id: u32,
    pub out_dim: usize,
    pub in_dim: usize,
    pub batch_size: usize,
    pub seq_len: usize,
    pub a_q15: i32,
    pub b_q15: i32,
    pub huber_delta: i32,
    pub lr_q12: i32,
    pub beta_q12: i32,
    pub wd_shift: i32,
    pub max_abs_w: i32,
}

impl ParADTrainerConfig {
    pub fn weight_count(&self) -> usize {
        self.out_dim * self.in_dim
    }

    pub fn to_uniform_words(&self) -> [u32; 12] {
        [
            self.out_dim as u32,
            self.in_dim as u32,
            self.batch_size as u32,
            self.seq_len as u32,
            self.a_q15 as u32,
            self.b_q15 as u32,
            self.huber_delta as u32,
            self.lr_q12 as u32,
            self.beta_q12 as u32,
            self.wd_shift as u32,
            self.max_abs_w as u32,
            0u32,
        ]
    }
}

/// Readback of one `ParADTrainerSlab`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParADTrainerReadback {
    pub master_w: Vec<i32>,
    pub momentum: Vec<i32>,
    pub grad_w: Vec<i32>,
    pub e8_codes: Vec<u32>,
    pub e8_scales: Vec<u32>,
    pub total_huber_loss: i64,
}

/// Isolated per-slab GPU buffer bundle for the 6-storage-buffer `ParADCode.lean` ABI.
pub struct ParADTrainerSlab {
    pub cfg: ParADTrainerConfig,
    cfg_buf: wgpu::Buffer,
    seq_in_buf: wgpu::Buffer,
    seq_tgt_buf: wgpu::Buffer,
    weights_opt_buf: wgpu::Buffer,
    bptt_scratch_buf: wgpu::Buffer,
    e8_codes_buf: wgpu::Buffer,
    e8_scales_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

/// Generic `wgpu` runner executing ONLY Lean-compiled `.Wrela` WGSL (`ParADCode.lean`).
/// Zero hand-written WGSL shaders, zero model-specific math.
pub struct ParADGpuTrainer {
    ctx: GpuContext,
    bgl: wgpu::BindGroupLayout,
    dummy_rw5_buf: wgpu::Buffer,
    dummy_rw6_buf: wgpu::Buffer,
    pipelines: BTreeMap<String, wgpu::ComputePipeline>,
    pub audit_report: WgslAuditReport,
}

impl ParADGpuTrainer {
    pub fn new(ctx: GpuContext, wgsl_source: &str) -> Result<Self, GpuError> {
        let audit_report = validate_wgsl_zero_float(wgsl_source).map_err(|e| {
            GpuError::InvalidLayout(format!("ParAD WGSL failed zero-float audit: {e}"))
        })?;
        for req in [
            "bptt_fwd_bwd_main",
            "grad_reduce_main",
            "muon_ortho_update_main",
            "e8_requant_main",
        ] {
            if !audit_report.entry_points.iter().any(|e| e == req) {
                return Err(GpuError::InvalidLayout(format!(
                    "ParAD WGSL missing required entry point '{req}'"
                )));
            }
        }
        let module = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("wrela_parad_compiled_wgsl"),
                source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(wgsl_source)),
            });
        let storage_ro = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage_rw = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bgl = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("wrela_parad_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    storage_ro(1),
                    storage_ro(2),
                    storage_rw(3),
                    storage_rw(4),
                    storage_rw(5),
                    storage_rw(6),
                ],
            });
        let pl = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("wrela_parad_pl"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
        let mut pipelines = BTreeMap::new();
        for entry in &audit_report.entry_points {
            let pipe = ctx
                .device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pl),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                });
            pipelines.insert(entry.clone(), pipe);
        }
        let mk_dummy = |lbl: &str| {
            ctx.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(lbl),
                    contents: &[0u8; 16],
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                })
        };
        let dummy_rw5_buf = mk_dummy("parad_dummy_rw5");
        let dummy_rw6_buf = mk_dummy("parad_dummy_rw6");
        Ok(Self {
            ctx,
            bgl,
            dummy_rw5_buf,
            dummy_rw6_buf,
            pipelines,
            audit_report,
        })
    }

    pub fn adapter_info(&self) -> &GpuDeviceInfo {
        &self.ctx.info
    }

    pub fn context(&self) -> &GpuContext {
        &self.ctx
    }

    pub fn has_entry(&self, entry: &str) -> bool {
        self.pipelines.contains_key(entry)
    }

    pub fn supports_byte_ce(&self) -> bool {
        self.has_entry("bptt_ce_fwd_main")
            && self.has_entry("softmax_ce_256_main")
            && self.has_entry("bptt_ce_bwd_main")
    }

    /// Generic single-op dispatch executing ANY Lean-compiled `.Wrela` WGSL entry point.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_compiled(
        &self,
        entry: &str,
        cfg_words: &[u32; 12],
        seq_in: &[i32],
        seq_tgt: &[i32],
        weights_opt_in: Option<&[i32]>,
        scratch_in: Option<&[i32]>,
        out_len: usize,
        w_out_len: usize,
        gx: u32,
        gy: u32,
    ) -> Result<(Vec<i32>, Vec<i32>), GpuError> {
        let pipe = self.pipelines.get(entry).ok_or_else(|| {
            GpuError::InvalidLayout(format!("ParAD WGSL missing compiled entry '{entry}'"))
        })?;
        let zero4 = [0i32; 4];
        let cfg_buf = self
            .ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("op_cfg"),
                contents: &u32_slice_to_le_bytes(cfg_words),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let in_buf = self
            .ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("op_in"),
                contents: &i32_slice_to_le_bytes(if seq_in.is_empty() { &zero4 } else { seq_in }),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let tgt_buf = self
            .ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("op_tgt"),
                contents: &i32_slice_to_le_bytes(if seq_tgt.is_empty() { &zero4 } else { seq_tgt }),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let w_buf = if let Some(ws) = weights_opt_in {
            let s = if ws.is_empty() { &zero4[..] } else { ws };
            self.ctx
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("op_w"),
                    contents: &i32_slice_to_le_bytes(s),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                })
        } else {
            self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("op_w_out"),
                size: ((w_out_len.max(4)) * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let out_bytes = ((out_len.max(4)) * 4) as u64;
        let out_buf = if let Some(sc) = scratch_in {
            let mut init = if sc.len() >= out_len.max(4) {
                sc.to_vec()
            } else {
                let mut v = vec![0i32; out_len.max(4)];
                v[..sc.len()].copy_from_slice(sc);
                v
            };
            if init.len() < 4 {
                init.resize(4, 0);
            }
            self.ctx
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("op_scr_init"),
                    contents: &i32_slice_to_le_bytes(&init),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                })
        } else {
            self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("op_out"),
                size: out_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let stage = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("op_stage"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let w_stage_opt = if w_out_len > 0 {
            Some(self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("op_w_stage"),
                size: (w_out_len * 4) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }))
        } else {
            None
        };
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(entry),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: cfg_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: in_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: tgt_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: w_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: out_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: self.dummy_rw5_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: self.dummy_rw6_buf.as_entire_binding() },
            ],
        });
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(entry) });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(entry),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(gx.max(1), gy.max(1), 1);
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &stage, 0, out_bytes);
        if let Some(ws) = w_stage_opt.as_ref() {
            enc.copy_buffer_to_buffer(&w_buf, 0, ws, 0, (w_out_len * 4) as u64);
        }
        self.ctx.queue.submit(Some(enc.finish()));
        let raw = map_and_read_buffer(&self.ctx.device, &stage, out_bytes)?;
        let out = le_bytes_to_i32_vec(&raw, out_len);
        let w_out = if let Some(ws) = w_stage_opt.as_ref() {
            let wraw = map_and_read_buffer(&self.ctx.device, ws, (w_out_len * 4) as u64)?;
            le_bytes_to_i32_vec(&wraw, w_out_len)
        } else {
            Vec::new()
        };
        Ok((out, w_out))
    }

    pub fn create_slab(
        &self,
        cfg: ParADTrainerConfig,
        init_master_w: &[i32],
    ) -> Result<ParADTrainerSlab, GpuError> {
        let n_w = cfg.weight_count();
        if init_master_w.len() != n_w {
            return Err(GpuError::InvalidLayout(format!(
                "init_master_w len {} != {}",
                init_master_w.len(),
                n_w
            )));
        }
        let bt = cfg.batch_size * cfg.seq_len;
        let bt_out = bt * cfg.out_dim;
        let scr_elems = (2 * bt_out + 2 * bt + 2 * cfg.batch_size * cfg.out_dim).max(16);
        let cfg_buf = self
            .ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("parad_slab_cfg"),
                contents: &u32_slice_to_le_bytes(&cfg.to_uniform_words()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        let seq_in_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("parad_seq_in"),
            size: ((bt * cfg.in_dim).max(4) * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let seq_tgt_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("parad_seq_tgt"),
            size: (bt_out.max(4) * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut w_opt = vec![0i32; 3 * n_w];
        w_opt[..n_w].copy_from_slice(init_master_w);
        let weights_opt_buf = self
            .ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("parad_w_opt"),
                contents: &i32_slice_to_le_bytes(&w_opt),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            });
        let bptt_scratch_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("parad_scratch"),
            size: (scr_elems * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let e8_codes_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("parad_e8_codes"),
            size: ((n_w / 4).max(4) * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let e8_scales_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("parad_e8_scales"),
            size: ((n_w / 16).max(4) * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let bind_group = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("parad_slab_bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: cfg_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: seq_in_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: seq_tgt_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: weights_opt_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: bptt_scratch_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: e8_codes_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: e8_scales_buf.as_entire_binding() },
            ],
        });
        Ok(ParADTrainerSlab {
            cfg,
            cfg_buf,
            seq_in_buf,
            seq_tgt_buf,
            weights_opt_buf,
            bptt_scratch_buf,
            e8_codes_buf,
            e8_scales_buf,
            bind_group,
        })
    }

    pub fn train_step(
        &self,
        slab: &ParADTrainerSlab,
        seq_in: &[i32],
        seq_tgt: &[i32],
    ) -> Result<(), GpuError> {
        self.ctx
            .queue
            .write_buffer(&slab.seq_in_buf, 0, &i32_slice_to_le_bytes(seq_in));
        self.ctx
            .queue
            .write_buffer(&slab.seq_tgt_buf, 0, &i32_slice_to_le_bytes(seq_tgt));
        let (br_gx, br_gy) = dispatch_2d_wg64(slab.cfg.batch_size * slab.cfg.out_dim);
        let wg_x = (slab.cfg.in_dim as u32).div_ceil(8);
        let wg_y = (slab.cfg.out_dim as u32).div_ceil(8);
        let (e8_gx, e8_gy) = dispatch_2d_wg64(slab.cfg.weight_count() / 16);
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("parad_step"),
            });
        for (name, gx, gy) in [
            ("bptt_fwd_bwd_main", br_gx, br_gy),
            ("grad_reduce_main", wg_x, wg_y),
            ("muon_ortho_update_main", wg_x, wg_y),
            ("e8_requant_main", e8_gx, e8_gy),
        ] {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(name),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipelines[name]);
            pass.set_bind_group(0, &slab.bind_group, &[]);
            pass.dispatch_workgroups(gx.max(1), gy.max(1), 1);
        }
        self.ctx.queue.submit(Some(enc.finish()));
        let _ = self.ctx.device.poll(wgpu::Maintain::Wait);
        Ok(())
    }

    pub fn train_step_byte_ce(
        &self,
        slab: &mut ParADTrainerSlab,
        seq_in: &[i32],
        target_bytes: &[u8],
        theta_q12: i32,
    ) -> Result<Vec<i32>, GpuError> {
        slab.cfg.huber_delta = theta_q12;
        let mut words = slab.cfg.to_uniform_words();
        words[11] = 1;
        self.ctx
            .queue
            .write_buffer(&slab.cfg_buf, 0, &u32_slice_to_le_bytes(&words));
        self.ctx
            .queue
            .write_buffer(&slab.seq_in_buf, 0, &i32_slice_to_le_bytes(seq_in));
        let tgts: Vec<i32> = target_bytes.iter().map(|&b| b as i32).collect();
        self.ctx
            .queue
            .write_buffer(&slab.seq_tgt_buf, 0, &i32_slice_to_le_bytes(&tgts));
        let bt = slab.cfg.batch_size * slab.cfg.seq_len;
        let bt_out = bt * slab.cfg.out_dim;
        let (br_gx, br_gy) = dispatch_2d_wg64(slab.cfg.batch_size * slab.cfg.out_dim);
        let (ce_gx, ce_gy) = dispatch_2d_wg1(bt);
        let wg_x = (slab.cfg.in_dim as u32).div_ceil(8);
        let wg_y = (slab.cfg.out_dim as u32).div_ceil(8);
        let (e8_gx, e8_gy) = dispatch_2d_wg64(slab.cfg.weight_count() / 16);
        let ce_bytes = (bt * 4) as u64;
        let stage = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ce_stage"),
            size: ce_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("parad_byte_ce"),
            });
        for (name, gx, gy) in [
            ("bptt_ce_fwd_main", br_gx, br_gy),
            ("softmax_ce_256_main", ce_gx, ce_gy),
            ("bptt_ce_bwd_main", br_gx, br_gy),
            ("grad_reduce_main", wg_x, wg_y),
            ("muon_ortho_update_main", wg_x, wg_y),
            ("e8_requant_main", e8_gx, e8_gy),
        ] {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(name),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipelines[name]);
            pass.set_bind_group(0, &slab.bind_group, &[]);
            pass.dispatch_workgroups(gx.max(1), gy.max(1), 1);
        }
        enc.copy_buffer_to_buffer(&slab.bptt_scratch_buf, (2 * bt_out * 4) as u64, &stage, 0, ce_bytes);
        self.ctx.queue.submit(Some(enc.finish()));
        let raw = map_and_read_buffer(&self.ctx.device, &stage, ce_bytes)?;
        Ok(le_bytes_to_i32_vec(&raw, bt))
    }

    pub fn readback(&self, slab: &ParADTrainerSlab) -> Result<ParADTrainerReadback, GpuError> {
        let n_w = slab.cfg.weight_count();
        let w_bytes = (3 * n_w * 4) as u64;
        let c_bytes = ((n_w / 4).max(1) * 4) as u64;
        let s_bytes = ((n_w / 16).max(1) * 4) as u64;
        let mk_stage = |lbl: &str, size: u64| {
            self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(lbl),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let w_st = mk_stage("rb_w", w_bytes);
        let c_st = mk_stage("rb_c", c_bytes);
        let s_st = mk_stage("rb_s", s_bytes);
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("rb") });
        enc.copy_buffer_to_buffer(&slab.weights_opt_buf, 0, &w_st, 0, w_bytes);
        enc.copy_buffer_to_buffer(&slab.e8_codes_buf, 0, &c_st, 0, c_bytes);
        enc.copy_buffer_to_buffer(&slab.e8_scales_buf, 0, &s_st, 0, s_bytes);
        self.ctx.queue.submit(Some(enc.finish()));
        let w_all = le_bytes_to_i32_vec(&map_and_read_buffer(&self.ctx.device, &w_st, w_bytes)?, 3 * n_w);
        let e8_codes = le_bytes_to_u32_vec(&map_and_read_buffer(&self.ctx.device, &c_st, c_bytes)?, n_w / 4);
        let e8_scales = le_bytes_to_u32_vec(&map_and_read_buffer(&self.ctx.device, &s_st, s_bytes)?, n_w / 16);
        Ok(ParADTrainerReadback {
            master_w: w_all[0..n_w].to_vec(),
            momentum: w_all[n_w..2 * n_w].to_vec(),
            grad_w: w_all[2 * n_w..3 * n_w].to_vec(),
            e8_codes,
            e8_scales,
            total_huber_loss: 0,
        })
    }
}

/// Thin generic `Wasmtime` runner executing the EXACT SAME Lean-compiled `.Wrela` Wasm32
/// (`ParADCode.lean`) — guaranteeing `0-LSB` Apple M4 Metal == Vulkan == Wasmtime parity
/// with ZERO hand-written Rust CPU reference neural math!
pub struct ParADWasmRunner {
    vm: WrelaInstance,
}

impl ParADWasmRunner {
    pub fn new(wasm_bytes: &[u8]) -> Result<Self, GpuError> {
        let host = WrelaHost::new(HostConfig {
            max_instances: 1,
            max_memory_bytes: 512 * 1024 * 1024,
            ..HostConfig::default()
        })
        .map_err(|e| GpuError::InvalidLayout(format!("WrelaHost::new: {e}")))?;
        let program = host
            .compile(wasm_bytes)
            .map_err(|e| GpuError::InvalidLayout(format!("WrelaHost::compile: {e}")))?;
        let vm = program
            .instantiate()
            .map_err(|e| GpuError::InvalidLayout(format!("WrelaHost::instantiate: {e}")))?;
        Ok(Self { vm })
    }

    fn ensure_mem(&mut self, total_bytes: usize) -> Result<(), GpuError> {
        let cur = self.vm.memory_bytes();
        if total_bytes > cur {
            let grow_pages = (total_bytes - cur).div_ceil(65_536);
            let res = self
                .vm
                .call_args("parad_grow_pages", &[ReturnVal::I32(grow_pages as u32)], 1_000_000)
                .map_err(|e| GpuError::InvalidLayout(format!("parad_grow_pages: {e}")))?;
            if res.return_val == Some(ReturnVal::I32(u32::MAX)) {
                return Err(GpuError::InvalidLayout("Wasm memory grow failed".into()));
            }
        }
        Ok(())
    }

    fn write_u32s(&mut self, off: usize, vals: &[u32]) {
        let mem = self.vm.linear_memory_mut();
        for (i, &v) in vals.iter().enumerate() {
            mem[off + i * 4..off + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
    }

    fn write_i32s(&mut self, off: usize, vals: &[i32]) {
        let mem = self.vm.linear_memory_mut();
        for (i, &v) in vals.iter().enumerate() {
            mem[off + i * 4..off + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
    }

    fn read_i32s(&self, off: usize, len: usize) -> Vec<i32> {
        let mem = self.vm.linear_memory();
        (0..len)
            .map(|i| {
                let b = &mem[off + i * 4..off + i * 4 + 4];
                i32::from_le_bytes([b[0], b[1], b[2], b[3]])
            })
            .collect()
    }

    /// Execute ANY Lean-compiled `parad_*` Wasm export using the exact same 6-buffer ABI as GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_compiled(
        &mut self,
        wasm_export: &str,
        cfg_words: &[u32; 12],
        seq_in: &[i32],
        seq_tgt: &[i32],
        weights_opt_in: Option<&[i32]>,
        scratch_in: Option<&[i32]>,
        out_len: usize,
        w_out_len: usize,
    ) -> Result<(Vec<i32>, Vec<i32>), GpuError> {
        let align64 = |x: usize| (x + 63) & !63;
        let off_in = 65_536usize;
        let off_tgt = align64(off_in + seq_in.len().max(4) * 4);
        let w_len = weights_opt_in.map(|s| s.len()).unwrap_or(0).max(w_out_len).max(4);
        let off_w = align64(off_tgt + seq_tgt.len().max(4) * 4);
        let scr_len = scratch_in.map(|s| s.len()).unwrap_or(0).max(out_len).max(4);
        let off_scr = align64(off_w + w_len * 4);
        let off_codes = align64(off_scr + scr_len * 4);
        let off_scales = align64(off_codes + 64);
        let total = align64(off_scales + 4096);
        self.ensure_mem(total)?;

        self.write_u32s(0, cfg_words);
        self.write_u32s(
            64,
            &[
                off_in as u32,
                off_tgt as u32,
                off_w as u32,
                off_scr as u32,
                off_codes as u32,
                off_scales as u32,
            ],
        );
        if !seq_in.is_empty() {
            self.write_i32s(off_in, seq_in);
        }
        if !seq_tgt.is_empty() {
            self.write_i32s(off_tgt, seq_tgt);
        }
        if let Some(ws) = weights_opt_in {
            self.write_i32s(off_w, ws);
        }
        if let Some(sc) = scratch_in {
            self.write_i32s(off_scr, sc);
        }
        let res = self
            .vm
            .call_args(wasm_export, &[], 2_000_000_000)
            .map_err(|e| GpuError::InvalidLayout(format!("wasm {wasm_export} failed: {e}")))?;
        if res.return_val != Some(ReturnVal::I32(0)) {
            return Err(GpuError::InvalidLayout(format!(
                "wasm {wasm_export} non-zero return: {:?}",
                res.return_val
            )));
        }
        let out = self.read_i32s(off_scr, out_len);
        let w_out = if w_out_len > 0 {
            self.read_i32s(off_w, w_out_len)
        } else {
            Vec::new()
        };
        Ok((out, w_out))
    }
}

/// Unified single-source backend executing ONLY Lean-compiled `.Wrela` WGSL (GPU) OR Wasm32 (CPU).
/// Guarantees `0-LSB` bit-exact parity (`--gpu == --cpu`) with ZERO Rust neural math!
pub enum WrelaComputeBackend {
    Gpu(ParADGpuTrainer),
    Wasm(ParADWasmRunner),
}

impl WrelaComputeBackend {
    pub fn label(&self) -> String {
        match self {
            Self::Gpu(g) => format!("{} ({})", g.adapter_info().name, g.adapter_info().backend),
            Self::Wasm(_) => "Wasmtime-Compiled-Wrela (PureInt)".to_string(),
        }
    }

    pub fn is_gpu(&self) -> bool {
        matches!(self, Self::Gpu(_))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch(
        &mut self,
        wgsl_entry: &str,
        wasm_export: &str,
        cfg_words: &[u32; 12],
        seq_in: &[i32],
        seq_tgt: &[i32],
        weights_opt_in: Option<&[i32]>,
        scratch_in: Option<&[i32]>,
        out_len: usize,
        w_out_len: usize,
        gx: u32,
        gy: u32,
    ) -> Result<(Vec<i32>, Vec<i32>), GpuError> {
        match self {
            Self::Gpu(g) => g.dispatch_compiled(
                wgsl_entry,
                cfg_words,
                seq_in,
                seq_tgt,
                weights_opt_in,
                scratch_in,
                out_len,
                w_out_len,
                gx,
                gy,
            ),
            Self::Wasm(w) => w.dispatch_compiled(
                wasm_export,
                cfg_words,
                seq_in,
                seq_tgt,
                weights_opt_in,
                scratch_in,
                out_len,
                w_out_len,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dense_fwd(
        &mut self,
        w: &[i32],
        x: &[i32],
        bias: Option<&[i32]>,
        n_tok: usize,
        out_dim: usize,
        in_dim: usize,
        shift: u32,
        mup_beta_q12: i32,
        clamp_abs: i32,
    ) -> Result<Vec<i32>, GpuError> {
        let cfg = [
            out_dim as u32,
            in_dim as u32,
            n_tok as u32,
            shift & 31,
            0,
            0,
            0,
            0,
            mup_beta_q12.max(0) as u32,
            0,
            clamp_abs.max(1) as u32,
            if bias.is_some() { 1 } else { 0 },
        ];
        let (out, _) = self.dispatch(
            "dense_q12_fwd_main",
            "parad_dense_q12_fwd",
            &cfg,
            w,
            x,
            bias,
            None,
            n_tok * out_dim,
            0,
            (out_dim as u32).div_ceil(8),
            (n_tok as u32).div_ceil(8),
        )?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dense_bwd_in(
        &mut self,
        w: &[i32],
        dy: &[i32],
        n_tok: usize,
        out_dim: usize,
        in_dim: usize,
        shift: u32,
        mup_beta_q12: i32,
        clamp_abs: i32,
    ) -> Result<Vec<i32>, GpuError> {
        let cfg = [
            out_dim as u32,
            in_dim as u32,
            n_tok as u32,
            shift & 31,
            0,
            0,
            0,
            0,
            mup_beta_q12.max(0) as u32,
            0,
            clamp_abs.max(1) as u32,
            0,
        ];
        let (out, _) = self.dispatch(
            "dense_q12_bwd_in_main",
            "parad_dense_q12_bwd_in",
            &cfg,
            w,
            dy,
            None,
            None,
            n_tok * in_dim,
            0,
            (in_dim as u32).div_ceil(8),
            (n_tok as u32).div_ceil(8),
        )?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dense_outer_grad(
        &mut self,
        dy: &[i32],
        x: &[i32],
        n_tok: usize,
        out_dim: usize,
        in_dim: usize,
        shift: u32,
        clamp_abs: i32,
    ) -> Result<Vec<i32>, GpuError> {
        let cfg = [
            out_dim as u32,
            in_dim as u32,
            n_tok as u32,
            shift & 31,
            0,
            0,
            0,
            0,
            0,
            0,
            clamp_abs.max(1) as u32,
            0,
        ];
        let (out, _) = self.dispatch(
            "dense_q12_outer_grad_main",
            "parad_dense_q12_outer_grad",
            &cfg,
            dy,
            x,
            None,
            None,
            out_dim * in_dim,
            0,
            (in_dim as u32).div_ceil(8),
            (out_dim as u32).div_ceil(8),
        )?;
        Ok(out)
    }

    pub fn rms_norm_fwd(
        &mut self,
        x: &[i32],
        n_tok: usize,
        dim: usize,
        target_rms: i32,
    ) -> Result<(Vec<i32>, Vec<i32>), GpuError> {
        let cfg = [
            dim as u32,
            0,
            n_tok as u32,
            0,
            0,
            0,
            target_rms.max(1) as u32,
            0,
            0,
            0,
            0,
            0,
        ];
        let (gx, gy) = dispatch_2d_wg64(n_tok);
        self.dispatch(
            "rms_norm_fwd_main",
            "parad_rms_norm_fwd",
            &cfg,
            x,
            &[],
            None,
            None,
            n_tok * dim,
            n_tok,
            gx,
            gy,
        )
    }

    pub fn rms_norm_bwd(
        &mut self,
        dy: &[i32],
        y: &[i32],
        inv_rms: &[i32],
        n_tok: usize,
        dim: usize,
        target_rms: i32,
    ) -> Result<Vec<i32>, GpuError> {
        let cfg = [
            dim as u32,
            0,
            n_tok as u32,
            0,
            0,
            0,
            target_rms.max(1) as u32,
            0,
            0,
            0,
            0,
            0,
        ];
        let (gx, gy) = dispatch_2d_wg64(n_tok);
        let (dx, _) = self.dispatch(
            "rms_norm_bwd_main",
            "parad_rms_norm_bwd",
            &cfg,
            dy,
            y,
            Some(inv_rms),
            None,
            n_tok * dim,
            0,
            gx,
            gy,
        )?;
        Ok(dx)
    }

    pub fn swiglu_fwd_bwd(
        &mut self,
        g_pre: &[i32],
        u_pre: &[i32],
        dy_opt: Option<&[i32]>,
    ) -> Result<Vec<i32>, GpuError> {
        let total = g_pre.len();
        let is_bwd = dy_opt.is_some();
        let cfg = [
            total as u32,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            if is_bwd { 1 } else { 0 },
        ];
        let (gx, gy) = dispatch_2d_wg64(total);
        let (out, _) = self.dispatch(
            "swiglu_fwd_bwd_main",
            "parad_swiglu_fwd_bwd",
            &cfg,
            g_pre,
            u_pre,
            dy_opt,
            None,
            if is_bwd { 2 * total } else { total },
            0,
            gx,
            gy,
        )?;
        Ok(out)
    }

    pub fn softmax_ce_salient(
        &mut self,
        logits: &[i32],
        tgt_sal_meta: &[i32],
        bt: usize,
    ) -> Result<(Vec<i32>, Vec<i32>), GpuError> {
        let cfg = [BYTE_VOCAB as u32, 0, bt as u32, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let (gx, gy) = dispatch_2d_wg1(bt);
        self.dispatch(
            "softmax_ce_salient_main",
            "parad_softmax_ce_salient",
            &cfg,
            logits,
            tgt_sal_meta,
            None,
            None,
            bt * BYTE_VOCAB,
            bt,
            gx,
            gy,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mup_benna_fusi_momentum(
        &mut self,
        cas: &mut Cascade4Slab,
        mom: &mut [i32],
        grad: &[i32],
        base_lr_q12: i32,
        bt_tokens: usize,
        fan_in: usize,
        wd_shift: i32,
        max_step: i32,
        r_bound: i16,
        surprise_q12: i32,
        apply_gain: bool,
    ) -> Result<u64, GpuError> {
        let n = cas.len();
        // Reject torn transport planes before packing or indexing a slab.
        validate_cascade_planes(cas, mom)?;
        if grad.len() != n {
            return Err(GpuError::InvalidLayout("inconsistent cascade plane lengths".into()));
        }
        let prev_u0 = cas.u0.clone();
        let mut w_opt = vec![0i32; 3 * n];
        for i in 0..n {
            w_opt[i] = cas.u0[i] as i32;
            w_opt[n + i] = mom[i];
            w_opt[2 * n + i] = grad[i];
        }
        let soa = pack_cascade4_soa(cas);
        let cfg = [
            n as u32,
            (bt_tokens as u32).clamp(1, 65_536),
            (fan_in as u32).max(1),
            0,
            max_step.clamp(1, 64) as u32,
            0,
            surprise_q12 as u32,
            base_lr_q12.clamp(1, 16_384) as u32,
            0,
            wd_shift.clamp(1, 15) as u32,
            (r_bound as i32).clamp(16, 16_384) as u32,
            if apply_gain { 1 } else { 0 },
        ];
        let (gx, gy) = dispatch_2d_wg64(n);
        let (new_soa, new_w_opt) = self.dispatch(
            "mup_benna_fusi_momentum_main",
            "parad_mup_benna_fusi_momentum",
            &cfg,
            &[],
            &[],
            Some(&w_opt),
            Some(&soa),
            5 * n,
            2 * n,
            gx,
            gy,
        )?;
        unpack_cascade4_soa(&new_soa, cas);
        cas.clamp_abs = r_bound;
        mom.copy_from_slice(&new_w_opt[n..2 * n]);
        Ok(prev_u0
            .iter()
            .zip(cas.u0.iter())
            .filter(|&(a, b)| a != b)
            .count() as u64)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bias_lyapunov_update(
        &mut self,
        bias: &mut [i16],
        grad_mat: &[i32],
        bt: usize,
        grad_shift: u32,
        lr_q12: i32,
        wd_shift: i32,
        max_step: i32,
        r_bound: i32,
    ) -> Result<u64, GpuError> {
        let dim = bias.len();
        let b_in: Vec<i32> = bias.iter().map(|&v| v as i32).collect();
        let cfg = [
            dim as u32,
            0,
            bt as u32,
            grad_shift & 15,
            max_step.clamp(1, 32) as u32,
            0,
            0,
            lr_q12.clamp(1, 16_384) as u32,
            0,
            wd_shift.clamp(1, 12) as u32,
            r_bound.clamp(16, 4096) as u32,
            0,
        ];
        let (gx, gy) = dispatch_2d_wg64(dim);
        let (b_new, _) = self.dispatch(
            "bias_lyapunov_update_main",
            "parad_bias_lyapunov_update",
            &cfg,
            grad_mat,
            &[],
            Some(&b_in),
            None,
            dim,
            0,
            gx,
            gy,
        )?;
        let mut diffs = 0u64;
        for (dst, &src) in bias.iter_mut().zip(b_new.iter()) {
            let v = src.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            if *dst != v {
                diffs += 1;
                *dst = v;
            }
        }
        Ok(diffs)
    }

    pub fn conv8_gather_fwd(
        &mut self,
        conv_embed: &[i16],
        token_meta: &[i32],
        batch_size: usize,
        seq_len: usize,
    ) -> Result<Vec<i32>, GpuError> {
        let ce_i32: Vec<i32> = conv_embed.iter().map(|&v| v as i32).collect();
        let total = batch_size * seq_len * FAST_CONV_IN_DIM;
        let cfg = [16, 0, batch_size as u32, seq_len as u32, 0, 0, 0, 0, 0, 0, 0, 0];
        let (gx, gy) = dispatch_2d_wg64(total);
        let (out, _) = self.dispatch(
            "conv8_gather_fwd_main",
            "parad_conv8_gather_fwd",
            &cfg,
            &ce_i32,
            token_meta,
            None,
            None,
            total,
            0,
            gx,
            gy,
        )?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn conv8_scatter_update(
        &mut self,
        conv_embed: &mut [i16],
        d_u_conv: &[i32],
        token_meta: &[i32],
        batch_size: usize,
        seq_len: usize,
        lr_q12: i32,
        wd_shift: i32,
        max_step: i32,
        r_bound: i32,
    ) -> Result<u64, GpuError> {
        let w_in: Vec<i32> = conv_embed.iter().map(|&v| v as i32).collect();
        let cfg = [
            32_768,
            0,
            batch_size as u32,
            seq_len as u32,
            max_step.clamp(1, 32) as u32,
            0,
            0,
            lr_q12.clamp(1, 16_384) as u32,
            0,
            wd_shift.clamp(1, 12) as u32,
            r_bound.clamp(16, 4096) as u32,
            0,
        ];
        let (gx, gy) = dispatch_2d_wg64(32_768);
        let (w_new, _) = self.dispatch(
            "conv8_scatter_update_main",
            "parad_conv8_scatter_update",
            &cfg,
            d_u_conv,
            token_meta,
            Some(&w_in),
            None,
            32_768,
            0,
            gx,
            gy,
        )?;
        let mut diffs = 0u64;
        for (dst, &src) in conv_embed.iter_mut().zip(w_new.iter()) {
            let v = src.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            if *dst != v {
                diffs += 1;
                *dst = v;
            }
        }
        Ok(diffs)
    }

    pub fn embed_gather_fwd(
        &mut self,
        byte_embed: &[i16],
        token_meta: &[i32],
        bt: usize,
        d_fast: usize,
    ) -> Result<Vec<i32>, GpuError> {
        let e_i32: Vec<i32> = byte_embed.iter().map(|&v| v as i32).collect();
        let total = bt * d_fast;
        let cfg = [0, d_fast as u32, bt as u32, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let (gx, gy) = dispatch_2d_wg64(total);
        let (out, _) = self.dispatch(
            "embed_gather_fwd_main",
            "parad_embed_gather_fwd",
            &cfg,
            &e_i32,
            token_meta,
            None,
            None,
            total,
            0,
            gx,
            gy,
        )?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn embed_scatter_update(
        &mut self,
        byte_embed: &mut [i16],
        d_x_mix: &[i32],
        token_meta: &[i32],
        bt: usize,
        d_fast: usize,
        lr_q12: i32,
        wd_shift: i32,
        max_step: i32,
        r_bound: i32,
    ) -> Result<u64, GpuError> {
        let total = BYTE_VOCAB * d_fast;
        let w_in: Vec<i32> = byte_embed.iter().map(|&v| v as i32).collect();
        let cfg = [
            total as u32,
            d_fast as u32,
            bt as u32,
            0,
            max_step.clamp(1, 32) as u32,
            0,
            0,
            lr_q12.clamp(1, 16_384) as u32,
            0,
            wd_shift.clamp(1, 12) as u32,
            r_bound.clamp(16, 4096) as u32,
            0,
        ];
        let (gx, gy) = dispatch_2d_wg64(total);
        let (w_new, _) = self.dispatch(
            "embed_scatter_update_main",
            "parad_embed_scatter_update",
            &cfg,
            d_x_mix,
            token_meta,
            Some(&w_in),
            None,
            total,
            0,
            gx,
            gy,
        )?;
        let mut diffs = 0u64;
        for (dst, &src) in byte_embed.iter_mut().zip(w_new.iter()) {
            let v = src.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            if *dst != v {
                diffs += 1;
                *dst = v;
            }
        }
        Ok(diffs)
    }

    pub fn s4_fast_episode_fwd(
        &mut self,
        u_in: &[i32],
        token_meta: &[i32],
        a_q15: &[i16],
        batch_size: usize,
        seq_len: usize,
        dim: usize,
    ) -> Result<Vec<i32>, GpuError> {
        let a_i32: Vec<i32> = a_q15.iter().map(|&v| v as i32).collect();
        let cfg = [dim as u32, 0, batch_size as u32, seq_len as u32, 0, 0, 0, 0, 0, 0, 0, 0];
        let (gx, gy) = dispatch_2d_wg64(batch_size * dim);
        let (out, _) = self.dispatch(
            "s4_fast_episode_fwd_main",
            "parad_s4_fast_episode_fwd",
            &cfg,
            u_in,
            token_meta,
            Some(&a_i32),
            None,
            batch_size * seq_len * dim,
            0,
            gx,
            gy,
        )?;
        Ok(out)
    }

    pub fn s4_fast_episode_bwd(
        &mut self,
        dx: &[i32],
        token_meta: &[i32],
        a_q15: &[i16],
        batch_size: usize,
        seq_len: usize,
        dim: usize,
    ) -> Result<(Vec<i32>, Vec<i32>), GpuError> {
        let a_i32: Vec<i32> = a_q15.iter().map(|&v| v as i32).collect();
        let bt_d = batch_size * seq_len * dim;
        let cfg = [dim as u32, 0, batch_size as u32, seq_len as u32, 0, 0, 0, 0, 0, 0, 0, 0];
        let (gx, gy) = dispatch_2d_wg64(batch_size * dim);
        let (out, _) = self.dispatch(
            "s4_fast_episode_bwd_main",
            "parad_s4_fast_episode_bwd",
            &cfg,
            dx,
            token_meta,
            Some(&a_i32),
            None,
            2 * bt_d,
            0,
            gx,
            gy,
        )?;
        Ok((out[..bt_d].to_vec(), out[bt_d..2 * bt_d].to_vec()))
    }

    pub fn deltanet_episode_fwd(
        &mut self,
        q_norm: &[i32],
        k_norm: &[i32],
        v_raw: &[i32],
        token_meta: &[i32],
        batch_size: usize,
        seq_len: usize,
    ) -> Result<Vec<i32>, GpuError> {
        self.dispatch_delta_forward(q_norm, k_norm, v_raw, token_meta, batch_size, seq_len, false)
            .map(|(result, _)| result)
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_delta_forward(
        &mut self,
        q_norm: &[i32],
        k_norm: &[i32],
        v_raw: &[i32],
        token_meta: &[i32],
        batch_size: usize,
        seq_len: usize,
        record: bool,
    ) -> Result<(Vec<i32>, Vec<i32>), GpuError> {
        let mut qkv = Vec::with_capacity(q_norm.len() + k_norm.len() + v_raw.len());
        qkv.extend_from_slice(q_norm);
        qkv.extend_from_slice(k_norm);
        qkv.extend_from_slice(v_raw);
        let rows = batch_size * seq_len;
        let n = rows * DELTANET_KV_DIM;
        let tape_len = if record { rows * DELTA_READ_TAPE_WORDS } else { 0 };
        if record && (!(1..=4).contains(&batch_size) || !(1..=154).contains(&seq_len)
            || q_norm.len() != n || k_norm.len() != n || v_raw.len() != n
            || token_meta.len() != rows)
        {
            return Err(GpuError::InvalidLayout("invalid Delta diagnostic forward frame".into()));
        }
        let mut cfg = [
            DELTANET_KV_DIM as u32,
            0,
            batch_size as u32,
            seq_len as u32,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        let (gx, gy) = dispatch_2d_wg64(batch_size * DELTANET_KV_DIM);
        if record {
            cfg[4..8].copy_from_slice(&[(3 * n) as u32, rows as u32, tape_len as u32, n as u32]);
        }
        self.dispatch(
            if record { "deltanet_episode_read_tape_main" } else { "deltanet_episode_fwd_main" },
            if record { "parad_deltanet_episode_read_tape" } else { "parad_deltanet_episode_fwd" },
            &cfg,
            &qkv,
            token_meta,
            None,
            None,
            n,
            tape_len,
            gx,
            gy,
        )
    }


    fn dispatch_delta_read_pull(
        &mut self,
        dy: &[i32],
        tape: &[i32],
        batch_size: usize,
        seq_len: usize,
    ) -> Result<Vec<i32>, GpuError> {
        let rows = batch_size * seq_len;
        let n = rows * DELTANET_KV_DIM;
        let tape_len = rows * DELTA_READ_TAPE_WORDS;
        if !(1..=4).contains(&batch_size) || !(1..=154).contains(&seq_len)
            || dy.len() != n || tape.len() != tape_len
        {
            return Err(GpuError::InvalidLayout("invalid Delta diagnostic read-credit frame".into()));
        }
        let cfg = [32, 0, batch_size as u32, seq_len as u32, n as u32, 0, tape_len as u32, n as u32, 0, 0, 0, 0];
        let (gx, gy) = dispatch_2d_wg64(n);
        self.dispatch(
            "deltanet_episode_read_pull_main", "parad_deltanet_episode_read_pull",
            &cfg, dy, &[], Some(tape), None, n, 0, gx, gy,
        ).map(|(result, _)| result)
    }

    fn dispatch_delta_clip_credit(
        &mut self,
        dy: &[i32],
        forward: &[i32],
        rail: i32,
    ) -> Result<Vec<i32>, GpuError> {
        let n = dy.len();
        if n != forward.len() || n == 0 || n > u32::MAX as usize {
            return Err(GpuError::InvalidLayout("inconsistent Delta diagnostic clip planes".into()));
        }
        let cfg = [n as u32, 0, 0, 0, 0, 0, 0, 0, 0, 0, rail as u32, 0];
        let (gx, gy) = dispatch_2d_wg64(n);
        self.dispatch(
            "deltanet_clip_credit_main", "parad_deltanet_clip_credit",
            &cfg, dy, forward, None, None, n, 0, gx, gy,
        ).map(|(result, _)| result)
    }

    pub fn vec_add_clamp(
        &mut self,
        a: &[i32],
        b: &[i32],
        b_shift: u32,
        lim: i32,
    ) -> Result<Vec<i32>, GpuError> {
        let n = a.len();
        let cfg = [
            n as u32,
            0,
            0,
            b_shift & 15,
            0,
            0,
            0,
            0,
            0,
            0,
            lim.max(1) as u32,
            0,
        ];
        let (gx, gy) = dispatch_2d_wg64(n);
        let (out, _) = self.dispatch(
            "vec_add_clamp_main",
            "parad_vec_add_clamp",
            &cfg,
            a,
            b,
            None,
            None,
            n,
            0,
            gx,
            gy,
        )?;
        Ok(out)
    }

    pub fn clock_pool_mean(
        &mut self,
        src: &[i32],
        batch_size: usize,
        t_src: usize,
        t_dst: usize,
        dim: usize,
        out_shift: u32,
    ) -> Result<Vec<i32>, GpuError> {
        let total = batch_size * t_dst * dim;
        let cfg = [
            dim as u32,
            t_dst as u32,
            batch_size as u32,
            t_src as u32,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            out_shift & 15,
        ];
        let (gx, gy) = dispatch_2d_wg64(total);
        let (out, _) = self.dispatch(
            "clock_pool_mean_main",
            "parad_clock_pool_mean",
            &cfg,
            src,
            &[],
            None,
            None,
            total,
            0,
            gx,
            gy,
        )?;
        Ok(out)
    }

    pub fn clock_broadcast_causal(
        &mut self,
        src: &[i32],
        token_meta: &[i32],
        batch_size: usize,
        t_src: usize,
        t_dst: usize,
        dim: usize,
        out_shift: u32,
    ) -> Result<Vec<i32>, GpuError> {
        let total = batch_size * t_dst * dim;
        let cfg = [
            dim as u32,
            t_src as u32,
            batch_size as u32,
            t_dst as u32,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            out_shift & 15,
        ];
        let (gx, gy) = dispatch_2d_wg64(total);
        let (out, _) = self.dispatch(
            "clock_broadcast_causal_main",
            "parad_clock_broadcast_causal",
            &cfg,
            src,
            token_meta,
            None,
            None,
            total,
            0,
            gx,
            gy,
        )?;
        Ok(out)
    }

    /// Dispatch the compiled transpose of the existing routing with the same
    /// reset mask and one straight-through fixed-point shift after accumulation.
    pub fn clock_broadcast_pullback(
        &mut self,
        grad: &[i32],
        token_meta: &[i32],
        batch_size: usize,
        t_src: usize,
        t_dst: usize,
        dim: usize,
        out_shift: u32,
    ) -> Result<Vec<i32>, GpuError> {
        let total = batch_size * t_src * dim;
        let cfg = [
            dim as u32, t_src as u32, batch_size as u32, t_dst as u32,
            0, 0, 0, 0, 0, 0, 0, out_shift & 15,
        ];
        let (gx, gy) = dispatch_2d_wg64(total);
        let (out, _) = self.dispatch(
            "clock_broadcast_pullback_main",
            "parad_clock_broadcast_pullback",
            &cfg,
            grad,
            token_meta,
            None,
            None,
            total,
            0,
            gx,
            gy,
        )?;
        Ok(out)
    }

    /// Transport eight signed scores and the post-display support mask.
    /// The checked entry owns abstention, tie order and score comparison.
    pub fn draft_rank8(
        &mut self,
        scores: &[i32; 8],
        visible: u8,
    ) -> Result<Option<usize>, GpuError> {
        let mut words = [0i32; 9];
        words[..8].copy_from_slice(scores);
        words[8] = i32::from(visible);
        let (out, _) = self.dispatch(
            "draft_rank8_main", "parad_draft_rank8", &[0; 12],
            &words, &[0], None, None, 1, 0, 1, 1,
        )?;
        match out.as_slice() {
            [-1] => Ok(None),
            [slot @ 0..=7] if visible & (1u8 << *slot) != 0 => Ok(Some(*slot as usize)),
            _ => Err(GpuError::InvalidLayout(
                "compiled draft ranking returned an invalid slot".into(),
            )),
        }
    }

    /// One checked draw over eight preordered logits. Host transports the
    /// raw unsigned entropy word as two signed i32 bit patterns, low first.
    pub fn boltzmann_draw8(
        &mut self,
        logits: &[i32; 8],
        inv_temp_q12: i32,
        entropy: u64,
    ) -> Result<usize, GpuError> {
        let cfg = [8, 0, 0, 0, 0, 0, 0, inv_temp_q12 as u32, 0, 0, 0, 0];
        let words = [entropy as u32 as i32, (entropy >> 32) as u32 as i32];
        let (out, _) = self.dispatch(
            "boltzmann_draw8_main",
            "parad_boltzmann_draw8",
            &cfg,
            logits,
            &words,
            None,
            None,
            1,
            0,
            1,
            1,
        )?;
        let slot = out[0];
        if !(0..8).contains(&slot) {
            return Err(GpuError::InvalidLayout("compiled eight-way draw rejected its row".into()));
        }
        Ok(slot as usize)
    }

    pub fn boltzmann_cdf_weights(
        &mut self,
        top_k_logits: &[i32],
        inv_temp_q12: i32,
    ) -> Result<(Vec<i32>, i32), GpuError> {
        let k = top_k_logits.len().clamp(1, 16);
        let cfg = [
            k as u32,
            0,
            0,
            0,
            0,
            0,
            0,
            inv_temp_q12 as u32,
            0,
            0,
            0,
            0,
        ];
        let (out, _) = self.dispatch(
            "boltzmann_cdf_weights_main",
            "parad_boltzmann_cdf_weights",
            &cfg,
            &top_k_logits[..k],
            &[],
            None,
            None,
            k + 1,
            0,
            1,
            1,
        )?;
        Ok((out[..k].to_vec(), out[k]))
    }

    pub fn adjoint_target_shift(
        &mut self,
        y_hat: &[i32],
        dy: &[i32],
        alpha_shift: i32,
        lim: i32,
    ) -> Result<Vec<i32>, GpuError> {
        let n = y_hat.len();
        let cfg = [
            n as u32,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            alpha_shift.clamp(0, 12) as u32,
            lim.max(1) as u32,
            0,
        ];
        let (gx, gy) = dispatch_2d_wg64(n);
        let (out, _) = self.dispatch(
            "adjoint_target_shift_main",
            "parad_adjoint_target_shift",
            &cfg,
            y_hat,
            dy,
            None,
            None,
            n,
            0,
            gx,
            gy,
        )?;
        Ok(out)
    }
}

/// Persistent `i32` momentum error-feedback accumulators for all 12 plastic matrices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WrelaTrunkMomenta {
    pub conv_proj: Vec<i32>,
    pub fast_in: Vec<i32>,
    pub ffn_gate: Vec<i32>,
    pub ffn_up: Vec<i32>,
    pub ffn_down: Vec<i32>,
    pub byte_head: Vec<i32>,
    pub fast_to_med: Vec<i32>,
    pub med_to_fast: Vec<i32>,
    pub med_to_slow: Vec<i32>,
    pub slow_to_med: Vec<i32>,
    pub slow_to_deep: Vec<i32>,
    pub deep_to_slow: Vec<i32>,
}

impl WrelaTrunkMomenta {
    pub fn zeros_for(ckpt: &Wmind04Checkpoint) -> Self {
        Self {
            conv_proj: vec![0i32; ckpt.cas_conv_proj.len()],
            fast_in: vec![0i32; ckpt.cas_fast_in.len()],
            ffn_gate: vec![0i32; ckpt.cas_ffn_gate.len()],
            ffn_up: vec![0i32; ckpt.cas_ffn_up.len()],
            ffn_down: vec![0i32; ckpt.cas_ffn_down.len()],
            byte_head: vec![0i32; ckpt.cas_byte_head.len()],
            fast_to_med: vec![0i32; ckpt.cas_fast_to_med.len()],
            med_to_fast: vec![0i32; ckpt.cas_med_to_fast.len()],
            med_to_slow: vec![0i32; ckpt.cas_med_to_slow.len()],
            slow_to_med: vec![0i32; ckpt.cas_slow_to_med.len()],
            slow_to_deep: vec![0i32; ckpt.cas_slow_to_deep.len()],
            deep_to_slow: vec![0i32; ckpt.cas_deep_to_slow.len()],
        }
    }
}

/// Changed storage lanes, including decay. Not evidence of nonzero
/// backpropagated signal, learning, or downstream use by any particular band.
#[derive(Default, Clone, Debug)]
pub struct WrelaTrunkSyncDiffs {
    pub byte_head: u64,
    pub b_byte_head: u64,
    pub ffn_down: u64,
    pub ffn_gate: u64,
    pub ffn_up: u64,
    pub conv_proj: u64,
    pub fast_in: u64,
    pub byte_embed: u64,
    pub conv_embed: u64,
    pub fast_to_med: u64,
    pub med_to_fast: u64,
    pub med_to_slow: u64,
    pub slow_to_med: u64,
    pub slow_to_deep: u64,
    pub deep_to_slow: u64,
}

impl WrelaTrunkSyncDiffs {
    pub fn add_assign(&mut self, o: &Self) {
        self.byte_head += o.byte_head;
        self.b_byte_head += o.b_byte_head;
        self.ffn_down += o.ffn_down;
        self.ffn_gate += o.ffn_gate;
        self.ffn_up += o.ffn_up;
        self.conv_proj += o.conv_proj;
        self.fast_in += o.fast_in;
        self.byte_embed += o.byte_embed;
        self.conv_embed += o.conv_embed;
        self.fast_to_med += o.fast_to_med;
        self.med_to_fast += o.med_to_fast;
        self.med_to_slow += o.med_to_slow;
        self.slow_to_med += o.slow_to_med;
        self.slow_to_deep += o.slow_to_deep;
        self.deep_to_slow += o.deep_to_slow;
    }

    pub fn all_15_nonzero(&self) -> bool {
        self.byte_head > 0
            && self.b_byte_head > 0
            && self.ffn_down > 0
            && self.ffn_gate > 0
            && self.ffn_up > 0
            && self.conv_proj > 0
            && self.fast_in > 0
            && self.byte_embed > 0
            && self.conv_embed > 0
            && self.fast_to_med > 0
            && self.med_to_fast > 0
            && self.med_to_slow > 0
            && self.slow_to_med > 0
            && self.slow_to_deep > 0
            && self.deep_to_slow > 0
    }
}

/// Receipt from one full-trunk 4-clock compiled `.Wrela` forward+backward+muP-BennaFusi step.
#[derive(Clone, Debug)]
pub struct WrelaTrunkStepReceipt {
    pub mean_ce_q12: i32,
    pub bytes_trained: usize,
    pub elapsed_us: u64,
    pub diffs: WrelaTrunkSyncDiffs,
}

/// Read-only evaluation receipt from running the EXACT SAME compiled `.Wrela` forward passes.
#[derive(Clone, Debug)]
pub struct WrelaEvalReceipt {
    pub mean_bpb_q12: i32,
    pub top1_hits: usize,
    pub total_tokens: usize,
    pub last_logits: Vec<i32>,
}

fn i16_to_i32(xs: &[i16]) -> Vec<i32> {
    xs.iter().map(|&v| v as i32).collect()
}

// Host projection only: keep exactly the requested rows in caller order.
// This accepts noncontiguous and repeated rows but no malformed selection.
fn select_readout_rows<'a>(
    full: &'a [i32],
    width: usize,
    rows: Option<&[usize]>,
) -> Result<Cow<'a, [i32]>, GpuError> {
    let Some(rows) = rows else {
        return Ok(Cow::Borrowed(full));
    };
    if width == 0 || full.len() % width != 0 {
        return Err(GpuError::InvalidLayout("invalid ParAD readout row width".into()));
    }
    let count = full.len() / width;
    if rows.is_empty() || rows.len() > count || rows.iter().any(|&r| r >= count) {
        return Err(GpuError::InvalidLayout("invalid ParAD readout rows".into()));
    }
    let mut selected = Vec::with_capacity(rows.len() * width);
    for &row in rows {
        selected.extend_from_slice(&full[row * width..(row + 1) * width]);
    }
    Ok(Cow::Owned(selected))
}

// The emitted planner owns event boundaries, reset semantics, routing and
// inverse lists. Transport only validates and unpacks its rectangular ABI;
// neither the row capacity nor the window horizon determines a parent index.
#[derive(PartialEq, Eq, Debug)]
struct ClockTape {
    batches: usize,
    lower: usize,
    upper: usize,
    active: usize,
    words: Vec<i32>,
    upper_meta: Vec<i32>,
}

impl ClockTape {
    fn plan(
        backend: &mut WrelaComputeBackend, meta: &[i32], batches: usize, lower: usize,
    ) -> Result<Self, GpuError> {
        if lower == 0 {
            return Ok(Self { batches, lower, upper: 0, active: 0, words: vec![], upper_meta: vec![] });
        }
        let cfg = [0, 0, batches as u32, lower as u32, 0, 0, 0, 0, 0, 0, 0, 0];
        let (gx, gy) = dispatch_2d_wg64(batches);
        let (words, _) = backend.dispatch(
            "clock_tape4_plan_main", "parad_clock_tape4_plan", &cfg, meta, &[], None, None,
            batches * (1 + lower * 10), 0, gx, gy,
        )?;
        Self::unpack(words, batches, lower)
    }

    fn unpack(words: Vec<i32>, batches: usize, lower: usize) -> Result<Self, GpuError> {
        let invalid = || GpuError::InvalidLayout("malformed compiled clock tape".into());
        // [count | lower holds | upper metadata | children | consumers].
        let stride = 1 + lower * 10;
        if words.len() != batches * stride {
            return Err(invalid());
        }
        let mut upper = 0;
        let mut active = 0;
        for rec in words.chunks_exact(stride) {
            let count = usize::try_from(rec[0]).map_err(|_| invalid())?;
            if count > lower ||
                rec[1 + lower..1 + lower + count].iter().any(|&i| i != 0 && i != 256) ||
                rec[1 + lower + count..1 + 2 * lower].iter().any(|&i| i != 512) ||
                rec[1..=lower].iter().any(|&i| i < -1 || i >= rec[0]) ||
                rec[1 + 2 * lower..].iter().any(|&i| i < -1 || i >= lower as i32) {
                return Err(invalid());
            }
            upper = upper.max(count);
            active += count;
        }
        let mut upper_meta = Vec::with_capacity(batches * upper);
        for rec in words.chunks_exact(stride) {
            upper_meta.extend_from_slice(&rec[1 + lower..1 + lower + upper]);
        }
        Ok(Self { batches, lower, upper, active, words, upper_meta })
    }

    fn rows(&self) -> usize {
        self.batches * self.upper
    }

    fn dispatch(
        &self, backend: &mut WrelaComputeBackend, op: ClockOp, src: &[i32],
        dim: usize, shift: u32,
    ) -> Result<Vec<i32>, GpuError> {
        let (shader, export, up) = match op {
            ClockOp::Pool => ("clock_tape4_pool_main", "parad_clock_tape4_pool", true),
            ClockOp::Broadcast => ("clock_tape4_broadcast_main", "parad_clock_tape4_broadcast", false),
            ClockOp::Pullback => ("clock_tape4_pullback_main", "parad_clock_tape4_pullback", true),
            ClockOp::PoolPullback => ("clock_tape4_pool_pullback_main", "parad_clock_tape4_pool_pullback", false),
        };
        let (from, to) = if up { (self.lower, self.upper) } else { (self.upper, self.lower) };
        if self.upper == 0 || shift > 15 || dim == 0 || src.len() != self.batches * from * dim {
            return Err(GpuError::InvalidLayout("invalid clock transfer buffers".into()));
        }
        let cfg = [
            dim as u32, self.upper as u32, self.batches as u32, self.lower as u32,
            0, 0, 0, 0, 0, 0, 0, shift,
        ];
        let n = self.batches * to * dim;
        let (gx, gy) = dispatch_2d_wg64(n);
        let (out, _) = backend.dispatch(
            shader, export, &cfg, src, &self.words, None, None, n, 0, gx, gy,
        )?;
        Ok(out)
    }
}

enum ClockOp { Pool, Broadcast, Pullback, PoolPullback }

#[derive(PartialEq, Eq, Debug)]
struct ClockLevel {
    tape: ClockTape,
    pooled: Vec<i32>,
    state: Vec<i32>, // the state actually sent to the downward projection
    unconditioned: Option<Vec<i32>>,
    inv_rms: Vec<i32>,
}

impl ClockLevel {
    #[allow(clippy::too_many_arguments)]
    fn ascend(
        backend: &mut WrelaComputeBackend,
        src: &[i32], meta: &[i32], batches: usize, width: usize,
        proj: &Cascade4Slab, decay: &[i16], input_dim: usize, dim: usize, scale: i32,
    ) -> Result<Self, GpuError> {
        let tape = ClockTape::plan(backend, meta, batches, width)?;
        let n = tape.rows();
        if n == 0 {
            return Ok(Self { tape, pooled: vec![], state: vec![], unconditioned: None, inv_rms: vec![] });
        }
        let pooled = tape.dispatch(backend, ClockOp::Pool, src, input_dim, 0)?;
        let pre = backend.dense_fwd(
            &i16_to_i32(&proj.u0), &pooled, None, n, dim, input_dim, 10, scale, 16384,
        )?;
        let raw = backend.s4_fast_episode_fwd(
            &pre, &tape.upper_meta, decay, batches, tape.upper, dim,
        )?;
        let (state, inv_rms) = backend.rms_norm_fwd(&raw, n, dim, 2048)?;
        Ok(Self { tape, pooled, state, unconditioned: None, inv_rms })
    }

    fn feedback(
        &self, backend: &mut WrelaComputeBackend,
        proj: &Cascade4Slab, lower_dim: usize, dim: usize, scale: i32, shift: u32,
    ) -> Result<Option<Vec<i32>>, GpuError> {
        if self.tape.active == 0 {
            return Ok(None);
        }
        let up = backend.dense_fwd(
            &i16_to_i32(&proj.u0), &self.state, None, self.tape.rows(), lower_dim, dim,
            10, scale, 4096,
        )?;
        Ok(Some(self.tape.dispatch(backend, ClockOp::Broadcast, &up, lower_dim, shift)?))
    }

    fn add_feedback(&mut self, backend: &mut WrelaComputeBackend, held: &[i32]) -> Result<(), GpuError> {
        // The upper ascent already consumed this original state. Keep it for
        // that branch's VJP; the new state serves only the downward branch.
        let conditioned = backend.vec_add_clamp(&self.state, held, 0, 16384)?;
        self.unconditioned = Some(std::mem::replace(&mut self.state, conditioned));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn return_feedback(
        &self, backend: &mut WrelaComputeBackend, lower_grad: &[i32],
        proj: &Cascade4Slab, lower_dim: usize, dim: usize, scale: i32, shift: u32, outer_shift: u32,
    ) -> Result<FeedbackGrads, GpuError> {
        if self.tape.active == 0 {
            return Ok(FeedbackGrads::default());
        }
        let n = self.tape.rows();
        let incoming = self.tape.dispatch(backend, ClockOp::Pullback, lower_grad, lower_dim, shift)?;
        let down = backend.dense_outer_grad(
            &incoming, &self.state, n, lower_dim, dim, outer_shift, 524_287,
        )?;
        let shared = backend.dense_bwd_in(
            &i16_to_i32(&proj.u0), &incoming, n, lower_dim, dim, 10, scale, 16384,
        )?;
        Ok(FeedbackGrads { down, shared })
    }

    #[allow(clippy::too_many_arguments)]
    fn return_ascent(
        &self, backend: &mut WrelaComputeBackend, direct: &[i32], higher: &[i32],
        proj: &Cascade4Slab, decay: &[i16], lower_dim: usize, dim: usize, scale: i32, outer_shift: u32,
    ) -> Result<AscentGrads, GpuError> {
        if self.tape.active == 0 {
            return Ok(AscentGrads::default());
        }
        // At the normalized state, there are two uses: its own downward
        // residual and the higher band's ascent. Merge *before* this band's
        // RMS and temporal pullback so late errors reach earlier pool rows.
        let merged = if higher.is_empty() {
            Cow::Borrowed(direct)
        } else {
            Cow::Owned(backend.vec_add_clamp(direct, higher, 0, 16384)?)
        };
        let n = self.tape.rows();
        let state = self.unconditioned.as_deref().unwrap_or(&self.state);
        let d_state = backend.rms_norm_bwd(&merged, state, &self.inv_rms, n, dim, 2048)?;
        let (d_pre, _) = backend.s4_fast_episode_bwd(
            &d_state, &self.tape.upper_meta, decay, self.tape.batches, self.tape.upper, dim,
        )?;
        let up = backend.dense_outer_grad(&d_pre, &self.pooled, n, dim, lower_dim, outer_shift, 524_287)?;
        let d_pool = backend.dense_bwd_in(&i16_to_i32(&proj.u0), &d_pre, n, dim, lower_dim, 10, scale, 16384)?;
        let lower = self.tape.dispatch(backend, ClockOp::PoolPullback, &d_pool, lower_dim, 0)?;
        Ok(AscentGrads { up, lower })
    }
}

#[derive(Default)]
struct FeedbackGrads {
    down: Vec<i32>,
    shared: Vec<i32>,
}

#[derive(Default)]
struct AscentGrads {
    up: Vec<i32>,
    lower: Vec<i32>,
}

// Internal frame-local transport only. An observation cannot inject a
// tape, checkpoint/query matrix, or resident state from another owner.
const DELTA_READ_TAPE_WORDS: usize = 544;
struct DeltaReadFrame {
    tape: Vec<i32>,
    q_norm: Vec<i32>,
    q_inv_rms: Vec<i32>,
    q_raw: Vec<i32>,
    dout: Vec<i32>,
    x_mix_raw: Vec<i32>,
}

struct Forward4 {
    u_conv: Vec<i32>,
    drive: Vec<i32>,
    unconditioned_drive: Option<Vec<i32>>,
    med: ClockLevel,
    slow: ClockLevel,
    deep: ClockLevel,
    x_mix: Vec<i32>,
    x_mix_inv_rms: Vec<i32>,
    g_pre: Vec<i32>,
    v_pre: Vec<i32>,
    ffn_hid: Vec<i32>,
    ro_q12: Vec<i32>,
    ro_inv_rms: Vec<i32>,
    logits: Vec<i32>,
    delta_read: Option<DeltaReadFrame>,
}

fn checked_frame_len(meta: &[i32], batches: usize, width: usize) -> Result<usize, GpuError> {
    batches.checked_mul(width)
        .filter(|&n| n != 0 && n <= 65_536 && n == meta.len())
        .ok_or_else(|| GpuError::InvalidLayout("invalid clock input frame".into()))
}

fn validate_cascade_planes(cas: &Cascade4Slab, mom: &[i32]) -> Result<(), GpuError> {
    let n = cas.len();
    if n == 0 || [mom.len(), cas.u1.len(), cas.u2.len(), cas.u3.len(),
        cas.rem0.len(), cas.rem1.len(), cas.rem2.len()].iter().any(|&len| len != n)
    {
        return Err(GpuError::InvalidLayout("inconsistent cascade plane lengths".into()));
    }
    Ok(())
}

// The compiled fast path does not compact holes across Conv8, DeltaNet
// or train-time CE. Only trailing inference storage can be ignored end to
// end. Refuse unsupported masks rather than treating them as NUL samples.
fn validate_fast_metadata(meta: &[i32], width: usize, training: bool) -> Result<(), GpuError> {
    for row in meta.chunks_exact(width) {
        let mut storage = false;
        for &word in row {
            match word {
                0..=511 if !storage => {}
                512 | 768 if !training => storage = true,
                _ => return Err(GpuError::InvalidLayout(
                    "invalid or unsupported fast-clock storage mask".into(),
                )),
            }
        }
    }
    Ok(())
}

/// Execute ONLY the compiled `.Wrela` 4-clock forward pass (`ablate_slow_deep` controls `@slow/@deep`
/// causal ablation probe) — used by BOTH training AND read-only evaluation AND Boltzmann generation!
fn run_compiled_forward_4clock(
    backend: &mut WrelaComputeBackend,
    ckpt: &Wmind04Checkpoint,
    token_meta: &[i32],
    batch_size: usize,
    seq_len: usize,
    ablate_slow_deep: bool,
    readout_rows: Option<&[usize]>,
) -> Result<Forward4, GpuError> {
    run_compiled_forward_4clock_mode(
        backend, ckpt, token_meta, batch_size, seq_len, ablate_slow_deep, readout_rows, false,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_compiled_forward_4clock_mode(
    backend: &mut WrelaComputeBackend,
    ckpt: &Wmind04Checkpoint,
    token_meta: &[i32],
    batch_size: usize,
    seq_len: usize,
    ablate_slow_deep: bool,
    readout_rows: Option<&[usize]>,
    query_credit: bool,
) -> Result<Forward4, GpuError> {
    let df = ckpt.cfg.d_fast;
    let dff = ckpt.cfg.d_ffn();
    let dm = ckpt.cfg.d_med;
    let ds = ckpt.cfg.d_slow;
    let dd = ckpt.cfg.d_deep;
    let bt = checked_frame_len(token_meta, batch_size, seq_len)?;
    validate_fast_metadata(token_meta, seq_len, false)?;

    let sc_df = mup_hidden_fwd_scale_q12(df);
    let sc_dff = mup_hidden_fwd_scale_q12(dff);
    let sc_dm = mup_hidden_fwd_scale_q12(dm);
    let sc_ds = mup_hidden_fwd_scale_q12(ds);
    let sc_dd = mup_hidden_fwd_scale_q12(dd);
    let sc_ro = mup_readout_fwd_scale_q12(df);

    // 1. Conv8 + Byte Embedding + Initial @fast S4 (`w_q10 * x_q12 >> 10 = y_q12`)
    let u_conv = backend.conv8_gather_fwd(&ckpt.conv_embed, token_meta, batch_size, seq_len)?;
    let w_cp = i16_to_i32(&ckpt.cas_conv_proj.u0);
    let conv_out = backend.dense_fwd(&w_cp, &u_conv, None, bt, df, FAST_CONV_IN_DIM, 10, 4096, 8192)?;
    let emb_out = backend.embed_gather_fwd(&ckpt.byte_embed, token_meta, bt, df)?;
    let u_local = backend.vec_add_clamp(&emb_out, &conv_out, 0, 16384)?;
    let w_fi = i16_to_i32(&ckpt.cas_fast_in.u0);
    let fast_proj0 = backend.dense_fwd(&w_fi, &u_local, None, bt, df, df, 10, sc_df, 16384)?;
    let h_fast0 = backend.s4_fast_episode_fwd(
        &fast_proj0,
        token_meta,
        &ckpt.a_fast_q15,
        batch_size,
        seq_len,
        df,
    )?;

    // 2. Each band uses only the complete events and reset bits produced
    // by its own checked tape. Its exact forward tape survives for the VJP.
    let mut med = ClockLevel::ascend(
        backend, &h_fast0, token_meta, batch_size, seq_len,
        &ckpt.cas_fast_to_med, &ckpt.a_med_q15, df, dm, sc_df,
    )?;
    let mut slow = ClockLevel::ascend(
        backend, &med.state, &med.tape.upper_meta, batch_size, med.tape.upper,
        &ckpt.cas_med_to_slow, &ckpt.a_slow_q15, dm, ds, sc_dm,
    )?;
    let deep = ClockLevel::ascend(
        backend, &slow.state, &slow.tape.upper_meta, batch_size, slow.tape.upper,
        &ckpt.cas_slow_to_deep, &ckpt.a_deep_q15, ds, dd, sc_ds,
    )?;
    if !ablate_slow_deep {
        if let Some(held) = deep.feedback(backend, &ckpt.cas_deep_to_slow, ds, dd, sc_dd, 0)? {
            slow.add_feedback(backend, &held)?;
        }
        if let Some(held) = slow.feedback(backend, &ckpt.cas_slow_to_med, dm, ds, sc_ds, 0)? {
            med.add_feedback(backend, &held)?;
        }
    }

    // 3. Top-Down Conditioned @fast S4 + DeltaNet + RMSNorm
    let med_fb_fast = med.feedback(backend, &ckpt.cas_med_to_fast, df, dm, sc_dm, 2)?;
    let (drive, unconditioned_drive) = if let Some(held) = &med_fb_fast {
        (backend.vec_add_clamp(&u_local, held, 0, 16384)?, Some(u_local))
    } else {
        (u_local, None)
    };
    let fast_proj = backend.dense_fwd(&w_fi, &drive, None, bt, df, df, 10, sc_df, 16384)?;
    let h_fast = backend.s4_fast_episode_fwd(
        &fast_proj,
        token_meta,
        &ckpt.a_fast_q15,
        batch_size,
        seq_len,
        df,
    )?;
    let x_pre0 = backend.vec_add_clamp(&h_fast, &conv_out, 0, 16384)?;
    let x_pre1 = backend.vec_add_clamp(&x_pre0, &emb_out, 0, 16384)?;
    let x_pre = if let Some(held) = med_fb_fast {
        backend.vec_add_clamp(&x_pre1, &held, 0, 16384)?
    } else {
        x_pre1
    };

    let q_raw = backend.dense_fwd(&i16_to_i32(&ckpt.w_dq), &x_pre, None, bt, DELTANET_KV_DIM, df, 10, sc_df, 16384)?;
    let k_raw = backend.dense_fwd(&i16_to_i32(&ckpt.w_dk), &x_pre, None, bt, DELTANET_KV_DIM, df, 10, sc_df, 16384)?;
    let v_raw = backend.dense_fwd(&i16_to_i32(&ckpt.w_dv), &x_pre, None, bt, DELTANET_KV_DIM, df, 10, sc_df, 16384)?;
    let (q_norm, q_inv_rms) = backend.rms_norm_fwd(&q_raw, bt, DELTANET_KV_DIM, 2048)?;
    let (k_norm, _) = backend.rms_norm_fwd(&k_raw, bt, DELTANET_KV_DIM, 2048)?;
    let (delta_val, tape) = backend.dispatch_delta_forward(
        &q_norm, &k_norm, &v_raw, token_meta, batch_size, seq_len, query_credit,
    )?;
    let dout = backend.dense_fwd(&i16_to_i32(&ckpt.w_do), &delta_val, None, bt, df, DELTANET_KV_DIM, 10, 4096, 4096)?;
    let x_mix_raw = backend.vec_add_clamp(&x_pre, &dout, 0, 16384)?;
    let (x_mix, x_mix_inv_rms) = backend.rms_norm_fwd(&x_mix_raw, bt, df, 2048)?;

    // 4. SwiGLU FFN + Residual RMSNorm + Exact Integer muP `1/d_fast` Readout Head
    // x_mix has the whole timed history after the last cross-row computation.
    // From here the emitted dense kernels only read one token row and fixed
    // weights, SwiGLU is pointwise, and RMSNorm reduces within each row.
    // Only their row counts change. Do not project before this boundary.
    let head_in = select_readout_rows(&x_mix, df, readout_rows)?;
    let readout_n = readout_rows.map_or(bt, |rows| rows.len());
    let w_fg = i16_to_i32(&ckpt.cas_ffn_gate.u0);
    let b_fg = i16_to_i32(&ckpt.b_ffn_gate);
    let g_pre = backend.dense_fwd(&w_fg, &head_in, Some(&b_fg), readout_n, dff, df, 10, sc_df, 4096)?;
    let w_fu = i16_to_i32(&ckpt.cas_ffn_up.u0);
    let b_fu = i16_to_i32(&ckpt.b_ffn_up);
    let v_pre = backend.dense_fwd(&w_fu, &head_in, Some(&b_fu), readout_n, dff, df, 10, sc_df, 4096)?;
    let ffn_hid = backend.swiglu_fwd_bwd(&g_pre, &v_pre, None)?;
    let w_fd = i16_to_i32(&ckpt.cas_ffn_down.u0);
    let b_fd = i16_to_i32(&ckpt.b_ffn_down);
    let ffn_out = backend.dense_fwd(&w_fd, &ffn_hid, Some(&b_fd), readout_n, df, dff, 10, sc_dff, 8192)?;
    let ro_raw = backend.vec_add_clamp(&head_in, &ffn_out, 0, 16384)?;
    let (ro_q12, ro_inv_rms) = backend.rms_norm_fwd(&ro_raw, readout_n, df, 2048)?;

    let w_bh = i16_to_i32(&ckpt.cas_byte_head.u0);
    let b_bh = i16_to_i32(&ckpt.b_byte_head);
    let logits = backend.dense_fwd(&w_bh, &ro_q12, Some(&b_bh), readout_n, BYTE_VOCAB, df, 10, sc_ro, 32767)?;

    let delta_read = query_credit.then_some(DeltaReadFrame {
        tape, q_norm, q_inv_rms, q_raw, dout, x_mix_raw,
    });
    Ok(Forward4 {
        u_conv, drive, unconditioned_drive, med, slow, deep, x_mix, x_mix_inv_rms,
        g_pre, v_pre, ffn_hid, ro_q12, ro_inv_rms, logits, delta_read,
    })
}

// Host wiring for the conditioned @fast residual slice. Each operation is
// emitted from checked source: S4 cotangent, dense input transpose, and the
// existing signed/clipped add at the fanout. The old S4 packed second plane
// assumes an identity projection and is not the pullback at the shared input.
fn conditioned_fast_residual_pullback(
    backend: &mut WrelaComputeBackend,
    d_residual: &[i32],
    token_meta: &[i32],
    a_q15: &[i16],
    w_fast: &[i32],
    batch_size: usize,
    seq_len: usize,
    dim: usize,
    scale_q12: i32,
) -> Result<(Vec<i32>, Vec<i32>), GpuError> {
    let (d_proj, _) =
        backend.s4_fast_episode_bwd(d_residual, token_meta, a_q15, batch_size, seq_len, dim)?;
    let d_drive = backend.dense_bwd_in(
        w_fast, &d_proj, batch_size * seq_len, dim, dim, 10, scale_q12, 16384,
    )?;
    let shared = backend.vec_add_clamp(d_residual, &d_drive, 0, 16384)?;
    Ok((d_proj, shared))
}

// Shared @fast matrix: one widened outer reduction across both uses. The
// shift/clamp happens once; sub-LSB contributions can combine.
fn shared_fast_outer(
    backend: &mut WrelaComputeBackend,
    mut direct: Vec<i32>,
    mut drive: Vec<i32>,
    via_ascent: &[i32],
    local: &[i32],
    rows: usize,
    dim: usize,
) -> Result<Vec<i32>, GpuError> {
    drive.extend_from_slice(local);
    direct.extend_from_slice(via_ascent);
    backend.dense_outer_grad(&direct, &drive, 2 * rows, dim, dim, 14, 524_287)
}

struct HeadMixCredit {
    d_mix: Vec<i32>,
    d_logits: Vec<i32>,
    d_ro: Vec<i32>,
    d_switch: Vec<i32>,
    mean_ce_q12: i32,
    g_byte_head: Vec<i32>,
    g_ffn_down: Vec<i32>,
    g_ffn_gate: Vec<i32>,
    g_ffn_up: Vec<i32>,
}

fn head_mix_credit(
    backend: &mut WrelaComputeBackend,
    ckpt: &Wmind04Checkpoint,
    forward: &Forward4,
    tgt_sal_meta: &[i32],
    bt: usize,
    parameter_credit: bool,
) -> Result<HeadMixCredit, GpuError> {
    let df = ckpt.cfg.d_fast;
    let dff = ckpt.cfg.d_ffn();
    let sc_df = mup_hidden_fwd_scale_q12(df);
    let sc_dff = mup_hidden_fwd_scale_q12(dff);
    let sc_ro = mup_readout_fwd_scale_q12(df);
    let Forward4 {
        x_mix, x_mix_inv_rms, g_pre, v_pre, ffn_hid, ro_q12, ro_inv_rms, logits, ..
    } = forward;
    // Softmax CE + 2x reply salience gradient
    let (d_logit_all, ce_per_pos) = backend.softmax_ce_salient(logits, tgt_sal_meta, bt)?;
    let sum_ce: i64 = ce_per_pos.iter().map(|&v| v as i64).sum();
    let mean_ce_q12 = (sum_ce / (bt.max(1) as i64)) as i32;

    // Quantized head path, shared with the real training step.
    // Widened outer-product reductions keep the ordinary fixed-point shifts and order.
    let w_bh = i16_to_i32(&ckpt.cas_byte_head.u0);
    let g_byte_head = if parameter_credit {
        backend.dense_outer_grad(&d_logit_all, ro_q12, bt, BYTE_VOCAB, df, 16, 524_287)?
    } else {
        Vec::new()
    };
    let d_ro_norm = backend.dense_bwd_in(&w_bh, &d_logit_all, bt, BYTE_VOCAB, df, 10, sc_ro, 16384)?;
    let d_ro_all = backend.rms_norm_bwd(&d_ro_norm, ro_q12, ro_inv_rms, bt, df, 2048)?;

    let g_ffn_down = if parameter_credit {
        backend.dense_outer_grad(&d_ro_all, ffn_hid, bt, df, dff, 14, 524_287)?
    } else {
        Vec::new()
    };
    let w_fd = i16_to_i32(&ckpt.cas_ffn_down.u0);
    let d_hid = backend.dense_bwd_in(&w_fd, &d_ro_all, bt, df, dff, 10, sc_dff, 16384)?;
    let dg_du = backend.swiglu_fwd_bwd(g_pre, v_pre, Some(&d_hid))?;
    let n_ff = bt * dff;
    let d_g_pre = &dg_du[..n_ff];
    let d_v_pre = &dg_du[n_ff..2 * n_ff];

    let g_ffn_gate = if parameter_credit {
        backend.dense_outer_grad(d_g_pre, x_mix, bt, dff, df, 14, 524_287)?
    } else {
        Vec::new()
    };
    let g_ffn_up = if parameter_credit {
        backend.dense_outer_grad(d_v_pre, x_mix, bt, dff, df, 14, 524_287)?
    } else {
        Vec::new()
    };
    let dx_g = backend.dense_bwd_in(&i16_to_i32(&ckpt.cas_ffn_gate.u0), d_g_pre, bt, dff, df, 10, sc_df, 16384)?;
    let dx_v = backend.dense_bwd_in(&i16_to_i32(&ckpt.cas_ffn_up.u0), d_v_pre, bt, dff, df, 10, sc_df, 16384)?;
    let d_x_tmp = backend.vec_add_clamp(&d_ro_all, &dx_g, 0, 16384)?;
    let d_x_mix_norm = backend.vec_add_clamp(&d_x_tmp, &dx_v, 0, 16384)?;
    let d_x_mix = backend.rms_norm_bwd(&d_x_mix_norm, x_mix, x_mix_inv_rms, bt, df, 2048)?;

    Ok(HeadMixCredit {
        d_mix: d_x_mix, mean_ce_q12, g_byte_head, g_ffn_down, g_ffn_gate, g_ffn_up,
        d_logits: d_logit_all, d_ro: d_ro_all, d_switch: dg_du,
    })
}

/// Non-mutating read-credit observations on a caller-owned training frame.
/// Use only with a diagnostic ParAD artifact. Measures reachable Q
/// credit at the preprojection fan-out, not K/V temporal or optimizer
/// effects. Counts use the current head/RMS straight-through conventions,
/// not an exact derivative through their quantized or clipped outputs. The
/// exact finite/differential claim is local to the Delta read. Only aggregate
/// counts leave this call; the fresh same-frame tape is internal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeltaQueryCreditObservation {
    pub rows: usize,
    pub mean_ce_q12: i32,
    pub nonzero_receiving_dy: usize,
    pub nonzero_query_dq: usize,
    pub nonzero_preprojection_dx: usize,
}

pub fn observe_compiled_delta_query_credit(
    backend: &mut WrelaComputeBackend,
    ckpt: &Wmind04Checkpoint,
    token_meta: &[i32],
    tgt_sal_meta: &[i32],
    batch_size: usize,
    seq_len: usize,
) -> Result<DeltaQueryCreditObservation, GpuError> {
    let rows = checked_frame_len(token_meta, batch_size, seq_len)?;
    validate_fast_metadata(token_meta, seq_len, true)?;
    if !(1..=4).contains(&batch_size) || !(1..=154).contains(&seq_len)
        || tgt_sal_meta.len() != rows || tgt_sal_meta.iter().any(|t| !(0..=511).contains(t))
    {
        return Err(GpuError::InvalidLayout("invalid Delta diagnostic training frame".into()));
    }
    let frame = run_compiled_forward_4clock_mode(
        backend, ckpt, token_meta, batch_size, seq_len, false, None, true,
    )?;
    let head = head_mix_credit(backend, ckpt, &frame, tgt_sal_meta, rows, false)?;
    let delta = frame.delta_read.ok_or_else(|| GpuError::InvalidLayout(
        "missing same-frame Delta read diagnostic tape".into()))?;

    // Fan-out: isolate only the actual Delta addend. Keep the ordinary
    // residual/optimizer untouched. Gates and math are emitted checked calls.
    let d_x = backend.dispatch_delta_clip_credit(&head.d_mix, &delta.x_mix_raw, 16384)?;
    let d_o = backend.dispatch_delta_clip_credit(&d_x, &delta.dout, 4096)?;
    let df = ckpt.cfg.d_fast;
    let dy = backend.dense_bwd_in(
        &i16_to_i32(&ckpt.w_do), &d_o, rows, df, DELTANET_KV_DIM, 10, 4096, 16384,
    )?;
    let dq = backend.dispatch_delta_read_pull(&dy, &delta.tape, batch_size, seq_len)?;
    let dq_rms = backend.dispatch_delta_clip_credit(&dq, &delta.q_norm, 16384)?;
    let dq_raw = backend.rms_norm_bwd(
        &dq_rms, &delta.q_norm, &delta.q_inv_rms, rows, DELTANET_KV_DIM, 2048,
    )?;
    let dq_proj = backend.dispatch_delta_clip_credit(&dq_raw, &delta.q_raw, 16384)?;
    let d_pre = backend.dense_bwd_in(
        &i16_to_i32(&ckpt.w_dq), &dq_proj, rows, DELTANET_KV_DIM, df, 10,
        mup_hidden_fwd_scale_q12(df), 16384,
    )?;
    let active = |values: &[i32]| values.iter().filter(|&&x| x != 0).count();
    Ok(DeltaQueryCreditObservation {
        rows, mean_ce_q12: head.mean_ce_q12, nonzero_receiving_dy: active(&dy),
        nonzero_query_dq: active(&dq), nonzero_preprojection_dx: active(&d_pre),
    })
}

/// Execute one compiled four-clock forward, byte-CE pullback and muP/Benna-Fusi update.
/// Uses the emitted clock and S4 adjoints within the existing quantized
/// straight-through conventions. The DeltaNet reverse path is still absent.
#[allow(clippy::too_many_arguments)]
pub fn run_compiled_mup_sleep_step(
    backend: &mut WrelaComputeBackend,
    ckpt: &mut Wmind04Checkpoint,
    mom: &mut WrelaTrunkMomenta,
    token_meta: &[i32],
    tgt_sal_meta: &[i32],
    batch_size: usize,
    seq_len: usize,
    base_lr_q12: i32,
) -> Result<WrelaTrunkStepReceipt, GpuError> {
    let t0 = Instant::now();
    let df = ckpt.cfg.d_fast;
    let dff = ckpt.cfg.d_ffn();
    let dm = ckpt.cfg.d_med;
    let ds = ckpt.cfg.d_slow;
    let dd = ckpt.cfg.d_deep;
    let bt = checked_frame_len(token_meta, batch_size, seq_len)?;
    validate_fast_metadata(token_meta, seq_len, true)?;
    if tgt_sal_meta.len() != bt || tgt_sal_meta.iter().any(|t| !(0..=511).contains(t)) {
        return Err(GpuError::InvalidLayout("invalid training target frame".into()));
    }
    // Even an inactive band must not turn a torn checkpoint into a valid one.
    // This is transport validation, not a synthetic optimizer event.
    for (slab, plane) in [
        (&ckpt.cas_fast_to_med, &mom.fast_to_med),
        (&ckpt.cas_med_to_fast, &mom.med_to_fast),
        (&ckpt.cas_med_to_slow, &mom.med_to_slow),
        (&ckpt.cas_slow_to_med, &mom.slow_to_med),
        (&ckpt.cas_slow_to_deep, &mom.slow_to_deep),
        (&ckpt.cas_deep_to_slow, &mom.deep_to_slow),
    ] {
        validate_cascade_planes(slab, plane)?;
    }

    let sc_df = mup_hidden_fwd_scale_q12(df);
    let sc_dm = mup_hidden_fwd_scale_q12(dm);
    let sc_ds = mup_hidden_fwd_scale_q12(ds);
    let sc_dd = mup_hidden_fwd_scale_q12(dd);

    let forward = run_compiled_forward_4clock(backend, ckpt, token_meta, batch_size, seq_len, false, None)?;
    let HeadMixCredit {
        d_mix: d_x_mix, mean_ce_q12, g_byte_head, g_ffn_down, g_ffn_gate, g_ffn_up,
        d_logits: d_logit_all, d_ro: d_ro_all, d_switch: dg_du,
    } = head_mix_credit(backend, ckpt, &forward, tgt_sal_meta, bt, true)?;
    let Forward4 { u_conv, drive, unconditioned_drive, med, slow, deep, .. } = forward;

    // The fast drive and its explicit skip both see the preprojection
    // components. Keep their straight-through cotangent separate from the
    // second path through the unconditioned fast ascent. DeltaNet's reverse
    // recurrence is not implemented by this slice.
    let w_fi = i16_to_i32(&ckpt.cas_fast_in.u0);
    let (d_proj_all, d_fast_shared) = conditioned_fast_residual_pullback(
        backend, &d_x_mix, token_meta, &ckpt.a_fast_q15, &w_fi,
        batch_size, seq_len, df, sc_df,
    )?;

    // Reverse feedback in fast-to-deep order. Each conditioned state also
    // feeds its own earlier normalized state through the local residual.
    let gm = med.return_feedback(backend, &d_fast_shared, &ckpt.cas_med_to_fast, df, dm, sc_dm, 2, 13)?;
    let gs = slow.return_feedback(backend, &gm.shared, &ckpt.cas_slow_to_med, dm, ds, sc_ds, 0, 12)?;
    let gd = deep.return_feedback(backend, &gs.shared, &ckpt.cas_deep_to_slow, ds, dd, sc_dd, 0, 11)?;

    // Reverse ascent in deep-to-fast order, reusing the emitted pool
    // transpose on the exact forward tape. Do not use conditioned states
    // for the ascent's RMS tangent or bypass earlier states at a scan.
    let gd_in = deep.return_ascent(backend, &gd.shared, &[], &ckpt.cas_slow_to_deep,
        &ckpt.a_deep_q15, ds, dd, sc_ds, 11)?;
    let gs_in = slow.return_ascent(backend, &gs.shared, &gd_in.lower, &ckpt.cas_med_to_slow,
        &ckpt.a_slow_q15, dm, ds, sc_dm, 12)?;
    let gm_in = med.return_ascent(backend, &gm.shared, &gs_in.lower, &ckpt.cas_fast_to_med,
        &ckpt.a_med_q15, df, dm, sc_df, 13)?;

    let (g_fast_in, d_local) = if let Some(local) = unconditioned_drive {
        let (d_fast0, _) = backend.s4_fast_episode_bwd(
            &gm_in.lower, token_meta, &ckpt.a_fast_q15, batch_size, seq_len, df,
        )?;
        let d_via_ascend = backend.dense_bwd_in(&w_fi, &d_fast0, bt, df, df, 10, sc_df, 16384)?;
        let d_local = backend.vec_add_clamp(&d_fast_shared, &d_via_ascend, 0, 16384)?;
        // The two projections share weights. Accumulate both uses in one
        // checked widened outer reduction before its shift/clamp; applying
        // two rounded updates would change the objective and optimizer time.
        (shared_fast_outer(backend, d_proj_all, drive, &d_fast0, &local, bt, df)?, d_local)
    } else {
        (backend.dense_outer_grad(&d_proj_all, &drive, bt, df, df, 14, 524_287)?, d_fast_shared)
    };
    let g_conv_proj = backend.dense_outer_grad(&d_local, &u_conv, bt, df, FAST_CONV_IN_DIM, 14, 524_287)?;
    let d_u_conv = backend.dense_bwd_in(&i16_to_i32(&ckpt.cas_conv_proj.u0), &d_local, bt, df, FAST_CONV_IN_DIM, 10, 4096, 16384)?;

    // Exact Integer muP + Lyapunov Interior Contraction + 4-Tier BennaFusiCascade4 updates!
    let lr_ro = base_lr_q12.clamp(64, 4096);
    let lr_hid = base_lr_q12.clamp(64, 4096);
    let lr_clk = (base_lr_q12 / 2).clamp(32, 2048);
    let lr_emb = base_lr_q12.clamp(64, 4096);
    let lr_bias = base_lr_q12.clamp(64, 4096);

    let r_bh = mup_readout_radius(1024, df);
    let r_df = mup_hidden_radius(1024, df);
    let r_dff = mup_hidden_radius(1024, dff);
    let r_dm = mup_hidden_radius(1024, dm);
    let r_ds = mup_hidden_radius(1024, ds);
    let r_gate_s = mup_hidden_radius(256, ds);
    let r_gate_d = mup_hidden_radius(256, dd);

    let mut diffs = WrelaTrunkSyncDiffs::default();
    diffs.byte_head = backend.mup_benna_fusi_momentum(&mut ckpt.cas_byte_head, &mut mom.byte_head, &g_byte_head, lr_ro, bt, df, 8, 2, r_bh, mean_ce_q12, true)?;
    diffs.ffn_down = backend.mup_benna_fusi_momentum(&mut ckpt.cas_ffn_down, &mut mom.ffn_down, &g_ffn_down, lr_hid, bt, dff, 8, 2, r_dff, mean_ce_q12, true)?;
    diffs.ffn_gate = backend.mup_benna_fusi_momentum(&mut ckpt.cas_ffn_gate, &mut mom.ffn_gate, &g_ffn_gate, lr_hid, bt, df, 8, 2, r_df, mean_ce_q12, true)?;
    diffs.ffn_up = backend.mup_benna_fusi_momentum(&mut ckpt.cas_ffn_up, &mut mom.ffn_up, &g_ffn_up, lr_hid, bt, df, 8, 2, r_df, mean_ce_q12, true)?;
    diffs.conv_proj = backend.mup_benna_fusi_momentum(&mut ckpt.cas_conv_proj, &mut mom.conv_proj, &g_conv_proj, lr_hid, bt, FAST_CONV_IN_DIM, 8, 2, 1024, mean_ce_q12, true)?;
    diffs.fast_in = backend.mup_benna_fusi_momentum(&mut ckpt.cas_fast_in, &mut mom.fast_in, &g_fast_in, lr_hid, bt, df, 8, 2, r_df, mean_ce_q12, true)?;

    // No optimizer time, decay or momentum advance for a nonexistent band.
    // Padded storage is not a sample in the update normalization.
    // Existing weight decay is event-based: even the final completion of
    // an episode can decay a matrix without a later broadcast consumer.
    if med.tape.active != 0 {
        diffs.fast_to_med = backend.mup_benna_fusi_momentum(&mut ckpt.cas_fast_to_med, &mut mom.fast_to_med, &gm_in.up, lr_clk, med.tape.active, df, 8, 2, r_df, mean_ce_q12, true)?;
        diffs.med_to_fast = backend.mup_benna_fusi_momentum(&mut ckpt.cas_med_to_fast, &mut mom.med_to_fast, &gm.down, lr_clk, med.tape.active, dm, 8, 2, r_dm, mean_ce_q12, true)?;
    }
    if slow.tape.active != 0 {
        diffs.med_to_slow = backend.mup_benna_fusi_momentum(&mut ckpt.cas_med_to_slow, &mut mom.med_to_slow, &gs_in.up, lr_clk, slow.tape.active, dm, 8, 2, r_dm, mean_ce_q12, true)?;
        diffs.slow_to_med = backend.mup_benna_fusi_momentum(&mut ckpt.cas_slow_to_med, &mut mom.slow_to_med, &gs.down, lr_clk, slow.tape.active, ds, 7, 1, r_gate_s, mean_ce_q12, true)?;
    }
    if deep.tape.active != 0 {
        diffs.slow_to_deep = backend.mup_benna_fusi_momentum(&mut ckpt.cas_slow_to_deep, &mut mom.slow_to_deep, &gd_in.up, lr_clk, deep.tape.active, ds, 8, 2, r_ds, mean_ce_q12, true)?;
        diffs.deep_to_slow = backend.mup_benna_fusi_momentum(&mut ckpt.cas_deep_to_slow, &mut mom.deep_to_slow, &gd.down, lr_clk, deep.tape.active, dd, 7, 1, r_gate_d, mean_ce_q12, true)?;
    }

    let n_ff = bt * dff;
    let (d_g_pre, d_v_pre) = dg_du.split_at(n_ff);
    diffs.b_byte_head = backend.bias_lyapunov_update(&mut ckpt.b_byte_head, &d_logit_all, bt, 6, lr_bias, 10, 12, 4096)?;
    let _ = backend.bias_lyapunov_update(&mut ckpt.b_ffn_down, &d_ro_all, bt, 2, lr_bias, 8, 2, 512)?;
    let _ = backend.bias_lyapunov_update(&mut ckpt.b_ffn_gate, d_g_pre, bt, 2, lr_bias, 8, 2, 512)?;
    let _ = backend.bias_lyapunov_update(&mut ckpt.b_ffn_up, d_v_pre, bt, 2, lr_bias, 8, 2, 512)?;
    diffs.byte_embed = backend.embed_scatter_update(&mut ckpt.byte_embed, &d_local, token_meta, bt, df, lr_emb, 9, 4, 2048)?;
    diffs.conv_embed = backend.conv8_scatter_update(&mut ckpt.conv_embed, &d_u_conv, token_meta, batch_size, seq_len, lr_emb, 9, 4, 2048)?;

    Ok(WrelaTrunkStepReceipt {
        mean_ce_q12,
        bytes_trained: bt,
        elapsed_us: t0.elapsed().as_micros() as u64,
        diffs,
    })
}

/// Read-only evaluation using the same checked forward and softmax CE kernels.
/// Sequences longer than the selected window are evaluated as independent
/// rows, not as one continuous recurrent history.
pub fn eval_compiled_mup_bytes(
    backend: &mut WrelaComputeBackend,
    ckpt: &Wmind04Checkpoint,
    bytes: &[u8],
    window_len: usize,
    ablate_slow_deep: bool,
) -> Result<WrelaEvalReceipt, GpuError> {
    if bytes.len() < 2 {
        return Ok(WrelaEvalReceipt {
            mean_bpb_q12: 32_768,
            top1_hits: 0,
            total_tokens: 0,
            last_logits: vec![0; BYTE_VOCAB],
        });
    }
    let step_len = bytes.len() - 1;
    let t_len = window_len.clamp(8, 256).min(step_len).max(1);
    let n_windows = step_len.div_ceil(t_len);
    let mut token_meta = vec![0i32; n_windows * t_len];
    let mut tgt_meta = vec![0i32; n_windows * t_len];
    let mut valid_mask = vec![false; n_windows * t_len];
    for w in 0..n_windows {
        let base = w * t_len;
        for t in 0..t_len {
            let src = base + t;
            let pos = w * t_len + t;
            if src < step_len {
                let rst = if t == 0 && w == 0 { 256 } else { 0 };
                token_meta[pos] = (bytes[src] as i32) | rst;
                tgt_meta[pos] = bytes[src + 1] as i32;
                valid_mask[pos] = true;
            } else {
                token_meta[pos] = 0x300; // clear-only storage, never a sample
                tgt_meta[pos] = 0;
            }
        }
    }
    let Forward4 { logits, .. } = run_compiled_forward_4clock(
        backend,
        ckpt,
        &token_meta,
        n_windows,
        t_len,
        ablate_slow_deep,
        None,
    )?;
    let (_, ce_per_pos) = backend.softmax_ce_salient(&logits, &tgt_meta, n_windows * t_len)?;
    let mut ce_sum = 0i64;
    let mut top1_hits = 0usize;
    let mut total_tokens = 0usize;
    let mut last_pos = 0usize;
    for pos in 0..(n_windows * t_len) {
        if !valid_mask[pos] {
            continue;
        }
        ce_sum += ce_per_pos[pos] as i64;
        let row = &logits[pos * BYTE_VOCAB..(pos + 1) * BYTE_VOCAB];
        let mut best_b = 0usize;
        let mut best_z = i32::MIN;
        for (b, &z) in row.iter().enumerate() {
            if z > best_z {
                best_z = z;
                best_b = b;
            }
        }
        if best_b == (tgt_meta[pos] as usize & 0xFF) {
            top1_hits += 1;
        }
        total_tokens += 1;
        last_pos = pos;
    }
    Ok(WrelaEvalReceipt {
        mean_bpb_q12: (ce_sum / total_tokens.max(1) as i64) as i32,
        top1_hits,
        total_tokens,
        last_logits: logits[last_pos * BYTE_VOCAB..(last_pos + 1) * BYTE_VOCAB].to_vec(),
    })
}

/// Generate a display candidate from compiled byte logits, integer Boltzmann
/// weights and the model's own cross-entropy score. This is not listener role-swap.
pub fn generate_compiled_boltzmann_reply(
    backend: &mut WrelaComputeBackend,
    ckpt: &Wmind04Checkpoint,
    prompt: &str,
    max_bytes: usize,
    num_drafts: usize,
    seed: u64,
) -> Result<String, GpuError> {
    generate_compiled_boltzmann_reply_bytes(backend, ckpt, prompt.as_bytes(), max_bytes, num_drafts, seed)
}

/// Same decoder on exact sensor bytes. Never inserts replacement characters
/// into the model's context if a physical channel drops part of a UTF-8 sequence.
pub fn generate_compiled_boltzmann_reply_bytes(
    backend: &mut WrelaComputeBackend,
    ckpt: &Wmind04Checkpoint,
    prompt: &[u8],
    max_bytes: usize,
    num_drafts: usize,
    seed: u64,
) -> Result<String, GpuError> {
    generate_compiled_boltzmann_reply_observed(backend, ckpt, prompt, max_bytes, num_drafts, seed)
        .map(|receipt| receipt.display_candidate)
}

/// Local host observations, not a certificate of language or an API-visible
/// export of private draft contents. Only the existing winner is returned.
#[derive(Default)]
pub struct CompiledReplyObservation {
    pub display_candidate: String,
    pub evaluated_drafts: usize,
    pub displayable_drafts: usize,
    pub stopped_drafts: usize,
}

/// Same decode as the string API, with counts from the executed host loop.
pub fn generate_compiled_boltzmann_reply_observed(
    backend: &mut WrelaComputeBackend,
    ckpt: &Wmind04Checkpoint,
    prompt: &[u8],
    max_bytes: usize,
    num_drafts: usize,
    seed: u64,
) -> Result<CompiledReplyObservation, GpuError> {
    generate_reply_with_readout(
        backend, ckpt, prompt, max_bytes, num_drafts, seed, true, choose_compiled_reply_byte, |_, _| {},
    ).map(|(observation, _)| observation)
}

/// The bounded whole-origin variant is for the live caller that already
/// owns checked per-resident speech receipts. No private raw draft is exposed.
pub fn generate_compiled_paid_reply_observed(
    backend: &mut WrelaComputeBackend,
    ckpt: &Wmind04Checkpoint,
    heard: &[u8],
    max_bytes: usize,
    num_drafts: usize,
    seed: u64,
) -> Result<CompiledReplyObservation, GpuError> {
    let budget = PaidReplyFrameBudget::admit(backend, heard.len(), max_bytes, num_drafts)?;
    generate_reply_with_context(
        backend, ckpt, heard, max_bytes, num_drafts, seed, true,
        ReplyFrameContext::Paid(budget), choose_compiled_reply_byte, |_, _| {},
    ).map(|(observation, _)| observation)
}

/// Admit the bounded live profile before a dialogue session can accept
/// a physical speech transaction. Generic ParAD runners keep their old ABI.
pub fn verify_compiled_paid_reply_profile(
    backend: &mut WrelaComputeBackend,
) -> Result<(), GpuError> {
    PaidReplyFrameBudget::admit(backend, 128, 24, 4).map(|_| ())
}

struct PaidReplyFrameBudget {
    origin_width: usize,
    peak_width: usize,
    draw_limit: usize,
    draft_count: usize,
    draw_frames: usize,
    ranked_drafts: usize,
    decode_remaining: usize,
    rank_remaining: usize,
}

fn invalid_paid_frame() -> GpuError {
    GpuError::InvalidLayout("unadmitted or exhausted paid reply frame".into())
}

impl PaidReplyFrameBudget {
    fn admit(
        backend: &mut WrelaComputeBackend,
        heard: usize, max_bytes: usize, num_drafts: usize,
    ) -> Result<Self, GpuError> {
        let narrow = |n| i32::try_from(n).map_err(|_| invalid_paid_frame());
        let requested = [narrow(heard)?, narrow(max_bytes)?, narrow(num_drafts)?];
        let (out, _) = backend.dispatch(
            "paid_reply_frame_plan_main", "parad_paid_reply_frame_plan",
            &[0; 12], &requested, &[0], None, None, 8, 0, 1, 1,
        )?;
        let [1, origin @ 3..=130, peak @ 8..=154, decode, rank, p @ 1..=128,
            c @ 1..=24, b @ 1..=4] = out.as_slice()
        else {
            return Err(invalid_paid_frame());
        };
        let origin_width = *origin as usize;
        let peak_width = *peak as usize;
        let draw_limit = *c as usize;
        let draft_count = *b as usize;
        let rank_width = origin_width + draw_limit;
        // Cross-check the wire shape and rectangular capacity, not the
        // checked source's per-round pricing formula.
        if [*p, *c, *b] != requested
            || origin_width != heard + 2
            || peak_width != rank_width.max(8)
            || !(1..=draft_count * draw_limit * peak_width).contains(&(*decode as usize))
            || !(1..=draft_count * rank_width).contains(&(*rank as usize))
        {
            return Err(invalid_paid_frame());
        }
        Ok(Self {
            origin_width,
            peak_width,
            draw_limit,
            draft_count,
            draw_frames: 0,
            ranked_drafts: 0,
            decode_remaining: *decode as usize,
            rank_remaining: *rank as usize,
        })
    }
}

enum ReplyFrameContext {
    LegacyTail,
    Paid(PaidReplyFrameBudget),
}

impl ReplyFrameContext {
    // Host boundary enforcement, not a user-facing compute tariff.
    fn draft_frame(&mut self, seqs: &[Vec<u8>]) -> Result<(Vec<i32>, Vec<usize>, usize), GpuError> {
        let largest = seqs.iter().map(Vec::len).max().ok_or_else(invalid_paid_frame)?;
        let width = match self {
            Self::LegacyTail => largest.min(128).max(8),
            Self::Paid(budget) => {
                let width = largest.max(8);
                let origin = budget.origin_width;
                if seqs.len() != budget.draft_count
                    || budget.draw_frames >= budget.draw_limit
                    || budget.ranked_drafts != 0
                    || width > budget.peak_width
                    || seqs.iter().any(|s|
                        !(origin..=origin + budget.draw_frames).contains(&s.len())
                            || s.first() != Some(&0x02) || s.get(origin - 1) != Some(&0x1f))
                {
                    return Err(invalid_paid_frame());
                }
                budget.decode_remaining = budget.decode_remaining
                    .checked_sub(budget.draft_count * width)
                    .ok_or_else(invalid_paid_frame)?;
                budget.draw_frames += 1;
                width
            }
        };
        let mut meta = vec![0x300; seqs.len() * width];
        let mut rows = vec![0; seqs.len()];
        for (d, s) in seqs.iter().enumerate() {
            let start = match self {
                Self::LegacyTail => s.len().saturating_sub(width),
                Self::Paid(_) => 0, // keep the original reset and every heard pulse
            };
            let row = &s[start..];
            for (i, &word) in row.iter().enumerate() {
                meta[d * width + i] = i32::from(word) | if i == 0 { 256 } else { 0 };
            }
            rows[d] = d * width + row.len() - 1;
        }
        Ok((meta, rows, width))
    }

    fn score_window(&mut self, inputs: usize) -> Result<usize, GpuError> {
        match self {
            Self::LegacyTail => Ok(128),
            Self::Paid(budget) => {
                if budget.draw_frames == 0 || budget.ranked_drafts >= budget.draft_count
                    || !(budget.origin_width..=budget.origin_width + budget.draw_frames).contains(&inputs)
                {
                    return Err(invalid_paid_frame());
                }
                budget.rank_remaining = budget.rank_remaining
                    .checked_sub(inputs).ok_or_else(invalid_paid_frame)?;
                budget.ranked_drafts += 1;
                Ok(inputs) // one same-origin input window, no disjoint scoring tiles
            }
        }
    }
}

// Preserve the live sampler's exact historical word map. It deliberately
// does not introduce another mixing stage into already-seeded trajectories.
fn choose_compiled_reply_byte(
    backend: &mut WrelaComputeBackend,
    draft: usize,
    logits: &[i32; 8],
    stream: &mut u64,
) -> Result<usize, GpuError> {
    if draft == 0 {
        return Ok(0);
    }
    *stream = stream.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let placed = (*stream ^ (*stream >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let word = placed ^ (placed >> 31);
    backend.boltzmann_draw8(logits, 4096 + (draft as i32) * 1024, word)
}

#[allow(clippy::too_many_arguments)]
fn generate_reply_with_readout(
    backend: &mut WrelaComputeBackend,
    ckpt: &Wmind04Checkpoint,
    prompt: &[u8],
    max_bytes: usize,
    num_drafts: usize,
    seed: u64,
    selected_rows: bool,
    choose: impl FnMut(&mut WrelaComputeBackend, usize, &[i32; 8], &mut u64) -> Result<usize, GpuError>,
    observe_draw: impl FnMut(usize, u8),
) -> Result<(CompiledReplyObservation, Option<usize>), GpuError> {
    generate_reply_with_context(
        backend, ckpt, prompt, max_bytes, num_drafts, seed, selected_rows,
        ReplyFrameContext::LegacyTail, choose, observe_draw,
    )
}

#[allow(clippy::too_many_arguments)]
fn generate_reply_with_context(
    backend: &mut WrelaComputeBackend,
    ckpt: &Wmind04Checkpoint,
    prompt: &[u8],
    max_bytes: usize,
    num_drafts: usize,
    seed: u64,
    selected_rows: bool,
    mut context: ReplyFrameContext,
    mut choose: impl FnMut(&mut WrelaComputeBackend, usize, &[i32; 8], &mut u64) -> Result<usize, GpuError>,
    mut observe_draw: impl FnMut(usize, u8),
) -> Result<(CompiledReplyObservation, Option<usize>), GpuError> {
    let mut observed = CompiledReplyObservation::default();
    let mut scores = [0i32; 8];
    let mut visible = 0u8;
    let mut display = Vec::new();
    let drafts = num_drafts.clamp(1, 8);
    let base_prefix: Vec<u8> = {
        let mut v = vec![0x02u8];
        v.extend_from_slice(prompt);
        v.push(0x1Fu8);
        v
    };
    if let ReplyFrameContext::Paid(budget) = &context {
        if budget.origin_width != base_prefix.len() {
            return Err(invalid_paid_frame());
        }
    }
    let mut seqs: Vec<Vec<u8>> = (0..drafts).map(|_| base_prefix.clone()).collect();
    let mut gens: Vec<Vec<u8>> = (0..drafts).map(|_| Vec::with_capacity(max_bytes)).collect();
    let mut done: Vec<bool> = vec![false; drafts];
    let mut rngs: Vec<u64> = (0..drafts)
        .map(|d| seed ^ ((d as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ 0xB017_2A44)
        .collect();
    for _step in 0..max_bytes {
        if done.iter().all(|&f| f) {
            break;
        }
        let (meta, last_idx, t_len) = context.draft_frame(&seqs)?;
        let Forward4 { logits, .. } =
            run_compiled_forward_4clock(
                backend, ckpt, &meta, drafts, t_len, false,
                selected_rows.then_some(last_idx.as_slice()),
            )?;
        for d in 0..drafts {
            if done[d] {
                continue;
            }
            let row_start = (if selected_rows { d } else { last_idx[d] }) * BYTE_VOCAB;
            let last = &logits[row_start..row_start + BYTE_VOCAB];
            let mut cands: Vec<(usize, i32)> = last.iter().copied().enumerate().collect();
            cands.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let top_z = std::array::from_fn(|i| cands[i].1);
            let pick = choose(backend, d, &top_z, &mut rngs[d])?;
            let next_b = cands[pick].0 as u8;
            observe_draw(d, next_b);
            if next_b == 0x03 || next_b == b'\n' {
                done[d] = true;
                continue;
            }
            seqs[d].push(next_b);
            gens[d].push(next_b);
        }
    }
    // Score by this same model's CE, not by an independent listener.
    observed.stopped_drafts = done.iter().filter(|&&stopped| stopped).count();
    for d in 0..drafts {
        let mut full = seqs[d].clone();
        full.push(0x03);
        let window = context.score_window(full.len() - 1)?;
        let ev = eval_compiled_mup_bytes(backend, ckpt, &full, window, false)?;
        observed.evaluated_drafts += 1;
        let text: String = gens[d]
            .iter()
            .filter(|&&b| (0x20..=0x7E).contains(&b))
            .map(|&b| b as char)
            .collect();
        let trimmed = text.trim().to_string();
        observed.displayable_drafts += usize::from(!trimmed.is_empty());
        scores[d] = ev.mean_bpb_q12;
        visible |= u8::from(!trimmed.is_empty()) << d;
        display.push(trimmed);
    }
    let winner = backend.draft_rank8(&scores, visible)?;
    if let Some(slot) = winner {
        observed.display_candidate = std::mem::take(&mut display[slot]);
    }
    Ok((observed, winner))
}

#[cfg(test)]
mod fast_residual_tests {
    use super::*;

    #[test]
    #[ignore = "requires a fresh emitted ParAD Wasm artifact"]
    fn checked_fast_residual_uses_dense_transpose_and_episode_reset() {
        let path = std::env::var_os("WRELA_PARAD_TEST_WASM").unwrap();
        let wasm = std::fs::read(path).unwrap();
        let mut backend = WrelaComputeBackend::Wasm(ParADWasmRunner::new(&wasm).unwrap());
        // Non-symmetric weight catches W vs W^T, and an erased column catches
        // the old identity shortcut even with an index-preserving dispatcher.
        let w = [0, 1024, 0, 0];
        // Multiples of 16 leave the four half-decay ticks on exact lattice points.
        let x = [512, -416, -128, 96, 320, -256, 80, 192];
        let d = [320, -64, -128, 128, 256, 192, -192, 64];
        let dot = |x: &[i32], y: &[i32]| x.iter().zip(y).map(|(&a, &b)| i64::from(a) * i64::from(b)).sum::<i64>();
        for a in [[0, 0], [16384, 16384]] {
            for meta in [[256, 0, 0, 0], [256, 0, 256, 0]] {
                let p = backend.dense_fwd(&w, &x, None, 4, 2, 2, 10, 4096, 16384).unwrap();
                let s4 = backend.s4_fast_episode_fwd(&p, &meta, &a, 1, 4, 2).unwrap();
                let z = backend.vec_add_clamp(&x, &s4, 0, 16384).unwrap();
                let (_, active) = conditioned_fast_residual_pullback(
                    &mut backend, &d, &meta, &a, &w, 1, 4, 2, 4096,
                ).unwrap();
                let (_, old_identity) = backend.s4_fast_episode_bwd(&d, &meta, &a, 1, 4, 2).unwrap();
                assert_eq!(dot(&z, &d), dot(&x, &active), "exact rail-free pairing at a={a:?} meta={meta:?}");
                assert_ne!(dot(&z, &d), dot(&x, &old_identity), "old identity must fail the measured pairing");
                assert_ne!(dot(&z, &d), dot(&x, &d), "old direct-only path must fail the measured pairing");
                let (_, disabled) = conditioned_fast_residual_pullback(
                    &mut backend, &d, &meta, &a, &[0; 4], 1, 4, 2, 4096,
                ).unwrap();
                assert_eq!(&disabled, &d, "zero weights block the transformed input edge only");
            }
        }
    }
}

#[cfg(test)]
mod readout_projection_tests {
    use super::*;
    use wrela_host::wmind04_io::{init_wmind04_tabula_rasa, Wmind04Config};

    #[test]
    fn projection_preserves_exact_order_and_rejects_invalid_rows() {
        let frame = [1, 2, 3, 4, 5, 6];
        assert_eq!(&*select_readout_rows(&frame, 2, Some(&[2, 0, 2])).unwrap(), &[5, 6, 1, 2, 5, 6]);
        assert!(matches!(select_readout_rows(&frame, 2, None).unwrap(), Cow::Borrowed(_)));
        assert!(select_readout_rows(&frame, 0, Some(&[0])).is_err());
        assert!(select_readout_rows(&frame, 4, Some(&[0])).is_err());
        assert!(select_readout_rows(&frame, 2, Some(&[])).is_err());
        assert!(select_readout_rows(&frame, 2, Some(&[3])).is_err());
    }

    // The dialogue bundle's linked ParAD cartridge, requested from its
    // checked oracle via Inspect/parad:wasm:Agent:loss_probe:4. No built-in
    // fallback binary: the explicit tests must exercise the intended artifact.
    // The pre-migration draw is a deliberately independent test oracle.
    // Do not share its entropy mixer with the compiled dispatch adapter:
    // the comparison must catch an accidental change to seeded words.
    fn choose_legacy_reply_byte(
        backend: &mut WrelaComputeBackend,
        draft: usize,
        logits: &[i32; 8],
        stream: &mut u64,
    ) -> Result<usize, GpuError> {
        let temperature = if draft == 0 { 8192 } else { 4096 + (draft as i32) * 1024 };
        let (weights, sum_w) = backend.boltzmann_cdf_weights(logits, temperature)?;
        *stream = stream.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *stream;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z ^= z >> 31;
        if draft == 0 {
            return Ok(0);
        }
        let target = (z % sum_w.max(1) as u64) as i32;
        let mut sum = 0;
        for (i, w) in weights.into_iter().enumerate() {
            sum += w;
            if sum > target {
                return Ok(i);
            }
        }
        Ok(0)
    }

    fn artifact() -> Vec<u8> {
        let path = std::env::var_os("WRELA_PARAD_TEST_WASM")
            .expect("set WRELA_PARAD_TEST_WASM to a fresh parad:wasm:Agent:loss_probe:4 oracle export");
        std::fs::read(path).unwrap()
    }

    fn runner(wasm: &[u8]) -> WrelaComputeBackend {
        WrelaComputeBackend::Wasm(ParADWasmRunner::new(wasm).unwrap())
    }

    fn materialize(t: usize) -> (Vec<i32>, Vec<usize>) {
        let mut meta = vec![0x300; 4 * t];
        let mut rows = Vec::new();
        for (d, missing) in [0, 1, 3, 5].into_iter().enumerate() {
            let len = t - missing;
            for i in 0..len {
                let b = ((d * 31 + i * 71) & 255) as i32;
                meta[d * t + i] = b | if i == 0 || i == 57 { 256 } else { 0 };
            }
            rows.push(d * t + len - 1);
        }
        (meta, rows)
    }

    #[test]
    #[ignore = "requires a freshly compiled ParAD Wasm artifact"]
    fn compiled_readout_has_exact_history_logits_draws_and_display() {
        let wasm = artifact();
        let mut ckpt = init_wmind04_tabula_rasa(0, "Readout projection", Wmind04Config::scale_default(0x781, 1024));
        // Tabula rasa intentionally starts with an all-zero readout and
        // could mask a row swap. Give the *test only* an identity-like
        // readout that exposes every normalized hidden coordinate in both
        // signs. This never modifies the live initialization or trainer.
        let width = ckpt.cfg.d_fast;
        for (v, row) in ckpt.cas_byte_head.u0.chunks_exact_mut(width).enumerate() {
            row[v % width] = if v < width { 1024 } else { -1024 };
        }
        let mut warm = runner(&wasm);
        for t in [8, 17, 64, 128, 8] {
            let (meta, rows) = materialize(t);
            let mut cold = runner(&wasm);
            let all = run_compiled_forward_4clock(&mut cold, &ckpt, &meta, 4, t, false, None).unwrap();
            let selected = run_compiled_forward_4clock(&mut warm, &ckpt, &meta, 4, t, false, Some(&rows)).unwrap();
            assert_eq!(all.x_mix, selected.x_mix, "recurrent x_mix at t={t}");
            assert_eq!(all.x_mix_inv_rms, selected.x_mix_inv_rms, "normalization at t={t}");
            assert_eq!(selected.logits.len(), 4 * BYTE_VOCAB);
            let expected: Vec<_> = rows.iter().flat_map(|r| {
                all.logits[r * BYTE_VOCAB..(r + 1) * BYTE_VOCAB].iter().copied()
            }).collect();
            assert_eq!(selected.logits, expected, "every logit of each selected row at t={t}");
            if t == 128 {
                assert_ne!(expected[..BYTE_VOCAB], expected[BYTE_VOCAB..2 * BYTE_VOCAB],
                    "projection control must distinguish two draft rows");
            }
        }

        let assert_pair = |ck: &Wmind04Checkpoint, prompt: &[u8], seed: u64| {
            type Selector = fn(&mut WrelaComputeBackend, usize, &[i32; 8], &mut u64) -> Result<usize, GpuError>;
            let mut trace = |selected: bool, selector: Selector| {
                let mut candidates = Vec::new();
                let (report, winner) = generate_reply_with_readout(
                    &mut warm, ck, prompt, 4, 4, seed, selected, selector,
                    |draft, picked| candidates.push((draft, picked)),
                ).unwrap();
                (report.display_candidate, report.evaluated_drafts, report.displayable_drafts,
                    report.stopped_drafts, winner, candidates)
            };
            let legacy = trace(false, choose_legacy_reply_byte);
            assert_eq!(trace(true, choose_legacy_reply_byte), legacy, "readout-only change");
            assert_eq!(trace(false, choose_compiled_reply_byte), legacy, "draw-only change");
            assert_eq!(trace(true, choose_compiled_reply_byte), legacy, "joint change");
            legacy
        };
        let mut assert_pair = assert_pair;
        for (seed, prompt) in [(0x7cb, vec![0xe2, 0x82]), (0x169, (0..=134).collect())] {
            let _ = assert_pair(&ckpt, &prompt, seed);
        }
        // Force a stop in the test witness without requiring a cold model to
        // speak. Record candidates even when they terminate before display.
        ckpt.b_byte_head[3] = 32767;
        let stop = assert_pair(&ckpt, b"stop control", 3);
        assert!(stop.3 > 0 && stop.5.iter().any(|&(_, b)| b == 3));

        // Separate test-only trainer run on an explicit synthetic episode;
        // this is a nonzero learned-parameter control, not lived learning.
        let mut trained = init_wmind04_tabula_rasa(0, "Draw training control", Wmind04Config::scale_default(0x781, 1024));
        let mut mom = WrelaTrunkMomenta::zeros_for(&trained);
        let mut trainer = runner(&wasm);
        let bytes = b"abcd bcad xxyz abcd";
        let meta: Vec<_> = bytes[..bytes.len()-1].iter().enumerate()
            .map(|(i, &b)| i32::from(b) | if i == 0 { 256 } else { 0 }).collect();
        let target: Vec<_> = bytes[1..].iter().map(|&b| i32::from(b)).collect();
        for _ in 0..2 {
            run_compiled_mup_sleep_step(&mut trainer, &mut trained, &mut mom, &meta, &target, 1, meta.len(), 1024).unwrap();
        }
        assert!(trained.cas_byte_head.u0.iter().chain(trained.b_byte_head.iter()).any(|&v| v != 0),
            "trained-output parity should not be masked by an all-zero head");
        let a = assert_pair(&trained, b"abcd x", u64::MAX);
        let b = assert_pair(&trained, b"xxyz b", 0x8081_8283_8485_8687);
        assert!(a.4.is_some() || b.4.is_some(), "at least one actual display winner required");
    }

    #[test]
    #[ignore = "release-style paired CPU measurement requires a freshly compiled ParAD Wasm artifact"]
    fn measure_paired_readout_rows_cpu() {
        let wasm = artifact();
        let ckpt = init_wmind04_tabula_rasa(0, "Readout measure", Wmind04Config::scale_default(0x781, 1024));
        let mut cpu = runner(&wasm);
        for t in [8, 64, 128] {
            let (meta, rows) = materialize(t);
            for opt in [None, Some(rows.as_slice())] {
                run_compiled_forward_4clock(&mut cpu, &ckpt, &meta, 4, t, false, opt).unwrap();
            }
            let mut full = Vec::new();
            let mut selected = Vec::new();
            for trial in 0..7 {
                for projected in [trial % 2 == 0, trial % 2 != 0] {
                    let clock = Instant::now();
                    let output = run_compiled_forward_4clock(
                        &mut cpu, &ckpt, &meta, 4, t, false, projected.then_some(rows.as_slice()),
                    ).unwrap();
                    std::hint::black_box(output);
                    let us = clock.elapsed().as_micros();
                    if projected { selected.push(us); } else { full.push(us); }
                }
            }
            full.sort_unstable();
            selected.sort_unstable();
            eprintln!(
                "CPU Wasmtime warmed forward drafts=4 window={t} trials=7 full_median_us={} projected_median_us={} full_us={full:?} projected_us={selected:?}",
                full[3], selected[3],
            );
        }
    }
}

#[cfg(test)]
mod dense_replay_tests {
    use super::*;
    use wrela_host::wmind04_io::{Wmind04Config, init_wmind04_tabula_rasa};

    fn backend(variable: &str) -> WrelaComputeBackend {
        let path = std::env::var_os(variable).unwrap_or_else(|| panic!("set {variable} to the fresh oracle Wasm artifact"));
        WrelaComputeBackend::Wasm(ParADWasmRunner::new(&std::fs::read(path).unwrap()).unwrap())
    }

    fn episode(t: usize, salt: usize) -> (Vec<i32>, Vec<i32>) {
        let mut meta = vec![256; 2 * t];
        let mut target = vec![0; 2 * t];
        for b in 0..2 {
            let len = t - if b == 0 { 0 } else { t.min(5) - 1 };
            for i in 0..len {
                let byte = ((i * 53 + b * 71 + salt * 37) & 255) as i32;
                let reset = if i == 0 || i == 11 || i == 37 { 256 } else { 0 };
                meta[b * t + i] = byte | reset;
                let salience = if (i + b) % 3 == 0 { 256 } else { 0 };
                target[b * t + i] = ((byte + 53) & 255) | salience;
            }
        }
        (meta, target)
    }

    fn planes(m: &WrelaTrunkMomenta) -> [&[i32]; 12] {
        [&m.conv_proj, &m.fast_in, &m.ffn_gate, &m.ffn_up, &m.ffn_down, &m.byte_head,
         &m.fast_to_med, &m.med_to_fast, &m.med_to_slow, &m.slow_to_med, &m.slow_to_deep, &m.deep_to_slow]
    }

    fn count_diffs(d: &WrelaTrunkSyncDiffs) -> [u64; 15] {
        [d.byte_head, d.b_byte_head, d.ffn_down, d.ffn_gate, d.ffn_up, d.conv_proj, d.fast_in,
         d.byte_embed, d.conv_embed, d.fast_to_med, d.med_to_fast, d.med_to_slow, d.slow_to_med,
         d.slow_to_deep, d.deep_to_slow]
    }

    #[test]
    #[ignore = "requires freshly emitted ParAD baseline and candidate Wasm artifacts"]
    fn dense_unroll_preserves_complete_learned_replay() {
        let mut runners = [backend("WRELA_PARAD_BASELINE_WASM"), backend("WRELA_PARAD_TEST_WASM")];
        let mut trained = init_wmind04_tabula_rasa(0, "Dense replay control", Wmind04Config::scale_default(0x781, 1024));
        let mut momentum = WrelaTrunkMomenta::zeros_for(&trained);
        let (meta, target) = episode(31, 7);
        for _ in 0..2 {
            run_compiled_mup_sleep_step(&mut runners[0], &mut trained, &mut momentum, &meta, &target, 2, 31, 1024).unwrap();
        }
        assert!(trained.cas_byte_head.u0.iter().any(|&v| v != 0));
        assert!(planes(&momentum).iter().any(|m| m.iter().any(|&v| v != 0)));

        let mut ckpts = [trained.clone(), trained];
        let mut mom = [momentum.clone(), momentum];
        for (i, t) in [31, 65, 128, 17, 3, 65, 31, 128, 31, 65, 17, 3].into_iter().enumerate() {
            let (meta, target) = episode(t, i);
            let mut results = [None, None];
            for arm in [i & 1, 1 - (i & 1)] {
                let f = run_compiled_forward_4clock(&mut runners[arm], &ckpts[arm], &meta, 2, t, false, None).unwrap();
                let arrays = [
                    f.u_conv, f.drive, f.med.pooled, f.med.state, f.slow.pooled, f.slow.state,
                    f.deep.pooled, f.deep.state, f.x_mix, f.x_mix_inv_rms, f.g_pre, f.v_pre,
                    f.ffn_hid, f.ro_q12, f.ro_inv_rms, f.logits,
                    f.med.tape.words, f.slow.tape.words, f.deep.tape.words,
                ];
                let receipt = run_compiled_mup_sleep_step(&mut runners[arm], &mut ckpts[arm], &mut mom[arm], &meta, &target, 2, t, 1024).unwrap();
                results[arm] = Some((arrays, receipt));
            }
            let [(a, ra), (b, rb)] = results.map(Option::unwrap);
            assert!(a[15].windows(2).any(|w| w[0] != w[1]));
            assert_eq!(a, b, "all forward histories at t={t}");
            assert_eq!(ckpts[0], ckpts[1], "full WMIND at t={t}");
            assert_eq!(planes(&mom[0]), planes(&mom[1]), "all momenta at t={t}");
            assert_eq!((ra.mean_ce_q12, ra.bytes_trained, count_diffs(&ra.diffs)),
                (rb.mean_ce_q12, rb.bytes_trained, count_diffs(&rb.diffs)));
            // Report paired observations only; never gate correctness on noisy timing.
            eprintln!("dense replay b=2 t={t}: baseline={} us, candidate={} us", ra.elapsed_us, rb.elapsed_us);
        }
    }
}

#[cfg(test)]
mod clock_transfer_checks {
    use super::*;

    #[test]
    fn invalid_masks_do_not_become_fast_samples() {
        assert!(checked_frame_len(&[], 0, 1).is_err());
        assert!(checked_frame_len(&[0], usize::MAX, 2).is_err());
        assert!(validate_fast_metadata(&[0, 255, 256, 511], 4, true).is_ok());
        assert!(validate_fast_metadata(&[0, 512, 768, 1, 256, 512], 3, false).is_ok());
        for bad in [512, 768, 513, 1024, -1] {
            assert!(validate_fast_metadata(&[0, bad], 2, true).is_err());
            assert!(validate_fast_metadata(&[0, bad, 256], 3, false).is_err());
        }
    }

    #[test]
    fn rejects_truncated_tape_and_out_of_bounds_addresses() {
        let mut words = vec![-1; 41];
        words[0] = 0;
        words[5..9].fill(512);
        let record = ClockTape::unpack(words.clone(), 1, 4).unwrap();
        assert_eq!((record.active, record.rows()), (0, 0));
        assert!(ClockTape::unpack(words[1..].to_vec(), 1, 4).is_err());
        for (offset, bad) in [(0, -1), (0, 5), (1, 0), (5, 0), (9, 4), (40, -2)] {
            let mut changed = words.clone();
            changed[offset] = bad;
            assert!(ClockTape::unpack(changed, 1, 4).is_err());
        }
    }
}

#[cfg(test)]
mod causal_trajectory_tests {
    use super::*;
    use wrela_host::wmind04_io::load_wmind04_slabs;

    // Keep this test independent of the emitter's proposed replacement. Two
    // complete checkpoint files must be made through the synthetic physical
    // paid-replay controls, not loaded from a private session or tuned by hand.
    fn physically_trained_checkpoint(var: &str) -> Wmind04Checkpoint {
        let path = std::env::var_os(var)
            .unwrap_or_else(|| panic!("set {var} to an independently physically trained development WMIND04"));
        let checkpoint = load_wmind04_slabs(std::path::Path::new(&path)).unwrap();
        assert!(
            checkpoint.cas_byte_head.u0.iter().any(|&w| w != 0)
                || checkpoint.b_byte_head.iter().any(|&w| w != 0),
            "nonzero trained readout required: a cold uniform head can mask a causal regression",
        );
        checkpoint
    }

    struct ObservedRows {
        drive: Vec<i32>,
        recurrent: Vec<i32>,
        norm: Vec<i32>,
        logits: Vec<i32>,
    }

    fn observe(
        backend: &mut WrelaComputeBackend,
        ck: &Wmind04Checkpoint,
        tokens: &[i32],
    ) -> ObservedRows {
        let f = run_compiled_forward_4clock(backend, ck, tokens, 1, tokens.len(), false, None)
            .expect("actual compiled four-clock forward");
        ObservedRows { drive: f.drive, recurrent: f.x_mix, norm: f.x_mix_inv_rms, logits: f.logits }
    }

    fn equal_rows(
        a: &ObservedRows, at: usize, b: &ObservedRows, bt: usize, n: usize, d: usize,
        context: impl std::fmt::Display,
    ) {
        for (layer, cols, av, bv) in [
            ("input drive", d, &a.drive, &b.drive),
            ("recurrent trunk", d, &a.recurrent, &b.recurrent),
            ("norm", 1, &a.norm, &b.norm),
            ("logits", BYTE_VOCAB, &a.logits, &b.logits),
        ] {
            let xs = &av[at * cols .. (at + n) * cols];
            let ys = &bv[bt * cols .. (bt + n) * cols];
            if let Some(i) = xs.iter().zip(ys).position(|(x, y)| x != y) {
                panic!("{context}: {layer} changed at row {}, column {}", i / cols, i % cols);
            }
        }
    }

    // Deterministic byte input, with binary-valued bytes in the payload. No
    // byte value implies a control event: bit 8 alone marks an episode reset.
    fn payload(seed: usize, n: usize) -> Vec<i32> {
        (0..n).map(|i| {
            let bytes = [b'a', b'b', b'c', b'd', b'm', b'n', b'o', b'p', 0, 2, 3, 255];
            i32::from(bytes[(seed + (i * i + 5 * i + 13) % 17) % bytes.len()])
        }).collect()
    }

    fn frame(raw: &[i32]) -> Vec<i32> {
        std::iter::once(0x102).chain(raw.iter().copied()).collect()
    }

    // WRELA_PARAD_TEST_WASM must be the normal emitted production export.
    // Reproduce the nonprivate fixtures with the optional
    // WRELA_PAID_REPLAY_EXPORT_DIR output of northlight_paid_replay's
    // northlight_paid_opposite_mapping_control. That writes parad.wasm,
    // natural.wmind and shifted.wmind from actual paid /api/talk and /api/sleep.
    pub(super) fn fixtures() -> (Vec<u8>, [Wmind04Checkpoint; 2]) {
        let wasm = std::fs::read(std::env::var_os("WRELA_PARAD_TEST_WASM").unwrap()).unwrap();
        let minds = [
            physically_trained_checkpoint("WRELA_PARAD_TRAJECTORY_WMIND_A"),
            physically_trained_checkpoint("WRELA_PARAD_TRAJECTORY_WMIND_B"),
        ];
        assert!(minds[0] != minds[1], "the two physically replayed controls must differ");
        (wasm, minds)
    }

    // The opt-in is for artifact availability, not an expected failure.
    #[test]
    #[ignore = "requires fresh production ParAD Wasm and two physically replayed synthetic checkpoints"]
    fn compiled_history_preserves_prefix_across_future_allocations() {
        let (wasm, minds) = fixtures();
        for (arm, ck) in minds.iter().enumerate() {
            let mut cpu = WrelaComputeBackend::Wasm(ParADWasmRunner::new(&wasm).unwrap());
            let dim = ck.cfg.d_fast;
            let mut changed_suffix_after_future_edit = false;
            for n in [11, 4, 5, 15, 16, 17, 23, 31, 63, 64, 65] {
                let committed = frame(&payload(arm, n - 1));
                let short = observe(&mut cpu, ck, &committed);
                for extra in [1, 8] {
                    let mut full = committed.clone();
                    full.extend(payload(3, extra));
                    let mut future_edit = committed.clone();
                    future_edit.extend(payload(8, extra));
                    let long = observe(&mut cpu, ck, &full);
                    let variant = observe(&mut cpu, ck, &future_edit);
                    // Check future content independently of allocation length.
                    equal_rows(&long, 0, &variant, 0, n, dim, format_args!("arm {arm}, unchanged allocation {n}+{extra}"));
                    equal_rows(&short, 0, &long, 0, n, dim, format_args!("arm {arm}, prefix {n} plus {extra} future tokens"));
                    changed_suffix_after_future_edit |= long.logits[n * BYTE_VOCAB..] != variant.logits[n * BYTE_VOCAB..];
                }
            }
            assert!(changed_suffix_after_future_edit, "fixed-length future edit must affect some later row");

        }
    }

    #[test]
    #[ignore = "requires fresh production ParAD Wasm and two physically replayed synthetic checkpoints"]
    fn compiled_history_isolates_explicit_episode_reset() {
        let (wasm, minds) = fixtures();
        for (arm, ck) in minds.iter().enumerate() {
            let mut cpu = WrelaComputeBackend::Wasm(ParADWasmRunner::new(&wasm).unwrap());
            let dim = ck.cfg.d_fast;
            // Short equal-allocation reset witness. Only the earlier three
            // payload bytes differ; the second three framed rows must agree.
            let left = frame(&(*b"can").map(i32::from));
            let right = frame(&(*b"mcp").map(i32::from));
            let short_episode = frame(&(*b"db").map(i32::from));
            let attach = |a: &[i32]| a.iter().chain(&short_episode).copied().collect::<Vec<_>>();
            let rl = observe(&mut cpu, ck, &attach(&left));
            let rr = observe(&mut cpu, ck, &attach(&right));
            equal_rows(&rl, left.len(), &rr, right.len(), short_episode.len(), dim,
                format_args!("arm {arm}, short same-allocation reset"));

            let mut carried_prefix_changed_suffix = false;
            for (before_reset, continued) in [(5, 3), (16, 17), (65, 67)] {
                let b = frame(&payload(9, continued - 1));
                let clean = observe(&mut cpu, ck, &b);
                let a0 = frame(&payload(2, before_reset - 1));
                let a1 = frame(&payload(7, before_reset - 1));
                let join = |a: &[i32], b: &[i32]| a.iter().chain(b).copied().collect::<Vec<_>>();
                let reset0 = observe(&mut cpu, ck, &join(&a0, &b));
                let reset1 = observe(&mut cpu, ck, &join(&a1, &b));
                let mut longer_a = a1.clone();
                longer_a.push(i32::from(b'p'));
                let reset_later = observe(&mut cpu, ck, &join(&longer_a, &b));
                equal_rows(&reset0, a0.len(), &reset1, a1.len(), b.len(), dim,
                    format_args!("arm {arm}, different preceding episode before same explicit reset at {before_reset}"));
                equal_rows(&clean, 0, &reset0, a0.len(), b.len(), dim,
                    format_args!("arm {arm}, isolated vs explicit reset at {before_reset}"));
                equal_rows(&clean, 0, &reset_later, longer_a.len(), b.len(), dim,
                    format_args!("arm {arm}, same reset episode after one extra earlier byte"));
                let mut carried = b.clone();
                carried[0] &= 255;
                let no_reset0 = observe(&mut cpu, ck, &join(&a0, &carried));
                let no_reset1 = observe(&mut cpu, ck, &join(&a1, &carried));
                carried_prefix_changed_suffix |= no_reset0.logits[a0.len() * BYTE_VOCAB..]
                    != no_reset1.logits[a1.len() * BYTE_VOCAB..];
            }
            assert!(carried_prefix_changed_suffix, "removed-reset arm must expose some carry from its past");
        }
    }
}

#[cfg(test)]
mod guarded_mature_tape_tests {
    use super::*;
    use super::causal_trajectory_tests::fixtures;
    // Opt in after producing synthetic checkpoints with the test-only
    // WRELA_PAID_REPLAY_EXPORT_DIR on northlight_paid_opposite_mapping_control.
    // WRELA_PARAD_TEST_WASM and WRELA_PARAD_TRAJECTORY_WMIND_A/B name its
    // parad.wasm, natural.wmind and shifted.wmind artifacts.
    fn mature_frame(seed: usize, n: usize) -> Vec<i32> {
        std::iter::once(0x102).chain((0..n - 1).map(|i| {
            i32::from(b"abcdmnop"[(seed + i * i + 5 * i + 13) % 8])
        })).collect()
    }

    fn native_forward(
        backend: &mut WrelaComputeBackend,
        ck: &Wmind04Checkpoint,
        tokens: &[i32],
        batch: usize,
        width: usize,
        rows: Option<&[usize]>,
    ) -> Forward4 {
        run_compiled_forward_4clock(backend, ck, tokens, batch, width, false, rows).unwrap()
    }

    fn momentum_planes(m: &WrelaTrunkMomenta) -> [&[i32]; 12] {
        [
            &m.conv_proj, &m.fast_in, &m.ffn_gate, &m.ffn_up, &m.ffn_down, &m.byte_head,
            &m.fast_to_med, &m.med_to_fast, &m.med_to_slow, &m.slow_to_med,
            &m.slow_to_deep, &m.deep_to_slow,
        ]
    }

    fn coarse_slabs(ck: &Wmind04Checkpoint) -> [&Cascade4Slab; 6] {
        [
            &ck.cas_fast_to_med, &ck.cas_med_to_fast, &ck.cas_med_to_slow,
            &ck.cas_slow_to_med, &ck.cas_slow_to_deep, &ck.cas_deep_to_slow,
        ]
    }

    #[test]
    #[ignore = "requires generated physical replay fixtures; CPU only"]
    fn guarded_mature_clock_feedback_and_storage_are_causal() {
        let (wasm, minds) = fixtures();
        for ck in &minds {
            let mut cpu = WrelaComputeBackend::Wasm(ParADWasmRunner::new(&wasm).unwrap());
            let tokens = mature_frame(0, 100);
            let normal = native_forward(&mut cpu, ck, &tokens, 1, 100, None);
            let selected = [4, 20, 84, 99];
            let projected = native_forward(&mut cpu, ck, &tokens, 1, 100, Some(&selected));
            assert!(projected.drive == normal.drive && projected.x_mix == normal.x_mix);
            for (i, row) in selected.into_iter().enumerate() {
                assert!(projected.logits[i * BYTE_VOCAB..(i + 1) * BYTE_VOCAB]
                    == normal.logits[row * BYTE_VOCAB..(row + 1) * BYTE_VOCAB]);
            }

            // Remove exactly one downward edge on a diagnostic clone. A
            // completion can be visible only at the next lower sample.
            // The first fast observations of med/slow/deep are 4/20/84.
            let disable: [fn(&mut Wmind04Checkpoint); 3] = [
                |m| m.cas_med_to_fast.u0.fill(0),
                |m| m.cas_slow_to_med.u0.fill(0),
                |m| m.cas_deep_to_slow.u0.fill(0),
            ];
            for (ablate, earliest) in disable.into_iter().zip([4, 20, 84]) {
                let mut changed = ck.clone();
                ablate(&mut changed);
                let trial = native_forward(&mut cpu, &changed, &tokens, 1, 100, None);
                for (reference, candidate, dim) in [
                    (&normal.drive, &trial.drive, ck.cfg.d_fast),
                    (&normal.logits, &trial.logits, BYTE_VOCAB),
                ] {
                    let changed = reference.chunks_exact(dim).zip(candidate.chunks_exact(dim))
                        .position(|(a, b)| a != b);
                    assert_eq!(changed, Some(earliest), "first affected fast row, zero-based");
                }
            }

            let genuine = &tokens[..11];
            let mut trailing = genuine.to_vec();
            trailing.extend([0x300; 6]);
            let a = native_forward(&mut cpu, ck, genuine, 1, genuine.len(), None);
            let b = native_forward(&mut cpu, ck, &trailing, 1, trailing.len(), None);
            assert!(a.logits[..] == b.logits[..genuine.len() * BYTE_VOCAB]);
            assert!(a.x_mix[..] == b.x_mix[..genuine.len() * ck.cfg.d_fast]);
            for flag in [0x200, 0x300] {
                let mut interior = genuine.to_vec();
                interior.insert(4, flag);
                assert!(run_compiled_forward_4clock(
                    &mut cpu, ck, &interior, 1, interior.len(), false, None,
                ).is_err());
            }
            let mut trained = ck.clone();
            let mut momentum = WrelaTrunkMomenta::zeros_for(ck);
            // A nonexistent coarse optimizer step may neither decay real
            // weights nor consume nonzero momentum on a diagnostic clone.
            momentum.fast_to_med[0] = 721;
            momentum.med_to_fast[0] = -913;
            momentum.med_to_slow[0] = 567;
            momentum.slow_to_med[0] = -39;
            momentum.slow_to_deep[0] = 129;
            momentum.deep_to_slow[0] = -801;
            let before = momentum.clone();
            let fake = vec![0; trailing.len()];
            assert!(run_compiled_mup_sleep_step(
                &mut cpu, &mut trained, &mut momentum, &trailing, &fake, 1, trailing.len(), 1024,
            ).is_err());
            assert!(trained == *ck && momentum_planes(&before) == momentum_planes(&momentum));

            let early = native_forward(&mut cpu, ck, &tokens[..3], 1, 3, None);
            assert_eq!([early.med.tape.active, early.slow.tape.active, early.deep.tape.active], [0; 3]);
            let receipt = run_compiled_mup_sleep_step(
                &mut cpu, &mut trained, &mut momentum, &tokens[..3], &[b'n' as i32, b'o' as i32, 3], 1, 3, 1024,
            ).unwrap();
            assert_eq!(receipt.bytes_trained, 3);
            assert!(coarse_slabs(&trained) == coarse_slabs(ck));
            assert!(momentum_planes(&before)[6..] == momentum_planes(&momentum)[6..]);
            let completion = native_forward(&mut cpu, ck, &tokens[..4], 1, 4, None);
            assert_eq!(completion.med.tape.active, 1);
            assert!(completion.med.tape.words[1..=4].iter().all(|&held| held == -1),
                "the last-token commitment has no same-tick consumer");
        }
    }

    // Explicitly opt in via this separate test. A missing WGSL artifact or
    // real adapter is an error when requested, never a CPU fallback or skip.
    #[test]
    #[ignore = "requires generated fixtures including emitted WGSL and an actual WebGPU adapter"]
    fn guarded_mature_ragged_projection_matches_webgpu() {
        let (wasm, minds) = fixtures();
        let shader = std::fs::read_to_string(std::env::var_os("WRELA_PARAD_TEST_WGSL")
            .expect("set WRELA_PARAD_TEST_WGSL to the same fixture export's parad.wgsl")).unwrap();
        let ctx = GpuContext::acquire().expect("actual WebGPU adapter required; never substitute Wasmtime");
        eprintln!("WebGPU adapter: {} / {} / {}", ctx.info.name, ctx.info.backend, ctx.info.device_type);
        let mut gpu = WrelaComputeBackend::Gpu(ParADGpuTrainer::new(ctx, &shader).unwrap());
        let mut cpu = WrelaComputeBackend::Wasm(ParADWasmRunner::new(&wasm).unwrap());
        let width = 100;
        let mut a = mature_frame(2, 19);
        a[7] |= 256;
        let b = mature_frame(6, width);
        let mut packed = a.clone();
        packed.resize(width, 0x300);
        packed.extend_from_slice(&b);
        packed.resize(3 * width, 0x300);
        let rows = [0, 18, width + 4, width + 20, width + 84, 2 * width - 1];
        for ck in &minds {
            let solo_a = native_forward(&mut cpu, ck, &a, 1, a.len(), None);
            let solo_b = native_forward(&mut cpu, ck, &b, 1, b.len(), None);
            let full = native_forward(&mut cpu, ck, &packed, 3, width, None);
            let shader_full = native_forward(&mut gpu, ck, &packed, 3, width, None);
            assert_eq!([full.med.tape.active, full.slow.tape.active, full.deep.tape.active], [29, 6, 1]);
            assert_eq!([full.med.tape.rows(), full.slow.tape.rows(), full.deep.tape.rows()], [75, 18, 3]);
            assert!(full.med == shader_full.med && full.slow == shader_full.slow && full.deep == shader_full.deep);
            assert!(full.drive == shader_full.drive && full.x_mix == shader_full.x_mix && full.logits == shader_full.logits);
            assert!(solo_a.logits[..] == full.logits[..a.len() * BYTE_VOCAB]);
            assert!(solo_b.logits[..] == full.logits[width * BYTE_VOCAB..2 * width * BYTE_VOCAB]);
            let expected: Vec<_> = rows.iter().flat_map(|&row| {
                full.logits[row * BYTE_VOCAB..(row + 1) * BYTE_VOCAB].iter().copied()
            }).collect();
            let p = native_forward(&mut cpu, ck, &packed, 3, width, Some(&rows));
            let g = native_forward(&mut gpu, ck, &packed, 3, width, Some(&rows));
            assert!(p.logits == expected && g.logits == expected);
            assert!(p.x_mix == full.x_mix && g.x_mix == full.x_mix,
                "projection must not alter recurrent history");
        }
    }
}

#[cfg(test)]
mod coarse_credit_tests {
    use super::*;

    fn backend() -> WrelaComputeBackend {
        let path = std::env::var_os("WRELA_PARAD_TEST_WASM")
            .expect("set WRELA_PARAD_TEST_WASM to the fresh emitted production ParAD Wasm");
        WrelaComputeBackend::Wasm(ParADWasmRunner::new(&std::fs::read(path).unwrap()).unwrap())
    }

    #[test]
    #[ignore = "requires a fresh production ParAD Wasm artifact; CPU only"]
    fn late_hold_credits_earlier_pool_then_stops_at_a_real_reset() {
        let mut cpu = backend();
        let mut input = vec![0; 18];
        for row in input[..8].chunks_exact_mut(2) {
            row.copy_from_slice(&[-4096, 4096]);
        }
        let mut lower_loss = vec![0; 18];
        lower_loss[16..].copy_from_slice(&[128, -128]);
        let up = Cascade4Slab::from_init_weights(&[0, 1024, -1024, 0], 1024);
        let down = Cascade4Slab::from_init_weights(&[1024, 0, 0, 1024], 1024);
        let decay = [16384; 2];

        for reset in [false, true] {
            let mut meta = [0; 9];
            meta[0] = 256;
            if reset { meta[4] = 256; }
            let mut level = ClockLevel::ascend(
                &mut cpu, &input, &meta, 1, 9, &up, &decay, 2, 2, 4096,
            ).unwrap();
            assert_eq!(level.pooled, [-4096, 4096, 0, 0]);
            assert_eq!(level.state, if reset { [2048, 2048, 0, 0] } else { [2048; 4] });
            assert_eq!(level.inv_rms, if reset { [4096, 65536] } else { [4096, 8192] });
            // The downward projection uses the conditioned state; RMS on
            // the ascent must still use the original state, not this sum.
            level.add_feedback(&mut cpu, &[0, 0, 128, -128]).unwrap();
            assert_eq!(level.state, if reset { [2048, 2048, 128, -128] } else { [2048, 2048, 2176, 1920] });
            let fb = level.return_feedback(&mut cpu, &lower_loss, &down, 2, 2, 4096, 0, 2).unwrap();
            assert_eq!(fb.shared, [0, 0, 128, -128]);
            assert_eq!(fb.down,
                if reset { [4096, -4096, -4096, 4096] } else { [69632, 61440, -69632, -61440] });
            // The old identity shortcut puts the late error on a zero pool
            // and therefore sees no gradient for a real earlier weight use.
            assert_eq!(cpu.dense_outer_grad(&fb.shared, &level.pooled, 2, 2, 2, 2, 524_287).unwrap(), [0; 4]);
            let back = level.return_ascent(
                &mut cpu, &fb.shared, &[], &up, &decay, 2, 2, 4096, 2,
            ).unwrap();
            if reset {
                assert_eq!(back.up, [0; 4]);
                assert_eq!(back.lower, [[0; 8], [256; 8]].concat().into_iter().chain([0, 0]).collect::<Vec<_>>());
            } else {
                assert_eq!(back.up, [-65536, 65536, 65536, -65536]);
                assert_eq!(back.lower, [[16; 8], [32; 8]].concat().into_iter().chain([0, 0]).collect::<Vec<_>>());
            }
            let cancellation = level.return_ascent(
                &mut cpu, &fb.shared, &[0, 0, -128, 128], &up, &decay, 2, 2, 4096, 2,
            ).unwrap();
            assert_eq!(cancellation.up, [0; 4]);
            assert_eq!(cancellation.lower, [0; 18]);
        }
    }

    #[test]
    #[ignore = "requires a fresh production ParAD Wasm artifact; CPU only"]
    fn two_fast_paths_share_one_outer_rounding() {
        let mut cpu = backend();
        let separately = cpu.dense_outer_grad(&[1], &[8192], 1, 1, 1, 14, 524_287).unwrap();
        assert_eq!(separately, [0]);
        assert_eq!(shared_fast_outer(&mut cpu, vec![1], vec![8192], &[1], &[8192], 1, 1).unwrap(), [1]);
    }
}

#[cfg(test)]
mod paid_reply_custody_tests {
    use super::causal_trajectory_tests::fixtures;
    use super::*;


    #[test]
    fn missing_paid_profile_does_not_change_generic_wasmtime_admission() {
        // Generic Wasmtime memory-only fixture. Live readiness, not the
        // public runner constructor, requires the new checked export.
        let wasm = [
            0x00, 0x61, 0x73, 0x6d, 1, 0, 0, 0, // header
            5, 3, 1, 0, 2, // enough memory for the small planner ABI
            7, 10, 1, 6, b'm', b'e', b'm', b'o', b'r', b'y', 2, 0,
        ];
        let mut backend = WrelaComputeBackend::Wasm(ParADWasmRunner::new(&wasm).unwrap());
        assert!(matches!(
            verify_compiled_paid_reply_profile(&mut backend),
            Err(GpuError::InvalidLayout(msg)) if msg.contains("parad_paid_reply_frame_plan")
        ));
    }

    #[test]
    fn malformed_or_disordered_reply_frames_do_not_spend_a_valid_reservation() {
        let mut policy = ReplyFrameContext::Paid(PaidReplyFrameBudget {
            origin_width: 3,
            peak_width: 8,
            draw_limit: 2,
            draft_count: 4,
            draw_frames: 0,
            ranked_drafts: 0,
            decode_remaining: 64,
            rank_remaining: 20,
        });
        let start = vec![2, b'p', 31];
        let mut rows = vec![start.clone(); 4];
        assert!(policy.score_window(3).is_err());
        assert!(policy.draft_frame(&rows[..3]).is_err());
        rows[0].push(b'a'); // An unpadded overrun, despite fitting padded width eight.
        assert!(policy.draft_frame(&rows).is_err());
        rows[0] = vec![2, b'p', 0];
        assert!(policy.draft_frame(&rows).is_err());
        rows[0] = start.clone();
        let (packed, ends, width) = policy.draft_frame(&rows).unwrap();
        assert_eq!(width, 8);
        assert_eq!(ends, [2, 10, 18, 26]);
        assert_eq!(&packed[..8], &[258, 112, 31, 768, 768, 768, 768, 768]);
        rows[1].push(b'a'); // Draft 0 stopped; it still occupies one padded row.
        assert_eq!(policy.draft_frame(&rows).unwrap().1, [2, 11, 18, 26]);
        assert!(policy.draft_frame(&rows).is_err());
        assert!(policy.score_window(6).is_err()); // Max actual input is five.
        for size in [3, 4, 3, 3] {
            assert_eq!(policy.score_window(size).unwrap(), size);
        }
        assert!(policy.score_window(3).is_err()); // Spare entries do not buy a fifth rank.
        let ReplyFrameContext::Paid(b) = policy else { unreachable!() };
        assert_eq!((b.decode_remaining, b.rank_remaining), (0, 7));
    }

    fn trace(
        vm: &mut WrelaComputeBackend,
        ckpt: &Wmind04Checkpoint,
        heard: &[u8],
        context: ReplyFrameContext,
    ) -> (String, usize, usize, usize, Option<usize>, Vec<(usize, u8)>) {
        let mut raw = Vec::new();
        let (obs, winner) = generate_reply_with_context(
            vm, ckpt, heard, 3, 4, 0x9f0, true, context,
            choose_compiled_reply_byte, |d, b| raw.push((d, b)),
        ).unwrap();
        (obs.display_candidate, obs.evaluated_drafts, obs.displayable_drafts,
         obs.stopped_drafts, winner, raw)
    }

    #[test]
    #[ignore = "requires actual paid replay controls and fresh checked ParAD Wasm"]
    fn paid_reply_keeps_old_short_trajectories_and_retains_long_receipts() {
        let (wasm, minds) = fixtures();
        let mut vm = WrelaComputeBackend::Wasm(ParADWasmRunner::new(&wasm).unwrap());
        for input in [(129, 24, 4), (128, 25, 4), (128, 24, 5)] {
            assert!(PaidReplyFrameBudget::admit(&mut vm, input.0, input.1, input.2).is_err());
        }
        let short = b"cnambobpmdn";
        for ckpt in minds {
            let short_budget = PaidReplyFrameBudget::admit(&mut vm, short.len(), 3, 4).unwrap();
            assert_eq!(
                trace(&mut vm, &ckpt, short, ReplyFrameContext::LegacyTail),
                trace(&mut vm, &ckpt, short, ReplyFrameContext::Paid(short_budget)),
                "short raw draws/disposition/winner changed",
            );
            for already_drawn in [0, 4, 23] {
                let a: Vec<_> = std::iter::once(2)
                    .chain((0..128).map(|i| b"mnopabcd"[(i*i + 3*i + 2) & 7]))
                    .chain(std::iter::once(31))
                    .chain((0..already_drawn).map(|i| b"pamocbnd"[i & 7]))
                    .collect();
                let mut b = a.clone();
                // The exact physical difference is one *received* prefix
                // byte, not an added score token. The old window discards it.
                b[1] = if a[1] == b'a' { b'b' } else { b'a' };
                let seqs = [a.clone(), b];
                let frame = |policy: &mut ReplyFrameContext| {
                    let (meta, rows, width) = policy.draft_frame(&seqs).unwrap();
                    (meta, rows, width)
                };
                let (old_meta, old_rows, old_width) = frame(&mut ReplyFrameContext::LegacyTail);
                assert_eq!(&old_meta[..old_width], &old_meta[old_width..]);
                let old = run_compiled_forward_4clock(
                    &mut vm, &ckpt, &old_meta, 2, old_width, false, Some(&old_rows),
                ).unwrap();
                assert_eq!(&old.logits[..BYTE_VOCAB], &old.logits[BYTE_VOCAB..]);

                let budget = PaidReplyFrameBudget::admit(&mut vm, 128, 24, 2).unwrap();
                let mut policy = ReplyFrameContext::Paid(budget);
                for earlier in 0..already_drawn {
                    let previous: Vec<_> = seqs.iter().map(|s| s[..130 + earlier].to_vec()).collect();
                    policy.draft_frame(&previous).unwrap();
                }
                let (new_meta, new_rows, new_width) = frame(&mut policy);
                assert_eq!(new_width, a.len());
                for (packed, bytes) in new_meta.chunks_exact(new_width).zip(&seqs) {
                    assert_eq!(packed[0], 0x102, "keep the original reset");
                    assert_eq!(&packed[1..], bytes[1..].iter().copied().map(i32::from).collect::<Vec<_>>());
                }
                let exact = run_compiled_forward_4clock(
                    &mut vm, &ckpt, &new_meta, 2, new_width, false, Some(&new_rows),
                ).unwrap();
                assert_ne!(&exact.logits[..BYTE_VOCAB], &exact.logits[BYTE_VOCAB..]);

                let mut scored = a;
                scored.push(3); // same EOS rank target as incumbent
                let width = policy.score_window(scored.len() - 1).unwrap();
                let score = eval_compiled_mup_bytes(&mut vm, &ckpt, &scored, width, false).unwrap();
                let all = eval_compiled_mup_bytes(&mut vm, &ckpt, &scored, 256, false).unwrap();
                assert_eq!(score.mean_bpb_q12, all.mean_bpb_q12);
                assert_eq!(score.total_tokens, scored.len() - 1);
                assert_eq!(score.last_logits, all.last_logits);
                assert_eq!(score.last_logits, exact.logits[..BYTE_VOCAB],
                    "score's final row must see precisely the decoder's original context");
            }
        }
    }
}
