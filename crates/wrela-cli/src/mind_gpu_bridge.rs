//! `wrela-cli::mind_gpu_bridge` — Zero-Float Hardware GPU Bridge connecting
//! `wrela_host::real_mind::PureIntBackbone` (`DEFAULT_VERIFIED` 3.25M & `SCALE_16M` 22.57M
//! `2*E8`-quantized Top-2 Sparse MoE layers) directly onto `wrela_gpu::mind_gpu`
//! (`E8BlockSlab` + `AgentWeightSlab`) without violating the crate DAG.
//!
//! Strict guarantees:
//! - **0-LSB bit-exact forward parity**: `E8BlockSlab` executes the exact 8-element
//!   `2*E8` block-scaled Q12 matvec (`(bias << 11 + sum_b dot(q_b, x_b) * scale_b) >> 11`,
//!   clamped `[-65536, 65536]`, optional ReLU) matching `E8QuantizedMatrix::matvec_q12`
//!   and `SsmMoeLayer::forward` bit-for-bit across all layers of `3.25M` & `22.57M` minds.
//! - **0-LSB in-place GPU E-Prop weight-update parity**: `AgentWeightSlab` holds each
//!   layer's packed `2*E8` `i8` expert slabs for direct GPU `moe_topk_matvec` and in-place
//!   `eprop_outer_update`, bit-identical to pure-integer CPU references.
//! - **Strict per-agent hardware slab isolation**: every `RealMindGpuResident` owns its
//!   own private `wgpu::Buffer` set and bind groups; mutating Agent B causes 0-byte change
//!   on Agent A.

use serde::{Deserialize, Serialize};
use std::time::Instant;
use wrela_gpu::mind_gpu::{
    eprop_outer_update_cpu_ref, moe_topk_matvec_cpu_ref, pack_all_experts_i8_row_major,
    AgentSlabSpec, AgentWeightSlab, E8BlockSlab, EpropUpdateConfig, MindGpuEngine, MoeTopKRoute,
};
use wrela_gpu::GpuError;
use wrela_host::real_mind::backbone::{PureIntBackbone, SsmMoeLayer};

/// Which expert projection matrix inside an `SsmMoeLayer` to target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertProjection {
    Up,
    Down,
}

/// GPU-resident per-layer `2*E8` + packed-`i8` slabs for one `SsmMoeLayer`.
pub struct LayerGpuSlabs {
    pub layer_index: usize,
    pub d_model: usize,
    pub d_expert: usize,
    pub num_experts: usize,
    /// Exact `2*E8` block-scaled Q12 slabs for `w_up` (`[E, d_expert, d_model]`).
    pub e8_up: E8BlockSlab,
    /// Exact `2*E8` block-scaled Q12 slabs for `w_down` (`[E, d_model, d_expert]`).
    pub e8_down: E8BlockSlab,
    /// Packed `i8` slabs for `w_up` (direct `moe_topk_matvec` + in-place `eprop_outer_update`).
    pub i8_up: AgentWeightSlab,
    /// Packed `i8` slabs for `w_down` (direct `moe_topk_matvec` + in-place `eprop_outer_update`).
    pub i8_down: AgentWeightSlab,
}

/// Output of one GPU-accelerated Top-2 `2*E8` MoE layer forward pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuMoeLayerOutput {
    pub expert_hidden: [Vec<i32>; 2],
    pub expert_out: [Vec<i32>; 2],
    pub moe_delta: Vec<i32>,
}

/// Honest latency & parity report comparing Apple M4 Metal vs CPU on real `PureIntBackbone`
/// MoE layers across single-tick (`batch = 1`) and batched sleep/replay (`batch = B`) regimes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RealMindBridgeBenchReport {
    pub preset_name: String,
    pub adapter_name: String,
    pub adapter_backend: String,
    pub total_learned_params: usize,
    pub moe_weight_params: usize,
    pub e8_gpu_bytes: u64,
    pub num_layers: usize,
    pub num_experts: usize,
    pub d_model: usize,
    pub d_expert: usize,
    pub batch_ticks: usize,
    pub cpu_moe_ms_per_tick: f64,
    pub gpu_moe_compute_ms_per_tick: f64,
    pub gpu_moe_e2e_ms_per_tick: f64,
    pub speedup_compute: f64,
    pub speedup_e2e: f64,
    pub parity_zero_lsb: bool,
}

/// Private GPU-resident MoE slab collection bound to ONE `PureIntBackbone` resident.
pub struct RealMindGpuResident {
    agent_id: u32,
    layers: Vec<LayerGpuSlabs>,
    total_learned_params: usize,
    moe_weight_params: usize,
}

impl RealMindGpuResident {
    /// Pack ALL `L` layers' `E8Expert` matrices (`w_up`, `w_down`) from `backbone` into
    /// isolated per-agent GPU slabs (`E8BlockSlab` + `AgentWeightSlab`).
    pub fn from_backbone(
        engine: &MindGpuEngine,
        agent_id: u32,
        backbone: &PureIntBackbone,
        max_batch_ticks: usize,
    ) -> Result<Self, GpuError> {
        if max_batch_ticks == 0 {
            return Err(GpuError::InvalidLayout(
                "max_batch_ticks must be >= 1".into(),
            ));
        }
        let max_expert_batch = max_batch_ticks * 2;
        let acct = backbone
            .accounting(backbone.cfg.mem_slots, backbone.cfg.semantic_slots);
        let mut layers = Vec::with_capacity(backbone.layers.len());

        for (layer_idx, layer) in backbone.layers.iter().enumerate() {
            let (up_q, up_s, up_b, down_q, down_s, down_b) = flatten_layer_experts(layer);
            let up_b_i32: Vec<i32> = up_b.iter().map(|&b| i32::from(b)).collect();
            let down_b_i32: Vec<i32> = down_b.iter().map(|&b| i32::from(b)).collect();

            let spec_up = AgentSlabSpec {
                agent_id,
                num_experts: layer.num_experts,
                out_dim: layer.d_expert,
                in_dim: layer.d_model,
            };
            let spec_down = AgentSlabSpec {
                agent_id,
                num_experts: layer.num_experts,
                out_dim: layer.d_model,
                in_dim: layer.d_expert,
            };

            let e8_up =
                engine.create_e8_slab(spec_up, &up_q, &up_s, &up_b, max_expert_batch)?;
            let e8_down =
                engine.create_e8_slab(spec_down, &down_q, &down_s, &down_b, max_expert_batch)?;
            let i8_up = engine.create_agent_slab(spec_up, &up_q, &up_b_i32)?;
            let i8_down = engine.create_agent_slab(spec_down, &down_q, &down_b_i32)?;

            layers.push(LayerGpuSlabs {
                layer_index: layer_idx,
                d_model: layer.d_model,
                d_expert: layer.d_expert,
                num_experts: layer.num_experts,
                e8_up,
                e8_down,
                i8_up,
                i8_down,
            });
        }

        Ok(Self {
            agent_id,
            layers,
            total_learned_params: acct.total_learned_params,
            moe_weight_params: acct.moe_expert_weight_params,
        })
    }

    pub fn agent_id(&self) -> u32 {
        self.agent_id
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn layers(&self) -> &[LayerGpuSlabs] {
        &self.layers
    }

    pub fn layers_mut(&mut self) -> &mut [LayerGpuSlabs] {
        &mut self.layers
    }

    pub fn total_learned_params(&self) -> usize {
        self.total_learned_params
    }

    pub fn moe_weight_params(&self) -> usize {
        self.moe_weight_params
    }

    pub fn total_e8_gpu_bytes(&self) -> u64 {
        self.layers
            .iter()
            .map(|l| l.e8_up.quantized_bytes() + l.e8_down.quantized_bytes())
            .sum()
    }

    /// Execute the Top-2 `2*E8` MoE sub-block of `layer_idx` on GPU (1 `w_up` dispatch
    /// with ReLU + 1 `w_down` dispatch + exact Q15 Top-2 combine), guaranteed 0-LSB
    /// bit-identical to `SsmMoeLayer::forward`.
    pub fn forward_layer_moe_top2_gpu(
        &self,
        engine: &MindGpuEngine,
        layer_idx: usize,
        x_norm_q12: &[i32],
        top_experts: [usize; 2],
        top_weights_q15: [i32; 2],
    ) -> Result<GpuMoeLayerOutput, GpuError> {
        let layer = self
            .layers
            .get(layer_idx)
            .ok_or_else(|| GpuError::InvalidLayout(format!("layer_idx {layer_idx} out of range")))?;
        if x_norm_q12.len() != layer.d_model {
            return Err(GpuError::InvalidLayout(format!(
                "x_norm len {} != d_model {}",
                x_norm_q12.len(),
                layer.d_model
            )));
        }
        let experts_u32 = [top_experts[0] as u32, top_experts[1] as u32];
        let mut up_in = Vec::with_capacity(2 * layer.d_model);
        up_in.extend_from_slice(x_norm_q12);
        up_in.extend_from_slice(x_norm_q12);

        let hidden_flat = engine.e8_matvec_q12_batch(&layer.e8_up, &experts_u32, &up_in, true)?;
        let out_flat =
            engine.e8_matvec_q12_batch(&layer.e8_down, &experts_u32, &hidden_flat, false)?;

        let h0 = hidden_flat[..layer.d_expert].to_vec();
        let h1 = hidden_flat[layer.d_expert..].to_vec();
        let o0 = out_flat[..layer.d_model].to_vec();
        let o1 = out_flat[layer.d_model..].to_vec();

        let w1 = top_weights_q15[0] as i64;
        let w2 = top_weights_q15[1] as i64;
        let mut moe_delta = vec![0i32; layer.d_model];
        for i in 0..layer.d_model {
            moe_delta[i] = ((w1 * (o0[i] as i64) + w2 * (o1[i] as i64)) >> 15) as i32;
        }

        Ok(GpuMoeLayerOutput {
            expert_hidden: [h0, h1],
            expert_out: [o0, o1],
            moe_delta,
        })
    }

    /// Execute a batched sleep/replay Top-2 `2*E8` MoE forward across `batch_ticks`
    /// items on `layer_idx` in ONE `w_up` GPU dispatch + ONE `w_down` GPU dispatch,
    /// returning `(moe_deltas, compute_us, e2e_us)`.
    pub fn forward_layer_moe_batch_gpu(
        &self,
        engine: &MindGpuEngine,
        layer_idx: usize,
        x_norms_q12: &[Vec<i32>],
        top_experts: &[[usize; 2]],
        top_weights_q15: &[[i32; 2]],
    ) -> Result<(Vec<Vec<i32>>, u64, u64), GpuError> {
        let layer = self
            .layers
            .get(layer_idx)
            .ok_or_else(|| GpuError::InvalidLayout(format!("layer_idx {layer_idx} out of range")))?;
        let b = x_norms_q12.len();
        if b == 0 || top_experts.len() != b || top_weights_q15.len() != b {
            return Err(GpuError::InvalidLayout(
                "mismatched or empty batch inputs".into(),
            ));
        }
        let mut experts_u32 = Vec::with_capacity(2 * b);
        let mut up_in = Vec::with_capacity(2 * b * layer.d_model);
        for t in 0..b {
            if x_norms_q12[t].len() != layer.d_model {
                return Err(GpuError::InvalidLayout("x_norm dim mismatch".into()));
            }
            experts_u32.push(top_experts[t][0] as u32);
            experts_u32.push(top_experts[t][1] as u32);
            up_in.extend_from_slice(&x_norms_q12[t]);
            up_in.extend_from_slice(&x_norms_q12[t]);
        }

        let (out_flat, c_us, e_us) =
            engine.e8_moe_pair_timed(&layer.e8_up, &layer.e8_down, &experts_u32, &up_in)?;

        let mut deltas = Vec::with_capacity(b);
        for t in 0..b {
            let o0 = &out_flat[(2 * t) * layer.d_model..(2 * t + 1) * layer.d_model];
            let o1 = &out_flat[(2 * t + 1) * layer.d_model..(2 * t + 2) * layer.d_model];
            let w1 = top_weights_q15[t][0] as i64;
            let w2 = top_weights_q15[t][1] as i64;
            let mut d = vec![0i32; layer.d_model];
            for i in 0..layer.d_model {
                d[i] = ((w1 * (o0[i] as i64) + w2 * (o1[i] as i64)) >> 15) as i32;
            }
            deltas.push(d);
        }
        Ok((deltas, c_us, e_us))
    }

    /// Sync one updated `E8Expert` from `backbone` (e.g. after live CPU `online_eprop` or
    /// `sleep_bptt`) straight into this agent's isolated GPU slabs.
    pub fn sync_expert_from_backbone(
        &mut self,
        engine: &MindGpuEngine,
        backbone: &PureIntBackbone,
        layer_idx: usize,
        expert_id: usize,
    ) -> Result<(), GpuError> {
        let b_layer = backbone
            .layers
            .get(layer_idx)
            .ok_or_else(|| GpuError::InvalidLayout("layer_idx out of range".into()))?;
        let ex = b_layer
            .experts
            .get(expert_id)
            .ok_or_else(|| GpuError::InvalidLayout("expert_id out of range".into()))?;
        let g_layer = self
            .layers
            .get_mut(layer_idx)
            .ok_or_else(|| GpuError::InvalidLayout("gpu layer_idx out of range".into()))?;

        engine.update_e8_expert(
            &mut g_layer.e8_up,
            expert_id,
            &ex.w_up.q,
            &ex.w_up.scales,
            &ex.b_up,
        )?;
        engine.update_e8_expert(
            &mut g_layer.e8_down,
            expert_id,
            &ex.w_down.q,
            &ex.w_down.scales,
            &ex.b_down,
        )?;
        let up_b_i32: Vec<i32> = ex.b_up.iter().map(|&b| i32::from(b)).collect();
        let dn_b_i32: Vec<i32> = ex.b_down.iter().map(|&b| i32::from(b)).collect();
        engine.update_expert(&mut g_layer.i8_up, expert_id, &ex.w_up.q, &up_b_i32)?;
        engine.update_expert(&mut g_layer.i8_down, expert_id, &ex.w_down.q, &dn_b_i32)?;
        Ok(())
    }

    /// Execute an in-place GPU E-Prop outer-product `i8` weight update directly on
    /// `layer_idx`'s isolated `AgentWeightSlab` (`Up` or `Down`), returning the new `slab_hash`.
    pub fn apply_inplace_eprop_update_gpu(
        &mut self,
        engine: &MindGpuEngine,
        layer_idx: usize,
        proj: ExpertProjection,
        post_err: &[i32],
        pre_trace: &[i32],
        cfg: &EpropUpdateConfig,
    ) -> Result<u64, GpuError> {
        let g_layer = self
            .layers
            .get_mut(layer_idx)
            .ok_or_else(|| GpuError::InvalidLayout("gpu layer_idx out of range".into()))?;
        let slab = match proj {
            ExpertProjection::Up => &mut g_layer.i8_up,
            ExpertProjection::Down => &mut g_layer.i8_down,
        };
        engine.eprop_outer_update(slab, post_err, pre_trace, cfg)?;
        Ok(slab.slab_hash())
    }

    /// Execute a Top-2 `i8 × i16 -> i32` projection directly on `layer_idx`'s `AgentWeightSlab`.
    pub fn forward_i8_slab_gpu(
        &self,
        engine: &MindGpuEngine,
        layer_idx: usize,
        proj: ExpertProjection,
        input_x: &[i16],
        route: &MoeTopKRoute,
    ) -> Result<Vec<i32>, GpuError> {
        let g_layer = self
            .layers
            .get(layer_idx)
            .ok_or_else(|| GpuError::InvalidLayout("gpu layer_idx out of range".into()))?;
        let slab = match proj {
            ExpertProjection::Up => &g_layer.i8_up,
            ExpertProjection::Down => &g_layer.i8_down,
        };
        engine.moe_topk_matvec(slab, input_x, route)
    }
}

/// Flatten all `num_experts` of an `SsmMoeLayer` into contiguous `(up_q, up_s, up_b, dn_q, dn_s, dn_b)`.
pub fn flatten_layer_experts(
    layer: &SsmMoeLayer,
) -> (Vec<i8>, Vec<u16>, Vec<i16>, Vec<i8>, Vec<u16>, Vec<i16>) {
    let e = layer.num_experts;
    let d_m = layer.d_model;
    let d_e = layer.d_expert;
    let mut up_q = Vec::with_capacity(e * d_e * d_m);
    let mut up_s = Vec::with_capacity(e * d_e * (d_m / 8));
    let mut up_b = Vec::with_capacity(e * d_e);
    let mut dn_q = Vec::with_capacity(e * d_m * d_e);
    let mut dn_s = Vec::with_capacity(e * d_m * (d_e / 8));
    let mut dn_b = Vec::with_capacity(e * d_m);
    for ex in &layer.experts {
        up_q.extend_from_slice(&ex.w_up.q);
        up_s.extend_from_slice(&ex.w_up.scales);
        up_b.extend_from_slice(&ex.b_up);
        dn_q.extend_from_slice(&ex.w_down.q);
        dn_s.extend_from_slice(&ex.w_down.scales);
        dn_b.extend_from_slice(&ex.b_down);
    }
    (up_q, up_s, up_b, dn_q, dn_s, dn_b)
}

/// Pure-integer CPU reference for Top-2 `2*E8` MoE layer forward (exact match to `SsmMoeLayer::forward`).
pub fn cpu_layer_moe_top2_ref(
    layer: &SsmMoeLayer,
    x_norm_q12: &[i32],
    top_experts: [usize; 2],
    top_weights_q15: [i32; 2],
) -> GpuMoeLayerOutput {
    let d = layer.d_model;
    let mut expert_hidden = [vec![0i32; layer.d_expert], vec![0i32; layer.d_expert]];
    let mut expert_out = [vec![0i32; d], vec![0i32; d]];
    for slot in 0..2 {
        let ex = &layer.experts[top_experts[slot]];
        ex.w_up
            .matvec_q12(x_norm_q12, &ex.b_up, &mut expert_hidden[slot]);
        for v in &mut expert_hidden[slot] {
            if *v < 0 {
                *v = 0;
            }
        }
        ex.w_down
            .matvec_q12(&expert_hidden[slot], &ex.b_down, &mut expert_out[slot]);
    }
    let w1 = top_weights_q15[0] as i64;
    let w2 = top_weights_q15[1] as i64;
    let mut moe_delta = vec![0i32; d];
    for i in 0..d {
        moe_delta[i] = ((w1 * (expert_out[0][i] as i64) + w2 * (expert_out[1][i] as i64)) >> 15) as i32;
    }
    GpuMoeLayerOutput {
        expert_hidden,
        expert_out,
        moe_delta,
    }
}

/// Verify 0-LSB bit-exact parity of `AgentWeightSlab` forward + in-place GPU E-Prop update
/// against pure-integer CPU references on one layer's packed `2*E8` expert weights.
pub fn verify_layer_i8_eprop_roundtrip(
    engine: &MindGpuEngine,
    resident: &mut RealMindGpuResident,
    backbone: &PureIntBackbone,
    layer_idx: usize,
    proj: ExpertProjection,
    input_x: &[i16],
    route: &MoeTopKRoute,
    post_err: &[i32],
    pre_trace: &[i32],
    upd_cfg: &EpropUpdateConfig,
) -> Result<(Vec<i32>, Vec<i32>), GpuError> {
    let b_layer = &backbone.layers[layer_idx];
    let (mut up_q, _up_s, up_b, mut dn_q, _dn_s, dn_b) = flatten_layer_experts(b_layer);
    let (w_ref, mut b_ref, out_dim, in_dim) = match proj {
        ExpertProjection::Up => (
            &mut up_q,
            up_b.iter().map(|&b| i32::from(b)).collect::<Vec<_>>(),
            b_layer.d_expert,
            b_layer.d_model,
        ),
        ExpertProjection::Down => (
            &mut dn_q,
            dn_b.iter().map(|&b| i32::from(b)).collect::<Vec<_>>(),
            b_layer.d_model,
            b_layer.d_expert,
        ),
    };

    let cpu_before = moe_topk_matvec_cpu_ref(
        w_ref,
        &b_ref,
        b_layer.num_experts,
        out_dim,
        in_dim,
        input_x,
        route,
    );
    let gpu_before = resident.forward_i8_slab_gpu(engine, layer_idx, proj, input_x, route)?;
    if gpu_before != cpu_before {
        return Err(GpuError::InvalidLayout(
            "pre-update i8 slab forward parity mismatch".into(),
        ));
    }

    resident.apply_inplace_eprop_update_gpu(engine, layer_idx, proj, post_err, pre_trace, upd_cfg)?;
    eprop_outer_update_cpu_ref(
        w_ref,
        &mut b_ref,
        b_layer.num_experts,
        out_dim,
        in_dim,
        post_err,
        pre_trace,
        upd_cfg,
    );

    let slab = match proj {
        ExpertProjection::Up => &resident.layers[layer_idx].i8_up,
        ExpertProjection::Down => &resident.layers[layer_idx].i8_down,
    };
    let expected_packed =
        pack_all_experts_i8_row_major(w_ref, b_layer.num_experts, out_dim, in_dim);
    let gpu_packed = engine.read_slab_weights_packed(slab)?;
    let gpu_biases = engine.read_slab_biases(slab)?;
    if gpu_packed != expected_packed || gpu_biases != b_ref {
        return Err(GpuError::InvalidLayout(
            "post-update i8 slab weight/bias parity mismatch".into(),
        ));
    }

    let cpu_after = moe_topk_matvec_cpu_ref(
        w_ref,
        &b_ref,
        b_layer.num_experts,
        out_dim,
        in_dim,
        input_x,
        route,
    );
    let gpu_after = resident.forward_i8_slab_gpu(engine, layer_idx, proj, input_x, route)?;
    if gpu_after != cpu_after {
        return Err(GpuError::InvalidLayout(
            "post-update chained i8 slab forward parity mismatch".into(),
        ));
    }
    Ok((gpu_before, gpu_after))
}

/// Honest all-layer Top-2 `2*E8` MoE benchmark comparing Apple M4 Metal vs CPU on a real
/// `PureIntBackbone` across `batch_ticks` ticks (e.g. `batch_ticks = 1` live tick vs
/// `batch_ticks = 64` sleep-replay batch), failing closed on any 1-LSB divergence.
pub fn benchmark_real_mind_moe_gpu(
    engine: &MindGpuEngine,
    preset_name: &str,
    backbone: &PureIntBackbone,
    resident: &RealMindGpuResident,
    x_norms_per_layer: &[Vec<Vec<i32>>],
    top_experts_per_layer: &[Vec<[usize; 2]>],
    top_weights_per_layer: &[Vec<[i32; 2]>],
    repeats: u32,
) -> Result<RealMindBridgeBenchReport, GpuError> {
    let num_layers = backbone.layers.len();
    let batch_ticks = x_norms_per_layer[0].len();
    if repeats == 0 || batch_ticks == 0 {
        return Err(GpuError::InvalidLayout(
            "repeats and batch_ticks must be >= 1".into(),
        ));
    }

    // Warmup GPU on layer 0.
    let _ = resident.forward_layer_moe_batch_gpu(
        engine,
        0,
        &x_norms_per_layer[0],
        &top_experts_per_layer[0],
        &top_weights_per_layer[0],
    )?;

    let mut cpu_samples_us = Vec::with_capacity(repeats as usize);
    let mut cpu_last_all = Vec::new();
    for _ in 0..repeats {
        let t0 = Instant::now();
        let mut all_layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let mut layer_out = Vec::with_capacity(batch_ticks);
            for t in 0..batch_ticks {
                layer_out.push(
                    cpu_layer_moe_top2_ref(
                        &backbone.layers[l],
                        &x_norms_per_layer[l][t],
                        top_experts_per_layer[l][t],
                        top_weights_per_layer[l][t],
                    )
                    .moe_delta,
                );
            }
            all_layers.push(layer_out);
        }
        cpu_samples_us.push(t0.elapsed().as_micros() as u64);
        cpu_last_all = all_layers;
    }

    let mut gpu_c_samples_us = Vec::with_capacity(repeats as usize);
    let mut gpu_e_samples_us = Vec::with_capacity(repeats as usize);
    let mut gpu_last_all = Vec::new();
    for _ in 0..repeats {
        let mut sum_c_us = 0u64;
        let mut sum_e_us = 0u64;
        let mut all_layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let (deltas, c_us, e_us) = resident.forward_layer_moe_batch_gpu(
                engine,
                l,
                &x_norms_per_layer[l],
                &top_experts_per_layer[l],
                &top_weights_per_layer[l],
            )?;
            sum_c_us += c_us;
            sum_e_us += e_us;
            all_layers.push(deltas);
        }
        gpu_c_samples_us.push(sum_c_us);
        gpu_e_samples_us.push(sum_e_us);
        gpu_last_all = all_layers;
    }

    if gpu_last_all != cpu_last_all {
        return Err(GpuError::InvalidLayout(
            "0-LSB parity mismatch between GPU E8BlockSlab and real_mind CPU MoE".into(),
        ));
    }

    let cpu_med = median_u64(&cpu_samples_us) as f64;
    let gpu_c_med = median_u64(&gpu_c_samples_us) as f64;
    let gpu_e_med = median_u64(&gpu_e_samples_us) as f64;
    let bt = batch_ticks as f64;
    let cpu_ms = cpu_med / (bt * 1000.0);
    let gpu_c_ms = gpu_c_med / (bt * 1000.0);
    let gpu_e_ms = gpu_e_med / (bt * 1000.0);
    let cfg = backbone.cfg;

    Ok(RealMindBridgeBenchReport {
        preset_name: preset_name.to_string(),
        adapter_name: engine.context().info.name.clone(),
        adapter_backend: engine.context().info.backend.clone(),
        total_learned_params: resident.total_learned_params(),
        moe_weight_params: resident.moe_weight_params(),
        e8_gpu_bytes: resident.total_e8_gpu_bytes(),
        num_layers: cfg.num_layers,
        num_experts: cfg.num_experts,
        d_model: cfg.d_model,
        d_expert: cfg.d_expert,
        batch_ticks,
        cpu_moe_ms_per_tick: cpu_ms,
        gpu_moe_compute_ms_per_tick: gpu_c_ms,
        gpu_moe_e2e_ms_per_tick: gpu_e_ms,
        speedup_compute: if gpu_c_ms > 0.0 { cpu_ms / gpu_c_ms } else { 0.0 },
        speedup_e2e: if gpu_e_ms > 0.0 { cpu_ms / gpu_e_ms } else { 0.0 },
        parity_zero_lsb: true,
    })
}

fn median_u64(vals: &[u64]) -> u64 {
    let mut s = vals.to_vec();
    s.sort_unstable();
    let n = s.len();
    if n == 0 {
        0
    } else if n % 2 == 1 {
        s[n / 2]
    } else {
        (s[n / 2 - 1] + s[n / 2]) / 2
    }
}
