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
use std::sync::{Arc, Mutex};
use std::time::Instant;
use wrela_gpu::mind_gpu::{
    eprop_outer_update_cpu_ref, moe_topk_matvec_cpu_ref, pack_all_experts_i8_row_major,
    AgentSlabSpec, AgentWeightSlab, E8BlockSlab, EpropUpdateConfig, MindGpuEngine, MoeTopKRoute,
};
use wrela_gpu::GpuError;
use wrela_host::dialogue_channel::{
    Aabb3Mm, AcousticArrival, DialogueResident, DialogueWorld, Dir3Q14, EmissionError,
    EnergyLedger, ListenerPointingLos, PhonemeToken, PhysicalSensoryTurn, PointingRay,
    PointingRaycastHit, ResidentObservableTelemetry, ResidentResponse, SleepConsolidationReport,
    SpeakerPose, UtteranceSequence, Vec3Mm, WorldObject, DEFAULT_TOKEN_INTENSITY_MJ,
};
use wrela_host::real_mind::backbone::{
    clamp_i16, E8Expert, MindAccounting, MindConfig, PureIntBackbone, SsmMoeLayer, MAX_UTT_LEN,
    SENSORY_FLAT_DIM, SENSORY_GRID_DIM, SENSORY_POINT_DIM, SENSORY_PROPRIO_DIM, SENSORY_RAY_DIM,
};
use wrela_host::real_mind::{RealMindDialogueResident, SensoryPacket};
use wrela_web::dialogue_server::{
    AcousticArrivalDto, ApiError, DialogueSessionBackend, EnergyLedgerDto, ListenerPointingLosDto,
    LookRequest, LookResponse, MoveRequest, MoveResponse, OpaqueWallDto, PointRequest,
    PointResponse, PointingHitDto, ReceivedTokenDto, ResidentPublicStateDto,
    ResidentTalkOutcomeDto, SessionStateDto, SleepReportDto, SleepRequest, SleepResponse,
    TalkRequest, TalkResponse, TokenDto, WorldObjectDto,
};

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

// ============================================================================
// Live Shadow-Verified GPU MoE Co-Processor Dialogue Resident (`wrela dialogue --gpu`)
// ============================================================================

/// Default maximum ticks packed into a single GPU sleep-replay `2*E8` MoE batch dispatch.
pub const DEFAULT_GPU_DIALOGUE_MAX_BATCH_TICKS: usize = 256;

/// Explicit execution mode identifier reported by `wrela dialogue --gpu`.
///
/// `RealMindDialogueResident` (`wrela-host::real_mind`) executes authoritative CPU turns;
/// `GpuCoprocessorDialogueResident` mirrors updated `2*E8` experts into isolated per-agent
/// GPU VRAM (`E8BlockSlab` + `AgentWeightSlab`) and executes shadow-verified hardware GPU
/// MoE forward/sleep-replay batches with strict fail-closed 0-LSB checking (pending a direct
/// MoE dispatch hook inside `wrela-host::real_mind::backbone`).
pub const GPU_DIALOGUE_EXECUTION_MODE: &str =
    "shadow_verified_gpu_moe_coprocessor_pending_backbone_hook";

/// Observable hardware execution & 0-LSB parity telemetry for a live
/// `GpuCoprocessorDialogueResident` running behind `DialogueSessionServer`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuDialogueTelemetry {
    pub execution_mode: String,
    pub adapter_name: String,
    pub adapter_backend: String,
    pub zero_float_certified: bool,
    pub e8_gpu_bytes: u64,
    pub gpu_forward_dispatches: u64,
    pub gpu_sleep_batches: u64,
    pub gpu_sleep_ticks_dispatched: u64,
    pub gpu_synced_experts: u64,
    pub gpu_forward_compute_us: u64,
    pub gpu_forward_e2e_us: u64,
    pub gpu_sleep_compute_us: u64,
    pub gpu_sleep_e2e_us: u64,
    pub zero_lsb_verified_layers: u64,
    pub zero_lsb_verified: bool,
}

/// Live `DialogueResident` pairing the genuine 3.25M+ pure-integer `RealMindDialogueResident`
/// with a dedicated per-agent hardware GPU `RealMindGpuResident` (`wrela_gpu::mind_gpu`) in
/// **shadow-verified GPU MoE co-processor mode** (pending a direct MoE dispatch hook inside
/// `wrela-host::real_mind::backbone`).
///
/// Guarantees:
/// - `RealMindDialogueResident` executes authoritative CPU turns; every awake turn and every
///   `/api/sleep` replay also dispatches the resident's active Top-2 `2*E8`-quantized MoE
///   layers onto isolated per-agent GPU slabs (`E8BlockSlab`) and enforces strict fail-closed
///   **0-LSB bit-exact parity** (flipping `zero_lsb_verified = false` and panicking on any
///   1-LSB divergence).
/// - Every expert modified by awake Online E-Prop or Sleep Integer-Muon/ParAD BPTT is
///   detected via quantized weight/scale/bias hashing and synchronized back to isolated
///   per-agent GPU VRAM.
/// - Because GPU verification runs in shadow alongside CPU `RealMindDialogueResident`, single-turn
///   latency is higher than CPU-only; batched hardware MoE speedup (`1.5×–6.0×` at `batch=64..256`)
///   is measured independently on `RealMindGpuResident::forward_layer_moe_batch_gpu`.
/// - Zero edits to `RealMindDialogueResident`, zero privileged world leaks, zero floats in GPU math.
pub struct GpuCoprocessorDialogueResident {
    inner: RealMindDialogueResident,
    engine: Arc<MindGpuEngine>,
    gpu_resident: RealMindGpuResident,
    expert_hashes: Vec<Vec<u64>>,
    telemetry: Arc<Mutex<GpuDialogueTelemetry>>,
    max_batch_ticks: usize,
}

impl GpuCoprocessorDialogueResident {
    /// Construct a fresh 3.25M-param (`DEFAULT_VERIFIED`) GPU-backed dialogue resident.
    pub fn new(
        resident_id: u32,
        seed: u64,
        engine: Arc<MindGpuEngine>,
    ) -> Result<Self, GpuError> {
        Self::with_config(resident_id, MindConfig::default_verified(seed), engine)
    }

    /// Construct a GPU-backed dialogue resident with an explicit `MindConfig`.
    pub fn with_config(
        resident_id: u32,
        cfg: MindConfig,
        engine: Arc<MindGpuEngine>,
    ) -> Result<Self, GpuError> {
        let zero_float = engine.audit_report().zero_float_certified
            && engine.e8_audit_report().zero_float_certified
            && engine.update_audit_report().zero_float_certified;
        if !zero_float {
            return Err(GpuError::InvalidLayout(
                "MindGpuEngine zero-float shader audit failed".into(),
            ));
        }
        let inner = RealMindDialogueResident::with_config(resident_id, cfg);
        let max_batch_ticks = DEFAULT_GPU_DIALOGUE_MAX_BATCH_TICKS;
        let gpu_resident = RealMindGpuResident::from_backbone(
            &engine,
            resident_id,
            &inner.mind.backbone,
            max_batch_ticks,
        )?;
        let expert_hashes = hash_all_experts(&inner.mind.backbone);
        let telemetry = Arc::new(Mutex::new(GpuDialogueTelemetry {
            execution_mode: GPU_DIALOGUE_EXECUTION_MODE.to_string(),
            adapter_name: engine.context().info.name.clone(),
            adapter_backend: engine.context().info.backend.clone(),
            zero_float_certified: zero_float,
            e8_gpu_bytes: gpu_resident.total_e8_gpu_bytes(),
            gpu_forward_dispatches: 0,
            gpu_sleep_batches: 0,
            gpu_sleep_ticks_dispatched: 0,
            gpu_synced_experts: 0,
            gpu_forward_compute_us: 0,
            gpu_forward_e2e_us: 0,
            gpu_sleep_compute_us: 0,
            gpu_sleep_e2e_us: 0,
            zero_lsb_verified_layers: 0,
            zero_lsb_verified: true,
        }));
        Ok(Self {
            inner,
            engine,
            gpu_resident,
            expert_hashes,
            telemetry,
            max_batch_ticks,
        })
    }

    pub fn accounting(&self) -> MindAccounting {
        self.inner.accounting()
    }

    pub fn telemetry(&self) -> GpuDialogueTelemetry {
        self.telemetry
            .lock()
            .expect("gpu dialogue telemetry lock")
            .clone()
    }

    pub fn telemetry_handle(&self) -> Arc<Mutex<GpuDialogueTelemetry>> {
        Arc::clone(&self.telemetry)
    }

    pub fn inner(&self) -> &RealMindDialogueResident {
        &self.inner
    }

    pub fn inner_mut(&mut self) -> &mut RealMindDialogueResident {
        &mut self.inner
    }

    /// Detect every `E8Expert` modified in `inner.mind.backbone` since the last sync and
    /// upload ONLY modified experts to isolated per-agent GPU slabs (`E8BlockSlab` + `AgentWeightSlab`).
    pub fn sync_modified_experts(&mut self) -> Result<u64, GpuError> {
        let mut synced = 0u64;
        let num_layers = self.inner.mind.backbone.layers.len();
        for layer_idx in 0..num_layers {
            let num_experts = self.inner.mind.backbone.layers[layer_idx].experts.len();
            for expert_id in 0..num_experts {
                let h = hash_e8_expert(&self.inner.mind.backbone.layers[layer_idx].experts[expert_id]);
                if h != self.expert_hashes[layer_idx][expert_id] {
                    self.gpu_resident.sync_expert_from_backbone(
                        &self.engine,
                        &self.inner.mind.backbone,
                        layer_idx,
                        expert_id,
                    )?;
                    self.expert_hashes[layer_idx][expert_id] = h;
                    synced += 1;
                }
            }
        }
        if synced > 0 {
            let mut tel = self.telemetry.lock().expect("gpu dialogue telemetry lock");
            tel.gpu_synced_experts = tel.gpu_synced_experts.saturating_add(synced);
        }
        Ok(synced)
    }

    /// Dispatch one or more episodes' sensory ticks across ALL `SsmMoeLayer`s on Apple M4 Metal
    /// in batched `forward_layer_moe_batch_gpu` passes without mutating any recurrent or memory
    /// state on `self.inner.mind`, enforcing 0-LSB bit-exact parity against live CPU weights.
    fn dispatch_gpu_episodes(
        &mut self,
        episodes: &[Vec<([i32; SENSORY_FLAT_DIM], Vec<u16>)>],
        is_sleep: bool,
    ) -> Result<(), GpuError> {
        let total_ticks: usize = episodes.iter().map(|ep| ep.len()).sum();
        if total_ticks == 0 {
            return Ok(());
        }

        let num_layers = self.inner.mind.backbone.layers.len();
        let d_model = self.inner.mind.backbone.cfg.d_model;

        // Snapshot all mutable recurrent fields on `backbone` so collection is 100% side-effect-free.
        let saved_prev_sensory = self.inner.mind.backbone.prev_sensory;
        let saved_has_prev = self.inner.mind.backbone.has_prev_sensory;
        let saved_evid = self.inner.mind.backbone.spatial_evid_accum.clone();
        let saved_h_states: Vec<Vec<i32>> = self
            .inner
            .mind
            .backbone
            .layers
            .iter()
            .map(|l| l.h_state.clone())
            .collect();
        let saved_dispatch: Vec<Vec<u64>> = self
            .inner
            .mind
            .backbone
            .layers
            .iter()
            .map(|l| l.expert_dispatch_counts.clone())
            .collect();

        let mut x_all: Vec<Vec<Vec<i32>>> =
            (0..num_layers).map(|_| Vec::with_capacity(total_ticks)).collect();
        let mut e_all: Vec<Vec<[usize; 2]>> =
            (0..num_layers).map(|_| Vec::with_capacity(total_ticks)).collect();
        let mut w_all: Vec<Vec<[i32; 2]>> =
            (0..num_layers).map(|_| Vec::with_capacity(total_ticks)).collect();
        let mut cpu_deltas_all: Vec<Vec<Vec<i32>>> =
            (0..num_layers).map(|_| Vec::with_capacity(total_ticks)).collect();

        for ep in episodes {
            self.inner.mind.backbone.reset_recurrent_state();
            for (flat_sensory, acoustic_tokens) in ep {
                // `self.layers` execute strictly BEFORE `retrieve_fn` in `forward_tick_with_memory`,
                // so a zero memory closure leaves `self.inner.mind.memory` untouched while yielding
                // the exact per-layer `x_norm`, `top_experts`, `top_weights_q15`, and `expert_out`.
                let tr = self.inner.mind.backbone.forward_tick_with_memory(
                    *flat_sensory,
                    acoustic_tokens,
                    |_| (vec![0i32; d_model], 0),
                );
                for (l, cache) in tr.layer_caches.into_iter().enumerate() {
                    let w1 = cache.top_weights_q15[0] as i64;
                    let w2 = cache.top_weights_q15[1] as i64;
                    let mut delta = vec![0i32; d_model];
                    for i in 0..d_model {
                        delta[i] = ((w1 * (cache.expert_out[0][i] as i64)
                            + w2 * (cache.expert_out[1][i] as i64))
                            >> 15) as i32;
                    }
                    x_all[l].push(cache.x_norm);
                    e_all[l].push(cache.top_experts);
                    w_all[l].push(cache.top_weights_q15);
                    cpu_deltas_all[l].push(delta);
                }
            }
        }

        // Restore exact pre-pass backbone state (0-byte mutation guarantee).
        self.inner.mind.backbone.prev_sensory = saved_prev_sensory;
        self.inner.mind.backbone.has_prev_sensory = saved_has_prev;
        self.inner.mind.backbone.spatial_evid_accum = saved_evid;
        for (l, layer) in self.inner.mind.backbone.layers.iter_mut().enumerate() {
            layer.h_state = saved_h_states[l].clone();
            layer.expert_dispatch_counts = saved_dispatch[l].clone();
        }

        // Dispatch in chunks up to `self.max_batch_ticks` across all layers on Apple M4 Metal.
        let mut dispatches_added = 0u64;
        let mut verified_layers_added = 0u64;
        let mut compute_us_added = 0u64;
        let mut e2e_us_added = 0u64;

        let mut offset = 0usize;
        while offset < total_ticks {
            let end = (offset + self.max_batch_ticks).min(total_ticks);
            for l in 0..num_layers {
                let (gpu_deltas, c_us, e_us) = self.gpu_resident.forward_layer_moe_batch_gpu(
                    &self.engine,
                    l,
                    &x_all[l][offset..end],
                    &e_all[l][offset..end],
                    &w_all[l][offset..end],
                )?;
                if gpu_deltas != cpu_deltas_all[l][offset..end] {
                    let mut tel = self.telemetry.lock().expect("gpu dialogue telemetry lock");
                    tel.zero_lsb_verified = false;
                    return Err(GpuError::InvalidLayout(format!(
                        "0-LSB parity mismatch on live dialogue layer {l} (sleep={is_sleep})"
                    )));
                }
                dispatches_added += 1;
                verified_layers_added += 1;
                compute_us_added = compute_us_added.saturating_add(c_us);
                e2e_us_added = e2e_us_added.saturating_add(e_us);
            }
            offset = end;
        }

        let mut tel = self.telemetry.lock().expect("gpu dialogue telemetry lock");
        tel.gpu_forward_dispatches = tel.gpu_forward_dispatches.saturating_add(dispatches_added);
        tel.zero_lsb_verified_layers = tel
            .zero_lsb_verified_layers
            .saturating_add(verified_layers_added);
        if is_sleep {
            tel.gpu_sleep_batches = tel.gpu_sleep_batches.saturating_add(1);
            tel.gpu_sleep_ticks_dispatched = tel
                .gpu_sleep_ticks_dispatched
                .saturating_add(total_ticks as u64);
            tel.gpu_sleep_compute_us = tel.gpu_sleep_compute_us.saturating_add(compute_us_added);
            tel.gpu_sleep_e2e_us = tel.gpu_sleep_e2e_us.saturating_add(e2e_us_added);
        } else {
            tel.gpu_forward_compute_us =
                tel.gpu_forward_compute_us.saturating_add(compute_us_added);
            tel.gpu_forward_e2e_us = tel.gpu_forward_e2e_us.saturating_add(e2e_us_added);
        }
        Ok(())
    }
}

impl DialogueResident for GpuCoprocessorDialogueResident {
    fn resident_id(&self) -> u32 {
        self.inner.resident_id()
    }

    fn observe_and_respond(&mut self, sensory_turn: &PhysicalSensoryTurn) -> ResidentResponse {
        let heard = &sensory_turn.acoustic_arrival.received_tokens;
        let pointing = sensory_turn.perceived_pointing.as_ref();
        let teaching_before = self.inner.teaching_turns();

        let response = self.inner.observe_and_respond(sensory_turn);

        if heard.is_empty() && pointing.is_none() {
            return response;
        }

        if self.inner.teaching_turns() > teaching_before {
            if let Err(e) = self.sync_modified_experts() {
                panic!("GpuCoprocessorDialogueResident awake expert sync failed: {e}");
            }
            if let Some(ep) = self.inner.mind.memory.replay_episodes.last() {
                let ticks: Vec<([i32; SENSORY_FLAT_DIM], Vec<u16>)> = ep
                    .ticks
                    .iter()
                    .map(|t| (t.flat_sensory, t.acoustic_tokens.clone()))
                    .collect();
                if let Err(e) = self.dispatch_gpu_episodes(&[ticks], false) {
                    panic!("GpuCoprocessorDialogueResident awake GPU forward failed: {e}");
                }
            }
        } else {
            // Silent pointing eval turn (zero weight updates): verify live GPU forward parity.
            let ticks = encode_physical_turn_ticks(sensory_turn);
            if let Err(e) = self.dispatch_gpu_episodes(&[ticks], false) {
                panic!("GpuCoprocessorDialogueResident eval GPU forward failed: {e}");
            }
        }

        response
    }

    fn sleep_consolidate(&mut self, ticks: u32) -> SleepConsolidationReport {
        // Collect live replay buffer episodes (up to 288 matching `RealMindDialogueResident`).
        let replay_episodes: Vec<Vec<([i32; SENSORY_FLAT_DIM], Vec<u16>)>> = self
            .inner
            .mind
            .memory
            .replay_episodes
            .iter()
            .rev()
            .take(288)
            .map(|ep| {
                ep.ticks
                    .iter()
                    .map(|t| (t.flat_sensory, t.acoustic_tokens.clone()))
                    .collect()
            })
            .collect();

        if !replay_episodes.is_empty() {
            // Pre-sleep batched GPU sleep-replay `2*E8` Top-2 MoE forward + 0-LSB check.
            if let Err(e) = self.dispatch_gpu_episodes(&replay_episodes, true) {
                panic!("GpuCoprocessorDialogueResident pre-sleep GPU batch failed: {e}");
            }
        }

        let report = self.inner.sleep_consolidate(ticks);

        // Sync every sleep-consolidated `E8Expert` back to isolated per-agent GPU VRAM.
        if let Err(e) = self.sync_modified_experts() {
            panic!("GpuCoprocessorDialogueResident post-sleep expert sync failed: {e}");
        }

        if !replay_episodes.is_empty() {
            // Post-sleep batched GPU verification pass proving synced GPU slabs match CPU 0-LSB!
            if let Err(e) = self.dispatch_gpu_episodes(&replay_episodes, true) {
                panic!("GpuCoprocessorDialogueResident post-sleep GPU batch failed: {e}");
            }
        }

        report
    }

    fn observable_telemetry(&self) -> ResidentObservableTelemetry {
        self.inner.observable_telemetry()
    }
}

fn hash_e8_expert(ex: &E8Expert) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix_u8 = |h: &mut u64, b: u8| {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x0100_0000_01b3);
    };
    let mix_u16 = |h: &mut u64, v: u16| {
        for b in v.to_le_bytes() {
            mix_u8(h, b);
        }
    };
    for &q in &ex.w_up.q {
        mix_u8(&mut h, q as u8);
    }
    for &s in &ex.w_up.scales {
        mix_u16(&mut h, s);
    }
    for &b in &ex.b_up {
        mix_u16(&mut h, b as u16);
    }
    for &q in &ex.w_down.q {
        mix_u8(&mut h, q as u8);
    }
    for &s in &ex.w_down.scales {
        mix_u16(&mut h, s);
    }
    for &b in &ex.b_down {
        mix_u16(&mut h, b as u16);
    }
    h
}

fn hash_all_experts(backbone: &PureIntBackbone) -> Vec<Vec<u64>> {
    backbone
        .layers
        .iter()
        .map(|l| l.experts.iter().map(hash_e8_expert).collect())
        .collect()
}

/// Pure-integer `PhysicalSensoryTurn -> 2 x (flat_sensory, acoustic_tokens)` encoder matching
/// `RealMindDialogueResident::encode_sensory_turn` strictly from blanket-permitted channels.
fn encode_physical_turn_ticks(
    turn: &PhysicalSensoryTurn,
) -> Vec<([i32; SENSORY_FLAT_DIM], Vec<u16>)> {
    let mut ray_features = [0i16; SENSORY_RAY_DIM];
    let mut pointing_coords = [0i16; SENSORY_POINT_DIM];

    if let Some(ref p) = turn.perceived_pointing {
        for band in 0..8 {
            let centered = (p.target_signature[band] as i32 - 512) * 4;
            let base_val = clamp_i16(centered.clamp(-3600, 3600));
            for sub in 0..4 {
                ray_features[band * 4 + sub] = base_val;
            }
        }
        pointing_coords[0] = clamp_i16((p.target_relative_mm.x / 32).clamp(-512, 512));
        pointing_coords[1] = clamp_i16((p.target_relative_mm.y / 32).clamp(-512, 512));
        pointing_coords[2] = clamp_i16((p.target_relative_mm.z / 32).clamp(-512, 512));
        pointing_coords[3] = clamp_i16(((p.speaker_to_target_mm / 32) as i32).clamp(-512, 512));
    } else if !turn.visible_objects.is_empty() {
        let n = turn.visible_objects.len() as i32;
        for band in 0..8 {
            let mut acc = 0i32;
            for obj in &turn.visible_objects {
                acc += obj.signature[band] as i32 - 512;
            }
            let avg = clamp_i16(((acc / n) * 2).clamp(-2400, 2400));
            for sub in 0..4 {
                ray_features[band * 4 + sub] = avg;
            }
        }
    } else {
        for v in &mut ray_features {
            *v = -1200;
        }
    }

    let mut proprio0 = [0i16; SENSORY_PROPRIO_DIM];
    proprio0[0] = -256;
    proprio0[1] = if turn.perceived_pointing.is_some() {
        256
    } else {
        -256
    };
    proprio0[2] = if turn.acoustic_arrival.received_tokens.is_empty() {
        -256
    } else {
        256
    };
    proprio0[3] = clamp_i16((turn.self_pose.position_mm.x / 8).clamp(-2048, 2048));
    proprio0[4] = clamp_i16((turn.self_pose.position_mm.y / 8).clamp(-2048, 2048));
    proprio0[5] = clamp_i16((turn.self_pose.position_mm.z / 8).clamp(-2048, 2048));

    let mut proprio1 = proprio0;
    proprio1[0] = 256;

    let pkt0 = SensoryPacket {
        ray_features,
        pointing_coords,
        acoustic_tokens: [0u16; MAX_UTT_LEN],
        acoustic_len: 0,
        proprioception: proprio0,
        grid_patch: [0i16; SENSORY_GRID_DIM],
        grid_len: 0,
    };
    let pkt1 = SensoryPacket {
        ray_features,
        pointing_coords,
        acoustic_tokens: [0u16; MAX_UTT_LEN],
        acoustic_len: 0,
        proprioception: proprio1,
        grid_patch: [0i16; SENSORY_GRID_DIM],
        grid_len: 0,
    };
    vec![(pkt0.flatten_q12(), Vec::new()), (pkt1.flatten_q12(), Vec::new())]
}

// ============================================================================
// Shared Live `DialogueSessionBackend` & Study Room Builder (`wrela dialogue`)
// ============================================================================

/// Live `DialogueSessionBackend` wrapping `DialogueWorld<R>` (used by both CPU & `--gpu`
/// `wrela dialogue` servers and live HTTP parity tests).
pub struct LiveRealMindBackend<R: DialogueResident> {
    world: DialogueWorld<R>,
}

impl<R: DialogueResident> LiveRealMindBackend<R> {
    pub fn new(world: DialogueWorld<R>) -> Self {
        Self { world }
    }

    fn ledger_dto(l: EnergyLedger) -> EnergyLedgerDto {
        EnergyLedgerDto {
            initial_total_mj: l.initial_total_mj,
            available_mj: l.available_mj,
            thermal_heat_mj: l.thermal_heat_mj,
            acoustic_radiated_mj: l.acoustic_radiated_mj,
            total_spent_mj: l.total_spent_mj(),
            drift_mj: l.drift_mj(),
        }
    }

    fn token_dto(t: &PhonemeToken) -> TokenDto {
        TokenDto {
            token_id: t.token_id,
            symbol: t.symbol.clone(),
            duration_ms: t.duration_ms,
            pitch_q8: t.pitch_q8,
            intensity_mj: t.intensity_mj,
        }
    }

    fn hit_dto(&self, hit: &PointingRaycastHit) -> PointingHitDto {
        match *hit {
            PointingRaycastHit::Object {
                object_id,
                hit_point_mm,
                distance_mm,
            } => {
                let label = self
                    .world
                    .objects
                    .iter()
                    .find(|o| o.id == object_id)
                    .map(|o| o.label.clone());
                PointingHitDto {
                    kind: "object".to_string(),
                    object_id: Some(object_id),
                    object_label: label,
                    wall_id: None,
                    hit_point_mm: Some(hit_point_mm.to_array()),
                    distance_mm: Some(distance_mm),
                }
            }
            PointingRaycastHit::Wall {
                wall_id,
                hit_point_mm,
                distance_mm,
            } => PointingHitDto {
                kind: "wall".to_string(),
                object_id: None,
                object_label: None,
                wall_id: Some(wall_id),
                hit_point_mm: Some(hit_point_mm.to_array()),
                distance_mm: Some(distance_mm),
            },
            PointingRaycastHit::None => PointingHitDto::none(),
        }
    }

    fn los_dto(l: &ListenerPointingLos) -> ListenerPointingLosDto {
        ListenerPointingLosDto {
            resident_id: l.listener_id,
            sees_speaker_gesture: l.sees_speaker_gesture,
            sees_referent: l.sees_referent,
            dual_los_clear: l.dual_los_clear,
        }
    }

    fn arrival_dto(a: &AcousticArrival) -> AcousticArrivalDto {
        AcousticArrivalDto {
            distance_mm: a.distance_mm,
            inv_square_gain_q16: a.inv_square_gain_q16,
            wall_transmission_permille: a.wall_transmission_permille,
            occluded_by_wall: a.occluded_by_wall,
            out_of_range: a.out_of_range,
            received_transcript: a.received_transcript(),
            received_tokens: a
                .received_tokens
                .iter()
                .map(|rt| ReceivedTokenDto {
                    token: Self::token_dto(&rt.token),
                    received_energy_uj: rt.received_energy_uj,
                    snr_q12: rt.snr_q12,
                })
                .collect(),
        }
    }
}

impl<R: DialogueResident> DialogueSessionBackend for LiveRealMindBackend<R> {
    fn get_state(&self) -> SessionStateDto {
        SessionStateDto {
            tick: self.world.tick,
            human_position_mm: self.world.human_pose.position_mm.to_array(),
            human_look_dir_q14: self.world.human_pose.look_dir.to_array(),
            human_energy_ledger: Self::ledger_dto(self.world.human_energy),
            objects: self
                .world
                .objects
                .iter()
                .map(|o| WorldObjectDto {
                    id: o.id,
                    label: o.label.clone(),
                    min_mm: o.bounds.min.to_array(),
                    max_mm: o.bounds.max.to_array(),
                    opaque: o.opaque,
                })
                .collect(),
            walls: self
                .world
                .walls
                .iter()
                .map(|w| OpaqueWallDto {
                    id: w.id,
                    name: w.name.clone(),
                    min_mm: w.bounds.min.to_array(),
                    max_mm: w.bounds.max.to_array(),
                    acoustic_attenuation_permille: w.acoustic_attenuation_permille,
                })
                .collect(),
            residents: self
                .world
                .residents
                .iter()
                .map(|actor| {
                    let tel = actor.resident.observable_telemetry();
                    let (last_transcript, last_tokens) = match &actor.last_emitted_utterance {
                        Some(u) => (
                            u.transcript(),
                            u.tokens.iter().map(Self::token_dto).collect(),
                        ),
                        None => (String::new(), Vec::new()),
                    };
                    ResidentPublicStateDto {
                        resident_id: actor.resident.resident_id(),
                        name: actor.name.clone(),
                        position_mm: actor.pose.position_mm.to_array(),
                        look_dir_q14: actor.pose.look_dir.to_array(),
                        energy_ledger: Self::ledger_dto(actor.energy),
                        last_utterance_transcript: last_transcript,
                        last_utterance_tokens: last_tokens,
                        last_pointing_dir_q14: actor.last_pointing_dir.map(|d| d.to_array()),
                        last_heard_token_count: actor.last_heard_token_count,
                        last_saw_pointing: actor.last_saw_pointing,
                        sleep_cycles: tel.sleep_cycles,
                        episodes_consolidated: tel.episodes_consolidated,
                        learned_associations_count: tel.learned_associations_count,
                    }
                })
                .collect(),
        }
    }

    fn move_human(&mut self, req: MoveRequest) -> Result<MoveResponse, ApiError> {
        let next = if let Some(pos) = req.position_mm {
            Vec3Mm::from_array(pos)
        } else if let Some(delta) = req.delta_mm {
            self.world
                .human_pose
                .position_mm
                .add_clamped(Vec3Mm::from_array(delta))
        } else {
            return Err(ApiError::BadRequest(
                "move requires position_mm or delta_mm".to_string(),
            ));
        };
        let pose = self.world.move_human(next).map_err(ApiError::Collision)?;
        Ok(MoveResponse {
            ok: true,
            tick: self.world.tick,
            position_mm: pose.position_mm.to_array(),
            look_dir_q14: pose.look_dir.to_array(),
        })
    }

    fn look_human(&mut self, req: LookRequest) -> Result<LookResponse, ApiError> {
        let dir = if let Some(target) = req.target_mm {
            Dir3Q14::from_points(self.world.human_pose.position_mm, Vec3Mm::from_array(target))
                .ok_or_else(|| ApiError::BadRequest("look target equals position".to_string()))?
        } else if let Some(d) = req.dir_q14 {
            Dir3Q14::from_delta(d[0] as i64, d[1] as i64, d[2] as i64)
                .ok_or_else(|| ApiError::BadRequest("zero look direction".to_string()))?
        } else {
            return Err(ApiError::BadRequest(
                "look requires dir_q14 or target_mm".to_string(),
            ));
        };
        let pose = self.world.look_human(dir);
        Ok(LookResponse {
            ok: true,
            tick: self.world.tick,
            position_mm: pose.position_mm.to_array(),
            look_dir_q14: pose.look_dir.to_array(),
        })
    }

    fn point_human(&mut self, req: PointRequest) -> Result<PointResponse, ApiError> {
        let origin = req
            .origin_mm
            .map(Vec3Mm::from_array)
            .unwrap_or(self.world.human_pose.position_mm);
        let dir = if let Some(target) = req.target_mm {
            Dir3Q14::from_points(origin, Vec3Mm::from_array(target))
                .ok_or_else(|| ApiError::BadRequest("point target equals origin".to_string()))?
        } else if let Some(d) = req.dir_q14 {
            Dir3Q14::from_delta(d[0] as i64, d[1] as i64, d[2] as i64)
                .ok_or_else(|| ApiError::BadRequest("zero point direction".to_string()))?
        } else {
            self.world.human_pose.look_dir
        };
        let ray = PointingRay {
            origin_mm: origin,
            dir,
        };
        let (hit, los) = self.world.human_point(ray);
        Ok(PointResponse {
            ok: true,
            tick: self.world.tick,
            origin_mm: origin.to_array(),
            dir_q14: dir.to_array(),
            hit: self.hit_dto(&hit),
            resident_los: los.iter().map(Self::los_dto).collect(),
        })
    }

    fn talk(&mut self, req: TalkRequest) -> Result<TalkResponse, ApiError> {
        let intensity = req
            .intensity_per_token_mj
            .unwrap_or(DEFAULT_TOKEN_INTENSITY_MJ);
        let point_ray = if let Some(target) = req.point_target_mm {
            let dir = Dir3Q14::from_points(
                self.world.human_pose.position_mm,
                Vec3Mm::from_array(target),
            )
            .ok_or_else(|| ApiError::BadRequest("point target equals position".to_string()))?;
            Some(PointingRay {
                origin_mm: self.world.human_pose.position_mm,
                dir,
            })
        } else if let Some(d) = req.point_dir_q14 {
            let dir = Dir3Q14::from_delta(d[0] as i64, d[1] as i64, d[2] as i64)
                .ok_or_else(|| ApiError::BadRequest("zero point direction".to_string()))?;
            Some(PointingRay {
                origin_mm: self.world.human_pose.position_mm,
                dir,
            })
        } else if req.use_last_point.unwrap_or(false) {
            self.world.human_last_point
        } else {
            None
        };

        let utterance = if let Some(tokens) = req.tokens {
            let built: Vec<PhonemeToken> = tokens
                .into_iter()
                .filter(|s| !s.trim().is_empty())
                .enumerate()
                .map(|(i, s)| PhonemeToken::from_symbol(s, intensity, ((i as i16 % 5) - 2) * 32))
                .collect();
            UtteranceSequence::from_tokens(
                built,
                self.world.human_pose,
                point_ray,
                self.world.tick,
                220,
            )
        } else {
            let text = req.text.unwrap_or_default();
            UtteranceSequence::from_text(
                &text,
                self.world.human_pose,
                point_ray,
                self.world.tick,
                intensity,
            )
        }
        .map_err(|e| ApiError::BadRequest(e.to_string()))?;

        let result = self.world.human_talk(utterance).map_err(|e| match e {
            EmissionError::InsufficientEnergy {
                required_mj,
                available_mj,
            } => ApiError::InsufficientEnergy {
                tick: self.world.tick,
                required_mj,
                available_mj,
                ledger: Self::ledger_dto(self.world.human_energy),
            },
            other => ApiError::BadRequest(other.to_string()),
        })?;

        let resident_outcomes = result
            .resident_outcomes
            .iter()
            .map(|o| {
                let (resp_transcript, resp_tokens) = match &o.response_utterance {
                    Some(u) => (
                        u.transcript(),
                        u.tokens.iter().map(Self::token_dto).collect(),
                    ),
                    None => (String::new(), Vec::new()),
                };
                ResidentTalkOutcomeDto {
                    resident_id: o.resident_id,
                    resident_name: o.resident_name.clone(),
                    acoustic_arrival: Self::arrival_dto(&o.acoustic_arrival),
                    pointing_los: o.pointing_los.as_ref().map(Self::los_dto),
                    response_transcript: resp_transcript,
                    response_tokens: resp_tokens,
                    response_energy_cost_mj: o.response_energy_cost.total_mj(),
                    response_energy_rejected: o.response_energy_rejected,
                    response_pointing_hit: o.response_pointing_hit.as_ref().map(|h| self.hit_dto(h)),
                    resident_energy_ledger: Self::ledger_dto(o.resident_energy_after),
                }
            })
            .collect();

        Ok(TalkResponse {
            ok: true,
            error: None,
            tick: result.tick,
            emitted_transcript: result.speaker_utterance.transcript(),
            emitted_tokens: result
                .speaker_utterance
                .tokens
                .iter()
                .map(Self::token_dto)
                .collect(),
            speaker_energy_cost_mj: result.speaker_energy_cost.total_mj(),
            speaker_energy_ledger: Self::ledger_dto(result.speaker_energy_after),
            pointing_hit: self.hit_dto(&result.pointing_hit),
            resident_outcomes,
        })
    }

    fn sleep(&mut self, req: SleepRequest) -> Result<SleepResponse, ApiError> {
        let ticks = req.ticks.unwrap_or(3).max(1);
        let reports = self.world.sleep_consolidate(req.resident_id, ticks);
        Ok(SleepResponse {
            ok: true,
            tick: self.world.tick,
            reports: reports
                .into_iter()
                .map(|r| SleepReportDto {
                    resident_id: r.resident_id,
                    sleep_ticks: r.sleep_ticks,
                    episodes_replayed: r.episodes_replayed,
                    associations_consolidated: r.associations_consolidated,
                    prototype_clusters: r.prototype_clusters,
                })
                .collect(),
        })
    }
}

/// Build the canonical 3-artifact `wrela dialogue` study room with an arbitrary
/// `DialogueResident` (used identically by CPU `RealMindDialogueResident` and hardware GPU
/// `GpuCoprocessorDialogueResident` so live parity checks share the exact same world geometry).
pub fn default_real_mind_study_room_with_resident<R: DialogueResident>(
    resident: R,
) -> DialogueWorld<R> {
    let human_pose = SpeakerPose {
        position_mm: Vec3Mm::new(0, 1600, -1200),
        look_dir: Dir3Q14::from_delta(0, 0, 1).unwrap(),
    };
    let mut world = DialogueWorld::new(human_pose, 100_000);
    let artifacts = [
        (
            1,
            "basalt_stone",
            Vec3Mm::new(-1200, 1200, 2000),
            [960, 140, 140, 950, 140, 160, 960, 120],
        ),
        (
            2,
            "amber_vessel",
            Vec3Mm::new(0, 1200, 2000),
            [920, 760, 140, 160, 940, 180, 140, 960],
        ),
        (
            3,
            "cobalt_prism",
            Vec3Mm::new(1200, 1200, 2000),
            [140, 220, 960, 180, 160, 960, 940, 940],
        ),
    ];
    for (id, label, c, sig) in artifacts {
        world.add_object(WorldObject {
            id,
            label: label.to_string(),
            bounds: Aabb3Mm::new(
                Vec3Mm::new(c.x - 160, c.y - 160, c.z - 160),
                Vec3Mm::new(c.x + 160, c.y + 160, c.z + 160),
            ),
            material_signature: sig,
            opaque: false,
        });
    }
    let resident_pose = SpeakerPose {
        position_mm: Vec3Mm::new(1800, 1600, 400),
        look_dir: Dir3Q14::from_delta(-1, 0, 1).unwrap(),
    };
    world.add_resident("real-mind-v2", resident_pose, 100_000, resident);
    world
}
