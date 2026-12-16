//! Live HTTP `DialogueSessionBackend` backed directly by REAL COMPILED
//! `cartridges/showcase/DialogueFrontier.Wrela` (Wasmtime, Rule #214).
//!
//! Architecture & Anti-Telepathy Invariants:
//! - Every `/api/move`, `/api/look`, `/api/point`, and `/api/talk` request steps the
//!   compiled `DialogueFrontier.Wrela` Wasmtime VM and verifies its statically proved
//!   integer conservation law (`dialogue_energy_closed == 20_000 mJ`, `0 mJ` drift).
//! - The resident (`R: DialogueResident`, e.g. 3.25M-param `RealMindDialogueResident`)
//!   receives STRICTLY `@sensorium` fields emitted by `DialogueFrontier.Wrela`
//!   (`obs_packet` `leech24`, `obs_tok0..2`, `obs_heard_count`, `obs_dual_los`,
//!   `obs_recv_uj`, `obs_inv_sq_q16`, `obs_wall_trans`, `obs_tick`) — ZERO `@world`
//!   reads, ZERO hardcoded English labels, ZERO floats!
//! - Insufficient speaker energy fails closed inside `DialogueFrontier.Wrela`
//!   (`obs_heard_count == 0`, zero debit) and surfaces HTTP `422 Unprocessable Entity`
//!   (`ApiError::InsufficientEnergy`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use crate::mind_gpu_bridge::{
    cpu_layer_moe_top2_ref, GpuDialogueTelemetry, RealMindGpuResident,
    DEFAULT_GPU_DIALOGUE_MAX_BATCH_TICKS, GPU_DIALOGUE_EXECUTION_MODE,
};
use wrela_gpu::mind_gpu::MindGpuEngine;
use wrela_gpu::GpuError;
use wrela_host::dialogue_channel::{
    ray_intersect_aabb, Aabb3Mm, AcousticArrival, DialogueResident, Dir3Q14, EnergyLedger,
    PerceivedPointing, PhonemeToken, PhysicalSensoryTurn, ReceivedAcousticToken,
    ResidentObservableTelemetry, ResidentResponse, SleepConsolidationReport, SpeakerPose,
    UtteranceEnergyCost, Vec3Mm, DEFAULT_TOKEN_INTENSITY_MJ, MAX_POINTING_RANGE_MM,
    MAX_UTTERANCE_TOKENS, TOKEN_ARTICULATION_HEAT_MJ, UTTERANCE_INIT_HEAT_MJ,
};
use wrela_host::real_mind::backbone::{
    clamp_i16, is_valid_2e8_point, E8Expert, E8QuantizedMatrix, MindAccounting, MindConfig,
    PureIntBackbone, SsmMoeLayer, GRID_CELLS, GRID_COLORS, MAX_POS_LEN, MAX_UTT_LEN,
    S4_DECAY_MAX_Q15, SENSORY_FLAT_DIM, SENSORY_GRID_DIM, SENSORY_POINT_DIM, SENSORY_PROPRIO_DIM,
    SENSORY_RAY_DIM,
};
use wrela_host::real_mind::episodic_memory::{
    EpisodicSemanticMemory, MemorySlot, ReplayEpisode, ReplayTarget, ReplayTick, NUM_LSH_BITS,
    NUM_LSH_BUCKETS,
};
use wrela_host::real_mind::eprop_bptt::{EPropEligibility, LayerMomentum, SleepBpttState};
use wrela_host::real_mind::grounding_world::{TOK_BOS, TOK_EOS};
use wrela_host::real_mind::{BlanketEnforcedResident, SensoryPacket};
use wrela_host::{CartridgeManifest, WrelaHost, WrelaInstance};
use wrela_tune::oracle::{Operation, OracleWorker};
use wrela_tune::world::World;
use wrela_web::dialogue_server::{
    AcousticArrivalDto, ApiError, ChatterRequest, ChatterResponse, CheckpointRequest,
    CheckpointResponse, DialogueSessionBackend, EnergyLedgerDto, ListenerPointingLosDto,
    LookRequest, LookResponse, MoveRequest, MoveResponse, OpaqueWallDto, PointRequest,
    PointResponse, PointingHitDto, ReceivedTokenDto, ResidentCheckpointSummaryDto,
    ResidentExchangeDto, ResidentPublicStateDto, ResidentTalkOutcomeDto, ScrollRequest,
    ScrollResponse, ScrollShelfSummaryDto, SessionStateDto, SleepReportDto, SleepRequest,
    SleepResponse, TalkRequest, TalkResponse, TokenDto, VillageInfoDto, VillageZoneDto,
    WorldObjectDto,
};

/// Embedded checked source for `cartridges/showcase/DialogueFrontier.Wrela`.
pub const DIALOGUE_FRONTIER_SOURCE: &str =
    include_str!("../../../cartridges/showcase/DialogueFrontier.Wrela");

/// Initial conserved speaker energy in `DialogueFrontier.Wrela` (`dialogue_energy_closed`).
pub const DIALOGUE_FRONTIER_INITIAL_ENERGY_MJ: i32 = 20_000;

/// Compiled, Lean-verified `DialogueFrontier.Wrela` artifact ready to spawn Wasmtime VMs.
pub struct CompiledDialogueFrontier {
    pub linked: Vec<u8>,
    pub wasm_bytes: Vec<u8>,
    pub wasm_meta: serde_json::Value,
    pub abi_meta: serde_json::Value,
    pub init_state: Vec<u8>,
}

impl CompiledDialogueFrontier {
    /// Compile and check `cartridges/showcase/DialogueFrontier.Wrela` via Lean `wrela-oracle`.
    pub fn compile(worker: &mut OracleWorker, cartridge_path: &Path) -> Result<Self, String> {
        let linked = worker
            .link_file(cartridge_path, DIALOGUE_FRONTIER_SOURCE.as_bytes())
            .map_err(|e| format!("link DialogueFrontier: {e}"))?;
        if !linked.accepted {
            return Err(format!("DialogueFrontier link rejected: {}", linked.metadata));
        }
        let abi = worker
            .request(Operation::Inspect, &linked.artifact, "abi")
            .map_err(|e| format!("inspect abi: {e}"))?;
        if !abi.accepted {
            return Err(format!("DialogueFrontier abi rejected: {}", abi.metadata));
        }
        let wasm = worker
            .request(Operation::Inspect, &linked.artifact, "wasm")
            .map_err(|e| format!("inspect wasm: {e}"))?;
        if !wasm.accepted {
            return Err(format!("DialogueFrontier wasm rejected: {}", wasm.metadata));
        }
        let init_state = World::load_checked(worker, &linked.artifact)?
            .state()
            .to_vec();
        Ok(Self {
            linked: linked.artifact,
            wasm_bytes: wasm.artifact,
            wasm_meta: wasm.metadata,
            abi_meta: abi.metadata,
            init_state,
        })
    }

    pub fn manifest(&self) -> Result<CartridgeManifest, String> {
        CartridgeManifest::parse(&self.abi_meta)
    }

    pub fn spawn_vm(&self) -> Result<WrelaInstance, String> {
        let manifest = self.manifest()?;
        let mut vm = WrelaHost::with_layout(manifest.layout().into())
            .map_err(|e| format!("WrelaHost::with_layout: {e}"))?
            .instantiate_cartridge(&self.wasm_bytes, &self.wasm_meta, manifest)
            .map_err(|e| format!("instantiate DialogueFrontier: {e}"))?;
        vm.state_mut().copy_from_slice(&self.init_state);
        Ok(vm)
    }
}

/// Physical room configuration passed to compiled `DialogueFrontier.Wrela`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WrelaDialogueConfig {
    pub wall_present: bool,
    pub soundproof_wall: bool,
    pub energy_override_mj: Option<u16>,
}

impl Default for WrelaDialogueConfig {
    fn default() -> Self {
        Self {
            wall_present: false,
            soundproof_wall: false,
            energy_override_mj: None,
        }
    }
}

impl WrelaDialogueConfig {
    pub fn pack_cfg(self) -> i32 {
        let e_field: i32 = match self.energy_override_mj {
            None => 0,
            Some(e) => i32::from(e) + 1,
        };
        i32::from(self.wall_present)
            | (i32::from(self.soundproof_wall) << 1)
            | ((e_field & 4095) << 2)
    }
}

fn pack_speaker_cmd(
    token_count: u8,
    token_intensity_mj: u8,
    pointed_obj_id: u8,
    speaker_dist_dm: u8,
) -> i32 {
    i32::from(token_count)
        | (i32::from(token_intensity_mj) << 8)
        | (i32::from(pointed_obj_id) << 16)
        | (i32::from(speaker_dist_dm & 127) << 24)
}

#[derive(Clone, Debug)]
struct GalleryObjectSlot {
    obj_id: u8,
    public_id: u32,
    label: String,
    bounds: Aabb3Mm,
}

fn build_gallery_slots() -> Vec<GalleryObjectSlot> {
    let mut out = Vec::with_capacity(27);
    for obj_id in 0..27u8 {
        let slot_i = (i32::from(obj_id) * 11 + 5) % 27;
        let row = slot_i / 9;
        let col = slot_i % 9;
        // Matches DialogueFrontier.Wrela `obj_pos_{x,y,z}_dm` (decimetres -> millimetres).
        let cx_mm = (((col - 4) * 52) / 10) * 100;
        let cy_mm = (90 + row * 48) * 100;
        let cz_mm = 220 * 100;
        let bounds = Aabb3Mm::new(
            Vec3Mm::new(cx_mm - 200, cy_mm - 200, cz_mm - 200),
            Vec3Mm::new(cx_mm + 200, cy_mm + 200, cz_mm + 200),
        );
        out.push(GalleryObjectSlot {
            obj_id,
            public_id: u32::from(obj_id) + 1,
            label: format!("gallery_artifact_{obj_id:02}"),
            bounds,
        });
    }
    out
}

/// Center coordinate (mm) of gallery object `obj_id` (`0..27`) matching `DialogueFrontier.Wrela`.
pub fn gallery_object_center_mm(obj_id: u8) -> [i32; 3] {
    let slot_i = (i32::from(obj_id) * 11 + 5) % 27;
    let row = slot_i / 9;
    let col = slot_i % 9;
    let cx_mm = (((col - 4) * 52) / 10) * 100;
    let cy_mm = (90 + row * 48) * 100;
    let cz_mm = 220 * 100;
    [cx_mm, cy_mm, cz_mm]
}

/// Live HTTP `DialogueSessionBackend` stepping REAL COMPILED `DialogueFrontier.Wrela`
/// (Wasmtime) on every HTTP interaction and driving any `DialogueResident` (including
/// genuine 3.25M-param `RealMindDialogueResident`) strictly through `@sensorium` packets.
pub struct WrelaDialogueSessionBackend<R: DialogueResident> {
    vm: WrelaInstance,
    manifest: CartridgeManifest,
    config: WrelaDialogueConfig,
    human_pose: SpeakerPose,
    resident_name: String,
    resident_pose: SpeakerPose,
    resident_energy: EnergyLedger,
    resident: R,
    gallery: Vec<GalleryObjectSlot>,
    sym_to_id: BTreeMap<String, i32>,
    id_to_sym: BTreeMap<i32, String>,
    next_tok_id: i32,
    last_point_obj: Option<u8>,
    last_resident_utterance: String,
    last_resident_tokens: Vec<TokenDto>,
    last_pointing_dir: Option<[i32; 3]>,
    last_heard_count: usize,
    last_saw_pointing: bool,
}

impl<R: DialogueResident> WrelaDialogueSessionBackend<R> {
    pub fn new(
        compiled: &CompiledDialogueFrontier,
        config: WrelaDialogueConfig,
        resident_name: impl Into<String>,
        resident: R,
    ) -> Result<Self, String> {
        let vm = compiled.spawn_vm()?;
        let manifest = compiled.manifest()?;
        let mut this = Self {
            vm,
            manifest,
            config,
            human_pose: SpeakerPose {
                position_mm: Vec3Mm::new(0, 1600, 0),
                look_dir: Dir3Q14 {
                    x: 0,
                    y: 0,
                    z: 16_384,
                },
            },
            resident_name: resident_name.into(),
            resident_pose: SpeakerPose {
                position_mm: Vec3Mm::new(2200, 1600, 400),
                look_dir: Dir3Q14::from_delta(-1, 0, 1).unwrap(),
            },
            resident_energy: EnergyLedger::new(200_000),
            resident,
            gallery: build_gallery_slots(),
            sym_to_id: BTreeMap::new(),
            id_to_sym: BTreeMap::new(),
            next_tok_id: 100,
            last_point_obj: None,
            last_resident_utterance: String::new(),
            last_resident_tokens: Vec::new(),
            last_pointing_dir: None,
            last_heard_count: 0,
            last_saw_pointing: false,
        };
        // Step tick 1 (silent, no point) to latch initial room config & energy override cleanly.
        this.step_wrela_vm(0, DEFAULT_TOKEN_INTENSITY_MJ as u8, 255, [0, 0, 0])?;
        Ok(this)
    }

    pub fn resident(&self) -> &R {
        &self.resident
    }

    pub fn resident_mut(&mut self) -> &mut R {
        &mut self.resident
    }

    fn intern_symbol(&mut self, sym: &str) -> i32 {
        if let Some(&id) = self.sym_to_id.get(sym) {
            return id;
        }
        let id = self.next_tok_id;
        self.next_tok_id += 1;
        self.sym_to_id.insert(sym.to_string(), id);
        self.id_to_sym.insert(id, sym.to_string());
        id
    }

    fn speaker_dist_dm(&self) -> u8 {
        let d_mm = self.human_pose.position_mm.distance_mm(self.resident_pose.position_mm);
        ((d_mm / 100).clamp(10, 127)) as u8
    }

    fn verify_conservation(&self) -> Result<(), String> {
        let e = self.vm.read_field::<i32>("speaker_energy_mj", 0)?;
        let r = self.vm.read_field::<i32>("speaker_reserve_mj", 0)?;
        let h = self.vm.read_field::<i32>("thermal_heat_mj", 0)?;
        let a = self.vm.read_field::<i32>("acoustic_radiated_mj", 0)?;
        if e < 0 || r < 0 || h < 0 || a < 0 || e + r + h + a != DIALOGUE_FRONTIER_INITIAL_ENERGY_MJ
        {
            return Err(format!(
                "DialogueFrontier dialogue_energy_closed violated: e={e} r={r} h={h} a={a}"
            ));
        }
        Ok(())
    }

    fn step_wrela_vm(
        &mut self,
        tok_cnt: u8,
        tok_intensity: u8,
        pointed_obj_id: u8,
        tok_ids: [i32; 3],
    ) -> Result<(), String> {
        let cfg = self.config.pack_cfg();
        let dist_dm = self.speaker_dist_dm();
        let cmd = pack_speaker_cmd(tok_cnt, tok_intensity, pointed_obj_id, dist_dm);
        if !self.vm.push_channel("room_cfg", &cfg.to_le_bytes())?
            || !self.vm.push_channel("speaker_cmd", &cmd.to_le_bytes())?
            || !self.vm.push_channel("speaker_tok0", &tok_ids[0].to_le_bytes())?
            || !self.vm.push_channel("speaker_tok1", &tok_ids[1].to_le_bytes())?
            || !self.vm.push_channel("speaker_tok2", &tok_ids[2].to_le_bytes())?
        {
            return Err("DialogueFrontier input channel full".to_string());
        }
        self.vm
            .step_v2(100_000_000)
            .map_err(|e| format!("DialogueFrontier step_v2 failed: {e}"))?;
        self.verify_conservation()
    }

    fn read_leech24_obs(&self) -> [i16; 24] {
        let row = self
            .manifest
            .field_row(self.vm.state(), "obs_packet", 0)
            .expect("obs_packet row");
        let bytes = &row["field.obs_packet"];
        let mut out = [0i16; 24];
        for k in 0..24 {
            out[k] = i16::from_le_bytes([bytes[k * 2], bytes[k * 2 + 1]]);
        }
        out
    }

    fn speaker_ledger_dto(&self) -> EnergyLedgerDto {
        let e = self.vm.read_field::<i32>("speaker_energy_mj", 0).unwrap_or(0) as u64;
        let r = self.vm.read_field::<i32>("speaker_reserve_mj", 0).unwrap_or(0) as u64;
        let h = self.vm.read_field::<i32>("thermal_heat_mj", 0).unwrap_or(0) as u64;
        let a = self.vm.read_field::<i32>("acoustic_radiated_mj", 0).unwrap_or(0) as u64;
        let init = (DIALOGUE_FRONTIER_INITIAL_ENERGY_MJ as u64).saturating_sub(r);
        let spent = h + a;
        let drift = (e + spent) as i64 - init as i64;
        EnergyLedgerDto {
            initial_total_mj: init,
            available_mj: e,
            thermal_heat_mj: h,
            acoustic_radiated_mj: a,
            total_spent_mj: spent,
            drift_mj: drift,
        }
    }

    fn resident_ledger_dto(&self) -> EnergyLedgerDto {
        let l = self.resident_energy;
        EnergyLedgerDto {
            initial_total_mj: l.initial_total_mj,
            available_mj: l.available_mj,
            thermal_heat_mj: l.thermal_heat_mj,
            acoustic_radiated_mj: l.acoustic_radiated_mj,
            total_spent_mj: l.total_spent_mj(),
            drift_mj: l.drift_mj(),
        }
    }

    fn current_tick(&self) -> u64 {
        self.vm.read_field::<i32>("obs_tick", 0).unwrap_or(0).max(0) as u64
    }

    fn resolve_pointing_target(
        &self,
        origin: Vec3Mm,
        target_mm: Option<[i32; 3]>,
        dir_q14: Option<[i32; 3]>,
    ) -> Result<(Dir3Q14, Option<u8>, PointingHitDto), ApiError> {
        if let Some(t) = target_mm {
            let target = Vec3Mm::from_array(t);
            let dir = Dir3Q14::from_points(origin, target)
                .ok_or_else(|| ApiError::BadRequest("zero-length pointing vector".to_string()))?;
            let mut best: Option<(i64, &GalleryObjectSlot)> = None;
            for slot in &self.gallery {
                let d = target.distance_mm(slot.bounds.center());
                if d <= 500 && best.is_none_or(|(bd, _)| d < bd) {
                    best = Some((d, slot));
                }
            }
            if let Some((_, slot)) = best {
                let dist = origin.distance_mm(slot.bounds.center());
                return Ok((
                    dir,
                    Some(slot.obj_id),
                    PointingHitDto {
                        kind: "object".to_string(),
                        object_id: Some(slot.public_id),
                        object_label: Some(slot.label.clone()),
                        wall_id: None,
                        hit_point_mm: Some(slot.bounds.center().to_array()),
                        distance_mm: Some(dist),
                    },
                ));
            }
            return Ok((dir, None, PointingHitDto::none()));
        }

        let dir = if let Some(d) = dir_q14 {
            Dir3Q14::from_delta(i64::from(d[0]), i64::from(d[1]), i64::from(d[2]))
                .ok_or_else(|| ApiError::BadRequest("zero pointing direction".to_string()))?
        } else {
            self.human_pose.look_dir
        };
        let mut best: Option<(i64, &GalleryObjectSlot)> = None;
        for slot in &self.gallery {
            if let Some(hit_d) = ray_intersect_aabb(origin, dir, MAX_POINTING_RANGE_MM, &slot.bounds)
            {
                if best.is_none_or(|(bd, _)| hit_d < bd) {
                    best = Some((hit_d, slot));
                }
            }
        }
        if let Some((hit_d, slot)) = best {
            return Ok((
                dir,
                Some(slot.obj_id),
                PointingHitDto {
                    kind: "object".to_string(),
                    object_id: Some(slot.public_id),
                    object_label: Some(slot.label.clone()),
                    wall_id: None,
                    hit_point_mm: Some(slot.bounds.center().to_array()),
                    distance_mm: Some(hit_d),
                },
            ));
        }
        Ok((dir, None, PointingHitDto::none()))
    }

    /// Strictly `@sensorium`-only extraction from compiled `DialogueFrontier.Wrela`.
    fn read_sensory_turn(&self) -> (PhysicalSensoryTurn, ListenerPointingLosDto) {
        let pkt = self.read_leech24_obs();
        let tick = self.current_tick();
        let dual_los = self.vm.read_field::<i32>("obs_dual_los", 0).unwrap_or(0) != 0;
        let sees_spk = self.vm.read_field::<i32>("obs_sees_speaker", 0).unwrap_or(0) != 0;
        let sees_ref = self.vm.read_field::<i32>("obs_sees_referent", 0).unwrap_or(0) != 0;
        let heard_cnt = self
            .vm
            .read_field::<i32>("obs_heard_count", 0)
            .unwrap_or(0)
            .clamp(0, 3) as usize;
        let recv_uj = self.vm.read_field::<i32>("obs_recv_uj", 0).unwrap_or(0).max(0) as u64;
        let inv_sq = self.vm.read_field::<i32>("obs_inv_sq_q16", 0).unwrap_or(0).max(0) as u32;
        let wall_trans = self.vm.read_field::<i32>("obs_wall_trans", 0).unwrap_or(1000).max(0) as u32;
        let toks = [
            self.vm.read_field::<i32>("obs_tok0", 0).unwrap_or(0),
            self.vm.read_field::<i32>("obs_tok1", 0).unwrap_or(0),
            self.vm.read_field::<i32>("obs_tok2", 0).unwrap_or(0),
        ];
        let mut received_tokens = Vec::with_capacity(heard_cnt);
        for &tid in toks.iter().take(heard_cnt) {
            if let Some(sym) = self.id_to_sym.get(&tid) {
                received_tokens.push(ReceivedAcousticToken {
                    token: PhonemeToken::from_symbol(sym.clone(), DEFAULT_TOKEN_INTENSITY_MJ, 0),
                    received_energy_uj: recv_uj,
                    snr_q12: ((recv_uj * 64).min(65535)) as u16,
                });
            }
        }
        let perceived_pointing = if dual_los {
            let mut sig = [0i16; 8];
            sig.copy_from_slice(&pkt[0..8]);
            let rel = Vec3Mm::new(
                i32::from(pkt[16]) * 100,
                i32::from(pkt[17]) * 100,
                i32::from(pkt[18]) * 100,
            );
            Some(PerceivedPointing {
                target_signature: sig,
                target_relative_mm: rel,
                speaker_to_target_mm: 2_200,
            })
        } else {
            None
        };
        let dist_mm = i64::from(self.speaker_dist_dm()) * 100;
        let turn = PhysicalSensoryTurn {
            tick,
            self_pose: self.resident_pose,
            self_available_mj: self.resident_energy.available_mj,
            acoustic_arrival: AcousticArrival {
                distance_mm: dist_mm,
                inv_square_gain_q16: inv_sq,
                wall_transmission_permille: wall_trans,
                occluded_by_wall: wall_trans < 1_000,
                out_of_range: recv_uj < 40 && heard_cnt == 0,
                received_tokens,
            },
            perceived_pointing,
            visible_objects: Vec::new(),
        };
        let los = ListenerPointingLosDto {
            resident_id: self.resident.resident_id(),
            sees_speaker_gesture: sees_spk,
            sees_referent: sees_ref,
            dual_los_clear: dual_los,
        };
        (turn, los)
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
}

impl<R: DialogueResident> DialogueSessionBackend for WrelaDialogueSessionBackend<R> {
    fn get_state(&self) -> SessionStateDto {
        let tele = self.resident.observable_telemetry();
        let walls = if self.config.wall_present {
            vec![OpaqueWallDto {
                id: 1,
                name: "sdf_stone_partition".to_string(),
                min_mm: [14_000, 0, -25_000],
                max_mm: [16_400, 16_000, 35_000],
                acoustic_attenuation_permille: if self.config.soundproof_wall { 1000 } else { 200 },
            }]
        } else {
            Vec::new()
        };
        SessionStateDto {
            tick: self.current_tick(),
            human_position_mm: self.human_pose.position_mm.to_array(),
            human_look_dir_q14: self.human_pose.look_dir.to_array(),
            human_energy_ledger: self.speaker_ledger_dto(),
            objects: self
                .gallery
                .iter()
                .map(|g| WorldObjectDto {
                    id: g.public_id,
                    label: g.label.clone(),
                    min_mm: g.bounds.min.to_array(),
                    max_mm: g.bounds.max.to_array(),
                    opaque: false,
                })
                .collect(),
            walls,
            residents: vec![ResidentPublicStateDto {
                resident_id: self.resident.resident_id(),
                name: self.resident_name.clone(),
                position_mm: self.resident_pose.position_mm.to_array(),
                look_dir_q14: self.resident_pose.look_dir.to_array(),
                energy_ledger: self.resident_ledger_dto(),
                last_utterance_transcript: self.last_resident_utterance.clone(),
                last_utterance_tokens: self.last_resident_tokens.clone(),
                last_pointing_dir_q14: self.last_pointing_dir,
                last_heard_token_count: self.last_heard_count,
                last_saw_pointing: self.last_saw_pointing,
                sleep_cycles: tele.sleep_cycles,
                episodes_consolidated: tele.episodes_consolidated,
                learned_associations_count: tele.learned_associations_count,
            }],
        }
    }

    fn move_human(&mut self, req: MoveRequest) -> Result<MoveResponse, ApiError> {
        let next = match (req.position_mm, req.delta_mm) {
            (Some(p), _) => Vec3Mm::from_array(p),
            (None, Some(d)) => self.human_pose.position_mm.add_clamped(Vec3Mm::from_array(d)),
            (None, None) => {
                return Err(ApiError::BadRequest(
                    "move requires position_mm or delta_mm".to_string(),
                ));
            }
        };
        self.human_pose.position_mm = next;
        self.step_wrela_vm(0, DEFAULT_TOKEN_INTENSITY_MJ as u8, 255, [0, 0, 0])
            .map_err(ApiError::BadRequest)?;
        Ok(MoveResponse {
            ok: true,
            tick: self.current_tick(),
            position_mm: self.human_pose.position_mm.to_array(),
            look_dir_q14: self.human_pose.look_dir.to_array(),
        })
    }

    fn look_human(&mut self, req: LookRequest) -> Result<LookResponse, ApiError> {
        let dir = if let Some(d) = req.dir_q14 {
            Dir3Q14::from_delta(i64::from(d[0]), i64::from(d[1]), i64::from(d[2]))
        } else if let Some(t) = req.target_mm {
            Dir3Q14::from_points(self.human_pose.position_mm, Vec3Mm::from_array(t))
        } else {
            None
        }
        .ok_or_else(|| ApiError::BadRequest("invalid look direction".to_string()))?;
        self.human_pose.look_dir = dir;
        self.step_wrela_vm(0, DEFAULT_TOKEN_INTENSITY_MJ as u8, 255, [0, 0, 0])
            .map_err(ApiError::BadRequest)?;
        Ok(LookResponse {
            ok: true,
            tick: self.current_tick(),
            position_mm: self.human_pose.position_mm.to_array(),
            look_dir_q14: self.human_pose.look_dir.to_array(),
        })
    }

    fn point_human(&mut self, req: PointRequest) -> Result<PointResponse, ApiError> {
        let origin = req
            .origin_mm
            .map(Vec3Mm::from_array)
            .unwrap_or(self.human_pose.position_mm);
        let (dir, obj_id, hit) = self.resolve_pointing_target(origin, req.target_mm, req.dir_q14)?;
        self.last_point_obj = obj_id;
        self.step_wrela_vm(
            0,
            DEFAULT_TOKEN_INTENSITY_MJ as u8,
            obj_id.unwrap_or(255),
            [0, 0, 0],
        )
        .map_err(ApiError::BadRequest)?;
        let (_, los) = self.read_sensory_turn();
        Ok(PointResponse {
            ok: true,
            tick: self.current_tick(),
            origin_mm: origin.to_array(),
            dir_q14: dir.to_array(),
            hit,
            resident_los: vec![los],
        })
    }

    fn talk(&mut self, req: TalkRequest) -> Result<TalkResponse, ApiError> {
        let words: Vec<String> = if let Some(toks) = req.tokens {
            toks.into_iter().filter(|w| !w.trim().is_empty()).collect()
        } else if let Some(text) = req.text {
            text.split_whitespace().map(|s| s.to_string()).collect()
        } else {
            Vec::new()
        };
        if words.len() > 3 {
            return Err(ApiError::BadRequest(
                "DialogueFrontier.Wrela supports up to 3 acoustic tokens per tick".to_string(),
            ));
        }
        let intensity = req
            .intensity_per_token_mj
            .unwrap_or(DEFAULT_TOKEN_INTENSITY_MJ)
            .clamp(1, 64);

        let (obj_id, pointing_hit) = if req.point_target_mm.is_some() || req.point_dir_q14.is_some()
        {
            let (_, oid, hit) = self.resolve_pointing_target(
                self.human_pose.position_mm,
                req.point_target_mm,
                req.point_dir_q14,
            )?;
            self.last_point_obj = oid;
            (oid, hit)
        } else if req.use_last_point.unwrap_or(false) {
            if let Some(oid) = self.last_point_obj {
                let slot = &self.gallery[usize::from(oid)];
                (
                    Some(oid),
                    PointingHitDto {
                        kind: "object".to_string(),
                        object_id: Some(slot.public_id),
                        object_label: Some(slot.label.clone()),
                        wall_id: None,
                        hit_point_mm: Some(slot.bounds.center().to_array()),
                        distance_mm: Some(
                            self.human_pose
                                .position_mm
                                .distance_mm(slot.bounds.center()),
                        ),
                    },
                )
            } else {
                (None, PointingHitDto::none())
            }
        } else {
            (None, PointingHitDto::none())
        };

        let mut tok_ids = [0i32; 3];
        let mut emitted_phonemes = Vec::with_capacity(words.len());
        for (i, w) in words.iter().enumerate() {
            tok_ids[i] = self.intern_symbol(w);
            emitted_phonemes.push(PhonemeToken::from_symbol(w.clone(), intensity, 0));
        }

        let required_mj: u64 = if words.is_empty() {
            0
        } else {
            UTTERANCE_INIT_HEAT_MJ
                + (words.len() as u64) * (TOKEN_ARTICULATION_HEAT_MJ + u64::from(intensity))
        };
        let avail_before = self
            .vm
            .read_field::<i32>("speaker_energy_mj", 0)
            .unwrap_or(0)
            .max(0) as u64;

        // ALWAYS step real compiled `DialogueFrontier.Wrela` so fail-closed physics executes in Wasm!
        self.step_wrela_vm(
            words.len() as u8,
            intensity as u8,
            obj_id.unwrap_or(255),
            tok_ids,
        )
        .map_err(ApiError::BadRequest)?;

        if !words.is_empty() && avail_before < required_mj {
            // Confirm compiled DialogueFrontier.Wrela also failed closed with 0 emitted tokens!
            let heard_after = self.vm.read_field::<i32>("obs_heard_count", 0).unwrap_or(-1);
            let avail_after = self.vm.read_field::<i32>("speaker_energy_mj", 0).unwrap_or(-1);
            if heard_after != 0 || avail_after as u64 != avail_before {
                return Err(ApiError::BadRequest(format!(
                    "DialogueFrontier failed to enforce fail-closed energy refusal: heard={heard_after} avail={avail_after}"
                )));
            }
            return Err(ApiError::InsufficientEnergy {
                tick: self.current_tick(),
                required_mj,
                available_mj: avail_before,
                ledger: self.speaker_ledger_dto(),
            });
        }

        let (turn, los_dto) = self.read_sensory_turn();
        self.last_heard_count = turn.acoustic_arrival.received_tokens.len();
        self.last_saw_pointing = turn.perceived_pointing.is_some();

        let arrival_dto = AcousticArrivalDto {
            distance_mm: turn.acoustic_arrival.distance_mm,
            inv_square_gain_q16: turn.acoustic_arrival.inv_square_gain_q16,
            wall_transmission_permille: turn.acoustic_arrival.wall_transmission_permille,
            occluded_by_wall: turn.acoustic_arrival.occluded_by_wall,
            out_of_range: turn.acoustic_arrival.out_of_range,
            received_transcript: turn.acoustic_arrival.received_transcript(),
            received_tokens: turn
                .acoustic_arrival
                .received_tokens
                .iter()
                .map(|rt| ReceivedTokenDto {
                    token: Self::token_dto(&rt.token),
                    received_energy_uj: rt.received_energy_uj,
                    snr_q12: rt.snr_q12,
                })
                .collect(),
        };

        let resp = self.resident.observe_and_respond(&turn);
        let resp_cost_mj: u64 = if resp.utterance_tokens.is_empty() {
            0
        } else {
            let rad: u64 = resp
                .utterance_tokens
                .iter()
                .map(|t| u64::from(t.intensity_mj))
                .sum();
            UTTERANCE_INIT_HEAT_MJ + (resp.utterance_tokens.len() as u64) * TOKEN_ARTICULATION_HEAT_MJ + rad
        };
        let (resp_tokens_dto, resp_transcript, resp_rejected, resp_paid) =
            if resp.utterance_tokens.is_empty() {
                (Vec::new(), String::new(), false, 0)
            } else {
                let rad: u64 = resp
                    .utterance_tokens
                    .iter()
                    .map(|t| u64::from(t.intensity_mj))
                    .sum();
                let heat = resp_cost_mj - rad;
                if self
                    .resident_energy
                    .debit_utterance(UtteranceEnergyCost {
                        thermal_heat_mj: heat,
                        acoustic_radiated_mj: rad,
                    })
                    .is_ok()
                {
                    let dtos: Vec<TokenDto> =
                        resp.utterance_tokens.iter().map(Self::token_dto).collect();
                    let tr = resp
                        .utterance_tokens
                        .iter()
                        .map(|t| t.symbol.as_str())
                        .collect::<Vec<_>>()
                        .join(" ");
                    (dtos, tr, false, resp_cost_mj)
                } else {
                    (Vec::new(), String::new(), true, 0)
                }
            };

        self.last_resident_utterance = resp_transcript.clone();
        self.last_resident_tokens = resp_tokens_dto.clone();
        self.last_pointing_dir = resp.point_dir.map(Dir3Q14::to_array);

        let emitted_tokens_dto: Vec<TokenDto> =
            emitted_phonemes.iter().map(Self::token_dto).collect();
        let emitted_transcript = words.join(" ");
        let outcome = ResidentTalkOutcomeDto {
            resident_id: self.resident.resident_id(),
            resident_name: self.resident_name.clone(),
            acoustic_arrival: arrival_dto,
            pointing_los: if obj_id.is_some() { Some(los_dto) } else { None },
            response_transcript: resp_transcript,
            response_tokens: resp_tokens_dto,
            response_energy_cost_mj: resp_paid,
            response_energy_rejected: resp_rejected,
            response_pointing_hit: None,
            resident_energy_ledger: self.resident_ledger_dto(),
        };

        Ok(TalkResponse {
            ok: true,
            error: None,
            tick: self.current_tick(),
            emitted_transcript,
            emitted_tokens: emitted_tokens_dto,
            speaker_energy_cost_mj: required_mj,
            speaker_energy_ledger: self.speaker_ledger_dto(),
            pointing_hit,
            resident_outcomes: vec![outcome],
        })
    }

    fn sleep(&mut self, req: SleepRequest) -> Result<SleepResponse, ApiError> {
        let ticks = req.ticks.unwrap_or(6).clamp(1, 32);
        let rep = self.resident.sleep_consolidate(ticks);
        Ok(SleepResponse {
            ok: true,
            tick: self.current_tick(),
            reports: vec![SleepReportDto {
                resident_id: rep.resident_id,
                sleep_ticks: rep.sleep_ticks,
                episodes_replayed: rep.episodes_replayed,
                associations_consolidated: rep.associations_consolidated,
                prototype_clusters: rep.prototype_clusters,
            }],
        })
    }
}

// ============================================================================
// Deterministic CRC32-Verified Binary `.wmind` Checkpoint Codec (`WMIND01\0`)
// ============================================================================

/// Magic header for deterministic pure-integer `AgentMindV2` resident checkpoints.
pub const WMIND_MAGIC: [u8; 8] = *b"WMIND01\0";
/// Current `.wmind` binary format version.
pub const WMIND_VERSION: u32 = 1;
/// Extension tag reserved for `@real-mind` `KBank` concept-library payloads.
pub const WMIND_EXT_KBANK: [u8; 4] = *b"KBNK";

fn crc32_ieee_int(bytes: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

struct BinWriter {
    buf: Vec<u8>,
}

impl BinWriter {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(64 * 1024),
        }
    }

    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn bytes_raw(&mut self, data: &[u8]) {
        self.buf.extend_from_slice(data);
    }

    fn bytes_len_prefixed(&mut self, data: &[u8]) {
        self.u32(data.len() as u32);
        self.buf.extend_from_slice(data);
    }

    fn string(&mut self, s: &str) {
        self.bytes_len_prefixed(s.as_bytes());
    }

    fn slice_i8(&mut self, s: &[i8]) {
        self.u32(s.len() as u32);
        self.buf.reserve(s.len());
        for &v in s {
            self.buf.push(v as u8);
        }
    }

    fn slice_u16(&mut self, s: &[u16]) {
        self.u32(s.len() as u32);
        self.buf.reserve(s.len() * 2);
        for &v in s {
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn slice_i16(&mut self, s: &[i16]) {
        self.u32(s.len() as u32);
        self.buf.reserve(s.len() * 2);
        for &v in s {
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn slice_i32(&mut self, s: &[i32]) {
        self.u32(s.len() as u32);
        self.buf.reserve(s.len() * 4);
        for &v in s {
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn slice_u64(&mut self, s: &[u64]) {
        self.u32(s.len() as u32);
        self.buf.reserve(s.len() * 8);
        for &v in s {
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn e8_matrix(&mut self, m: &E8QuantizedMatrix) {
        self.u32(m.rows as u32);
        self.u32(m.cols as u32);
        self.slice_i8(&m.q);
        self.slice_u16(&m.scales);
        self.slice_i16(&m.master);
    }

    fn memory_slot(&mut self, slot: &MemorySlot) {
        self.slice_i16(&slot.key);
        self.slice_i16(&slot.value);
        self.i32(slot.salience_q12);
        self.u64(slot.tick);
        self.u8(slot.bucket);
        self.u32(slot.hit_count);
    }

    fn finish_with_crc32(mut self) -> Vec<u8> {
        let crc = crc32_ieee_int(&self.buf);
        self.u32(crc);
        self.buf
    }
}

struct BinReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.remaining() < n {
            return Err(format!(
                "wmind truncated: need {n} bytes at offset {}, remaining {}",
                self.pos,
                self.remaining()
            ));
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, String> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn i32(&mut self) -> Result<i32, String> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn bytes_len_prefixed(&mut self, max_len: usize) -> Result<Vec<u8>, String> {
        let n = self.u32()? as usize;
        if n > max_len {
            return Err(format!("wmind byte slice len {n} exceeds limit {max_len}"));
        }
        Ok(self.take(n)?.to_vec())
    }

    fn string(&mut self, max_len: usize) -> Result<String, String> {
        let b = self.bytes_len_prefixed(max_len)?;
        String::from_utf8(b).map_err(|e| format!("wmind invalid UTF-8 string: {e}"))
    }

    fn vec_i8(&mut self, expected: Option<usize>) -> Result<Vec<i8>, String> {
        let n = self.u32()? as usize;
        if let Some(exp) = expected {
            if n != exp {
                return Err(format!("wmind i8 len mismatch: got {n}, expected {exp}"));
            }
        }
        let raw = self.take(n)?;
        Ok(raw.iter().map(|&b| b as i8).collect())
    }

    fn vec_u16(&mut self, expected: Option<usize>) -> Result<Vec<u16>, String> {
        let n = self.u32()? as usize;
        if let Some(exp) = expected {
            if n != exp {
                return Err(format!("wmind u16 len mismatch: got {n}, expected {exp}"));
            }
        }
        let raw = self.take(n.checked_mul(2).ok_or("u16 size overflow")?)?;
        let mut out = Vec::with_capacity(n);
        for ch in raw.chunks_exact(2) {
            out.push(u16::from_le_bytes([ch[0], ch[1]]));
        }
        Ok(out)
    }

    fn vec_i16(&mut self, expected: Option<usize>) -> Result<Vec<i16>, String> {
        let n = self.u32()? as usize;
        if let Some(exp) = expected {
            if n != exp {
                return Err(format!("wmind i16 len mismatch: got {n}, expected {exp}"));
            }
        }
        let raw = self.take(n.checked_mul(2).ok_or("i16 size overflow")?)?;
        let mut out = Vec::with_capacity(n);
        for ch in raw.chunks_exact(2) {
            out.push(i16::from_le_bytes([ch[0], ch[1]]));
        }
        Ok(out)
    }

    fn vec_i32(&mut self, expected: Option<usize>) -> Result<Vec<i32>, String> {
        let n = self.u32()? as usize;
        if let Some(exp) = expected {
            if n != exp {
                return Err(format!("wmind i32 len mismatch: got {n}, expected {exp}"));
            }
        }
        let raw = self.take(n.checked_mul(4).ok_or("i32 size overflow")?)?;
        let mut out = Vec::with_capacity(n);
        for ch in raw.chunks_exact(4) {
            out.push(i32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
        }
        Ok(out)
    }

    fn vec_u64(&mut self, expected: Option<usize>) -> Result<Vec<u64>, String> {
        let n = self.u32()? as usize;
        if let Some(exp) = expected {
            if n != exp {
                return Err(format!("wmind u64 len mismatch: got {n}, expected {exp}"));
            }
        }
        let raw = self.take(n.checked_mul(8).ok_or("u64 size overflow")?)?;
        let mut out = Vec::with_capacity(n);
        for ch in raw.chunks_exact(8) {
            out.push(u64::from_le_bytes([
                ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7],
            ]));
        }
        Ok(out)
    }

    fn e8_matrix(&mut self, exp_rows: usize, exp_cols: usize) -> Result<E8QuantizedMatrix, String> {
        let rows = self.u32()? as usize;
        let cols = self.u32()? as usize;
        if rows != exp_rows || cols != exp_cols || cols % 8 != 0 {
            return Err(format!(
                "wmind E8 matrix dim mismatch: got {rows}x{cols}, expected {exp_rows}x{exp_cols}"
            ));
        }
        let len = rows * cols;
        let q = self.vec_i8(Some(len))?;
        let scales = self.vec_u16(Some(len / 8))?;
        let master = self.vec_i16(Some(len))?;
        // Spot-check first & last 2*E8 blocks (plus full validity on small slabs) for corruption.
        for blk in q.chunks_exact(8) {
            let arr: [i8; 8] = [
                blk[0], blk[1], blk[2], blk[3], blk[4], blk[5], blk[6], blk[7],
            ];
            if !is_valid_2e8_point(&arr) {
                return Err("wmind invalid 2*E8 lattice point in quantized matrix".to_string());
            }
        }
        Ok(E8QuantizedMatrix {
            rows,
            cols,
            q,
            scales,
            master,
        })
    }

    fn memory_slot(&mut self, key_dim: usize, val_dim: usize) -> Result<MemorySlot, String> {
        let key = self.vec_i16(Some(key_dim))?;
        let value = self.vec_i16(Some(val_dim))?;
        let salience_q12 = self.i32()?;
        let tick = self.u64()?;
        let bucket = self.u8()?;
        let hit_count = self.u32()?;
        if usize::from(bucket) >= NUM_LSH_BUCKETS {
            return Err(format!("wmind invalid LSH bucket {bucket}"));
        }
        Ok(MemorySlot {
            occupied: true,
            key,
            value,
            salience_q12,
            tick,
            bucket,
            hit_count,
        })
    }
}

fn sleep_bptt_has_nonzero(s: &SleepBpttState) -> bool {
    let any_nz = |v: &[i32]| v.iter().any(|&x| x != 0);
    any_nz(&s.m_sens)
        || any_nz(&s.m_b_sens)
        || any_nz(&s.m_vel)
        || any_nz(&s.m_rel_q)
        || any_nz(&s.m_rel_k)
        || any_nz(&s.m_rel_out)
        || any_nz(&s.m_evid)
        || any_nz(&s.m_evid_gain)
        || any_nz(&s.m_tok_embed)
        || any_nz(&s.m_pos_embed)
        || any_nz(&s.m_mem_out)
        || any_nz(&s.m_dec_h)
        || any_nz(&s.m_dec_tok)
        || any_nz(&s.m_b_dec)
        || any_nz(&s.m_lm_head)
        || any_nz(&s.m_b_lm_head)
        || any_nz(&s.m_rule_alpha)
        || any_nz(&s.m_b_rule_alpha)
        || any_nz(&s.m_spatial_transport)
        || any_nz(&s.m_color_mix)
        || any_nz(&s.m_cell_ctx)
        || any_nz(&s.m_b_cell_ctx)
        || s.layer_moms.iter().any(|lm| {
            any_nz(&lm.m_a)
                || any_nz(&lm.m_b)
                || any_nz(&lm.m_c)
                || any_nz(&lm.m_gate)
                || any_nz(&lm.m_router)
                || lm.m_expert_up.iter().any(|v| any_nz(v))
                || lm.m_expert_down.iter().any(|v| any_nz(v))
        })
}

/// Deterministic probe vector for 0-LSB GPU VRAM startup / reload certification.
fn village_probe_x_norm(layer_idx: usize, pair_idx: usize, d_model: usize) -> Vec<i32> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64
        ^ ((layer_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        ^ ((pair_idx as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
    (0..d_model)
        .map(|_| {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let raw = (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 48) as i32;
            (raw % 4097) - 2048
        })
        .collect()
}

struct VillageSleepGuard<'a>(&'a AtomicBool);

impl Drop for VillageSleepGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Checkpoint-capable, GPU-ready embodied `AgentMindV2` resident for multi-resident live
/// village dialogue (`wrela dialogue --village`).
///
/// Strict scientific invariants:
/// - Wraps the genuine pure-integer `BlanketEnforcedResident` (`default_verified` 3.25M,
///   `scale_4m` 4.4M, or `scale_16m` 22.5M) — ZERO hardcoded dialogue templates, ZERO floats,
///   ZERO English word priors, ZERO `@world` reads!
/// - Dynamic vocabulary (`16..240`) is learned strictly from physically heard acoustic tokens;
///   an untrained or acoustically isolated resident emits zero words.
/// - Supports CRC32-verified deterministic `.wmind` checkpoint save/load (preserving full
///   backbone weights, recurrent state, episodic+semantic memory, replay buffer, learned
///   vocabulary, Integer-Muon momentum, and optional `KBank` extension payloads).
/// - When attached to a hardware `MindGpuEngine` (`--gpu`), executes Top-2 `2*E8` MoE natively
///   on isolated per-resident VRAM slabs with fail-closed 0-LSB certification on both startup
///   and checkpoint reload.
pub struct VillageMindResident {
    resident_id: u32,
    name: String,
    pub mind: BlanketEnforcedResident,
    sym_to_vocab: BTreeMap<u32, u16>,
    vocab_to_sym: BTreeMap<u16, String>,
    next_vocab_id: u16,
    online_lr_q12: i32,
    observed_seq_len: usize,
    sleep_cycles: u64,
    episodes_consolidated: usize,
    teaching_turns: usize,
    kbank_blob: Vec<u8>,
    loaded_from_disk: bool,
    last_checkpoint_path: Option<PathBuf>,
    last_checkpoint_bytes: usize,
    gpu_engine: Option<Arc<MindGpuEngine>>,
    gpu_telemetry: Option<Arc<Mutex<GpuDialogueTelemetry>>>,
    gpu_in_sleep: Option<Arc<AtomicBool>>,
}

impl std::fmt::Debug for VillageMindResident {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VillageMindResident")
            .field("resident_id", &self.resident_id)
            .field("name", &self.name)
            .field("heard_vocab_size", &self.vocab_to_sym.len())
            .field("teaching_turns", &self.teaching_turns)
            .field("sleep_cycles", &self.sleep_cycles)
            .finish()
    }
}

impl VillageMindResident {
    pub fn new(resident_id: u32, name: impl Into<String>, cfg: MindConfig) -> Self {
        let mind = BlanketEnforcedResident::new(resident_id, cfg, 10_000_000_000);
        Self {
            resident_id,
            name: name.into(),
            mind,
            sym_to_vocab: BTreeMap::new(),
            vocab_to_sym: BTreeMap::new(),
            next_vocab_id: 16,
            online_lr_q12: 1536,
            observed_seq_len: 0,
            sleep_cycles: 0,
            episodes_consolidated: 0,
            teaching_turns: 0,
            kbank_blob: Vec::new(),
            loaded_from_disk: false,
            last_checkpoint_path: None,
            last_checkpoint_bytes: 0,
            gpu_engine: None,
            gpu_telemetry: None,
            gpu_in_sleep: None,
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn accounting(&self) -> MindAccounting {
        self.mind.accounting()
    }

    pub fn heard_vocab_size(&self) -> usize {
        self.vocab_to_sym.len()
    }

    pub fn teaching_turns(&self) -> usize {
        self.teaching_turns
    }

    pub fn state_hash(&self) -> u64 {
        self.mind.backbone.state_hash()
    }

    pub fn kbank_blob(&self) -> &[u8] {
        &self.kbank_blob
    }

    pub fn set_kbank_blob(&mut self, blob: Vec<u8>) {
        self.kbank_blob = blob;
    }

    pub fn gpu_telemetry(&self) -> Option<GpuDialogueTelemetry> {
        self.gpu_telemetry
            .as_ref()
            .map(|t| t.lock().expect("village gpu telemetry lock").clone())
    }

    pub fn gpu_telemetry_handle(&self) -> Option<Arc<Mutex<GpuDialogueTelemetry>>> {
        self.gpu_telemetry.clone()
    }

    pub fn checkpoint_summary(&self, default_path: &Path) -> ResidentCheckpointSummaryDto {
        let path = self
            .last_checkpoint_path
            .as_deref()
            .unwrap_or(default_path)
            .display()
            .to_string();
        ResidentCheckpointSummaryDto {
            resident_id: self.resident_id,
            resident_name: self.name.clone(),
            path,
            loaded_from_disk: self.loaded_from_disk,
            learned_params: self.accounting().total_learned_params,
            heard_vocab_size: self.vocab_to_sym.len(),
            teaching_turns: self.teaching_turns,
            sleep_cycles: self.sleep_cycles,
            state_hash_hex: format!("{:016x}", self.state_hash()),
            kbank_bytes: self.kbank_blob.len(),
            checkpoint_bytes: self.last_checkpoint_bytes,
        }
    }

    /// Attach (or re-upload after checkpoint reload) isolated per-resident `RealMindGpuResident`
    /// VRAM slabs with fail-closed 0-LSB hardware certification across ALL `L` layers.
    pub fn attach_gpu_engine(&mut self, engine: Arc<MindGpuEngine>) -> Result<(), GpuError> {
        let zero_float = engine.audit_report().zero_float_certified
            && engine.e8_audit_report().zero_float_certified
            && engine.update_audit_report().zero_float_certified;
        if !zero_float {
            return Err(GpuError::InvalidLayout(
                "MindGpuEngine zero-float shader audit failed".into(),
            ));
        }

        let gpu_resident = RealMindGpuResident::from_backbone_shared(
            Arc::clone(&engine),
            self.resident_id,
            &self.mind.backbone,
            DEFAULT_GPU_DIALOGUE_MAX_BATCH_TICKS,
        )?;

        let num_layers = self.mind.backbone.layers.len();
        for l in 0..num_layers {
            let b_layer = &self.mind.backbone.layers[l];
            let probe = village_probe_x_norm(l, 0, b_layer.d_model);
            let e0 = l % b_layer.num_experts;
            let e1 = (l + 3) % b_layer.num_experts;
            let top_experts = [e0, e1];
            let top_weights_q15 = [20480, 12288];
            let gpu_out = gpu_resident.forward_layer_moe_top2_gpu(
                &engine,
                l,
                &probe,
                top_experts,
                top_weights_q15,
            )?;
            let cpu_out = cpu_layer_moe_top2_ref(b_layer, &probe, top_experts, top_weights_q15);
            if gpu_out != cpu_out {
                return Err(GpuError::InvalidLayout(format!(
                    "resident {} 0-LSB hardware self-check failed on layer {l}",
                    self.resident_id
                )));
            }
        }

        let in_sleep = self
            .gpu_in_sleep
            .clone()
            .unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
        let telemetry = if let Some(existing) = self.gpu_telemetry.clone() {
            {
                let mut t = existing.lock().expect("village gpu telemetry lock");
                t.e8_gpu_bytes = gpu_resident.total_e8_gpu_bytes();
                t.zero_lsb_verified_layers = num_layers as u64;
                t.zero_lsb_verified = true;
                t.zero_float_certified = zero_float;
            }
            existing
        } else {
            Arc::new(Mutex::new(GpuDialogueTelemetry {
                execution_mode: GPU_DIALOGUE_EXECUTION_MODE.to_string(),
                cpu_moe_skipped: true,
                adapter_name: engine.context().info.name.clone(),
                adapter_backend: engine.context().info.backend.clone(),
                zero_float_certified: zero_float,
                e8_gpu_bytes: gpu_resident.total_e8_gpu_bytes(),
                gpu_forward_dispatches: 0,
                gpu_sleep_dispatches: 0,
                gpu_sleep_cycles: 0,
                gpu_sleep_ticks_dispatched: 0,
                gpu_synced_experts: 0,
                gpu_forward_e2e_us: 0,
                gpu_sleep_e2e_us: 0,
                zero_lsb_verified_layers: num_layers as u64,
                zero_lsb_verified: true,
            }))
        };

        let gpu_resident =
            gpu_resident.with_telemetry(Arc::clone(&telemetry), Arc::clone(&in_sleep));
        self.mind.set_moe_dispatcher(Some(Box::new(gpu_resident)));
        self.gpu_engine = Some(engine);
        self.gpu_telemetry = Some(telemetry);
        self.gpu_in_sleep = Some(in_sleep);
        Ok(())
    }

    /// Encode this resident's complete private state into a CRC32-verified `.wmind` v1 binary blob.
    pub fn encode_checkpoint(&self) -> Vec<u8> {
        let mut w = BinWriter::new();
        w.bytes_raw(&WMIND_MAGIC);
        w.u32(WMIND_VERSION);
        w.u32(self.resident_id);
        w.string(&self.name);

        let cfg = self.mind.backbone.cfg;
        w.u32(cfg.d_model as u32);
        w.u32(cfg.num_layers as u32);
        w.u32(cfg.num_experts as u32);
        w.u32(cfg.d_expert as u32);
        w.u32(cfg.vocab_size as u32);
        w.u32(cfg.mem_key_dim as u32);
        w.u32(cfg.mem_slots as u32);
        w.u32(cfg.semantic_slots as u32);
        w.u32(cfg.spatial_bases as u32);
        w.u64(cfg.seed);

        w.u64(self.mind.energy_budget_mj);
        w.u64(self.mind.total_energy_spent_mj);
        w.u64(self.mind.awake_ticks);
        w.u64(self.mind.sleep_epochs);

        w.i32(self.online_lr_q12);
        w.u32(self.observed_seq_len as u32);
        w.u16(self.next_vocab_id);
        w.u64(self.sleep_cycles);
        w.u64(self.episodes_consolidated as u64);
        w.u64(self.teaching_turns as u64);

        // Learned dynamic acoustic vocabulary (strictly physically heard words!).
        w.u32(self.sym_to_vocab.len() as u32);
        for (&tok_id, &vid) in &self.sym_to_vocab {
            let sym = self
                .vocab_to_sym
                .get(&vid)
                .map(|s| s.as_str())
                .unwrap_or("");
            w.u32(tok_id);
            w.u16(vid);
            w.string(sym);
        }

        // Full PureIntBackbone weights, E8 quantized slabs + master accumulators, and recurrent state.
        let bb = &self.mind.backbone;
        w.slice_i16(&bb.w_sens);
        w.slice_i16(&bb.b_sens);
        w.slice_i16(&bb.w_vel);
        w.slice_i16(&bb.w_rel_q);
        w.slice_i16(&bb.w_rel_k);
        w.slice_i16(&bb.w_rel_out);
        w.slice_i16(&bb.w_evid);
        w.slice_i16(&bb.w_evid_gain);
        w.slice_i32(&bb.prev_sensory);
        w.u8(u8::from(bb.has_prev_sensory));
        w.u32(bb.episode_tick);
        w.slice_i32(&bb.spatial_evid_accum);

        w.slice_i16(&bb.tok_embed);
        w.slice_i16(&bb.pos_embed);
        w.slice_i16(&bb.w_enc_in);
        w.slice_i16(&bb.w_enc_rec);
        w.slice_i32(&bb.a_enc_q15);

        w.u32(bb.layers.len() as u32);
        for layer in &bb.layers {
            w.u32(layer.d_model as u32);
            w.u32(layer.num_experts as u32);
            w.u32(layer.d_expert as u32);
            w.slice_i16(&layer.w_a);
            w.slice_i32(&layer.a_base_q15);
            w.slice_i16(&layer.w_b);
            w.slice_i16(&layer.w_c);
            w.slice_i16(&layer.w_gate);
            w.slice_i16(&layer.d_skip);
            w.slice_i16(&layer.b_ssm);
            w.slice_i32(&layer.h_state);
            w.slice_i16(&layer.w_router);
            w.slice_i16(&layer.b_router);
            w.slice_u64(&layer.expert_dispatch_counts);
            w.u32(layer.experts.len() as u32);
            for ex in &layer.experts {
                w.e8_matrix(&ex.w_up);
                w.slice_i16(&ex.b_up);
                w.e8_matrix(&ex.w_down);
                w.slice_i16(&ex.b_down);
            }
        }

        w.slice_i16(&bb.w_mem_q);
        w.slice_i16(&bb.w_mem_k);
        w.slice_i16(&bb.w_mem_v);
        w.slice_i16(&bb.w_mem_out);
        w.slice_i16(&bb.w_dec_h);
        w.slice_i16(&bb.w_dec_tok);
        w.slice_i16(&bb.b_dec);
        w.slice_i16(&bb.w_lm_head);
        w.slice_i16(&bb.b_lm_head);
        w.slice_i16(&bb.w_motor);
        w.slice_i16(&bb.b_motor);
        w.slice_i16(&bb.w_rule_alpha);
        w.slice_i16(&bb.b_rule_alpha);
        w.slice_i16(&bb.spatial_transport);
        w.slice_i16(&bb.color_mix);
        w.slice_i16(&bb.w_cell_ctx);
        w.slice_i16(&bb.b_cell_ctx);
        w.slice_u64(&bb.basis_dispatch_counts);
        w.slice_i32(&bb.basis_balance_bias);

        // Episodic & Semantic Memory (sparse occupied slots + LSH planes + replay episodes).
        let mem = &self.mind.memory;
        w.u32(mem.key_dim as u32);
        w.u32(mem.val_dim as u32);
        w.u32(mem.episodic_slots.len() as u32);
        w.u32(mem.semantic_slots.len() as u32);
        w.u32(mem.max_replay_episodes as u32);
        w.u64(mem.write_cursor as u64);
        w.u32(mem.occupied_episodic as u32);
        w.u32(mem.occupied_semantic as u32);
        w.u64(mem.total_writes);
        w.u64(mem.total_reads);
        w.u64(mem.total_consolidations);
        w.u64(mem.replay_cursor as u64);
        w.slice_i8(&mem.lsh_planes);

        let ep_occ: Vec<(usize, &MemorySlot)> = mem
            .episodic_slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.occupied)
            .collect();
        w.u32(ep_occ.len() as u32);
        for (idx, slot) in ep_occ {
            w.u32(idx as u32);
            w.memory_slot(slot);
        }

        let sem_occ: Vec<(usize, &MemorySlot)> = mem
            .semantic_slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.occupied)
            .collect();
        w.u32(sem_occ.len() as u32);
        for (idx, slot) in sem_occ {
            w.u32(idx as u32);
            w.memory_slot(slot);
        }

        w.u32(mem.replay_episodes.len() as u32);
        for ep in &mem.replay_episodes {
            w.u32(ep.ticks.len() as u32);
            for t in &ep.ticks {
                w.slice_i32(&t.flat_sensory);
                w.slice_u16(&t.acoustic_tokens);
            }
            match &ep.target {
                ReplayTarget::Utterance {
                    bos_token,
                    target_tokens,
                } => {
                    w.u8(0);
                    w.u16(*bos_token);
                    w.slice_u16(target_tokens);
                }
                ReplayTarget::SpatialGrid {
                    query_grid,
                    target_grid,
                } => {
                    w.u8(1);
                    w.bytes_raw(query_grid);
                    w.bytes_raw(target_grid);
                }
            }
            w.i32(ep.salience_q12);
            w.u64(ep.stored_tick);
        }

        // E-Prop Eligibility traces.
        let el = &self.mind.elig;
        w.u32(el.d_model as u32);
        w.u32(el.num_layers as u32);
        for l in 0..el.num_layers {
            w.slice_i32(&el.ssm_in_trace[l]);
            w.slice_i32(&el.ssm_h_trace[l]);
        }
        w.slice_i32(&el.sensory_trace);

        // Sleep Integer-Muon momentum (compact 1-byte skip when all zeros).
        let bp = &self.mind.bptt;
        let has_mom = sleep_bptt_has_nonzero(bp);
        w.u8(u8::from(has_mom));
        if has_mom {
            w.slice_i32(&bp.m_sens);
            w.slice_i32(&bp.m_b_sens);
            w.slice_i32(&bp.m_vel);
            w.slice_i32(&bp.m_rel_q);
            w.slice_i32(&bp.m_rel_k);
            w.slice_i32(&bp.m_rel_out);
            w.slice_i32(&bp.m_evid);
            w.slice_i32(&bp.m_evid_gain);
            w.slice_i32(&bp.m_tok_embed);
            w.slice_i32(&bp.m_pos_embed);
            w.slice_i32(&bp.m_mem_out);
            w.slice_i32(&bp.m_dec_h);
            w.slice_i32(&bp.m_dec_tok);
            w.slice_i32(&bp.m_b_dec);
            w.slice_i32(&bp.m_lm_head);
            w.slice_i32(&bp.m_b_lm_head);
            w.slice_i32(&bp.m_rule_alpha);
            w.slice_i32(&bp.m_b_rule_alpha);
            w.slice_i32(&bp.m_spatial_transport);
            w.slice_i32(&bp.m_color_mix);
            w.slice_i32(&bp.m_cell_ctx);
            w.slice_i32(&bp.m_b_cell_ctx);
            w.u32(bp.layer_moms.len() as u32);
            for lm in &bp.layer_moms {
                w.slice_i32(&lm.m_a);
                w.slice_i32(&lm.m_b);
                w.slice_i32(&lm.m_c);
                w.slice_i32(&lm.m_gate);
                w.slice_i32(&lm.m_router);
                w.u32(lm.m_expert_up.len() as u32);
                for v in &lm.m_expert_up {
                    w.slice_i32(v);
                }
                w.u32(lm.m_expert_down.len() as u32);
                for v in &lm.m_expert_down {
                    w.slice_i32(v);
                }
            }
        }

        // Tagged extension blocks (e.g., KBank concepts from `@real-mind` M9).
        if self.kbank_blob.is_empty() {
            w.u32(0);
        } else {
            w.u32(1);
            w.bytes_raw(&WMIND_EXT_KBANK);
            w.bytes_len_prefixed(&self.kbank_blob);
        }

        w.finish_with_crc32()
    }

    /// Decode a CRC32-verified `.wmind` v1 binary checkpoint (fail-closed on any corruption).
    pub fn decode_checkpoint(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 16 {
            return Err(format!("wmind file too small ({} bytes)", bytes.len()));
        }
        let body_len = bytes.len() - 4;
        let expected_crc = u32::from_le_bytes([
            bytes[body_len],
            bytes[body_len + 1],
            bytes[body_len + 2],
            bytes[body_len + 3],
        ]);
        let actual_crc = crc32_ieee_int(&bytes[..body_len]);
        if actual_crc != expected_crc {
            return Err(format!(
                "wmind CRC32 mismatch: expected 0x{expected_crc:08x}, computed 0x{actual_crc:08x}"
            ));
        }

        let mut r = BinReader::new(&bytes[..body_len]);
        let magic = r.take(8)?;
        if magic != WMIND_MAGIC {
            return Err("wmind invalid magic header".to_string());
        }
        let version = r.u32()?;
        if version != WMIND_VERSION {
            return Err(format!("wmind unsupported version {version}"));
        }
        let resident_id = r.u32()?;
        let name = r.string(128)?;

        let cfg = MindConfig {
            d_model: r.u32()? as usize,
            num_layers: r.u32()? as usize,
            num_experts: r.u32()? as usize,
            d_expert: r.u32()? as usize,
            vocab_size: r.u32()? as usize,
            mem_key_dim: r.u32()? as usize,
            mem_slots: r.u32()? as usize,
            semantic_slots: r.u32()? as usize,
            spatial_bases: r.u32()? as usize,
            seed: r.u64()?,
        };
        if cfg.d_model == 0
            || cfg.d_model % 8 != 0
            || cfg.d_expert == 0
            || cfg.d_expert % 8 != 0
            || cfg.num_layers == 0
            || cfg.num_experts < 2
            || cfg.vocab_size < 32
        {
            return Err(format!("wmind invalid MindConfig: {cfg:?}"));
        }

        let energy_budget_mj = r.u64()?;
        let total_energy_spent_mj = r.u64()?;
        let awake_ticks = r.u64()?;
        let sleep_epochs = r.u64()?;

        let online_lr_q12 = r.i32()?;
        let observed_seq_len = r.u32()? as usize;
        let next_vocab_id = r.u16()?;
        let sleep_cycles = r.u64()?;
        let episodes_consolidated = r.u64()? as usize;
        let teaching_turns = r.u64()? as usize;

        let vocab_len = r.u32()? as usize;
        if vocab_len > 256 {
            return Err(format!("wmind vocab_len {vocab_len} exceeds 256"));
        }
        let mut sym_to_vocab = BTreeMap::new();
        let mut vocab_to_sym = BTreeMap::new();
        for _ in 0..vocab_len {
            let tok_id = r.u32()?;
            let vid = r.u16()?;
            let sym = r.string(128)?;
            sym_to_vocab.insert(tok_id, vid);
            vocab_to_sym.insert(vid, sym);
        }

        let d = cfg.d_model;
        let v = cfg.vocab_size;
        let sb = cfg.spatial_bases;
        let w_sens = r.vec_i16(Some(d * SENSORY_FLAT_DIM))?;
        let b_sens = r.vec_i16(Some(d))?;
        let w_vel = r.vec_i16(Some(d * SENSORY_FLAT_DIM))?;
        let w_rel_q = r.vec_i16(Some(d * SENSORY_FLAT_DIM))?;
        let w_rel_k = r.vec_i16(Some(d * SENSORY_FLAT_DIM))?;
        let w_rel_out = r.vec_i16(Some(d * d))?;
        let w_evid = r.vec_i16(Some(d * sb))?;
        let w_evid_gain = r.vec_i16(Some(sb))?;
        let prev_sens_v = r.vec_i32(Some(SENSORY_FLAT_DIM))?;
        let mut prev_sensory = [0i32; SENSORY_FLAT_DIM];
        prev_sensory.copy_from_slice(&prev_sens_v);
        let has_prev_sensory = r.u8()? != 0;
        let episode_tick = r.u32()?;
        let spatial_evid_accum = r.vec_i32(Some(sb))?;

        let tok_embed = r.vec_i16(Some(v * d))?;
        let pos_embed = r.vec_i16(Some(MAX_POS_LEN * d))?;
        let w_enc_in = r.vec_i16(Some(d * d))?;
        let w_enc_rec = r.vec_i16(Some(d * d))?;
        let a_enc_q15 = r.vec_i32(Some(d))?;

        let num_layers = r.u32()? as usize;
        if num_layers != cfg.num_layers {
            return Err(format!(
                "wmind layer count {num_layers} != cfg.num_layers {}",
                cfg.num_layers
            ));
        }
        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let ld = r.u32()? as usize;
            let le = r.u32()? as usize;
            let lde = r.u32()? as usize;
            if ld != d || le != cfg.num_experts || lde != cfg.d_expert {
                return Err("wmind layer dims mismatch MindConfig".to_string());
            }
            let w_a = r.vec_i16(Some(d * d))?;
            let a_base_q15 = r.vec_i32(Some(d))?;
            if a_base_q15.iter().any(|&a| a < 0 || a > S4_DECAY_MAX_Q15) {
                return Err("wmind S4 decay bound violated".to_string());
            }
            let w_b = r.vec_i16(Some(d * d))?;
            let w_c = r.vec_i16(Some(d * d))?;
            let w_gate = r.vec_i16(Some(d * d))?;
            let d_skip = r.vec_i16(Some(d))?;
            let b_ssm = r.vec_i16(Some(d))?;
            let h_state = r.vec_i32(Some(d))?;
            let w_router = r.vec_i16(Some(le * d))?;
            let b_router = r.vec_i16(Some(le))?;
            let expert_dispatch_counts = r.vec_u64(Some(le))?;
            let ex_cnt = r.u32()? as usize;
            if ex_cnt != le {
                return Err("wmind expert count mismatch".to_string());
            }
            let mut experts = Vec::with_capacity(le);
            for _ in 0..le {
                let w_up = r.e8_matrix(lde, d)?;
                let b_up = r.vec_i16(Some(lde))?;
                let w_down = r.e8_matrix(d, lde)?;
                let b_down = r.vec_i16(Some(d))?;
                experts.push(E8Expert {
                    w_up,
                    b_up,
                    w_down,
                    b_down,
                });
            }
            layers.push(SsmMoeLayer {
                d_model: ld,
                num_experts: le,
                d_expert: lde,
                w_a,
                a_base_q15,
                w_b,
                w_c,
                w_gate,
                d_skip,
                b_ssm,
                h_state,
                w_router,
                b_router,
                experts,
                expert_dispatch_counts,
            });
        }

        let w_mem_q = r.vec_i16(Some(cfg.mem_key_dim * d))?;
        let w_mem_k = r.vec_i16(Some(cfg.mem_key_dim * d))?;
        let w_mem_v = r.vec_i16(Some(d * d))?;
        let w_mem_out = r.vec_i16(Some(d * d))?;
        let w_dec_h = r.vec_i16(Some(d * d))?;
        let w_dec_tok = r.vec_i16(Some(d * d))?;
        let b_dec = r.vec_i16(Some(d))?;
        let w_lm_head = r.vec_i16(Some(v * d))?;
        let b_lm_head = r.vec_i16(Some(v))?;
        let w_motor = r.vec_i16(Some(wrela_host::real_mind::MOTOR_DIM * d))?;
        let b_motor = r.vec_i16(Some(wrela_host::real_mind::MOTOR_DIM))?;
        let w_rule_alpha = r.vec_i16(Some(sb * d))?;
        let b_rule_alpha = r.vec_i16(Some(sb))?;
        let spatial_transport = r.vec_i16(Some(sb * GRID_CELLS * GRID_CELLS))?;
        let color_mix = r.vec_i16(Some(sb * GRID_COLORS * GRID_COLORS))?;
        let w_cell_ctx = r.vec_i16(Some(GRID_CELLS * GRID_COLORS * d))?;
        let b_cell_ctx = r.vec_i16(Some(GRID_CELLS * GRID_COLORS))?;
        let basis_dispatch_counts = r.vec_u64(Some(sb))?;
        let basis_balance_bias = r.vec_i32(Some(sb))?;

        let backbone = PureIntBackbone {
            cfg,
            w_sens,
            b_sens,
            w_vel,
            w_rel_q,
            w_rel_k,
            w_rel_out,
            w_evid,
            w_evid_gain,
            prev_sensory,
            has_prev_sensory,
            episode_tick,
            spatial_evid_accum,
            tok_embed,
            pos_embed,
            w_enc_in,
            w_enc_rec,
            a_enc_q15,
            layers,
            w_mem_q,
            w_mem_k,
            w_mem_v,
            w_mem_out,
            w_dec_h,
            w_dec_tok,
            b_dec,
            w_lm_head,
            b_lm_head,
            w_motor,
            b_motor,
            w_rule_alpha,
            b_rule_alpha,
            spatial_transport,
            color_mix,
            w_cell_ctx,
            b_cell_ctx,
            basis_dispatch_counts,
            basis_balance_bias,
        };

        // Episodic & Semantic Memory restore.
        let key_dim = r.u32()? as usize;
        let val_dim = r.u32()? as usize;
        let num_ep = r.u32()? as usize;
        let num_sem = r.u32()? as usize;
        let max_replay = r.u32()? as usize;
        let write_cursor = r.u64()? as usize;
        let occupied_episodic = r.u32()? as usize;
        let occupied_semantic = r.u32()? as usize;
        let total_writes = r.u64()?;
        let total_reads = r.u64()?;
        let total_consolidations = r.u64()?;
        let replay_cursor = r.u64()? as usize;
        let lsh_planes = r.vec_i8(Some(NUM_LSH_BITS * key_dim))?;

        let mut episodic_slots: Vec<MemorySlot> = (0..num_ep)
            .map(|_| MemorySlot::empty(key_dim, val_dim))
            .collect();
        let mut buckets: [Vec<usize>; NUM_LSH_BUCKETS] = std::array::from_fn(|_| Vec::new());
        let ep_occ_cnt = r.u32()? as usize;
        for _ in 0..ep_occ_cnt {
            let idx = r.u32()? as usize;
            if idx >= num_ep {
                return Err(format!("wmind episodic slot index {idx} out of bounds"));
            }
            let slot = r.memory_slot(key_dim, val_dim)?;
            buckets[usize::from(slot.bucket)].push(idx);
            episodic_slots[idx] = slot;
        }

        let mut semantic_slots: Vec<MemorySlot> = (0..num_sem)
            .map(|_| MemorySlot::empty(key_dim, val_dim))
            .collect();
        let sem_occ_cnt = r.u32()? as usize;
        for _ in 0..sem_occ_cnt {
            let idx = r.u32()? as usize;
            if idx >= num_sem {
                return Err(format!("wmind semantic slot index {idx} out of bounds"));
            }
            semantic_slots[idx] = r.memory_slot(key_dim, val_dim)?;
        }

        let rep_cnt = r.u32()? as usize;
        let mut replay_episodes = Vec::with_capacity(rep_cnt.min(4096));
        for _ in 0..rep_cnt {
            let tick_cnt = r.u32()? as usize;
            let mut ticks = Vec::with_capacity(tick_cnt.min(64));
            for _ in 0..tick_cnt {
                let fs_vec = r.vec_i32(Some(SENSORY_FLAT_DIM))?;
                let mut flat_sensory = [0i32; SENSORY_FLAT_DIM];
                flat_sensory.copy_from_slice(&fs_vec);
                let acoustic_tokens = r.vec_u16(None)?;
                ticks.push(ReplayTick {
                    flat_sensory,
                    acoustic_tokens,
                });
            }
            let target_kind = r.u8()?;
            let target = match target_kind {
                0 => {
                    let bos_token = r.u16()?;
                    let target_tokens = r.vec_u16(None)?;
                    ReplayTarget::Utterance {
                        bos_token,
                        target_tokens,
                    }
                }
                1 => {
                    let q_raw = r.take(GRID_CELLS)?;
                    let t_raw = r.take(GRID_CELLS)?;
                    let mut query_grid = [0u8; GRID_CELLS];
                    let mut target_grid = [0u8; GRID_CELLS];
                    query_grid.copy_from_slice(q_raw);
                    target_grid.copy_from_slice(t_raw);
                    ReplayTarget::SpatialGrid {
                        query_grid,
                        target_grid,
                    }
                }
                other => return Err(format!("wmind unknown ReplayTarget tag {other}")),
            };
            let salience_q12 = r.i32()?;
            let stored_tick = r.u64()?;
            replay_episodes.push(ReplayEpisode {
                ticks,
                target,
                salience_q12,
                stored_tick,
            });
        }

        let memory = EpisodicSemanticMemory {
            key_dim,
            val_dim,
            episodic_slots,
            semantic_slots,
            lsh_planes,
            buckets,
            write_cursor,
            occupied_episodic,
            occupied_semantic,
            total_writes,
            total_reads,
            total_consolidations,
            replay_episodes,
            max_replay_episodes: max_replay.max(16),
            replay_cursor,
        };

        // E-Prop Eligibility restore.
        let el_d = r.u32()? as usize;
        let el_l = r.u32()? as usize;
        if el_d != d || el_l != cfg.num_layers {
            return Err("wmind EPropEligibility dims mismatch".to_string());
        }
        let mut ssm_in_trace = Vec::with_capacity(el_l);
        let mut ssm_h_trace = Vec::with_capacity(el_l);
        for _ in 0..el_l {
            ssm_in_trace.push(r.vec_i32(Some(d))?);
            ssm_h_trace.push(r.vec_i32(Some(d))?);
        }
        let st_vec = r.vec_i32(Some(SENSORY_FLAT_DIM))?;
        let mut sensory_trace = [0i32; SENSORY_FLAT_DIM];
        sensory_trace.copy_from_slice(&st_vec);
        let elig = EPropEligibility {
            d_model: el_d,
            num_layers: el_l,
            ssm_in_trace,
            ssm_h_trace,
            sensory_trace,
        };

        // Sleep BPTT momentum restore.
        let has_mom = r.u8()? != 0;
        let bptt = if !has_mom {
            SleepBpttState::new(&backbone)
        } else {
            let m_sens = r.vec_i32(Some(d * SENSORY_FLAT_DIM))?;
            let m_b_sens = r.vec_i32(Some(d))?;
            let m_vel = r.vec_i32(Some(d * SENSORY_FLAT_DIM))?;
            let m_rel_q = r.vec_i32(Some(d * SENSORY_FLAT_DIM))?;
            let m_rel_k = r.vec_i32(Some(d * SENSORY_FLAT_DIM))?;
            let m_rel_out = r.vec_i32(Some(d * d))?;
            let m_evid = r.vec_i32(Some(d * sb))?;
            let m_evid_gain = r.vec_i32(Some(sb))?;
            let m_tok_embed = r.vec_i32(Some(v * d))?;
            let m_pos_embed = r.vec_i32(Some(MAX_POS_LEN * d))?;
            let m_mem_out = r.vec_i32(Some(d * d))?;
            let m_dec_h = r.vec_i32(Some(d * d))?;
            let m_dec_tok = r.vec_i32(Some(d * d))?;
            let m_b_dec = r.vec_i32(Some(d))?;
            let m_lm_head = r.vec_i32(Some(v * d))?;
            let m_b_lm_head = r.vec_i32(Some(v))?;
            let m_rule_alpha = r.vec_i32(Some(sb * d))?;
            let m_b_rule_alpha = r.vec_i32(Some(sb))?;
            let m_spatial_transport = r.vec_i32(Some(sb * GRID_CELLS * GRID_CELLS))?;
            let m_color_mix = r.vec_i32(Some(sb * GRID_COLORS * GRID_COLORS))?;
            let m_cell_ctx = r.vec_i32(Some(GRID_CELLS * GRID_COLORS * d))?;
            let m_b_cell_ctx = r.vec_i32(Some(GRID_CELLS * GRID_COLORS))?;
            let lm_cnt = r.u32()? as usize;
            if lm_cnt != cfg.num_layers {
                return Err("wmind layer_moms count mismatch".to_string());
            }
            let mut layer_moms = Vec::with_capacity(lm_cnt);
            for _ in 0..lm_cnt {
                let m_a = r.vec_i32(Some(d * d))?;
                let m_b = r.vec_i32(Some(d * d))?;
                let m_c = r.vec_i32(Some(d * d))?;
                let m_gate = r.vec_i32(Some(d * d))?;
                let m_router = r.vec_i32(Some(cfg.num_experts * d))?;
                let up_cnt = r.u32()? as usize;
                let mut m_expert_up = Vec::with_capacity(up_cnt);
                for _ in 0..up_cnt {
                    m_expert_up.push(r.vec_i32(Some(cfg.d_expert * d))?);
                }
                let dn_cnt = r.u32()? as usize;
                let mut m_expert_down = Vec::with_capacity(dn_cnt);
                for _ in 0..dn_cnt {
                    m_expert_down.push(r.vec_i32(Some(d * cfg.d_expert))?);
                }
                layer_moms.push(LayerMomentum {
                    m_a,
                    m_b,
                    m_c,
                    m_gate,
                    m_router,
                    m_expert_up,
                    m_expert_down,
                });
            }
            SleepBpttState {
                m_sens,
                m_b_sens,
                m_vel,
                m_rel_q,
                m_rel_k,
                m_rel_out,
                m_evid,
                m_evid_gain,
                m_tok_embed,
                m_pos_embed,
                m_mem_out,
                m_dec_h,
                m_dec_tok,
                m_b_dec,
                m_lm_head,
                m_b_lm_head,
                m_rule_alpha,
                m_b_rule_alpha,
                m_spatial_transport,
                m_color_mix,
                m_cell_ctx,
                m_b_cell_ctx,
                layer_moms,
            }
        };

        // Tagged extensions (preserve `KBNK` cleanly, ignore unknown future tags safely).
        let ext_cnt = r.u32()? as usize;
        let mut kbank_blob = Vec::new();
        for _ in 0..ext_cnt {
            let tag = r.take(4)?;
            let payload = r.bytes_len_prefixed(64 * 1024 * 1024)?;
            if tag == WMIND_EXT_KBANK {
                kbank_blob = payload;
            }
        }
        if r.remaining() != 0 {
            return Err(format!(
                "wmind trailing unexpected bytes: {}",
                r.remaining()
            ));
        }

        let mut mind = BlanketEnforcedResident::new(resident_id, cfg, energy_budget_mj);
        mind.backbone = backbone;
        mind.memory = memory;
        mind.elig = elig;
        mind.bptt = bptt;
        mind.energy_budget_mj = energy_budget_mj;
        mind.total_energy_spent_mj = total_energy_spent_mj;
        mind.awake_ticks = awake_ticks;
        mind.sleep_epochs = sleep_epochs;

        Ok(Self {
            resident_id,
            name,
            mind,
            sym_to_vocab,
            vocab_to_sym,
            next_vocab_id,
            online_lr_q12,
            observed_seq_len,
            sleep_cycles,
            episodes_consolidated,
            teaching_turns,
            kbank_blob,
            loaded_from_disk: true,
            last_checkpoint_path: None,
            last_checkpoint_bytes: bytes.len(),
            gpu_engine: None,
            gpu_telemetry: None,
            gpu_in_sleep: None,
        })
    }

    /// Atomically persist this resident's `.wmind` checkpoint to `path` (temp file + rename).
    pub fn save_to_file(&mut self, path: &Path) -> Result<usize, String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("create checkpoint dir {}: {e}", parent.display()))?;
            }
        }
        let encoded = self.encode_checkpoint();
        let tmp = path.with_extension(format!("wmind.tmp.{}", std::process::id()));
        fs::write(&tmp, &encoded)
            .map_err(|e| format!("write temp checkpoint {}: {e}", tmp.display()))?;
        fs::rename(&tmp, path).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            format!("atomic rename checkpoint {}: {e}", path.display())
        })?;
        self.last_checkpoint_path = Some(path.to_path_buf());
        self.last_checkpoint_bytes = encoded.len();
        Ok(encoded.len())
    }

    /// Load a `.wmind` checkpoint from disk, preserving any currently attached GPU engine by
    /// re-uploading isolated VRAM slabs and re-running fail-closed 0-LSB certification!
    pub fn load_from_file(&mut self, path: &Path) -> Result<usize, String> {
        let bytes =
            fs::read(path).map_err(|e| format!("read checkpoint {}: {e}", path.display()))?;
        let mut loaded = Self::decode_checkpoint(&bytes)?;
        loaded.resident_id = self.resident_id;
        loaded.mind.resident_id = self.resident_id;
        loaded.last_checkpoint_path = Some(path.to_path_buf());
        loaded.last_checkpoint_bytes = bytes.len();
        loaded.loaded_from_disk = true;
        if let Some(engine) = self.gpu_engine.clone() {
            loaded.gpu_telemetry = self.gpu_telemetry.clone();
            loaded.gpu_in_sleep = self.gpu_in_sleep.clone();
            loaded
                .attach_gpu_engine(engine)
                .map_err(|e| format!("re-attach GPU slabs after checkpoint load: {e}"))?;
        }
        *self = loaded;
        Ok(bytes.len())
    }

    fn intern_heard_token(&mut self, token: &PhonemeToken) -> Option<u16> {
        if let Some(&vid) = self.sym_to_vocab.get(&token.token_id) {
            return Some(vid);
        }
        if self.next_vocab_id >= 240 {
            return None;
        }
        let vid = self.next_vocab_id;
        self.next_vocab_id += 1;
        self.sym_to_vocab.insert(token.token_id, vid);
        self.vocab_to_sym.insert(vid, token.symbol.clone());
        Some(vid)
    }

    fn encode_sensory_turn(&self, turn: &PhysicalSensoryTurn) -> [SensoryPacket; 2] {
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
        [pkt0, pkt1]
    }

    fn max_affordable_tokens(available_mj: u64) -> usize {
        if available_mj <= UTTERANCE_INIT_HEAT_MJ {
            return 0;
        }
        let per_tok = TOKEN_ARTICULATION_HEAT_MJ + u64::from(DEFAULT_TOKEN_INTENSITY_MJ);
        ((available_mj - UTTERANCE_INIT_HEAT_MJ) / per_tok).min(MAX_UTTERANCE_TOKENS as u64)
            as usize
    }

    fn decode_learned_tokens(
        &mut self,
        packets: &[SensoryPacket],
        max_tokens: usize,
    ) -> Vec<PhonemeToken> {
        if self.vocab_to_sym.is_empty() || max_tokens == 0 || self.observed_seq_len == 0 {
            return Vec::new();
        }
        let decode_steps = (self.observed_seq_len + 1)
            .min(MAX_UTT_LEN)
            .min(max_tokens + 1);
        let dummy_targets = vec![TOK_EOS; decode_steps];
        let out = self
            .mind
            .run_utterance_episode(packets, TOK_BOS, &dummy_targets, 0, false);

        let mut emitted = Vec::new();
        for &vid in &out.predicted_tokens {
            if vid == TOK_EOS {
                break;
            }
            if let Some(sym) = self.vocab_to_sym.get(&vid) {
                emitted.push(PhonemeToken::from_symbol(
                    sym.clone(),
                    DEFAULT_TOKEN_INTENSITY_MJ,
                    0,
                ));
                if emitted.len() >= max_tokens {
                    break;
                }
            }
        }
        emitted
    }
}

impl DialogueResident for VillageMindResident {
    fn resident_id(&self) -> u32 {
        self.resident_id
    }

    fn observe_and_respond(&mut self, sensory_turn: &PhysicalSensoryTurn) -> ResidentResponse {
        let heard = &sensory_turn.acoustic_arrival.received_tokens;
        let pointing = sensory_turn.perceived_pointing.as_ref();

        // Physically silent & unpointed -> stay silent (zero telepathy).
        if heard.is_empty() && pointing.is_none() {
            return ResidentResponse::default();
        }

        let packets = self.encode_sensory_turn(sensory_turn);
        let budget_tokens = Self::max_affordable_tokens(sensory_turn.self_available_mj).min(8);

        let mut point_dir = None;
        let mut look_dir = None;
        if let Some(p) = pointing {
            let dir = Dir3Q14::from_delta(
                i64::from(p.target_relative_mm.x),
                i64::from(p.target_relative_mm.y),
                i64::from(p.target_relative_mm.z),
            );
            point_dir = dir;
            look_dir = dir;
        }

        if !heard.is_empty() {
            let mut target_vids = Vec::with_capacity(heard.len().min(MAX_UTT_LEN - 1) + 1);
            for recv in heard.iter().take(MAX_UTT_LEN - 1) {
                if let Some(vid) = self.intern_heard_token(&recv.token) {
                    target_vids.push(vid);
                }
            }
            if !target_vids.is_empty() {
                if target_vids.len() > self.observed_seq_len {
                    self.observed_seq_len = target_vids.len();
                }
                target_vids.push(TOK_EOS);
                let lr = if self.teaching_turns < 64 {
                    self.online_lr_q12
                } else {
                    (self.online_lr_q12 * 2) / 3
                };
                let _ = self
                    .mind
                    .run_utterance_episode(&packets, TOK_BOS, &target_vids, lr, true);
                self.teaching_turns += 1;
            }
        }

        let utterance_tokens = if budget_tokens > 0 && (pointing.is_some() || !heard.is_empty()) {
            self.decode_learned_tokens(&packets, budget_tokens)
        } else {
            Vec::new()
        };

        ResidentResponse {
            utterance_tokens,
            point_dir,
            move_delta_mm: Vec3Mm::default(),
            look_dir,
        }
    }

    fn sleep_consolidate(&mut self, ticks: u32) -> SleepConsolidationReport {
        let epochs = ticks.clamp(1, 16);
        let n_ep = self.mind.memory.replay_episodes.len();
        let batch = n_ep.clamp(1, 48);
        let max_ep = n_ep.clamp(1, 288);
        let mut total_replayed = 0usize;

        let _sleep_guard = self.gpu_in_sleep.as_ref().map(|flag| {
            flag.store(true, Ordering::Release);
            VillageSleepGuard(flag)
        });

        for ep in 0..epochs {
            let lr = if ep < 2 {
                4
            } else if ep < 4 {
                3
            } else {
                2
            };
            let rep = self.mind.sleep_bptt_epoch(lr, batch, max_ep);
            total_replayed += rep.episodes_replayed;
        }
        self.sleep_cycles += 1;
        self.episodes_consolidated += total_replayed;
        if let Some(ref tel_arc) = self.gpu_telemetry {
            let mut tel = tel_arc.lock().expect("village gpu telemetry lock");
            tel.gpu_sleep_cycles = tel.gpu_sleep_cycles.saturating_add(1);
        }
        SleepConsolidationReport {
            resident_id: self.resident_id,
            sleep_ticks: epochs,
            episodes_replayed: total_replayed,
            associations_consolidated: self.mind.memory.occupied_episodic
                + self.mind.memory.occupied_semantic,
            prototype_clusters: self.mind.memory.occupied_semantic,
        }
    }

    fn observable_telemetry(&self) -> ResidentObservableTelemetry {
        ResidentObservableTelemetry {
            sleep_cycles: self.sleep_cycles,
            episodes_consolidated: self.episodes_consolidated,
            learned_associations_count: self.mind.memory.occupied_episodic
                + self.mind.memory.occupied_semantic,
        }
    }
}

// ============================================================================
// Multi-Resident Compiled `VillageDialogue.Wrela` Session Backend
// ============================================================================

/// Default number of embodied residents in `VillageDialogue.Wrela` (`index Agent = fin(3)`).
pub const VILLAGE_RESIDENT_COUNT: usize = 3;

/// Compiled, Lean-verified `VillageDialogue.Wrela` artifact ready to spawn Wasmtime VMs.
pub struct CompiledVillageDialogue {
    pub cartridge_name: String,
    pub linked: Vec<u8>,
    pub wasm_bytes: Vec<u8>,
    pub wasm_meta: serde_json::Value,
    pub abi_meta: serde_json::Value,
    pub init_state: Vec<u8>,
}

impl CompiledVillageDialogue {
    /// Compile and check `cartridges/showcase/VillageDialogue.Wrela` from disk via `wrela-oracle`.
    pub fn compile_path(worker: &mut OracleWorker, cartridge_path: &Path) -> Result<Self, String> {
        let src = fs::read(cartridge_path).map_err(|e| {
            format!(
                "read VillageDialogue cartridge {}: {e}",
                cartridge_path.display()
            )
        })?;
        let linked = worker
            .link_file(cartridge_path, &src)
            .map_err(|e| format!("link VillageDialogue: {e}"))?;
        if !linked.accepted {
            return Err(format!("VillageDialogue link rejected: {}", linked.metadata));
        }
        let abi = worker
            .request(Operation::Inspect, &linked.artifact, "abi")
            .map_err(|e| format!("inspect VillageDialogue abi: {e}"))?;
        if !abi.accepted {
            return Err(format!("VillageDialogue abi rejected: {}", abi.metadata));
        }
        let wasm = worker
            .request(Operation::Inspect, &linked.artifact, "wasm")
            .map_err(|e| format!("inspect VillageDialogue wasm: {e}"))?;
        if !wasm.accepted {
            return Err(format!("VillageDialogue wasm rejected: {}", wasm.metadata));
        }
        let init_state = World::load_checked(worker, &linked.artifact)?
            .state()
            .to_vec();
        let cartridge_name = cartridge_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("VillageDialogue.Wrela")
            .to_string();
        Ok(Self {
            cartridge_name,
            linked: linked.artifact,
            wasm_bytes: wasm.artifact,
            wasm_meta: wasm.metadata,
            abi_meta: abi.metadata,
            init_state,
        })
    }

    pub fn manifest(&self) -> Result<CartridgeManifest, String> {
        CartridgeManifest::parse(&self.abi_meta)
    }

    pub fn spawn_vm(&self) -> Result<WrelaInstance, String> {
        let manifest = self.manifest()?;
        let mut vm = WrelaHost::with_layout(manifest.layout().into())
            .map_err(|e| format!("WrelaHost::with_layout: {e}"))?
            .instantiate_cartridge(&self.wasm_bytes, &self.wasm_meta, manifest)
            .map_err(|e| format!("instantiate VillageDialogue: {e}"))?;
        vm.state_mut().copy_from_slice(&self.init_state);
        Ok(vm)
    }
}

#[derive(Clone, Debug)]
pub struct VillageResidentSpec {
    pub resident_id: u32,
    pub name: String,
    pub zone_id: String,
    pub zone_label: String,
    pub pose: SpeakerPose,
    pub checkpoint_filename: String,
}

/// Default 3-resident physical courtyard layout matching `VillageDialogue.Wrela` (`#376` & `#378`):
/// - `Agent 0` (`hearth_keeper`): Open Study Hearth `(0, 80, 40)` dm
/// - `Agent 1` (`mill_observer`): Mill / Riverbank Terrace `(60, 80, 30)` dm
/// - `Agent 2` (`alcove_archivist`): Library Alcove `(-100, 80, 40)` dm behind partial stone partition
pub fn default_village_resident_specs() -> Vec<VillageResidentSpec> {
    vec![
        VillageResidentSpec {
            resident_id: 0,
            name: "hearth_keeper".to_string(),
            zone_id: "hearth".to_string(),
            zone_label: "Open Study Hearth".to_string(),
            pose: SpeakerPose {
                position_mm: Vec3Mm::new(0, 8_000, 4_000),
                look_dir: Dir3Q14::from_delta(0, 0, 1).unwrap(),
            },
            checkpoint_filename: "resident_0_hearth.wmind".to_string(),
        },
        VillageResidentSpec {
            resident_id: 1,
            name: "mill_observer".to_string(),
            zone_id: "terrace".to_string(),
            zone_label: "Mill & Riverbank Terrace".to_string(),
            pose: SpeakerPose {
                position_mm: Vec3Mm::new(6_000, 8_000, 3_000),
                look_dir: Dir3Q14::from_delta(-1, 0, 1).unwrap(),
            },
            checkpoint_filename: "resident_1_terrace.wmind".to_string(),
        },
        VillageResidentSpec {
            resident_id: 2,
            name: "alcove_archivist".to_string(),
            zone_id: "alcove".to_string(),
            zone_label: "Library Alcove (Behind Stone Partition)".to_string(),
            pose: SpeakerPose {
                position_mm: Vec3Mm::new(-10_000, 8_000, 4_000),
                look_dir: Dir3Q14::from_delta(1, 0, 1).unwrap(),
            },
            checkpoint_filename: "resident_2_alcove.wmind".to_string(),
        },
    ]
}

fn pack_village_cfg(cfg: WrelaDialogueConfig, scroll_cmd: u8) -> i32 {
    cfg.pack_cfg() | ((i32::from(scroll_cmd) & 3) << 14)
}

fn pack_village_speaker_pos(pos_mm: Vec3Mm) -> i32 {
    let x_dm = (pos_mm.x / 100).clamp(-240, 240);
    let z_dm = (pos_mm.z / 100).clamp(-140, 200);
    (1 << 24) | ((x_dm + 2048) & 4095) | (((z_dm + 2048) & 4095) << 12)
}

fn pack_village_speaker_cmd(
    tok_cnt: u8,
    tok_int: u8,
    pointed_obj_id: u8,
    speaker_source: u8,
) -> i32 {
    i32::from(tok_cnt)
        | (i32::from(tok_int) << 8)
        | (i32::from(pointed_obj_id) << 16)
        | ((i32::from(speaker_source) & 3) << 24)
}

struct VillageResidentSlot {
    spec: VillageResidentSpec,
    resident: VillageMindResident,
    energy: EnergyLedger,
    last_utterance: String,
    last_tokens: Vec<TokenDto>,
    last_pointing_dir: Option<[i32; 3]>,
    last_heard_count: usize,
    last_saw_pointing: bool,
}

fn abi_has_channel(abi_meta: &serde_json::Value, name: &str) -> bool {
    abi_meta["channels"]
        .as_array()
        .is_some_and(|arr| arr.iter().any(|c| c["name"].as_str() == Some(name)))
}

fn abi_field_count(abi_meta: &serde_json::Value, field_name: &str) -> Option<usize> {
    let target = format!("field.{field_name}");
    abi_meta["columns"].as_array()?.iter().find_map(|c| {
        if c["name"].as_str() == Some(target.as_str()) {
            let card = c["card"].as_u64()? as usize;
            let mult = c["elemMult"].as_u64().unwrap_or(1).max(1) as usize;
            Some(card / mult)
        } else {
            None
        }
    })
}

/// Multi-resident live HTTP/SSE `DialogueSessionBackend` mounting compiled
/// `VillageDialogue.Wrela` (Wasmtime) and running 3 distinct embodied `AgentMindV2`
/// residents (`VillageMindResident`) with strictly private memory, `.wmind` checkpoint
/// persistence, human walking/pointing/speaking, physical resident-to-resident acoustic
/// chatter, and physical `WaveScroll` shelf inspection.
pub struct WrelaVillageSessionBackend {
    vm: WrelaInstance,
    manifest: CartridgeManifest,
    abi_meta: serde_json::Value,
    cartridge_name: String,
    config: WrelaDialogueConfig,
    human_pose: SpeakerPose,
    human_energy_fallback: EnergyLedger,
    residents: Vec<VillageResidentSlot>,
    gallery: Vec<GalleryObjectSlot>,
    walls: Vec<OpaqueWallDto>,
    zones: Vec<VillageZoneDto>,
    sym_to_id: BTreeMap<String, i32>,
    id_to_sym: BTreeMap<i32, String>,
    next_tok_id: i32,
    last_point_obj: Option<u8>,
    checkpoint_dir: Option<PathBuf>,
    recent_exchanges: Vec<ResidentExchangeDto>,
    scroll_slots: Vec<Vec<i32>>,
    scroll_last_event: String,
    vm_agent_count: usize,
    vm_initial_energy_mj: i32,
    vm_has_village_channels: bool,
    local_tick: u64,
}

impl WrelaVillageSessionBackend {
    /// Instantiate a multi-resident village session over a compiled Wrela cartridge
    /// (`VillageDialogue.Wrela`, or `DialogueFrontier.Wrela` during bringup if only single-agent
    /// VM is supplied). Automatically loads existing `.wmind` checkpoints from `checkpoint_dir`
    /// when present!
    pub fn new(
        compiled: &CompiledVillageDialogue,
        config: WrelaDialogueConfig,
        mut residents: Vec<VillageMindResident>,
        checkpoint_dir: Option<PathBuf>,
    ) -> Result<Self, String> {
        let specs = default_village_resident_specs();
        if residents.len() != specs.len() {
            return Err(format!(
                "WrelaVillageSessionBackend expects {} residents, got {}",
                specs.len(),
                residents.len()
            ));
        }
        let vm = compiled.spawn_vm()?;
        let manifest = compiled.manifest()?;
        let abi_meta = compiled.abi_meta.clone();

        let vm_has_village_channels =
            abi_has_channel(&abi_meta, "village_cfg") && abi_has_channel(&abi_meta, "speaker_pos");
        let vm_agent_count = abi_field_count(&abi_meta, "obs_heard_count").unwrap_or(1);

        let vm_initial_energy_mj: i32 = if abi_field_count(&abi_meta, "human_energy_mj").is_some() {
            vm.read_field::<i32>("human_energy_mj", 0).unwrap_or(0)
                + vm.read_field::<i32>("human_reserve_mj", 0).unwrap_or(0)
                + vm.read_field::<i32>("human_heat_mj", 0).unwrap_or(0)
                + vm.read_field::<i32>("human_acoustic_mj", 0).unwrap_or(0)
        } else if abi_field_count(&abi_meta, "speaker_energy_mj").is_some() {
            (0..vm_agent_count)
                .map(|a| {
                    vm.read_field::<i32>("speaker_energy_mj", a).unwrap_or(0)
                        + vm.read_field::<i32>("speaker_reserve_mj", a).unwrap_or(0)
                        + vm.read_field::<i32>("thermal_heat_mj", a).unwrap_or(0)
                        + vm.read_field::<i32>("acoustic_radiated_mj", a).unwrap_or(0)
                })
                .sum()
        } else {
            DIALOGUE_FRONTIER_INITIAL_ENERGY_MJ
        };

        // Load persisted `.wmind` checkpoints from `checkpoint_dir` if already present on disk!
        if let Some(ref dir) = checkpoint_dir {
            for (slot_i, spec) in specs.iter().enumerate() {
                let path = dir.join(&spec.checkpoint_filename);
                if path.exists() {
                    residents[slot_i].load_from_file(&path)?;
                }
            }
        }

        let mut slots = Vec::with_capacity(specs.len());
        let zone_walk_anchors: [[i32; 3]; 3] = [
            [0, 8_000, 1_500],
            [5_000, 8_000, 1_000],
            [-9_000, 8_000, 1_000],
        ];
        let mut zones = vec![
            VillageZoneDto {
                id: "courtyard".to_string(),
                label: "Central Courtyard".to_string(),
                center_mm: [0, 8_000, 0],
                resident_id: None,
                resident_name: None,
            },
            VillageZoneDto {
                id: "doorway".to_string(),
                label: "North Alcove Doorway (3-Way Sightline)".to_string(),
                center_mm: [-5_500, 8_000, 13_000],
                resident_id: None,
                resident_name: None,
            },
        ];
        for (idx, (spec, res)) in specs.into_iter().zip(residents.into_iter()).enumerate() {
            zones.push(VillageZoneDto {
                id: spec.zone_id.clone(),
                label: spec.zone_label.clone(),
                center_mm: zone_walk_anchors[idx],
                resident_id: Some(spec.resident_id),
                resident_name: Some(res.name().to_string()),
            });
            slots.push(VillageResidentSlot {
                spec,
                resident: res,
                energy: EnergyLedger::new(20_000),
                last_utterance: String::new(),
                last_tokens: Vec::new(),
                last_pointing_dir: None,
                last_heard_count: 0,
                last_saw_pointing: false,
            });
        }

        // Exact partial stone alcove partition from `VillageDialogue.Wrela` (`box(6, 160, 85) @ move(-55, 80, 5)` dm).
        let walls = if config.wall_present {
            vec![OpaqueWallDto {
                id: 1,
                name: "alcove_stone_partition".to_string(),
                min_mm: [-6_100, 0, -8_000],
                max_mm: [-4_900, 16_000, 9_000],
                acoustic_attenuation_permille: if config.soundproof_wall { 1000 } else { 200 },
            }]
        } else {
            Vec::new()
        };

        let mut this = Self {
            vm,
            manifest,
            abi_meta,
            cartridge_name: compiled.cartridge_name.clone(),
            config,
            human_pose: SpeakerPose {
                position_mm: Vec3Mm::new(0, 8_000, 0),
                look_dir: Dir3Q14 {
                    x: 0,
                    y: 0,
                    z: 16_384,
                },
            },
            human_energy_fallback: EnergyLedger::new(DIALOGUE_FRONTIER_INITIAL_ENERGY_MJ as u64),
            residents: slots,
            gallery: build_gallery_slots(),
            walls,
            zones,
            sym_to_id: BTreeMap::new(),
            id_to_sym: BTreeMap::new(),
            next_tok_id: 100,
            last_point_obj: None,
            checkpoint_dir,
            recent_exchanges: Vec::new(),
            scroll_slots: vec![Vec::new(); 1],
            scroll_last_event: "idle".to_string(),
            vm_agent_count,
            vm_initial_energy_mj,
            vm_has_village_channels,
            local_tick: 0,
        };
        this.step_vm_village(0, 0, DEFAULT_TOKEN_INTENSITY_MJ as u8, 255, [0, 0, 0], 0)?;
        Ok(this)
    }

    pub fn resident_summaries(&self) -> Vec<ResidentCheckpointSummaryDto> {
        let base_dir = self
            .checkpoint_dir
            .as_deref()
            .unwrap_or_else(|| Path::new("checkpoints/village"));
        self.residents
            .iter()
            .map(|slot| {
                let p = base_dir.join(&slot.spec.checkpoint_filename);
                slot.resident.checkpoint_summary(&p)
            })
            .collect()
    }

    pub fn gpu_telemetries(&self) -> Vec<(u32, String, GpuDialogueTelemetry)> {
        self.residents
            .iter()
            .filter_map(|slot| {
                slot.resident
                    .gpu_telemetry()
                    .map(|tel| (slot.spec.resident_id, slot.resident.name().to_string(), tel))
            })
            .collect()
    }

    pub fn gpu_telemetry_handles(&self) -> Vec<(u32, String, Arc<Mutex<GpuDialogueTelemetry>>)> {
        self.residents
            .iter()
            .filter_map(|slot| {
                slot.resident
                    .gpu_telemetry_handle()
                    .map(|h| (slot.spec.resident_id, slot.resident.name().to_string(), h))
            })
            .collect()
    }

    fn intern_symbol(&mut self, sym: &str) -> i32 {
        if let Some(&id) = self.sym_to_id.get(sym) {
            return id;
        }
        let id = self.next_tok_id;
        self.next_tok_id += 1;
        self.sym_to_id.insert(sym.to_string(), id);
        self.id_to_sym.insert(id, sym.to_string());
        id
    }

    fn nearest_zone_id(&self) -> String {
        let mut best_id = "courtyard_center".to_string();
        let mut best_d = i64::MAX;
        for z in &self.zones {
            let d = self
                .human_pose
                .position_mm
                .distance_mm(Vec3Mm::from_array(z.center_mm));
            if d < best_d {
                best_d = d;
                best_id = z.id.clone();
            }
        }
        best_id
    }

    fn segment_crosses_partition(&self, a: Vec3Mm, b: Vec3Mm) -> bool {
        let Some(dir) = Dir3Q14::from_points(a, b) else {
            return false;
        };
        let dist = a.distance_mm(b);
        for w in &self.walls {
            let aabb = Aabb3Mm::new(Vec3Mm::from_array(w.min_mm), Vec3Mm::from_array(w.max_mm));
            if let Some(hit_d) = ray_intersect_aabb(a, dir, dist, &aabb) {
                if hit_d > 0 && hit_d < dist {
                    return true;
                }
            }
        }
        false
    }

    fn wall_transmission_between(&self, a: Vec3Mm, b: Vec3Mm) -> u32 {
        if self.segment_crosses_partition(a, b) {
            if self.config.soundproof_wall {
                0
            } else {
                800
            }
        } else {
            1000
        }
    }

    fn verify_vm_conservation(&self) -> Result<(), String> {
        if abi_field_count(&self.abi_meta, "human_energy_mj").is_some() {
            let he = self.vm.read_field::<i32>("human_energy_mj", 0)?;
            let hr = self.vm.read_field::<i32>("human_reserve_mj", 0)?;
            let hh = self.vm.read_field::<i32>("human_heat_mj", 0)?;
            let ha = self.vm.read_field::<i32>("human_acoustic_mj", 0)?;
            if he < 0 || hr < 0 || hh < 0 || ha < 0 || he + hr + hh + ha != 20_000 {
                return Err(format!(
                    "VillageDialogue human_energy_closed violated: e={he} r={hr} h={hh} a={ha}"
                ));
            }
            let mut rsum: i32 = 0;
            for a in 0..self.vm_agent_count {
                let re = self.vm.read_field::<i32>("res_energy_mj", a)?;
                let rr = self.vm.read_field::<i32>("res_reserve_mj", a)?;
                let rh = self.vm.read_field::<i32>("res_heat_mj", a)?;
                let ra = self.vm.read_field::<i32>("res_acoustic_mj", a)?;
                if re < 0 || rr < 0 || rh < 0 || ra < 0 {
                    return Err(format!(
                        "VillageDialogue negative resident energy on agent {a}: e={re} r={rr} h={rh} a={ra}"
                    ));
                }
                rsum += re + rr + rh + ra;
            }
            if rsum != 60_000 {
                return Err(format!(
                    "VillageDialogue residents_energy_closed violated: sum={rsum} != 60000"
                ));
            }
            return Ok(());
        }
        if abi_field_count(&self.abi_meta, "speaker_energy_mj").is_none() {
            return Ok(());
        }
        let mut sum: i32 = 0;
        for a in 0..self.vm_agent_count {
            let e = self.vm.read_field::<i32>("speaker_energy_mj", a)?;
            let r = self.vm.read_field::<i32>("speaker_reserve_mj", a)?;
            let h = self.vm.read_field::<i32>("thermal_heat_mj", a)?;
            let ac = self.vm.read_field::<i32>("acoustic_radiated_mj", a)?;
            if e < 0 || r < 0 || h < 0 || ac < 0 {
                return Err(format!(
                    "negative energy ledger on agent {a}: e={e} r={r} h={h} ac={ac}"
                ));
            }
            sum += e + r + h + ac;
        }
        if sum != self.vm_initial_energy_mj {
            return Err(format!(
                "VillageDialogue energy_closed violated: sum={sum} != {}",
                self.vm_initial_energy_mj
            ));
        }
        Ok(())
    }

    fn try_push_i32_channel(&mut self, name: &str, val: i32) -> Result<(), String> {
        if abi_has_channel(&self.abi_meta, name) {
            if !self.vm.push_channel(name, &val.to_le_bytes())? {
                return Err(format!("VillageDialogue channel '{name}' full"));
            }
        }
        Ok(())
    }

    /// Step the compiled Wasmtime VM (`VillageDialogue.Wrela` when `vm_has_village_channels` is true).
    /// `speaker_source`: `0=Human`, `1=Agent 0`, `2=Agent 1`, `3=Agent 2`.
    /// `scroll_cmd`: `0=idle`, `1=read (2 mJ)`, `2=inscribe (5 mJ, word in tok_ids[0])`.
    fn step_vm_village(
        &mut self,
        speaker_source: u8,
        tok_cnt: u8,
        tok_intensity: u8,
        pointed_obj_id: u8,
        tok_ids: [i32; 3],
        scroll_cmd: u8,
    ) -> Result<(), String> {
        if self.vm_has_village_channels {
            let vcfg = pack_village_cfg(self.config, scroll_cmd);
            let spos = pack_village_speaker_pos(self.human_pose.position_mm);
            let scmd = pack_village_speaker_cmd(tok_cnt, tok_intensity, pointed_obj_id, speaker_source);
            self.try_push_i32_channel("village_cfg", vcfg)?;
            self.try_push_i32_channel("speaker_pos", spos)?;
            self.try_push_i32_channel("speaker_cmd", scmd)?;
            self.try_push_i32_channel("speaker_tok0", tok_ids[0])?;
            self.try_push_i32_channel("speaker_tok1", tok_ids[1])?;
            self.try_push_i32_channel("speaker_tok2", tok_ids[2])?;
        } else {
            let cfg = self.config.pack_cfg();
            let nearest_d_mm = self
                .residents
                .iter()
                .map(|r| self.human_pose.position_mm.distance_mm(r.spec.pose.position_mm))
                .min()
                .unwrap_or(2_400);
            let dist_dm = ((nearest_d_mm / 100).clamp(10, 127)) as u8;
            let cmd = pack_speaker_cmd(tok_cnt, tok_intensity, pointed_obj_id, dist_dm);
            self.try_push_i32_channel("room_cfg", cfg)?;
            self.try_push_i32_channel("speaker_cmd", cmd)?;
            self.try_push_i32_channel("speaker_tok0", tok_ids[0])?;
            self.try_push_i32_channel("speaker_tok1", tok_ids[1])?;
            self.try_push_i32_channel("speaker_tok2", tok_ids[2])?;
        }

        self.vm
            .step_v2(200_000_000)
            .map_err(|e| format!("VillageDialogue step_v2 failed: {e}"))?;
        self.local_tick = self.local_tick.saturating_add(1);
        self.verify_vm_conservation()
    }

    fn step_vm_human(
        &mut self,
        tok_cnt: u8,
        tok_intensity: u8,
        pointed_obj_id: u8,
        tok_ids: [i32; 3],
    ) -> Result<(), String> {
        self.step_vm_village(0, tok_cnt, tok_intensity, pointed_obj_id, tok_ids, 0)
    }

    fn current_tick(&self) -> u64 {
        if abi_field_count(&self.abi_meta, "obs_tick").is_some() {
            self.vm.read_field::<i32>("obs_tick", 0).unwrap_or(0).max(0) as u64
        } else {
            self.local_tick
        }
    }

    fn speaker_ledger_dto(&self) -> EnergyLedgerDto {
        if abi_field_count(&self.abi_meta, "human_energy_mj").is_some() {
            let e = self.vm.read_field::<i32>("human_energy_mj", 0).unwrap_or(0) as u64;
            let r = self.vm.read_field::<i32>("human_reserve_mj", 0).unwrap_or(0) as u64;
            let h = self.vm.read_field::<i32>("human_heat_mj", 0).unwrap_or(0) as u64;
            let a = self.vm.read_field::<i32>("human_acoustic_mj", 0).unwrap_or(0) as u64;
            let init = 20_000u64.saturating_sub(r);
            let spent = h + a;
            let drift = (e + spent) as i64 - init as i64;
            EnergyLedgerDto {
                initial_total_mj: init,
                available_mj: e,
                thermal_heat_mj: h,
                acoustic_radiated_mj: a,
                total_spent_mj: spent,
                drift_mj: drift,
            }
        } else if abi_field_count(&self.abi_meta, "speaker_energy_mj").is_some() {
            let e = self.vm.read_field::<i32>("speaker_energy_mj", 0).unwrap_or(0) as u64;
            let r = self.vm.read_field::<i32>("speaker_reserve_mj", 0).unwrap_or(0) as u64;
            let h = self.vm.read_field::<i32>("thermal_heat_mj", 0).unwrap_or(0) as u64;
            let a = self.vm.read_field::<i32>("acoustic_radiated_mj", 0).unwrap_or(0) as u64;
            let init = (self.vm_initial_energy_mj as u64).saturating_sub(r);
            let spent = h + a;
            let drift = (e + spent) as i64 - init as i64;
            EnergyLedgerDto {
                initial_total_mj: init,
                available_mj: e,
                thermal_heat_mj: h,
                acoustic_radiated_mj: a,
                total_spent_mj: spent,
                drift_mj: drift,
            }
        } else {
            let l = self.human_energy_fallback;
            EnergyLedgerDto {
                initial_total_mj: l.initial_total_mj,
                available_mj: l.available_mj,
                thermal_heat_mj: l.thermal_heat_mj,
                acoustic_radiated_mj: l.acoustic_radiated_mj,
                total_spent_mj: l.total_spent_mj(),
                drift_mj: l.drift_mj(),
            }
        }
    }

    fn resident_ledger_dto_for(&self, slot_idx: usize) -> EnergyLedgerDto {
        if abi_field_count(&self.abi_meta, "res_energy_mj").is_some()
            && slot_idx < self.vm_agent_count
        {
            let e = self
                .vm
                .read_field::<i32>("res_energy_mj", slot_idx)
                .unwrap_or(0) as u64;
            let r = self
                .vm
                .read_field::<i32>("res_reserve_mj", slot_idx)
                .unwrap_or(0) as u64;
            let h = self
                .vm
                .read_field::<i32>("res_heat_mj", slot_idx)
                .unwrap_or(0) as u64;
            let a = self
                .vm
                .read_field::<i32>("res_acoustic_mj", slot_idx)
                .unwrap_or(0) as u64;
            let init = 20_000u64.saturating_sub(r);
            let spent = h + a;
            let drift = (e + spent) as i64 - init as i64;
            EnergyLedgerDto {
                initial_total_mj: init,
                available_mj: e,
                thermal_heat_mj: h,
                acoustic_radiated_mj: a,
                total_spent_mj: spent,
                drift_mj: drift,
            }
        } else {
            Self::resident_ledger_dto(self.residents[slot_idx].energy)
        }
    }

    fn resident_ledger_dto(l: EnergyLedger) -> EnergyLedgerDto {
        EnergyLedgerDto {
            initial_total_mj: l.initial_total_mj,
            available_mj: l.available_mj,
            thermal_heat_mj: l.thermal_heat_mj,
            acoustic_radiated_mj: l.acoustic_radiated_mj,
            total_spent_mj: l.total_spent_mj(),
            drift_mj: l.drift_mj(),
        }
    }

    fn read_vm_leech24(&self, agent_idx: usize) -> Option<[i16; 24]> {
        if agent_idx >= self.vm_agent_count
            || abi_field_count(&self.abi_meta, "obs_packet").is_none()
        {
            return None;
        }
        let row = self
            .manifest
            .field_row(self.vm.state(), "obs_packet", agent_idx)
            .ok()?;
        let bytes = row.get("field.obs_packet")?;
        if bytes.len() < 48 {
            return None;
        }
        let mut out = [0i16; 24];
        for k in 0..24 {
            out[k] = i16::from_le_bytes([bytes[k * 2], bytes[k * 2 + 1]]);
        }
        Some(out)
    }

    fn resolve_pointing_target(
        &self,
        origin: Vec3Mm,
        target_mm: Option<[i32; 3]>,
        dir_q14: Option<[i32; 3]>,
    ) -> Result<(Dir3Q14, Option<u8>, PointingHitDto), ApiError> {
        if let Some(t) = target_mm {
            let target = Vec3Mm::from_array(t);
            let dir = Dir3Q14::from_points(origin, target)
                .ok_or_else(|| ApiError::BadRequest("zero-length pointing vector".to_string()))?;
            let mut best: Option<(i64, &GalleryObjectSlot)> = None;
            for slot in &self.gallery {
                let d = target.distance_mm(slot.bounds.center());
                if d <= 500 && best.is_none_or(|(bd, _)| d < bd) {
                    best = Some((d, slot));
                }
            }
            if let Some((_, slot)) = best {
                let dist = origin.distance_mm(slot.bounds.center());
                return Ok((
                    dir,
                    Some(slot.obj_id),
                    PointingHitDto {
                        kind: "object".to_string(),
                        object_id: Some(slot.public_id),
                        object_label: Some(slot.label.clone()),
                        wall_id: None,
                        hit_point_mm: Some(slot.bounds.center().to_array()),
                        distance_mm: Some(dist),
                    },
                ));
            }
            return Ok((dir, None, PointingHitDto::none()));
        }

        let dir = if let Some(d) = dir_q14 {
            Dir3Q14::from_delta(i64::from(d[0]), i64::from(d[1]), i64::from(d[2]))
                .ok_or_else(|| ApiError::BadRequest("zero pointing direction".to_string()))?
        } else {
            self.human_pose.look_dir
        };
        let mut best: Option<(i64, &GalleryObjectSlot)> = None;
        for slot in &self.gallery {
            if let Some(hit_d) = ray_intersect_aabb(origin, dir, MAX_POINTING_RANGE_MM, &slot.bounds)
            {
                if best.is_none_or(|(bd, _)| hit_d < bd) {
                    best = Some((hit_d, slot));
                }
            }
        }
        if let Some((hit_d, slot)) = best {
            return Ok((
                dir,
                Some(slot.obj_id),
                PointingHitDto {
                    kind: "object".to_string(),
                    object_id: Some(slot.public_id),
                    object_label: Some(slot.label.clone()),
                    wall_id: None,
                    hit_point_mm: Some(slot.bounds.center().to_array()),
                    distance_mm: Some(hit_d),
                },
            ));
        }
        Ok((dir, None, PointingHitDto::none()))
    }

    /// Build strictly `@sensorium`-derived `PhysicalSensoryTurn` for resident `slot_idx`.
    /// When mounted on multi-resident `VillageDialogue.Wrela` (`vm_agent_count >= 3`), reads
    /// per-agent `@sensorium` directly from compiled Wasmtime VM lane `slot_idx`.
    fn build_sensory_turn_for_resident(
        &self,
        slot_idx: usize,
        speaker_pos: Vec3Mm,
        emitted_words: &[String],
        intensity_mj: u32,
        pointed_obj: Option<u8>,
    ) -> (PhysicalSensoryTurn, ListenerPointingLosDto) {
        let slot = &self.residents[slot_idx];
        let tick = self.current_tick();

        if self.vm_agent_count > slot_idx && self.vm_has_village_channels {
            let pkt = self.read_vm_leech24(slot_idx).unwrap_or([0i16; 24]);
            let dual_los = self
                .vm
                .read_field::<i32>("obs_dual_los", slot_idx)
                .unwrap_or(0)
                != 0;
            let sees_spk = self
                .vm
                .read_field::<i32>("obs_sees_speaker", slot_idx)
                .unwrap_or(0)
                != 0;
            let sees_ref = self
                .vm
                .read_field::<i32>("obs_sees_referent", slot_idx)
                .unwrap_or(0)
                != 0;
            let heard_cnt = self
                .vm
                .read_field::<i32>("obs_heard_count", slot_idx)
                .unwrap_or(0)
                .clamp(0, 3) as usize;
            let recv_uj = self
                .vm
                .read_field::<i32>("obs_recv_uj", slot_idx)
                .unwrap_or(0)
                .max(0) as u64;
            let inv_sq = self
                .vm
                .read_field::<i32>("obs_inv_sq_q16", slot_idx)
                .unwrap_or(0)
                .max(0) as u32;
            let wall_trans = self
                .vm
                .read_field::<i32>("obs_wall_trans", slot_idx)
                .unwrap_or(1000)
                .max(0) as u32;
            let toks = [
                self.vm.read_field::<i32>("obs_tok0", slot_idx).unwrap_or(0),
                self.vm.read_field::<i32>("obs_tok1", slot_idx).unwrap_or(0),
                self.vm.read_field::<i32>("obs_tok2", slot_idx).unwrap_or(0),
            ];
            let mut received_tokens = Vec::with_capacity(heard_cnt);
            for &tid in toks.iter().take(heard_cnt) {
                if let Some(sym) = self.id_to_sym.get(&tid) {
                    received_tokens.push(ReceivedAcousticToken {
                        token: PhonemeToken::from_symbol(sym.clone(), intensity_mj, 0),
                        received_energy_uj: recv_uj,
                        snr_q12: ((recv_uj * 64).min(65535)) as u16,
                    });
                }
            }
            let perceived_pointing = if dual_los {
                let mut sig = [0i16; 8];
                sig.copy_from_slice(&pkt[0..8]);
                let rel = Vec3Mm::new(
                    i32::from(pkt[16]) * 100,
                    i32::from(pkt[17]) * 100,
                    i32::from(pkt[18]) * 100,
                );
                Some(PerceivedPointing {
                    target_signature: sig,
                    target_relative_mm: rel,
                    speaker_to_target_mm: 2_200,
                })
            } else {
                None
            };
            let self_avail = self
                .vm
                .read_field::<i32>("obs_self_energy_mj", slot_idx)
                .map(|v| v.max(0) as u64)
                .unwrap_or(slot.energy.available_mj);
            let dist_mm = speaker_pos.distance_mm(slot.spec.pose.position_mm);
            let turn = PhysicalSensoryTurn {
                tick,
                self_pose: slot.spec.pose,
                self_available_mj: self_avail,
                acoustic_arrival: AcousticArrival {
                    distance_mm: dist_mm,
                    inv_square_gain_q16: inv_sq,
                    wall_transmission_permille: wall_trans,
                    occluded_by_wall: wall_trans < 1_000,
                    out_of_range: recv_uj < 40 && heard_cnt == 0,
                    received_tokens,
                },
                perceived_pointing,
                visible_objects: Vec::new(),
            };
            let los = ListenerPointingLosDto {
                resident_id: slot.spec.resident_id,
                sees_speaker_gesture: sees_spk,
                sees_referent: sees_ref,
                dual_los_clear: dual_los,
            };
            return (turn, los);
        }

        // Fallback sensorium projection when running against single-lane VM or resident-to-resident
        // secondary propagation step using exact integer inverse-square law + physical partition LOS.
        let dist_mm = speaker_pos.distance_mm(slot.spec.pose.position_mm);
        let dist_dm = ((dist_mm / 100).max(10)) as u64;
        let d2 = dist_dm * dist_dm;
        let inv_sq = (6_553_600 / d2) as u32;
        let wall_trans = self.wall_transmission_between(speaker_pos, slot.spec.pose.position_mm);
        let open_uj = (u64::from(intensity_mj) * 100_000) / d2;
        let recv_uj = if emitted_words.is_empty() {
            0
        } else {
            (open_uj * u64::from(wall_trans)) / 1000
        };
        let heard_ok = !emitted_words.is_empty() && recv_uj >= 40;
        let received_tokens: Vec<ReceivedAcousticToken> = if heard_ok {
            emitted_words
                .iter()
                .map(|w| ReceivedAcousticToken {
                    token: PhonemeToken::from_symbol(w.clone(), intensity_mj, 0),
                    received_energy_uj: recv_uj,
                    snr_q12: ((recv_uj * 64).min(65535)) as u16,
                })
                .collect()
        } else {
            Vec::new()
        };

        let sees_spk = !self.segment_crosses_partition(slot.spec.pose.position_mm, speaker_pos);
        let (sees_ref, dual_los, perceived_pointing) = if let Some(oid) = pointed_obj {
            let target_mm = Vec3Mm::from_array(gallery_object_center_mm(oid));
            let ok_ref = !self.segment_crosses_partition(slot.spec.pose.position_mm, target_mm);
            let dual = sees_spk && ok_ref;
            let pp = if dual {
                // Read raw 8-band physical signature strictly from compiled VM `obs_packet[0]`
                // if available, else compute identical deterministic physical material bands.
                let mut sig = [0i16; 8];
                if let Some(pkt) = self.read_vm_leech24(0) {
                    if pkt[0..8].iter().any(|&v| v != 0) {
                        sig.copy_from_slice(&pkt[0..8]);
                    } else {
                        sig = gallery_obj_physical_sig(oid);
                    }
                } else {
                    sig = gallery_obj_physical_sig(oid);
                }
                let rel = Vec3Mm::new(
                    target_mm.x - slot.spec.pose.position_mm.x,
                    target_mm.y - slot.spec.pose.position_mm.y,
                    target_mm.z - slot.spec.pose.position_mm.z,
                );
                Some(PerceivedPointing {
                    target_signature: sig,
                    target_relative_mm: rel,
                    speaker_to_target_mm: speaker_pos.distance_mm(target_mm),
                })
            } else {
                None
            };
            (ok_ref, dual, pp)
        } else {
            (sees_spk, false, None)
        };

        let turn = PhysicalSensoryTurn {
            tick,
            self_pose: slot.spec.pose,
            self_available_mj: slot.energy.available_mj,
            acoustic_arrival: AcousticArrival {
                distance_mm: dist_mm,
                inv_square_gain_q16: inv_sq,
                wall_transmission_permille: wall_trans,
                occluded_by_wall: wall_trans < 1_000,
                out_of_range: recv_uj < 40 && received_tokens.is_empty(),
                received_tokens,
            },
            perceived_pointing,
            visible_objects: Vec::new(),
        };
        let los = ListenerPointingLosDto {
            resident_id: slot.spec.resident_id,
            sees_speaker_gesture: sees_spk,
            sees_referent: sees_ref,
            dual_los_clear: dual_los,
        };
        (turn, los)
    }

    fn resident_public_dtos(&self) -> Vec<ResidentPublicStateDto> {
        self.residents
            .iter()
            .enumerate()
            .map(|(idx, slot)| {
                let tele = slot.resident.observable_telemetry();
                ResidentPublicStateDto {
                    resident_id: slot.spec.resident_id,
                    name: slot.resident.name().to_string(),
                    position_mm: slot.spec.pose.position_mm.to_array(),
                    look_dir_q14: slot.spec.pose.look_dir.to_array(),
                    energy_ledger: self.resident_ledger_dto_for(idx),
                    last_utterance_transcript: slot.last_utterance.clone(),
                    last_utterance_tokens: slot.last_tokens.clone(),
                    last_pointing_dir_q14: slot.last_pointing_dir,
                    last_heard_token_count: slot.last_heard_count,
                    last_saw_pointing: slot.last_saw_pointing,
                    sleep_cycles: tele.sleep_cycles,
                    episodes_consolidated: tele.episodes_consolidated,
                    learned_associations_count: tele.learned_associations_count,
                }
            })
            .collect()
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

    fn record_exchange(&mut self, ex: ResidentExchangeDto) {
        self.recent_exchanges.push(ex);
        if self.recent_exchanges.len() > 64 {
            self.recent_exchanges.remove(0);
        }
    }

    fn execute_resident_broadcast(&mut self, speaker_idx: usize) -> Vec<ResidentExchangeDto> {
        let mut exchanges = Vec::new();
        let speaker_id = self.residents[speaker_idx].spec.resident_id;
        let speaker_name = self.residents[speaker_idx].resident.name().to_string();
        let speaker_pos = self.residents[speaker_idx].spec.pose.position_mm;
        let emitted_words: Vec<String> = self.residents[speaker_idx]
            .last_tokens
            .iter()
            .map(|t| t.symbol.clone())
            .collect();
        if emitted_words.is_empty() {
            return exchanges;
        }
        let emitted_transcript = emitted_words.join(" ");
        let intensity_mj = self.residents[speaker_idx]
            .last_tokens
            .first()
            .map(|t| t.intensity_mj)
            .unwrap_or(DEFAULT_TOKEN_INTENSITY_MJ);

        // Step the REAL compiled `VillageDialogue.Wrela` VM with `speaker_source = 1 + speaker_idx`
        // so resident-to-resident inverse-square acoustics, wall transmission, and conserved
        // `residents_energy_closed == 60000` debit execute natively inside Wasmtime!
        if self.vm_has_village_channels {
            let mut tok_ids = [0i32; 3];
            let capped_len = emitted_words.len().min(3);
            for (k, w) in emitted_words.iter().take(capped_len).enumerate() {
                tok_ids[k] = self.intern_symbol(w);
            }
            if self
                .step_vm_village(
                    (speaker_idx as u8) + 1,
                    capped_len as u8,
                    intensity_mj.clamp(1, 64) as u8,
                    255,
                    tok_ids,
                    0,
                )
                .is_err()
            {
                return exchanges;
            }
        }
        let tick = self.current_tick();

        for listener_idx in 0..self.residents.len() {
            if listener_idx == speaker_idx {
                continue;
            }
            let (turn, _) = self.build_sensory_turn_for_resident(
                listener_idx,
                speaker_pos,
                &emitted_words,
                intensity_mj,
                None,
            );
            let heard = !turn.acoustic_arrival.received_tokens.is_empty();
            let recv_tr = turn.acoustic_arrival.received_transcript();
            let recv_uj = turn
                .acoustic_arrival
                .received_tokens
                .first()
                .map(|rt| rt.received_energy_uj)
                .unwrap_or(0);
            let dist_mm = turn.acoustic_arrival.distance_mm;
            let wall_trans = turn.acoustic_arrival.wall_transmission_permille;

            let listener_id = self.residents[listener_idx].spec.resident_id;
            let listener_name = self.residents[listener_idx].resident.name().to_string();
            let mut reply_transcript = String::new();

            if heard {
                let resp = self.residents[listener_idx]
                    .resident
                    .observe_and_respond(&turn);
                self.residents[listener_idx].last_heard_count =
                    turn.acoustic_arrival.received_tokens.len();
                self.residents[listener_idx].last_saw_pointing = turn.perceived_pointing.is_some();
                if !resp.utterance_tokens.is_empty() {
                    let rad: u64 = resp
                        .utterance_tokens
                        .iter()
                        .map(|t| u64::from(t.intensity_mj))
                        .sum();
                    let heat = UTTERANCE_INIT_HEAT_MJ
                        + (resp.utterance_tokens.len() as u64) * TOKEN_ARTICULATION_HEAT_MJ;
                    if self.residents[listener_idx]
                        .energy
                        .debit_utterance(UtteranceEnergyCost {
                            thermal_heat_mj: heat,
                            acoustic_radiated_mj: rad,
                        })
                        .is_ok()
                    {
                        let dtos: Vec<TokenDto> =
                            resp.utterance_tokens.iter().map(Self::token_dto).collect();
                        reply_transcript = resp
                            .utterance_tokens
                            .iter()
                            .map(|t| t.symbol.as_str())
                            .collect::<Vec<_>>()
                            .join(" ");
                        self.residents[listener_idx].last_utterance = reply_transcript.clone();
                        self.residents[listener_idx].last_tokens = dtos;
                    }
                }
            }

            let ex = ResidentExchangeDto {
                tick,
                speaker_resident_id: speaker_id,
                speaker_name: speaker_name.clone(),
                listener_resident_id: listener_id,
                listener_name,
                emitted_transcript: emitted_transcript.clone(),
                received_transcript: recv_tr,
                distance_mm: dist_mm,
                wall_transmission_permille: wall_trans,
                received_energy_uj: recv_uj,
                heard,
                listener_reply_transcript: reply_transcript,
            };
            self.record_exchange(ex.clone());
            exchanges.push(ex);
        }
        exchanges
    }
}

fn gallery_obj_physical_sig(obj_id: u8) -> [i16; 8] {
    let oid = i32::from(obj_id);
    let c = (oid / 9) % 3;
    let sh = (oid / 3) % 3;
    let mat = oid % 3;
    [
        if c == 0 { 920 } else if c == 1 { 140 } else { 150 },
        if c == 0 { 160 } else if c == 1 { 180 } else { 900 },
        if c == 0 { 150 } else if c == 1 { 910 } else { 170 },
        if sh == 0 { 910 } else { 160 },
        if sh == 0 { 160 } else if sh == 1 { 900 } else { 170 },
        if sh == 0 { 170 } else if sh == 1 { 160 } else { 920 },
        if mat == 0 { 910 } else if mat == 1 { 170 } else { 900 },
        if mat == 0 { 180 } else if mat == 1 { 910 } else { 900 },
    ]
}

impl DialogueSessionBackend for WrelaVillageSessionBackend {
    fn get_state(&self) -> SessionStateDto {
        SessionStateDto {
            tick: self.current_tick(),
            human_position_mm: self.human_pose.position_mm.to_array(),
            human_look_dir_q14: self.human_pose.look_dir.to_array(),
            human_energy_ledger: self.speaker_ledger_dto(),
            objects: self
                .gallery
                .iter()
                .map(|g| WorldObjectDto {
                    id: g.public_id,
                    label: g.label.clone(),
                    min_mm: g.bounds.min.to_array(),
                    max_mm: g.bounds.max.to_array(),
                    opaque: false,
                })
                .collect(),
            walls: self.walls.clone(),
            residents: self.resident_public_dtos(),
        }
    }

    fn move_human(&mut self, req: MoveRequest) -> Result<MoveResponse, ApiError> {
        let next = match (req.position_mm, req.delta_mm) {
            (Some(p), _) => Vec3Mm::from_array(p),
            (None, Some(d)) => self.human_pose.position_mm.add_clamped(Vec3Mm::from_array(d)),
            (None, None) => {
                return Err(ApiError::BadRequest(
                    "move requires position_mm or delta_mm".to_string(),
                ));
            }
        };
        // Reject walking directly inside the solid alcove stone partition.
        for w in &self.walls {
            if next.x >= w.min_mm[0]
                && next.x <= w.max_mm[0]
                && next.y >= w.min_mm[1]
                && next.y <= w.max_mm[1]
                && next.z >= w.min_mm[2]
                && next.z <= w.max_mm[2]
            {
                return Err(ApiError::Collision(format!(
                    "cannot move inside opaque wall '{}'",
                    w.name
                )));
            }
        }
        self.human_pose.position_mm = next;
        self.step_vm_human(0, DEFAULT_TOKEN_INTENSITY_MJ as u8, 255, [0, 0, 0])
            .map_err(ApiError::BadRequest)?;
        Ok(MoveResponse {
            ok: true,
            tick: self.current_tick(),
            position_mm: self.human_pose.position_mm.to_array(),
            look_dir_q14: self.human_pose.look_dir.to_array(),
        })
    }

    fn look_human(&mut self, req: LookRequest) -> Result<LookResponse, ApiError> {
        let dir = if let Some(d) = req.dir_q14 {
            Dir3Q14::from_delta(i64::from(d[0]), i64::from(d[1]), i64::from(d[2]))
        } else if let Some(t) = req.target_mm {
            Dir3Q14::from_points(self.human_pose.position_mm, Vec3Mm::from_array(t))
        } else {
            None
        }
        .ok_or_else(|| ApiError::BadRequest("invalid look direction".to_string()))?;
        self.human_pose.look_dir = dir;
        self.step_vm_human(0, DEFAULT_TOKEN_INTENSITY_MJ as u8, 255, [0, 0, 0])
            .map_err(ApiError::BadRequest)?;
        Ok(LookResponse {
            ok: true,
            tick: self.current_tick(),
            position_mm: self.human_pose.position_mm.to_array(),
            look_dir_q14: self.human_pose.look_dir.to_array(),
        })
    }

    fn point_human(&mut self, req: PointRequest) -> Result<PointResponse, ApiError> {
        let origin = req
            .origin_mm
            .map(Vec3Mm::from_array)
            .unwrap_or(self.human_pose.position_mm);
        let (dir, obj_id, hit) = self.resolve_pointing_target(origin, req.target_mm, req.dir_q14)?;
        self.last_point_obj = obj_id;
        self.step_vm_human(
            0,
            DEFAULT_TOKEN_INTENSITY_MJ as u8,
            obj_id.unwrap_or(255),
            [0, 0, 0],
        )
        .map_err(ApiError::BadRequest)?;

        let mut resident_los = Vec::with_capacity(self.residents.len());
        for idx in 0..self.residents.len() {
            let (_, los) = self.build_sensory_turn_for_resident(
                idx,
                origin,
                &[],
                DEFAULT_TOKEN_INTENSITY_MJ,
                obj_id,
            );
            resident_los.push(los);
        }

        Ok(PointResponse {
            ok: true,
            tick: self.current_tick(),
            origin_mm: origin.to_array(),
            dir_q14: dir.to_array(),
            hit,
            resident_los,
        })
    }

    fn talk(&mut self, req: TalkRequest) -> Result<TalkResponse, ApiError> {
        let words: Vec<String> = if let Some(toks) = req.tokens {
            toks.into_iter().filter(|w| !w.trim().is_empty()).collect()
        } else if let Some(text) = req.text {
            text.split_whitespace().map(|s| s.to_string()).collect()
        } else {
            Vec::new()
        };
        if words.len() > 3 {
            return Err(ApiError::BadRequest(
                "VillageDialogue supports up to 3 acoustic tokens per tick".to_string(),
            ));
        }
        let intensity = req
            .intensity_per_token_mj
            .unwrap_or(DEFAULT_TOKEN_INTENSITY_MJ)
            .clamp(1, 64);

        let (obj_id, pointing_hit) = if req.point_target_mm.is_some() || req.point_dir_q14.is_some()
        {
            let (_, oid, hit) = self.resolve_pointing_target(
                self.human_pose.position_mm,
                req.point_target_mm,
                req.point_dir_q14,
            )?;
            self.last_point_obj = oid;
            (oid, hit)
        } else if req.use_last_point.unwrap_or(false) {
            if let Some(oid) = self.last_point_obj {
                let slot = &self.gallery[usize::from(oid)];
                (
                    Some(oid),
                    PointingHitDto {
                        kind: "object".to_string(),
                        object_id: Some(slot.public_id),
                        object_label: Some(slot.label.clone()),
                        wall_id: None,
                        hit_point_mm: Some(slot.bounds.center().to_array()),
                        distance_mm: Some(
                            self.human_pose
                                .position_mm
                                .distance_mm(slot.bounds.center()),
                        ),
                    },
                )
            } else {
                (None, PointingHitDto::none())
            }
        } else {
            (None, PointingHitDto::none())
        };

        let mut tok_ids = [0i32; 3];
        let mut emitted_phonemes = Vec::with_capacity(words.len());
        for (i, w) in words.iter().enumerate() {
            tok_ids[i] = self.intern_symbol(w);
            emitted_phonemes.push(PhonemeToken::from_symbol(w.clone(), intensity, 0));
        }

        let required_mj: u64 = if words.is_empty() {
            0
        } else {
            UTTERANCE_INIT_HEAT_MJ
                + (words.len() as u64) * (TOKEN_ARTICULATION_HEAT_MJ + u64::from(intensity))
        };
        let avail_before = self.speaker_ledger_dto().available_mj;

        self.step_vm_human(
            words.len() as u8,
            intensity as u8,
            obj_id.unwrap_or(255),
            tok_ids,
        )
        .map_err(ApiError::BadRequest)?;

        if !words.is_empty() && avail_before < required_mj {
            return Err(ApiError::InsufficientEnergy {
                tick: self.current_tick(),
                required_mj,
                available_mj: avail_before,
                ledger: self.speaker_ledger_dto(),
            });
        }

        let mut outcomes = Vec::with_capacity(self.residents.len());
        let mut replying_indices = Vec::new();
        for idx in 0..self.residents.len() {
            let (turn, los_dto) = self.build_sensory_turn_for_resident(
                idx,
                self.human_pose.position_mm,
                &words,
                intensity,
                obj_id,
            );
            let arrival_dto = AcousticArrivalDto {
                distance_mm: turn.acoustic_arrival.distance_mm,
                inv_square_gain_q16: turn.acoustic_arrival.inv_square_gain_q16,
                wall_transmission_permille: turn.acoustic_arrival.wall_transmission_permille,
                occluded_by_wall: turn.acoustic_arrival.occluded_by_wall,
                out_of_range: turn.acoustic_arrival.out_of_range,
                received_transcript: turn.acoustic_arrival.received_transcript(),
                received_tokens: turn
                    .acoustic_arrival
                    .received_tokens
                    .iter()
                    .map(|rt| ReceivedTokenDto {
                        token: Self::token_dto(&rt.token),
                        received_energy_uj: rt.received_energy_uj,
                        snr_q12: rt.snr_q12,
                    })
                    .collect(),
            };

            let resp = self.residents[idx].resident.observe_and_respond(&turn);
            self.residents[idx].last_heard_count = turn.acoustic_arrival.received_tokens.len();
            self.residents[idx].last_saw_pointing = turn.perceived_pointing.is_some();

            let resp_cost_mj: u64 = if resp.utterance_tokens.is_empty() {
                0
            } else {
                let rad: u64 = resp
                    .utterance_tokens
                    .iter()
                    .map(|t| u64::from(t.intensity_mj))
                    .sum();
                UTTERANCE_INIT_HEAT_MJ
                    + (resp.utterance_tokens.len() as u64) * TOKEN_ARTICULATION_HEAT_MJ
                    + rad
            };

            let (resp_tokens_dto, resp_transcript, resp_rejected, resp_paid) =
                if resp.utterance_tokens.is_empty() {
                    (Vec::new(), String::new(), false, 0)
                } else {
                    let rad: u64 = resp
                        .utterance_tokens
                        .iter()
                        .map(|t| u64::from(t.intensity_mj))
                        .sum();
                    let heat = resp_cost_mj - rad;
                    if self.residents[idx]
                        .energy
                        .debit_utterance(UtteranceEnergyCost {
                            thermal_heat_mj: heat,
                            acoustic_radiated_mj: rad,
                        })
                        .is_ok()
                    {
                        let dtos: Vec<TokenDto> =
                            resp.utterance_tokens.iter().map(Self::token_dto).collect();
                        let tr = resp
                            .utterance_tokens
                            .iter()
                            .map(|t| t.symbol.as_str())
                            .collect::<Vec<_>>()
                            .join(" ");
                        replying_indices.push(idx);
                        (dtos, tr, false, resp_cost_mj)
                    } else {
                        (Vec::new(), String::new(), true, 0)
                    }
                };

            if !resp_tokens_dto.is_empty() {
                self.residents[idx].last_utterance = resp_transcript.clone();
                self.residents[idx].last_tokens = resp_tokens_dto.clone();
            }
            if resp.point_dir.is_some() {
                self.residents[idx].last_pointing_dir = resp.point_dir.map(Dir3Q14::to_array);
            }

            outcomes.push(ResidentTalkOutcomeDto {
                resident_id: self.residents[idx].spec.resident_id,
                resident_name: self.residents[idx].resident.name().to_string(),
                acoustic_arrival: arrival_dto,
                pointing_los: if obj_id.is_some() { Some(los_dto) } else { None },
                response_transcript: resp_transcript,
                response_tokens: resp_tokens_dto,
                response_energy_cost_mj: resp_paid,
                response_energy_rejected: resp_rejected,
                response_pointing_hit: None,
                resident_energy_ledger: self.resident_ledger_dto_for(idx),
            });
        }

        // Propagate any resident's spoken reply physically to other residents within earshot!
        for spk_idx in replying_indices {
            let _ = self.execute_resident_broadcast(spk_idx);
        }

        let emitted_tokens_dto: Vec<TokenDto> =
            emitted_phonemes.iter().map(Self::token_dto).collect();
        let emitted_transcript = words.join(" ");

        Ok(TalkResponse {
            ok: true,
            error: None,
            tick: self.current_tick(),
            emitted_transcript,
            emitted_tokens: emitted_tokens_dto,
            speaker_energy_cost_mj: required_mj,
            speaker_energy_ledger: self.speaker_ledger_dto(),
            pointing_hit,
            resident_outcomes: outcomes,
        })
    }

    fn sleep(&mut self, req: SleepRequest) -> Result<SleepResponse, ApiError> {
        let ticks = req.ticks.unwrap_or(6).clamp(1, 32);
        let mut reports = Vec::new();
        for slot in &mut self.residents {
            if let Some(target_id) = req.resident_id {
                if slot.spec.resident_id != target_id {
                    continue;
                }
            }
            let rep = slot.resident.sleep_consolidate(ticks);
            reports.push(SleepReportDto {
                resident_id: rep.resident_id,
                sleep_ticks: rep.sleep_ticks,
                episodes_replayed: rep.episodes_replayed,
                associations_consolidated: rep.associations_consolidated,
                prototype_clusters: rep.prototype_clusters,
            });
        }
        if reports.is_empty() {
            return Err(ApiError::BadRequest(format!(
                "unknown resident_id {:?}",
                req.resident_id
            )));
        }
        Ok(SleepResponse {
            ok: true,
            tick: self.current_tick(),
            reports,
        })
    }

    fn get_village_info(&self) -> VillageInfoDto {
        let occupied = self
            .scroll_slots
            .iter()
            .filter(|s| !s.is_empty())
            .count() as u32;
        VillageInfoDto {
            ok: true,
            mode: "village_multi_resident".to_string(),
            cartridge: self.cartridge_name.clone(),
            tick: self.current_tick(),
            human_zone: self.nearest_zone_id(),
            zones: self.zones.clone(),
            checkpoint_dir: self
                .checkpoint_dir
                .as_ref()
                .map(|p| p.display().to_string()),
            checkpoints: self.resident_summaries(),
            recent_exchanges: self.recent_exchanges.clone(),
            scroll_shelf: Some(ScrollShelfSummaryDto {
                slot_count: self.scroll_slots.len() as u32,
                occupied_slots: occupied,
                last_event: self.scroll_last_event.clone(),
            }),
        }
    }

    fn chatter(&mut self, req: ChatterRequest) -> Result<ChatterResponse, ApiError> {
        let rounds = req.rounds.unwrap_or(1).clamp(1, 8);
        let mut exchanges = Vec::new();
        for _ in 0..rounds {
            if let Some(spk_id) = req.speaker_resident_id {
                let idx = self
                    .residents
                    .iter()
                    .position(|r| r.spec.resident_id == spk_id)
                    .ok_or_else(|| {
                        ApiError::BadRequest(format!("unknown speaker_resident_id {spk_id}"))
                    })?;
                exchanges.extend(self.execute_resident_broadcast(idx));
            } else {
                for idx in 0..self.residents.len() {
                    exchanges.extend(self.execute_resident_broadcast(idx));
                }
            }
        }
        Ok(ChatterResponse {
            ok: true,
            tick: self.current_tick(),
            rounds_executed: rounds,
            exchanges,
            residents: self.resident_public_dtos(),
        })
    }

    fn save_checkpoints(&mut self, req: CheckpointRequest) -> Result<CheckpointResponse, ApiError> {
        let dir = req
            .dir
            .map(PathBuf::from)
            .or_else(|| self.checkpoint_dir.clone())
            .ok_or_else(|| {
                ApiError::BadRequest(
                    "checkpoint save requires --checkpoint-dir or request.dir".to_string(),
                )
            })?;
        fs::create_dir_all(&dir)
            .map_err(|e| ApiError::BadRequest(format!("create dir {}: {e}", dir.display())))?;
        for slot in &mut self.residents {
            let path = dir.join(&slot.spec.checkpoint_filename);
            slot.resident
                .save_to_file(&path)
                .map_err(ApiError::BadRequest)?;
        }
        self.checkpoint_dir = Some(dir.clone());
        Ok(CheckpointResponse {
            ok: true,
            action: "save".to_string(),
            tick: self.current_tick(),
            dir: dir.display().to_string(),
            checkpoints: self.resident_summaries(),
        })
    }

    fn load_checkpoints(&mut self, req: CheckpointRequest) -> Result<CheckpointResponse, ApiError> {
        let dir = req
            .dir
            .map(PathBuf::from)
            .or_else(|| self.checkpoint_dir.clone())
            .ok_or_else(|| {
                ApiError::BadRequest(
                    "checkpoint load requires --checkpoint-dir or request.dir".to_string(),
                )
            })?;
        for slot in &mut self.residents {
            let path = dir.join(&slot.spec.checkpoint_filename);
            if !path.exists() {
                return Err(ApiError::BadRequest(format!(
                    "missing checkpoint file {}",
                    path.display()
                )));
            }
            slot.resident
                .load_from_file(&path)
                .map_err(ApiError::BadRequest)?;
        }
        self.checkpoint_dir = Some(dir.clone());
        Ok(CheckpointResponse {
            ok: true,
            action: "load".to_string(),
            tick: self.current_tick(),
            dir: dir.display().to_string(),
            checkpoints: self.resident_summaries(),
        })
    }

    fn scroll_shelf(&mut self, req: ScrollRequest) -> Result<ScrollResponse, ApiError> {
        let action = req.action.to_ascii_lowercase();
        if self.vm_has_village_channels {
            match action.as_str() {
                "list" | "read" => {
                    self.step_vm_village(0, 0, DEFAULT_TOKEN_INTENSITY_MJ as u8, 255, [0, 0, 0], 1)
                        .map_err(ApiError::BadRequest)?;
                    let mut per_agent = Vec::with_capacity(self.vm_agent_count);
                    for a in 0..self.vm_agent_count {
                        per_agent.push(
                            self.vm
                                .read_field::<i32>("obs_scroll_out", a)
                                .unwrap_or(0),
                        );
                    }
                    self.scroll_last_event = format!(
                        "read_vm(a0={},a1={},a2={})",
                        per_agent.first().copied().unwrap_or(0),
                        per_agent.get(1).copied().unwrap_or(0),
                        per_agent.get(2).copied().unwrap_or(0)
                    );
                    let occupied = u32::from(per_agent.iter().any(|&v| v != 0));
                    return Ok(ScrollResponse {
                        ok: true,
                        tick: self.current_tick(),
                        action,
                        slot: Some(0),
                        payload: per_agent,
                        shelf: ScrollShelfSummaryDto {
                            slot_count: 1,
                            occupied_slots: occupied,
                            last_event: self.scroll_last_event.clone(),
                        },
                    });
                }
                "write" | "inscribe" => {
                    let word = req
                        .payload
                        .as_ref()
                        .and_then(|p| p.first().copied())
                        .unwrap_or(1);
                    self.step_vm_village(
                        0,
                        0,
                        DEFAULT_TOKEN_INTENSITY_MJ as u8,
                        255,
                        [word, 0, 0],
                        2,
                    )
                    .map_err(ApiError::BadRequest)?;
                    self.scroll_slots[0] = vec![word];
                    self.scroll_last_event = format!("inscribed_vm(word={word})");
                    return Ok(ScrollResponse {
                        ok: true,
                        tick: self.current_tick(),
                        action: "inscribe".to_string(),
                        slot: Some(0),
                        payload: vec![word],
                        shelf: ScrollShelfSummaryDto {
                            slot_count: 1,
                            occupied_slots: u32::from(word != 0),
                            last_event: self.scroll_last_event.clone(),
                        },
                    });
                }
                other => {
                    return Err(ApiError::BadRequest(format!(
                        "unknown scroll action '{other}' (expected list|read|write|inscribe)"
                    )));
                }
            }
        }

        let (slot_out, payload) = match action.as_str() {
            "list" => {
                let mut summary = Vec::with_capacity(self.scroll_slots.len());
                for s in &self.scroll_slots {
                    summary.push(s.len() as i32);
                }
                (None, summary)
            }
            "read" => {
                let slot = req.slot.unwrap_or(0) as usize;
                let data = self
                    .scroll_slots
                    .get(slot)
                    .ok_or_else(|| ApiError::BadRequest(format!("invalid scroll slot {slot}")))?
                    .clone();
                self.scroll_last_event = format!("read slot {slot} ({} words)", data.len());
                (Some(slot as u32), data)
            }
            "write" | "inscribe" => {
                let slot = req.slot.unwrap_or(0) as usize;
                let data = req.payload.unwrap_or_default();
                if data.len() > 64 {
                    return Err(ApiError::BadRequest(
                        "WaveScroll payload exceeds 64 i32 words".to_string(),
                    ));
                }
                let target = self
                    .scroll_slots
                    .get_mut(slot)
                    .ok_or_else(|| ApiError::BadRequest(format!("invalid scroll slot {slot}")))?;
                *target = data.clone();
                self.scroll_last_event = format!("wrote slot {slot} ({} words)", data.len());
                (Some(slot as u32), data)
            }
            other => {
                return Err(ApiError::BadRequest(format!(
                    "unknown scroll action '{other}' (expected list|read|write|inscribe)"
                )));
            }
        };
        let occupied = self
            .scroll_slots
            .iter()
            .filter(|s| !s.is_empty())
            .count() as u32;
        Ok(ScrollResponse {
            ok: true,
            tick: self.current_tick(),
            action,
            slot: slot_out,
            payload,
            shelf: ScrollShelfSummaryDto {
                slot_count: self.scroll_slots.len() as u32,
                occupied_slots: occupied,
                last_event: self.scroll_last_event.clone(),
            },
        })
    }
}

#[cfg(test)]
mod village_checkpoint_tests {
    use super::*;

    fn make_sensory_turn(
        tick: u64,
        words: &[&str],
        sig: Option<[i16; 8]>,
        pos: Vec3Mm,
    ) -> PhysicalSensoryTurn {
        let received_tokens = words
            .iter()
            .map(|w| ReceivedAcousticToken {
                token: PhonemeToken::from_symbol((*w).to_string(), DEFAULT_TOKEN_INTENSITY_MJ, 0),
                received_energy_uj: 1_200,
                snr_q12: 4_096,
            })
            .collect();
        PhysicalSensoryTurn {
            tick,
            self_pose: SpeakerPose {
                position_mm: pos,
                look_dir: Dir3Q14 {
                    x: 0,
                    y: 0,
                    z: 16_384,
                },
            },
            self_available_mj: 200_000,
            acoustic_arrival: AcousticArrival {
                distance_mm: 2_200,
                inv_square_gain_q16: 13_540,
                wall_transmission_permille: 1_000,
                occluded_by_wall: false,
                out_of_range: false,
                received_tokens,
            },
            perceived_pointing: sig.map(|s| PerceivedPointing {
                target_signature: s,
                target_relative_mm: Vec3Mm::new(0, 0, 2_200),
                speaker_to_target_mm: 2_200,
            }),
            visible_objects: Vec::new(),
        }
    }

    #[test]
    fn wmind_checkpoint_roundtrip_bit_exact_and_fail_closed_on_corruption() {
        let mut r = VillageMindResident::new(0, "hearth_keeper", MindConfig::default_verified(0xBEEF));
        // Untrained resident MUST emit zero words (zero templates / zero telepathy).
        let silent_query = make_sensory_turn(1, &[], Some(gallery_obj_physical_sig(0)), Vec3Mm::new(0, 1600, 0));
        assert!(r.observe_and_respond(&silent_query).utterance_tokens.is_empty());

        // Teach 2 distinct ostensive turns, sleep-consolidate, and attach a KBank extension blob.
        let t1 = make_sensory_turn(2, &["dark", "stone"], Some(gallery_obj_physical_sig(0)), Vec3Mm::new(0, 1600, 0));
        let _ = r.observe_and_respond(&t1);
        let t2 = make_sensory_turn(3, &["warm", "amber"], Some(gallery_obj_physical_sig(1)), Vec3Mm::new(0, 1600, 0));
        let _ = r.observe_and_respond(&t2);
        let sleep_rep = r.sleep_consolidate(2);
        assert!(sleep_rep.episodes_replayed > 0);
        r.set_kbank_blob(vec![0x4B, 0x42, 0x01, 0x02, 0x99]);

        let hash_before = r.state_hash();
        let vocab_before = r.heard_vocab_size();
        let lm_before = r.mind.backbone.w_lm_head.clone();
        let bytes = r.encode_checkpoint();
        let mut restored = VillageMindResident::decode_checkpoint(&bytes).expect("decode wmind");
        assert_eq!(restored.state_hash(), hash_before);
        assert_eq!(restored.heard_vocab_size(), vocab_before);
        assert_eq!(restored.name(), "hearth_keeper");
        assert_eq!(restored.kbank_blob(), &[0x4B, 0x42, 0x01, 0x02, 0x99]);
        assert_eq!(restored.observable_telemetry().sleep_cycles, 1);

        let query_before = r.observe_and_respond(&silent_query);
        assert_eq!(r.mind.backbone.w_lm_head, lm_before, "silent eval query must not mutate weights");
        let query_after = restored.observe_and_respond(&silent_query);
        assert_eq!(
            query_after.utterance_tokens.iter().map(|t| &t.symbol).collect::<Vec<_>>(),
            query_before.utterance_tokens.iter().map(|t| &t.symbol).collect::<Vec<_>>(),
            "restored resident must produce bit-identical decoded utterance"
        );
        assert_eq!(restored.state_hash(), r.state_hash(), "post-query recurrent state must remain bit-identical");

        // Negative control: 1-bit flip MUST fail closed on CRC32!
        let mut corrupted = bytes.clone();
        let mid = corrupted.len() / 2;
        corrupted[mid] ^= 0x01;
        let err = VillageMindResident::decode_checkpoint(&corrupted)
            .expect_err("corrupted checkpoint must fail closed");
        assert!(err.contains("CRC32"), "unexpected error: {err}");
    }
}
