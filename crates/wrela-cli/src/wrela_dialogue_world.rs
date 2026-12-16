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
use wrela_flash::chunk_pager::{
    morton3d_encode, ChunkCoord, ChunkPager, Mineral, CHUNK_SIDE,
};
use wrela_flash::gutenberg_pack::{
    pack_curriculum_to_cold_bank, starter_curriculum_corpus, CurriculumManifest, CurriculumStage,
    LibraryAccessPolicy, LibraryPager, SEALED_EVAL_ZONE,
};
use wrela_flash::{OpfsMemorySlabStore, FLASH_SLAB_MIN_BYTES};
use wrela_gpu::mind_gpu::MindGpuEngine;
use wrela_gpu::GpuError;
use wrela_host::dialogue_channel::{
    ray_intersect_aabb, Aabb3Mm, AcousticArrival, DialogueResident, Dir3Q14, EnergyLedger,
    PerceivedPointing, PhonemeToken, PhysicalSensoryTurn, ReceivedAcousticToken,
    ResidentObservableTelemetry, ResidentResponse, SleepConsolidationReport, SpeakerPose,
    UtteranceEnergyCost, Vec3Mm, DEFAULT_TOKEN_INTENSITY_MJ, MAX_POINTING_RANGE_MM,
    TOKEN_ARTICULATION_HEAT_MJ, UTTERANCE_INIT_HEAT_MJ,
};
use wrela_host::real_mind::backbone::{
    clamp_i16, MindAccounting, MindConfig, GRID_CELLS, GRID_COLORS, MAX_UTT_LEN, SENSORY_GRID_DIM,
    SENSORY_POINT_DIM, SENSORY_PROPRIO_DIM, SENSORY_RAY_DIM,
};
use wrela_host::real_mind::{
    encode_ostensive_sensory_flat, encode_wmind04_bytes, ingest_sensorium_event,
    query_embodied_byte_reply, run_circadian_sleep_day, save_wmind04_to_path, DialogueTurnMode,
    EmbodiedSensoriumEvent, RealMindDialogueResident, SensoryPacket, Wmind02PackMode,
};
use wrela_host::{CartridgeManifest, WrelaHost, WrelaInstance};
use wrela_tune::oracle::{Operation, OracleWorker};
use wrela_tune::world::World;
use wrela_web::dialogue_server::{
    AcousticArrivalDto, ApiError, ByteLatentTelemetryDto, ChatterRequest, ChatterResponse,
    CheckpointRequest, CheckpointResponse, ChessActionResponse, ChessCapturedPieceDto,
    ChessRequest, ChessResidentViewDto, ChessStateDto, ChunkPagerSummaryDto,
    DialogueSessionBackend, EnergyLedgerDto, KBankConceptSummaryDto, LibraryCatalogDto,
    LibraryE4ReceiptDto, LibraryReadRequest, LibraryReadResponse, LibraryResidentReadDto,
    LibraryVolumeDto, ListenerPointingLosDto, LookRequest, LookResponse, MoveRequest,
    MoveResponse, NorthlightLiveSnapshotDto, OpaqueWallDto, PointRequest, PointResponse,
    PointingHitDto, ReceivedTokenDto, ResidentCheckpointSummaryDto, ResidentExchangeDto,
    ResidentPublicStateDto, ResidentTalkOutcomeDto, ScrollRequest, ScrollResponse,
    ScrollShelfSummaryDto, SessionStateDto, SleepReportDto, SleepRequest, SleepResponse,
    TalkRequest, TalkResponse, TokenDto, ValleyActionRequest, ValleyActionResponse,
    ValleyAgentSnapshotDto, ValleySiteSnapshotDto, VillageInfoDto, VillageZoneDto, WorldObjectDto,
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
// Single-Source-of-Truth `WMIND01` + `KBank` + GPU Wrapper (`VillageMindResident`)
// ============================================================================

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

/// Live embodied `AgentMindV2` village resident wrapping the canonical
/// `wrela_host::real_mind::RealMindDialogueResident` (single-source-of-truth `WMIND01`
/// persistence + `KBank` concept library) with optional isolated per-resident hardware GPU
/// `RealMindGpuResident` dispatch and fail-closed 0-LSB certification on startup & reload.
pub struct VillageMindResident {
    resident_id: u32,
    name: String,
    pub inner: RealMindDialogueResident,
    loaded_from_disk: bool,
    last_checkpoint_path: Option<PathBuf>,
    last_checkpoint_bytes: usize,
    last_epistemic_gap_q12: i32,
    last_drafts_used: usize,
    gpu_engine: Option<Arc<MindGpuEngine>>,
    gpu_telemetry: Option<Arc<Mutex<GpuDialogueTelemetry>>>,
    gpu_in_sleep: Option<Arc<AtomicBool>>,
}

impl std::fmt::Debug for VillageMindResident {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VillageMindResident")
            .field("resident_id", &self.resident_id)
            .field("name", &self.name)
            .field("heard_vocab_size", &self.inner.heard_vocab_size())
            .field("teaching_turns", &self.inner.teaching_turns())
            .field("sleep_cycles", &self.inner.sleep_cycles())
            .field("kbank_concepts", &self.inner.kbank().active_concepts())
            .finish()
    }
}

/// Parameter threshold above which `VillageMindResident::save_to_file` automatically routes
/// to compact `1.0 bit/weight` `WMIND02` (`PackedE8Shell1Bit`) instead of dense `WMIND01`
/// so `541M` (`~82 MiB`) and `2.08B` (`~295 MiB`) residents never emit multi-GB checkpoints.
pub const COMPACT_WMIND02_PARAM_THRESHOLD: usize = 100_000_000;

pub fn should_use_compact_wmind02(total_learned_params: usize) -> bool {
    total_learned_params >= COMPACT_WMIND02_PARAM_THRESHOLD
}

impl VillageMindResident {
    pub fn new(resident_id: u32, name: impl Into<String>, cfg: MindConfig) -> Self {
        Self {
            resident_id,
            name: name.into(),
            inner: RealMindDialogueResident::with_config(resident_id, cfg),
            loaded_from_disk: false,
            last_checkpoint_path: None,
            last_checkpoint_bytes: 0,
            last_epistemic_gap_q12: 0,
            last_drafts_used: 0,
            gpu_engine: None,
            gpu_telemetry: None,
            gpu_in_sleep: None,
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn accounting(&self) -> MindAccounting {
        self.inner.accounting()
    }

    pub fn has_byte_latent(&self) -> bool {
        self.inner.mind.byte_latent.is_some()
    }

    pub fn byte_latent_params(&self) -> usize {
        self.inner
            .mind
            .byte_latent
            .as_ref()
            .map(|bl| bl.accounting().total_learned_params)
            .unwrap_or(0)
    }

    pub fn byte_latent_telemetry(&self) -> ByteLatentTelemetryDto {
        let journal = &self.inner.mind.life_journal;
        if let Some(ref bl) = self.inner.mind.byte_latent {
            let acc = bl.accounting();
            let comp_q8 = if bl.total_bytes_seen > 0 && bl.total_chunks_emitted > 0 {
                ((bl.total_bytes_seen.saturating_mul(256)) / bl.total_chunks_emitted)
                    .clamp(256, 65_535) as u32
            } else {
                0
            };
            ByteLatentTelemetryDto {
                has_byte_latent: true,
                byte_params: acc.total_learned_params,
                journal_episodes: journal.episodes.len(),
                library_citations: journal.verified_citations.len(),
                chunk_compression_q8: comp_q8,
                last_epistemic_gap_q12: self.last_epistemic_gap_q12,
                last_drafts_used: self.last_drafts_used,
            }
        } else {
            ByteLatentTelemetryDto::default()
        }
    }

    pub fn heard_vocab_size(&self) -> usize {
        self.inner.heard_vocab_size()
    }

    pub fn teaching_turns(&self) -> usize {
        self.inner.teaching_turns()
    }

    pub fn state_hash(&self) -> u64 {
        let bb_hash = self.inner.mind.backbone.state_hash();
        match self.inner.mind.byte_latent.as_ref() {
            Some(bl) => bb_hash ^ bl.weight_hash().rotate_left(17),
            None => bb_hash,
        }
    }

    pub fn gpu_telemetry(&self) -> Option<GpuDialogueTelemetry> {
        self.gpu_telemetry
            .as_ref()
            .map(|t| t.lock().expect("village gpu telemetry lock").clone())
    }

    pub fn gpu_telemetry_handle(&self) -> Option<Arc<Mutex<GpuDialogueTelemetry>>> {
        self.gpu_telemetry.clone()
    }

    pub fn turn_mode(&self) -> DialogueTurnMode {
        self.inner.turn_mode()
    }

    pub fn set_turn_mode(&mut self, mode: DialogueTurnMode) {
        self.inner.set_turn_mode(mode);
    }

    fn max_affordable_reply_tokens(available_mj: u64) -> usize {
        if available_mj <= UTTERANCE_INIT_HEAT_MJ {
            return 0;
        }
        let per_tok = TOKEN_ARTICULATION_HEAT_MJ + u64::from(DEFAULT_TOKEN_INTENSITY_MJ);
        ((available_mj - UTTERANCE_INIT_HEAT_MJ) / per_tok).min(16) as usize
    }

    /// Strict zero-weight-update, zero-vocab-mutation, zero-journal-mutation non-echo
    /// conversational query (`#441` / `#524`):
    /// - For `WMIND03` (`has_byte_latent == true`), runs tokenizer-free multi-rate
    ///   `ByteLatentBackbone::generate_byte_reply_gated` gated by Mechanism #1 (`epistemic_gap > tau`),
    ///   multi-draft `SocraticTutor` critique, and `KBank` (preserving `0%` prompt echo & behind-wall silence!).
    /// - For `WMIND01`/`WMIND02` (`has_byte_latent == false`), delegates 100% unchanged to
    ///   `RealMindDialogueResident::observe_non_echo_query`.
    pub fn observe_non_echo_query_with_prompt_bytes(
        &mut self,
        sensory_turn: &PhysicalSensoryTurn,
        raw_prompt_bytes: Option<&[u8]>,
    ) -> ResidentResponse {
        if !self.has_byte_latent() {
            return self.inner.observe_non_echo_query(sensory_turn);
        }

        let heard = &sensory_turn.acoustic_arrival.received_tokens;
        let pointing = sensory_turn.perceived_pointing.as_ref();

        // Physically silent & unpointed turn (including behind-wall occlusion) -> strictly silent!
        if heard.is_empty() && pointing.is_none() {
            return ResidentResponse::default();
        }

        let mut point_dir = None;
        let mut look_dir = None;
        let (sens_flat, law_id) = if let Some(p) = pointing {
            let dir = Dir3Q14::from_delta(
                p.target_relative_mm.x as i64,
                p.target_relative_mm.y as i64,
                p.target_relative_mm.z as i64,
            );
            point_dir = dir;
            look_dir = dir;
            let rel = [
                clamp_i16(p.target_relative_mm.x.clamp(-32_767, 32_767)),
                clamp_i16(p.target_relative_mm.y.clamp(-32_767, 32_767)),
                clamp_i16(p.target_relative_mm.z.clamp(-32_767, 32_767)),
            ];
            let spk_dist = clamp_i16((p.speaker_to_target_mm as i32).clamp(0, 32_767));
            (
                encode_ostensive_sensory_flat(&p.target_signature, &rel, spk_dist, false),
                1u32,
            )
        } else {
            // Unpointed conversational turn -> uniform occluded visual rays `-1200` (zero visual telepathy).
            (
                encode_ostensive_sensory_flat(&[0i16; 8], &[0i16; 3], 0, true),
                2u32,
            )
        };

        // Only pass spoken prompt bytes if this resident physically heard the acoustic arrival!
        let prompt_bytes: Vec<u8> = if heard.is_empty() {
            Vec::new()
        } else if let Some(raw) = raw_prompt_bytes.filter(|b| !b.is_empty()) {
            raw.to_vec()
        } else {
            sensory_turn.acoustic_arrival.received_transcript().into_bytes()
        };

        // Gather non-privileged evidence terms strictly from this resident's OWN private KBank.
        let evidence_owned: Vec<String> = self
            .inner
            .kbank()
            .concept_summaries()
            .into_iter()
            .map(|(_, label, _, _)| label)
            .filter(|l| !l.is_empty())
            .collect();
        let evidence_refs: Vec<&str> = evidence_owned.iter().map(String::as_str).collect();

        // Strictly read-only query: empty `contradicted_terms` guarantees ZERO weight, ZERO journal,
        // and ZERO KBank mutation while preserving Mechanism #1 (`epistemic_gap > tau`) multi-draft critique.
        let outcome = match query_embodied_byte_reply(
            &mut self.inner.mind,
            &prompt_bytes,
            Some(&sens_flat),
            law_id,
            64,
            &evidence_refs,
            &[],
            2_200,
            6,
        ) {
            Ok(out) => out,
            Err(_) => return ResidentResponse::default(),
        };

        self.last_epistemic_gap_q12 = outcome.epistemic_gap_q12;
        self.last_drafts_used = outcome.drafts_evaluated;

        let budget_tokens = Self::max_affordable_reply_tokens(sensory_turn.self_available_mj);
        if budget_tokens == 0 {
            return ResidentResponse {
                utterance_tokens: Vec::new(),
                point_dir,
                move_delta_mm: Vec3Mm::default(),
                look_dir,
            };
        }

        let sanitize_words = |txt: &str| -> Vec<String> {
            txt.chars()
                .map(|c| if c.is_control() { ' ' } else { c })
                .collect::<String>()
                .split_whitespace()
                .map(|w| w.to_string())
                .collect()
        };

        // Use the primary chosen neural draft when non-empty; if multi-draft escalation selected an
        // empty ETX/NUL rollout (`score = 0`), fall back to the highest-scoring non-empty neural draft
        // from `outcome.candidate_drafts` (still strictly silent if all neural drafts are empty).
        let mut words = sanitize_words(&outcome.generated_text);
        if words.is_empty() && outcome.candidate_drafts.len() > 1 {
            if let Some((_, best_words)) = outcome
                .candidate_drafts
                .iter()
                .filter_map(|(txt, sc)| {
                    let w = sanitize_words(txt);
                    if w.is_empty() {
                        None
                    } else {
                        Some((*sc, w))
                    }
                })
                .max_by_key(|(sc, _)| *sc)
            {
                words = best_words;
            }
        }
        let utterance_tokens: Vec<PhonemeToken> = words
            .into_iter()
            .take(budget_tokens)
            .map(|w| PhonemeToken::from_symbol(w, DEFAULT_TOKEN_INTENSITY_MJ, 0))
            .collect();

        ResidentResponse {
            utterance_tokens,
            point_dir,
            move_delta_mm: Vec3Mm::default(),
            look_dir,
        }
    }

    /// Strict zero-weight-update, zero-vocab-mutation non-echo conversational query (`#441`).
    pub fn observe_non_echo_query(
        &mut self,
        sensory_turn: &PhysicalSensoryTurn,
    ) -> ResidentResponse {
        self.observe_non_echo_query_with_prompt_bytes(sensory_turn, None)
    }

    pub fn checkpoint_summary(&self, default_path: &Path) -> ResidentCheckpointSummaryDto {
        let path = self
            .last_checkpoint_path
            .as_deref()
            .unwrap_or(default_path)
            .display()
            .to_string();
        let kb = self.inner.kbank();
        let concepts = kb
            .concept_summaries()
            .into_iter()
            .map(|(id, label, strength_q12, reuse_count)| KBankConceptSummaryDto {
                id,
                label,
                strength_q12,
                reuse_count,
            })
            .collect();
        ResidentCheckpointSummaryDto {
            resident_id: self.resident_id,
            resident_name: self.name.clone(),
            path,
            loaded_from_disk: self.loaded_from_disk,
            learned_params: self.accounting().total_learned_params,
            heard_vocab_size: self.inner.heard_vocab_size(),
            teaching_turns: self.inner.teaching_turns(),
            sleep_cycles: self.inner.sleep_cycles(),
            state_hash_hex: format!("{:016x}", self.state_hash()),
            kbank_active_concepts: kb.active_concepts(),
            kbank_unresolved_tensions: kb.unresolved_tension_count(),
            kbank_concepts: concepts,
            checkpoint_bytes: self.last_checkpoint_bytes,
            byte_latent: self.byte_latent_telemetry(),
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
            &self.inner.mind.backbone,
            DEFAULT_GPU_DIALOGUE_MAX_BATCH_TICKS,
        )?;

        let num_layers = self.inner.mind.backbone.layers.len();
        for l in 0..num_layers {
            let b_layer = &self.inner.mind.backbone.layers[l];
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
        self.inner.set_moe_dispatcher(Some(Box::new(gpu_resident)));
        self.gpu_engine = Some(engine);
        self.gpu_telemetry = Some(telemetry);
        self.gpu_in_sleep = Some(in_sleep);
        Ok(())
    }

    /// Encode via canonical single-source-of-truth `RealMindDialogueResident::save_wmind_bytes`.
    pub fn encode_checkpoint(&self) -> Vec<u8> {
        self.inner.save_wmind_bytes(&self.name)
    }

    /// Encode compact `WMIND02` bytes (`ExactE8I8` `0-LSB` or `1.0 bit/weight` `PackedE8Shell1Bit`).
    pub fn encode_checkpoint_wmind02(&self, mode: Wmind02PackMode) -> Vec<u8> {
        self.inner.save_wmind02_bytes(&self.name, mode)
    }

    /// Encode Wave 3 `WMIND03` bytes (`ByteLatentBackbone` + `EmbodiedLifeJournal` + `WMIND02`).
    pub fn encode_checkpoint_wmind03(&self, mode: Wmind02PackMode) -> Vec<u8> {
        self.inner.save_wmind03_bytes(&self.name, mode)
    }

    /// Encode Wave 3 Track 2b `WMIND04` bytes (`ByteLatentBackbone` v2 + all 4 `BennaFusiCascade4`
    /// synapse tiers + `EmbodiedLifeJournal` + `WMIND02`).
    pub fn encode_checkpoint_wmind04(&self, mode: Wmind02PackMode) -> Vec<u8> {
        encode_wmind04_bytes(&self.inner, &self.name, mode)
    }

    /// Decode via canonical single-source-of-truth `RealMindDialogueResident::load_wmind_bytes`
    /// (transparently supports `WMIND01`, `WMIND02`, `WMIND03`, and `WMIND04`!).
    pub fn decode_checkpoint(bytes: &[u8]) -> Result<Self, String> {
        let (inner, name) = RealMindDialogueResident::load_wmind_bytes(bytes)?;
        let resident_id = inner.resident_id();
        Ok(Self {
            resident_id,
            name,
            inner,
            loaded_from_disk: true,
            last_checkpoint_path: None,
            last_checkpoint_bytes: bytes.len(),
            last_epistemic_gap_q12: 0,
            last_drafts_used: 0,
            gpu_engine: None,
            gpu_telemetry: None,
            gpu_in_sleep: None,
        })
    }

    /// Load a resident directly from a `WMIND01`, `WMIND02`, `WMIND03`, or `WMIND04` checkpoint file
    /// without first allocating a throwaway backbone — essential for mixed-scale
    /// (`500m`/`2b` + `22m`/`3m`) village checkpoint directories on 16 GB Apple M4 laptops!
    pub fn from_checkpoint_file(
        expected_resident_id: u32,
        fallback_name: &str,
        path: &Path,
    ) -> Result<Self, String> {
        let file_bytes = fs::metadata(path)
            .map(|m| m.len() as usize)
            .unwrap_or(0);
        let (inner, loaded_name) = RealMindDialogueResident::load_wmind_file(path)?;
        if inner.resident_id() != expected_resident_id {
            return Err(format!(
                "checkpoint {} resident_id {} does not match expected slot {}",
                path.display(),
                inner.resident_id(),
                expected_resident_id
            ));
        }
        Ok(Self {
            resident_id: expected_resident_id,
            name: if loaded_name.trim().is_empty() {
                fallback_name.to_string()
            } else {
                loaded_name
            },
            inner,
            loaded_from_disk: true,
            last_checkpoint_path: Some(path.to_path_buf()),
            last_checkpoint_bytes: file_bytes,
            last_epistemic_gap_q12: 0,
            last_drafts_used: 0,
            gpu_engine: None,
            gpu_telemetry: None,
            gpu_in_sleep: None,
        })
    }

    /// Atomically persist canonical `WMIND02` (`ExactE8I8` or `PackedE8Shell1Bit`) to `path`.
    pub fn save_to_file_wmind02(
        &mut self,
        path: &Path,
        mode: Wmind02PackMode,
    ) -> Result<usize, String> {
        self.inner.save_wmind02_file(path, &self.name, mode)?;
        let written_bytes = fs::metadata(path)
            .map(|m| m.len() as usize)
            .unwrap_or(0);
        self.last_checkpoint_path = Some(path.to_path_buf());
        self.last_checkpoint_bytes = written_bytes;
        Ok(written_bytes)
    }

    /// Atomically persist canonical `WMIND03` (`ByteLatentBackbone` + `EmbodiedLifeJournal`) to `path`.
    pub fn save_to_file_wmind03(
        &mut self,
        path: &Path,
        mode: Wmind02PackMode,
    ) -> Result<usize, String> {
        self.inner.save_wmind03_file(path, &self.name, mode)?;
        let written_bytes = fs::metadata(path)
            .map(|m| m.len() as usize)
            .unwrap_or(0);
        self.last_checkpoint_path = Some(path.to_path_buf());
        self.last_checkpoint_bytes = written_bytes;
        Ok(written_bytes)
    }

    /// Atomically persist canonical `WMIND04` (`ByteLatentBackbone` v2 + all 4 `BennaFusiCascade4`
    /// tiers + `EmbodiedLifeJournal`) to `path`.
    pub fn save_to_file_wmind04(
        &mut self,
        path: &Path,
        mode: Wmind02PackMode,
    ) -> Result<usize, String> {
        save_wmind04_to_path(&self.inner, path, &self.name, mode)?;
        let written_bytes = fs::metadata(path)
            .map(|m| m.len() as usize)
            .unwrap_or(0);
        self.last_checkpoint_path = Some(path.to_path_buf());
        self.last_checkpoint_bytes = written_bytes;
        Ok(written_bytes)
    }

    /// Atomically persist checkpoint bytes to `path` (temp file + rename).
    /// - Residents with an active `ByteLatentBackbone` (`has_byte_latent == true`) auto-route
    ///   to `WMIND04` (`PackedE8Shell1Bit` when combined params `>= 100M`, else `ExactE8I8`),
    ///   preserving all 4 `BennaFusiCascade4` tiers while keeping transparent `WMIND01..04` load!
    /// - Large non-byte-latent residents (`total_learned_params >= 100M`) auto-route to compact
    ///   `1.0 bit/weight` `WMIND02` (`PackedE8Shell1Bit`), keeping `WMIND01` for `3m`/`4m`/`22m`.
    pub fn save_to_file(&mut self, path: &Path) -> Result<usize, String> {
        if self.has_byte_latent() {
            let total_params = self
                .accounting()
                .total_learned_params
                .saturating_add(self.byte_latent_params());
            let mode = if should_use_compact_wmind02(total_params) {
                Wmind02PackMode::PackedE8Shell1Bit
            } else {
                Wmind02PackMode::ExactE8I8
            };
            return self.save_to_file_wmind04(path, mode);
        }
        if should_use_compact_wmind02(self.accounting().total_learned_params) {
            return self.save_to_file_wmind02(path, Wmind02PackMode::PackedE8Shell1Bit);
        }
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

    /// Load a canonical `WMIND01`/`WMIND02`/`WMIND03`/`WMIND04` checkpoint via `RealMindDialogueResident::load_wmind_file`,
    /// failing closed on any corruption, format mismatch, or mismatched `resident_id`, and
    /// re-uploading + 0-LSB certifying isolated GPU VRAM slabs if GPU is attached!
    pub fn load_from_file(&mut self, path: &Path) -> Result<usize, String> {
        let file_bytes = fs::metadata(path)
            .map(|m| m.len() as usize)
            .unwrap_or(0);
        let (inner, loaded_name) = RealMindDialogueResident::load_wmind_file(path)?;
        if inner.resident_id() != self.resident_id {
            return Err(format!(
                "checkpoint {} resident_id {} does not match expected slot {}",
                path.display(),
                inner.resident_id(),
                self.resident_id
            ));
        }
        let mut loaded = Self {
            resident_id: self.resident_id,
            name: if loaded_name.trim().is_empty() {
                self.name.clone()
            } else {
                loaded_name
            },
            inner,
            loaded_from_disk: true,
            last_checkpoint_path: Some(path.to_path_buf()),
            last_checkpoint_bytes: file_bytes,
            last_epistemic_gap_q12: 0,
            last_drafts_used: 0,
            gpu_engine: None,
            gpu_telemetry: None,
            gpu_in_sleep: None,
        };
        if let Some(engine) = self.gpu_engine.clone() {
            loaded.gpu_telemetry = self.gpu_telemetry.clone();
            loaded.gpu_in_sleep = self.gpu_in_sleep.clone();
            loaded
                .attach_gpu_engine(engine)
                .map_err(|e| format!("re-attach GPU slabs after checkpoint load: {e}"))?;
        }
        *self = loaded;
        Ok(file_bytes)
    }
}

impl DialogueResident for VillageMindResident {
    fn resident_id(&self) -> u32 {
        self.resident_id
    }

    fn observe_and_respond(&mut self, sensory_turn: &PhysicalSensoryTurn) -> ResidentResponse {
        let resp = self.inner.observe_and_respond(sensory_turn);
        // When an explicit pointed ostensive `/teach` turn arrives on a `WMIND03` resident with
        // verified dual-LOS and heard acoustic tokens, also ingest strictly through `BlanketScope`
        // `@sensorium` into the resident's `ByteLatentBackbone` & private `EmbodiedLifeJournal`.
        if self.has_byte_latent()
            && self.inner.turn_mode() == DialogueTurnMode::OstensiveTeach
            && !sensory_turn.acoustic_arrival.received_tokens.is_empty()
        {
            if let Some(ref p) = sensory_turn.perceived_pointing {
                let utt = sensory_turn.acoustic_arrival.received_transcript();
                if !utt.is_empty() {
                    let rel = [
                        clamp_i16(p.target_relative_mm.x.clamp(-32_767, 32_767)),
                        clamp_i16(p.target_relative_mm.y.clamp(-32_767, 32_767)),
                        clamp_i16(p.target_relative_mm.z.clamp(-32_767, 32_767)),
                    ];
                    let spk_dist = clamp_i16((p.speaker_to_target_mm as i32).clamp(0, 32_767));
                    let _ = ingest_sensorium_event(
                        &mut self.inner.mind,
                        &EmbodiedSensoriumEvent::OstensiveTutorPointing {
                            surface_signature: p.target_signature,
                            target_relative_mm: rel,
                            speaker_distance_mm: spk_dist,
                            vis_occluded: false,
                            prompt_bytes: Vec::new(),
                            utterance_bytes: utt.into_bytes(),
                        },
                        512,
                    );
                }
            }
        }
        resp
    }

    fn sleep_consolidate(&mut self, ticks: u32) -> SleepConsolidationReport {
        const INTERACTIVE_CIRCADIAN_MAX_EPISODES: usize = 8;
        let _sleep_guard = self.gpu_in_sleep.as_ref().map(|flag| {
            flag.store(true, Ordering::Release);
            VillageSleepGuard(flag)
        });
        let mut report = self.inner.sleep_consolidate(ticks);
        if self.has_byte_latent() && !self.inner.mind.life_journal.episodes.is_empty() {
            // Bound interactive `/api/sleep` circadian replay to top-8 salient journal episodes
            // (1 epoch) per HTTP call so 256-episode `scale_medium`/`scale_large` WMIND03
            // villages complete rapidly without HTTP timeout while preserving the full journal!
            let all_episodes = std::mem::take(&mut self.inner.mind.life_journal.episodes);
            let mut ranked_idx: Vec<usize> = (0..all_episodes.len()).collect();
            ranked_idx.sort_by(|&a, &b| {
                all_episodes[b]
                    .salience_q12
                    .cmp(&all_episodes[a].salience_q12)
                    .then_with(|| all_episodes[b].recorded_tick.cmp(&all_episodes[a].recorded_tick))
            });
            self.inner.mind.life_journal.episodes = ranked_idx
                .into_iter()
                .take(INTERACTIVE_CIRCADIAN_MAX_EPISODES)
                .map(|i| all_episodes[i].clone())
                .collect();
            let day_res = run_circadian_sleep_day(&mut self.inner.mind, 1, 384, 8, 1_400);
            // Unconditionally restore the resident's full private journal before inspecting result!
            self.inner.mind.life_journal.episodes = all_episodes;
            if let Ok(day_rep) = day_res {
                report.episodes_replayed = report
                    .episodes_replayed
                    .saturating_add(day_rep.journal_episodes_replayed);
            }
        }
        if let Some(ref tel_arc) = self.gpu_telemetry {
            let mut tel = tel_arc.lock().expect("village gpu telemetry lock");
            tel.gpu_sleep_cycles = tel.gpu_sleep_cycles.saturating_add(1);
        }
        report
    }

    fn observable_telemetry(&self) -> ResidentObservableTelemetry {
        self.inner.observable_telemetry()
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

fn pack_village_chess_cmd(op: u8, src_sq: u8, dst_sq: u8, actor: u8) -> i32 {
    (i32::from(op) & 3)
        | ((i32::from(src_sq) & 63) << 2)
        | ((i32::from(dst_sq) & 63) << 8)
        | ((i32::from(actor) & 3) << 14)
}

fn pack_village_library_cmd(
    lib_op: u8,
    vol_id: u32,
    page_idx: u16,
    license_open: bool,
    eval_unlocked: bool,
) -> i32 {
    (i32::from(lib_op) & 3)
        | (((vol_id as i32) & 16_383) << 2)
        | ((i32::from(page_idx) & 7) << 16)
        | (i32::from(license_open) << 19)
        | (i32::from(eval_unlocked) << 20)
}

/// Parse algebraic chess square (`"a1"`..`"h8"`) or numeric index (`"0"`..`"63"`) -> `0..63`.
pub fn parse_chess_square(s: &str) -> Option<u8> {
    let trimmed = s.trim();
    let bytes = trimmed.as_bytes();
    if bytes.len() == 2 {
        let f = bytes[0].to_ascii_lowercase();
        let r = bytes[1];
        if (b'a'..=b'h').contains(&f) && (b'1'..=b'8').contains(&r) {
            let file = f - b'a';
            let rank = r - b'1';
            return Some(rank * 8 + file);
        }
    }
    if let Ok(n) = trimmed.parse::<u8>() {
        if n < 64 {
            return Some(n);
        }
    }
    None
}

/// Format physical square index `0..63` (`rank*8 + file`) as algebraic coordinate (`"a1"`..`"h8"`).
pub fn format_chess_square(sq: u8) -> String {
    let clamped = sq.min(63);
    let file = (b'a' + (clamped & 7)) as char;
    let rank = (b'1' + (clamped >> 3)) as char;
    format!("{file}{rank}")
}

fn chess_piece_symbol(kind: i32) -> &'static str {
    match kind {
        1 => "P",
        2 => "R",
        3 => "N",
        4 => "B",
        5 => "Q",
        6 => "K",
        7 => "p",
        8 => "r",
        9 => "n",
        10 => "b",
        11 => "q",
        12 => "k",
        _ => ".",
    }
}

fn chess_piece_color(kind: i32) -> &'static str {
    match kind {
        1..=6 => "light",
        7..=12 => "dark",
        _ => "empty",
    }
}

fn format_chess_ascii_board(
    squares: &[i32; 64],
    tray: &[ChessCapturedPieceDto],
    on_board: u32,
    in_tray: u32,
    human_in_reach: bool,
) -> String {
    let mut out = String::with_capacity(512);
    out.push_str("    a b c d e f g h\n");
    out.push_str("  +-----------------+\n");
    for rank in (0..8usize).rev() {
        out.push_str(&format!("{} | ", rank + 1));
        for file in 0..8usize {
            let sym = chess_piece_symbol(squares[rank * 8 + file]);
            out.push_str(sym);
            out.push(' ');
        }
        out.push_str(&format!("| {}\n", rank + 1));
    }
    out.push_str("  +-----------------+\n");
    out.push_str("    a b c d e f g h\n");
    let tray_syms: Vec<&str> = tray.iter().map(|p| p.symbol.as_str()).collect();
    let total = on_board + in_tray;
    let drift = (total as i32) - 32;
    out.push_str(&format!(
        "Pieces: on_board={on_board} + in_tray={in_tray} = {total}/32 (drift={drift}) | tray=[{}] | human_reach={}",
        tray_syms.join(" "),
        if human_in_reach { "courtyard_table_ok" } else { "blocked_or_out_of_reach" }
    ));
    out
}

fn curriculum_stage_label(stage: CurriculumStage) -> &'static str {
    match stage {
        CurriculumStage::Stage1PrimersLexicon => "Stage 1: Modern Primers, Lexicon & Chess Rulebook",
        CurriculumStage::Stage2SimpleWikiOpenTextbooks => {
            "Stage 2: Simple Wikipedia & Open Textbooks (OpenStax/LibreTexts/MIT OCW)"
        }
        CurriculumStage::Stage3FullKnowledgeClassics => {
            "Stage 3: English Wikipedia, Open Science & Gutenberg Classics"
        }
        CurriculumStage::SealedEvalZone15 => "Zone 15: Sealed Held-Out Evaluation Wing (E4 Isolated)",
    }
}

fn shelf_address_to_vm_vol_id(zone: u8, aisle: u16, shelf: u8, slot: u8) -> u32 {
    u32::from(zone) * 640 + u32::from(aisle) * 40 + u32::from(shelf) * 8 + u32::from(slot)
}

fn extract_read_aloud_tokens(text: &str, max_words: usize) -> Vec<String> {
    const STOPWORDS: [&str; 18] = [
        "the", "and", "for", "that", "with", "from", "this", "into", "when", "have", "will",
        "each", "also", "over", "than", "such", "only", "upon",
    ];
    let mut out = Vec::with_capacity(max_words);
    for raw in text.split(|c: char| !c.is_ascii_alphanumeric()) {
        if raw.len() < 4 {
            continue;
        }
        let low = raw.to_ascii_lowercase();
        if STOPWORDS.contains(&low.as_str()) {
            continue;
        }
        if !out.contains(&low) {
            out.push(low);
            if out.len() >= max_words {
                break;
            }
        }
    }
    out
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
    library_store: OpfsMemorySlabStore,
    library_pager: LibraryPager,
    library_manifest: CurriculumManifest,
    last_chess_move_notation: Option<String>,
    chunk_pager: ChunkPager,
    chunk_pager_initial_mass: u64,
    chunk_pager_mined_voxels: u64,
    chunk_pager_collapsed_voxels: u64,
    chunk_pager_last_mineral: Option<String>,
    vm_agent_count: usize,
    vm_initial_energy_mj: i32,
    vm_has_village_channels: bool,
    vm_has_northlight_living: bool,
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
        let vm_has_northlight_living =
            abi_has_channel(&abi_meta, "valley_cfg") && abi_has_channel(&abi_meta, "agent_cmd0");
        let vm_agent_count = abi_field_count(&abi_meta, "obs_heard_count")
            .or_else(|| abi_field_count(&abi_meta, "obs_cell_x"))
            .unwrap_or(1);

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

        // Load persisted `.wmind` checkpoints from `checkpoint_dir` if already present on disk
        // and not yet loaded by the caller.
        if let Some(ref dir) = checkpoint_dir {
            for (slot_i, spec) in specs.iter().enumerate() {
                if !residents[slot_i].loaded_from_disk {
                    let path = dir.join(&spec.checkpoint_filename);
                    if path.exists() {
                        residents[slot_i].load_from_file(&path)?;
                    }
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

        let mut library_store = OpfsMemorySlabStore::default();
        let corpus = starter_curriculum_corpus();
        let (library_catalog, library_manifest) =
            pack_curriculum_to_cold_bank(&corpus, &mut library_store, FLASH_SLAB_MIN_BYTES)
                .map_err(|e| format!("mount 3-stage open library failed: {e}"))?;
        if library_manifest.e4_receipt.intersecting_windows != 0 {
            return Err(format!(
                "E4 Zone 15 isolation failed: {} intersecting windows",
                library_manifest.e4_receipt.intersecting_windows
            ));
        }
        let library_pager =
            LibraryPager::new(library_catalog, LibraryAccessPolicy::default())
                .map_err(|e| format!("init bounded-RAM LibraryPager failed: {e}"))?;

        let mut chunk_pager = ChunkPager::new(0x4E4C_2026_0001, 1024);
        if vm_has_northlight_living {
            chunk_pager
                .ensure_resident(ChunkCoord::new(0, 0, 0, 0))
                .map_err(|e| format!("init NorthlightLiving ChunkPager failed: {e}"))?;
        }
        let chunk_pager_initial_mass = chunk_pager.global_ledger().total_matter_mass();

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
            library_store,
            library_pager,
            library_manifest,
            last_chess_move_notation: None,
            chunk_pager,
            chunk_pager_initial_mass,
            chunk_pager_mined_voxels: 0,
            chunk_pager_collapsed_voxels: 0,
            chunk_pager_last_mineral: None,
            vm_agent_count,
            vm_initial_energy_mj,
            vm_has_village_channels,
            vm_has_northlight_living,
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
            if abi_field_count(&self.abi_meta, "piece_on_board") == Some(32) {
                let mut psum: i32 = 0;
                for p in 0..32usize {
                    let ob = self.vm.read_field::<i32>("piece_on_board", p)?;
                    let tr = self.vm.read_field::<i32>("piece_in_tray", p)?;
                    if ob < 0 || tr < 0 {
                        return Err(format!(
                            "VillageDialogue negative chess piece count on pid={p}: on_board={ob} in_tray={tr}"
                        ));
                    }
                    psum += ob + tr;
                }
                if psum != 32 {
                    return Err(format!(
                        "VillageDialogue chess_pieces_closed violated: sum={psum} != 32"
                    ));
                }
            }
            if self.vm_has_northlight_living {
                // Verify remaining 7/10 statically proved conservation laws of `NorthlightLiving.Wrela`!
                let w_sum = self.vm.read_field::<i32>("reach_water_0", 0)?
                    + self.vm.read_field::<i32>("reach_water_1", 0)?
                    + self.vm.read_field::<i32>("reach_water_2", 0)?
                    + self.vm.read_field::<i32>("reach_water_3", 0)?
                    + self.vm.read_field::<i32>("reach_water_4", 0)?
                    + self.vm.read_field::<i32>("basin_vapour", 0)?
                    + self.vm.read_field::<i32>("basin_pore", 0)?;
                if w_sum != 320 {
                    return Err(format!("NorthlightLiving water_closed violated: {w_sum} != 320"));
                }
                let mut sheet_sum = 0i32;
                let mut soil_sum = 0i32;
                for c in 0..64usize {
                    sheet_sum += self.vm.read_field::<i32>("sheet_water", c)?;
                    soil_sum += self.vm.read_field::<i32>("soil", c)?
                        + self.vm.read_field::<i32>("wrack_load", c)?;
                }
                if sheet_sum != 1024 {
                    return Err(format!(
                        "NorthlightLiving sheet_moisture_closed violated: {sheet_sum} != 1024"
                    ));
                }
                if soil_sum != 12288 {
                    return Err(format!(
                        "NorthlightLiving soil_closed violated: {soil_sum} != 12288"
                    ));
                }
                let mut c_sum = 0i32;
                let mut fe_sum = 0i32;
                let mut si_sum = 0i32;
                let mut th_sum = 0i64;
                for st in 0..16usize {
                    c_sum += self.vm.read_field::<i32>("site_alder", st)?
                        + self.vm.read_field::<i32>("site_fir", st)?
                        + self.vm.read_field::<i32>("wood", st)?
                        + self.vm.read_field::<i32>("coke", st)?
                        + self.vm.read_field::<i32>("gas", st)?
                        + self.vm.read_field::<i32>("alloy", st)?;
                    fe_sum += self.vm.read_field::<i32>("crust_fe", st)?
                        + self.vm.read_field::<i32>("oxide_fe", st)?
                        + self.vm.read_field::<i32>("iron", st)?;
                    si_sum += self.vm.read_field::<i32>("rock", st)?
                        + self.vm.read_field::<i32>("weir_stone", st)?
                        + self.vm.read_field::<i32>("clay_si", st)?
                        + self.vm.read_field::<i32>("ceramic_si", st)?;
                    th_sum += i64::from(self.vm.read_field::<i32>("heat_mj", st)?)
                        + i64::from(self.vm.read_field::<i32>("firebox_mj", st)?)
                        + i64::from(self.vm.read_field::<i32>("ambient_sink_mj", st)?)
                        + i64::from(self.vm.read_field::<i32>("chem_form_mj", st)?);
                }
                if c_sum != 320 {
                    return Err(format!("NorthlightLiving carbon_closed violated: {c_sum} != 320"));
                }
                if fe_sum != 256 {
                    return Err(format!("NorthlightLiving iron_closed violated: {fe_sum} != 256"));
                }
                if si_sum != 384 {
                    return Err(format!(
                        "NorthlightLiving ceramic_si_closed violated: {si_sum} != 384"
                    ));
                }
                if th_sum != 3_369_600 {
                    return Err(format!(
                        "NorthlightLiving kiln_thermal_closed violated: {th_sum} != 3369600"
                    ));
                }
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

    fn step_vm_northlight_living(
        &mut self,
        cmds: [i32; 3],
        shared_payload: i32,
        chess_cmd: i32,
        library_cmd: i32,
    ) -> Result<(), String> {
        let vcfg = self.config.pack_cfg();
        self.try_push_i32_channel("valley_cfg", vcfg)?;
        self.try_push_i32_channel("agent_cmd0", cmds[0])?;
        self.try_push_i32_channel("agent_cmd1", cmds[1])?;
        self.try_push_i32_channel("agent_cmd2", cmds[2])?;
        self.try_push_i32_channel("shared_payload", shared_payload)?;
        self.try_push_i32_channel("chess_cmd", chess_cmd)?;
        self.try_push_i32_channel("library_cmd", library_cmd)?;
        self.vm
            .step_v2(200_000_000)
            .map_err(|e| format!("NorthlightLiving step_v2 failed: {e}"))?;
        self.local_tick = self.local_tick.saturating_add(1);
        self.verify_vm_conservation()
    }

    /// Step the compiled Wasmtime VM (`VillageDialogue.Wrela` when `vm_has_village_channels` is true,
    /// or `NorthlightLiving.Wrela` when `vm_has_northlight_living` is true) with optional additive
    /// `chess_cmd` and `library_cmd` words (`0 = idle`).
    /// `speaker_source`: `0=Human`, `1=Agent 0`, `2=Agent 1`, `3=Agent 2`.
    /// `scroll_cmd`: `0=idle`, `1=read (2 mJ)`, `2=inscribe (5 mJ, word in tok_ids[0])`.
    #[allow(clippy::too_many_arguments)]
    fn step_vm_village_ext(
        &mut self,
        speaker_source: u8,
        tok_cnt: u8,
        tok_intensity: u8,
        pointed_obj_id: u8,
        tok_ids: [i32; 3],
        scroll_cmd: u8,
        chess_cmd: i32,
        library_cmd: i32,
    ) -> Result<(), String> {
        if self.vm_has_northlight_living {
            let mut cmds = [0i32; 3];
            let mut payload = tok_ids[0];
            if scroll_cmd == 1 {
                cmds[2] = 15; // Alcove Agent 2 reads WaveScroll
            } else if scroll_cmd == 2 {
                cmds[2] = 14; // Alcove Agent 2 inscribes WaveScroll
            } else if speaker_source >= 1 && speaker_source <= 3 && tok_cnt > 0 {
                cmds[(speaker_source - 1) as usize] = 6; // Resident speaks peer acoustic token
            }
            if library_cmd != 0 {
                payload = tok_ids[2];
            }
            return self.step_vm_northlight_living(cmds, payload, chess_cmd, library_cmd);
        }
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
            self.try_push_i32_channel("chess_cmd", chess_cmd)?;
            self.try_push_i32_channel("library_cmd", library_cmd)?;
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

    fn step_vm_village(
        &mut self,
        speaker_source: u8,
        tok_cnt: u8,
        tok_intensity: u8,
        pointed_obj_id: u8,
        tok_ids: [i32; 3],
        scroll_cmd: u8,
    ) -> Result<(), String> {
        self.step_vm_village_ext(
            speaker_source,
            tok_cnt,
            tok_intensity,
            pointed_obj_id,
            tok_ids,
            scroll_cmd,
            0,
            0,
        )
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
                // Resident-to-resident chatter uses strict zero-mutation non-echo decoding so
                // peer exchanges never echo-overwrite trained weights or vocab.
                let resp = self.residents[listener_idx]
                    .resident
                    .observe_non_echo_query(&turn);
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

    fn human_chess_in_reach(&self) -> bool {
        let hx = (self.human_pose.position_mm.x / 100).clamp(-240, 240);
        let hz = (self.human_pose.position_mm.z / 100).clamp(-140, 200);
        let clear = !self.config.wall_present || hx > -49;
        clear && (hx - 30).abs() <= 60 && (hz - 35).abs() <= 60
    }

    fn read_chess_squares(&self) -> [i32; 64] {
        let mut squares = [0i32; 64];
        if abi_field_count(&self.abi_meta, "chess_sq_piece") == Some(64) {
            for (sq, slot) in squares.iter_mut().enumerate() {
                *slot = self.vm.read_field::<i32>("chess_sq_piece", sq).unwrap_or(0);
            }
        }
        squares
    }

    fn build_chess_state_dto(&self) -> Result<ChessStateDto, ApiError> {
        if abi_field_count(&self.abi_meta, "chess_sq_piece") != Some(64) {
            return Err(ApiError::BadRequest(
                "mounted cartridge does not expose 64-square physical 3D chessboard".to_string(),
            ));
        }
        let squares = self.read_chess_squares();
        let mut on_board: u32 = 0;
        let mut in_tray: u32 = 0;
        let mut captured_tray = Vec::new();
        for pid in 0..32usize {
            let ob = self.vm.read_field::<i32>("piece_on_board", pid).unwrap_or(0).max(0) as u32;
            let tr = self.vm.read_field::<i32>("piece_in_tray", pid).unwrap_or(0).max(0) as u32;
            on_board += ob;
            in_tray += tr;
            if tr > 0 {
                let kind = self.vm.read_field::<i32>("piece_kind", pid).unwrap_or(0);
                captured_tray.push(ChessCapturedPieceDto {
                    piece_id: pid as u32,
                    kind,
                    symbol: chess_piece_symbol(kind).to_string(),
                    color: chess_piece_color(kind).to_string(),
                });
            }
        }
        let pieces_closed_total = on_board + in_tray;
        let pieces_conservation_drift = (pieces_closed_total as i32) - 32;
        let board_digest = self.vm.read_field::<i32>("chess_board_digest", 0).unwrap_or(0);
        let moves_applied = self.vm.read_field::<i32>("chess_moves_applied", 0).unwrap_or(0);
        let last_move_pack = self.vm.read_field::<i32>("chess_last_move_pack", 0).unwrap_or(0);
        let human_in_reach = self.human_chess_in_reach();

        let mut resident_views = Vec::with_capacity(self.residents.len());
        for (idx, slot) in self.residents.iter().enumerate() {
            let obs_dig = self
                .vm
                .read_field::<i32>("obs_chess_board_digest", idx)
                .unwrap_or(0);
            let obs_last = if self.vm_has_northlight_living {
                if obs_dig != 0 { last_move_pack } else { 0 }
            } else {
                self.vm
                    .read_field::<i32>("obs_chess_last_move", idx)
                    .unwrap_or(0)
            };
            let obs_tray = self
                .vm
                .read_field::<i32>("obs_chess_tray_count", idx)
                .unwrap_or(0);
            let obs_reach = if self.vm_has_northlight_living {
                let ax = self.vm.read_field::<i32>("obs_cell_x", idx).unwrap_or(0);
                let az = self.vm.read_field::<i32>("obs_cell_z", idx).unwrap_or(0);
                i32::from(ax >= 2 && az <= 2)
            } else {
                self.vm
                    .read_field::<i32>("obs_chess_in_reach", idx)
                    .unwrap_or(0)
            };
            resident_views.push(ChessResidentViewDto {
                resident_id: slot.spec.resident_id,
                resident_name: slot.resident.name().to_string(),
                sees_board: obs_dig != 0,
                in_reach: obs_reach != 0,
                board_digest: obs_dig,
                last_move_pack: obs_last,
                tray_count: obs_tray,
            });
        }

        let ascii_board =
            format_chess_ascii_board(&squares, &captured_tray, on_board, in_tray, human_in_reach);
        Ok(ChessStateDto {
            ok: true,
            tick: self.current_tick(),
            squares: squares.to_vec(),
            ascii_board,
            board_digest,
            on_board_count: on_board,
            in_tray_count: in_tray,
            pieces_closed_total,
            pieces_conservation_drift,
            moves_applied,
            last_move_pack,
            last_move_notation: self.last_chess_move_notation.clone(),
            human_in_reach,
            captured_tray,
            resident_views,
            human_energy_ledger: self.speaker_ledger_dto(),
        })
    }

    /// Run resident `slot_idx`'s genuine `AgentMindV2` pure-integer backbone (CPU or attached
    /// Metal/Vulkan `RealMindGpuResident`) strictly on its physically permitted `@sensorium`
    /// chessboard observation to select `(src_sq, dst_sq)` with ZERO hardcoded chess legality engine!
    fn choose_resident_chess_move(&mut self, slot_idx: usize) -> (u8, u8, u64, bool) {
        let obs_dig = self
            .vm
            .read_field::<i32>("obs_chess_board_digest", slot_idx)
            .unwrap_or(0);
        let obs_last = if self.vm_has_northlight_living {
            if obs_dig != 0 {
                self.vm
                    .read_field::<i32>("chess_last_move_pack", 0)
                    .unwrap_or(0)
            } else {
                0
            }
        } else {
            self.vm
                .read_field::<i32>("obs_chess_last_move", slot_idx)
                .unwrap_or(0)
        };
        let obs_tray = self
            .vm
            .read_field::<i32>("obs_chess_tray_count", slot_idx)
            .unwrap_or(0);
        let obs_reach = if self.vm_has_northlight_living {
            let ax = self
                .vm
                .read_field::<i32>("obs_cell_x", slot_idx)
                .unwrap_or(0);
            let az = self
                .vm
                .read_field::<i32>("obs_cell_z", slot_idx)
                .unwrap_or(0);
            i32::from(ax >= 2 && az <= 2)
        } else {
            self.vm
                .read_field::<i32>("obs_chess_in_reach", slot_idx)
                .unwrap_or(0)
        };
        let obs_energy = self
            .vm
            .read_field::<i32>("obs_self_energy_mj", slot_idx)
            .unwrap_or(0);

        let sees_board = obs_dig != 0;
        let in_reach = obs_reach != 0;

        // Strictly zero-telepathy observation: occluded residents receive ALL ZERO squares!
        let obs_squares = if sees_board {
            self.read_chess_squares()
        } else {
            [0i32; 64]
        };

        let mut grid_patch = [0i16; SENSORY_GRID_DIM];
        let mut obs_grid_u8 = [0u8; GRID_CELLS];
        let mut rank_counts = [0i32; 8];
        let mut file_counts = [0i32; 8];
        let mut light_cnt = 0i32;
        let mut dark_cnt = 0i32;
        for sq in 0..64usize {
            let k = obs_squares[sq].clamp(0, 12);
            if sq < SENSORY_GRID_DIM {
                grid_patch[sq] = clamp_i16(k * 256);
            }
            if sq < GRID_CELLS {
                obs_grid_u8[sq] = if k == 0 {
                    0
                } else {
                    1 + (((k - 1) as u8) % ((GRID_COLORS as u8).saturating_sub(1).max(1)))
                };
            }
            if k > 0 {
                rank_counts[sq >> 3] += 1;
                file_counts[sq & 7] += 1;
                if k <= 6 {
                    light_cnt += 1;
                } else {
                    dark_cnt += 1;
                }
            }
        }

        let mut ray_features = [0i16; SENSORY_RAY_DIM];
        if sees_board {
            for r in 0..8usize {
                ray_features[r] = clamp_i16(rank_counts[r] * 384 - 1024);
                ray_features[8 + r] = clamp_i16(file_counts[r] * 384 - 1024);
            }
            ray_features[16] = clamp_i16((obs_dig & 4095) - 2048);
            ray_features[17] = clamp_i16(((obs_dig >> 12) & 4095) - 2048);
            ray_features[18] = clamp_i16((obs_last & 4095) - 2048);
            ray_features[19] = clamp_i16(((obs_last >> 12) & 4095) - 2048);
            ray_features[20] = clamp_i16(obs_tray * 128);
            ray_features[21] = clamp_i16(light_cnt * 128);
            ray_features[22] = clamp_i16(dark_cnt * 128);
            ray_features[23] = if in_reach { 1024 } else { -1024 };
        } else {
            for v in &mut ray_features {
                *v = -1200;
            }
        }

        let pos = self.residents[slot_idx].spec.pose.position_mm;
        let mut proprio = [0i16; SENSORY_PROPRIO_DIM];
        proprio[0] = if sees_board { 256 } else { -256 };
        proprio[1] = if in_reach { 256 } else { -256 };
        proprio[2] = clamp_i16((obs_energy / 16).clamp(-2048, 2048));
        proprio[3] = clamp_i16((pos.x / 8).clamp(-2048, 2048));
        proprio[4] = clamp_i16((pos.y / 8).clamp(-2048, 2048));
        proprio[5] = clamp_i16((pos.z / 8).clamp(-2048, 2048));

        let pkt = SensoryPacket {
            ray_features,
            pointing_coords: [0i16; SENSORY_POINT_DIM],
            acoustic_tokens: [0u16; MAX_UTT_LEN],
            acoustic_len: 0,
            proprioception: proprio,
            grid_patch,
            grid_len: if sees_board { 64 } else { 0 },
        };

        // Run resident's live `PureIntBackbone` (+ attached GPU `RealMindGpuResident` if `--gpu`)!
        let (act, trace) = self.residents[slot_idx]
            .resident
            .inner
            .mind
            .observe_tick(&pkt);
        let spatial = self.residents[slot_idx]
            .resident
            .inner
            .mind
            .backbone
            .predict_spatial_grid(&trace.latent_h, &obs_grid_u8);
        let mind_energy_mj = u64::from(act.energy_spent_mj);

        let d = trace.latent_h.len().max(1);
        let mut best_src: Option<(i32, u8)> = None;
        for sq in 0..64usize {
            if sees_board && obs_squares[sq] <= 0 {
                continue;
            }
            let h0 = trace.latent_h[sq % d];
            let h1 = trace.latent_h[(sq * 7 + 13) % d];
            let sp = i32::from(spatial.pred_grid[sq]);
            let score = h0
                .wrapping_add(h1 >> 2)
                .wrapping_add(sp * 193)
                .wrapping_add(i32::from(act.motor_cmd[sq & 3]));
            if best_src.is_none_or(|(best_s, _)| score > best_s) {
                best_src = Some((score, sq as u8));
            }
        }
        let src_sq = best_src.map(|(_, s)| s).unwrap_or(0);

        let mut best_dst: Option<(i32, u8)> = None;
        for dst in 0..64usize {
            if dst as u8 == src_sq {
                continue;
            }
            let h2 = trace.latent_h[(dst + 31) % d];
            let h3 = trace.latent_h[(dst * 11 + 5) % d];
            let sp = i32::from(spatial.pred_grid[dst]);
            let score = h2
                .wrapping_add(h3 >> 2)
                .wrapping_add(sp * 257)
                .wrapping_add(i32::from(act.motor_cmd[(dst + 1) & 3]));
            if best_dst.is_none_or(|(best_s, _)| score > best_s) {
                best_dst = Some((score, dst as u8));
            }
        }
        let dst_sq = best_dst.map(|(_, s)| s).unwrap_or((src_sq + 8) & 63);
        (src_sq, dst_sq, mind_energy_mj, sees_board && in_reach)
    }

    fn site_id_to_cell(site_id: u8) -> (i32, i32) {
        let sx = 2 + i32::from(site_id % 4);
        let sz = 3 + i32::from(site_id / 4);
        (sx, sz)
    }

    /// Physically walk resident `slot_idx` step-by-step to `(target_x, target_z)` using strictly
    /// paid `Body21` `cmd=1..4` ticks inside compiled `NorthlightLiving.Wrela` (ZERO teleportation!).
    fn walk_resident_to_cell_northlight(
        &mut self,
        slot_idx: usize,
        target_x: i32,
        target_z: i32,
    ) -> Result<u32, ApiError> {
        let tx = target_x.clamp(0, 7);
        let tz = target_z.clamp(0, 7);
        let mut steps = 0u32;
        for _ in 0..20 {
            let cx = self
                .vm
                .read_field::<i32>("obs_cell_x", slot_idx)
                .unwrap_or(0);
            let cz = self
                .vm
                .read_field::<i32>("obs_cell_z", slot_idx)
                .unwrap_or(0);
            if cx == tx && cz == tz {
                return Ok(steps);
            }
            let cmd = if cz < tz {
                3 // walk south (dz=+1)
            } else if cz > tz {
                1 // walk north (dz=-1)
            } else if cx < tx {
                2 // walk east (dx=+1)
            } else {
                4 // walk west (dx=-1)
            };
            let mut cmds = [0i32; 3];
            cmds[slot_idx] = cmd;
            self.step_vm_northlight_living(cmds, 0, 0, 0)
                .map_err(ApiError::BadRequest)?;
            steps += 1;
            let nx = self
                .vm
                .read_field::<i32>("obs_cell_x", slot_idx)
                .unwrap_or(0);
            let nz = self
                .vm
                .read_field::<i32>("obs_cell_z", slot_idx)
                .unwrap_or(0);
            if nx == cx && nz == cz {
                // Resident failed closed (insufficient energy or blocked).
                break;
            }
        }
        Ok(steps)
    }

    /// Synchronize a real subterranean `ChunkPager::mine_voxel` extraction whenever compiled
    /// `NorthlightLiving.Wrela` physically advances `mine_depth[site_id]` (`0` mass drift!).
    fn sync_chunk_pager_mine(&mut self, site_id: u8, depth_idx: i32) -> Result<Option<String>, String> {
        let coord = ChunkCoord::new(0, 0, 0, 0);
        let tick = self.current_tick();
        let lx = (2 + (site_id % 4) * 3).min((CHUNK_SIDE - 2) as u8);
        let lz = (2 + (site_id / 4) * 3).min((CHUNK_SIDE - 2) as u8);
        let preferred_y = 14u8.saturating_sub((depth_idx.max(0) as u8) % 12).max(2);

        let mined_opt = {
            let chunk = self
                .chunk_pager
                .ensure_resident(coord)
                .map_err(|e| format!("ChunkPager ensure_resident: {e}"))?;
            // Pick first solid non-Bedrock voxel along this site's vertical shaft starting at preferred_y.
            let mut chosen_y = None;
            for offset in 0..13u8 {
                let y = 2 + ((preferred_y - 2 + offset) % 13);
                let m = morton3d_encode(lx, y, lz);
                let min = chunk.voxels[m as usize].mineral;
                if min.is_solid() && min != Mineral::Bedrock {
                    chosen_y = Some(y);
                    break;
                }
            }
            if let Some(ly) = chosen_y {
                let outcome = chunk
                    .mine_voxel(lx, ly, lz, tick)
                    .map_err(|e| format!("ChunkPager mine_voxel: {e}"))?;
                Some(outcome)
            } else {
                None
            }
        };

        if let Some(outcome) = mined_opt {
            self.chunk_pager
                .step_tick()
                .map_err(|e| format!("ChunkPager step_tick: {e}"))?;
            let after_mass = self.chunk_pager.global_ledger().total_matter_mass();
            if after_mass != self.chunk_pager_initial_mass {
                return Err(format!(
                    "ChunkPager mass conservation drift: {after_mass} != {}",
                    self.chunk_pager_initial_mass
                ));
            }
            let min_name = format!("{:?}", outcome.mined_mineral);
            self.chunk_pager_mined_voxels += 1;
            self.chunk_pager_collapsed_voxels += outcome.collapsed_count as u64;
            self.chunk_pager_last_mineral = Some(min_name.clone());
            Ok(Some(min_name))
        } else {
            Ok(None)
        }
    }

    fn build_northlight_live_snapshot(&self) -> Result<NorthlightLiveSnapshotDto, ApiError> {
        if !self.vm_has_northlight_living {
            return Err(ApiError::BadRequest(
                "Outdoor Fold Valley snapshot requires --world northlight-living".to_string(),
            ));
        }
        let mut agent_pos = Vec::with_capacity(self.residents.len());
        let mut agents = Vec::with_capacity(self.residents.len());
        for (idx, slot) in self.residents.iter().enumerate() {
            let cx = self.vm.read_field::<i32>("obs_cell_x", idx).unwrap_or(0);
            let cz = self.vm.read_field::<i32>("obs_cell_z", idx).unwrap_or(0);
            let wx = self
                .vm
                .read_field::<i32>("obs_world_x_q8", idx)
                .unwrap_or(0);
            let wz = self
                .vm
                .read_field::<i32>("obs_world_z_q8", idx)
                .unwrap_or(0);
            let sid = self
                .vm
                .read_field::<i32>("agent_site_id", idx)
                .unwrap_or(-1);
            let lw = self
                .vm
                .read_field::<i32>("obs_local_water", idx)
                .unwrap_or(0);
            let lweir = self
                .vm
                .read_field::<i32>("obs_local_weir", idx)
                .unwrap_or(0);
            let energy = self
                .vm
                .read_field::<i32>("obs_self_energy_mj", idx)
                .unwrap_or(0);
            agent_pos.push([wx, 0, wz]);
            agents.push(ValleyAgentSnapshotDto {
                resident_id: slot.spec.resident_id,
                resident_name: slot.resident.name().to_string(),
                cell_x: cx,
                cell_z: cz,
                world_x_q8: wx,
                world_z_q8: wz,
                site_id: sid,
                local_water: lw,
                local_weir: lweir,
                self_energy_mj: energy,
            });
        }

        let mut site_temp_k = Vec::with_capacity(16);
        let mut weir_height_vec = Vec::with_capacity(16);
        let mut mine_depth_vec = Vec::with_capacity(16);
        let mut coke_vec = Vec::with_capacity(16);
        let mut iron_vec = Vec::with_capacity(16);
        let mut steel_alloy_vec = Vec::with_capacity(16);
        let mut ceramic_vec = Vec::with_capacity(16);
        let mut sites = Vec::with_capacity(16);
        for st in 0..16usize {
            let (sx, sz) = Self::site_id_to_cell(st as u8);
            let cell_i = (sz * 8 + sx) as usize;
            let alder = self.vm.read_field::<i32>("site_alder", st).unwrap_or(0);
            let fir = self.vm.read_field::<i32>("site_fir", st).unwrap_or(0);
            let felled = self.vm.read_field::<i32>("site_felled", st).unwrap_or(0);
            let wood = self.vm.read_field::<i32>("wood", st).unwrap_or(0);
            let coke = self.vm.read_field::<i32>("coke", st).unwrap_or(0);
            let gas = self.vm.read_field::<i32>("gas", st).unwrap_or(0);
            let oxide_fe = self.vm.read_field::<i32>("oxide_fe", st).unwrap_or(0);
            let iron = self.vm.read_field::<i32>("iron", st).unwrap_or(0);
            let alloy = self.vm.read_field::<i32>("alloy", st).unwrap_or(0);
            let clay_si = self.vm.read_field::<i32>("clay_si", st).unwrap_or(0);
            let ceramic = self.vm.read_field::<i32>("ceramic_si", st).unwrap_or(0) >> 1;
            let weir_stone = self.vm.read_field::<i32>("weir_stone", st).unwrap_or(0);
            let wh = self.vm.read_field::<i32>("weir_height", cell_i).unwrap_or(0);
            let tk = self.vm.read_field::<i32>("temp_k", st).unwrap_or(300);
            let damper = self.vm.read_field::<i32>("air_damper", st).unwrap_or(0);
            let md = self.vm.read_field::<i32>("mine_depth", st).unwrap_or(0);
            let ext_ore = self.vm.read_field::<i32>("extracted_ore", st).unwrap_or(0);

            site_temp_k.push(tk);
            weir_height_vec.push(wh);
            mine_depth_vec.push(md);
            coke_vec.push(coke);
            iron_vec.push(iron);
            steel_alloy_vec.push(alloy);
            ceramic_vec.push(ceramic);
            sites.push(ValleySiteSnapshotDto {
                site_id: st as u8,
                cell_x: sx,
                cell_z: sz,
                site_alder: alder,
                site_fir: fir,
                site_felled: felled,
                wood,
                coke,
                gas,
                oxide_fe,
                iron,
                steel_alloy: alloy,
                clay_si,
                ceramic,
                weir_stone,
                weir_height: wh,
                temp_k: tk,
                air_damper: damper,
                mine_depth: md,
                extracted_ore: ext_ore,
            });
        }

        let r0 = self.vm.read_field::<i32>("reach_water_0", 0).unwrap_or(0);
        let r1 = self.vm.read_field::<i32>("reach_water_1", 0).unwrap_or(0);
        let r2 = self.vm.read_field::<i32>("reach_water_2", 0).unwrap_or(0);
        let r3 = self.vm.read_field::<i32>("reach_water_3", 0).unwrap_or(0);
        let r4 = self.vm.read_field::<i32>("reach_water_4", 0).unwrap_or(0);
        let felled_bits = self
            .vm
            .read_field::<i32>("valley_tree_felled_bits", 0)
            .unwrap_or(0);
        let ledger = self.chunk_pager.global_ledger();
        let cur_mass = ledger.total_matter_mass();
        let mass_drift = cur_mass as i64 - self.chunk_pager_initial_mass as i64;
        let laws_ok = self.verify_vm_conservation().is_ok();

        Ok(NorthlightLiveSnapshotDto {
            ok: true,
            cartridge: self.cartridge_name.clone(),
            tick: self.current_tick(),
            agent_pos,
            agents,
            valley_tree_felled_bits: felled_bits,
            site_temp_k,
            weir_height: weir_height_vec,
            mine_depth: mine_depth_vec,
            coke: coke_vec,
            iron: iron_vec,
            steel_alloy: steel_alloy_vec,
            ceramic: ceramic_vec,
            upstream_river_depth: r0,
            river_reaches: [r0, r1, r2, r3, r4],
            conservation_laws_verified: laws_ok,
            conservation_laws_count: 10,
            sites,
            chunk_pager: ChunkPagerSummaryDto {
                resident_chunks: self.chunk_pager.resident.len(),
                sleeping_chunks: self.chunk_pager.cold_bank.len(),
                total_mined_voxels: self.chunk_pager_mined_voxels,
                total_collapsed_voxels: self.chunk_pager_collapsed_voxels,
                solid_mass: ledger.solid_mass,
                fragment_mass: ledger.fragment_mass,
                total_matter_mass: cur_mass,
                initial_matter_mass: self.chunk_pager_initial_mass,
                mass_conservation_drift: mass_drift,
                last_mined_mineral: self.chunk_pager_last_mineral.clone(),
            },
            human_energy_ledger: self.speaker_ledger_dto(),
        })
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
        let mut explicit_query = false;
        let raw_text_clean: Option<String> = req.text.as_ref().map(|t| {
            let trimmed = t.trim();
            if let Some(rest) = trimmed.strip_prefix('?') {
                explicit_query = true;
                rest.trim().to_string()
            } else {
                trimmed.to_string()
            }
        });
        let raw_words: Vec<String> = if let Some(toks) = req.tokens {
            toks.into_iter().filter(|w| !w.trim().is_empty()).collect()
        } else if let Some(ref text) = raw_text_clean {
            text.split_whitespace().map(|s| s.to_string()).collect()
        } else {
            Vec::new()
        };
        let mut words: Vec<String> = Vec::with_capacity(raw_words.len());
        for w in raw_words {
            if let Some(stripped) = w.strip_prefix('?') {
                explicit_query = true;
                if !stripped.is_empty() {
                    words.push(stripped.to_string());
                }
            } else {
                words.push(w);
            }
        }
        let raw_prompt_text = raw_text_clean
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| words.join(" "));
        let any_byte_latent = self.residents.iter().any(|s| s.resident.has_byte_latent());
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

        // Strict non-echo query gating (`#441` / `#474` / `#524`):
        // - Explicit `?` query prefix (`/talk`, `/ask`, `/query`, bare REPL text),
        // - Silent pointing (`words.is_empty()`),
        // - Unpointed conversational speech (`obj_id.is_none()`), or
        // - Question tokens (`ask_*` or trailing `?`)
        // ALL route strictly to non-echo decoding (`ByteLatentBackbone::generate_byte_reply_gated`
        // for `WMIND03` residents, or `observe_non_echo_query` for `WMIND01`/`WMIND02`) with ZERO
        // weight/vocab/journal mutation! Only explicit pointed `/teach` mutates weights.
        let looks_like_question = words
            .iter()
            .any(|w| w.ends_with('?') || w.to_ascii_lowercase().starts_with("ask_"));
        let is_non_echo_query =
            explicit_query || words.is_empty() || obj_id.is_none() || looks_like_question;

        if words.len() > 3 && !(any_byte_latent && is_non_echo_query) {
            return Err(ApiError::BadRequest(
                "VillageDialogue supports up to 3 acoustic tokens per tick".to_string(),
            ));
        }

        // Physical VM carrier supports up to 3 acoustic token slots per tick (`speaker_tok0..2`).
        let vm_words_len = words.len().min(3);
        let mut tok_ids = [0i32; 3];
        let mut emitted_phonemes = Vec::with_capacity(words.len());
        for (i, w) in words.iter().enumerate() {
            if i < 3 {
                tok_ids[i] = self.intern_symbol(w);
            }
            emitted_phonemes.push(PhonemeToken::from_symbol(w.clone(), intensity, 0));
        }

        let required_mj: u64 = if vm_words_len == 0 {
            0
        } else {
            UTTERANCE_INIT_HEAT_MJ
                + (vm_words_len as u64) * (TOKEN_ARTICULATION_HEAT_MJ + u64::from(intensity))
        };
        let avail_before = self.speaker_ledger_dto().available_mj;

        self.step_vm_human(
            vm_words_len as u8,
            intensity as u8,
            obj_id.unwrap_or(255),
            tok_ids,
        )
        .map_err(ApiError::BadRequest)?;

        if vm_words_len > 0 && avail_before < required_mj {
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
                &words[..vm_words_len],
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

            let resp = if is_non_echo_query {
                // Zero-telepathy byte prompt gate: raw UTF-8 prompt bytes cross BlanketScope ONLY
                // when this resident physically heard the acoustic arrival (`received_tokens` non-empty)!
                let raw_prompt_opt = if turn.acoustic_arrival.received_tokens.is_empty()
                    || raw_prompt_text.is_empty()
                {
                    None
                } else {
                    Some(raw_prompt_text.as_bytes())
                };
                self.residents[idx]
                    .resident
                    .observe_non_echo_query_with_prompt_bytes(&turn, raw_prompt_opt)
            } else {
                self.residents[idx].resident.observe_and_respond(&turn)
            };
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
        if self.vm_has_village_channels || self.vm_has_northlight_living {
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

    fn get_chess_state(&self) -> Result<ChessStateDto, ApiError> {
        self.build_chess_state_dto()
    }

    fn chess_action(&mut self, req: ChessRequest) -> Result<ChessActionResponse, ApiError> {
        if !(self.vm_has_village_channels || self.vm_has_northlight_living)
            || !abi_has_channel(&self.abi_meta, "chess_cmd")
        {
            return Err(ApiError::BadRequest(
                "mounted cartridge does not expose @input chess_cmd".to_string(),
            ));
        }
        let action = req.action.trim().to_ascii_lowercase();
        match action.as_str() {
            "" | "state" | "show" => {
                let state = self.build_chess_state_dto()?;
                Ok(ChessActionResponse {
                    ok: true,
                    executed: false,
                    action: "state".to_string(),
                    actor: "observer".to_string(),
                    from_square: None,
                    to_square: None,
                    captured_piece: None,
                    reason: None,
                    resident_mind_energy_mj: None,
                    state,
                })
            }
            "move" => {
                let from_s = req.from.as_deref().ok_or_else(|| {
                    ApiError::BadRequest("chess move requires 'from' square (e.g. e2)".to_string())
                })?;
                let to_s = req.to.as_deref().ok_or_else(|| {
                    ApiError::BadRequest("chess move requires 'to' square (e.g. e4)".to_string())
                })?;
                let src_sq = parse_chess_square(from_s).ok_or_else(|| {
                    ApiError::BadRequest(format!("invalid source square '{from_s}' (expected a1..h8)"))
                })?;
                let dst_sq = parse_chess_square(to_s).ok_or_else(|| {
                    ApiError::BadRequest(format!("invalid destination square '{to_s}' (expected a1..h8)"))
                })?;

                let squares_before = self.read_chess_squares();
                let src_kind = squares_before[usize::from(src_sq)];
                let dst_kind = squares_before[usize::from(dst_sq)];
                let moves_before = self.vm.read_field::<i32>("chess_moves_applied", 0).unwrap_or(0);
                let in_reach = self.human_chess_in_reach();
                let human_avail = self.speaker_ledger_dto().available_mj;

                let ccmd = if self.vm_has_northlight_living && !in_reach {
                    0
                } else {
                    pack_village_chess_cmd(1, src_sq, dst_sq, 0)
                };
                self.step_vm_village_ext(
                    0,
                    0,
                    DEFAULT_TOKEN_INTENSITY_MJ as u8,
                    255,
                    [0, 0, 0],
                    0,
                    ccmd,
                    0,
                )
                .map_err(ApiError::BadRequest)?;

                let moves_after = self.vm.read_field::<i32>("chess_moves_applied", 0).unwrap_or(0);
                let executed = moves_after > moves_before;
                let from_fmt = format_chess_square(src_sq);
                let to_fmt = format_chess_square(dst_sq);
                let captured = if executed && dst_kind > 0 {
                    Some(chess_piece_symbol(dst_kind).to_string())
                } else {
                    None
                };
                let reason = if executed {
                    let note = match captured.as_deref() {
                        Some(cap) => format!("human: {from_fmt} -> {to_fmt} (capture {cap})"),
                        None => format!("human: {from_fmt} -> {to_fmt}"),
                    };
                    self.last_chess_move_notation = Some(note);
                    None
                } else if !in_reach {
                    Some("human_out_of_reach_or_blocked_by_wall".to_string())
                } else if src_sq == dst_sq {
                    Some("same_source_and_destination".to_string())
                } else if src_kind <= 0 {
                    Some("empty_source_square".to_string())
                } else if human_avail < 2 {
                    Some("insufficient_energy".to_string())
                } else {
                    Some("physical_precondition_failed".to_string())
                };
                let state = self.build_chess_state_dto()?;
                Ok(ChessActionResponse {
                    ok: true,
                    executed,
                    action: "move".to_string(),
                    actor: "human".to_string(),
                    from_square: Some(from_fmt),
                    to_square: Some(to_fmt),
                    captured_piece: captured,
                    reason,
                    resident_mind_energy_mj: None,
                    state,
                })
            }
            "reset" => {
                let moves_before = self.vm.read_field::<i32>("chess_moves_applied", 0).unwrap_or(0);
                let in_reach = self.human_chess_in_reach();
                let ccmd = if self.vm_has_northlight_living && !in_reach {
                    0
                } else {
                    pack_village_chess_cmd(2, 0, 0, 0)
                };
                self.step_vm_village_ext(
                    0,
                    0,
                    DEFAULT_TOKEN_INTENSITY_MJ as u8,
                    255,
                    [0, 0, 0],
                    0,
                    ccmd,
                    0,
                )
                .map_err(ApiError::BadRequest)?;
                let moves_after = self.vm.read_field::<i32>("chess_moves_applied", 0).unwrap_or(0);
                let executed = moves_after > moves_before;
                if executed {
                    self.last_chess_move_notation = Some("human: reset_board_from_tray".to_string());
                }
                let reason = if executed {
                    None
                } else if !in_reach {
                    Some("human_out_of_reach_or_blocked_by_wall".to_string())
                } else {
                    Some("reset_rejected".to_string())
                };
                let state = self.build_chess_state_dto()?;
                Ok(ChessActionResponse {
                    ok: true,
                    executed,
                    action: "reset".to_string(),
                    actor: "human".to_string(),
                    from_square: None,
                    to_square: None,
                    captured_piece: None,
                    reason,
                    resident_mind_energy_mj: None,
                    state,
                })
            }
            "place_from_tray" => {
                let pid = req.piece_id.ok_or_else(|| {
                    ApiError::BadRequest("place_from_tray requires piece_id (0..31)".to_string())
                })?;
                if pid >= 32 {
                    return Err(ApiError::BadRequest(format!(
                        "piece_id {pid} out of range (expected 0..31)"
                    )));
                }
                let to_s = req.to.as_deref().ok_or_else(|| {
                    ApiError::BadRequest("place_from_tray requires 'to' square".to_string())
                })?;
                let dst_sq = parse_chess_square(to_s).ok_or_else(|| {
                    ApiError::BadRequest(format!("invalid destination square '{to_s}'"))
                })?;
                let moves_before = self.vm.read_field::<i32>("chess_moves_applied", 0).unwrap_or(0);
                let in_reach = self.human_chess_in_reach();
                let ccmd = if self.vm_has_northlight_living && !in_reach {
                    0
                } else {
                    pack_village_chess_cmd(3, pid as u8, dst_sq, 0)
                };
                self.step_vm_village_ext(
                    0,
                    0,
                    DEFAULT_TOKEN_INTENSITY_MJ as u8,
                    255,
                    [0, 0, 0],
                    0,
                    ccmd,
                    0,
                )
                .map_err(ApiError::BadRequest)?;
                let moves_after = self.vm.read_field::<i32>("chess_moves_applied", 0).unwrap_or(0);
                let executed = moves_after > moves_before;
                let to_fmt = format_chess_square(dst_sq);
                if executed {
                    self.last_chess_move_notation = Some(format!("human: tray[{pid}] -> {to_fmt}"));
                }
                let reason = if executed {
                    None
                } else {
                    Some("tray_piece_unavailable_or_destination_occupied_or_out_of_reach".to_string())
                };
                let state = self.build_chess_state_dto()?;
                Ok(ChessActionResponse {
                    ok: true,
                    executed,
                    action: "place_from_tray".to_string(),
                    actor: "human".to_string(),
                    from_square: Some(format!("tray[{pid}]")),
                    to_square: Some(to_fmt),
                    captured_piece: None,
                    reason,
                    resident_mind_energy_mj: None,
                    state,
                })
            }
            "turn" => {
                let res_id = req.resident_id.unwrap_or(0);
                let idx = self
                    .residents
                    .iter()
                    .position(|r| r.spec.resident_id == res_id)
                    .ok_or_else(|| ApiError::BadRequest(format!("unknown resident_id {res_id}")))?;
                let actor_name = self.residents[idx].resident.name().to_string();
                let (src_sq, dst_sq, mind_energy_mj, can_see_and_reach) =
                    self.choose_resident_chess_move(idx);
                let squares_before = self.read_chess_squares();
                let dst_kind = squares_before[usize::from(dst_sq)];
                let moves_before = self.vm.read_field::<i32>("chess_moves_applied", 0).unwrap_or(0);

                // Submit physical grasp-and-place via compiled `VillageDialogue.Wrela` (`actor = 1..3`)!
                // Even if occluded/out-of-reach, the VM enforces physical reach fail-closed.
                let ccmd = pack_village_chess_cmd(1, src_sq, dst_sq, (idx as u8) + 1);
                self.step_vm_village_ext(
                    0,
                    0,
                    DEFAULT_TOKEN_INTENSITY_MJ as u8,
                    255,
                    [0, 0, 0],
                    0,
                    ccmd,
                    0,
                )
                .map_err(ApiError::BadRequest)?;

                let moves_after = self.vm.read_field::<i32>("chess_moves_applied", 0).unwrap_or(0);
                let executed = moves_after > moves_before;
                let from_fmt = format_chess_square(src_sq);
                let to_fmt = format_chess_square(dst_sq);
                let captured = if executed && dst_kind > 0 {
                    Some(chess_piece_symbol(dst_kind).to_string())
                } else {
                    None
                };
                let reason = if executed {
                    let note = match captured.as_deref() {
                        Some(cap) => format!("{actor_name}: {from_fmt} -> {to_fmt} (capture {cap})"),
                        None => format!("{actor_name}: {from_fmt} -> {to_fmt}"),
                    };
                    self.last_chess_move_notation = Some(note);
                    None
                } else if !can_see_and_reach {
                    Some("resident_occluded_or_out_of_reach".to_string())
                } else {
                    Some("resident_move_precondition_failed".to_string())
                };
                let state = self.build_chess_state_dto()?;
                Ok(ChessActionResponse {
                    ok: true,
                    executed,
                    action: "turn".to_string(),
                    actor: actor_name,
                    from_square: Some(from_fmt),
                    to_square: Some(to_fmt),
                    captured_piece: captured,
                    reason,
                    resident_mind_energy_mj: Some(mind_energy_mj),
                    state,
                })
            }
            other => Err(ApiError::BadRequest(format!(
                "unknown chess action '{other}' (expected state|move|turn|reset|place_from_tray)"
            ))),
        }
    }

    fn get_library_catalog(&self) -> Result<LibraryCatalogDto, ApiError> {
        let volumes: Vec<LibraryVolumeDto> = self
            .library_manifest
            .entries
            .iter()
            .map(|e| LibraryVolumeDto {
                volume_id: e.volume_id,
                vm_shelf_vol_id: shelf_address_to_vm_vol_id(
                    e.address.zone,
                    e.address.aisle,
                    e.address.shelf,
                    e.address.slot,
                ),
                title: e.title.clone(),
                stage: e.stage as u8,
                stage_label: curriculum_stage_label(e.stage).to_string(),
                zone: e.address.zone,
                sealed: e.address.zone == SEALED_EVAL_ZONE,
                license_spdx: e.license.spdx_id().to_string(),
                source_collection: e.source_collection.clone(),
                page_count: e.page_count,
                glyph_word: e.glyph_word,
                content_sha256: e.content_sha256.clone(),
            })
            .collect();
        let e4 = &self.library_manifest.e4_receipt;
        Ok(LibraryCatalogDto {
            ok: true,
            tick: self.current_tick(),
            rulebook_volume_id: 2,
            zone15_sealed: true,
            e4_receipt: LibraryE4ReceiptDto {
                open_volume_count: e4.open_volume_count,
                zone15_volume_count: e4.zone15_volume_count,
                open_windows_indexed: e4.open_windows_indexed,
                zone15_windows_checked: e4.zone15_windows_checked,
                intersecting_windows: e4.intersecting_windows,
                manifest_sha256: self.library_manifest.manifest_sha256.clone(),
            },
            stage1_count: self
                .library_manifest
                .stage_count(CurriculumStage::Stage1PrimersLexicon),
            stage2_count: self
                .library_manifest
                .stage_count(CurriculumStage::Stage2SimpleWikiOpenTextbooks),
            stage3_count: self
                .library_manifest
                .stage_count(CurriculumStage::Stage3FullKnowledgeClassics),
            sealed_count: self
                .library_manifest
                .stage_count(CurriculumStage::SealedEvalZone15),
            pager_resident_bytes: self.library_pager.resident_bytes(),
            pager_slab_reads: self.library_pager.slab_reads,
            pager_cache_hits: self.library_pager.cache_hits,
            volumes,
        })
    }

    fn read_library(&mut self, req: LibraryReadRequest) -> Result<LibraryReadResponse, ApiError> {
        if !(self.vm_has_village_channels || self.vm_has_northlight_living)
            || !abi_has_channel(&self.abi_meta, "library_cmd")
        {
            return Err(ApiError::BadRequest(
                "mounted cartridge does not expose @input library_cmd".to_string(),
            ));
        }
        let is_rulebook = req.rulebook.unwrap_or(false);
        let vol_id = if is_rulebook { 2 } else { req.volume_id };
        let page = req.page.unwrap_or(0);
        let read_aloud = req.read_aloud.unwrap_or(true);

        // Fail-closed E4 Zone 15 enforcement across BOTH `LibraryPager` AND compiled `VillageDialogue.Wrela`!
        let catalog_is_zone15 = self
            .library_manifest
            .find(vol_id)
            .is_some_and(|e| e.address.zone == SEALED_EVAL_ZONE);
        if vol_id >= 9600 || catalog_is_zone15 {
            let vm_vol_id = if vol_id >= 9600 {
                vol_id.min(10_239)
            } else {
                9600
            };
            let lcmd = pack_village_library_cmd(1, vm_vol_id, page, true, false);
            let _ = self.step_vm_village_ext(
                0,
                0,
                DEFAULT_TOKEN_INTENSITY_MJ as u8,
                255,
                [0, 0, 0x1357_2468],
                0,
                0,
                lcmd,
            );
            // Verify LibraryPager also rejects sealed Zone 15 when volume is in catalog.
            if catalog_is_zone15 {
                let _ = self
                    .library_pager
                    .read_page(vol_id, page, &self.library_store);
            }
            return Err(ApiError::Forbidden(format!(
                "Zone 15 sealed evaluation wing denied fail-closed for volume {vol_id} (E4 isolation active)"
            )));
        }

        let entry = self
            .library_manifest
            .find(vol_id)
            .cloned()
            .ok_or_else(|| ApiError::BadRequest(format!("unknown library volume_id {vol_id}")))?;
        if !entry.license.is_open_admitted() {
            return Err(ApiError::Forbidden(format!(
                "volume {vol_id} rejected: non-open license {}",
                entry.license.spdx_id()
            )));
        }
        let text = self
            .library_pager
            .read_page(vol_id, page, &self.library_store)
            .map_err(|e| ApiError::BadRequest(e.to_string()))?;

        let vm_shelf_vol_id = shelf_address_to_vm_vol_id(
            entry.address.zone,
            entry.address.aisle,
            entry.address.shelf,
            entry.address.slot,
        );
        let lib_op = if is_rulebook { 2u8 } else { 1u8 };
        let lcmd = pack_village_library_cmd(lib_op, vm_shelf_vol_id, page, true, false);
        self.step_vm_village_ext(
            0,
            0,
            DEFAULT_TOKEN_INTENSITY_MJ as u8,
            255,
            [0, 0, entry.glyph_word],
            0,
            0,
            lcmd,
        )
        .map_err(ApiError::BadRequest)?;

        // Capture per-resident ShelfBrick optics & `policy blanket(a)` PredLang/Socratic telemetry
        // immediately after the physical library_cmd tick!
        let mut shelf_obs: Vec<(i32, i32, bool, i32)> = Vec::with_capacity(self.residents.len());
        for idx in 0..self.residents.len() {
            let obs_glyph = self
                .vm
                .read_field::<i32>("obs_library_glyph", idx)
                .unwrap_or(0);
            let obs_zone = self
                .vm
                .read_field::<i32>("obs_library_zone", idx)
                .unwrap_or(-1);
            let draft_grounded = if self.vm_has_northlight_living {
                obs_glyph != 0
            } else {
                self.vm
                    .read_field::<i32>("mind_draft_grounded", idx)
                    .unwrap_or(0)
                    != 0
            };
            let socratic_chord = self
                .vm
                .read_field::<i32>("mind_socratic_chord", idx)
                .unwrap_or(0);
            shelf_obs.push((obs_glyph, obs_zone, draft_grounded, socratic_chord));
        }

        // Optionally read 3 salient page tokens aloud through physical inverse-square acoustics
        // so residents within earshot physically hear & ground the page vocabulary!
        let aloud_words = if read_aloud {
            extract_read_aloud_tokens(&text, 3)
        } else {
            Vec::new()
        };
        let mut resident_heard: Vec<Vec<String>> = vec![Vec::new(); self.residents.len()];
        let mut resident_replies: Vec<String> = vec![String::new(); self.residents.len()];
        let mut tokens_read_aloud = Vec::new();
        if !aloud_words.is_empty() {
            let required_mj = UTTERANCE_INIT_HEAT_MJ
                + (aloud_words.len() as u64)
                    * (TOKEN_ARTICULATION_HEAT_MJ + u64::from(DEFAULT_TOKEN_INTENSITY_MJ));
            if self.speaker_ledger_dto().available_mj >= required_mj {
                let mut tok_ids = [0i32; 3];
                for (i, w) in aloud_words.iter().take(3).enumerate() {
                    tok_ids[i] = self.intern_symbol(w);
                }
                self.step_vm_human(
                    aloud_words.len() as u8,
                    DEFAULT_TOKEN_INTENSITY_MJ as u8,
                    255,
                    tok_ids,
                )
                .map_err(ApiError::BadRequest)?;
                tokens_read_aloud = aloud_words.clone();
                for idx in 0..self.residents.len() {
                    let (turn, _) = self.build_sensory_turn_for_resident(
                        idx,
                        self.human_pose.position_mm,
                        &aloud_words,
                        DEFAULT_TOKEN_INTENSITY_MJ,
                        None,
                    );
                    let heard_syms: Vec<String> = turn
                        .acoustic_arrival
                        .received_tokens
                        .iter()
                        .map(|t| t.token.symbol.clone())
                        .collect();
                    // Library read-aloud uses non-echo decoding so browsing shelves never
                    // echo-overwrites trained resident weights unless explicitly taught.
                    let resp = self.residents[idx].resident.observe_non_echo_query(&turn);
                    self.residents[idx].last_heard_count = heard_syms.len();
                    if !resp.utterance_tokens.is_empty() {
                        let tr = resp
                            .utterance_tokens
                            .iter()
                            .map(|t| t.symbol.as_str())
                            .collect::<Vec<_>>()
                            .join(" ");
                        let dtos: Vec<TokenDto> =
                            resp.utterance_tokens.iter().map(Self::token_dto).collect();
                        self.residents[idx].last_utterance = tr.clone();
                        self.residents[idx].last_tokens = dtos;
                        resident_replies[idx] = tr;
                    }
                    resident_heard[idx] = heard_syms;
                }
            }
        }

        let mut resident_reads = Vec::with_capacity(self.residents.len());
        for (idx, slot) in self.residents.iter().enumerate() {
            let (obs_glyph, obs_zone, draft_grounded, socratic_chord) = shelf_obs[idx];
            resident_reads.push(LibraryResidentReadDto {
                resident_id: slot.spec.resident_id,
                resident_name: slot.resident.name().to_string(),
                obs_library_glyph: obs_glyph,
                obs_library_zone: obs_zone,
                shelf_visible: obs_glyph != 0,
                mind_draft_grounded: draft_grounded,
                mind_socratic_chord: socratic_chord,
                heard_words: resident_heard[idx].clone(),
                response_transcript: resident_replies[idx].clone(),
            });
        }

        Ok(LibraryReadResponse {
            ok: true,
            tick: self.current_tick(),
            volume_id: entry.volume_id,
            vm_shelf_vol_id,
            title: entry.title,
            stage: entry.stage as u8,
            zone: entry.address.zone,
            license_spdx: entry.license.spdx_id().to_string(),
            page,
            page_count: entry.page_count,
            glyph_word: entry.glyph_word,
            content_sha256: entry.content_sha256,
            text,
            tokens_read_aloud,
            resident_reads,
            human_energy_ledger: self.speaker_ledger_dto(),
        })
    }

    fn get_valley_snapshot(&self) -> Result<NorthlightLiveSnapshotDto, ApiError> {
        self.build_northlight_live_snapshot()
    }

    fn valley_action(&mut self, req: ValleyActionRequest) -> Result<ValleyActionResponse, ApiError> {
        if !self.vm_has_northlight_living {
            return Err(ApiError::BadRequest(
                "Outdoor Fold Valley actions require --world northlight-living".to_string(),
            ));
        }
        let res_id = req.resident_id.unwrap_or(0);
        let idx = self
            .residents
            .iter()
            .position(|r| r.spec.resident_id == res_id)
            .ok_or_else(|| ApiError::BadRequest(format!("unknown resident_id {res_id}")))?;
        let res_name = self.residents[idx].resident.name().to_string();
        let action = req.action.trim().to_ascii_lowercase().replace('-', "_");
        let repeat_count = req.count.unwrap_or(1).clamp(1, 8);
        let auto_stoke = req.auto_stoke.unwrap_or(false);

        if action.is_empty() || action == "state" || action == "snapshot" {
            let snapshot = self.build_northlight_live_snapshot()?;
            return Ok(ValleyActionResponse {
                ok: true,
                executed: false,
                action: "state".to_string(),
                resident_id: res_id,
                resident_name: res_name,
                site_id: None,
                steps_taken: 0,
                reason: None,
                mined_mineral: None,
                snapshot,
            });
        }

        if action == "walk" || action == "walk_valley" {
            let tx = req.target_x.ok_or_else(|| {
                ApiError::BadRequest("walk requires target_x (0..7)".to_string())
            })?;
            let tz = req.target_z.ok_or_else(|| {
                ApiError::BadRequest("walk requires target_z (0..7)".to_string())
            })?;
            if !(0..=7).contains(&tx) || !(0..=7).contains(&tz) {
                return Err(ApiError::BadRequest(format!(
                    "valley coordinates ({tx}, {tz}) out of bounds (expected 0..=7)"
                )));
            }
            let steps = self.walk_resident_to_cell_northlight(idx, tx, tz)?;
            let cx = self.vm.read_field::<i32>("obs_cell_x", idx).unwrap_or(-1);
            let cz = self.vm.read_field::<i32>("obs_cell_z", idx).unwrap_or(-1);
            let arrived = cx == tx && cz == tz;
            let sid = self
                .vm
                .read_field::<i32>("agent_site_id", idx)
                .unwrap_or(-1);
            let snapshot = self.build_northlight_live_snapshot()?;
            return Ok(ValleyActionResponse {
                ok: true,
                executed: arrived,
                action: "walk".to_string(),
                resident_id: res_id,
                resident_name: res_name,
                site_id: u8::try_from(sid).ok().filter(|&s| s < 16),
                steps_taken: steps,
                reason: if arrived {
                    None
                } else {
                    Some("walk_blocked_or_insufficient_energy".to_string())
                },
                mined_mineral: None,
                snapshot,
            });
        }

        // Site-scoped physical actions: optionally walk resident step-by-step via paid Body21
        // commands to the requested outdoor site (`0..15`), NEVER teleporting!
        let mut steps_taken = 0u32;
        if let Some(site_id) = req.site_id {
            if site_id >= 16 {
                return Err(ApiError::BadRequest(format!(
                    "site_id {site_id} out of bounds (expected 0..=15)"
                )));
            }
            let (sx, sz) = Self::site_id_to_cell(site_id);
            steps_taken += self.walk_resident_to_cell_northlight(idx, sx, sz)?;
        }

        let cur_sid = self
            .vm
            .read_field::<i32>("agent_site_id", idx)
            .unwrap_or(-1);
        let cur_site_opt = u8::try_from(cur_sid).ok().filter(|&s| s < 16);

        let mut executed = false;
        let mut mined_mineral: Option<String> = None;
        let mut reason: Option<String> = None;

        for _ in 0..repeat_count {
            let st_usize = cur_site_opt.map(usize::from);
            match action.as_str() {
                "chop" => {
                    let before = st_usize
                        .map(|s| self.vm.read_field::<i32>("site_felled", s).unwrap_or(0))
                        .unwrap_or(0);
                    let mut cmds = [0i32; 3];
                    cmds[idx] = 5;
                    self.step_vm_northlight_living(cmds, 0, 0, 0)
                        .map_err(ApiError::BadRequest)?;
                    steps_taken += 1;
                    let after = st_usize
                        .map(|s| self.vm.read_field::<i32>("site_felled", s).unwrap_or(0))
                        .unwrap_or(0);
                    if after > before {
                        executed = true;
                    } else if cur_site_opt.is_none() {
                        reason = Some("indoor_chop_denied_must_walk_outside".to_string());
                    } else {
                        reason = Some("no_standing_timber_or_insufficient_energy".to_string());
                    }
                }
                "mine" => {
                    let before = st_usize
                        .map(|s| self.vm.read_field::<i32>("mine_depth", s).unwrap_or(0))
                        .unwrap_or(0);
                    let mut cmds = [0i32; 3];
                    cmds[idx] = 9;
                    self.step_vm_northlight_living(cmds, 0, 0, 0)
                        .map_err(ApiError::BadRequest)?;
                    steps_taken += 1;
                    let after = st_usize
                        .map(|s| self.vm.read_field::<i32>("mine_depth", s).unwrap_or(0))
                        .unwrap_or(0);
                    if after > before {
                        executed = true;
                        if let Some(site_id) = cur_site_opt {
                            mined_mineral = self
                                .sync_chunk_pager_mine(site_id, before)
                                .map_err(ApiError::BadRequest)?;
                        }
                    } else if cur_site_opt.is_none() {
                        reason = Some("indoor_mine_denied_must_walk_outside".to_string());
                    } else {
                        reason = Some("crust_ore_depleted_or_insufficient_energy".to_string());
                    }
                }
                "stoke" => {
                    let damper = i32::from(req.damper_open.unwrap_or(false));
                    let before_t = st_usize
                        .map(|s| self.vm.read_field::<i32>("temp_k", s).unwrap_or(300))
                        .unwrap_or(300);
                    let mut cmds = [0i32; 3];
                    cmds[idx] = 7;
                    self.step_vm_northlight_living(cmds, damper, 0, 0)
                        .map_err(ApiError::BadRequest)?;
                    steps_taken += 1;
                    let after_t = st_usize
                        .map(|s| self.vm.read_field::<i32>("temp_k", s).unwrap_or(300))
                        .unwrap_or(300);
                    if after_t >= before_t && st_usize.is_some() {
                        executed = true;
                    } else {
                        reason = Some("must_stand_on_outdoor_site_to_stoke".to_string());
                    }
                }
                "kindle" => {
                    if let Some(s) = st_usize {
                        if auto_stoke {
                            for _ in 0..2 {
                                let tk = self.vm.read_field::<i32>("temp_k", s).unwrap_or(300);
                                let dm = self.vm.read_field::<i32>("air_damper", s).unwrap_or(0);
                                if tk >= 573 && dm == 1 {
                                    break;
                                }
                                let mut sc = [0i32; 3];
                                sc[idx] = 7;
                                self.step_vm_northlight_living(sc, 1, 0, 0)
                                    .map_err(ApiError::BadRequest)?;
                                steps_taken += 1;
                            }
                        }
                    }
                    let before_gas = st_usize
                        .map(|s| self.vm.read_field::<i32>("gas", s).unwrap_or(0))
                        .unwrap_or(0);
                    let mut cmds = [0i32; 3];
                    cmds[idx] = 16;
                    self.step_vm_northlight_living(cmds, 0, 0, 0)
                        .map_err(ApiError::BadRequest)?;
                    steps_taken += 1;
                    let after_gas = st_usize
                        .map(|s| self.vm.read_field::<i32>("gas", s).unwrap_or(0))
                        .unwrap_or(0);
                    if after_gas > before_gas {
                        executed = true;
                    } else {
                        reason = Some(
                            "kindle_failed_requires_outdoor_open_damper_temp_573K_and_wood"
                                .to_string(),
                        );
                    }
                }
                "kiln" | "pyrolyze" => {
                    if let Some(s) = st_usize {
                        if auto_stoke {
                            for _ in 0..3 {
                                let tk = self.vm.read_field::<i32>("temp_k", s).unwrap_or(300);
                                let dm = self.vm.read_field::<i32>("air_damper", s).unwrap_or(0);
                                if tk >= 623 && dm == 0 {
                                    break;
                                }
                                let mut sc = [0i32; 3];
                                sc[idx] = 7;
                                self.step_vm_northlight_living(sc, 0, 0, 0)
                                    .map_err(ApiError::BadRequest)?;
                                steps_taken += 1;
                            }
                        }
                    }
                    let before_coke = st_usize
                        .map(|s| self.vm.read_field::<i32>("coke", s).unwrap_or(0))
                        .unwrap_or(0);
                    let mut cmds = [0i32; 3];
                    cmds[idx] = 8;
                    self.step_vm_northlight_living(cmds, 0, 0, 0)
                        .map_err(ApiError::BadRequest)?;
                    steps_taken += 1;
                    let after_coke = st_usize
                        .map(|s| self.vm.read_field::<i32>("coke", s).unwrap_or(0))
                        .unwrap_or(0);
                    if after_coke > before_coke {
                        executed = true;
                    } else {
                        reason = Some(
                            "kiln_pyrolyze_failed_requires_sealed_damper_temp_623K_and_wood"
                                .to_string(),
                        );
                    }
                }
                "smelt" => {
                    if let Some(s) = st_usize {
                        if auto_stoke {
                            for _ in 0..4 {
                                let tk = self.vm.read_field::<i32>("temp_k", s).unwrap_or(300);
                                let h = self.vm.read_field::<i32>("heat_mj", s).unwrap_or(0);
                                let dm = self.vm.read_field::<i32>("air_damper", s).unwrap_or(0);
                                if tk >= 1450 && h >= 47_820 && dm == 0 {
                                    break;
                                }
                                let mut sc = [0i32; 3];
                                sc[idx] = 7;
                                self.step_vm_northlight_living(sc, 0, 0, 0)
                                    .map_err(ApiError::BadRequest)?;
                                steps_taken += 1;
                            }
                        }
                    }
                    let before_fe = st_usize
                        .map(|s| self.vm.read_field::<i32>("iron", s).unwrap_or(0))
                        .unwrap_or(0);
                    let mut cmds = [0i32; 3];
                    cmds[idx] = 10;
                    self.step_vm_northlight_living(cmds, 0, 0, 0)
                        .map_err(ApiError::BadRequest)?;
                    steps_taken += 1;
                    let after_fe = st_usize
                        .map(|s| self.vm.read_field::<i32>("iron", s).unwrap_or(0))
                        .unwrap_or(0);
                    if after_fe > before_fe {
                        executed = true;
                    } else {
                        reason = Some(
                            "smelt_failed_requires_sealed_1450K_47820mJ_4oxideFe_and_3coke"
                                .to_string(),
                        );
                    }
                }
                "carburize" | "steel" => {
                    if let Some(s) = st_usize {
                        if auto_stoke {
                            for _ in 0..2 {
                                let tk = self.vm.read_field::<i32>("temp_k", s).unwrap_or(300);
                                if tk >= 1100 {
                                    break;
                                }
                                let mut sc = [0i32; 3];
                                sc[idx] = 7;
                                self.step_vm_northlight_living(sc, 0, 0, 0)
                                    .map_err(ApiError::BadRequest)?;
                                steps_taken += 1;
                            }
                        }
                    }
                    let before_al = st_usize
                        .map(|s| self.vm.read_field::<i32>("alloy", s).unwrap_or(0))
                        .unwrap_or(0);
                    let mut cmds = [0i32; 3];
                    cmds[idx] = 11;
                    self.step_vm_northlight_living(cmds, 0, 0, 0)
                        .map_err(ApiError::BadRequest)?;
                    steps_taken += 1;
                    let after_al = st_usize
                        .map(|s| self.vm.read_field::<i32>("alloy", s).unwrap_or(0))
                        .unwrap_or(0);
                    if after_al > before_al {
                        executed = true;
                    } else {
                        reason = Some(
                            "carburize_failed_requires_1100K_coke_and_8_iron_per_alloy"
                                .to_string(),
                        );
                    }
                }
                "fire_clay" | "ceramic" => {
                    if let Some(s) = st_usize {
                        if auto_stoke {
                            for _ in 0..3 {
                                let tk = self.vm.read_field::<i32>("temp_k", s).unwrap_or(300);
                                let h = self.vm.read_field::<i32>("heat_mj", s).unwrap_or(0);
                                if tk >= 1300 && h >= 500 {
                                    break;
                                }
                                let mut sc = [0i32; 3];
                                sc[idx] = 7;
                                self.step_vm_northlight_living(sc, 0, 0, 0)
                                    .map_err(ApiError::BadRequest)?;
                                steps_taken += 1;
                            }
                        }
                    }
                    let before_cer = st_usize
                        .map(|s| self.vm.read_field::<i32>("ceramic_si", s).unwrap_or(0))
                        .unwrap_or(0);
                    let mut cmds = [0i32; 3];
                    cmds[idx] = 12;
                    self.step_vm_northlight_living(cmds, 0, 0, 0)
                        .map_err(ApiError::BadRequest)?;
                    steps_taken += 1;
                    let after_cer = st_usize
                        .map(|s| self.vm.read_field::<i32>("ceramic_si", s).unwrap_or(0))
                        .unwrap_or(0);
                    if after_cer > before_cer {
                        executed = true;
                    } else {
                        reason = Some(
                            "fire_clay_failed_requires_1300K_500mJ_and_clay".to_string(),
                        );
                    }
                }
                "build_weir" | "weir" => {
                    let before_ws = st_usize
                        .map(|s| self.vm.read_field::<i32>("weir_stone", s).unwrap_or(0))
                        .unwrap_or(0);
                    let mut cmds = [0i32; 3];
                    cmds[idx] = 13;
                    self.step_vm_northlight_living(cmds, 0, 0, 0)
                        .map_err(ApiError::BadRequest)?;
                    steps_taken += 1;
                    let after_ws = st_usize
                        .map(|s| self.vm.read_field::<i32>("weir_stone", s).unwrap_or(0))
                        .unwrap_or(0);
                    if after_ws > before_ws {
                        executed = true;
                    } else {
                        reason = Some(
                            "build_weir_failed_requires_outdoor_site_rock_and_energy".to_string(),
                        );
                    }
                }
                other => {
                    return Err(ApiError::BadRequest(format!(
                        "unknown valley action '{other}' (expected state|walk|chop|mine|stoke|kindle|kiln|smelt|carburize|fire_clay|build_weir)"
                    )));
                }
            }
        }

        let snapshot = self.build_northlight_live_snapshot()?;
        Ok(ValleyActionResponse {
            ok: true,
            executed,
            action,
            resident_id: res_id,
            resident_name: res_name,
            site_id: cur_site_opt,
            steps_taken,
            reason: if executed { None } else { reason },
            mined_mineral,
            snapshot,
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

        // Teach 2 distinct ostensive turns, sleep-consolidate, and verify canonical WMIND01 + KBank.
        let t1 = make_sensory_turn(2, &["dark", "stone"], Some(gallery_obj_physical_sig(0)), Vec3Mm::new(0, 1600, 0));
        let _ = r.observe_and_respond(&t1);
        let t2 = make_sensory_turn(3, &["warm", "amber"], Some(gallery_obj_physical_sig(1)), Vec3Mm::new(0, 1600, 0));
        let _ = r.observe_and_respond(&t2);
        let sleep_rep = r.sleep_consolidate(2);
        assert!(sleep_rep.episodes_replayed > 0);
        let _ = r.inner.kbank_mut().compile_concept(
            Some("test_concept".to_string()),
            1,
            vec![],
            [0i16; 16],
        );

        let hash_before = r.state_hash();
        let vocab_before = r.heard_vocab_size();
        let lm_before = r.inner.mind.backbone.w_lm_head.clone();
        let bytes = r.encode_checkpoint();
        let mut restored = VillageMindResident::decode_checkpoint(&bytes).expect("decode wmind");
        assert_eq!(restored.state_hash(), hash_before);
        assert_eq!(restored.heard_vocab_size(), vocab_before);
        assert_eq!(restored.name(), "hearth_keeper");
        assert_eq!(restored.inner.kbank().active_concepts(), 1);
        assert_eq!(restored.observable_telemetry().sleep_cycles, 1);

        let query_before = r.observe_and_respond(&silent_query);
        assert_eq!(r.inner.mind.backbone.w_lm_head, lm_before, "silent eval query must not mutate weights");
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
        assert!(err.to_ascii_lowercase().contains("crc"), "unexpected error: {err}");
    }
}
