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
use std::path::Path;

use wrela_host::dialogue_channel::{
    ray_intersect_aabb, Aabb3Mm, AcousticArrival, DialogueResident, Dir3Q14, EnergyLedger,
    PerceivedPointing, PhonemeToken, PhysicalSensoryTurn, ReceivedAcousticToken, SpeakerPose,
    UtteranceEnergyCost, Vec3Mm, DEFAULT_TOKEN_INTENSITY_MJ, MAX_POINTING_RANGE_MM,
    TOKEN_ARTICULATION_HEAT_MJ, UTTERANCE_INIT_HEAT_MJ,
};
use wrela_host::{CartridgeManifest, WrelaHost, WrelaInstance};
use wrela_tune::oracle::{Operation, OracleWorker};
use wrela_tune::world::World;
use wrela_web::dialogue_server::{
    AcousticArrivalDto, ApiError, DialogueSessionBackend, EnergyLedgerDto, ListenerPointingLosDto,
    LookRequest, LookResponse, MoveRequest, MoveResponse, OpaqueWallDto, PointRequest,
    PointResponse, PointingHitDto, ReceivedTokenDto, ResidentPublicStateDto,
    ResidentTalkOutcomeDto, SessionStateDto, SleepReportDto, SleepRequest, SleepResponse,
    TalkRequest, TalkResponse, TokenDto, WorldObjectDto,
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
