//! Live `wrela dialogue [--bind ADDR] [--seed N] [--check]` CLI subcommand mounting
//! `wrela_web::dialogue_server::DialogueSessionServer` directly on the genuine 3.25M-parameter
//! pure-integer `RealMindDialogueResident` (`AgentMindV2`).

use std::io::{Read, Write};
use std::net::TcpStream;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use wrela_host::dialogue_channel::{
    Aabb3Mm, AcousticArrival, DialogueResident, DialogueWorld, Dir3Q14, EmissionError,
    EnergyLedger, ListenerPointingLos, PhonemeToken, PointingRay, PointingRaycastHit, SpeakerPose,
    UtteranceSequence, Vec3Mm, WorldObject, DEFAULT_TOKEN_INTENSITY_MJ,
};
use wrela_host::real_mind::RealMindDialogueResident;
use wrela_web::dialogue_server::{
    AcousticArrivalDto, ApiError, DialogueSessionBackend, DialogueSessionServer, EnergyLedgerDto,
    ListenerPointingLosDto, LookRequest, LookResponse, MoveRequest, MoveResponse, OpaqueWallDto,
    PointRequest, PointResponse, PointingHitDto, ReceivedTokenDto, ResidentPublicStateDto,
    ResidentTalkOutcomeDto, SessionStateDto, SleepReportDto, SleepRequest, SleepResponse,
    TalkRequest, TalkResponse, TokenDto, WorldObjectDto,
};

/// Live `DialogueSessionBackend` wrapping `DialogueWorld<R>` (used by `wrela dialogue`).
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

fn default_real_mind_study_room(seed: u64) -> DialogueWorld<RealMindDialogueResident> {
    let human_pose = SpeakerPose {
        position_mm: Vec3Mm::new(0, 1600, -1200),
        look_dir: Dir3Q14::from_delta(0, 0, 1).unwrap(),
    };
    let mut world = DialogueWorld::new(human_pose, 100_000);
    let artifacts = [
        (1, "basalt_stone", Vec3Mm::new(-1200, 1200, 2000), [960, 140, 140, 950, 140, 160, 960, 120]),
        (2, "amber_vessel", Vec3Mm::new(0, 1200, 2000), [920, 760, 140, 160, 940, 180, 140, 960]),
        (3, "cobalt_prism", Vec3Mm::new(1200, 1200, 2000), [140, 220, 960, 180, 160, 960, 940, 940]),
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
    world.add_resident(
        "real-mind-v2",
        resident_pose,
        100_000,
        RealMindDialogueResident::new(1, seed),
    );
    world
}

pub fn run_dialogue_cli(args: &[String]) -> ExitCode {
    let mut bind_addr = "127.0.0.1:8787".to_string();
    let mut seed: u64 = 0xD1A1_2026;
    let mut self_check = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                eprintln!(
                    "usage: wrela dialogue [--bind 127.0.0.1:8787] [--seed N] [--check]\n\
                     Launches the live HTTP/JSON + SSE DialogueSessionServer backed by the\n\
                     3.25M-parameter pure-integer RealMindDialogueResident (AgentMindV2)."
                );
                return ExitCode::SUCCESS;
            }
            "--bind" => {
                i += 1;
                let Some(addr) = args.get(i) else {
                    eprintln!("error: --bind requires an address");
                    return ExitCode::from(2);
                };
                bind_addr = addr.clone();
            }
            "--seed" => {
                i += 1;
                let Some(s) = args.get(i).and_then(|v| v.parse::<u64>().ok()) else {
                    eprintln!("error: --seed requires an unsigned integer");
                    return ExitCode::from(2);
                };
                seed = s;
            }
            "--check" => {
                self_check = true;
                bind_addr = "127.0.0.1:0".to_string();
            }
            other => {
                eprintln!("error: unknown option '{other}' for wrela dialogue");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let world = default_real_mind_study_room(seed);
    let acc = world.residents[0].resident.accounting();
    let server = match DialogueSessionServer::start(
        &bind_addr,
        Box::new(LiveRealMindBackend::new(world)),
    ) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed to start wrela dialogue server on {bind_addr}: {e}");
            return ExitCode::from(1);
        }
    };

    if self_check {
        let addr = server.local_addr();
        let mut stream = match TcpStream::connect(addr) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("error: self-check connect failed: {e}");
                server.shutdown();
                return ExitCode::from(1);
            }
        };
        let req = format!("GET /api/state HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
        if stream.write_all(req.as_bytes()).is_err() {
            server.shutdown();
            return ExitCode::from(1);
        }
        let mut raw = String::new();
        let _ = stream.read_to_string(&mut raw);
        let state_ok = raw.contains("200 OK")
            && raw.contains("\"real-mind-v2\"")
            && !raw.contains("w_lm_head");
        server.shutdown();
        if !state_ok {
            eprintln!("error: self-check /api/state verification failed");
            return ExitCode::from(1);
        }
        println!(
            "{}",
            serde_json::json!({
                "ok": true,
                "service": "wrela-real-mind-dialogue",
                "resident": "real-mind-v2",
                "learned_params": acc.total_learned_params,
                "resident_bytes": acc.total_resident_bytes,
                "check_passed": true
            })
        );
        return ExitCode::SUCCESS;
    }

    println!(
        "{}",
        serde_json::json!({
            "service": "wrela-real-mind-dialogue",
            "url": server.base_url(),
            "resident": "real-mind-v2",
            "learned_params": acc.total_learned_params,
            "resident_bytes": acc.total_resident_bytes,
            "endpoints": [
                "GET /api/health",
                "GET /api/state",
                "GET /api/events?since=0",
                "POST /api/move",
                "POST /api/look",
                "POST /api/point",
                "POST /api/talk",
                "POST /api/sleep"
            ]
        })
    );

    let keep_running = Arc::new(AtomicBool::new(true));
    while keep_running.load(Ordering::Acquire) {
        thread::sleep(Duration::from_millis(250));
    }
    server.shutdown();
    ExitCode::SUCCESS
}
