//! End-to-end live HTTP/JSON + SSE falsification tests for the compositional
//! sequence dialogue channel (`wrela_host::dialogue_channel`) served through
//! `wrela_web::dialogue_server::DialogueSessionServer`.
//!
//! Exercises the real integrated path on ephemeral localhost ports (`127.0.0.1:0`):
//! - Positive control: walk -> look -> 3D point -> compositional multi-word talk
//!   -> physical acoustic arrival + dual-LOS pointing + mJ energy conservation +
//!   unscripted resident adaptive reply -> sleep consolidation -> recall -> SSE.
//! - Negative control 1: Stone-Wall Occlusion (full wall & Occluded Referent LOS).
//! - Negative control 2: Out-of-Range Inverse-Square Acoustic Attenuation.
//! - Negative control 3: Zero / Insufficient Speaker Energy Fail-Closed.
//! - Pluggable `DialogueResident` trait anti-telepathy contract (ready for
//!   `real-mind`'s 1M–16M learned integer `AgentMindV2`).

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::{Arc, Mutex};
use wrela_host::dialogue_channel::{
    default_study_dialogue_world, Aabb3Mm, AcousticArrival, DialogueResident, DialogueWorld,
    Dir3Q14, EmissionError, EnergyLedger, HebbianSequenceResident, ListenerPointingLos, OpaqueWall,
    PhonemeToken, PhysicalSensoryTurn, PointingRay, PointingRaycastHit, ResidentResponse,
    SpeakerPose, UtteranceSequence, Vec3Mm, WorldObject, DEFAULT_TOKEN_INTENSITY_MJ,
};
use wrela_web::dialogue_server::{
    AcousticArrivalDto, ApiError, DialogueSessionBackend, DialogueSessionServer, EnergyLedgerDto,
    ListenerPointingLosDto, LookRequest, LookResponse, MoveRequest, MoveResponse, OpaqueWallDto,
    PointRequest, PointResponse, PointingHitDto, ReceivedTokenDto, ResidentPublicStateDto,
    ResidentTalkOutcomeDto, SessionStateDto, SleepReportDto, SleepRequest, SleepResponse,
    TalkRequest, TalkResponse, TokenDto, WorldObjectDto,
};

/// Adapter connecting `wrela_web::dialogue_server::DialogueSessionServer`
/// directly to `wrela_host::dialogue_channel::DialogueWorld<R>`.
struct HostDialogueBackend<R: DialogueResident> {
    world: DialogueWorld<R>,
}

impl<R: DialogueResident> HostDialogueBackend<R> {
    fn new(world: DialogueWorld<R>) -> Self {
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

impl<R: DialogueResident> DialogueSessionBackend for HostDialogueBackend<R> {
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
        let pose = self
            .world
            .move_human(next)
            .map_err(ApiError::Collision)?;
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

fn http_call(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
    let mut stream = TcpStream::connect(addr).expect("connect to live DialogueSessionServer");
    let payload = body.unwrap_or("");
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    stream.write_all(req.as_bytes()).unwrap();
    let mut raw = String::new();
    stream.read_to_string(&mut raw).unwrap();
    let (head, resp_body) = raw.split_once("\r\n\r\n").expect("valid HTTP response");
    let status = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse::<u16>()
        .unwrap();
    (status, resp_body.to_string())
}

#[test]
fn live_human_resident_walk_point_talk_sleep_e2e() {
    let world = default_study_dialogue_world(600, 600);
    let server = DialogueSessionServer::start("127.0.0.1:0", Box::new(HostDialogueBackend::new(world)))
        .expect("start live dialogue server on ephemeral port");
    let addr = server.local_addr();

    // 1. Health & initial observable state inspection.
    let (st, health) = http_call(addr, "GET", "/api/health", None);
    assert_eq!(st, 200);
    assert!(health.contains("wrela-dialogue-v1"));

    let (st, state_raw) = http_call(addr, "GET", "/api/state", None);
    assert_eq!(st, 200);
    let state0: SessionStateDto = serde_json::from_str(&state_raw).unwrap();
    assert_eq!(state0.human_energy_ledger.available_mj, 600);
    assert_eq!(state0.human_energy_ledger.drift_mj, 0);
    assert_eq!(state0.residents.len(), 1);
    assert_eq!(state0.residents[0].last_utterance_transcript, "");
    // Ensure private internals are never serialized in public /api/state JSON.
    assert!(!state_raw.contains("perceptual_lexicon"));
    assert!(!state_raw.contains("episodic_buffer"));

    // 2. Walk up close to the basalt_stone and resident via /api/move.
    let (st, mv_raw) = http_call(
        addr,
        "POST",
        "/api/move",
        Some(r#"{"position_mm":[2000,1600,0]}"#),
    );
    assert_eq!(st, 200);
    let mv: MoveResponse = serde_json::from_str(&mv_raw).unwrap();
    assert_eq!(mv.position_mm, [2000, 1600, 0]);

    // 3. Look toward basalt_stone via /api/look.
    let (st, lk_raw) = http_call(
        addr,
        "POST",
        "/api/look",
        Some(r#"{"target_mm":[3300,1100,0]}"#),
    );
    assert_eq!(st, 200);
    let lk: LookResponse = serde_json::from_str(&lk_raw).unwrap();
    assert!(lk.look_dir_q14[0] > 0);

    // 4. Point at basalt_stone via /api/point (3D raycast + dual-LOS).
    let (st, pt_raw) = http_call(
        addr,
        "POST",
        "/api/point",
        Some(r#"{"target_mm":[3300,1100,0]}"#),
    );
    assert_eq!(st, 200);
    let pt: PointResponse = serde_json::from_str(&pt_raw).unwrap();
    assert_eq!(pt.hit.kind, "object");
    assert_eq!(pt.hit.object_id, Some(1));
    assert_eq!(pt.hit.object_label.as_deref(), Some("basalt_stone"));
    assert!(pt.hit.distance_mm.unwrap() > 0);
    assert!(pt.resident_los[0].sees_speaker_gesture);
    assert!(pt.resident_los[0].sees_referent);
    assert!(pt.resident_los[0].dual_los_clear);

    // 5. Speak compositional 5-word sequence while pointing via /api/talk.
    let (st, talk_raw) = http_call(
        addr,
        "POST",
        "/api/talk",
        Some(r#"{"text":"warm basalt stone near river","use_last_point":true}"#),
    );
    assert_eq!(st, 200);
    let talk: TalkResponse = serde_json::from_str(&talk_raw).unwrap();
    assert!(talk.ok);
    assert_eq!(talk.emitted_tokens.len(), 5);
    assert_eq!(talk.emitted_transcript, "warm basalt stone near river");
    // 2 mJ init + 5 * (2 heat + 4 acoustic) = 32 mJ.
    assert_eq!(talk.speaker_energy_cost_mj, 32);
    assert_eq!(talk.speaker_energy_ledger.available_mj, 568);
    assert_eq!(talk.speaker_energy_ledger.drift_mj, 0);
    assert_eq!(talk.pointing_hit.object_id, Some(1));

    let outcome = &talk.resident_outcomes[0];
    assert_eq!(outcome.acoustic_arrival.received_tokens.len(), 5);
    assert!(!outcome.acoustic_arrival.occluded_by_wall);
    assert!(!outcome.acoustic_arrival.out_of_range);
    assert!(outcome.pointing_los.as_ref().unwrap().dual_los_clear);
    assert!(!outcome.response_tokens.is_empty());
    assert_eq!(outcome.response_transcript, "warm basalt stone near river");
    assert!(outcome.response_energy_cost_mj > 0);
    assert_eq!(outcome.resident_energy_ledger.drift_mj, 0);
    assert_eq!(
        outcome
            .response_pointing_hit
            .as_ref()
            .and_then(|h| h.object_id),
        Some(1)
    );

    // 6. Trigger resident sleep consolidation via /api/sleep.
    let (st, sleep_raw) = http_call(
        addr,
        "POST",
        "/api/sleep",
        Some(r#"{"resident_id":1,"ticks":3}"#),
    );
    assert_eq!(st, 200);
    let slp: SleepResponse = serde_json::from_str(&sleep_raw).unwrap();
    assert_eq!(slp.reports.len(), 1);
    assert_eq!(slp.reports[0].episodes_replayed, 3);
    assert!(slp.reports[0].associations_consolidated >= 5);

    // 7. Silent point (0 spoken words) after sleep -> resident recalls learned compositional phrase!
    let (st, recall_raw) = http_call(
        addr,
        "POST",
        "/api/talk",
        Some(r#"{"text":"","use_last_point":true}"#),
    );
    assert_eq!(st, 200);
    let recall: TalkResponse = serde_json::from_str(&recall_raw).unwrap();
    assert_eq!(recall.speaker_energy_cost_mj, 0);
    assert_eq!(
        recall.resident_outcomes[0].response_transcript,
        "warm basalt stone near river"
    );
    assert_eq!(
        recall.resident_outcomes[0].resident_energy_ledger.drift_mj,
        0
    );

    // 8. Verify SSE event stream captured all committed events.
    let (st, sse_raw) = http_call(addr, "GET", "/api/events?since=0", None);
    assert_eq!(st, 200);
    for kind in ["event: move", "event: look", "event: point", "event: talk", "event: sleep"] {
        assert!(sse_raw.contains(kind), "missing SSE event {kind}: {sse_raw}");
    }

    server.shutdown();
}

#[test]
fn negative_control_stone_wall_occlusion_and_occluded_referent_los() {
    // Part A: Full stone wall separating human/object from resident_occluded,
    // paired with resident_visible on the human's side as positive control.
    let mut world = default_study_dialogue_world(500, 500);
    world.add_wall(OpaqueWall::stone_wall(
        10,
        "granite_partition",
        Aabb3Mm::new(Vec3Mm::new(5_500, 0, -4_000), Vec3Mm::new(6_000, 4_000, 4_000)),
    ));
    world.add_resident(
        "resident_occluded",
        SpeakerPose {
            position_mm: Vec3Mm::new(7_000, 1_600, 0),
            look_dir: Dir3Q14::from_delta(-1, 0, 0).unwrap(),
        },
        500,
        HebbianSequenceResident::new(2),
    );

    let server = DialogueSessionServer::start("127.0.0.1:0", Box::new(HostDialogueBackend::new(world)))
        .unwrap();
    let addr = server.local_addr();

    let (st, _) = http_call(addr, "POST", "/api/move", Some(r#"{"position_mm":[2000,1600,0]}"#));
    assert_eq!(st, 200);
    let (st, pt_raw) = http_call(addr, "POST", "/api/point", Some(r#"{"target_mm":[3300,1100,0]}"#));
    assert_eq!(st, 200);
    let pt: PointResponse = serde_json::from_str(&pt_raw).unwrap();
    assert!(pt.resident_los[0].dual_los_clear);
    assert!(!pt.resident_los[1].sees_speaker_gesture);
    assert!(!pt.resident_los[1].sees_referent);
    assert!(!pt.resident_los[1].dual_los_clear);

    let (st, talk_raw) = http_call(
        addr,
        "POST",
        "/api/talk",
        Some(r#"{"text":"dense obsidian core","use_last_point":true}"#),
    );
    assert_eq!(st, 200);
    let talk: TalkResponse = serde_json::from_str(&talk_raw).unwrap();
    // Positive control receives everything.
    assert_eq!(talk.resident_outcomes[0].acoustic_arrival.received_tokens.len(), 3);
    assert!(!talk.resident_outcomes[0].response_tokens.is_empty());
    // Stone-wall occluded resident receives ZERO tokens, ZERO pointing referent, spends 0 mJ.
    let occ = &talk.resident_outcomes[1];
    assert!(occ.acoustic_arrival.occluded_by_wall);
    assert_eq!(occ.acoustic_arrival.wall_transmission_permille, 0);
    assert!(occ.acoustic_arrival.received_tokens.is_empty());
    assert!(!occ.pointing_los.as_ref().unwrap().dual_los_clear);
    assert!(occ.response_tokens.is_empty());
    assert_eq!(occ.resident_energy_ledger.available_mj, 500);
    assert_eq!(occ.resident_energy_ledger.drift_mj, 0);
    server.shutdown();

    // Part B: Occluded Referent LOS — human and resident have open acoustic &
    // visual LOS to each other, but an opaque stone pillar blocks ONLY the
    // resident's LOS to the pointed object!
    let mut ref_world = DialogueWorld::new(
        SpeakerPose {
            position_mm: Vec3Mm::new(0, 1_600, 0),
            look_dir: Dir3Q14::default(),
        },
        500,
    );
    ref_world.add_object(WorldObject {
        id: 7,
        label: "copper_bell".to_string(),
        bounds: Aabb3Mm::new(Vec3Mm::new(2_800, 1_200, -300), Vec3Mm::new(3_400, 1_800, 300)),
        material_signature: [180, 90, -20, 40, 110, 50, 75, -15],
        opaque: true,
    });
    // Resident sits at (0, 1600, 3000): direct LOS to human at (0, 1600, 0) along z-axis is clear,
    // while a stone pillar at x=[1000..1600], z=[1200..1800] sits squarely on the segment from
    // resident (0, 1600, 3000) to copper_bell (2800..3400, 1500, 0)!
    ref_world.add_wall(OpaqueWall::stone_wall(
        20,
        "referent_pillar",
        Aabb3Mm::new(Vec3Mm::new(1_000, 0, 1_200), Vec3Mm::new(1_700, 3_000, 1_900)),
    ));
    ref_world.add_resident(
        "resident_referent_blocked",
        SpeakerPose {
            position_mm: Vec3Mm::new(0, 1_600, 3_000),
            look_dir: Dir3Q14::from_delta(0, 0, -1).unwrap(),
        },
        500,
        HebbianSequenceResident::new(3),
    );

    let ref_server =
        DialogueSessionServer::start("127.0.0.1:0", Box::new(HostDialogueBackend::new(ref_world)))
            .unwrap();
    let ref_addr = ref_server.local_addr();
    let (st, talk_raw) = http_call(
        ref_addr,
        "POST",
        "/api/talk",
        Some(r#"{"text":"ring copper bell","point_target_mm":[3100,1500,0]}"#),
    );
    assert_eq!(st, 200);
    let talk: TalkResponse = serde_json::from_str(&talk_raw).unwrap();
    assert_eq!(talk.pointing_hit.object_id, Some(7));
    let out = &talk.resident_outcomes[0];
    // Hears human and sees human's pointing gesture, but CANNOT see pointed object!
    assert_eq!(out.acoustic_arrival.received_tokens.len(), 3);
    let los = out.pointing_los.as_ref().unwrap();
    assert!(los.sees_speaker_gesture);
    assert!(!los.sees_referent);
    assert!(!los.dual_los_clear);
    // Verify resident did NOT gain any pointing-referent association.
    let (st, state_raw) = http_call(ref_addr, "GET", "/api/state", None);
    assert_eq!(st, 200);
    let st_dto: SessionStateDto = serde_json::from_str(&state_raw).unwrap();
    assert!(!st_dto.residents[0].last_saw_pointing);
    assert_eq!(st_dto.residents[0].learned_associations_count, 0);
    ref_server.shutdown();
}

#[test]
fn negative_control_out_of_range_acoustic_attenuation() {
    let world = default_study_dialogue_world(500, 500);
    let server = DialogueSessionServer::start("127.0.0.1:0", Box::new(HostDialogueBackend::new(world)))
        .unwrap();
    let addr = server.local_addr();

    // Move human 15 m away from resident (x = -11_000 vs resident x = 4_000).
    let (st, _) = http_call(
        addr,
        "POST",
        "/api/move",
        Some(r#"{"position_mm":[-11000,1600,1000]}"#),
    );
    assert_eq!(st, 200);

    let (st, talk_raw) = http_call(
        addr,
        "POST",
        "/api/talk",
        Some(r#"{"text":"can you hear me across the valley"}"#),
    );
    assert_eq!(st, 200);
    let talk: TalkResponse = serde_json::from_str(&talk_raw).unwrap();
    // Speaker still emitted tokens into open air and paid mJ energy with 0 mJ drift.
    assert_eq!(talk.emitted_tokens.len(), 7);
    assert!(talk.speaker_energy_cost_mj > 0);
    assert_eq!(talk.speaker_energy_ledger.drift_mj, 0);

    // Resident is beyond inverse-square hearing floor -> receives ZERO tokens!
    let out = &talk.resident_outcomes[0];
    assert!(!out.acoustic_arrival.occluded_by_wall);
    assert!(out.acoustic_arrival.out_of_range);
    assert!(out.acoustic_arrival.distance_mm >= 15_000);
    assert!(out.acoustic_arrival.received_tokens.is_empty());
    assert!(out.response_tokens.is_empty());
    assert_eq!(out.resident_energy_ledger.available_mj, 500);
    assert_eq!(out.resident_energy_ledger.drift_mj, 0);

    server.shutdown();
}

#[test]
fn negative_control_zero_energy_fails_closed() {
    // Case 1: Completely depleted speaker (0 mJ).
    let zero_world = default_study_dialogue_world(0, 500);
    let server0 =
        DialogueSessionServer::start("127.0.0.1:0", Box::new(HostDialogueBackend::new(zero_world)))
            .unwrap();
    let (st, body0) = http_call(
        server0.local_addr(),
        "POST",
        "/api/talk",
        Some(r#"{"text":"depleted speaker must stay silent"}"#),
    );
    assert_eq!(st, 422);
    let resp0: TalkResponse = serde_json::from_str(&body0).unwrap();
    assert!(!resp0.ok);
    assert!(resp0
        .error
        .as_deref()
        .unwrap_or("")
        .contains("insufficient_energy"));
    assert!(resp0.emitted_tokens.is_empty());
    assert_eq!(resp0.speaker_energy_cost_mj, 0);
    assert_eq!(resp0.speaker_energy_ledger.available_mj, 0);
    assert_eq!(resp0.speaker_energy_ledger.drift_mj, 0);
    assert!(resp0.resident_outcomes.is_empty());
    server0.shutdown();

    // Case 2: Partially depleted speaker (10 mJ available, 32 mJ required for 5 tokens).
    let low_world = default_study_dialogue_world(10, 500);
    let server_low =
        DialogueSessionServer::start("127.0.0.1:0", Box::new(HostDialogueBackend::new(low_world)))
            .unwrap();
    let (st, body_low) = http_call(
        server_low.local_addr(),
        "POST",
        "/api/talk",
        Some(r#"{"text":"five tokens require thirtytwo millijoules"}"#),
    );
    assert_eq!(st, 422);
    let resp_low: TalkResponse = serde_json::from_str(&body_low).unwrap();
    assert!(!resp_low.ok);
    assert!(resp_low.emitted_tokens.is_empty());
    assert_eq!(resp_low.speaker_energy_cost_mj, 0);
    assert_eq!(resp_low.speaker_energy_ledger.available_mj, 10);
    assert_eq!(resp_low.speaker_energy_ledger.total_spent_mj, 0);
    assert_eq!(resp_low.speaker_energy_ledger.drift_mj, 0);
    server_low.shutdown();
}

/// Custom probe resident verifying the plug-in contract for `real-mind`'s
/// 1M–16M learned integer `AgentMindV2`: confirms that `observe_and_respond`
/// receives strictly physical sensory turns with zero ground-truth label leakage.
struct SensoryBoundaryProbeResident {
    id: u32,
    observed_turns: Arc<Mutex<Vec<PhysicalSensoryTurn>>>,
}

impl DialogueResident for SensoryBoundaryProbeResident {
    fn resident_id(&self) -> u32 {
        self.id
    }

    fn observe_and_respond(&mut self, sensory_turn: &PhysicalSensoryTurn) -> ResidentResponse {
        self.observed_turns.lock().unwrap().push(sensory_turn.clone());
        ResidentResponse::default()
    }
}

#[test]
fn pluggable_dialogue_resident_trait_anti_telepathy_contract() {
    let turns = Arc::new(Mutex::new(Vec::new()));
    let mut world = DialogueWorld::new(
        SpeakerPose {
            position_mm: Vec3Mm::new(0, 1_600, 0),
            look_dir: Dir3Q14::default(),
        },
        500,
    );
    let expected_sig = [11, 22, 33, 44, 55, 66, 77, 88];
    world.add_object(WorldObject {
        id: 99,
        label: "secret_evaluator_only_name".to_string(),
        bounds: Aabb3Mm::new(Vec3Mm::new(2_500, 1_000, -300), Vec3Mm::new(3_100, 1_600, 300)),
        material_signature: expected_sig,
        opaque: true,
    });
    world.add_resident(
        "probe_mind_v2_slot",
        SpeakerPose {
            position_mm: Vec3Mm::new(1_500, 1_600, 1_500),
            look_dir: Dir3Q14::from_delta(0, 0, -1).unwrap(),
        },
        500,
        SensoryBoundaryProbeResident {
            id: 42,
            observed_turns: Arc::clone(&turns),
        },
    );

    let server = DialogueSessionServer::start("127.0.0.1:0", Box::new(HostDialogueBackend::new(world)))
        .unwrap();
    let (st, _) = http_call(
        server.local_addr(),
        "POST",
        "/api/talk",
        Some(r#"{"text":"inspect raw signature","point_target_mm":[2800,1300,0]}"#),
    );
    assert_eq!(st, 200);
    server.shutdown();

    let recorded = turns.lock().unwrap();
    assert_eq!(recorded.len(), 1);
    let turn = &recorded[0];
    assert_eq!(turn.acoustic_arrival.received_tokens.len(), 3);
    let ptr = turn
        .perceived_pointing
        .as_ref()
        .expect("unoccluded dual-LOS delivers raw physical signature");
    assert_eq!(ptr.target_signature, expected_sig);
    // Double-check debug representation of the entire sensory turn NEVER contains the ground-truth object label!
    let debug_dump = format!("{turn:?}");
    assert!(!debug_dump.contains("secret_evaluator_only_name"));
}

#[test]
fn village_canonical_wmind01_kbank_and_cold_reload_continuation_e2e() {
    use std::path::{Path, PathBuf};
    use wrela_cli::wrela_dialogue_world::{
        default_village_resident_specs, gallery_object_center_mm, CompiledVillageDialogue,
        VillageMindResident, WrelaDialogueConfig, WrelaVillageSessionBackend,
    };
    use wrela_host::real_mind::backbone::MindConfig;
    use wrela_host::real_mind::RealMindDialogueResident;
    use wrela_tune::oracle::OracleClient;
    use wrela_web::dialogue_server::{CheckpointResponse, VillageInfoDto};

    let oracle_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../spec/.lake/build/bin/wrela-oracle");
    let client = OracleClient::discover(None)
        .or_else(|_| OracleClient::discover(Some(&oracle_path)))
        .expect("discover wrela-oracle");
    let mut worker = client.spawn_worker().expect("spawn oracle worker");
    let village_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../cartridges/showcase/VillageDialogue.Wrela");
    let compiled =
        CompiledVillageDialogue::compile_path(&mut worker, &village_path).expect("compile village");

    let specs = default_village_resident_specs();
    let mut residents_a = Vec::with_capacity(3);
    for (idx, spec) in specs.iter().enumerate() {
        let mut r = VillageMindResident::new(
            spec.resident_id,
            &spec.name,
            MindConfig::default_verified(0xBEEF_0000 + idx as u64),
        );
        let _ = r.inner.kbank_mut().compile_concept(
            Some(format!("concept_{}", spec.zone_id)),
            1,
            vec![],
            [idx as i16 * 128; 16],
        );
        residents_a.push(r);
    }

    let tmp_dir: PathBuf = std::env::temp_dir().join(format!(
        "wrela_live_village_cold_reload_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);

    let cfg = WrelaDialogueConfig {
        wall_present: true,
        soundproof_wall: false,
        energy_override_mj: None,
    };
    let backend_a = WrelaVillageSessionBackend::new(&compiled, cfg, residents_a, None)
        .expect("backend_a");
    let server_a =
        DialogueSessionServer::start("127.0.0.1:0", Box::new(backend_a)).expect("server_a");
    let addr_a = server_a.local_addr();

    // 1. Teach in courtyard (Hearth & Terrace hear, Alcove behind stone partition does NOT).
    let obj0 = gallery_object_center_mm(0);
    let teach0 = serde_json::json!({ "text": "dark stone", "point_target_mm": obj0 }).to_string();
    let (st, raw_t0) = http_call(addr_a, "POST", "/api/talk", Some(&teach0));
    assert_eq!(st, 200);
    let t0: TalkResponse = serde_json::from_str(&raw_t0).unwrap();
    assert_eq!(t0.speaker_energy_ledger.drift_mj, 0);
    assert_eq!(t0.resident_outcomes[0].acoustic_arrival.received_tokens.len(), 2);
    assert_eq!(t0.resident_outcomes[1].acoustic_arrival.received_tokens.len(), 2);
    assert_eq!(t0.resident_outcomes[2].acoustic_arrival.received_tokens.len(), 0);

    // 2. Walk to Library Alcove & teach Agent 2; sleep all 3 residents.
    let (st, _) = http_call(
        addr_a,
        "POST",
        "/api/move",
        Some(r#"{"position_mm":[-9000,8000,1000]}"#),
    );
    assert_eq!(st, 200);
    let obj1 = gallery_object_center_mm(1);
    let teach1 = serde_json::json!({ "text": "warm amber", "point_target_mm": obj1 }).to_string();
    let (st, raw_t1) = http_call(addr_a, "POST", "/api/talk", Some(&teach1));
    assert_eq!(st, 200);
    let t1: TalkResponse = serde_json::from_str(&raw_t1).unwrap();
    assert_eq!(t1.resident_outcomes[2].acoustic_arrival.received_tokens.len(), 2);

    let (st, _) = http_call(addr_a, "POST", "/api/sleep", Some(r#"{"ticks":1}"#));
    assert_eq!(st, 200);

    // 3. Verify GET /api/village surfaces KBank concepts without leaking private weights.
    let (st, raw_v) = http_call(addr_a, "GET", "/api/village", None);
    assert_eq!(st, 200);
    assert!(!raw_v.contains("w_lm_head"));
    let v_a: VillageInfoDto = serde_json::from_str(&raw_v).unwrap();
    assert_eq!(v_a.checkpoints.len(), 3);
    for (idx, c) in v_a.checkpoints.iter().enumerate() {
        assert_eq!(c.kbank_active_concepts, 1);
        assert_eq!(c.kbank_concepts.len(), 1);
        assert_eq!(c.kbank_concepts[0].label, format!("concept_{}", specs[idx].zone_id));
    }

    // 4. Save all 3 canonical WMIND01 checkpoints to tmp_dir, verify direct real_mind load,
    //    capture a silent query from server_a, then SHUT DOWN server_a completely!
    let save_req = serde_json::json!({ "dir": tmp_dir.display().to_string() }).to_string();
    let (st, raw_save) = http_call(addr_a, "POST", "/api/checkpoint/save", Some(&save_req));
    assert_eq!(st, 200, "save failed: {raw_save}");
    let saved: CheckpointResponse = serde_json::from_str(&raw_save).unwrap();
    for spec in &specs {
        let p = tmp_dir.join(&spec.checkpoint_filename);
        let (direct_loaded, direct_name) =
            RealMindDialogueResident::load_wmind_file(&p).expect("direct real_mind WMIND01 load");
        assert_eq!(direct_loaded.resident_id(), spec.resident_id);
        assert_eq!(direct_name, spec.name);
        assert_eq!(direct_loaded.kbank().active_concepts(), 1);
    }

    // Move back to courtyard on server_a and capture silent pointing query (zero weight updates).
    let (st, _) = http_call(
        addr_a,
        "POST",
        "/api/move",
        Some(r#"{"position_mm":[0,8000,0]}"#),
    );
    assert_eq!(st, 200);
    let q0_req = serde_json::json!({ "text": "", "point_target_mm": obj0 }).to_string();
    let (st, raw_qa) = http_call(addr_a, "POST", "/api/talk", Some(&q0_req));
    assert_eq!(st, 200);
    let qa: TalkResponse = serde_json::from_str(&raw_qa).unwrap();
    server_a.shutdown();

    // 5. Cold-start a brand-new server_b from tmp_dir ONLY (zero teaching!) and verify
    //    bit-exact hashes, KBank telemetry, and identical silent pointing continuation!
    let fresh_residents_b: Vec<VillageMindResident> = specs
        .iter()
        .map(|spec| {
            VillageMindResident::new(
                spec.resident_id,
                &spec.name,
                MindConfig::default_verified(0xDEAD_0000 + u64::from(spec.resident_id)),
            )
        })
        .collect();
    let backend_b =
        WrelaVillageSessionBackend::new(&compiled, cfg, fresh_residents_b, Some(tmp_dir.clone()))
            .expect("cold reload backend_b");
    let server_b =
        DialogueSessionServer::start("127.0.0.1:0", Box::new(backend_b)).expect("server_b");
    let addr_b = server_b.local_addr();

    let (st, raw_vb) = http_call(addr_b, "GET", "/api/village", None);
    assert_eq!(st, 200);
    let v_b: VillageInfoDto = serde_json::from_str(&raw_vb).unwrap();
    for idx in 0..3 {
        assert!(v_b.checkpoints[idx].loaded_from_disk);
        assert_eq!(
            v_b.checkpoints[idx].state_hash_hex,
            saved.checkpoints[idx].state_hash_hex
        );
        assert_eq!(
            v_b.checkpoints[idx].kbank_concepts,
            saved.checkpoints[idx].kbank_concepts
        );
    }

    let (st, raw_qb) = http_call(addr_b, "POST", "/api/talk", Some(&q0_req));
    assert_eq!(st, 200);
    let qb: TalkResponse = serde_json::from_str(&raw_qb).unwrap();
    for idx in 0..3 {
        assert_eq!(
            qb.resident_outcomes[idx].response_transcript,
            qa.resident_outcomes[idx].response_transcript,
            "cold-reloaded resident {idx} must continue bit-identically"
        );
    }
    // Occluded Alcove behind stone partition gets zero silent pointing recall from courtyard!
    assert_eq!(qb.resident_outcomes[2].response_transcript, "");
    server_b.shutdown();

    // 6. Negative control: 1-bit tamper on saved WMIND01 file MUST fail closed on reload!
    let p0 = tmp_dir.join(&specs[0].checkpoint_filename);
    let mut raw_bytes = std::fs::read(&p0).expect("read p0");
    let mid = raw_bytes.len() / 2;
    raw_bytes[mid] ^= 0x01;
    std::fs::write(&p0, &raw_bytes).expect("write tampered p0");
    let mut r0 = VillageMindResident::new(0, "hearth_keeper", MindConfig::default_verified(1));
    let err = r0
        .load_from_file(&p0)
        .expect_err("1-bit tampered WMIND01 file must fail closed");
    assert!(
        err.to_ascii_lowercase().contains("crc"),
        "expected CRC32 failure, got: {err}"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn village_live_3d_chess_and_three_stage_open_library_e2e() {
    use std::path::Path;
    use wrela_cli::wrela_dialogue_world::{
        default_village_resident_specs, CompiledVillageDialogue, VillageMindResident,
        WrelaDialogueConfig, WrelaVillageSessionBackend,
    };
    use wrela_host::real_mind::backbone::MindConfig;
    use wrela_tune::oracle::OracleClient;
    use wrela_web::dialogue_server::{
        ChessActionResponse, ChessStateDto, LibraryCatalogDto, LibraryReadResponse,
    };

    let oracle_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../spec/.lake/build/bin/wrela-oracle");
    let client = OracleClient::discover(None)
        .or_else(|_| OracleClient::discover(Some(&oracle_path)))
        .expect("discover wrela-oracle");
    let mut worker = client.spawn_worker().expect("spawn oracle worker");
    let village_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../cartridges/showcase/VillageDialogue.Wrela");
    let compiled =
        CompiledVillageDialogue::compile_path(&mut worker, &village_path).expect("compile village");

    let specs = default_village_resident_specs();
    let residents: Vec<VillageMindResident> = specs
        .iter()
        .map(|spec| {
            VillageMindResident::new(
                spec.resident_id,
                &spec.name,
                MindConfig::default_verified(0xC4E5_0000 + u64::from(spec.resident_id)),
            )
        })
        .collect();

    let cfg = WrelaDialogueConfig {
        wall_present: true,
        soundproof_wall: false,
        energy_override_mj: None,
    };
    let backend =
        WrelaVillageSessionBackend::new(&compiled, cfg, residents, None).expect("village backend");
    let server =
        DialogueSessionServer::start("127.0.0.1:0", Box::new(backend)).expect("village server");
    let addr = server.local_addr();

    // 1. Initial GET /api/chess: 32 conserved pieces on board, 0 in tray, Hearth & Terrace see+reach,
    //    Alcove occluded behind partial stone partition & out of arm's reach!
    let (st, raw_c0) = http_call(addr, "GET", "/api/chess", None);
    assert_eq!(st, 200);
    let c0: ChessStateDto = serde_json::from_str(&raw_c0).unwrap();
    assert!(c0.ok);
    assert_eq!(c0.squares.len(), 64);
    assert_eq!(c0.on_board_count, 32);
    assert_eq!(c0.in_tray_count, 0);
    assert_eq!(c0.pieces_closed_total, 32);
    assert_eq!(c0.pieces_conservation_drift, 0);
    assert!(c0.human_in_reach);
    assert!(c0.ascii_board.contains("a b c d e f g h"));
    assert!(c0.resident_views[0].sees_board && c0.resident_views[0].in_reach);
    assert!(c0.resident_views[1].sees_board && c0.resident_views[1].in_reach);
    assert!(!c0.resident_views[2].sees_board && !c0.resident_views[2].in_reach);
    assert_eq!(c0.squares[12], 1); // e2 = White Pawn
    assert_eq!(c0.squares[28], 0); // e4 = empty

    // 2. Human move e2 -> e4 in courtyard: pays 2 mJ from conserved human ledger, 0 drift.
    let e_before = c0.human_energy_ledger.available_mj;
    let (st, raw_m1) = http_call(
        addr,
        "POST",
        "/api/chess",
        Some(r#"{"action":"move","from":"e2","to":"e4"}"#),
    );
    assert_eq!(st, 200);
    let m1: ChessActionResponse = serde_json::from_str(&raw_m1).unwrap();
    assert!(m1.executed);
    assert_eq!(m1.state.squares[12], 0);
    assert_eq!(m1.state.squares[28], 1);
    assert_eq!(m1.state.human_energy_ledger.available_mj, e_before - 2);
    assert_eq!(m1.state.human_energy_ledger.drift_mj, 0);
    assert_eq!(m1.state.pieces_closed_total, 32);

    // 3. ZERO hardcoded chess legality engine proof: physically lift White Rook a1 -> d8 over
    //    intervening pieces, displacing Black Queen (pid=27) into capture tray (31 + 1 == 32)!
    let (st, raw_cap) = http_call(
        addr,
        "POST",
        "/api/chess",
        Some(r#"{"action":"move","from":"a1","to":"d8"}"#),
    );
    assert_eq!(st, 200);
    let cap: ChessActionResponse = serde_json::from_str(&raw_cap).unwrap();
    assert!(cap.executed);
    assert_eq!(cap.captured_piece.as_deref(), Some("q"));
    assert_eq!(cap.state.squares[0], 0);
    assert_eq!(cap.state.squares[59], 2); // White Rook now on d8
    assert_eq!(cap.state.on_board_count, 31);
    assert_eq!(cap.state.in_tray_count, 1);
    assert_eq!(cap.state.pieces_closed_total, 32);
    assert_eq!(cap.state.captured_tray.len(), 1);
    assert_eq!(cap.state.captured_tray[0].piece_id, 27);
    assert_eq!(cap.state.captured_tray[0].symbol, "q");

    // 4. Physical place_from_tray restores Black Queen pid=27 onto empty e5 -> 32 on board, 0 tray!
    let (st, raw_pl) = http_call(
        addr,
        "POST",
        "/api/chess",
        Some(r#"{"action":"place_from_tray","piece_id":27,"to":"e5"}"#),
    );
    assert_eq!(st, 200);
    let pl: ChessActionResponse = serde_json::from_str(&raw_pl).unwrap();
    assert!(pl.executed);
    assert_eq!(pl.state.squares[36], 11); // Black Queen on e5
    assert_eq!(pl.state.on_board_count, 32);
    assert_eq!(pl.state.in_tray_count, 0);

    // 5. Resident turn: Hearth (resident 0) observes board strictly via @sensorium & moves via live
    //    AgentMindV2 backbone; Alcove (resident 2) behind stone wall MUST fail closed!
    let (st, raw_t0) = http_call(
        addr,
        "POST",
        "/api/chess",
        Some(r#"{"action":"turn","resident_id":0}"#),
    );
    assert_eq!(st, 200);
    let t0: ChessActionResponse = serde_json::from_str(&raw_t0).unwrap();
    assert!(t0.executed, "Hearth turn failed: {:?}", t0.reason);
    assert_eq!(t0.actor, "hearth_keeper");
    assert!(t0.resident_mind_energy_mj.unwrap_or(0) > 0);
    assert_eq!(t0.state.pieces_closed_total, 32);

    let (st, raw_t2) = http_call(
        addr,
        "POST",
        "/api/chess",
        Some(r#"{"action":"turn","resident_id":2}"#),
    );
    assert_eq!(st, 200);
    let t2: ChessActionResponse = serde_json::from_str(&raw_t2).unwrap();
    assert!(!t2.executed, "Alcove resident MUST fail closed behind stone partition");
    assert_eq!(t2.reason.as_deref(), Some("resident_occluded_or_out_of_reach"));
    assert_eq!(t2.state.moves_applied, t0.state.moves_applied);

    // 6. Negative control: Human walks into Library Alcove (-90, 10) -> CANNOT reach courtyard chess table!
    let (st, _) = http_call(
        addr,
        "POST",
        "/api/move",
        Some(r#"{"position_mm":[-9000,8000,1000]}"#),
    );
    assert_eq!(st, 200);
    let (st, raw_blocked) = http_call(
        addr,
        "POST",
        "/api/chess",
        Some(r#"{"action":"move","from":"e4","to":"e5"}"#),
    );
    assert_eq!(st, 200);
    let blocked: ChessActionResponse = serde_json::from_str(&raw_blocked).unwrap();
    assert!(!blocked.executed);
    assert!(!blocked.state.human_in_reach);
    assert_eq!(
        blocked.reason.as_deref(),
        Some("human_out_of_reach_or_blocked_by_wall")
    );

    // 7. Live 3-Stage Open-License 3D Library (`GET /api/library`) + E4 Zone 15 audit!
    let (st, raw_lib) = http_call(addr, "GET", "/api/library", None);
    assert_eq!(st, 200);
    let lib: LibraryCatalogDto = serde_json::from_str(&raw_lib).unwrap();
    assert!(lib.ok);
    assert!(lib.zone15_sealed);
    assert_eq!(lib.rulebook_volume_id, 2);
    assert_eq!(lib.stage1_count, 4);
    assert_eq!(lib.stage2_count, 4);
    assert_eq!(lib.stage3_count, 6);
    assert_eq!(lib.sealed_count, 1);
    assert_eq!(lib.e4_receipt.intersecting_windows, 0);
    assert_eq!(lib.volumes.len(), 15);
    assert!(lib.volumes.iter().any(|v| v.license_spdx == "MIT-WordNet"));
    assert!(lib.volumes.iter().any(|v| v.license_spdx == "CC-BY-4.0"));
    assert!(lib.volumes.iter().any(|v| v.license_spdx == "CC-BY-SA-4.0"));
    assert!(lib.volumes.iter().any(|v| v.license_spdx == "CC0-1.0"));
    assert!(lib.volumes.iter().any(|v| v.license_spdx == "Public-Domain-Gutenberg"));

    // 8. Read Physical 3D Chess Rulebook WaveScroll (`rulebook: true`, page 0 & 1), Stage 2 OpenStax
    //    (vol 5), and Stage 3 Euclid (vol 10): Alcove sees shelf glyph, Hearth/Terrace occluded by stone wall!
    let (st, raw_rb0) = http_call(
        addr,
        "POST",
        "/api/library/read",
        Some(r#"{"rulebook":true,"page":0}"#),
    );
    assert_eq!(st, 200);
    let rb0: LibraryReadResponse = serde_json::from_str(&raw_rb0).unwrap();
    assert_eq!(rb0.volume_id, 2);
    assert_eq!(rb0.stage, 1);
    assert!(rb0.text.contains("sixty four alternating squares"));
    assert!(!rb0.tokens_read_aloud.is_empty());
    assert!(rb0.resident_reads[2].shelf_visible);
    assert_ne!(rb0.resident_reads[2].obs_library_glyph, 0);
    assert!(!rb0.resident_reads[0].shelf_visible);
    assert!(!rb0.resident_reads[1].shelf_visible);
    // Human is inside Alcove, so Alcove hears read-aloud tokens while Hearth/Terrace are muffled/silent!
    assert_eq!(rb0.resident_reads[2].heard_words, rb0.tokens_read_aloud);
    assert_eq!(rb0.human_energy_ledger.drift_mj, 0);

    let (st, raw_v5) = http_call(
        addr,
        "POST",
        "/api/library/read",
        Some(r#"{"volume_id":5,"page":0,"read_aloud":false}"#),
    );
    assert_eq!(st, 200);
    let v5: LibraryReadResponse = serde_json::from_str(&raw_v5).unwrap();
    assert_eq!(v5.stage, 2);
    assert_eq!(v5.license_spdx, "CC-BY-4.0");
    assert!(v5.text.contains("exact integer ledger"));
    assert!(v5.resident_reads[2].shelf_visible);

    let (st, raw_v10) = http_call(
        addr,
        "POST",
        "/api/library/read",
        Some(r#"{"volume_id":10,"page":0,"read_aloud":false}"#),
    );
    assert_eq!(st, 200);
    let v10: LibraryReadResponse = serde_json::from_str(&raw_v10).unwrap();
    assert_eq!(v10.stage, 3);
    assert_eq!(v10.license_spdx, "Public-Domain-Gutenberg");
    assert!(v10.text.contains("A point is that which has no part"));

    // 9. Fail-closed Zone 15 negative controls: BOTH catalog Zone 15 volume (1500) AND raw
    //    Zone 15 shelf coordinate (9600) MUST return HTTP 403 Forbidden with zero leaked text!
    for z15_vol in [1500u32, 9600u32] {
        let req = serde_json::json!({ "volume_id": z15_vol, "page": 0 }).to_string();
        let (st_z, body_z) = http_call(addr, "POST", "/api/library/read", Some(&req));
        assert_eq!(
            st_z, 403,
            "Zone 15 vol_id={z15_vol} MUST fail closed with 403 Forbidden, got {st_z}: {body_z}"
        );
        assert!(
            !body_z.contains("Quartzite pendulum"),
            "Zone 15 text must never leak in error response"
        );
    }

    // 10. Walk back to Courtyard & reset chessboard cleanly; verify SSE stream captured events!
    let (st, _) = http_call(
        addr,
        "POST",
        "/api/move",
        Some(r#"{"position_mm":[0,8000,0]}"#),
    );
    assert_eq!(st, 200);
    let (st, raw_rst) = http_call(addr, "POST", "/api/chess", Some(r#"{"action":"reset"}"#));
    assert_eq!(st, 200);
    let rst: ChessActionResponse = serde_json::from_str(&raw_rst).unwrap();
    assert!(rst.executed);
    assert_eq!(rst.state.on_board_count, 32);
    assert_eq!(rst.state.in_tray_count, 0);
    assert_eq!(rst.state.board_digest, c0.board_digest);

    let (st, sse_raw) = http_call(addr, "GET", "/api/events?since=0", None);
    assert_eq!(st, 200);
    assert!(sse_raw.contains("event: chess"), "missing chess SSE event");
    assert!(
        sse_raw.contains("event: library_read"),
        "missing library_read SSE event"
    );

    server.shutdown();
}

#[test]
fn village_non_echo_query_gating_and_zero_mutation_e2e() {
    use std::path::Path;
    use wrela_cli::wrela_dialogue_world::{
        default_village_resident_specs, gallery_object_center_mm, CompiledVillageDialogue,
        VillageMindResident, WrelaDialogueConfig, WrelaVillageSessionBackend,
    };
    use wrela_host::real_mind::backbone::MindConfig;
    use wrela_tune::oracle::OracleClient;
    use wrela_web::dialogue_server::VillageInfoDto;

    let oracle_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../spec/.lake/build/bin/wrela-oracle");
    let client = OracleClient::discover(None)
        .or_else(|_| OracleClient::discover(Some(&oracle_path)))
        .expect("discover wrela-oracle");
    let mut worker = client.spawn_worker().expect("spawn oracle worker");
    let village_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../cartridges/showcase/VillageDialogue.Wrela");
    let compiled =
        CompiledVillageDialogue::compile_path(&mut worker, &village_path).expect("compile village");

    let specs = default_village_resident_specs();
    let residents: Vec<VillageMindResident> = specs
        .iter()
        .map(|spec| {
            VillageMindResident::new(
                spec.resident_id,
                &spec.name,
                MindConfig::default_verified(0xE0C0_0000 + u64::from(spec.resident_id)),
            )
        })
        .collect();

    let cfg = WrelaDialogueConfig {
        wall_present: true,
        soundproof_wall: false,
        energy_override_mj: None,
    };
    let backend =
        WrelaVillageSessionBackend::new(&compiled, cfg, residents, None).expect("village backend");
    let server =
        DialogueSessionServer::start("127.0.0.1:0", Box::new(backend)).expect("village server");
    let addr = server.local_addr();

    let obj0 = gallery_object_center_mm(0);

    // 1. Untrained residents queried via `?` prefix, `ask_*`, `?`-suffix, and unpointed speech
    //    MUST NOT echo unheard tokens and MUST remain at vocab=0, teaching_turns=0!
    for req_json in [
        serde_json::json!({ "text": "?glorp snarkle", "point_target_mm": obj0 }),
        serde_json::json!({ "text": "ask_attr", "point_target_mm": obj0 }),
        serde_json::json!({ "text": "color?", "point_target_mm": obj0 }),
        serde_json::json!({ "text": "hello bliff" }),
    ] {
        let (st, raw) = http_call(addr, "POST", "/api/talk", Some(&req_json.to_string()));
        assert_eq!(st, 200, "query failed: {raw}");
        let tr: TalkResponse = serde_json::from_str(&raw).unwrap();
        assert_eq!(tr.speaker_energy_ledger.drift_mj, 0);
        for out in &tr.resident_outcomes {
            assert!(
                out.response_transcript.is_empty(),
                "untrained resident must stay silent on non-echo query, got {:?}",
                out.response_transcript
            );
        }
    }
    let (st, raw_v0) = http_call(addr, "GET", "/api/village", None);
    assert_eq!(st, 200);
    let v0: VillageInfoDto = serde_json::from_str(&raw_v0).unwrap();
    for c in &v0.checkpoints {
        assert_eq!(c.heard_vocab_size, 0);
        assert_eq!(c.teaching_turns, 0);
    }

    // 2. Explicit pointed ostensive teaching (`/teach`) updates ONLY sighted Hearth & Terrace!
    let teach_req = serde_json::json!({
        "text": "warm stone hold",
        "point_target_mm": obj0
    })
    .to_string();
    let (st, _) = http_call(addr, "POST", "/api/talk", Some(&teach_req));
    assert_eq!(st, 200);
    let (st, _) = http_call(addr, "POST", "/api/sleep", Some(r#"{"ticks":1}"#));
    assert_eq!(st, 200);

    let (st, raw_v1) = http_call(addr, "GET", "/api/village", None);
    assert_eq!(st, 200);
    let v1: VillageInfoDto = serde_json::from_str(&raw_v1).unwrap();
    assert_eq!(v1.checkpoints[0].heard_vocab_size, 3);
    assert_eq!(v1.checkpoints[0].teaching_turns, 1);
    assert_eq!(v1.checkpoints[1].heard_vocab_size, 3);
    assert_eq!(v1.checkpoints[1].teaching_turns, 1);
    assert_eq!(v1.checkpoints[2].heard_vocab_size, 0);
    assert_eq!(v1.checkpoints[2].teaching_turns, 0);

    // 3. After teaching, non-echo queries (novel distractors + `ask_*` + unpointed chat)
    //    MUST NOT echo unheard distractors and MUST preserve vocab & teaching_turns bit-exact!
    for req_json in [
        serde_json::json!({ "text": "?glorp snarkle bliff", "point_target_mm": obj0 }),
        serde_json::json!({ "text": "ask_attr", "point_target_mm": obj0 }),
        serde_json::json!({ "text": "ask_shape", "point_target_mm": obj0 }),
        serde_json::json!({ "text": "zork quux" }),
    ] {
        let (st, raw) = http_call(addr, "POST", "/api/talk", Some(&req_json.to_string()));
        assert_eq!(st, 200);
        let tr: TalkResponse = serde_json::from_str(&raw).unwrap();
        assert_eq!(tr.speaker_energy_ledger.drift_mj, 0);
        for out in &tr.resident_outcomes {
            let low = out.response_transcript.to_ascii_lowercase();
            for banned in ["glorp", "snarkle", "bliff", "zork", "quux", "ask_attr", "ask_shape"] {
                assert!(
                    !low.contains(banned),
                    "non-echo query echoed prompt token '{banned}' in {:?}",
                    out.response_transcript
                );
            }
        }
    }

    let (st, raw_v2) = http_call(addr, "GET", "/api/village", None);
    assert_eq!(st, 200);
    let v2: VillageInfoDto = serde_json::from_str(&raw_v2).unwrap();
    for idx in 0..3 {
        assert_eq!(
            v2.checkpoints[idx].heard_vocab_size,
            v1.checkpoints[idx].heard_vocab_size,
            "non-echo queries must not mutate heard_vocab_size on resident {idx}"
        );
        assert_eq!(
            v2.checkpoints[idx].teaching_turns,
            v1.checkpoints[idx].teaching_turns,
            "non-echo queries must not mutate teaching_turns on resident {idx}"
        );
    }

    server.shutdown();
}

#[test]
fn village_wmind02_exact_and_1bit_mixed_scale_and_auto_route_e2e() {
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use wrela_cli::wrela_dialogue_world::{
        default_village_resident_specs, gallery_object_center_mm, should_use_compact_wmind02,
        CompiledVillageDialogue, VillageMindResident, WrelaDialogueConfig,
        WrelaVillageSessionBackend,
    };
    use wrela_gpu::mind_gpu::MindGpuEngine;
    use wrela_gpu::GpuContext;
    use wrela_host::real_mind::backbone::MindConfig;
    use wrela_host::real_mind::{Wmind02PackMode, WMIND02_MAGIC, WMIND_MAGIC};
    use wrela_tune::oracle::OracleClient;
    use wrela_web::dialogue_server::{ChessStateDto, VillageInfoDto};

    // 1. Verify >= 100M compact WMIND02 auto-routing policy on zero-alloc presets.
    assert!(!should_use_compact_wmind02(
        MindConfig::default_verified(1)
            .accounting_estimate()
            .total_learned_params
    ));
    assert!(!should_use_compact_wmind02(
        MindConfig::scale_16m(1)
            .accounting_estimate()
            .total_learned_params
    ));
    assert!(should_use_compact_wmind02(
        MindConfig::scale_500m(1)
            .accounting_estimate()
            .total_learned_params
    ));
    assert!(should_use_compact_wmind02(
        MindConfig::scale_2b(1)
            .accounting_estimate()
            .total_learned_params
    ));

    // 2. Build a mixed-scale 3-resident checkpoint dir combining:
    //    - Resident 0 (`scale_4m`, 4.0M) saved as `WMIND02 ExactE8I8` (0-LSB!)
    //    - Resident 1 (`default_verified`, 3.25M) saved as `WMIND02 PackedE8Shell1Bit` (~1 bit/weight!)
    //    - Resident 2 (`default_verified`, 3.25M) saved via `save_to_file` (`WMIND01`)
    let tmp_dir: PathBuf = std::env::temp_dir().join(format!(
        "wrela_mixed_wmind02_e2e_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let specs = default_village_resident_specs();
    let mut r0 = VillageMindResident::new(0, &specs[0].name, MindConfig::scale_4m(0xAA01));
    let mut r1 = VillageMindResident::new(1, &specs[1].name, MindConfig::default_verified(0xAA02));
    let mut r2 = VillageMindResident::new(2, &specs[2].name, MindConfig::default_verified(0xAA03));
    let _ = r0.inner.kbank_mut().compile_concept(
        Some("mixed_elder_4m".to_string()),
        1,
        vec![],
        [42i16; 16],
    );
    let _ = r1.inner.kbank_mut().compile_concept(
        Some("compact_1bit_3m".to_string()),
        1,
        vec![],
        [77i16; 16],
    );

    let p0 = tmp_dir.join(&specs[0].checkpoint_filename);
    let p1 = tmp_dir.join(&specs[1].checkpoint_filename);
    let p2 = tmp_dir.join(&specs[2].checkpoint_filename);

    let r0_hash_pre = r0.state_hash();
    let r0_w1_len = r0.encode_checkpoint().len();
    let r0_w2_exact_len = r0
        .save_to_file_wmind02(&p0, Wmind02PackMode::ExactE8I8)
        .expect("save WMIND02 ExactE8I8");
    let r1_w1_len = r1.encode_checkpoint().len();
    let r1_w2_1bit_len = r1
        .save_to_file_wmind02(&p1, Wmind02PackMode::PackedE8Shell1Bit)
        .expect("save WMIND02 PackedE8Shell1Bit");
    let r2_w1_len = r2.save_to_file(&p2).expect("save WMIND01");

    assert!(
        r0_w2_exact_len < r0_w1_len,
        "WMIND02 ExactE8I8 ({r0_w2_exact_len}) must be smaller than WMIND01 ({r0_w1_len})"
    );
    assert!(
        r1_w2_1bit_len * 4 < r1_w1_len,
        "WMIND02 PackedE8Shell1Bit ({r1_w2_1bit_len}) must be >4x smaller than WMIND01 ({r1_w1_len})"
    );
    assert!(r2_w1_len > 0);
    assert_eq!(&std::fs::read(&p0).unwrap()[0..8], WMIND02_MAGIC);
    assert_eq!(&std::fs::read(&p1).unwrap()[0..8], WMIND02_MAGIC);
    assert_eq!(&std::fs::read(&p2).unwrap()[0..8], WMIND_MAGIC);

    // 3. Direct zero-throwaway reload via `from_checkpoint_file` + optional live GPU 0-LSB check!
    let mut loaded_residents = vec![
        VillageMindResident::from_checkpoint_file(0, &specs[0].name, &p0).expect("load r0 WMIND02"),
        VillageMindResident::from_checkpoint_file(1, &specs[1].name, &p1).expect("load r1 WMIND02 1bit"),
        VillageMindResident::from_checkpoint_file(2, &specs[2].name, &p2).expect("load r2 WMIND01"),
    ];
    assert_eq!(
        loaded_residents[0].state_hash(),
        r0_hash_pre,
        "WMIND02 ExactE8I8 must preserve 0-LSB identical state_hash"
    );
    assert_eq!(loaded_residents[0].inner.kbank().active_concepts(), 1);
    assert_eq!(loaded_residents[1].inner.kbank().active_concepts(), 1);
    assert!(
        loaded_residents[0].accounting().total_learned_params
            > loaded_residents[1].accounting().total_learned_params,
        "mixed-scale resident 0 (4M) must retain larger param count than resident 1 (3.25M)"
    );

    if let Ok(ctx) = GpuContext::acquire() {
        if let Ok(engine) = MindGpuEngine::new(ctx) {
            let eng = Arc::new(engine);
            for r in &mut loaded_residents {
                r.attach_gpu_engine(Arc::clone(&eng))
                    .expect("mixed-scale WMIND01/WMIND02 resident must pass 0-LSB GPU certification");
            }
        }
    }

    // 4. Mount mixed-scale residents directly onto compiled VillageDialogue.Wrela & exercise HTTP!
    let oracle_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../spec/.lake/build/bin/wrela-oracle");
    let client = OracleClient::discover(None)
        .or_else(|_| OracleClient::discover(Some(&oracle_path)))
        .expect("discover wrela-oracle");
    let mut worker = client.spawn_worker().expect("spawn oracle worker");
    let village_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../cartridges/showcase/VillageDialogue.Wrela");
    let compiled =
        CompiledVillageDialogue::compile_path(&mut worker, &village_path).expect("compile village");

    let cfg = WrelaDialogueConfig {
        wall_present: true,
        soundproof_wall: false,
        energy_override_mj: None,
    };
    let backend =
        WrelaVillageSessionBackend::new(&compiled, cfg, loaded_residents, Some(tmp_dir.clone()))
            .expect("mixed-scale village backend");
    let server =
        DialogueSessionServer::start("127.0.0.1:0", Box::new(backend)).expect("mixed-scale server");
    let addr = server.local_addr();

    let (st, v_raw) = http_call(addr, "GET", "/api/village", None);
    assert_eq!(st, 200);
    let vinfo: VillageInfoDto = serde_json::from_str(&v_raw).unwrap();
    assert_eq!(vinfo.checkpoints.len(), 3);
    assert!(vinfo.checkpoints.iter().all(|c| c.loaded_from_disk));
    assert!(vinfo.checkpoints[0].learned_params > vinfo.checkpoints[1].learned_params);
    assert_eq!(vinfo.checkpoints[1].learned_params, vinfo.checkpoints[2].learned_params);

    // Live non-echo query + physical chess check on mixed-scale village:
    let obj0 = gallery_object_center_mm(0);
    let q_req = serde_json::json!({ "text": "?ask_attr", "point_target_mm": obj0 }).to_string();
    let (st, q_raw) = http_call(addr, "POST", "/api/talk", Some(&q_req));
    assert_eq!(st, 200);
    let q_resp: TalkResponse = serde_json::from_str(&q_raw).unwrap();
    assert_eq!(q_resp.speaker_energy_ledger.drift_mj, 0);

    let (st, ch_raw) = http_call(addr, "GET", "/api/chess", None);
    assert_eq!(st, 200);
    let ch: ChessStateDto = serde_json::from_str(&ch_raw).unwrap();
    assert_eq!(ch.pieces_closed_total, 32);

    server.shutdown();

    // 5. Negative control: 1-bit flip on WMIND02 PackedE8Shell1Bit file MUST fail closed on CRC32!
    let mut bad_w2 = std::fs::read(&p1).unwrap();
    let mid = bad_w2.len() / 2;
    bad_w2[mid] ^= 0x01;
    std::fs::write(&p1, &bad_w2).unwrap();
    let err = VillageMindResident::from_checkpoint_file(1, &specs[1].name, &p1)
        .expect_err("1-bit tampered WMIND02 file must fail closed");
    assert!(
        err.to_ascii_lowercase().contains("crc"),
        "expected CRC32 failure on WMIND02 tamper, got: {err}"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn village_wmind03_byte_latent_http_metal_0lsb_and_cold_reload_e2e() {
    use std::path::{Path, PathBuf};
    use wrela_cli::wrela_dialogue_world::{
        default_village_resident_specs, gallery_object_center_mm, should_use_compact_wmind02,
        CompiledVillageDialogue, VillageMindResident, WrelaDialogueConfig,
        WrelaVillageSessionBackend,
    };
    use wrela_gpu::mind_gpu::MindGpuEngine;
    use wrela_gpu::GpuContext;
    use wrela_host::real_mind::backbone::MindConfig;
    use wrela_host::real_mind::{
        ingest_sensorium_event, run_circadian_sleep_day, ByteLatentConfig, EmbodiedSensoriumEvent,
        Wmind02PackMode, WMIND03_MAGIC, WMIND04_MAGIC,
    };
    use wrela_tune::oracle::OracleClient;
    use wrela_web::dialogue_server::{CheckpointResponse, VillageInfoDto};

    let tmp_dir: PathBuf = std::env::temp_dir().join(format!(
        "wrela_wmind03_village_e2e_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    // 1. Build 3 embodied WMIND03 residents with real `@sensorium` episodes + circadian sleep
    //    (ZERO offline text injection; Hearth & Terrace witness Object 0 + open Library vol 2).
    let specs = default_village_resident_specs();
    let obj0_sig: [i16; 8] = [920, 160, 150, 910, 160, 170, 910, 180];
    let mut seed_residents = Vec::with_capacity(3);
    for (idx, spec) in specs.iter().enumerate() {
        let mut r = VillageMindResident::new(
            spec.resident_id,
            &spec.name,
            MindConfig::default_verified(0x3000 + idx as u64),
        );
        r.inner
            .mind
            .enable_byte_latent(ByteLatentConfig::default_verified(0x4000 + idx as u64));
        if idx < 2 {
            let _ = r.inner.kbank_mut().compile_concept(
                Some("stone".to_string()),
                1,
                vec![],
                [64i16; 16],
            );
            for _ in 0..9 {
                ingest_sensorium_event(
                    &mut r.inner.mind,
                    &EmbodiedSensoriumEvent::OstensiveTutorPointing {
                        surface_signature: obj0_sig,
                        target_relative_mm: [0, 100, 1800],
                        speaker_distance_mm: 2200,
                        vis_occluded: false,
                        prompt_bytes: b"what do you see".to_vec(),
                        utterance_bytes: b"warm red stone cube".to_vec(),
                    },
                    640,
                )
                .expect("ingest ostensive pointing");
            }
            ingest_sensorium_event(
                &mut r.inner.mind,
                &EmbodiedSensoriumEvent::VoluntaryShelfLookup {
                    volume_id: 2,
                    page_idx: 0,
                    zone_id: 0,
                    title_bytes: b"Physical 3D Chess Rulebook".to_vec(),
                    page_bytes: b"Rook glides along open ranks and files while knight leaps."
                        .to_vec(),
                },
                512,
            )
            .expect("ingest open shelf lookup");
            run_circadian_sleep_day(&mut r.inner.mind, 2, 512, 12, 1400)
                .expect("circadian sleep consolidation");
        }
        seed_residents.push(r);
    }

    // Verify automatic WMIND04 routing on `save_to_file`, compact 1-bit WMIND04 compression,
    // AND transparent backward-compatible WMIND03 load!
    assert!(should_use_compact_wmind02(100_000_000));
    let compact_w4 = seed_residents[0].encode_checkpoint_wmind04(Wmind02PackMode::PackedE8Shell1Bit);
    let exact_w4 = seed_residents[0].encode_checkpoint_wmind04(Wmind02PackMode::ExactE8I8);
    assert_eq!(&compact_w4[0..8], WMIND04_MAGIC);
    assert_eq!(&exact_w4[0..8], WMIND04_MAGIC);
    assert!(
        compact_w4.len() * 2 < exact_w4.len(),
        "WMIND04 1-bit ({}) must be >2x smaller than exact ({})",
        compact_w4.len(),
        exact_w4.len()
    );

    // Backward-compatibility check: explicitly written legacy WMIND03 still loads transparently!
    let legacy_w3_path = tmp_dir.join("legacy_resident_0_wmind03.wmind");
    let w3_len = seed_residents[0]
        .save_to_file_wmind03(&legacy_w3_path, Wmind02PackMode::ExactE8I8)
        .expect("save legacy WMIND03");
    assert!(w3_len > 0);
    assert_eq!(&std::fs::read(&legacy_w3_path).unwrap()[0..8], WMIND03_MAGIC);
    let loaded_legacy_w3 =
        VillageMindResident::from_checkpoint_file(0, &specs[0].name, &legacy_w3_path)
            .expect("legacy WMIND03 checkpoint must load transparently");
    assert!(loaded_legacy_w3.has_byte_latent());
    assert_eq!(
        loaded_legacy_w3.inner.mind.life_journal.episodes.len(),
        seed_residents[0].inner.mind.life_journal.episodes.len()
    );
    let _ = std::fs::remove_file(&legacy_w3_path);

    let mut saved_paths = Vec::with_capacity(3);
    for (idx, r) in seed_residents.iter_mut().enumerate() {
        let p = tmp_dir.join(&specs[idx].checkpoint_filename);
        let written = r.save_to_file(&p).expect("auto-route save_to_file -> WMIND04");
        assert!(written > 0);
        assert_eq!(
            &std::fs::read(&p).unwrap()[0..8],
            WMIND04_MAGIC,
            "resident with active ByteLatentBackbone must auto-route save_to_file to WMIND04"
        );
        saved_paths.push(p);
    }

    // 2. Compile VillageDialogue.Wrela and spawn twin CPU + GPU (Apple M4 Metal) live HTTP servers!
    let oracle_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../spec/.lake/build/bin/wrela-oracle");
    let client = OracleClient::discover(None)
        .or_else(|_| OracleClient::discover(Some(&oracle_path)))
        .expect("discover wrela-oracle");
    let mut worker = client.spawn_worker().expect("spawn oracle worker");
    let village_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../cartridges/showcase/VillageDialogue.Wrela");
    let compiled =
        CompiledVillageDialogue::compile_path(&mut worker, &village_path).expect("compile village");

    let cfg = WrelaDialogueConfig {
        wall_present: true,
        soundproof_wall: false,
        energy_override_mj: None,
    };

    let load_trio = |attach_gpu: bool| -> (Vec<VillageMindResident>, bool) {
        let mut res = Vec::with_capacity(3);
        for (idx, spec) in specs.iter().enumerate() {
            res.push(
                VillageMindResident::from_checkpoint_file(
                    spec.resident_id,
                    &spec.name,
                    &saved_paths[idx],
                )
                .expect("load WMIND03 from disk"),
            );
        }
        let mut gpu_attached = false;
        if attach_gpu {
            if let Ok(ctx) = GpuContext::acquire() {
                if let Ok(engine) = MindGpuEngine::new(ctx) {
                    let eng = Arc::new(engine);
                    for r in &mut res {
                        r.attach_gpu_engine(Arc::clone(&eng))
                            .expect("WMIND03 resident must pass 0-LSB GPU certification");
                    }
                    gpu_attached = true;
                }
            }
        }
        (res, gpu_attached)
    };

    let (cpu_res, _) = load_trio(false);
    let (gpu_res, gpu_attached) = load_trio(true);

    let srv_cpu = DialogueSessionServer::start(
        "127.0.0.1:0",
        Box::new(
            WrelaVillageSessionBackend::new(&compiled, cfg, cpu_res, Some(tmp_dir.clone()))
                .expect("cpu backend"),
        ),
    )
    .expect("cpu server");
    let srv_gpu = DialogueSessionServer::start(
        "127.0.0.1:0",
        Box::new(
            WrelaVillageSessionBackend::new(&compiled, cfg, gpu_res, Some(tmp_dir.clone()))
                .expect("gpu backend"),
        ),
    )
    .expect("gpu server");

    // 3. Verify GET /api/village surfaces ByteLatent telemetry without leaking private weights/journal.
    let (st_c, raw_vc_before) = http_call(srv_cpu.local_addr(), "GET", "/api/village", None);
    let (st_g, raw_vg_before) = http_call(srv_gpu.local_addr(), "GET", "/api/village", None);
    assert_eq!(st_c, 200);
    assert_eq!(st_g, 200);
    assert!(!raw_vg_before.contains("w_byte_head"));
    assert!(!raw_vg_before.contains("lived_bytes"));
    let vc_before: VillageInfoDto = serde_json::from_str(&raw_vc_before).unwrap();
    let vg_before: VillageInfoDto = serde_json::from_str(&raw_vg_before).unwrap();
    for idx in 0..3 {
        assert_eq!(
            vg_before.checkpoints[idx].state_hash_hex,
            vc_before.checkpoints[idx].state_hash_hex
        );
        let bl = &vg_before.checkpoints[idx].byte_latent;
        assert!(bl.has_byte_latent);
        assert_eq!(bl.byte_params, 2_213_656);
        if idx < 2 {
            assert!(bl.journal_episodes >= 4);
            assert_eq!(bl.library_citations, 1);
            assert!(bl.chunk_compression_q8 >= 256);
        }
    }

    // 4. Multi-word raw-byte non-echo query with unseen gibberish while pointing at Object 0:
    //    - Hearth (0) & Terrace (1) reply 0-LSB identically on GPU == CPU with 0% prompt echo!
    //    - Occluded Alcove (2) behind stone partition receives 0 tokens & stays strictly silent!
    let obj0 = gallery_object_center_mm(0);
    let q_multi = serde_json::json!({
        "text": "?what is zxqv blorf snarkle on pedestal",
        "point_target_mm": obj0
    })
    .to_string();
    let (st_qc, raw_qc) = http_call(srv_cpu.local_addr(), "POST", "/api/talk", Some(&q_multi));
    let (st_qg, raw_qg) = http_call(srv_gpu.local_addr(), "POST", "/api/talk", Some(&q_multi));
    assert_eq!(st_qc, 200, "cpu multi-word query failed: {raw_qc}");
    assert_eq!(st_qg, 200, "gpu multi-word query failed: {raw_qg}");
    let tc: TalkResponse = serde_json::from_str(&raw_qc).unwrap();
    let tg: TalkResponse = serde_json::from_str(&raw_qg).unwrap();
    assert_eq!(tc.speaker_energy_ledger.drift_mj, 0);
    assert_eq!(tg.speaker_energy_ledger.drift_mj, 0);
    for idx in 0..3 {
        assert_eq!(
            tg.resident_outcomes[idx].response_transcript,
            tc.resident_outcomes[idx].response_transcript,
            "WMIND03 GPU == CPU 0-LSB reply parity failed on resident {idx}"
        );
    }
    for idx in 0..2 {
        let tr = &tg.resident_outcomes[idx].response_transcript;
        assert!(
            !tr.is_empty(),
            "trained WMIND03 sighted resident {idx} must emit non-empty raw-byte reply"
        );
        let low = tr.to_ascii_lowercase();
        assert!(
            !low.contains("zxqv") && !low.contains("blorf") && !low.contains("snarkle"),
            "WMIND03 query must have 0% prompt echo on resident {idx}: {tr:?}"
        );
    }
    // Behind-wall negative control: Alcove (2) sees no pointing & hears 0 tokens -> strictly silent!
    assert!(!tg.resident_outcomes[2]
        .pointing_los
        .as_ref()
        .unwrap()
        .dual_los_clear);
    assert_eq!(
        tg.resident_outcomes[2].acoustic_arrival.received_tokens.len(),
        0
    );
    assert_eq!(tg.resident_outcomes[2].response_transcript, "");

    // 5. Verify 0-LSB read-only query invariance + updated Mechanism #1 telemetry on GET /api/village!
    let (st_va, raw_vg_after) = http_call(srv_gpu.local_addr(), "GET", "/api/village", None);
    assert_eq!(st_va, 200);
    let vg_after: VillageInfoDto = serde_json::from_str(&raw_vg_after).unwrap();
    for idx in 0..3 {
        assert_eq!(
            vg_after.checkpoints[idx].state_hash_hex,
            vg_before.checkpoints[idx].state_hash_hex,
            "non-echo WMIND03 query must not mutate backbone or ByteLatent weights"
        );
        assert_eq!(
            vg_after.checkpoints[idx].byte_latent.journal_episodes,
            vg_before.checkpoints[idx].byte_latent.journal_episodes,
            "non-echo WMIND03 query must not mutate EmbodiedLifeJournal"
        );
        assert_eq!(
            vg_after.checkpoints[idx].kbank_active_concepts,
            vg_before.checkpoints[idx].kbank_active_concepts
        );
    }
    assert!(vg_after.checkpoints[0].byte_latent.last_epistemic_gap_q12 > 0);
    assert!(vg_after.checkpoints[0].byte_latent.last_drafts_used >= 1);
    assert_eq!(vg_after.checkpoints[2].byte_latent.last_drafts_used, 0);

    // 6. Silent pointing behind-wall occlusion control + live /api/checkpoint/save -> cold reload!
    let q_silent = serde_json::json!({ "text": "", "point_target_mm": obj0 }).to_string();
    let (st_sc, raw_sc) = http_call(srv_cpu.local_addr(), "POST", "/api/talk", Some(&q_silent));
    let (st_sg, raw_sg) = http_call(srv_gpu.local_addr(), "POST", "/api/talk", Some(&q_silent));
    assert_eq!(st_sc, 200);
    assert_eq!(st_sg, 200);
    let sc: TalkResponse = serde_json::from_str(&raw_sc).unwrap();
    let sg: TalkResponse = serde_json::from_str(&raw_sg).unwrap();
    assert_eq!(
        sg.resident_outcomes[0].response_transcript,
        sc.resident_outcomes[0].response_transcript
    );
    assert!(!sg.resident_outcomes[0].response_transcript.is_empty());
    assert_eq!(sg.resident_outcomes[2].response_transcript, "");

    let save_dir = tmp_dir.join("resaved");
    let save_req = serde_json::json!({ "dir": save_dir.display().to_string() }).to_string();
    let (st_sv, raw_sv) =
        http_call(srv_gpu.local_addr(), "POST", "/api/checkpoint/save", Some(&save_req));
    assert_eq!(st_sv, 200, "resave failed: {raw_sv}");
    let sv: CheckpointResponse = serde_json::from_str(&raw_sv).unwrap();
    for spec in &specs {
        let p = save_dir.join(&spec.checkpoint_filename);
        assert_eq!(&std::fs::read(&p).unwrap()[0..8], WMIND04_MAGIC);
    }
    srv_cpu.shutdown();
    srv_gpu.shutdown();

    // 7. Cold-start brand-new GPU server from `save_dir` and verify bit-exact WMIND04 continuation
    //    (including all 4 BennaFusiCascade4 synapse tiers)!
    let mut cold_res = Vec::with_capacity(3);
    for spec in &specs {
        let p = save_dir.join(&spec.checkpoint_filename);
        cold_res.push(
            VillageMindResident::from_checkpoint_file(spec.resident_id, &spec.name, &p)
                .expect("cold reload WMIND04"),
        );
    }
    {
        let bl_seed = seed_residents[0].inner.mind.byte_latent.as_ref().unwrap();
        let bl_cold = cold_res[0].inner.mind.byte_latent.as_ref().unwrap();
        assert_eq!(bl_cold.cas_byte_head.u0, bl_seed.cas_byte_head.u0);
        assert_eq!(bl_cold.cas_byte_head.u1, bl_seed.cas_byte_head.u1);
        assert_eq!(bl_cold.cas_byte_head.u2, bl_seed.cas_byte_head.u2);
        assert_eq!(bl_cold.cas_byte_head.u3, bl_seed.cas_byte_head.u3);
    }
    if gpu_attached {
        if let Ok(ctx) = GpuContext::acquire() {
            if let Ok(engine) = MindGpuEngine::new(ctx) {
                let eng = Arc::new(engine);
                for r in &mut cold_res {
                    r.attach_gpu_engine(Arc::clone(&eng))
                        .expect("cold-reloaded WMIND04 GPU 0-LSB check");
                }
            }
        }
    }
    let srv_cold = DialogueSessionServer::start(
        "127.0.0.1:0",
        Box::new(
            WrelaVillageSessionBackend::new(&compiled, cfg, cold_res, Some(save_dir.clone()))
                .expect("cold backend"),
        ),
    )
    .expect("cold server");

    let (st_vc, raw_vcold) = http_call(srv_cold.local_addr(), "GET", "/api/village", None);
    assert_eq!(st_vc, 200);
    let vcold: VillageInfoDto = serde_json::from_str(&raw_vcold).unwrap();
    for idx in 0..3 {
        assert!(vcold.checkpoints[idx].byte_latent.has_byte_latent);
        assert_eq!(
            vcold.checkpoints[idx].state_hash_hex,
            sv.checkpoints[idx].state_hash_hex
        );
        assert_eq!(
            vcold.checkpoints[idx].byte_latent.journal_episodes,
            sv.checkpoints[idx].byte_latent.journal_episodes
        );
    }
    let (st_qcold, raw_qcold) =
        http_call(srv_cold.local_addr(), "POST", "/api/talk", Some(&q_multi));
    assert_eq!(st_qcold, 200);
    let tcold: TalkResponse = serde_json::from_str(&raw_qcold).unwrap();
    for idx in 0..3 {
        assert_eq!(
            tcold.resident_outcomes[idx].response_transcript,
            tg.resident_outcomes[idx].response_transcript,
            "cold-reloaded WMIND03 resident {idx} must reply bit-identically"
        );
    }

    // 7b. Interactive `/api/sleep` on 10-episode WMIND03 resident MUST bound circadian replay to
    //     top-8 salient episodes (1 epoch) AND preserve all 10 episodes in `life_journal`!
    let eps_before_sleep = vcold.checkpoints[0].byte_latent.journal_episodes;
    assert_eq!(eps_before_sleep, 10);
    let (st_slp, raw_slp) = http_call(
        srv_cold.local_addr(),
        "POST",
        "/api/sleep",
        Some(r#"{"resident_id":0,"ticks":4}"#),
    );
    assert_eq!(st_slp, 200, "bounded WMIND03 /api/sleep failed: {raw_slp}");
    let slp_resp: SleepResponse = serde_json::from_str(&raw_slp).unwrap();
    assert_eq!(slp_resp.reports.len(), 1);
    assert!(
        slp_resp.reports[0].episodes_replayed <= 8,
        "interactive /api/sleep must cap WMIND03 circadian replay to <= 8 salient episodes, got {}",
        slp_resp.reports[0].episodes_replayed
    );
    let (st_vslp, raw_vslp) = http_call(srv_cold.local_addr(), "GET", "/api/village", None);
    assert_eq!(st_vslp, 200);
    let vslp: VillageInfoDto = serde_json::from_str(&raw_vslp).unwrap();
    assert_eq!(
        vslp.checkpoints[0].byte_latent.journal_episodes, eps_before_sleep,
        "bounded /api/sleep must preserve 100% of resident life_journal episodes"
    );
    srv_cold.shutdown();

    // 8. Negative control: 1-bit flip on WMIND04 file MUST fail closed on CRC32!
    let p0 = save_dir.join(&specs[0].checkpoint_filename);
    let mut tampered = std::fs::read(&p0).unwrap();
    let mid = tampered.len() / 2;
    tampered[mid] ^= 0x01;
    std::fs::write(&p0, &tampered).unwrap();
    let err = VillageMindResident::from_checkpoint_file(0, &specs[0].name, &p0)
        .expect_err("1-bit tampered WMIND04 file must fail closed");
    assert!(
        err.to_ascii_lowercase().contains("crc"),
        "expected CRC32 failure on WMIND04 tamper, got: {err}"
    );

    eprintln!(
        "[M18 WMIND04 E2E PASS] gpu_attached={gpu_attached} | hearth_reply={:?} | terrace_reply={:?} | alcove_occluded={:?} | gap={} drafts={}",
        tg.resident_outcomes[0].response_transcript,
        tg.resident_outcomes[1].response_transcript,
        tg.resident_outcomes[2].response_transcript,
        vg_after.checkpoints[0].byte_latent.last_epistemic_gap_q12,
        vg_after.checkpoints[0].byte_latent.last_drafts_used,
    );
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn northlight_living_unified_valley_chunk_pager_http_metal_0lsb_e2e() {
    use std::path::Path;
    use wrela_cli::wrela_dialogue_world::{
        default_village_resident_specs, gallery_object_center_mm, CompiledVillageDialogue,
        VillageMindResident, WrelaDialogueConfig, WrelaVillageSessionBackend,
    };
    use wrela_gpu::mind_gpu::MindGpuEngine;
    use wrela_gpu::GpuContext;
    use wrela_host::real_mind::backbone::MindConfig;
    use wrela_host::real_mind::{
        ingest_sensorium_event, run_circadian_sleep_day, ByteLatentConfig, EmbodiedSensoriumEvent,
    };
    use wrela_tune::oracle::OracleClient;
    use wrela_web::dialogue_server::{
        ChessActionResponse, NorthlightLiveSnapshotDto, ValleyActionResponse,
    };

    let oracle_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../spec/.lake/build/bin/wrela-oracle");
    let client = OracleClient::discover(None)
        .or_else(|_| OracleClient::discover(Some(&oracle_path)))
        .expect("discover wrela-oracle");
    let mut worker = client.spawn_worker().expect("spawn oracle worker");
    let nl_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../cartridges/showcase/NorthlightLiving.Wrela");
    let compiled = CompiledVillageDialogue::compile_path(&mut worker, &nl_path)
        .expect("compile NorthlightLiving.Wrela");

    let specs = default_village_resident_specs();
    let obj0_sig: [i16; 8] = [920, 160, 150, 910, 160, 170, 910, 180];
    let build_trio = |attach_gpu: bool| -> (Vec<VillageMindResident>, bool) {
        let mut residents = Vec::with_capacity(3);
        for (idx, spec) in specs.iter().enumerate() {
            let mut r = VillageMindResident::new(
                spec.resident_id,
                &spec.name,
                MindConfig::default_verified(0x4C00 + idx as u64),
            );
            r.inner
                .mind
                .enable_byte_latent(ByteLatentConfig::default_verified(0x5C00 + idx as u64));
            if idx < 2 {
                for _ in 0..3 {
                    ingest_sensorium_event(
                        &mut r.inner.mind,
                        &EmbodiedSensoriumEvent::OstensiveTutorPointing {
                            surface_signature: obj0_sig,
                            target_relative_mm: [0, 100, 1800],
                            speaker_distance_mm: 2200,
                            vis_occluded: false,
                            prompt_bytes: b"what do you see".to_vec(),
                            utterance_bytes: b"warm cedar stone".to_vec(),
                        },
                        640,
                    )
                    .unwrap();
                }
                run_circadian_sleep_day(&mut r.inner.mind, 2, 512, 10, 1400).unwrap();
            }
            residents.push(r);
        }
        let mut gpu_attached = false;
        if attach_gpu {
            if let Ok(ctx) = GpuContext::acquire() {
                if let Ok(engine) = MindGpuEngine::new(ctx) {
                    let eng = Arc::new(engine);
                    for r in &mut residents {
                        r.attach_gpu_engine(Arc::clone(&eng))
                            .expect("NorthlightLiving resident must pass 0-LSB GPU certification");
                    }
                    gpu_attached = true;
                }
            }
        }
        (residents, gpu_attached)
    };

    let cfg = WrelaDialogueConfig {
        wall_present: true,
        soundproof_wall: false,
        energy_override_mj: None,
    };

    let (cpu_res, _) = build_trio(false);
    let (gpu_res, gpu_attached) = build_trio(true);
    let (ctrl_res, _) = build_trio(false);

    let srv_cpu = DialogueSessionServer::start(
        "127.0.0.1:0",
        Box::new(
            WrelaVillageSessionBackend::new(&compiled, cfg, cpu_res, None).expect("cpu nl backend"),
        ),
    )
    .expect("cpu nl server");
    let srv_gpu = DialogueSessionServer::start(
        "127.0.0.1:0",
        Box::new(
            WrelaVillageSessionBackend::new(&compiled, cfg, gpu_res, None).expect("gpu nl backend"),
        ),
    )
    .expect("gpu nl server");
    let srv_no_weir = DialogueSessionServer::start(
        "127.0.0.1:0",
        Box::new(
            WrelaVillageSessionBackend::new(&compiled, cfg, ctrl_res, None)
                .expect("no_weir nl backend"),
        ),
    )
    .expect("no_weir nl server");

    // Helper: fire identical POST /api/valley on BOTH GPU and CPU servers and assert 0-LSB parity!
    let post_valley_both = |req_json: &str| -> ValleyActionResponse {
        let (sc, bc) = http_call(srv_cpu.local_addr(), "POST", "/api/valley", Some(req_json));
        let (sg, bg) = http_call(srv_gpu.local_addr(), "POST", "/api/valley", Some(req_json));
        assert_eq!(sc, 200, "cpu /api/valley failed: {bc}");
        assert_eq!(sg, 200, "gpu /api/valley failed: {bg}");
        let rc: ValleyActionResponse = serde_json::from_str(&bc).unwrap();
        let rg: ValleyActionResponse = serde_json::from_str(&bg).unwrap();
        assert_eq!(rg, rc, "NorthlightLiving GPU == CPU 0-LSB mismatch for {req_json}");
        assert!(rg.snapshot.conservation_laws_verified);
        assert_eq!(rg.snapshot.conservation_laws_count, 10);
        assert_eq!(rg.snapshot.chunk_pager.mass_conservation_drift, 0);
        rg
    };

    // 1. Initial GET /api/valley snapshot: 10/10 laws verified, ChunkPager live, zero private leaks!
    let (st0, raw0) = http_call(srv_gpu.local_addr(), "GET", "/api/valley", None);
    assert_eq!(st0, 200, "GET /api/valley failed: {raw0}");
    assert!(!raw0.contains("w_byte_head"));
    assert!(!raw0.contains("w_lm_head"));
    let snap0: NorthlightLiveSnapshotDto = serde_json::from_str(&raw0).unwrap();
    assert!(snap0.conservation_laws_verified);
    assert_eq!(snap0.conservation_laws_count, 10);
    assert_eq!(snap0.valley_tree_felled_bits, 0);
    assert_eq!(snap0.agent_pos.len(), 3);
    assert_eq!(snap0.site_temp_k.len(), 16);
    assert_eq!(snap0.chunk_pager.resident_chunks, 1);
    assert_eq!(snap0.chunk_pager.mass_conservation_drift, 0);

    // 2. Negative controls: indoor chop fails closed, Zone 15 fails closed (403), Study 3D chess works,
    //    and non-echo gibberish query has 0% echo + behind-wall Alcove silence!
    let indoor_chop = post_valley_both(r#"{"action":"chop","resident_id":0}"#);
    assert!(!indoor_chop.executed, "indoor chop at Study (3,1) must fail closed");
    assert_eq!(indoor_chop.snapshot.valley_tree_felled_bits, 0);

    let (st_z15_c, _) = http_call(
        srv_cpu.local_addr(),
        "POST",
        "/api/library/read",
        Some(r#"{"volume_id":1500,"page":0}"#),
    );
    let (st_z15_g, _) = http_call(
        srv_gpu.local_addr(),
        "POST",
        "/api/library/read",
        Some(r#"{"volume_id":1500,"page":0}"#),
    );
    assert_eq!(st_z15_c, 403, "Zone 15 must fail closed on CPU NorthlightLiving");
    assert_eq!(st_z15_g, 403, "Zone 15 must fail closed on GPU NorthlightLiving");

    let (st_ch, raw_ch) = http_call(
        srv_gpu.local_addr(),
        "POST",
        "/api/chess",
        Some(r#"{"action":"move","from":"e2","to":"e4"}"#),
    );
    assert_eq!(st_ch, 200);
    let ch: ChessActionResponse = serde_json::from_str(&raw_ch).unwrap();
    assert!(ch.executed);
    assert_eq!(ch.state.pieces_closed_total, 32);
    assert_eq!(ch.state.pieces_conservation_drift, 0);
    // Keep CPU server tick-aligned on chess too.
    let (st_ch_c, _) = http_call(
        srv_cpu.local_addr(),
        "POST",
        "/api/chess",
        Some(r#"{"action":"move","from":"e2","to":"e4"}"#),
    );
    assert_eq!(st_ch_c, 200);

    let obj0 = gallery_object_center_mm(0);
    let q_gib = serde_json::json!({
        "text": "?what is zxqv blorf snarkle",
        "point_target_mm": obj0
    })
    .to_string();
    let (st_tc, raw_tc) = http_call(srv_cpu.local_addr(), "POST", "/api/talk", Some(&q_gib));
    let (st_tg, raw_tg) = http_call(srv_gpu.local_addr(), "POST", "/api/talk", Some(&q_gib));
    assert_eq!(st_tc, 200);
    assert_eq!(st_tg, 200);
    let tc: TalkResponse = serde_json::from_str(&raw_tc).unwrap();
    let tg: TalkResponse = serde_json::from_str(&raw_tg).unwrap();
    assert_eq!(
        tg.resident_outcomes[0].response_transcript,
        tc.resident_outcomes[0].response_transcript
    );
    assert!(!tg.resident_outcomes[0].response_transcript.is_empty());
    let low0 = tg.resident_outcomes[0]
        .response_transcript
        .to_ascii_lowercase();
    assert!(!low0.contains("zxqv") && !low0.contains("blorf") && !low0.contains("snarkle"));
    assert_eq!(
        tg.resident_outcomes[2].response_transcript, "",
        "Alcove (2) behind stone partition must stay strictly silent on NorthlightLiving"
    );

    // 3. Walk resident 0 outside Northlight +Z glass wall to Site 1 (3,3) and chop live tree!
    let w1 = post_valley_both(r#"{"action":"walk","resident_id":0,"target_x":3,"target_z":3}"#);
    assert!(w1.executed);
    assert_eq!(w1.steps_taken, 2);
    assert_eq!(w1.site_id, Some(1));

    let chop1 = post_valley_both(r#"{"action":"chop","resident_id":0,"site_id":1}"#);
    assert!(chop1.executed);
    assert_ne!(chop1.snapshot.valley_tree_felled_bits & (1 << 1), 0);

    // 4. Cold-kiln negative control at Site 5 (3,4) MUST fail closed!
    let cold_kiln = post_valley_both(
        r#"{"action":"kiln","resident_id":0,"site_id":5,"auto_stoke":false}"#,
    );
    assert!(!cold_kiln.executed, "cold kiln pyrolysis must fail closed");
    assert_eq!(cold_kiln.snapshot.coke[5], 0);

    // 5. Full outdoor crafting & subterranean ChunkPager causal chain at Site 5:
    //    mine 4 ore (NorthlightLiving + ChunkPager::mine_voxel!) -> chop 4 trees ->
    //    open-air kindle (1 wood burned) -> sealed kiln (7 charcoal) ->
    //    smelt 2x (8 iron) -> carburize (1 steel alloy) -> fire_clay (1 ceramic)!
    let mined = post_valley_both(r#"{"action":"mine","resident_id":0,"site_id":5,"count":4}"#);
    assert!(mined.executed);
    assert_eq!(mined.snapshot.mine_depth[5], 4);
    assert_eq!(mined.snapshot.chunk_pager.total_mined_voxels, 4);
    assert_eq!(mined.snapshot.chunk_pager.mass_conservation_drift, 0);
    assert!(mined.mined_mineral.is_some());

    let chop5 = post_valley_both(r#"{"action":"chop","resident_id":0,"site_id":5,"count":4}"#);
    assert!(chop5.executed);
    assert_ne!(chop5.snapshot.valley_tree_felled_bits & (1 << 5), 0);

    let kindled = post_valley_both(
        r#"{"action":"kindle","resident_id":0,"site_id":5,"auto_stoke":true}"#,
    );
    assert!(kindled.executed);
    assert_eq!(kindled.snapshot.sites[5].gas, 1);

    let kilned = post_valley_both(
        r#"{"action":"kiln","resident_id":0,"site_id":5,"auto_stoke":true,"count":7}"#,
    );
    assert!(kilned.executed);
    assert_eq!(kilned.snapshot.coke[5], 7);

    let smelted = post_valley_both(
        r#"{"action":"smelt","resident_id":0,"site_id":5,"auto_stoke":true,"count":2}"#,
    );
    assert!(smelted.executed);
    assert_eq!(smelted.snapshot.iron[5], 8);

    let steel = post_valley_both(
        r#"{"action":"carburize","resident_id":0,"site_id":5,"auto_stoke":true}"#,
    );
    assert!(steel.executed);
    assert_eq!(steel.snapshot.steel_alloy[5], 1);

    let cer = post_valley_both(
        r#"{"action":"fire_clay","resident_id":0,"site_id":5,"auto_stoke":true}"#,
    );
    assert!(cer.executed);
    assert_eq!(cer.snapshot.ceramic[5], 1);

    // 6. Resident 1 (terrace) builds stone weir at River Site 1 (3,3) (3x) ->
    //    physically raises upstream river depth vs twin no-weir control!
    let weir_res = post_valley_both(
        r#"{"action":"build_weir","resident_id":1,"site_id":1,"count":3}"#,
    );
    assert!(weir_res.executed);
    assert_eq!(weir_res.snapshot.weir_height[1], 3);
    // Step 8 full hydrology ticks on weir world, then match exact tick count on twin no-weir control:
    for step in 0..8 {
        let tz = if step % 2 == 0 { 5 } else { 4 };
        let req = serde_json::json!({"action":"walk","resident_id":0,"target_x":3,"target_z":tz}).to_string();
        let _ = post_valley_both(&req);
    }
    let (st_f, raw_f) = http_call(srv_gpu.local_addr(), "GET", "/api/valley", None);
    assert_eq!(st_f, 200);
    let snap_weir: NorthlightLiveSnapshotDto = serde_json::from_str(&raw_f).unwrap();
    let mut ctrl_step = 0usize;
    loop {
        let (st_nw, raw_nw) = http_call(srv_no_weir.local_addr(), "GET", "/api/valley", None);
        assert_eq!(st_nw, 200);
        let cur: NorthlightLiveSnapshotDto = serde_json::from_str(&raw_nw).unwrap();
        if cur.tick >= snap_weir.tick {
            break;
        }
        let tz_c = if ctrl_step % 2 == 0 { 2 } else { 1 };
        let req_c = serde_json::json!({"action":"walk","resident_id":0,"target_x":3,"target_z":tz_c}).to_string();
        let (st_c, _) = http_call(srv_no_weir.local_addr(), "POST", "/api/valley", Some(&req_c));
        assert_eq!(st_c, 200);
        ctrl_step += 1;
    }

    let (st_nw, raw_nw) = http_call(srv_no_weir.local_addr(), "GET", "/api/valley", None);
    assert_eq!(st_nw, 200);
    let snap_no_weir: NorthlightLiveSnapshotDto = serde_json::from_str(&raw_nw).unwrap();
    assert_eq!(snap_weir.tick, snap_no_weir.tick, "weir and no-weir control must be tick-matched");
    assert_eq!(snap_no_weir.weir_height[1], 0);
    assert!(
        snap_weir.upstream_river_depth > snap_no_weir.upstream_river_depth,
        "built stone weir MUST raise upstream river depth ({}) above tick-matched no-weir control ({})",
        snap_weir.upstream_river_depth,
        snap_no_weir.upstream_river_depth
    );

    eprintln!(
        "[M17 NORTHLIGHT LIVING E2E PASS] gpu_attached={gpu_attached} | laws=10/10 | felled_bits={:#06x} | mine_depth={} (ChunkPager mined={}, mineral={:?}, drift=0) | coke={} iron={} steel={} ceramic={} | upstream_river_weir={} vs no_weir={} | alcove_silent=true",
        snap_weir.valley_tree_felled_bits,
        snap_weir.mine_depth[5],
        snap_weir.chunk_pager.total_mined_voxels,
        snap_weir.chunk_pager.last_mined_mineral,
        snap_weir.coke[5],
        snap_weir.iron[5],
        snap_weir.steel_alloy[5],
        snap_weir.ceramic[5],
        snap_weir.upstream_river_depth,
        snap_no_weir.upstream_river_depth,
    );

    srv_cpu.shutdown();
    srv_gpu.shutdown();
    srv_no_weir.shutdown();
}
