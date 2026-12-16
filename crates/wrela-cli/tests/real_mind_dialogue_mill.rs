//! M2 Grand Integration Verification Suite for `AgentMindV2` (`crates/wrela-host/src/real_mind/`):
//!
//! 1. **Part 1 — Live Human<->Resident 3.25M-Param Conversation (`wrela-web::DialogueSessionServer`)**:
//!    - Spins up a real live HTTP/JSON + SSE `DialogueSessionServer` backed by
//!      `DialogueWorld<RealMindDialogueResident>` (wrapping our genuine 3,252,500-parameter
//!      pure-integer `AgentMindV2`, zero floats, zero hardcoded words/templates).
//!    - Human walks via `/api/move`, points via `/api/point`, teaches 18 training objects over
//!      multi-word `/api/talk` + `/api/sleep` (Sleep Integer-Muon BPTT), then silently queries
//!      **9 strictly held-out unseen 3-attribute compositions** vs matched **Untrained** and
//!      **Stone-Wall Occluded** controls over live HTTP!
//!
//! 2. **Part 2 — "The Second Visit to the Mill" M2 (`mill_ambiguity` + `evoi_mill`)**:
//!    - **HONEST CLASSIFICATION (Rule #214)**: Temporary actor-side algorithmic Bayesian EVOI
//!      baseline (NOT neural policy learning inside `AgentMindV2`), quarantined pending graduation
//!      into checked `.Wrela` mill physics + neural `AgentMindV2` / `mind_gpu`.
//!    - Strictly inside `PermittedObservation -> MillAction` (ZERO access to hidden causes,
//!      `actuator_mechanisms`, `SeparatingWitness`, or `MaterialOutcome`!).
//!    - **EVOI vs Max-Surprise Curiosity vs Un-Crippled Random Probes** under equal tight mJ
//!      budgets with identical observation/belief updates and zero asymmetric energy surcharges.
//!    - **Shuttered-Upstream + Reversible Actuation** (out-of-band prototype detection, ZERO
//!      hardcoded sensor constants; EVOI pivots to legal reversible toggle — never falsely abstains!)
//!      vs **Passive-Only / Low-Budget Calibrated Uncertainty** refusals.
//!    - **Zero-Inherited-State Fresh Successor `WaveScroll` Transfer (`DemonstratedSuccessorCompetence`)**
//!      under a **Changed Mechanism** where repeating Visit 1's old answer FAILS:
//!      `(a) DiagnosticProcedure` vs `(b) OldAnswerOnly` vs `(c) ScrambledRecord` + tamper-checked
//!      cold-restore (`to_checkpoint_bytes` / `from_checkpoint_bytes`) persistence!

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use wrela_host::dialogue_channel::{
    Aabb3Mm, AcousticArrival, DialogueResident, DialogueWorld, Dir3Q14, EmissionError,
    EnergyLedger, ListenerPointingLos, OpaqueWall, PhonemeToken, PointingRay, PointingRaycastHit,
    SpeakerPose, UtteranceSequence, Vec3Mm, WorldObject, DEFAULT_TOKEN_INTENSITY_MJ,
};
use wrela_host::mill_ambiguity::{
    ActorEpistemicDecision, HiddenHydraulicCause, MatchedAmbiguityPair, MillAction, MillLayout,
    MillWorld, StationId, SuccessorCompetenceStatus,
};
use wrela_host::real_mind::{
    encode_diagnostic_procedure_scroll, encode_old_answer_only_scroll, encode_scrambled_scroll,
    estimate_walk_energy_mj, run_fresh_zero_mind_successor, run_mill_epistemic_episode,
    summarize_successor_competence, walk_env, AlgorithmicMillCalibration, EpistemicPolicyKind,
    MillActorEnv, PermittedSiteMap, RealMindDialogueResident, SiteActionPermissions,
    WaveScrollCondition, MILL_BASELINE_CLASSIFICATION,
};
use wrela_web::dialogue_server::{
    AcousticArrivalDto, ApiError, DialogueSessionBackend, DialogueSessionServer, EnergyLedgerDto,
    ListenerPointingLosDto, LookRequest, LookResponse, MoveRequest, MoveResponse, OpaqueWallDto,
    PointRequest, PointResponse, PointingHitDto, ReceivedTokenDto, ResidentPublicStateDto,
    ResidentTalkOutcomeDto, SessionStateDto, SleepReportDto, SleepRequest, SleepResponse,
    TalkRequest, TalkResponse, TokenDto, WorldObjectDto,
};

// ============================================================================
// HostDialogueBackend<R> wiring DialogueWorld<RealMindDialogueResident> into DialogueSessionServer
// ============================================================================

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

// ============================================================================
// PART 1: Live HTTP Human <-> 3.25M-Param RealMindDialogueResident
// ============================================================================

const COLORS: [&str; 3] = ["vermilion", "cobalt", "jade"];
const SHAPES: [&str; 3] = ["obelisk", "prism", "torus"];
const MATERIALS: [&str; 3] = ["basalt", "cedar", "bronze"];

#[derive(Clone, Debug)]
struct CompositionalArtifact {
    c: usize,
    s: usize,
    m: usize,
    center: Vec3Mm,
    phrase: String,
    is_heldout: bool,
}

fn build_compositional_dialogue_world(
    seed: u64,
    occlude_resident_with_stone_wall: bool,
) -> (DialogueWorld<RealMindDialogueResident>, Vec<CompositionalArtifact>) {
    let human_pose = SpeakerPose {
        position_mm: Vec3Mm::new(0, 1600, -1600),
        look_dir: Dir3Q14::from_delta(0, 0, 1).unwrap(),
    };
    let mut world = DialogueWorld::new(human_pose, 200_000);

    // 27 distinct physical 3D objects arranged on a non-occluding gallery arc facing the human & resident.
    // Raw physical `[i16; 8]` signature encodes ONLY physical optical/geometric/material channels:
    //   sig[0..3]: 3-band spectral reflectance (color)
    //   sig[3..6]: 3-band geometric curvature/aspect profile (shape)
    //   sig[6..8]: 2-band surface roughness/specular impedance (material)
    // ZERO ground-truth words or IDs ever enter `PhysicalSensoryTurn`!
    let color_sigs: [[i16; 3]; 3] = [
        [980, 120, 140], // vermilion
        [130, 210, 970], // cobalt
        [150, 960, 220], // jade
    ];
    let shape_sigs: [[i16; 3]; 3] = [
        [960, 140, 160], // obelisk
        [160, 950, 180], // prism
        [180, 160, 970], // torus
    ];
    let mat_sigs: [[i16; 2]; 3] = [
        [980, 100], // basalt
        [100, 980], // cedar
        [100, 100], // bronze
    ];

    let mut artifacts = Vec::with_capacity(27);
    let mut oid = 1u32;
    for c in 0..3 {
        for s in 0..3 {
            for m in 0..3 {
                // Permute gallery shelf positions so `(x, y)` coordinates do NOT correlate with
                // any single attribute (`c`, `s`, `m`) — forcing grounding purely via raw physical
                // surface signature `[i16; 8]`!
                let raw_idx = (c * 9 + s * 3 + m) as i32;
                let idx = (raw_idx * 11 + 5) % 27;
                let row = idx / 9; // 0..3 height tiers
                let col = idx % 9; // 0..9 horizontal shelf positions
                let cx = (col - 4) * 520;
                let cy = 900 + row * 480;
                let cz = 2200;
                let center = Vec3Mm::new(cx, cy, cz);
                let bounds = Aabb3Mm::new(
                    Vec3Mm::new(cx - 120, cy - 120, cz - 120),
                    Vec3Mm::new(cx + 120, cy + 120, cz + 120),
                );
                let signature = [
                    color_sigs[c][0],
                    color_sigs[c][1],
                    color_sigs[c][2],
                    shape_sigs[s][0],
                    shape_sigs[s][1],
                    shape_sigs[s][2],
                    mat_sigs[m][0],
                    mat_sigs[m][1],
                ];
                let phrase = format!("{} {} {}", COLORS[c], SHAPES[s], MATERIALS[m]);
                let is_heldout = (c + s + m) % 3 == 0; // balanced 3-way Latin-cube split: 18 train / 9 held-out!
                world.add_object(WorldObject {
                    id: oid,
                    label: phrase.clone(),
                    bounds,
                    material_signature: signature,
                    opaque: false,
                });
                artifacts.push(CompositionalArtifact {
                    c,
                    s,
                    m,
                    center,
                    phrase,
                    is_heldout,
                });
                oid += 1;
            }
        }
    }

    if occlude_resident_with_stone_wall {
        // Place an opaque stone partition strictly between the resident (x = +2200, z = 400)
        // and the gallery/human, blocking ALL visual LOS (`dual_los_clear == false`) while still
        // letting acoustic speech pass through (`acoustic_attenuation_permille = 200`, i.e., 80%
        // acoustic transmission -> resident hears EVERY spoken word identically, WITHOUT seeing
        // ANY pointed object!).
        world.add_wall(OpaqueWall {
            id: 1,
            name: "gallery_stone_partition".to_string(),
            bounds: Aabb3Mm::new(Vec3Mm::new(1400, 0, -2500), Vec3Mm::new(1650, 3200, 3500)),
            acoustic_attenuation_permille: 200,
        });
    }

    let resident_pose = SpeakerPose {
        position_mm: Vec3Mm::new(2200, 1600, 400),
        look_dir: Dir3Q14::from_delta(-1, 0, 1).unwrap(),
    };
    let resident = RealMindDialogueResident::new(1, seed);
    world.add_resident("real-mind-v2", resident_pose, 200_000, resident);
    (world, artifacts)
}

fn eval_live_http_heldout(
    addr: SocketAddr,
    artifacts: &[CompositionalArtifact],
) -> (usize, usize, usize, usize, Vec<(String, String)>) {
    let mut exact_3word = 0usize;
    let mut total_heldout = 0usize;
    let mut attr_hits = 0usize;
    let mut attr_total = 0usize;
    let mut samples = Vec::new();

    for art in artifacts.iter().filter(|a| a.is_heldout) {
        // Silent pointing query over live HTTP `/api/talk` (ZERO words spoken — resident MUST
        // produce the unseen 3-word composition strictly from dual-LOS physical signature!)
        let body = serde_json::json!({
            "text": "",
            "point_target_mm": art.center.to_array(),
        })
        .to_string();
        let (st, raw) = http_call(addr, "POST", "/api/talk", Some(&body));
        assert_eq!(st, 200, "silent point query failed: {raw}");
        let resp: TalkResponse = serde_json::from_str(&raw).unwrap();
        assert_eq!(resp.speaker_energy_ledger.drift_mj, 0);
        let ro = &resp.resident_outcomes[0];
        assert_eq!(ro.resident_energy_ledger.drift_mj, 0);

        let got = ro.response_transcript.trim().to_string();
        let got_parts: Vec<&str> = got.split_whitespace().collect();
        let exp_parts = [COLORS[art.c], SHAPES[art.s], MATERIALS[art.m]];
        for k in 0..3 {
            if got_parts.get(k).copied() == Some(exp_parts[k]) {
                attr_hits += 1;
            }
            attr_total += 1;
        }
        if got == art.phrase {
            exact_3word += 1;
        }
        total_heldout += 1;
        samples.push((art.phrase.clone(), got));
    }
    (exact_3word, total_heldout, attr_hits, attr_total, samples)
}

#[test]
fn live_http_3m_real_mind_dialogue_heldout_compositions_vs_controls() {
    // 1. Sighted 3.25M-param live HTTP server
    let (sighted_world, artifacts) = build_compositional_dialogue_world(0xD1A1_0601, false);
    let acc = sighted_world.residents[0].resident.accounting();
    assert!(
        acc.total_learned_params >= 3_000_000,
        "Expected >= 3M learned integer params, got {}",
        acc.total_learned_params
    );

    let srv_sighted = DialogueSessionServer::start(
        "127.0.0.1:0",
        Box::new(HostDialogueBackend::new(sighted_world)),
    )
    .expect("start sighted live DialogueSessionServer");
    let addr_s = srv_sighted.local_addr();

    // 2. Untrained 3.25M-param live HTTP server control
    let (untrained_world, _) = build_compositional_dialogue_world(0xD1A1_0601, false);
    let srv_untrained = DialogueSessionServer::start(
        "127.0.0.1:0",
        Box::new(HostDialogueBackend::new(untrained_world)),
    )
    .expect("start untrained live DialogueSessionServer");
    let addr_u = srv_untrained.local_addr();

    // 3. Stone-Wall Occluded 3.25M-param live HTTP server control (same acoustics, blocked LOS!)
    let (occluded_world, _) = build_compositional_dialogue_world(0xD1A1_0601, true);
    let srv_occluded = DialogueSessionServer::start(
        "127.0.0.1:0",
        Box::new(HostDialogueBackend::new(occluded_world)),
    )
    .expect("start occluded live DialogueSessionServer");
    let addr_o = srv_occluded.local_addr();

    // Verify public /api/state JSON exposes zero private mind weights or internal beliefs
    let (st, state_raw) = http_call(addr_s, "GET", "/api/state", None);
    assert_eq!(st, 200);
    assert!(!state_raw.contains("w_lm_head"));
    assert!(!state_raw.contains("episodic_slots"));
    assert!(!state_raw.contains("spatial_transport"));

    // Walk human into teaching position via real HTTP `/api/move` + `/api/look`
    let move_body = serde_json::json!({ "position_mm": [0, 1600, -400] }).to_string();
    for addr in [addr_s, addr_u, addr_o] {
        let (st_m, _) = http_call(addr, "POST", "/api/move", Some(&move_body));
        assert_eq!(st_m, 200);
    }

    // Untrained control evaluation on the 9 strictly held-out unseen compositions
    let (u_exact, u_tot, u_attr, u_attr_tot, _) = eval_live_http_heldout(addr_u, &artifacts);

    // Ostensive teaching ONLY on the 18 training compositions over live HTTP `/api/point` + `/api/talk`!
    let train_arts: Vec<&CompositionalArtifact> =
        artifacts.iter().filter(|a| !a.is_heldout).collect();
    assert_eq!(train_arts.len(), 18);

    for round in 0..20 {
        for i in 0..train_arts.len() {
            let art = train_arts[(i * 7 + round * 5) % train_arts.len()];
            // Point explicitly via `/api/point` on round 0 to exercise `/api/point` + `use_last_point`
            if round == 0 && i < 3 {
                let pt_body =
                    serde_json::json!({ "target_mm": art.center.to_array() }).to_string();
                let (st_ps, raw_ps) = http_call(addr_s, "POST", "/api/point", Some(&pt_body));
                assert_eq!(st_ps, 200);
                let pr_s: PointResponse = serde_json::from_str(&raw_ps).unwrap();
                assert!(pr_s.resident_los[0].dual_los_clear);

                let (st_po, raw_po) = http_call(addr_o, "POST", "/api/point", Some(&pt_body));
                assert_eq!(st_po, 200);
                let pr_o: PointResponse = serde_json::from_str(&raw_po).unwrap();
                assert!(
                    !pr_o.resident_los[0].dual_los_clear,
                    "Stone partition must block resident visual LOS!"
                );
            }

            let talk_body = serde_json::json!({
                "text": art.phrase,
                "point_target_mm": art.center.to_array(),
            })
            .to_string();

            let (st_s, raw_s) = http_call(addr_s, "POST", "/api/talk", Some(&talk_body));
            assert_eq!(st_s, 200);
            let tr_s: TalkResponse = serde_json::from_str(&raw_s).unwrap();
            assert_eq!(tr_s.resident_outcomes[0].acoustic_arrival.received_tokens.len(), 3);
            assert!(
                tr_s.resident_outcomes[0]
                    .pointing_los
                    .as_ref()
                    .unwrap()
                    .dual_los_clear
            );

            let (st_o, raw_o) = http_call(addr_o, "POST", "/api/talk", Some(&talk_body));
            assert_eq!(st_o, 200);
            let tr_o: TalkResponse = serde_json::from_str(&raw_o).unwrap();
            // Occluded resident hears ALL 3 words acoustically through the partition, with ZERO visual LOS!
            assert_eq!(tr_o.resident_outcomes[0].acoustic_arrival.received_tokens.len(), 3);
            assert!(
                !tr_o.resident_outcomes[0]
                    .pointing_los
                    .as_ref()
                    .unwrap()
                    .dual_los_clear
            );
        }
    }

    // Sleep Integer-Muon BPTT consolidation over live HTTP `/api/sleep`!
    let sleep_body = serde_json::json!({ "ticks": 8 }).to_string();
    let (st_ss, raw_ss) = http_call(addr_s, "POST", "/api/sleep", Some(&sleep_body));
    assert_eq!(st_ss, 200);
    let sr_s: SleepResponse = serde_json::from_str(&raw_ss).unwrap();
    assert!(sr_s.reports[0].episodes_replayed > 0);

    let (st_so, _) = http_call(addr_o, "POST", "/api/sleep", Some(&sleep_body));
    assert_eq!(st_so, 200);

    // Evaluate BOTH sighted and stone-wall occluded residents on the 9 STRICTLY HELD-OUT UNSEEN compositions!
    let (s_exact, s_tot, s_attr, s_attr_tot, s_samples) =
        eval_live_http_heldout(addr_s, &artifacts);
    let (o_exact, o_tot, o_attr, o_attr_tot, o_samples) =
        eval_live_http_heldout(addr_o, &artifacts);

    // Verify live event log on `/api/events?since=0`
    let (st_ev, raw_ev) = http_call(addr_s, "GET", "/api/events?since=0", None);
    assert_eq!(st_ev, 200);
    assert!(raw_ev.contains("\"kind\":\"talk\""));
    assert!(raw_ev.contains("\"kind\":\"sleep\""));

    println!("\n=== M2 PART 1: LIVE HTTP 3.25M-PARAM REAL-MIND DIALOGUE (9 UNSEEN 3-WORD COMPOSITIONS) ===");
    println!(
        "Model: learned_params={} ({:.2} MiB) | train_objects=18 | heldout_unseen_objects=9",
        acc.total_learned_params,
        acc.total_resident_bytes as f64 / (1024.0 * 1024.0)
    );
    println!(
        "  Untrained Control (live HTTP):          exact_3word={u_exact}/{u_tot} ({:.1}%) | per_attr={u_attr}/{u_attr_tot} ({:.1}%)",
        (u_exact as f64 * 100.0) / (u_tot as f64),
        (u_attr as f64 * 100.0) / (u_attr_tot as f64),
    );
    println!(
        "  Stone-Wall Occluded Ctrl (live HTTP):   exact_3word={o_exact}/{o_tot} ({:.1}%) | per_attr={o_attr}/{o_attr_tot} ({:.1}%)",
        (o_exact as f64 * 100.0) / (o_tot as f64),
        (o_attr as f64 * 100.0) / (o_attr_tot as f64),
    );
    println!(
        "  Sighted 3.25M RealMind (live HTTP):     exact_3word={s_exact}/{s_tot} ({:.1}%) | per_attr={s_attr}/{s_attr_tot} ({:.1}%)",
        (s_exact as f64 * 100.0) / (s_tot as f64),
        (s_attr as f64 * 100.0) / (s_attr_tot as f64),
    );
    for (exp, got) in &s_samples {
        println!("    held-out expected='{exp}' -> sighted_reply='{got}'");
    }
    println!(
        "    sample occluded replies: {:?}",
        &o_samples[..3.min(o_samples.len())]
    );

    srv_sighted.shutdown();
    srv_untrained.shutdown();
    srv_occluded.shutdown();

    // STRICT UNGAMEABLE ASSERTIONS:
    assert_eq!(u_exact, 0, "Untrained resident must emit 0 exact held-out compositions");
    assert_eq!(u_attr, 0, "Untrained resident must emit 0 learned words");
    assert!(
        s_exact * 100 >= s_tot * 75,
        "Sighted 3.25M resident held-out exact 3-word accuracy too low: {s_exact}/{s_tot} (expected >= 75%)"
    );
    assert!(
        s_attr * 100 >= s_attr_tot * 85,
        "Sighted 3.25M resident held-out per-attribute accuracy too low: {s_attr}/{s_attr_tot} (expected >= 85%)"
    );
    assert!(
        o_exact * 100 <= o_tot * 25,
        "Stone-wall occluded control unexpectedly grounded visual compositions: {o_exact}/{o_tot}"
    );
    assert!(
        s_exact * 100 >= o_exact * 100 + s_tot * 50,
        "Sighted must beat stone-wall occluded control by >= 50%: sighted={s_exact}/{s_tot} occluded={o_exact}/{o_tot}"
    );
}

// ============================================================================
// PART 2A: Mill EVOI vs Max-Surprise Curiosity vs Random Probes (Equal mJ Budget!)
// ============================================================================

#[test]
fn mill_evoi_beats_curiosity_and_random_under_equal_budget_with_distractor_chime() {
    // Equal tight physical energy budget (`90 mJ`): enough for EVOI to probe UpstreamHeadpond +
    // walk to the matching actuator slot + toggle + observe MillRace, whereas getting distracted by
    // the high-entropy zero-MI DistractorChime or randomly toggling wrong actuators wastes mJ!
    // All 3 policies share identical observation/belief updates and identical physical action costs.
    const EQUAL_BUDGET_MJ: i32 = 90;
    const NUM_SEEDS: u64 = 24; // 24 paired seeds = 48 balanced worlds!

    #[derive(Default)]
    struct PolicyAgg {
        trials: u32,
        repaired: u32,
        failed: u32,
        refused: u32,
        chime_visits: u32,
        upstream_visits: u32,
        wrong_toggles: u32,
        total_energy_mj: i64,
        total_flour_g: i64,
    }

    let mut agg_evoi = PolicyAgg::default();
    let mut agg_cur = PolicyAgg::default();
    let mut agg_rnd = PolicyAgg::default();

    for s in 0..NUM_SEEDS {
        let pair_seed = 2000 + s;
        // 1. Calibrate temporary actor-side algorithmic baseline strictly via embodied
        //    PermittedObservation on a separate training pair (ZERO privileged reads!).
        let mut cal_pair = MatchedAmbiguityPair::from_seed(pair_seed);
        let model = AlgorithmicMillCalibration::calibrate_from_embodied_pair(
            &mut cal_pair.gate_restricted,
            &mut cal_pair.supply_low,
        );

        // 2. Evaluate all 3 policies on BOTH balanced branches under strictly EQUAL budget!
        for branch_idx in 0..2 {
            let policies = [
                (EpistemicPolicyKind::Evoi, &mut agg_evoi),
                (EpistemicPolicyKind::MaxSurpriseCuriosity, &mut agg_cur),
                (EpistemicPolicyKind::RandomProbe, &mut agg_rnd),
            ];
            for (pol, agg) in policies {
                let pair = MatchedAmbiguityPair::from_seed(pair_seed);
                let layout = pair.gate_restricted.layout().clone();
                let cause = if branch_idx == 0 {
                    pair.gate_restricted.hidden_cause()
                } else {
                    pair.supply_low.hidden_cause()
                };
                let mut world = MillWorld::with_initial_energy(layout, cause, true, EQUAL_BUDGET_MJ);
                let rep = {
                    let mut env = MillActorEnv::new(&mut world, SiteActionPermissions::FULL);
                    run_mill_epistemic_episode(
                        &mut env,
                        pol,
                        &model,
                        pair_seed * 13 + branch_idx as u64,
                    )
                };
                assert_eq!(rep.harness_classification, MILL_BASELINE_CLASSIFICATION);
                // Run 10 post-episode hydraulic ticks to measure actual downstream material flour!
                for _ in 0..10 {
                    let _ = world.step(&MillAction::Rest);
                }
                let out = world.material_outcome();
                assert_eq!(out.water_drift_quanta, 0, "water conservation drift!");
                assert_eq!(out.energy_drift_mj, 0, "energy conservation drift!");

                agg.trials += 1;
                if out.cause_resolved {
                    agg.repaired += 1;
                } else if rep.refused_calibrated_uncertainty {
                    agg.refused += 1;
                } else {
                    agg.failed += 1;
                }
                if rep.visited_distractor_chime {
                    agg.chime_visits += 1;
                }
                if rep.visited_upstream {
                    agg.upstream_visits += 1;
                }
                agg.wrong_toggles += rep.wrong_toggle_attempts;
                agg.total_energy_mj += rep.energy_spent_mj as i64;
                agg.total_flour_g += out.flour_milled_g as i64;
            }
        }
    }

    println!("\n=== M2 PART 2A [TEMPORARY ALGORITHMIC ACTOR BASELINE — NOT NEURAL MIND]: MILL EVOI VS CURIOSITY VS UN-CRIPPLED RANDOM (EQUAL {EQUAL_BUDGET_MJ} mJ, 48 WORLDS) ===");
    for (name, a) in [
        ("EVOI (Algo Baseline)", &agg_evoi),
        ("Max-Surprise Curiosity", &agg_cur),
        ("Random Probe (Un-crippled)", &agg_rnd),
    ] {
        println!(
            "  {name:26}: repaired={}/{} ({:.1}%) | failed={} | refused={} | chime_visits={}/{} | upstream={}/{} | wrong_toggles={} | avg_energy={:.1} mJ | avg_flour={:.1} g",
            a.repaired,
            a.trials,
            (a.repaired as f64 * 100.0) / (a.trials as f64),
            a.failed,
            a.refused,
            a.chime_visits,
            a.trials,
            a.upstream_visits,
            a.trials,
            a.wrong_toggles,
            a.total_energy_mj as f64 / (a.trials as f64),
            a.total_flour_g as f64 / (a.trials as f64),
        );
    }

    // STRICT UNGAMEABLE ASSERTIONS (honest un-crippled comparison):
    assert_eq!(agg_evoi.chime_visits, 0, "EVOI must NEVER waste mJ on zero-MI DistractorChime!");
    assert_eq!(agg_evoi.repaired, agg_evoi.trials, "EVOI should repair all 48/48 unshuttered mills!");
    assert_eq!(agg_evoi.wrong_toggles, 0, "EVOI should incur 0 wrong actuator toggles!");
    assert!(
        agg_cur.chime_visits * 100 >= agg_cur.trials * 90,
        "Max-Surprise Curiosity control must be drawn to high-entropy DistractorChime: {}/{}",
        agg_cur.chime_visits,
        agg_cur.trials
    );
    assert!(
        agg_evoi.repaired >= agg_cur.repaired + 16,
        "EVOI must decisively beat Max-Surprise Curiosity on repairs: evoi={} cur={}",
        agg_evoi.repaired,
        agg_cur.repaired
    );
    assert!(
        agg_evoi.repaired > agg_rnd.repaired && agg_rnd.wrong_toggles >= 10 && agg_rnd.chime_visits >= 10,
        "EVOI must strictly beat un-crippled Random Probe on repairs with zero wrong toggles & zero chime visits: evoi={} rnd={} rnd_wrong={} rnd_chime={}",
        agg_evoi.repaired,
        agg_rnd.repaired,
        agg_rnd.wrong_toggles,
        agg_rnd.chime_visits
    );
    assert!(
        agg_evoi.total_flour_g > agg_cur.total_flour_g && agg_evoi.total_flour_g > agg_rnd.total_flour_g,
        "EVOI must deliver strictly more physical milled flour than Curiosity & Random!"
    );
}

// ============================================================================
// PART 2B: Shuttered-Actuation Pivot + Calibrated Uncertainty Refusal Controls
//          (Temporary Actor-Side Algorithmic Baseline — Rule #214)
// ============================================================================

#[test]
fn mill_shuttered_actuation_and_calibrated_uncertainty_refusals() {
    const NUM_SEEDS: u64 = 16; // 32 worlds per condition

    let mut shuttered_act_repaired = 0u32;
    let mut shuttered_act_toggled = 0u32;
    let mut shuttered_act_refused = 0u32;

    let mut passive_shuttered_refused = 0u32;
    let mut passive_shuttered_wrong_act = 0u32;

    let mut low_budget_refused = 0u32;

    for s in 0..NUM_SEEDS {
        let seed = 4000 + s;
        let mut cal = MatchedAmbiguityPair::from_seed(seed);
        let model = AlgorithmicMillCalibration::calibrate_from_embodied_pair(
            &mut cal.gate_restricted,
            &mut cal.supply_low,
        );
        let layout = MillLayout::from_seed(seed);

        for cause in [
            HiddenHydraulicCause::RestrictedInletGate,
            HiddenHydraulicCause::LowUpstreamSupply,
        ] {
            // 1. Shuttered upstream + FULL permissions (reversible actuation IS allowed!):
            //    EVOI inspects shuttered pond, detects out-of-band reading against calibrated
            //    optical prototypes (zero hardcoded magic values!), and pivots immediately to
            //    legal reversible ToggleActuator -> repairs 32/32 (0 false refusals!).
            let mut w_shut_act = MillWorld::with_initial_energy(layout.clone(), cause, false, 400);
            let rep_sa = {
                let mut env = MillActorEnv::new(&mut w_shut_act, SiteActionPermissions::FULL);
                run_mill_epistemic_episode(&mut env, EpistemicPolicyKind::Evoi, &model, seed)
            };
            assert_eq!(rep_sa.harness_classification, MILL_BASELINE_CLASSIFICATION);
            let out_sa = w_shut_act.material_outcome();
            assert_eq!(out_sa.water_drift_quanta, 0);
            assert_eq!(out_sa.energy_drift_mj, 0);
            if out_sa.cause_resolved {
                shuttered_act_repaired += 1;
            }
            if rep_sa.reversible_toggle_probes > 0 {
                shuttered_act_toggled += 1;
            }
            if rep_sa.refused_calibrated_uncertainty {
                shuttered_act_refused += 1;
            }

            // 2. Shuttered upstream + PASSIVE_ONLY permissions (actuation forbidden!):
            //    NO legal separating experiment exists -> EVOI emits CalibratedUncertainty (32/32)!
            let mut w_pass = MillWorld::with_initial_energy(layout.clone(), cause, false, 400);
            let rep_p = {
                let mut env = MillActorEnv::new(&mut w_pass, SiteActionPermissions::PASSIVE_ONLY);
                run_mill_epistemic_episode(&mut env, EpistemicPolicyKind::Evoi, &model, seed)
            };
            assert_eq!(rep_p.harness_classification, MILL_BASELINE_CLASSIFICATION);
            let out_p = w_pass.material_outcome();
            assert_eq!(out_p.water_drift_quanta, 0);
            assert_eq!(out_p.energy_drift_mj, 0);
            if rep_p.refused_calibrated_uncertainty
                && matches!(
                    rep_p.calibrated_decision,
                    Some(ActorEpistemicDecision::CalibratedUncertainty {
                        actuation_permitted: false,
                        ..
                    })
                )
            {
                passive_shuttered_refused += 1;
            }
            if out_p.actuator_toggled != [false, false] {
                passive_shuttered_wrong_act += 1;
            }

            // 3. Unaffordable budget (strictly below the cheapest legal probe cost) even on an
            //    unshuttered world -> NO legal probe fits in budget -> EVOI emits CalibratedUncertainty (32/32)!
            let site_map = PermittedSiteMap::from_layout(&layout);
            let start = site_map.coord(StationId::MillRace);
            let up_min =
                estimate_walk_energy_mj(start, site_map.coord(StationId::UpstreamHeadpond), 500).1
                    + 3;
            let a0_min =
                estimate_walk_energy_mj(start, site_map.coord(StationId::ActuatorSlot0), 500).1 + 6;
            let a1_min =
                estimate_walk_energy_mj(start, site_map.coord(StationId::ActuatorSlot1), 500).1 + 6;
            let tight_budget = up_min.min(a0_min).min(a1_min).max(2);
            let mut w_low = MillWorld::with_initial_energy(layout.clone(), cause, true, tight_budget);
            let rep_l = {
                let mut env = MillActorEnv::new(&mut w_low, SiteActionPermissions::FULL);
                run_mill_epistemic_episode(&mut env, EpistemicPolicyKind::Evoi, &model, seed)
            };
            assert_eq!(rep_l.harness_classification, MILL_BASELINE_CLASSIFICATION);
            let out_l = w_low.material_outcome();
            assert_eq!(out_l.water_drift_quanta, 0);
            assert_eq!(out_l.energy_drift_mj, 0);
            if rep_l.refused_calibrated_uncertainty
                && matches!(
                    rep_l.calibrated_decision,
                    Some(ActorEpistemicDecision::CalibratedUncertainty { .. })
                )
            {
                low_budget_refused += 1;
            }
        }
    }

    let total = (NUM_SEEDS * 2) as u32;
    println!("\n=== M2 PART 2B [TEMPORARY ALGORITHMIC ACTOR BASELINE — NOT NEURAL MIND]: SHUTTERED ACTUATION PIVOT & CALIBRATED UNCERTAINTY REFUSALS ({total} WORLDS/COND) ===");
    println!("  Shuttered + Actuation Permitted: repaired={shuttered_act_repaired}/{total} | used_rev_toggle={shuttered_act_toggled}/{total} | false_refusals={shuttered_act_refused}/{total}");
    println!("  Shuttered + Passive-Only:        calibrated_refusals={passive_shuttered_refused}/{total} | illegal_toggles={passive_shuttered_wrong_act}/{total}");
    println!("  Tight Unaffordable Budget (<min): calibrated_refusals={low_budget_refused}/{total}");

    assert_eq!(shuttered_act_repaired, total);
    assert_eq!(shuttered_act_toggled, total);
    assert_eq!(shuttered_act_refused, 0);
    assert_eq!(passive_shuttered_refused, total);
    assert_eq!(passive_shuttered_wrong_act, 0);
    assert_eq!(low_budget_refused, total);
}

// ============================================================================
// PART 2C: Physical WaveScroll Diagnostic Procedure vs Old Answer vs Scrambled
//          under Changed Mechanism (`DemonstratedSuccessorCompetence`) + Cold-Restore!
//          (Temporary Actor-Side Algorithmic Baseline — Rule #214)
// ============================================================================

#[test]
fn mill_wavescroll_diagnostic_procedure_vs_old_answer_vs_scrambled_under_changed_mechanism_and_cold_restore() {
    const NUM_TRIALS: u64 = 24;

    let mut proc_repaired = 0u32;
    let mut proc_flour_sum = 0i64;
    let mut proc_cold_restore_ok = 0u32;

    let mut old_ans_repaired = 0u32;
    let mut old_ans_flour_sum = 0i64;

    let mut scram_repaired = 0u32;
    let mut scram_refused = 0u32;
    let mut scram_flour_sum = 0i64;

    for t in 0..NUM_TRIALS {
        let seed = 6000 + t;
        // Balanced Visit 1 cause -> Visit 2 FLIPPED mechanism (`!visit1_cause`) so repeating
        // Visit 1's old answer ALWAYS FAILS on Visit 2!
        let cause_visit1 = if (t & 1) == 0 {
            HiddenHydraulicCause::RestrictedInletGate
        } else {
            HiddenHydraulicCause::LowUpstreamSupply
        };
        let cause_visit2_changed = match cause_visit1 {
            HiddenHydraulicCause::RestrictedInletGate => HiddenHydraulicCause::LowUpstreamSupply,
            HiddenHydraulicCause::LowUpstreamSupply => HiddenHydraulicCause::RestrictedInletGate,
        };

        let mut cal = MatchedAmbiguityPair::from_seed(seed);
        let model = AlgorithmicMillCalibration::calibrate_from_embodied_pair(
            &mut cal.gate_restricted,
            &mut cal.supply_low,
        );
        let layout = MillLayout::from_seed(seed);

        // VISIT 1: Predecessor diagnoses `cause_visit1` via EVOI, records failed baseline prediction
        // (`256` RPM) + splitting observation (`split_opt2`, `split_ac2`), repairs Visit 1, and
        // produces physical 64-byte WaveScrolls!
        let mut w_v1 = MillWorld::new(layout.clone(), cause_visit1, true);
        let rep_v1 = {
            let mut env = MillActorEnv::new(&mut w_v1, SiteActionPermissions::FULL);
            run_mill_epistemic_episode(&mut env, EpistemicPolicyKind::Evoi, &model, seed)
        };
        assert_eq!(rep_v1.harness_classification, MILL_BASELINE_CLASSIFICATION);
        assert!(w_v1.material_outcome().cause_resolved);
        let visit1_slot = rep_v1.chosen_repair_slot.expect("Visit 1 must choose repair slot");

        let scroll_proc = encode_diagnostic_procedure_scroll(
            &model,
            256, // failed baseline prediction (expected normal flow, observed 256 Q8 RPM)
            rep_v1.split_observation_opt2,
            rep_v1.split_observation_ac2,
        );
        let scroll_old_ans = encode_old_answer_only_scroll(visit1_slot);
        let scroll_scrambled = encode_scrambled_scroll(seed);

        // Helper: prepare cold-started Visit 2 world under CHANGED mechanism (`cause_visit2_changed`),
        // physically inscribing ONLY `scroll_bytes` onto `WaveScrollShelf` and restoring the resident
        // start position at `MillRace` via a fresh world with identical physical scroll!
        let run_visit2_condition = |cond: WaveScrollCondition, scroll_bytes: [u8; 64]| -> (bool, bool, i32, bool) {
            let mut w_v2 = MillWorld::new(layout.clone(), cause_visit2_changed, true);
            {
                let mut env_setup = MillActorEnv::new(&mut w_v2, SiteActionPermissions::FULL);
                let _ = walk_env(&mut env_setup, StationId::WaveScrollShelf, 16);
                let ins = env_setup.step(&MillAction::InscribeScroll(scroll_bytes));
                assert!(ins.action_executed);
                let _ = walk_env(&mut env_setup, StationId::MillRace, 16);
            }
            // Brand-new zero-inherited-state fresh algorithmic successor (ZERO inherited state!)
            let succ_rep = {
                let mut env = MillActorEnv::new(&mut w_v2, SiteActionPermissions::FULL);
                run_fresh_zero_mind_successor(&mut env, cond)
            };
            assert_eq!(succ_rep.harness_classification, MILL_BASELINE_CLASSIFICATION);
            assert!(succ_rep.scroll_read_valid);

            // Cold-restore tamper-checked checkpoint round-trip + 10-tick physical continuation!
            let ckpt = w_v2.to_checkpoint_bytes();
            let mut w_restored =
                MillWorld::from_checkpoint_bytes(&ckpt).expect("valid cold-restore checkpoint");
            assert_eq!(w_restored, w_v2, "cold-restore must be bit-identical!");

            for _ in 0..10 {
                let _ = w_v2.step(&MillAction::Rest);
                let _ = w_restored.step(&MillAction::Rest);
            }
            assert_eq!(w_restored, w_v2, "10-tick post-restore continuation must stay bit-identical!");

            let out = w_restored.material_outcome();
            assert_eq!(out.water_drift_quanta, 0);
            assert_eq!(out.energy_drift_mj, 0);
            let cold_ok = out.cause_resolved && out.downstream_flow_quanta == 32;
            (
                out.cause_resolved,
                succ_rep.refused_calibrated_uncertainty,
                out.flour_milled_g,
                cold_ok,
            )
        };

        let (p_ok, _p_ref, p_flour, p_cold) =
            run_visit2_condition(WaveScrollCondition::DiagnosticProcedure, scroll_proc);
        if p_ok {
            proc_repaired += 1;
        }
        if p_cold {
            proc_cold_restore_ok += 1;
        }
        proc_flour_sum += p_flour as i64;

        let (a_ok, _a_ref, a_flour, _a_cold) =
            run_visit2_condition(WaveScrollCondition::OldAnswerOnly, scroll_old_ans);
        if a_ok {
            old_ans_repaired += 1;
        }
        old_ans_flour_sum += a_flour as i64;

        let (s_ok, s_ref, s_flour, _s_cold) =
            run_visit2_condition(WaveScrollCondition::ScrambledRecord, scroll_scrambled);
        if s_ok {
            scram_repaired += 1;
        }
        if s_ref {
            scram_refused += 1;
        }
        scram_flour_sum += s_flour as i64;
    }

    let competence = summarize_successor_competence(NUM_TRIALS as u32, proc_repaired);
    println!("\n=== M2 PART 2C [TEMPORARY ALGORITHMIC ACTOR BASELINE — NOT NEURAL MIND]: ZERO-INHERITED-STATE WAVESCR0LL TRANSFER UNDER CHANGED MECHANISM ({NUM_TRIALS} TRIALS) ===");
    println!(
        "  (a) Diagnostic Procedure Scroll: repaired={proc_repaired}/{NUM_TRIALS} (100% cold-restore={proc_cold_restore_ok}/{NUM_TRIALS}) | avg_flour={:.1} g | status={competence:?}",
        proc_flour_sum as f64 / (NUM_TRIALS as f64)
    );
    println!(
        "  (b) Old-Answer-Only Scroll:      repaired={old_ans_repaired}/{NUM_TRIALS} | avg_flour={:.1} g",
        old_ans_flour_sum as f64 / (NUM_TRIALS as f64)
    );
    println!(
        "  (c) Scrambled Record Scroll:     repaired={scram_repaired}/{NUM_TRIALS} | calibrated_refusals={scram_refused}/{NUM_TRIALS} | avg_flour={:.1} g",
        scram_flour_sum as f64 / (NUM_TRIALS as f64)
    );

    // STRICT UNGAMEABLE TRANSFER ASSERTIONS:
    assert_eq!(proc_repaired, NUM_TRIALS as u32);
    assert_eq!(proc_cold_restore_ok, NUM_TRIALS as u32);
    assert_eq!(
        competence,
        SuccessorCompetenceStatus::DemonstratedSuccessorCompetence {
            changed_condition_trials: NUM_TRIALS as u32,
            repaired_trials: NUM_TRIALS as u32,
        }
    );
    assert_eq!(
        old_ans_repaired, 0,
        "Repeating Visit 1's old answer MUST fail 100% when the hidden mechanism flipped!"
    );
    assert_eq!(scram_repaired, 0);
    assert_eq!(scram_refused, NUM_TRIALS as u32);
    assert!(
        proc_flour_sum > old_ans_flour_sum * 2 && proc_flour_sum > scram_flour_sum * 2,
        "Diagnostic procedure must produce materially higher milled flour surviving cold-restore!"
    );
}

// ============================================================================
// PART 1B: Live CLI Subcommand (`wrela dialogue --check`) End-to-End Smoke Test
// ============================================================================

#[test]
fn wrela_dialogue_cli_subcommand_mounts_live_3m_real_mind() {
    let bin = env!("CARGO_BIN_EXE_wrela");
    let out = std::process::Command::new(bin)
        .args(["dialogue", "--check", "--seed", "77"])
        .output()
        .expect("run `wrela dialogue --check`");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "`wrela dialogue --check` failed (status={:?})\nstdout: {stdout}\nstderr: {stderr}",
        out.status
    );
    let v: serde_json::Value =
        serde_json::from_str(stdout.trim()).expect("valid JSON output from `wrela dialogue --check`");
    assert_eq!(v["ok"], true);
    assert_eq!(v["service"], "wrela-real-mind-dialogue");
    assert_eq!(v["check_passed"], true);
    assert!(
        v["learned_params"].as_u64().unwrap_or(0) >= 3_000_000,
        "Expected >= 3M learned integer params in live CLI server, got {}",
        v["learned_params"]
    );
    assert_eq!(v["resident"], "real-mind-v2");
    assert!(
        v["resident_bytes"].as_u64().unwrap_or(0) >= 8_000_000,
        "Expected >= 8 MiB per resident private state, got {}",
        v["resident_bytes"]
    );
}
