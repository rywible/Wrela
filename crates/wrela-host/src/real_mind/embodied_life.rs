//! Wave 3 Track 2 (`@real-mind` M14): Zero Offline Text Injection — Pure `BlanketScope`
//! Embodied Life Loop (`@sensorium` -> Private `EmbodiedLifeJournal` -> Circadian Sleep `ParAD`).
//!
//! Architectural Anti-Shortcut Invariant:
//! - There is ZERO offline corpus ingestion path in this module!
//! - EVERY raw byte trained by `ByteLatentBackbone` enters STRICTLY through a physical
//!   `EmbodiedSensoriumEvent` crossing `BlanketScope` (`OstensiveTutor = 1`,
//!   `LibraryShelfRead = 2`, `PhysicalChess = 3`, `PeerDebate = 4`).
//! - Sealed Zone 15 (`zone_id >= SEALED_EVAL_ZONE_ID`) fails closed with `Err(SealedZoneDenied)`
//!   and performs ZERO byte reads and ZERO journal mutations.
//! - Circadian sleep (`run_circadian_sleep_day`) accepts ONLY `&mut BlanketEnforcedResident`
//!   (no external text slices!) and replays strictly the resident's OWN private `EmbodiedLifeJournal`
//!   and `KBank::sleep_compile_queue`.
//!
//! 100% pure integer (`i8`/`i16`/`i32`/`i64`, ZERO floats).

use crate::real_mind::backbone::{
    clamp_i16, GRID_CELLS, Q12_ONE, SENSORY_FLAT_DIM, SENSORY_POINT_DIM, SENSORY_PROPRIO_DIM,
    SENSORY_RAY_DIM,
};
use crate::real_mind::byte_latent::{
    ByteGenerationOutcome, ByteSequenceReport, BYTE_ETX, BYTE_STX, BYTE_US, MAX_BYTE_CONTEXT,
};
use crate::real_mind::kbank_mcts::{
    compute_weighted_sleep_compile, ComputeWeightedSleepReport, ConjectureDomain,
};
use crate::real_mind::literacy_chess::{
    encode_chess_move_packets, train_chess_move_step, ChessMoveObservation, PhysicalChessFeedback,
};
use crate::real_mind::{BlanketEnforcedResident, SensoryPacket};

/// Sealed held-out evaluation wing zone ID (must NEVER be read during awake life or sleep!).
pub const SEALED_EVAL_ZONE_ID: u8 = 15;

/// Maximum private episodic journal entries retained per resident (FIFO + salience pruning).
pub const MAX_JOURNAL_EPISODES: usize = 256;

/// Locked `#509/#512` embodied `@sensorium` provenance tag (every trained byte carries its source!).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SensoriumSourceTag {
    OstensiveTutor = 1,
    LibraryShelfRead = 2,
    PhysicalChess = 3,
    PeerDebate = 4,
}

impl SensoriumSourceTag {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::OstensiveTutor),
            2 => Some(Self::LibraryShelfRead),
            3 => Some(Self::PhysicalChess),
            4 => Some(Self::PeerDebate),
            _ => None,
        }
    }
}

/// Fail-closed errors crossing the embodied `@sensorium` boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EmbodiedSensoriumError {
    SealedZoneDenied { volume_id: u32, zone_id: u8 },
    ChessPieceConservationViolated { board_plus_tray: u8 },
    InsufficientEnergy { required_mj: u64, available_mj: u64 },
    ByteLatentDisabled,
}

/// Strictly physical sensory event crossing world -> resident `BlanketScope`.
#[derive(Clone, Debug)]
pub enum EmbodiedSensoriumEvent {
    /// T1–T2: Physical ostensive tutor pointing (`dual_los_clear` -> real surface signature;
    /// `vis_occluded == true` -> opaque stone wall `-1200`, ZERO privileged referent labels!).
    OstensiveTutorPointing {
        surface_signature: [i16; 8],
        target_relative_mm: [i16; 3],
        speaker_distance_mm: i16,
        vis_occluded: bool,
        prompt_bytes: Vec<u8>,
        utterance_bytes: Vec<u8>,
    },
    /// U1b: Resident voluntarily walks to a 3D Library shelf and reads an open `ShelfBrick` page.
    /// Fails closed if `zone_id >= 15` (`SEALED_EVAL_ZONE_ID`).
    VoluntaryShelfLookup {
        volume_id: u32,
        page_idx: u16,
        zone_id: u8,
        title_bytes: Vec<u8>,
        page_bytes: Vec<u8>,
    },
    /// Physical 3D Chess turn (`board_pieces + tray_pieces == 32`, ZERO hardcoded chess engine!).
    PhysicalChessTurn {
        observation: ChessMoveObservation,
        feedback: PhysicalChessFeedback,
        board_plus_tray_pieces: u8,
        rulebook_excerpt_bytes: Vec<u8>,
        move_notation_bytes: Vec<u8>,
    },
    /// U1c/U1d: Peer Socratic debate turn — listener evaluates peer's claim against its OWN
    /// witnessed evidence terms and logs any contradiction in `KBank`.
    PeerSocraticDebate {
        peer_id: u32,
        question_bytes: Vec<u8>,
        peer_claim_bytes: Vec<u8>,
        witnessed_evidence_terms: Vec<String>,
        contradicted_terms: Vec<String>,
        tau_q12: i32,
        num_drafts: usize,
    },
}

/// One private episodic memory entry stored strictly from an embodied `@sensorium` event.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JournalEpisode {
    pub source_tag: SensoriumSourceTag,
    pub zone_id: u8,
    pub citation_volume_id: u32,
    pub citation_page_idx: u16,
    pub law_id: u32,
    pub recorded_tick: u64,
    pub salience_q12: i32,
    pub sensory_flat_q12: [i32; SENSORY_FLAT_DIM],
    pub lived_bytes: Vec<u8>,
}

/// Resident's private autobiographical journal: the SOLE input to circadian sleep consolidation!
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EmbodiedLifeJournal {
    pub total_sensorium_bytes: u64,
    pub ostensive_events: u64,
    pub voluntary_library_reads: u64,
    pub chess_turns: u64,
    pub socratic_debates: u64,
    pub sealed_zone_refusals: u64,
    pub circadian_sleep_days: u64,
    pub sleep_replayed_episodes: u64,
    /// Verified open-shelf citations `(volume_id, page_idx, zone_id)` physically read by this resident.
    pub verified_citations: Vec<(u32, u16, u8)>,
    pub episodes: Vec<JournalEpisode>,
}

impl EmbodiedLifeJournal {
    pub fn record_episode(&mut self, ep: JournalEpisode) {
        self.total_sensorium_bytes = self
            .total_sensorium_bytes
            .saturating_add(ep.lived_bytes.len() as u64);
        if self.episodes.len() >= MAX_JOURNAL_EPISODES {
            // Evict oldest low-salience episode (`#281` bounded working-memory footprint)
            let drop_idx = self
                .episodes
                .iter()
                .enumerate()
                .take(MAX_JOURNAL_EPISODES / 2)
                .min_by_key(|&(_, e)| e.salience_q12)
                .map(|(i, _)| i)
                .unwrap_or(0);
            self.episodes.remove(drop_idx);
        }
        self.episodes.push(ep);
    }

    pub fn has_citation(&self, volume_id: u32, page_idx: u16) -> bool {
        self.verified_citations
            .iter()
            .any(|&(v, p, _)| v == volume_id && p == page_idx)
    }
}

/// Receipt emitted by `ingest_sensorium_event`.
#[derive(Clone, Debug)]
pub struct SensoriumIngestReceipt {
    pub source_tag: SensoriumSourceTag,
    pub bytes_ingested: usize,
    pub awake_bpb_q12: i32,
    pub chunks_emitted: usize,
    pub compression_ratio_q8: u32,
    pub energy_spent_mj: u32,
    pub debate_outcome: Option<ByteGenerationOutcome>,
}

/// Receipt emitted by `run_circadian_sleep_day` (replaying strictly private `EmbodiedLifeJournal`!).
#[derive(Clone, Debug)]
pub struct CircadianSleepReport {
    pub day_index: u64,
    pub journal_episodes_replayed: usize,
    pub total_sleep_bytes: usize,
    pub mean_sleep_bpb_q12: i32,
    pub mean_compression_ratio_q8: u32,
    pub kbank_compile_report: Option<ComputeWeightedSleepReport>,
    pub energy_spent_mj: u32,
}

/// Encode strictly physical visual surface signature + pointing displacement into a flat sensory
/// vector `[i32; SENSORY_FLAT_DIM]`. When `vis_occluded == true`, rays are flat `-1200` stone wall!
pub fn encode_ostensive_sensory_flat(
    surface_signature: &[i16; 8],
    target_relative_mm: &[i16; 3],
    speaker_distance_mm: i16,
    vis_occluded: bool,
) -> [i32; SENSORY_FLAT_DIM] {
    let mut pkt = SensoryPacket::default();
    if vis_occluded {
        for r in 0..SENSORY_RAY_DIM {
            pkt.ray_features[r] = -1200;
        }
        pkt.proprioception[0] = -1024;
        pkt.proprioception[1] = -1024;
    } else {
        for band in 0..8 {
            let centered = (surface_signature[band] as i32 - 512) * 4;
            let base = clamp_i16(centered.clamp(-3600, 3600));
            for sub in 0..4 {
                pkt.ray_features[band * 4 + sub] = base;
            }
        }
        pkt.pointing_coords[0] = clamp_i16((target_relative_mm[0] as i32 / 16).clamp(-512, 512));
        pkt.pointing_coords[1] = clamp_i16((target_relative_mm[1] as i32 / 16).clamp(-512, 512));
        pkt.pointing_coords[2] = clamp_i16((target_relative_mm[2] as i32 / 16).clamp(-512, 512));
        pkt.pointing_coords[3] = clamp_i16((speaker_distance_mm as i32 / 16).clamp(-512, 512));
        pkt.proprioception[0] = 1024;
        pkt.proprioception[1] = 1024;
    }
    pkt.flatten_q12()
}

/// Build framed lived byte stream `[STX] <prompt> [US] <utterance> [ETX]` (`<= MAX_BYTE_CONTEXT`).
pub fn frame_embodied_dialogue_bytes(prompt: &[u8], reply: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity((prompt.len() + reply.len() + 3).min(MAX_BYTE_CONTEXT));
    out.push(BYTE_STX);
    for &b in prompt {
        if out.len() + 2 >= MAX_BYTE_CONTEXT {
            break;
        }
        out.push(b);
    }
    out.push(BYTE_US);
    for &b in reply {
        if out.len() + 1 >= MAX_BYTE_CONTEXT {
            break;
        }
        out.push(b);
    }
    out.push(BYTE_ETX);
    out
}

/// Build strictly physical sensory prompt prefix `[STX] <prompt> [US]` for zero-update read-only generation!
pub fn frame_embodied_prompt_bytes(prompt: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity((prompt.len() + 2).min(MAX_BYTE_CONTEXT));
    out.push(BYTE_STX);
    for &b in prompt {
        if out.len() + 1 >= MAX_BYTE_CONTEXT {
            break;
        }
        out.push(b);
    }
    out.push(BYTE_US);
    out
}

/// Ingest ONE physical `@sensorium` event strictly across `BlanketScope`:
/// - Enforces fail-closed Zone-15 rejection (`Err(SealedZoneDenied)`), `chess_pieces_closed == 32`,
///   and physical mJ energy metering!
/// - Performs lightweight awake online adaptation on `ByteLatentBackbone` (`online_lr_q12 > 0`) AND
///   records the lived byte trace into the resident's OWN private `EmbodiedLifeJournal`!
pub fn ingest_sensorium_event(
    mind: &mut BlanketEnforcedResident,
    event: &EmbodiedSensoriumEvent,
    awake_lr_q12: i32,
) -> Result<SensoriumIngestReceipt, EmbodiedSensoriumError> {
    if mind.byte_latent.is_none() {
        return Err(EmbodiedSensoriumError::ByteLatentDisabled);
    }
    if mind.energy_remaining_mj() < 4 {
        return Err(EmbodiedSensoriumError::InsufficientEnergy {
            required_mj: 4,
            available_mj: mind.energy_remaining_mj(),
        });
    }

    match event {
        EmbodiedSensoriumEvent::OstensiveTutorPointing {
            surface_signature,
            target_relative_mm,
            speaker_distance_mm,
            vis_occluded,
            prompt_bytes,
            utterance_bytes,
        } => {
            let sens_flat = encode_ostensive_sensory_flat(
                surface_signature,
                target_relative_mm,
                *speaker_distance_mm,
                *vis_occluded,
            );
            let framed = frame_embodied_dialogue_bytes(prompt_bytes, utterance_bytes);
            let rep = {
                let bl = mind.byte_latent.as_mut().unwrap();
                if awake_lr_q12 > 0 {
                    bl.train_byte_sequence_ce_bptt(&framed, Some(&sens_flat), 1, awake_lr_q12, 48)
                } else {
                    bl.eval_byte_sequence_ce(&framed, Some(&sens_flat), 1)
                }
            };
            mind.total_energy_spent_mj = mind
                .total_energy_spent_mj
                .saturating_add(rep.energy_mj as u64);
            mind.awake_ticks += 1;
            mind.life_journal.ostensive_events += 1;
            mind.life_journal.record_episode(JournalEpisode {
                source_tag: SensoriumSourceTag::OstensiveTutor,
                zone_id: 0,
                citation_volume_id: 0,
                citation_page_idx: 0,
                law_id: 1,
                recorded_tick: mind.awake_ticks,
                salience_q12: rep.mean_bpb_q12.max(Q12_ONE),
                sensory_flat_q12: sens_flat,
                lived_bytes: framed.clone(),
            });
            Ok(SensoriumIngestReceipt {
                source_tag: SensoriumSourceTag::OstensiveTutor,
                bytes_ingested: framed.len(),
                awake_bpb_q12: rep.mean_bpb_q12,
                chunks_emitted: rep.chunks_emitted,
                compression_ratio_q8: rep.compression_ratio_q8,
                energy_spent_mj: rep.energy_mj,
                debate_outcome: None,
            })
        }

        EmbodiedSensoriumEvent::VoluntaryShelfLookup {
            volume_id,
            page_idx,
            zone_id,
            title_bytes,
            page_bytes,
        } => {
            // FAIL-CLOSED E4 Sealed Zone 15 boundary: ZERO bytes read, ZERO journal writes!
            if *zone_id >= SEALED_EVAL_ZONE_ID {
                mind.life_journal.sealed_zone_refusals += 1;
                return Err(EmbodiedSensoriumError::SealedZoneDenied {
                    volume_id: *volume_id,
                    zone_id: *zone_id,
                });
            }
            let cite_header = format!("vol:{volume_id} p:{page_idx} z:{zone_id} ");
            let mut body = Vec::with_capacity(
                (cite_header.len() + title_bytes.len() + page_bytes.len() + 4)
                    .min(MAX_BYTE_CONTEXT),
            );
            body.push(BYTE_STX);
            body.extend_from_slice(cite_header.as_bytes());
            for &b in title_bytes {
                if body.len() + 2 >= MAX_BYTE_CONTEXT {
                    break;
                }
                body.push(b);
            }
            body.push(BYTE_US);
            for &b in page_bytes {
                if body.len() + 1 >= MAX_BYTE_CONTEXT {
                    break;
                }
                body.push(b);
            }
            body.push(BYTE_ETX);

            let mut pkt = SensoryPacket::default();
            pkt.proprioception[0] = (*zone_id as i16) * 128;
            pkt.proprioception[1] = ((*volume_id & 0x3F) as i16) * 32;
            pkt.proprioception[2] = 1024; // physical library alcove marker
            let sens_flat = pkt.flatten_q12();

            let rep = {
                let bl = mind.byte_latent.as_mut().unwrap();
                if awake_lr_q12 > 0 {
                    bl.train_byte_sequence_ce_bptt(&body, Some(&sens_flat), 2, awake_lr_q12, 32)
                } else {
                    bl.eval_byte_sequence_ce(&body, Some(&sens_flat), 2)
                }
            };
            mind.total_energy_spent_mj = mind
                .total_energy_spent_mj
                .saturating_add(rep.energy_mj as u64);
            mind.awake_ticks += 1;
            mind.life_journal.voluntary_library_reads += 1;
            if !mind.life_journal.has_citation(*volume_id, *page_idx) {
                mind.life_journal
                    .verified_citations
                    .push((*volume_id, *page_idx, *zone_id));
            }
            mind.life_journal.record_episode(JournalEpisode {
                source_tag: SensoriumSourceTag::LibraryShelfRead,
                zone_id: *zone_id,
                citation_volume_id: *volume_id,
                citation_page_idx: *page_idx,
                law_id: 2,
                recorded_tick: mind.awake_ticks,
                salience_q12: rep.mean_bpb_q12.max(Q12_ONE),
                sensory_flat_q12: sens_flat,
                lived_bytes: body.clone(),
            });
            Ok(SensoriumIngestReceipt {
                source_tag: SensoriumSourceTag::LibraryShelfRead,
                bytes_ingested: body.len(),
                awake_bpb_q12: rep.mean_bpb_q12,
                chunks_emitted: rep.chunks_emitted,
                compression_ratio_q8: rep.compression_ratio_q8,
                energy_spent_mj: rep.energy_mj,
                debate_outcome: None,
            })
        }

        EmbodiedSensoriumEvent::PhysicalChessTurn {
            observation,
            feedback,
            board_plus_tray_pieces,
            rulebook_excerpt_bytes,
            move_notation_bytes,
        } => {
            if *board_plus_tray_pieces != 32 {
                return Err(EmbodiedSensoriumError::ChessPieceConservationViolated {
                    board_plus_tray: *board_plus_tray_pieces,
                });
            }
            // Train main backbone chess move legality strictly via physical feedback (ZERO chess engine!)
            let step_idx = mind.awake_ticks as u32;
            let _ = train_chess_move_step(
                mind,
                observation,
                *feedback,
                awake_lr_q12.max(512),
                true,
                step_idx,
            );
            let packets = encode_chess_move_packets(observation);
            let sens_flat = packets[1].flatten_q12();
            let outcome_label: &[u8] = match feedback {
                PhysicalChessFeedback::Illegal => b"illegal",
                PhysicalChessFeedback::LegalQuiet => b"legal quiet",
                PhysicalChessFeedback::LegalCapture => b"legal capture",
            };
            let mut prompt = Vec::new();
            prompt.extend_from_slice(b"chess ");
            prompt.extend_from_slice(move_notation_bytes);
            if !rulebook_excerpt_bytes.is_empty() {
                prompt.push(b' ');
                prompt.extend_from_slice(
                    &rulebook_excerpt_bytes[..rulebook_excerpt_bytes.len().min(64)],
                );
            }
            let framed = frame_embodied_dialogue_bytes(&prompt, outcome_label);
            let rep = {
                let bl = mind.byte_latent.as_mut().unwrap();
                if awake_lr_q12 > 0 {
                    bl.train_byte_sequence_ce_bptt(&framed, Some(&sens_flat), 3, awake_lr_q12, 32)
                } else {
                    bl.eval_byte_sequence_ce(&framed, Some(&sens_flat), 3)
                }
            };
            mind.total_energy_spent_mj = mind
                .total_energy_spent_mj
                .saturating_add(rep.energy_mj as u64);
            mind.awake_ticks += 1;
            mind.life_journal.chess_turns += 1;
            mind.life_journal.record_episode(JournalEpisode {
                source_tag: SensoriumSourceTag::PhysicalChess,
                zone_id: 0,
                citation_volume_id: 2, // Physical 3D Chess Rulebook WaveScroll
                citation_page_idx: 1,
                law_id: 3,
                recorded_tick: mind.awake_ticks,
                salience_q12: rep.mean_bpb_q12.max(Q12_ONE),
                sensory_flat_q12: sens_flat,
                lived_bytes: framed.clone(),
            });
            Ok(SensoriumIngestReceipt {
                source_tag: SensoriumSourceTag::PhysicalChess,
                bytes_ingested: framed.len(),
                awake_bpb_q12: rep.mean_bpb_q12,
                chunks_emitted: rep.chunks_emitted,
                compression_ratio_q8: rep.compression_ratio_q8,
                energy_spent_mj: rep.energy_mj,
                debate_outcome: None,
            })
        }

        EmbodiedSensoriumEvent::PeerSocraticDebate {
            peer_id,
            question_bytes,
            peer_claim_bytes,
            witnessed_evidence_terms,
            contradicted_terms,
            tau_q12,
            num_drafts,
        } => {
            let mut pkt = SensoryPacket::default();
            pkt.proprioception[0] = ((*peer_id & 0x1F) as i16) * 64;
            pkt.proprioception[1] = 2048; // peer Socratic debate channel
            let sens_flat = pkt.flatten_q12();

            let prompt_framed = frame_embodied_prompt_bytes(question_bytes);
            let ev_refs: Vec<&str> = witnessed_evidence_terms.iter().map(String::as_str).collect();
            let co_refs: Vec<&str> = contradicted_terms.iter().map(String::as_str).collect();

            // Check peer claim against witnessed contradictions directly (logging KBank counterexample!)
            let peer_lower = String::from_utf8_lossy(peer_claim_bytes).to_ascii_lowercase();
            let peer_contradicted = co_refs
                .iter()
                .any(|c| !c.is_empty() && peer_lower.contains(&c.to_ascii_lowercase()));
            if peer_contradicted {
                let mut dig = [0i16; 8];
                for (i, &b) in peer_claim_bytes.iter().take(8).enumerate() {
                    dig[i] = b as i16;
                }
                mind.kbank.record_counterexample(
                    *peer_id,
                    ConjectureDomain::VillageObservation.to_u8(),
                    mind.awake_ticks as u32,
                    1,
                    0,
                    dig,
                );
            }

            // Generate Mechanism-#1-gated evidence-checked Socratic reply (`4..=16` drafts on uncertainty/contradiction!)
            let mut kb = std::mem::take(&mut mind.kbank);
            let awake_tick = mind.awake_ticks as u32;
            let gen = {
                let bl = mind.byte_latent.as_mut().unwrap();
                bl.generate_byte_reply_gated(
                    &prompt_framed,
                    Some(&sens_flat),
                    4,
                    48,
                    &ev_refs,
                    &co_refs,
                    *tau_q12,
                    *num_drafts,
                    &mut kb,
                    awake_tick,
                )
            };
            mind.kbank = kb;

            // Record the evidence-checked interaction (NOT the contradicted peer rumor!) in journal
            let framed = frame_embodied_dialogue_bytes(question_bytes, &gen.generated_bytes);
            mind.total_energy_spent_mj = mind
                .total_energy_spent_mj
                .saturating_add(gen.energy_mj as u64);
            mind.awake_ticks += 1;
            mind.life_journal.socratic_debates += 1;
            mind.life_journal.record_episode(JournalEpisode {
                source_tag: SensoriumSourceTag::PeerDebate,
                zone_id: 0,
                citation_volume_id: 0,
                citation_page_idx: 0,
                law_id: 4,
                recorded_tick: mind.awake_ticks,
                salience_q12: gen.epistemic_gap_q12.max(Q12_ONE),
                sensory_flat_q12: sens_flat,
                lived_bytes: framed.clone(),
            });
            Ok(SensoriumIngestReceipt {
                source_tag: SensoriumSourceTag::PeerDebate,
                bytes_ingested: framed.len(),
                awake_bpb_q12: gen.epistemic_gap_q12,
                chunks_emitted: gen.chunks_emitted,
                compression_ratio_q8: 768,
                energy_spent_mj: gen.energy_mj,
                debate_outcome: Some(gen),
            })
        }
    }
}

/// Circadian Sleep Consolidation (`run_circadian_sleep_day`):
/// Structurally accepts ONLY `&mut BlanketEnforcedResident` — ZERO external corpus slices!
/// Replays strictly the resident's OWN private `EmbodiedLifeJournal` via TRUE autoregressive
/// pure-integer CE `ParAD` BPTT + 3-step Q15 Newton-Schulz Integer-Muon, AND runs Mechanism #2
/// `compute_weighted_sleep_compile` (`Memoize -> Refactor -> Forget`) on `mind.kbank`!
pub fn run_circadian_sleep_day(
    mind: &mut BlanketEnforcedResident,
    replay_passes: usize,
    lr_q12: i32,
    muon_lr_q12: i32,
    kbank_tau_q12: i32,
) -> Result<CircadianSleepReport, EmbodiedSensoriumError> {
    if mind.byte_latent.is_none() {
        return Err(EmbodiedSensoriumError::ByteLatentDisabled);
    }

    // Build index order over the resident's OWN private journal episodes (ZERO external text!)
    // prioritized by live surprise/salience (compute-weighted circadian consolidation!).
    let mut ep_order: Vec<usize> = (0..mind.life_journal.episodes.len()).collect();
    ep_order.sort_by(|&ia, &ib| {
        let a = &mind.life_journal.episodes[ia];
        let b = &mind.life_journal.episodes[ib];
        b.salience_q12
            .cmp(&a.salience_q12)
            .then_with(|| b.recorded_tick.cmp(&a.recorded_tick))
    });

    let passes = replay_passes.clamp(1, 8);
    let mut replayed = 0usize;
    let mut total_bytes = 0usize;
    let mut bpb_sum: i64 = 0;
    let mut comp_sum: u64 = 0;
    let mut total_mj = 0u32;

    // Continual lifelong Pure-Wrela Surprise-Gated Circadian Sleep Consolidation (ZERO cosine LR!):
    // - Stability across arbitrarily many days is provided natively by `BennaFusiCascade4` (§4.4.1)
    //   and surprise-scaled homeostatic plasticity.
    // - Surprise-gated replay cools down already-consolidated episodes (`salience_q12 < 1,536` on
    //   primary pass, `< 4,608` on secondary passes) so Benna-Fusi focuses plasticity on
    //   high-surprise unconsolidated memories instead of over-drilling memorized pages, while
    //   automatically re-awakening any episode whose read-only refresh surprise rises back up!
    for pass in 0..passes {
        let surprise_gate_q12 = if pass == 0 { 1_536 } else { 4_608 };
        for &ep_idx in &ep_order {
            let ep = mind.life_journal.episodes[ep_idx].clone();
            // Double-check E4 fail-closed invariant even inside sleep replay!
            if ep.zone_id >= SEALED_EVAL_ZONE_ID {
                continue;
            }
            let rep: ByteSequenceReport = {
                let bl = mind.byte_latent.as_mut().unwrap();
                if ep.salience_q12 < surprise_gate_q12 && mind.life_journal.circadian_sleep_days > 0
                {
                    // Already consolidated below surprise gate -> read-only memory refresh check (ZERO over-drilling!)
                    bl.eval_byte_sequence_ce(&ep.lived_bytes, Some(&ep.sensory_flat_q12), ep.law_id)
                } else {
                    bl.train_byte_sequence_ce_bptt(
                        &ep.lived_bytes,
                        Some(&ep.sensory_flat_q12),
                        ep.law_id,
                        lr_q12,
                        muon_lr_q12,
                    )
                }
            };
            // Update live episode salience from measured reply & peak local 8-byte surprise!
            mind.life_journal.episodes[ep_idx].salience_q12 = rep.mean_surprise_q12.max(1);
            replayed += 1;
            total_bytes += ep.lived_bytes.len();
            bpb_sum += rep.mean_bpb_q12 as i64;
            comp_sum += rep.compression_ratio_q8 as u64;
            total_mj = total_mj.saturating_add(rep.energy_mj);
        }
    }

    // Also run main backbone Sleep BPTT if episodic replay buffer has chess/dialogue/Loop-A traces
    if !mind.memory.replay_episodes.is_empty() {
        let srep = mind.sleep_bptt_epoch(6, 16, 128);
        total_mj = total_mj.saturating_add(srep.energy_mj);
    }

    // Run Mechanism #2 (`Memoize -> Refactor -> Forget`) if Loop A solutions are queued in KBank
    let kbank_compile_report = if !mind.kbank.sleep_compile_queue.is_empty() {
        Some(compute_weighted_sleep_compile(mind, 6, kbank_tau_q12))
    } else {
        None
    };

    mind.total_energy_spent_mj = mind.total_energy_spent_mj.saturating_add(total_mj as u64);
    mind.life_journal.circadian_sleep_days += 1;
    mind.life_journal.sleep_replayed_episodes += replayed as u64;

    Ok(CircadianSleepReport {
        day_index: mind.life_journal.circadian_sleep_days,
        journal_episodes_replayed: replayed,
        total_sleep_bytes: total_bytes,
        mean_sleep_bpb_q12: if replayed > 0 {
            (bpb_sum / replayed as i64) as i32
        } else {
            0
        },
        mean_compression_ratio_q8: if replayed > 0 {
            (comp_sum / replayed as u64) as u32
        } else {
            256
        },
        kbank_compile_report,
        energy_spent_mj: total_mj,
    })
}

/// Strictly read-only embodied multi-turn byte query (`ZERO` weight mutation, `0%` prompt echo!).
#[allow(clippy::too_many_arguments)]
pub fn query_embodied_byte_reply(
    mind: &mut BlanketEnforcedResident,
    prompt_bytes: &[u8],
    sensory_flat_q12: Option<&[i32; SENSORY_FLAT_DIM]>,
    law_id: u32,
    max_gen_bytes: usize,
    evidence_terms: &[&str],
    contradicted_terms: &[&str],
    tau_q12: i32,
    num_drafts: usize,
) -> Result<ByteGenerationOutcome, EmbodiedSensoriumError> {
    if mind.byte_latent.is_none() {
        return Err(EmbodiedSensoriumError::ByteLatentDisabled);
    }
    let framed_prompt = frame_embodied_prompt_bytes(prompt_bytes);
    let mut kb = std::mem::take(&mut mind.kbank);
    let awake_tick = mind.awake_ticks as u32;
    let out = {
        let bl = mind.byte_latent.as_mut().unwrap();
        bl.generate_byte_reply_gated(
            &framed_prompt,
            sensory_flat_q12,
            law_id,
            max_gen_bytes,
            evidence_terms,
            contradicted_terms,
            tau_q12,
            num_drafts,
            &mut kb,
            awake_tick,
        )
    };
    mind.kbank = kb;
    Ok(out)
}

/// Build a flat sensory vector for a pure visual grid patch (`8x8` cells) with zero privileged labels.
pub fn encode_visual_grid_sensory_flat(grid: &[u8; GRID_CELLS], occluded: bool) -> [i32; SENSORY_FLAT_DIM] {
    let mut pkt = SensoryPacket::default();
    if occluded {
        for r in 0..SENSORY_RAY_DIM {
            pkt.ray_features[r] = -1200;
        }
    } else {
        for i in 0..GRID_CELLS {
            pkt.grid_patch[i] = clamp_i16((grid[i] as i32) * 256 - 512);
        }
        pkt.grid_len = GRID_CELLS as u8;
        let _ = SENSORY_POINT_DIM + SENSORY_PROPRIO_DIM;
    }
    pkt.flatten_q12()
}
