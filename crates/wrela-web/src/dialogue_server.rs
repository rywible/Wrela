//! Live two-way Human <-> Resident Talk/Point HTTP/JSON + SSE session server
//! for `wrela-web` (`DialogueSessionServer`).
//!
//! `/api/events` returns a finite SSE batch. Reconnect with the last opaque
//! `id` in Last-Event-ID; numeric `?since=N` is for same-session polling only.
//! On `history-gap`, discard continuity assumptions and refresh public state.
//! Any events following that marker are retained history, not new replies.
//!
//! Boundary hygiene:
//! - Strictly pure JSON + Server-Sent Events (`text/event-stream`); contains
//!   zero embedded browser markup/scripts and keeps all SHA-256 pinned files
//!   under `crates/wrela-web/web/*` byte-identical.
//! - Exposes strictly non-privileged observable state on `/api/state` and
//!   `/api/talk` (acoustic transcript, physical pointing ray/hit, dual-LOS
//!   telemetry, integer mJ energy ledger with `0 mJ` drift, and aggregate sleep
//!   counters — never private mind weights or secret internal beliefs).
//! - Pure TCB HTTP/JSON + SSE transport ONLY: zero Rust physics, zero raycasting,
//!   zero acoustic/mind simulation. All simulation runs strictly inside checked `.Wrela`
//!   cartridges (`NorthlightLiving.Wrela` + `byte_latent_mind.Wrela`) mounted via
//!   `DialogueSessionBackend`.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::hash::{BuildHasher, RandomState};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// Maximum request payload size accepted by the local dialogue server (256 KiB).
const MAX_HTTP_BODY_BYTES: usize = 256 * 1024;
/// Fixed-point unit vector scale (`1.0 == 16_384`).
pub const DIR_Q14_ONE: i32 = 16_384;
/// Maximum tokens per utterance.
pub const MAX_UTTERANCE_TOKENS: usize = 64;

fn is_default<T: Default + PartialEq>(value: &T) -> bool {
    value == &T::default()
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnergyLedgerDto {
    pub initial_total_mj: u64,
    pub available_mj: u64,
    pub thermal_heat_mj: u64,
    pub acoustic_radiated_mj: u64,
    pub total_spent_mj: u64,
    pub drift_mj: i64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenDto {
    pub token_id: u32,
    pub symbol: String,
    pub duration_ms: u16,
    pub pitch_q8: i16,
    pub intensity_mj: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReceivedTokenDto {
    pub token: TokenDto,
    pub received_energy_uj: u64,
    pub snr_q12: u16,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AcousticArrivalDto {
    pub distance_mm: i64,
    pub inv_square_gain_q16: u32,
    pub wall_transmission_permille: u32,
    pub occluded_by_wall: bool,
    pub out_of_range: bool,
    pub received_tokens: Vec<ReceivedTokenDto>,
    pub received_transcript: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PointingHitDto {
    /// `"object"`, `"wall"`, or `"none"`.
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub object_id: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub object_label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wall_id: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hit_point_mm: Option<[i32; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub distance_mm: Option<i64>,
}

impl PointingHitDto {
    pub fn none() -> Self {
        Self {
            kind: "none".to_string(),
            object_id: None,
            object_label: None,
            wall_id: None,
            hit_point_mm: None,
            distance_mm: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ListenerPointingLosDto {
    pub resident_id: u32,
    pub sees_speaker_gesture: bool,
    pub sees_referent: bool,
    pub dual_los_clear: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldObjectDto {
    pub id: u32,
    pub label: String,
    pub min_mm: [i32; 3],
    pub max_mm: [i32; 3],
    pub opaque: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpaqueWallDto {
    pub id: u32,
    pub name: String,
    pub min_mm: [i32; 3],
    pub max_mm: [i32; 3],
    pub acoustic_attenuation_permille: u32,
}

/// Strictly non-privileged observable resident state (zero private weights or secret internals).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidentPublicStateDto {
    pub resident_id: u32,
    pub name: String,
    pub position_mm: [i32; 3],
    pub look_dir_q14: [i32; 3],
    pub energy_ledger: EnergyLedgerDto,
    pub last_utterance_transcript: String,
    pub last_utterance_tokens: Vec<TokenDto>,
    pub last_pointing_dir_q14: Option<[i32; 3]>,
    pub last_heard_token_count: usize,
    pub last_saw_pointing: bool,
    pub sleep_cycles: u64,
    #[serde(default, skip_serializing_if = "is_default")]
    pub episodes_consolidated: usize,
    #[serde(default, skip_serializing_if = "is_default")]
    pub learned_associations_count: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionStateDto {
    pub tick: u64,
    pub human_position_mm: [i32; 3],
    pub human_look_dir_q14: [i32; 3],
    pub human_energy_ledger: EnergyLedgerDto,
    pub objects: Vec<WorldObjectDto>,
    pub walls: Vec<OpaqueWallDto>,
    pub residents: Vec<ResidentPublicStateDto>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoveRequest {
    #[serde(default)]
    pub position_mm: Option<[i32; 3]>,
    #[serde(default)]
    pub delta_mm: Option<[i32; 3]>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoveResponse {
    pub ok: bool,
    pub tick: u64,
    pub position_mm: [i32; 3],
    pub look_dir_q14: [i32; 3],
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LookRequest {
    #[serde(default)]
    pub dir_q14: Option<[i32; 3]>,
    #[serde(default)]
    pub target_mm: Option<[i32; 3]>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LookResponse {
    pub ok: bool,
    pub tick: u64,
    pub position_mm: [i32; 3],
    pub look_dir_q14: [i32; 3],
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PointRequest {
    #[serde(default)]
    pub origin_mm: Option<[i32; 3]>,
    #[serde(default)]
    pub dir_q14: Option<[i32; 3]>,
    #[serde(default)]
    pub target_mm: Option<[i32; 3]>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PointResponse {
    pub ok: bool,
    pub tick: u64,
    pub origin_mm: [i32; 3],
    pub dir_q14: [i32; 3],
    pub hit: PointingHitDto,
    pub resident_los: Vec<ListenerPointingLosDto>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TalkRequest {
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub tokens: Option<Vec<String>>,
    #[serde(default)]
    pub intensity_per_token_mj: Option<u32>,
    #[serde(default)]
    pub point_dir_q14: Option<[i32; 3]>,
    #[serde(default)]
    pub point_target_mm: Option<[i32; 3]>,
    /// When `true` and no explicit point target/dir is given, reuses the last `/api/point` ray.
    #[serde(default)]
    pub use_last_point: Option<bool>,
}

/// Only what the visitor decoded. Absence does not say whether a
/// resident privately drafted or paid for an inaudible response.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisitorReplyDisposition {
    ReplyReceived,
    NoAudibleReply,
}

impl VisitorReplyDisposition {
    pub fn from_decoded_pulses(pulses: usize) -> Self {
        if pulses == 0 { Self::NoAudibleReply } else { Self::ReplyReceived }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidentTalkOutcomeDto {
    pub resident_id: u32,
    pub resident_name: String,
    pub acoustic_arrival: AcousticArrivalDto,
    pub pointing_los: Option<ListenerPointingLosDto>,
    pub response_transcript: String,
    pub response_tokens: Vec<TokenDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reply_disposition: Option<VisitorReplyDisposition>,
    pub response_energy_cost_mj: u64,
    pub response_energy_rejected: bool,
    pub response_pointing_hit: Option<PointingHitDto>,
    pub resident_energy_ledger: EnergyLedgerDto,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TalkResponse {
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub tick: u64,
    pub emitted_transcript: String,
    pub emitted_tokens: Vec<TokenDto>,
    pub speaker_energy_cost_mj: u64,
    pub speaker_energy_ledger: EnergyLedgerDto,
    pub pointing_hit: PointingHitDto,
    pub resident_outcomes: Vec<ResidentTalkOutcomeDto>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SleepRequest {
    #[serde(default)]
    pub resident_id: Option<u32>,
    #[serde(default)]
    pub ticks: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SleepReportDto {
    pub resident_id: u32,
    pub sleep_ticks: u32,
    pub episodes_replayed: usize,
    /// Legacy alias for completed training batches, not counted associations.
    pub associations_consolidated: usize,
    #[serde(default)]
    pub trainer_batches_completed: usize,
    #[serde(default, skip_serializing_if = "is_default")]
    pub prototype_clusters: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SleepResponse {
    pub ok: bool,
    pub tick: u64,
    pub reports: Vec<SleepReportDto>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionEventDto {
    pub seq: u64,
    pub tick: u64,
    pub kind: String,
    pub payload: serde_json::Value,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VillageZoneDto {
    pub id: String,
    pub label: String,
    pub center_mm: [i32; 3],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resident_id: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resident_name: Option<String>,
}

/// Non-privileged summary of one compiled `KBank` concept entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KBankConceptSummaryDto {
    pub id: u32,
    pub label: String,
    pub strength_q12: i32,
    pub reuse_count: u32,
}

/// Strictly non-privileged Wave 3 Byte-Latent cortical telemetry (zero weights or private journal text).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ByteLatentTelemetryDto {
    #[serde(default)]
    pub has_byte_latent: bool,
    #[serde(default)]
    pub byte_params: usize,
    #[serde(default)]
    pub journal_episodes: usize,
    #[serde(default, skip_serializing_if = "is_default")]
    pub library_citations: usize,
    #[serde(default, skip_serializing_if = "is_default")]
    pub chunk_compression_q8: u32,
    #[serde(default, skip_serializing_if = "is_default")]
    pub last_epistemic_gap_q12: i32,
    #[serde(default, skip_serializing_if = "is_default")]
    pub last_drafts_used: usize,
}

/// Local development checkpoint metadata. Digests and paths are not public
/// gameplay observables; never expose this endpoint to untrusted clients.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidentCheckpointSummaryDto {
    pub resident_id: u32,
    pub resident_name: String,
    pub path: String,
    pub loaded_from_disk: bool,
    #[serde(default, skip_serializing_if = "is_default")]
    pub learned_params: usize,
    #[serde(default, skip_serializing_if = "is_default")]
    pub heard_vocab_size: usize,
    pub teaching_turns: usize,
    pub sleep_cycles: u64,
    pub state_hash_hex: String,
    pub kbank_active_concepts: usize,
    pub kbank_unresolved_tensions: usize,
    #[serde(default)]
    pub kbank_concepts: Vec<KBankConceptSummaryDto>,
    pub checkpoint_bytes: usize,
    #[serde(default)]
    pub byte_latent: ByteLatentTelemetryDto,
}

/// Observable physical resident-to-resident acoustic exchange record.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidentExchangeDto {
    pub tick: u64,
    pub speaker_resident_id: u32,
    pub speaker_name: String,
    pub listener_resident_id: u32,
    pub listener_name: String,
    pub emitted_transcript: String,
    pub received_transcript: String,
    pub distance_mm: i64,
    pub wall_transmission_permille: u32,
    pub received_energy_uj: u64,
    pub heard: bool,
    pub listener_reply_transcript: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScrollShelfSummaryDto {
    pub slot_count: u32,
    pub occupied_slots: u32,
    pub last_event: String,
}

/// Local development village overview returned by `GET /api/village`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VillageInfoDto {
    pub ok: bool,
    pub mode: String,
    pub cartridge: String,
    pub tick: u64,
    pub human_zone: String,
    pub zones: Vec<VillageZoneDto>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint_dir: Option<String>,
    pub checkpoints: Vec<ResidentCheckpointSummaryDto>,
    pub recent_exchanges: Vec<ResidentExchangeDto>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scroll_shelf: Option<ScrollShelfSummaryDto>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatterRequest {
    #[serde(default)]
    pub speaker_resident_id: Option<u32>,
    #[serde(default)]
    pub rounds: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatterResponse {
    pub ok: bool,
    pub tick: u64,
    pub rounds_executed: u32,
    pub exchanges: Vec<ResidentExchangeDto>,
    pub residents: Vec<ResidentPublicStateDto>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointRequest {
    #[serde(default)]
    pub dir: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointResponse {
    pub ok: bool,
    pub action: String,
    pub tick: u64,
    pub dir: String,
    pub checkpoints: Vec<ResidentCheckpointSummaryDto>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScrollRequest {
    /// `"list"`, `"read"`, or `"write"`.
    pub action: String,
    #[serde(default)]
    pub slot: Option<u32>,
    #[serde(default)]
    pub payload: Option<Vec<i32>>,
    #[serde(default)]
    pub resident_id: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScrollResponse {
    pub ok: bool,
    pub tick: u64,
    pub action: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub slot: Option<u32>,
    pub payload: Vec<i32>,
    pub shelf: ScrollShelfSummaryDto,
}

/// Strictly non-privileged physical optical/reach view of the 3D chessboard per resident.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChessResidentViewDto {
    pub resident_id: u32,
    pub resident_name: String,
    pub sees_board: bool,
    pub in_reach: bool,
    pub board_digest: i32,
    pub last_move_pack: i32,
    pub tray_count: i32,
}

/// One physical carved chess piece currently resting in the capture tray.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChessCapturedPieceDto {
    pub piece_id: u32,
    pub kind: i32,
    pub symbol: String,
    pub color: String,
}

/// Observable physical 64-square 3D chessboard + capture tray state (`chess_pieces_closed == 32`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChessStateDto {
    pub ok: bool,
    pub tick: u64,
    pub squares: Vec<i32>,
    pub ascii_board: String,
    pub board_digest: i32,
    pub on_board_count: u32,
    pub in_tray_count: u32,
    pub pieces_closed_total: u32,
    pub pieces_conservation_drift: i32,
    pub moves_applied: i32,
    pub last_move_pack: i32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_move_notation: Option<String>,
    pub human_in_reach: bool,
    pub captured_tray: Vec<ChessCapturedPieceDto>,
    pub resident_views: Vec<ChessResidentViewDto>,
    pub human_energy_ledger: EnergyLedgerDto,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChessRequest {
    /// `"state"`, `"move"`, `"turn"`, `"reset"`, or `"place_from_tray"`.
    pub action: String,
    #[serde(default)]
    pub from: Option<String>,
    #[serde(default)]
    pub to: Option<String>,
    #[serde(default)]
    pub piece_id: Option<u32>,
    #[serde(default)]
    pub resident_id: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChessActionResponse {
    pub ok: bool,
    pub executed: bool,
    pub action: String,
    pub actor: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub from_square: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub to_square: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub captured_piece: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resident_mind_energy_mj: Option<u64>,
    pub state: ChessStateDto,
}

/// One volume entry in the 3-stage open-license 3D Library catalog (Zone 15 sealed).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LibraryVolumeDto {
    pub volume_id: u32,
    pub vm_shelf_vol_id: u32,
    pub title: String,
    pub stage: u8,
    pub stage_label: String,
    pub zone: u8,
    pub sealed: bool,
    pub license_spdx: String,
    pub source_collection: String,
    pub page_count: u16,
    pub glyph_word: i32,
    pub content_sha256: String,
}

/// E4 8-token window isolation receipt between open library wings (0..14) and sealed Zone 15.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LibraryE4ReceiptDto {
    pub open_volume_count: usize,
    pub zone15_volume_count: usize,
    pub open_windows_indexed: usize,
    pub zone15_windows_checked: usize,
    pub intersecting_windows: usize,
    pub manifest_sha256: String,
}

/// Non-privileged overview of the mounted 3-stage 3D Library returned by `GET /api/library`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LibraryCatalogDto {
    pub ok: bool,
    pub tick: u64,
    pub rulebook_volume_id: u32,
    pub zone15_sealed: bool,
    pub e4_receipt: LibraryE4ReceiptDto,
    pub stage1_count: usize,
    pub stage2_count: usize,
    pub stage3_count: usize,
    pub sealed_count: usize,
    pub pager_resident_bytes: usize,
    pub pager_slab_reads: u64,
    pub pager_cache_hits: u64,
    pub volumes: Vec<LibraryVolumeDto>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LibraryReadRequest {
    #[serde(default)]
    pub volume_id: u32,
    #[serde(default)]
    pub page: Option<u16>,
    /// When `true`, reads the Physical 3D Chess Rulebook `WaveScroll` (`volume_id = 2`, `lib_op = 2`).
    #[serde(default)]
    pub rulebook: Option<bool>,
    /// Northlight currently accepts only silent reads (false or omitted).
    #[serde(default)]
    pub read_aloud: Option<bool>,
}

/// Public body preview. A nonzero glyph is not proof of optical detection or hearing.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LibraryResidentReadDto {
    pub resident_id: u32,
    pub resident_name: String,
    pub obs_library_glyph: i32,
    pub obs_library_zone: i32,
    pub shelf_visible: bool,
    pub mind_draft_grounded: bool,
    pub mind_socratic_chord: i32,
    pub heard_words: Vec<String>,
    pub response_transcript: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LibraryReadResponse {
    pub ok: bool,
    pub tick: u64,
    pub volume_id: u32,
    pub vm_shelf_vol_id: u32,
    pub title: String,
    pub stage: u8,
    pub zone: u8,
    pub license_spdx: String,
    pub page: u16,
    pub page_count: u16,
    pub glyph_word: i32,
    pub content_sha256: String,
    pub text: String,
    pub tokens_read_aloud: Vec<String>,
    pub resident_reads: Vec<LibraryResidentReadDto>,
    pub human_energy_ledger: EnergyLedgerDto,
}

/// Structured HTTP API errors returned by a [`DialogueSessionBackend`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ApiError {
    BadRequest(String),
    Forbidden(String),
    Collision(String),
    InsufficientEnergy {
        tick: u64,
        required_mj: u64,
        available_mj: u64,
        ledger: EnergyLedgerDto,
    },
}

/// Local opt-in is fixed at startup. Neither profile accepts a camera or
/// an extent from the HTTP request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlcoveExtent {
    Standard,
    Still,
}

impl AlcoveExtent {
    pub const fn width(self) -> usize {
        match self { Self::Standard => ALCOVE_OBSERVE_WIDTH, Self::Still => 320 }
    }

    pub const fn height(self) -> usize {
        match self { Self::Standard => ALCOVE_OBSERVE_HEIGHT, Self::Still => 180 }
    }

    pub const fn bmp_len(self) -> usize {
        54 + self.width() * self.height() * 3
    }
}

/// Fixed local observation payload. No world or mind bytes cross HTTP.
#[derive(Clone)]
pub struct AlcoveFrame {
    pub extent: AlcoveExtent,
    pub tick: u64,
    pub header_tick: u32,
    pub position_mm: [i32; 3],
    pub look_dir_q14: [i32; 3],
    pub rgb: Vec<u8>,
}

pub enum AlcoveFramePoll {
    Pending,
    Unavailable,
    Ready(AlcoveFrame),
}

pub const ALCOVE_OBSERVE_WIDTH: usize = 160;
pub const ALCOVE_OBSERVE_HEIGHT: usize = 90;

/// Pluggable backend trait for [`DialogueSessionServer`].
pub trait DialogueSessionBackend: Send {
    fn get_state(&self) -> SessionStateDto;
    fn move_human(&mut self, req: MoveRequest) -> Result<MoveResponse, ApiError>;
    fn look_human(&mut self, req: LookRequest) -> Result<LookResponse, ApiError>;
    fn point_human(&mut self, req: PointRequest) -> Result<PointResponse, ApiError>;
    fn talk(&mut self, req: TalkRequest) -> Result<TalkResponse, ApiError>;
    fn sleep(&mut self, req: SleepRequest) -> Result<SleepResponse, ApiError>;

    fn poll_alcove_frame(&mut self) -> AlcoveFramePoll {
        AlcoveFramePoll::Unavailable
    }


    fn get_village_info(&self) -> VillageInfoDto {
        let st = self.get_state();
        VillageInfoDto {
            ok: true,
            mode: "single_room".to_string(),
            cartridge: "DialogueFrontier.Wrela".to_string(),
            tick: st.tick,
            human_zone: "study_room".to_string(),
            zones: Vec::new(),
            checkpoint_dir: None,
            checkpoints: Vec::new(),
            recent_exchanges: Vec::new(),
            scroll_shelf: None,
        }
    }

    fn chatter(&mut self, _req: ChatterRequest) -> Result<ChatterResponse, ApiError> {
        Err(ApiError::BadRequest(
            "resident-to-resident chatter requires multi-resident village mode".to_string(),
        ))
    }

    fn save_checkpoints(&mut self, _req: CheckpointRequest) -> Result<CheckpointResponse, ApiError> {
        Err(ApiError::BadRequest(
            "checkpoint persistence is not enabled on this backend".to_string(),
        ))
    }

    fn load_checkpoints(&mut self, _req: CheckpointRequest) -> Result<CheckpointResponse, ApiError> {
        Err(ApiError::BadRequest(
            "checkpoint persistence is not enabled on this backend".to_string(),
        ))
    }

    fn scroll_shelf(&mut self, _req: ScrollRequest) -> Result<ScrollResponse, ApiError> {
        Err(ApiError::BadRequest(
            "WaveScroll shelf requires multi-resident village mode".to_string(),
        ))
    }

    fn get_chess_state(&self) -> Result<ChessStateDto, ApiError> {
        Err(ApiError::BadRequest(
            "3D Chess table requires multi-resident village mode".to_string(),
        ))
    }

    fn chess_action(&mut self, _req: ChessRequest) -> Result<ChessActionResponse, ApiError> {
        Err(ApiError::BadRequest(
            "3D Chess table requires multi-resident village mode".to_string(),
        ))
    }

    fn get_library_catalog(&self) -> Result<LibraryCatalogDto, ApiError> {
        Err(ApiError::BadRequest(
            "3D Library requires multi-resident village mode".to_string(),
        ))
    }

    fn read_library(&mut self, _req: LibraryReadRequest) -> Result<LibraryReadResponse, ApiError> {
        Err(ApiError::BadRequest(
            "3D Library requires multi-resident village mode".to_string(),
        ))
    }

    fn get_valley_snapshot(&self) -> Result<NorthlightLiveSnapshotDto, ApiError> {
        Err(ApiError::BadRequest(
            "Outdoor Fold Valley snapshot requires --world northlight-living".to_string(),
        ))
    }

    fn valley_action(&mut self, _req: ValleyActionRequest) -> Result<ValleyActionResponse, ApiError> {
        Err(ApiError::BadRequest(
            "Outdoor Fold Valley actions require --world northlight-living".to_string(),
        ))
    }
}

/// Strictly non-privileged physical snapshot of one embodied `Body21` resident in Fold Valley.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValleyAgentSnapshotDto {
    pub resident_id: u32,
    pub resident_name: String,
    pub cell_x: i32,
    pub cell_z: i32,
    pub world_x_q8: i32,
    pub world_z_q8: i32,
    pub site_id: i32,
    pub local_water: i32,
    pub local_weir: i32,
    pub self_energy_mj: i32,
}

/// Strictly non-privileged physical snapshot of one outdoor Craft/Kiln/Bloomery/Mine/Weir site.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValleySiteSnapshotDto {
    pub site_id: u8,
    pub cell_x: i32,
    pub cell_z: i32,
    pub site_alder: i32,
    pub site_fir: i32,
    pub site_felled: i32,
    pub wood: i32,
    pub coke: i32,
    pub gas: i32,
    pub oxide_fe: i32,
    pub iron: i32,
    pub steel_alloy: i32,
    pub clay_si: i32,
    pub ceramic: i32,
    pub weir_stone: i32,
    pub weir_height: i32,
    pub temp_k: i32,
    pub air_damper: i32,
    pub mine_depth: i32,
    pub extracted_ore: i32,
}

/// Strictly non-privileged summary of the live subterranean `wrela_flash::chunk_pager::ChunkPager`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkPagerSummaryDto {
    pub resident_chunks: usize,
    pub sleeping_chunks: usize,
    pub total_mined_voxels: u64,
    pub total_collapsed_voxels: u64,
    pub solid_mass: u64,
    pub fragment_mass: u64,
    pub total_matter_mass: u64,
    pub initial_matter_mass: u64,
    pub mass_conservation_drift: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_mined_mineral: Option<String>,
}

/// Clean read-only `NorthlightLiveSnapshot` (`GET /api/valley`) exporting committed physical world
/// state directly from compiled `NorthlightLiving.Wrela` + live `ChunkPager` for Track 4D rendering!
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NorthlightLiveSnapshotDto {
    pub ok: bool,
    pub cartridge: String,
    pub tick: u64,
    /// Committed `[world_x_q8, 0, world_z_q8]` coordinates of all 3 embodied residents.
    pub agent_pos: Vec<[i32; 3]>,
    pub agents: Vec<ValleyAgentSnapshotDto>,
    /// 16-bit felled-tree bitmask ready for Track 4B/4D `ext_inst_mask`.
    pub valley_tree_felled_bits: i32,
    /// Committed kiln/bloomery temperatures (K) across all 16 outdoor sites.
    pub site_temp_k: Vec<i32>,
    /// Committed stone weir heights across all 16 outdoor sites.
    pub weir_height: Vec<i32>,
    /// Committed subterranean mine depths across all 16 outdoor sites.
    pub mine_depth: Vec<i32>,
    pub coke: Vec<i32>,
    pub iron: Vec<i32>,
    pub steel_alloy: Vec<i32>,
    pub ceramic: Vec<i32>,
    /// Upstream river depth above Site 1 weir (`reach_water_0` at cell `(2,3)`).
    pub upstream_river_depth: i32,
    /// All 5 conserved Fold Valley river reaches (`reach_water_0..4`).
    pub river_reaches: [i32; 5],
    pub conservation_laws_verified: bool,
    pub conservation_laws_count: u8,
    pub sites: Vec<ValleySiteSnapshotDto>,
    pub chunk_pager: ChunkPagerSummaryDto,
    pub human_energy_ledger: EnergyLedgerDto,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValleyActionRequest {
    /// `"state"`, `"walk"`, `"chop"`, `"mine"`, `"stoke"`, `"kindle"`, `"kiln"`,
    /// `"smelt"`, `"carburize"`, `"fire_clay"`, or `"build_weir"`.
    pub action: String,
    #[serde(default)]
    pub resident_id: Option<u32>,
    #[serde(default)]
    pub site_id: Option<u8>,
    #[serde(default)]
    pub target_x: Option<i32>,
    #[serde(default)]
    pub target_z: Option<i32>,
    #[serde(default)]
    pub damper_open: Option<bool>,
    #[serde(default)]
    pub auto_stoke: Option<bool>,
    #[serde(default)]
    pub count: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValleyActionResponse {
    pub ok: bool,
    pub executed: bool,
    pub action: String,
    pub resident_id: u32,
    pub resident_name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub site_id: Option<u8>,
    pub steps_taken: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mined_mineral: Option<String>,
    pub snapshot: NorthlightLiveSnapshotDto,
}

const EVENT_HISTORY: usize = 512;

/// Polling with ?since=N is relative to this server. EventSource reconnects
/// carry the opaque, session-scoped id emitted with the last dispatched event.
enum EventCursor {
    Retained,
    Since(u64),
    Resume { session: u64, seq: u64 },
    LegacyId,
}

struct ServerShared {
    backend: Box<dyn DialogueSessionBackend>,
    session: u64,
    events: VecDeque<SessionEventDto>,
    next_seq: u64,
}

impl ServerShared {
    fn push_event(&mut self, tick: u64, kind: &str, payload: serde_json::Value) {
        let seq = self.next_seq;
        self.next_seq += 1;
        if self.events.len() == EVENT_HISTORY {
            self.events.pop_front();
        }
        self.events.push_back(SessionEventDto {
            seq,
            tick,
            kind: kind.to_string(),
            payload,
        });
    }

    /// A finite batch, never a subscription that blocks the next talk request.
    /// Report discontinuities before the retained suffix, including an empty
    /// new session. The reset id resumes at the *start* of that suffix.
    fn event_batch(&self, cursor: EventCursor) -> String {
        let latest = self.next_seq - 1;
        let floor = self.events.front().map_or(latest, |e| e.seq - 1);
        let mut body = String::new();
        let (after, gap) = match cursor {
            EventCursor::Retained => (floor, None),
            EventCursor::LegacyId => (floor, Some("unscoped_id")),
            EventCursor::Resume { session, .. } if session != self.session => {
                (floor, Some("session_changed"))
            }
            EventCursor::Since(seq) | EventCursor::Resume { seq, .. } => {
                if seq < floor {
                    (floor, Some("history_expired"))
                } else if seq > latest {
                    (floor, Some("cursor_ahead"))
                } else {
                    (seq, None)
                }
            }
        };
        if let Some(reason) = gap {
            let data = serde_json::json!({
                "reason": reason, "resume_after": floor, "latest": latest,
            });
            body.push_str(&format!(
                "id: {:016x}:{floor}\nevent: history-gap\ndata: {data}\n\n",
                self.session
            ));
        }
        for ev in self.events.iter().filter(|e| e.seq > after) {
            let data = serde_json::to_string(ev).expect("event contains only JSON values");
            body.push_str(&format!(
                "id: {:016x}:{}\nevent: {}\ndata: {data}\n\n",
                self.session, ev.seq, ev.kind
            ));
        }
        body
    }
}

/// Live interactive HTTP/JSON + SSE dialogue & world-walk server.
pub struct DialogueSessionServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl DialogueSessionServer {
    /// Bind and start serving on `bind_addr` (supports ephemeral `"127.0.0.1:0"`).
    pub fn start(
        bind_addr: &str,
        backend: Box<dyn DialogueSessionBackend>,
    ) -> std::io::Result<Self> {
        let listener = TcpListener::bind(bind_addr)?;
        let addr = listener.local_addr()?;
        listener.set_nonblocking(true)?;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_loop = Arc::clone(&stop);
        let shared = Arc::new(Mutex::new(ServerShared {
            backend,
            // Transport nonce only: not a world identity, credential or proof.
            session: RandomState::new().hash_one(()),
            events: VecDeque::with_capacity(EVENT_HISTORY),
            next_seq: 1,
        }));

        let handle = thread::Builder::new()
            .name("wrela-dialogue-server".to_string())
            .spawn(move || {
                while !stop_loop.load(Ordering::Acquire) {
                    match listener.accept() {
                        Ok((stream, _peer)) => {
                            let _ = stream.set_nonblocking(false);
                            let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
                            let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
                            let shared_req = Arc::clone(&shared);
                            handle_connection(stream, &shared_req, addr);
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(5));
                        }
                        Err(_) => {
                            if stop_loop.load(Ordering::Acquire) {
                                break;
                            }
                            thread::sleep(Duration::from_millis(10));
                        }
                    }
                }
            })?;

        Ok(Self {
            addr,
            stop,
            handle: Some(handle),
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// Gracefully stop the background server thread.
    pub fn shutdown(mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for DialogueSessionServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn handle_connection(mut stream: TcpStream, shared: &Arc<Mutex<ServerShared>>, bind: SocketAddr) {
    let Ok(HttpRequest {
        method,
        target,
        body,
        last_event_id,
        host,
    }) = read_http_request(&mut stream)
    else {
        let _ = write_json_response(
            &mut stream,
            400,
            "Bad Request",
            &serde_json::json!({ "ok": false, "error": "malformed_http_request" }),
        );
        return;
    };

    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (target.as_str(), None),
    };

    if path == "/api/alcove.bmp" {
        let valid_host = host.as_deref().is_some_and(|h|
            h == bind.to_string() || h == format!("localhost:{}", bind.port()));
        let loopback = bind.ip().is_loopback() && stream.peer_addr().is_ok_and(|p| p.ip().is_loopback());
        // Browser navigation cannot rebind a remote Host to this observer.
        // No default permissive CORS, credentials, or RGB caches apply.
        let _ = stream.set_write_timeout(Some(Duration::from_millis(250)));
        if !loopback || !valid_host {
            let _ = write_alcove_empty(&mut stream, "403 Forbidden");
        } else if method != "GET" || query.is_some() || !body.is_empty() {
            let _ = write_alcove_empty(&mut stream, "400 Bad Request");
        } else {
            let (session, frame) = {
                let mut guard = shared.lock().unwrap();
                (guard.session, guard.backend.poll_alcove_frame())
            };
            let _ = match frame {
                AlcoveFramePoll::Pending => write_alcove_empty(&mut stream, "202 Accepted"),
                AlcoveFramePoll::Unavailable => write_alcove_empty(&mut stream, "503 Service Unavailable"),
                AlcoveFramePoll::Ready(frame) => write_alcove_bmp(&mut stream, session, &frame),
            };
        }
        return;
    }

    if method == "OPTIONS" {
        let resp = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Last-Event-ID\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        let _ = stream.write_all(resp.as_bytes());
        return;
    }

    match (method.as_str(), path) {
        ("GET", "/api/health") | ("GET", "/") => {
            let _ = write_json_response(
                &mut stream,
                200,
                "OK",
                &serde_json::json!({
                    "ok": true,
                    "service": "wrela-dialogue-server",
                    "protocol": "wrela-dialogue-v1",
                    "endpoints": [
                        "GET /api/health",
                        "GET /api/state",
                        "GET /api/village",
                        "GET /api/chess",
                        "GET /api/library",
                        "GET /api/valley",
                        "GET /api/events?since=0",
                        "POST /api/move",
                        "POST /api/look",
                        "POST /api/point",
                        "POST /api/talk",
                        "POST /api/chatter",
                        "POST /api/sleep",
                        "POST /api/scroll",
                        "POST /api/chess",
                        "POST /api/library/read",
                        "POST /api/valley",
                        "POST /api/checkpoint/save",
                        "POST /api/checkpoint/load"
                    ]
                }),
            );
        }
        ("GET", "/api/state") => {
            let state = shared.lock().unwrap().backend.get_state();
            let _ = write_json_response(&mut stream, 200, "OK", &state);
        }
        ("GET", "/api/village") => {
            let info = shared.lock().unwrap().backend.get_village_info();
            let _ = write_json_response(&mut stream, 200, "OK", &info);
        }
        ("GET", "/api/chess") => {
            let res = shared.lock().unwrap().backend.get_chess_state();
            match res {
                Ok(state) => {
                    let _ = write_json_response(&mut stream, 200, "OK", &state);
                }
                Err(err) => {
                    let _ = write_api_error(&mut stream, err);
                }
            }
        }
        ("GET", "/api/library") => {
            let res = shared.lock().unwrap().backend.get_library_catalog();
            match res {
                Ok(cat) => {
                    let _ = write_json_response(&mut stream, 200, "OK", &cat);
                }
                Err(err) => {
                    let _ = write_api_error(&mut stream, err);
                }
            }
        }
        ("GET", "/api/valley") => {
            let res = shared.lock().unwrap().backend.get_valley_snapshot();
            match res {
                Ok(snap) => {
                    let _ = write_json_response(&mut stream, 200, "OK", &snap);
                }
                Err(err) => {
                    let _ = write_api_error(&mut stream, err);
                }
            }
        }
        ("GET", "/api/events") => {
            let Ok(cursor) = event_cursor(query, last_event_id.as_deref()) else {
                let err = ApiError::BadRequest("invalid event cursor".into());
                let _ = write_api_error(&mut stream, err);
                return;
            };
            let batch = shared.lock().unwrap().event_batch(cursor);
            let _ = write_sse_response(&mut stream, &batch);
        }
        ("POST", "/api/move") => match serde_json::from_slice::<MoveRequest>(&body) {
            Ok(req) => {
                let mut guard = shared.lock().unwrap();
                match guard.backend.move_human(req) {
                    Ok(resp) => {
                        guard.push_event(
                            resp.tick,
                            "move",
                            serde_json::to_value(&resp).unwrap_or(serde_json::Value::Null),
                        );
                        let _ = write_json_response(&mut stream, 200, "OK", &resp);
                    }
                    Err(err) => {
                        let _ = write_api_error(&mut stream, err);
                    }
                }
            }
            Err(e) => {
                let _ = write_api_error(&mut stream, ApiError::BadRequest(e.to_string()));
            }
        },
        ("POST", "/api/look") => match serde_json::from_slice::<LookRequest>(&body) {
            Ok(req) => {
                let mut guard = shared.lock().unwrap();
                match guard.backend.look_human(req) {
                    Ok(resp) => {
                        guard.push_event(
                            resp.tick,
                            "look",
                            serde_json::to_value(&resp).unwrap_or(serde_json::Value::Null),
                        );
                        let _ = write_json_response(&mut stream, 200, "OK", &resp);
                    }
                    Err(err) => {
                        let _ = write_api_error(&mut stream, err);
                    }
                }
            }
            Err(e) => {
                let _ = write_api_error(&mut stream, ApiError::BadRequest(e.to_string()));
            }
        },
        ("POST", "/api/point") => match serde_json::from_slice::<PointRequest>(&body) {
            Ok(req) => {
                let mut guard = shared.lock().unwrap();
                match guard.backend.point_human(req) {
                    Ok(resp) => {
                        guard.push_event(
                            resp.tick,
                            "point",
                            serde_json::to_value(&resp).unwrap_or(serde_json::Value::Null),
                        );
                        let _ = write_json_response(&mut stream, 200, "OK", &resp);
                    }
                    Err(err) => {
                        let _ = write_api_error(&mut stream, err);
                    }
                }
            }
            Err(e) => {
                let _ = write_api_error(&mut stream, ApiError::BadRequest(e.to_string()));
            }
        },
        ("POST", "/api/talk") => match serde_json::from_slice::<TalkRequest>(&body) {
            Ok(req) => {
                let mut guard = shared.lock().unwrap();
                match guard.backend.talk(req) {
                    Ok(resp) => {
                        guard.push_event(
                            resp.tick,
                            "talk",
                            serde_json::to_value(&resp).unwrap_or(serde_json::Value::Null),
                        );
                        let _ = write_json_response(&mut stream, 200, "OK", &resp);
                    }
                    Err(err) => {
                        let _ = write_api_error(&mut stream, err);
                    }
                }
            }
            Err(e) => {
                let _ = write_api_error(&mut stream, ApiError::BadRequest(e.to_string()));
            }
        },
        ("POST", "/api/sleep") => {
            let req = if body.is_empty() {
                Ok(SleepRequest::default())
            } else {
                serde_json::from_slice::<SleepRequest>(&body)
            };
            match req {
                Ok(req) => {
                    let mut guard = shared.lock().unwrap();
                    match guard.backend.sleep(req) {
                        Ok(resp) => {
                            guard.push_event(
                                resp.tick,
                                "sleep",
                                serde_json::to_value(&resp).unwrap_or(serde_json::Value::Null),
                            );
                            let _ = write_json_response(&mut stream, 200, "OK", &resp);
                        }
                        Err(err) => {
                            let _ = write_api_error(&mut stream, err);
                        }
                    }
                }
                Err(e) => {
                    let _ = write_api_error(&mut stream, ApiError::BadRequest(e.to_string()));
                }
            }
        }
        ("POST", "/api/chatter") => {
            let req = if body.is_empty() {
                Ok(ChatterRequest::default())
            } else {
                serde_json::from_slice::<ChatterRequest>(&body)
            };
            match req {
                Ok(req) => {
                    let mut guard = shared.lock().unwrap();
                    match guard.backend.chatter(req) {
                        Ok(resp) => {
                            guard.push_event(
                                resp.tick,
                                "chatter",
                                serde_json::to_value(&resp).unwrap_or(serde_json::Value::Null),
                            );
                            let _ = write_json_response(&mut stream, 200, "OK", &resp);
                        }
                        Err(err) => {
                            let _ = write_api_error(&mut stream, err);
                        }
                    }
                }
                Err(e) => {
                    let _ = write_api_error(&mut stream, ApiError::BadRequest(e.to_string()));
                }
            }
        }
        ("POST", "/api/checkpoint/save") => {
            let req = if body.is_empty() {
                Ok(CheckpointRequest::default())
            } else {
                serde_json::from_slice::<CheckpointRequest>(&body)
            };
            match req {
                Ok(req) => {
                    let mut guard = shared.lock().unwrap();
                    match guard.backend.save_checkpoints(req) {
                        Ok(resp) => {
                            guard.push_event(
                                resp.tick,
                                "checkpoint",
                                serde_json::to_value(&resp).unwrap_or(serde_json::Value::Null),
                            );
                            let _ = write_json_response(&mut stream, 200, "OK", &resp);
                        }
                        Err(err) => {
                            let _ = write_api_error(&mut stream, err);
                        }
                    }
                }
                Err(e) => {
                    let _ = write_api_error(&mut stream, ApiError::BadRequest(e.to_string()));
                }
            }
        }
        ("POST", "/api/checkpoint/load") => {
            let req = if body.is_empty() {
                Ok(CheckpointRequest::default())
            } else {
                serde_json::from_slice::<CheckpointRequest>(&body)
            };
            match req {
                Ok(req) => {
                    let mut guard = shared.lock().unwrap();
                    match guard.backend.load_checkpoints(req) {
                        Ok(resp) => {
                            guard.push_event(
                                resp.tick,
                                "checkpoint",
                                serde_json::to_value(&resp).unwrap_or(serde_json::Value::Null),
                            );
                            let _ = write_json_response(&mut stream, 200, "OK", &resp);
                        }
                        Err(err) => {
                            let _ = write_api_error(&mut stream, err);
                        }
                    }
                }
                Err(e) => {
                    let _ = write_api_error(&mut stream, ApiError::BadRequest(e.to_string()));
                }
            }
        }
        ("POST", "/api/scroll") => match serde_json::from_slice::<ScrollRequest>(&body) {
            Ok(req) => {
                let mut guard = shared.lock().unwrap();
                match guard.backend.scroll_shelf(req) {
                    Ok(resp) => {
                        if resp.action != "list" {
                            guard.push_event(
                                resp.tick,
                                "scroll",
                                serde_json::to_value(&resp).unwrap_or(serde_json::Value::Null),
                            );
                        }
                        let _ = write_json_response(&mut stream, 200, "OK", &resp);
                    }
                    Err(err) => {
                        let _ = write_api_error(&mut stream, err);
                    }
                }
            }
            Err(e) => {
                let _ = write_api_error(&mut stream, ApiError::BadRequest(e.to_string()));
            }
        },
        ("POST", "/api/chess") => match serde_json::from_slice::<ChessRequest>(&body) {
            Ok(req) => {
                let mut guard = shared.lock().unwrap();
                match guard.backend.chess_action(req) {
                    Ok(resp) => {
                        guard.push_event(
                            resp.state.tick,
                            "chess",
                            serde_json::to_value(&resp).unwrap_or(serde_json::Value::Null),
                        );
                        let _ = write_json_response(&mut stream, 200, "OK", &resp);
                    }
                    Err(err) => {
                        let _ = write_api_error(&mut stream, err);
                    }
                }
            }
            Err(e) => {
                let _ = write_api_error(&mut stream, ApiError::BadRequest(e.to_string()));
            }
        },
        ("POST", "/api/library/read") => {
            match serde_json::from_slice::<LibraryReadRequest>(&body) {
                Ok(req) => {
                    let mut guard = shared.lock().unwrap();
                    match guard.backend.read_library(req) {
                        Ok(resp) => {
                            guard.push_event(
                                resp.tick,
                                "library_read",
                                serde_json::to_value(&resp).unwrap_or(serde_json::Value::Null),
                            );
                            let _ = write_json_response(&mut stream, 200, "OK", &resp);
                        }
                        Err(err) => {
                            let _ = write_api_error(&mut stream, err);
                        }
                    }
                }
                Err(e) => {
                    let _ = write_api_error(&mut stream, ApiError::BadRequest(e.to_string()));
                }
            }
        }
        ("POST", "/api/valley") => match serde_json::from_slice::<ValleyActionRequest>(&body) {
            Ok(req) => {
                let mut guard = shared.lock().unwrap();
                match guard.backend.valley_action(req) {
                    Ok(resp) => {
                        guard.push_event(
                            resp.snapshot.tick,
                            "valley",
                            serde_json::to_value(&resp).unwrap_or(serde_json::Value::Null),
                        );
                        let _ = write_json_response(&mut stream, 200, "OK", &resp);
                    }
                    Err(err) => {
                        let _ = write_api_error(&mut stream, err);
                    }
                }
            }
            Err(e) => {
                let _ = write_api_error(&mut stream, ApiError::BadRequest(e.to_string()));
            }
        },
        _ => {
            let _ = write_json_response(
                &mut stream,
                404,
                "Not Found",
                &serde_json::json!({ "ok": false, "error": "not_found", "path": path }),
            );
        }
    }
}

fn event_cursor(query: Option<&str>, last_id: Option<&str>) -> Result<EventCursor, ()> {
    // EventSource keeps the original URL on automatic reconnect.
    if let Some(id) = last_id {
        let Some((nonce, seq)) = id.split_once(':') else {
            // A pre-upgrade numeric id has no trustworthy session identity.
            id.parse::<u64>().map_err(|_| ())?;
            return Ok(EventCursor::LegacyId);
        };
        return Ok(EventCursor::Resume {
            session: u64::from_str_radix(nonce, 16).map_err(|_| ())?,
            seq: seq.parse().map_err(|_| ())?,
        });
    }
    let mut since = query.unwrap_or_default().split('&').filter_map(|pair| {
        let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
        (key == "since").then_some(value)
    });
    match (since.next(), since.next()) {
        (None, _) => Ok(EventCursor::Retained),
        (Some(n), None) => n.parse().map(EventCursor::Since).map_err(|_| ()),
        _ => Err(()),
    }
}

struct HttpRequest {
    method: String,
    target: String,
    body: Vec<u8>,
    last_event_id: Option<String>,
    host: Option<String>,
}

fn bounded_http_line(reader: &mut impl BufRead, remaining: usize) -> std::io::Result<(String, usize)> {
    let mut line = String::new();
    let n = reader.take((remaining + 1) as u64).read_line(&mut line)?;
    if n > remaining || (n != 0 && !line.ends_with('\n')) {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "HTTP header exceeds limit"));
    }
    Ok((line, n))
}

fn read_http_request(stream: &mut TcpStream) -> std::io::Result<HttpRequest> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut header_budget = 8192;
    let (request_line, n) = bounded_http_line(&mut reader, header_budget)?;
    header_budget -= n;
    if n == 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "empty request",
        ));
    }
    let mut parts = request_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "missing method"))?
        .to_string();
    let target = parts
        .next()
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "missing target"))?
        .to_string();

    let mut content_length: usize = 0;
    let mut seen_length = false;
    let mut bad_length = false;
    let mut transfer_coded = false;
    let mut last_event_id = None;
    let mut host = None;
    let mut duplicate_host = false;
    loop {
        let (line, read) = bounded_http_line(&mut reader, header_budget)?;
        header_budget -= read;
        if read == 0 && target.split('?').next() == Some("/api/alcove.bmp") {
            return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "unterminated observer headers"));
        }
        if read == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                let length = v.trim().parse::<usize>();
                bad_length |= seen_length || length.is_err();
                seen_length = true;
                content_length = length.unwrap_or(0);
            } else if k.trim().eq_ignore_ascii_case("transfer-encoding") {
                transfer_coded = true;
            } else if k.trim().eq_ignore_ascii_case("host") {
                duplicate_host |= host.replace(v.trim().to_owned()).is_some();
            } else if k.trim().eq_ignore_ascii_case("last-event-id") {
                if last_event_id.replace(v.trim().to_string()).is_some() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "duplicate Last-Event-ID",
                    ));
                }
            }
        }
    }

    if content_length > MAX_HTTP_BODY_BYTES ||
        (target.split('?').next() == Some("/api/alcove.bmp") &&
         (content_length != 0 || bad_length || transfer_coded)) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "body exceeds limit",
        ));
    }
    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }
    Ok(HttpRequest {
        method,
        target,
        body,
        last_event_id,
        host: if duplicate_host { None } else { host },
    })
}

fn write_alcove_empty(stream: &mut TcpStream, status: &str) -> std::io::Result<()> {
    write!(stream, "HTTP/1.1 {status}\r\nCache-Control: no-store\r\nCross-Origin-Resource-Policy: same-origin\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
}

fn write_alcove_bmp(stream: &mut TcpStream, session: u64, frame: &AlcoveFrame) -> std::io::Result<()> {
    let row = frame.extent.width() * 3;
    let rgb_size = row * frame.extent.height();
    const OFFSET: u32 = 54;
    if frame.rgb.len() != rgb_size || row % 4 != 0 {
        return write_alcove_empty(stream, "503 Service Unavailable");
    }
    let mut bmp = [0u8; OFFSET as usize];
    bmp[..2].copy_from_slice(b"BM");
    bmp[2..6].copy_from_slice(&(OFFSET + rgb_size as u32).to_le_bytes());
    bmp[10..14].copy_from_slice(&OFFSET.to_le_bytes());
    bmp[14..18].copy_from_slice(&40u32.to_le_bytes());
    bmp[18..22].copy_from_slice(&(frame.extent.width() as i32).to_le_bytes());
    // Negative height is the BMP top-down orientation; no optical transform.
    bmp[22..26].copy_from_slice(&(-(frame.extent.height() as i32)).to_le_bytes());
    bmp[26..28].copy_from_slice(&1u16.to_le_bytes());
    bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
    bmp[34..38].copy_from_slice(&(rgb_size as u32).to_le_bytes());
    let [x,y,z] = frame.position_mm;
    let [dx,dy,dz] = frame.look_dir_q14;
    write!(stream,
        "HTTP/1.1 200 OK\r\nContent-Type: image/bmp\r\nCache-Control: no-store\r\nCross-Origin-Resource-Policy: same-origin\r\nX-Content-Type-Options: nosniff\r\nContent-Length: {}\r\nX-Wrela-Session: {session:016x}\r\nX-Wrela-World-Tick: {}\r\nX-Wrela-Header-Tick: {}\r\nX-Wrela-Position-MM: {x},{y},{z}\r\nX-Wrela-Look-Q14: {dx},{dy},{dz}\r\nConnection: close\r\n\r\n",
        bmp.len() + rgb_size, frame.tick, frame.header_tick
    )?;
    stream.write_all(&bmp)?;
    let mut bgr = frame.rgb.clone();
    for px in bgr.chunks_exact_mut(3) {
        px.swap(0, 2);
    }
    stream.write_all(&bgr)
}

fn write_json_response<T: Serialize>(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    payload: &T,
) -> std::io::Result<()> {
    let body = serde_json::to_vec(payload).unwrap_or_else(|_| b"{}".to_vec());
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(&body)?;
    stream.flush()
}

fn write_sse_response(stream: &mut TcpStream, body: &str) -> std::io::Result<()> {
    let header = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

fn write_api_error(stream: &mut TcpStream, err: ApiError) -> std::io::Result<()> {
    match err {
        ApiError::BadRequest(msg) => write_json_response(
            stream,
            400,
            "Bad Request",
            &serde_json::json!({ "ok": false, "error": "bad_request", "detail": msg }),
        ),
        ApiError::Forbidden(msg) => write_json_response(
            stream,
            403,
            "Forbidden",
            &serde_json::json!({ "ok": false, "error": "forbidden", "detail": msg }),
        ),
        ApiError::Collision(msg) => write_json_response(
            stream,
            409,
            "Conflict",
            &serde_json::json!({ "ok": false, "error": "collision", "detail": msg }),
        ),
        ApiError::InsufficientEnergy {
            tick,
            required_mj,
            available_mj,
            ledger,
        } => {
            let body = TalkResponse {
                ok: false,
                error: Some(format!(
                    "insufficient_energy: required {required_mj} mJ, available {available_mj} mJ"
                )),
                tick,
                emitted_transcript: String::new(),
                emitted_tokens: Vec::new(),
                speaker_energy_cost_mj: 0,
                speaker_energy_ledger: ledger,
                pointing_hit: PointingHitDto::none(),
                resident_outcomes: Vec::new(),
            };
            write_json_response(stream, 422, "Unprocessable Entity", &body)
        }
    }
}


// ============================================================================
// Fail-closed TCB stub for standalone `wrela-web --dialogue` (zero Rust physics
// or mind simulation; real sessions mount checked `.Wrela` via `wrela dialogue`).
// ============================================================================

/// Zero-simulation fail-closed placeholder backend used only when `wrela-web`
/// is launched standalone without a compiled `.Wrela` cartridge backend.
pub struct StandaloneDialogueBackend;

impl StandaloneDialogueBackend {
    pub fn default_fold_valley_room() -> Self {
        Self
    }

    fn require_wrela_cartridge() -> ApiError {
        ApiError::BadRequest(
            "no compiled .Wrela cartridge mounted; run `wrela dialogue --world northlight-living`"
                .to_string(),
        )
    }
}

impl DialogueSessionBackend for StandaloneDialogueBackend {
    fn get_state(&self) -> SessionStateDto {
        SessionStateDto {
            tick: 0,
            human_position_mm: [0, 0, 0],
            human_look_dir_q14: [DIR_Q14_ONE, 0, 0],
            human_energy_ledger: EnergyLedgerDto {
                initial_total_mj: 0,
                available_mj: 0,
                thermal_heat_mj: 0,
                acoustic_radiated_mj: 0,
                total_spent_mj: 0,
                drift_mj: 0,
            },
            objects: Vec::new(),
            walls: Vec::new(),
            residents: Vec::new(),
        }
    }

    fn move_human(&mut self, _req: MoveRequest) -> Result<MoveResponse, ApiError> {
        Err(Self::require_wrela_cartridge())
    }

    fn look_human(&mut self, _req: LookRequest) -> Result<LookResponse, ApiError> {
        Err(Self::require_wrela_cartridge())
    }

    fn point_human(&mut self, _req: PointRequest) -> Result<PointResponse, ApiError> {
        Err(Self::require_wrela_cartridge())
    }

    fn talk(&mut self, _req: TalkRequest) -> Result<TalkResponse, ApiError> {
        Err(Self::require_wrela_cartridge())
    }

    fn sleep(&mut self, _req: SleepRequest) -> Result<SleepResponse, ApiError> {
        Err(Self::require_wrela_cartridge())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockTransportBackend {
        tick: u64,
        fail_energy: bool,
    }

    impl DialogueSessionBackend for MockTransportBackend {
        fn get_state(&self) -> SessionStateDto {
            SessionStateDto {
                tick: self.tick,
                human_position_mm: [0, 1_600, 0],
                human_look_dir_q14: [DIR_Q14_ONE, 0, 0],
                human_energy_ledger: EnergyLedgerDto {
                    initial_total_mj: 20_000,
                    available_mj: if self.fail_energy { 0 } else { 20_000 },
                    thermal_heat_mj: 0,
                    acoustic_radiated_mj: 0,
                    total_spent_mj: 0,
                    drift_mj: 0,
                },
                objects: Vec::new(),
                walls: Vec::new(),
                residents: Vec::new(),
            }
        }

        fn move_human(&mut self, req: MoveRequest) -> Result<MoveResponse, ApiError> {
            self.tick += 1;
            Ok(MoveResponse {
                ok: true,
                tick: self.tick,
                position_mm: req.position_mm.unwrap_or([0, 1_600, 0]),
                look_dir_q14: [DIR_Q14_ONE, 0, 0],
            })
        }

        fn look_human(&mut self, req: LookRequest) -> Result<LookResponse, ApiError> {
            self.tick += 1;
            Ok(LookResponse {
                ok: true,
                tick: self.tick,
                position_mm: [0, 1_600, 0],
                look_dir_q14: req.dir_q14.unwrap_or([DIR_Q14_ONE, 0, 0]),
            })
        }

        fn point_human(&mut self, req: PointRequest) -> Result<PointResponse, ApiError> {
            self.tick += 1;
            Ok(PointResponse {
                ok: true,
                tick: self.tick,
                origin_mm: req.origin_mm.unwrap_or([0, 1_600, 0]),
                dir_q14: req.dir_q14.unwrap_or([0, 0, DIR_Q14_ONE]),
                hit: PointingHitDto::none(),
                resident_los: Vec::new(),
            })
        }

        fn talk(&mut self, req: TalkRequest) -> Result<TalkResponse, ApiError> {
            if self.fail_energy {
                return Err(ApiError::InsufficientEnergy {
                    tick: self.tick,
                    required_mj: 8,
                    available_mj: 0,
                    ledger: EnergyLedgerDto {
                        initial_total_mj: 0,
                        available_mj: 0,
                        thermal_heat_mj: 0,
                        acoustic_radiated_mj: 0,
                        total_spent_mj: 0,
                        drift_mj: 0,
                    },
                });
            }
            self.tick += 1;
            Ok(TalkResponse {
                ok: true,
                error: None,
                tick: self.tick,
                emitted_transcript: req.text.unwrap_or_default(),
                emitted_tokens: Vec::new(),
                speaker_energy_cost_mj: 8,
                speaker_energy_ledger: EnergyLedgerDto {
                    initial_total_mj: 20_000,
                    available_mj: 19_992,
                    thermal_heat_mj: 4,
                    acoustic_radiated_mj: 4,
                    total_spent_mj: 8,
                    drift_mj: 0,
                },
                pointing_hit: PointingHitDto::none(),
                resident_outcomes: Vec::new(),
            })
        }

        fn sleep(&mut self, _req: SleepRequest) -> Result<SleepResponse, ApiError> {
            self.tick += 1;
            Ok(SleepResponse {
                ok: true,
                tick: self.tick,
                reports: Vec::new(),
            })
        }
    }

    fn http_request(
        addr: SocketAddr,
        method: &str,
        path: &str,
        body: Option<&str>,
    ) -> (u16, String) {
        request_with_id(addr, method, path, body, None)
    }

    fn request_with_id(
        addr: SocketAddr,
        method: &str,
        path: &str,
        body: Option<&str>,
        last_id: Option<&str>,
    ) -> (u16, String) {
        let mut stream = TcpStream::connect(addr).expect("connect test server");
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let payload = body.unwrap_or("");
        let req = if body.is_some() {
            format!(
                "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                payload.len()
            )
        } else {
            let id = last_id
                .map(|s| format!("Last-Event-ID: {s}\r\n"))
                .unwrap_or_default();
            format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\n{id}Connection: close\r\n\r\n")
        };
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
    fn alcove_route_rejects_non_loopback_and_client_overrides() {
        fn raw(addr: SocketAddr, req: &str) -> Vec<u8> {
            let mut stream = TcpStream::connect(addr).unwrap();
            stream.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
            stream.write_all(req.as_bytes()).unwrap();
            let mut output = Vec::new();
            stream.read_to_end(&mut output).unwrap();
            output
        }
        let local = DialogueSessionServer::start("127.0.0.1:0",
            Box::new(MockTransportBackend { tick: 40, fail_energy: false })).unwrap();
        let addr = local.local_addr();
        let unavailable = raw(addr, &format!("GET /api/alcove.bmp HTTP/1.1\r\nHost: {addr}\r\n\r\n"));
        assert!(unavailable.starts_with(b"HTTP/1.1 503 "));
        let headers = std::str::from_utf8(&unavailable).unwrap();
        assert!(headers.contains("Cache-Control: no-store"));
        assert!(!headers.contains("Access-Control-Allow-Origin"));
        assert!(raw(addr, "GET /api/alcove.bmp HTTP/1.1\r\nHost: nonlocal.invalid\r\n\r\n")
            .starts_with(b"HTTP/1.1 403 "));
        for (path, extra) in [("/api/alcove.bmp?x=1", ""), ("/api/alcove.bmp","Content-Length: 1\r\n"),
                              ("/api/alcove.bmp","Transfer-Encoding: chunked\r\n")] {
            assert!(raw(addr, &format!("GET {path} HTTP/1.1\r\nHost: {addr}\r\n{extra}\r\n"))
                .starts_with(b"HTTP/1.1 400 "));
        }
        assert!(raw(addr, &format!("GET /api/alcove.bmp HTTP/1.1\r\nHost: {addr}\r\nX-Padding: {}\r\n\r\n", "a".repeat(8192)))
            .starts_with(b"HTTP/1.1 400 "));
        assert_eq!(http_request(addr, "GET", "/api/state", None).0, 200);
        let server = DialogueSessionServer::start("0.0.0.0:0",
            Box::new(MockTransportBackend { tick: 40, fail_energy: false })).unwrap();
        let addr = SocketAddr::from(([127,0,0,1], server.local_addr().port()));
        assert!(raw(addr, &format!("GET /api/alcove.bmp HTTP/1.1\r\nHost: {addr}\r\n\r\n"))
            .starts_with(b"HTTP/1.1 403 "));
    }

    #[test]
    fn http_dialogue_transport_routes_and_sse_without_rust_sim() {
        let server = DialogueSessionServer::start(
            "127.0.0.1:0",
            Box::new(MockTransportBackend {
                tick: 0,
                fail_energy: false,
            }),
        )
        .unwrap();
        let addr = server.local_addr();

        let (st, health) = http_request(addr, "GET", "/api/health", None);
        assert_eq!(st, 200);
        assert!(health.contains("wrela-dialogue-server"));

        let (st, mv) = http_request(
            addr,
            "POST",
            "/api/move",
            Some(r#"{"position_mm":[2000,1600,0]}"#),
        );
        assert_eq!(st, 200);
        let mv_dto: MoveResponse = serde_json::from_str(&mv).unwrap();
        assert_eq!(mv_dto.position_mm, [2000, 1600, 0]);

        let (st, tk) = http_request(addr, "POST", "/api/talk", Some(r#"{"text":"hello"}"#));
        assert_eq!(st, 200);
        let tk_dto: TalkResponse = serde_json::from_str(&tk).unwrap();
        assert!(tk_dto.ok);
        assert_eq!(tk_dto.speaker_energy_ledger.drift_mj, 0);

        let (st, sse) = http_request(addr, "GET", "/api/events?since=0", None);
        assert_eq!(st, 200);
        assert!(sse.contains("event: move"));
        assert!(sse.contains("event: talk"));

        server.shutdown();
    }

    #[test]
    fn eventsource_reconnects_are_per_consumer_and_detect_restarts() {
        let start = || {
            DialogueSessionServer::start(
                "127.0.0.1:0",
                Box::new(MockTransportBackend {
                    tick: 0,
                    fail_energy: false,
                }),
            )
            .unwrap()
        };
        let server = start();
        let addr = server.local_addr();
        let path = "/api/events?since=0";
        let resume = |at, id| request_with_id(at, "GET", path, None, Some(id));
        let post = |at, text| {
            let payload = serde_json::json!({ "text": text }).to_string();
            assert_eq!(http_request(at, "POST", "/api/talk", Some(&payload)).0, 200);
        };
        fn id(batch: &str) -> &str {
            batch.lines().next().unwrap().strip_prefix("id: ").unwrap()
        }

        post(addr, "first");
        let (status, first) = http_request(addr, "GET", path, None);
        assert_eq!(status, 200);
        assert!(first.contains("event: talk"));
        assert_eq!(resume(addr, id(&first)), (200, String::new()));
        post(addr, "second");
        let (tail, whole) = thread::scope(|scope| {
            let a = scope.spawn(|| resume(addr, id(&first)));
            let b = scope.spawn(|| http_request(addr, "GET", "/api/events", None));
            (a.join().unwrap(), b.join().unwrap())
        });
        assert_eq!(tail.0, 200);
        assert!(tail.1.contains("second") && !tail.1.contains("first"));
        assert_eq!(whole, (200, format!("{first}{}", tail.1)));
        assert_eq!(http_request(addr, "GET", "/api/events?since=1", None), tail);
        assert_eq!(resume(addr, id(&tail.1)), (200, String::new()));
        assert!(resume(addr, "1").1.contains("unscoped_id"));
        assert_eq!(resume(addr, "invalid").0, 400);
        assert_eq!(http_request(addr, "GET", "/api/events?since=no", None).0, 400);
        server.shutdown();

        // Equal sequence numbers in two server sessions do not identify the same turn.
        let restarted = start();
        post(restarted.local_addr(), "new");
        let (status, body) = resume(restarted.local_addr(), id(&first));
        assert_eq!(status, 200);
        let (reset, replay) = body.split_once("\n\n").unwrap();
        assert!(reset.contains("event: history-gap") && reset.contains("session_changed"));
        assert!(replay.contains("event: talk") && replay.contains("new"));
        assert_eq!(resume(restarted.local_addr(), id(reset)).1, replay);
        restarted.shutdown();
    }

    #[test]
    fn history_gap_precedes_retained_suffix_only_for_discontinuous_cursors() {
        let mut shared = ServerShared {
            backend: Box::new(MockTransportBackend {
                tick: 0,
                fail_energy: false,
            }),
            session: 42,
            events: VecDeque::new(),
            next_seq: 1,
        };
        for tick in 1..=EVENT_HISTORY as u64 + 1 {
            shared.push_event(tick, "move", serde_json::json!({ "tick": tick }));
        }
        let retained = shared.event_batch(EventCursor::Retained);
        assert_eq!(retained.matches("event: move").count(), EVENT_HISTORY);
        assert!(retained.starts_with("id: 000000000000002a:2\n"));
        let batch = |seq| shared.event_batch(EventCursor::Resume { session: 42, seq });
        assert_eq!(batch(1), retained);
        for (seq, reason) in [(0, "history_expired"), (u64::MAX, "cursor_ahead")] {
            let body = batch(seq);
            let (reset, replay) = body.split_once("\n\n").unwrap();
            assert!(reset.starts_with("id: 000000000000002a:1\nevent: history-gap\n"));
            assert!(reset.contains(reason));
            assert_eq!(replay, retained);
        }
    }

    #[test]
    fn transport_maps_insufficient_energy_to_422_and_standalone_fails_closed() {
        let server = DialogueSessionServer::start(
            "127.0.0.1:0",
            Box::new(MockTransportBackend {
                tick: 0,
                fail_energy: true,
            }),
        )
        .unwrap();
        let (st, body) = http_request(
            server.local_addr(),
            "POST",
            "/api/talk",
            Some(r#"{"text":"hello"}"#),
        );
        assert_eq!(st, 422);
        let resp: TalkResponse = serde_json::from_str(&body).unwrap();
        assert!(!resp.ok);
        server.shutdown();

        let stub = DialogueSessionServer::start(
            "127.0.0.1:0",
            Box::new(StandaloneDialogueBackend::default_fold_valley_room()),
        )
        .unwrap();
        let (st_stub, _) = http_request(
            stub.local_addr(),
            "POST",
            "/api/talk",
            Some(r#"{"text":"hello"}"#),
        );
        assert_eq!(st_stub, 400);
        stub.shutdown();
    }
}
