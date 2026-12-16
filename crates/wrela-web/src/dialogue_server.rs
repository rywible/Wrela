//! Live two-way Human <-> Resident Talk/Point HTTP/JSON + SSE session server
//! for `wrela-web` (`DialogueSessionServer`).
//!
//! Boundary hygiene:
//! - Strictly pure JSON + Server-Sent Events (`text/event-stream`); contains
//!   zero embedded browser markup/scripts and keeps all SHA-256 pinned files
//!   under `crates/wrela-web/web/*` byte-identical.
//! - Exposes strictly non-privileged observable state on `/api/state` and
//!   `/api/talk` (acoustic transcript, physical pointing ray/hit, dual-LOS
//!   telemetry, integer mJ energy ledger with `0 mJ` drift, and aggregate sleep
//!   counters — never private mind weights or secret internal beliefs).
//! - Pluggable via `DialogueSessionBackend`: usable standalone (`wrela-web --dialogue`)
//!   via `StandaloneDialogueBackend` OR backed directly by `wrela-host`'s
//!   `dialogue_channel::DialogueWorld<R>` (including `real-mind`'s learned
//!   1M–16M `AgentMindV2` once merged).

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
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
    pub episodes_consolidated: usize,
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

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidentTalkOutcomeDto {
    pub resident_id: u32,
    pub resident_name: String,
    pub acoustic_arrival: AcousticArrivalDto,
    pub pointing_los: Option<ListenerPointingLosDto>,
    pub response_transcript: String,
    pub response_tokens: Vec<TokenDto>,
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
    pub associations_consolidated: usize,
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
    #[serde(default)]
    pub library_citations: usize,
    #[serde(default)]
    pub chunk_compression_q8: u32,
    #[serde(default)]
    pub last_epistemic_gap_q12: i32,
    #[serde(default)]
    pub last_drafts_used: usize,
}

/// Strictly non-privileged checkpoint persistence & KBank summary (zero weights or private beliefs).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidentCheckpointSummaryDto {
    pub resident_id: u32,
    pub resident_name: String,
    pub path: String,
    pub loaded_from_disk: bool,
    pub learned_params: usize,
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

/// Strictly non-privileged village overview returned by `GET /api/village`.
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
    /// When `true` (default), speaks page keywords aloud through physical inverse-square acoustics.
    #[serde(default)]
    pub read_aloud: Option<bool>,
}

/// Per-resident observable shelf-brick optical + acoustic outcome from a physical library read.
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

/// Pluggable backend trait for [`DialogueSessionServer`].
pub trait DialogueSessionBackend: Send {
    fn get_state(&self) -> SessionStateDto;
    fn move_human(&mut self, req: MoveRequest) -> Result<MoveResponse, ApiError>;
    fn look_human(&mut self, req: LookRequest) -> Result<LookResponse, ApiError>;
    fn point_human(&mut self, req: PointRequest) -> Result<PointResponse, ApiError>;
    fn talk(&mut self, req: TalkRequest) -> Result<TalkResponse, ApiError>;
    fn sleep(&mut self, req: SleepRequest) -> Result<SleepResponse, ApiError>;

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

struct ServerShared {
    backend: Box<dyn DialogueSessionBackend>,
    events: Vec<SessionEventDto>,
    next_seq: u64,
}

impl ServerShared {
    fn push_event(&mut self, tick: u64, kind: &str, payload: serde_json::Value) {
        let seq = self.next_seq;
        self.next_seq += 1;
        self.events.push(SessionEventDto {
            seq,
            tick,
            kind: kind.to_string(),
            payload,
        });
        if self.events.len() > 512 {
            self.events.remove(0);
        }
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
            events: Vec::new(),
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
                            handle_connection(stream, &shared_req);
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

fn handle_connection(mut stream: TcpStream, shared: &Arc<Mutex<ServerShared>>) {
    let Ok((method, target, body)) = read_http_request(&mut stream) else {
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

    if method == "OPTIONS" {
        let resp = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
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
            let since = parse_since_query(query);
            let events: Vec<SessionEventDto> = {
                let guard = shared.lock().unwrap();
                guard
                    .events
                    .iter()
                    .filter(|e| e.seq > since)
                    .cloned()
                    .collect()
            };
            let _ = write_sse_response(&mut stream, &events);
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
                        guard.push_event(
                            resp.tick,
                            "scroll",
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

fn parse_since_query(query: Option<&str>) -> u64 {
    let Some(q) = query else {
        return 0;
    };
    for pair in q.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == "since" {
                if let Ok(n) = v.parse::<u64>() {
                    return n;
                }
            }
        }
    }
    0
}

fn read_http_request(stream: &mut TcpStream) -> std::io::Result<(String, String, Vec<u8>)> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    let n = reader.read_line(&mut request_line)?;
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
    loop {
        let mut line = String::new();
        let read = reader.read_line(&mut line)?;
        if read == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse::<usize>().unwrap_or(0);
            }
        }
    }

    if content_length > MAX_HTTP_BODY_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "body exceeds limit",
        ));
    }
    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }
    Ok((method, target, body))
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

fn write_sse_response(stream: &mut TcpStream, events: &[SessionEventDto]) -> std::io::Result<()> {
    let mut body = String::new();
    for ev in events {
        let data = serde_json::to_string(ev).unwrap_or_else(|_| "{}".to_string());
        body.push_str(&format!("id: {}\nevent: {}\ndata: {}\n\n", ev.seq, ev.kind, data));
    }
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
// Standalone physical dialogue backend (used by `wrela-web --dialogue` and
// `wrela-web` unit tests without creating a rank-1 dependency on `wrela-host`).
// ============================================================================

const STANDALONE_REF_DIST_MM: i64 = 1_000;
const STANDALONE_HEARING_FLOOR_UJ: u64 = 40;
const STANDALONE_INIT_HEAT_MJ: u64 = 2;
const STANDALONE_TOKEN_HEAT_MJ: u64 = 2;
const STANDALONE_DEFAULT_INTENSITY_MJ: u32 = 4;
const STANDALONE_MAX_POINT_MM: i64 = 20_000;

#[derive(Clone, Debug)]
struct StandaloneLedger {
    initial_total_mj: u64,
    available_mj: u64,
    thermal_heat_mj: u64,
    acoustic_radiated_mj: u64,
}

impl StandaloneLedger {
    fn new(initial: u64) -> Self {
        Self {
            initial_total_mj: initial,
            available_mj: initial,
            thermal_heat_mj: 0,
            acoustic_radiated_mj: 0,
        }
    }

    fn to_dto(&self) -> EnergyLedgerDto {
        let spent = self.thermal_heat_mj + self.acoustic_radiated_mj;
        let drift = (self.available_mj + spent) as i64 - self.initial_total_mj as i64;
        EnergyLedgerDto {
            initial_total_mj: self.initial_total_mj,
            available_mj: self.available_mj,
            thermal_heat_mj: self.thermal_heat_mj,
            acoustic_radiated_mj: self.acoustic_radiated_mj,
            total_spent_mj: spent,
            drift_mj: drift,
        }
    }

    fn debit_utterance(&mut self, tokens: &[TokenDto]) -> Result<u64, u64> {
        if tokens.is_empty() {
            return Ok(0);
        }
        let heat = STANDALONE_INIT_HEAT_MJ + (tokens.len() as u64) * STANDALONE_TOKEN_HEAT_MJ;
        let acoustic: u64 = tokens.iter().map(|t| t.intensity_mj.max(1) as u64).sum();
        let req = heat + acoustic;
        if self.available_mj < req {
            return Err(req);
        }
        self.available_mj -= req;
        self.thermal_heat_mj += heat;
        self.acoustic_radiated_mj += acoustic;
        Ok(req)
    }
}

#[derive(Clone, Debug)]
struct StandaloneObject {
    id: u32,
    label: String,
    min_mm: [i32; 3],
    max_mm: [i32; 3],
    signature: [i16; 8],
    opaque: bool,
}

#[derive(Clone, Debug)]
struct StandaloneWall {
    id: u32,
    name: String,
    min_mm: [i32; 3],
    max_mm: [i32; 3],
    acoustic_attenuation_permille: u32,
}

#[derive(Clone, Debug)]
struct StandaloneResident {
    id: u32,
    name: String,
    position_mm: [i32; 3],
    look_dir_q14: [i32; 3],
    ledger: StandaloneLedger,
    heard_symbols: BTreeMap<u32, String>,
    signature_lexicon: Vec<([i16; 8], BTreeMap<u32, i32>)>,
    episodes: Vec<(Option<[i16; 8]>, Vec<u32>)>,
    last_tokens: Vec<TokenDto>,
    last_pointing_dir_q14: Option<[i32; 3]>,
    last_heard_count: usize,
    last_saw_pointing: bool,
    sleep_cycles: u64,
    episodes_consolidated: usize,
}

/// Self-contained physical dialogue session backend for standalone `wrela-web --dialogue`.
pub struct StandaloneDialogueBackend {
    tick: u64,
    human_pos_mm: [i32; 3],
    human_look_q14: [i32; 3],
    human_ledger: StandaloneLedger,
    human_last_point: Option<([i32; 3], [i32; 3])>,
    objects: Vec<StandaloneObject>,
    walls: Vec<StandaloneWall>,
    residents: Vec<StandaloneResident>,
}

impl StandaloneDialogueBackend {
    pub fn default_fold_valley_room() -> Self {
        Self::with_energy(500, 500)
    }

    pub fn with_energy(human_initial_mj: u64, resident_initial_mj: u64) -> Self {
        Self {
            tick: 0,
            human_pos_mm: [0, 1_600, 0],
            human_look_q14: [DIR_Q14_ONE, 0, 0],
            human_ledger: StandaloneLedger::new(human_initial_mj),
            human_last_point: None,
            objects: vec![
                StandaloneObject {
                    id: 1,
                    label: "basalt_stone".to_string(),
                    min_mm: [3_000, 800, -300],
                    max_mm: [3_600, 1_400, 300],
                    signature: [120, -40, 80, 15, 200, -10, 45, 90],
                    opaque: true,
                },
                StandaloneObject {
                    id: 2,
                    label: "water_basin".to_string(),
                    min_mm: [2_800, 700, 1_800],
                    max_mm: [3_500, 1_300, 2_500],
                    signature: [-90, 180, -30, 140, -20, 160, -15, 70],
                    opaque: true,
                },
            ],
            walls: Vec::new(),
            residents: vec![StandaloneResident {
                id: 1,
                name: "resident_alpha".to_string(),
                position_mm: [4_000, 1_600, 1_000],
                look_dir_q14: [-DIR_Q14_ONE, 0, 0],
                ledger: StandaloneLedger::new(resident_initial_mj),
                heard_symbols: BTreeMap::new(),
                signature_lexicon: Vec::new(),
                episodes: Vec::new(),
                last_tokens: Vec::new(),
                last_pointing_dir_q14: None,
                last_heard_count: 0,
                last_saw_pointing: false,
                sleep_cycles: 0,
                episodes_consolidated: 0,
            }],
        }
    }

    pub fn add_stone_wall(&mut self, id: u32, name: impl Into<String>, min_mm: [i32; 3], max_mm: [i32; 3]) {
        self.walls.push(StandaloneWall {
            id,
            name: name.into(),
            min_mm,
            max_mm,
            acoustic_attenuation_permille: 1_000,
        });
    }

    fn raycast(&self, origin: [i32; 3], dir: [i32; 3]) -> PointingHitDto {
        let mut best_d = STANDALONE_MAX_POINT_MM + 1;
        let mut hit = PointingHitDto::none();
        for w in &self.walls {
            if let Some(d) = ray_aabb(origin, dir, STANDALONE_MAX_POINT_MM, w.min_mm, w.max_mm) {
                if d < best_d {
                    best_d = d;
                    hit = PointingHitDto {
                        kind: "wall".to_string(),
                        object_id: None,
                        object_label: None,
                        wall_id: Some(w.id),
                        hit_point_mm: Some(point_along(origin, dir, d)),
                        distance_mm: Some(d),
                    };
                }
            }
        }
        for o in &self.objects {
            if let Some(d) = ray_aabb(origin, dir, STANDALONE_MAX_POINT_MM, o.min_mm, o.max_mm) {
                if d < best_d {
                    best_d = d;
                    hit = PointingHitDto {
                        kind: "object".to_string(),
                        object_id: Some(o.id),
                        object_label: Some(o.label.clone()),
                        wall_id: None,
                        hit_point_mm: Some(point_along(origin, dir, d)),
                        distance_mm: Some(d),
                    };
                }
            }
        }
        hit
    }

    fn has_los(&self, a: [i32; 3], b: [i32; 3]) -> bool {
        if dist_mm(a, b) > 25_000 {
            return false;
        }
        for w in &self.walls {
            if seg_aabb(a, b, w.min_mm, w.max_mm) {
                return false;
            }
        }
        true
    }
}

impl DialogueSessionBackend for StandaloneDialogueBackend {
    fn get_state(&self) -> SessionStateDto {
        SessionStateDto {
            tick: self.tick,
            human_position_mm: self.human_pos_mm,
            human_look_dir_q14: self.human_look_q14,
            human_energy_ledger: self.human_ledger.to_dto(),
            objects: self
                .objects
                .iter()
                .map(|o| WorldObjectDto {
                    id: o.id,
                    label: o.label.clone(),
                    min_mm: o.min_mm,
                    max_mm: o.max_mm,
                    opaque: o.opaque,
                })
                .collect(),
            walls: self
                .walls
                .iter()
                .map(|w| OpaqueWallDto {
                    id: w.id,
                    name: w.name.clone(),
                    min_mm: w.min_mm,
                    max_mm: w.max_mm,
                    acoustic_attenuation_permille: w.acoustic_attenuation_permille,
                })
                .collect(),
            residents: self
                .residents
                .iter()
                .map(|r| ResidentPublicStateDto {
                    resident_id: r.id,
                    name: r.name.clone(),
                    position_mm: r.position_mm,
                    look_dir_q14: r.look_dir_q14,
                    energy_ledger: r.ledger.to_dto(),
                    last_utterance_transcript: r
                        .last_tokens
                        .iter()
                        .map(|t| t.symbol.as_str())
                        .collect::<Vec<_>>()
                        .join(" "),
                    last_utterance_tokens: r.last_tokens.clone(),
                    last_pointing_dir_q14: r.last_pointing_dir_q14,
                    last_heard_token_count: r.last_heard_count,
                    last_saw_pointing: r.last_saw_pointing,
                    sleep_cycles: r.sleep_cycles,
                    episodes_consolidated: r.episodes_consolidated,
                    learned_associations_count: r.signature_lexicon.iter().map(|(_, m)| m.len()).sum(),
                })
                .collect(),
        }
    }

    fn move_human(&mut self, req: MoveRequest) -> Result<MoveResponse, ApiError> {
        let next = if let Some(pos) = req.position_mm {
            pos
        } else if let Some(delta) = req.delta_mm {
            [
                self.human_pos_mm[0].saturating_add(delta[0]),
                self.human_pos_mm[1].saturating_add(delta[1]),
                self.human_pos_mm[2].saturating_add(delta[2]),
            ]
        } else {
            return Err(ApiError::BadRequest(
                "move requires position_mm or delta_mm".to_string(),
            ));
        };
        for w in &self.walls {
            if point_in_aabb(next, w.min_mm, w.max_mm) {
                return Err(ApiError::Collision(format!(
                    "position collides with wall '{}'",
                    w.name
                )));
            }
        }
        self.tick += 1;
        self.human_pos_mm = next;
        Ok(MoveResponse {
            ok: true,
            tick: self.tick,
            position_mm: self.human_pos_mm,
            look_dir_q14: self.human_look_q14,
        })
    }

    fn look_human(&mut self, req: LookRequest) -> Result<LookResponse, ApiError> {
        let dir = if let Some(target) = req.target_mm {
            normalize_q14([
                target[0] as i64 - self.human_pos_mm[0] as i64,
                target[1] as i64 - self.human_pos_mm[1] as i64,
                target[2] as i64 - self.human_pos_mm[2] as i64,
            ])
            .ok_or_else(|| ApiError::BadRequest("look target equals human position".to_string()))?
        } else if let Some(d) = req.dir_q14 {
            normalize_q14([d[0] as i64, d[1] as i64, d[2] as i64])
                .ok_or_else(|| ApiError::BadRequest("zero look direction".to_string()))?
        } else {
            return Err(ApiError::BadRequest(
                "look requires dir_q14 or target_mm".to_string(),
            ));
        };
        self.tick += 1;
        self.human_look_q14 = dir;
        Ok(LookResponse {
            ok: true,
            tick: self.tick,
            position_mm: self.human_pos_mm,
            look_dir_q14: self.human_look_q14,
        })
    }

    fn point_human(&mut self, req: PointRequest) -> Result<PointResponse, ApiError> {
        let origin = req.origin_mm.unwrap_or(self.human_pos_mm);
        let dir = if let Some(target) = req.target_mm {
            normalize_q14([
                target[0] as i64 - origin[0] as i64,
                target[1] as i64 - origin[1] as i64,
                target[2] as i64 - origin[2] as i64,
            ])
            .ok_or_else(|| ApiError::BadRequest("point target equals origin".to_string()))?
        } else if let Some(d) = req.dir_q14 {
            normalize_q14([d[0] as i64, d[1] as i64, d[2] as i64])
                .ok_or_else(|| ApiError::BadRequest("zero point direction".to_string()))?
        } else {
            self.human_look_q14
        };
        self.tick += 1;
        self.human_last_point = Some((origin, dir));
        let hit = self.raycast(origin, dir);
        let resident_los = self
            .residents
            .iter()
            .map(|r| {
                let sees_speaker_gesture = self.has_los(r.position_mm, self.human_pos_mm);
                let sees_referent = match (&hit.kind[..], hit.hit_point_mm) {
                    ("object", Some(pt)) => self.has_los(r.position_mm, pt),
                    _ => false,
                };
                ListenerPointingLosDto {
                    resident_id: r.id,
                    sees_speaker_gesture,
                    sees_referent,
                    dual_los_clear: sees_speaker_gesture && sees_referent,
                }
            })
            .collect();
        Ok(PointResponse {
            ok: true,
            tick: self.tick,
            origin_mm: origin,
            dir_q14: dir,
            hit,
            resident_los,
        })
    }

    fn talk(&mut self, req: TalkRequest) -> Result<TalkResponse, ApiError> {
        let intensity = req
            .intensity_per_token_mj
            .unwrap_or(STANDALONE_DEFAULT_INTENSITY_MJ)
            .max(1);
        let raw_syms: Vec<String> = if let Some(toks) = req.tokens {
            toks.into_iter()
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty())
                .collect()
        } else if let Some(text) = req.text {
            text.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
                .filter(|s| !s.is_empty())
                .map(|s| s.to_ascii_lowercase())
                .collect()
        } else {
            Vec::new()
        };
        if raw_syms.len() > MAX_UTTERANCE_TOKENS {
            return Err(ApiError::BadRequest(format!(
                "sequence length {} exceeds maximum {MAX_UTTERANCE_TOKENS}",
                raw_syms.len()
            )));
        }

        let point_ray = if let Some(target) = req.point_target_mm {
            let d = normalize_q14([
                target[0] as i64 - self.human_pos_mm[0] as i64,
                target[1] as i64 - self.human_pos_mm[1] as i64,
                target[2] as i64 - self.human_pos_mm[2] as i64,
            ])
            .ok_or_else(|| ApiError::BadRequest("point target equals human position".to_string()))?;
            Some((self.human_pos_mm, d))
        } else if let Some(d) = req.point_dir_q14 {
            let nd = normalize_q14([d[0] as i64, d[1] as i64, d[2] as i64])
                .ok_or_else(|| ApiError::BadRequest("zero point direction".to_string()))?;
            Some((self.human_pos_mm, nd))
        } else if req.use_last_point.unwrap_or(false) {
            self.human_last_point
        } else {
            None
        };

        if raw_syms.is_empty() && point_ray.is_none() {
            return Err(ApiError::BadRequest(
                "talk requires non-empty text/tokens or a pointing ray".to_string(),
            ));
        }

        let tokens: Vec<TokenDto> = raw_syms
            .into_iter()
            .enumerate()
            .map(|(i, sym)| TokenDto {
                token_id: fnv1a_32_local(sym.as_bytes()),
                duration_ms: ((sym.len().clamp(1, 16) as u16) * 45) + 90,
                pitch_q8: ((i as i16 % 5) - 2) * 32,
                intensity_mj: intensity,
                symbol: sym,
            })
            .collect();

        let speaker_cost_mj = match self.human_ledger.debit_utterance(&tokens) {
            Ok(c) => c,
            Err(required_mj) => {
                return Err(ApiError::InsufficientEnergy {
                    tick: self.tick,
                    required_mj,
                    available_mj: self.human_ledger.available_mj,
                    ledger: self.human_ledger.to_dto(),
                });
            }
        };

        self.tick += 1;
        if let Some(pr) = point_ray {
            self.human_last_point = Some(pr);
        }
        let pointing_hit = point_ray
            .map(|(o, d)| self.raycast(o, d))
            .unwrap_or_else(PointingHitDto::none);

        let objects_snap = self.objects.clone();
        let walls_snap = self.walls.clone();
        let human_pos = self.human_pos_mm;

        let mut outcomes = Vec::with_capacity(self.residents.len());
        for r in &mut self.residents {
            let dist = dist_mm(human_pos, r.position_mm);
            let d_eff = dist.max(STANDALONE_REF_DIST_MM) as u128;
            let inv_sq_q16 = ((STANDALONE_REF_DIST_MM as u128) * (STANDALONE_REF_DIST_MM as u128)
                * 65_536u128
                / (d_eff * d_eff))
                .min(65_536) as u32;

            let mut transmission: u64 = 1_000;
            let mut occluded = false;
            for w in &walls_snap {
                if seg_aabb(human_pos, r.position_mm, w.min_mm, w.max_mm) {
                    occluded = true;
                    let pass = 1_000u64.saturating_sub(w.acoustic_attenuation_permille as u64);
                    transmission = (transmission * pass) / 1_000;
                }
            }

            let mut received = Vec::new();
            for tok in &tokens {
                let emitted_uj = (tok.intensity_mj as u64) * 1_000;
                let after_dist = (emitted_uj as u128 * inv_sq_q16 as u128) / 65_536u128;
                let recv_uj = ((after_dist * transmission as u128) / 1_000u128) as u64;
                if recv_uj >= STANDALONE_HEARING_FLOOR_UJ {
                    let snr = ((recv_uj * 4_096) / STANDALONE_HEARING_FLOOR_UJ).min(65_535) as u16;
                    received.push(ReceivedTokenDto {
                        token: tok.clone(),
                        received_energy_uj: recv_uj,
                        snr_q12: snr,
                    });
                }
            }
            let out_of_range = !tokens.is_empty() && received.is_empty() && !occluded;
            let recv_transcript = received
                .iter()
                .map(|t| t.token.symbol.as_str())
                .collect::<Vec<_>>()
                .join(" ");

            let pointing_los = point_ray.map(|_| {
                let sees_speaker = !walls_snap
                    .iter()
                    .any(|w| seg_aabb(r.position_mm, human_pos, w.min_mm, w.max_mm))
                    && dist_mm(r.position_mm, human_pos) <= 25_000;
                let sees_ref = match (&pointing_hit.kind[..], pointing_hit.hit_point_mm) {
                    ("object", Some(pt)) => {
                        !walls_snap
                            .iter()
                            .any(|w| seg_aabb(r.position_mm, pt, w.min_mm, w.max_mm))
                            && dist_mm(r.position_mm, pt) <= 25_000
                    }
                    _ => false,
                };
                ListenerPointingLosDto {
                    resident_id: r.id,
                    sees_speaker_gesture: sees_speaker,
                    sees_referent: sees_ref,
                    dual_los_clear: sees_speaker && sees_ref,
                }
            });

            r.last_heard_count = received.len();
            let dual_ok = pointing_los.as_ref().is_some_and(|l| l.dual_los_clear);
            r.last_saw_pointing = dual_ok;

            let perceived_sig = if dual_ok {
                pointing_hit
                    .object_id
                    .and_then(|oid| objects_snap.iter().find(|o| o.id == oid))
                    .map(|o| o.signature)
            } else {
                None
            };

            let mut heard_ids = Vec::with_capacity(received.len());
            for rt in &received {
                r.heard_symbols
                    .entry(rt.token.token_id)
                    .or_insert_with(|| rt.token.symbol.clone());
                heard_ids.push(rt.token.token_id);
            }
            if !heard_ids.is_empty() {
                if let Some(sig) = perceived_sig {
                    let entry = match r.signature_lexicon.iter_mut().find(|(s, _)| *s == sig) {
                        Some((_, m)) => m,
                        None => {
                            r.signature_lexicon.push((sig, BTreeMap::new()));
                            &mut r.signature_lexicon.last_mut().unwrap().1
                        }
                    };
                    for &tid in &heard_ids {
                        *entry.entry(tid).or_insert(0) += 2;
                    }
                }
                r.episodes.push((perceived_sig, heard_ids.clone()));
            }

            let mut resp_tokens = Vec::new();
            let mut resp_point_hit = None;
            if dual_ok {
                if let Some(pt) = pointing_hit.hit_point_mm {
                    let pdir = normalize_q14([
                        pt[0] as i64 - r.position_mm[0] as i64,
                        pt[1] as i64 - r.position_mm[1] as i64,
                        pt[2] as i64 - r.position_mm[2] as i64,
                    ]);
                    r.last_pointing_dir_q14 = pdir;
                    if let Some(d) = pdir {
                        resp_point_hit = Some(PointingHitDto {
                            kind: pointing_hit.kind.clone(),
                            object_id: pointing_hit.object_id,
                            object_label: pointing_hit.object_label.clone(),
                            wall_id: None,
                            hit_point_mm: Some(pt),
                            distance_mm: Some(dist_mm(r.position_mm, pt)),
                        });
                        r.look_dir_q14 = d;
                    }
                }
                if let Some(sig) = perceived_sig {
                    if let Some((_, weights)) =
                        r.signature_lexicon.iter().find(|(s, _)| *s == sig)
                    {
                        let mut ranked: Vec<(u32, i32)> =
                            weights.iter().map(|(&k, &v)| (k, v)).collect();
                        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                        for (tid, _) in ranked.into_iter().take(4) {
                            if let Some(sym) = r.heard_symbols.get(&tid) {
                                resp_tokens.push(TokenDto {
                                    token_id: tid,
                                    symbol: sym.clone(),
                                    duration_ms: ((sym.len().clamp(1, 16) as u16) * 45) + 90,
                                    pitch_q8: 0,
                                    intensity_mj: STANDALONE_DEFAULT_INTENSITY_MJ,
                                });
                            }
                        }
                    }
                }
            } else if !heard_ids.is_empty() {
                if let Some(sym) = r.heard_symbols.get(&heard_ids[0]) {
                    resp_tokens.push(TokenDto {
                        token_id: heard_ids[0],
                        symbol: sym.clone(),
                        duration_ms: ((sym.len().clamp(1, 16) as u16) * 45) + 90,
                        pitch_q8: 0,
                        intensity_mj: STANDALONE_DEFAULT_INTENSITY_MJ,
                    });
                }
            }

            let mut resp_cost_mj = 0;
            let mut resp_rejected = false;
            if !resp_tokens.is_empty() {
                match r.ledger.debit_utterance(&resp_tokens) {
                    Ok(c) => {
                        resp_cost_mj = c;
                        r.last_tokens = resp_tokens.clone();
                    }
                    Err(_) => {
                        resp_tokens.clear();
                        resp_rejected = true;
                        r.last_tokens.clear();
                    }
                }
            } else {
                r.last_tokens.clear();
            }

            let resp_transcript = resp_tokens
                .iter()
                .map(|t| t.symbol.as_str())
                .collect::<Vec<_>>()
                .join(" ");

            outcomes.push(ResidentTalkOutcomeDto {
                resident_id: r.id,
                resident_name: r.name.clone(),
                acoustic_arrival: AcousticArrivalDto {
                    distance_mm: dist,
                    inv_square_gain_q16: inv_sq_q16,
                    wall_transmission_permille: transmission as u32,
                    occluded_by_wall: occluded,
                    out_of_range,
                    received_tokens: received,
                    received_transcript: recv_transcript,
                },
                pointing_los,
                response_transcript: resp_transcript,
                response_tokens: resp_tokens,
                response_energy_cost_mj: resp_cost_mj,
                response_energy_rejected: resp_rejected,
                response_pointing_hit: resp_point_hit,
                resident_energy_ledger: r.ledger.to_dto(),
            });
        }

        let emitted_transcript = tokens
            .iter()
            .map(|t| t.symbol.as_str())
            .collect::<Vec<_>>()
            .join(" ");

        Ok(TalkResponse {
            ok: true,
            error: None,
            tick: self.tick,
            emitted_transcript,
            emitted_tokens: tokens,
            speaker_energy_cost_mj: speaker_cost_mj,
            speaker_energy_ledger: self.human_ledger.to_dto(),
            pointing_hit,
            resident_outcomes: outcomes,
        })
    }

    fn sleep(&mut self, req: SleepRequest) -> Result<SleepResponse, ApiError> {
        let ticks = req.ticks.unwrap_or(2).max(1);
        self.tick += 1;
        let mut reports = Vec::new();
        for r in &mut self.residents {
            if req.resident_id.is_some() && req.resident_id != Some(r.id) {
                continue;
            }
            let eps = r.episodes.clone();
            let mut replayed = 0usize;
            for _ in 0..ticks {
                for (sig_opt, toks) in &eps {
                    if let Some(sig) = sig_opt {
                        if let Some((_, map)) =
                            r.signature_lexicon.iter_mut().find(|(s, _)| s == sig)
                        {
                            for &tid in toks {
                                *map.entry(tid).or_insert(0) += 1;
                            }
                        }
                    }
                    replayed += 1;
                }
            }
            r.sleep_cycles += 1;
            r.episodes_consolidated += replayed;
            let assoc: usize = r.signature_lexicon.iter().map(|(_, m)| m.len()).sum();
            reports.push(SleepReportDto {
                resident_id: r.id,
                sleep_ticks: ticks,
                episodes_replayed: replayed,
                associations_consolidated: assoc,
                prototype_clusters: r.signature_lexicon.len(),
            });
        }
        Ok(SleepResponse {
            ok: true,
            tick: self.tick,
            reports,
        })
    }
}

fn fnv1a_32_local(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for &b in bytes {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

fn isqrt_u128_local(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let mut x = 1u128 << ((128 - n.leading_zeros() + 1) / 2);
    loop {
        let y = (x + n / x) >> 1;
        if y >= x {
            return x;
        }
        x = y;
    }
}

fn dist_mm(a: [i32; 3], b: [i32; 3]) -> i64 {
    let dx = ((a[0] as i64) - (b[0] as i64)).unsigned_abs() as u128;
    let dy = ((a[1] as i64) - (b[1] as i64)).unsigned_abs() as u128;
    let dz = ((a[2] as i64) - (b[2] as i64)).unsigned_abs() as u128;
    isqrt_u128_local(dx * dx + dy * dy + dz * dz) as i64
}

fn normalize_q14(d: [i64; 3]) -> Option<[i32; 3]> {
    let len_sq = (d[0].unsigned_abs() as u128).pow(2)
        + (d[1].unsigned_abs() as u128).pow(2)
        + (d[2].unsigned_abs() as u128).pow(2);
    if len_sq == 0 {
        return None;
    }
    let len = isqrt_u128_local(len_sq) as i128;
    if len == 0 {
        return None;
    }
    let s = DIR_Q14_ONE as i128;
    Some([
        ((d[0] as i128 * s) / len).clamp(-s, s) as i32,
        ((d[1] as i128 * s) / len).clamp(-s, s) as i32,
        ((d[2] as i128 * s) / len).clamp(-s, s) as i32,
    ])
}

fn point_in_aabb(p: [i32; 3], min: [i32; 3], max: [i32; 3]) -> bool {
    p[0] >= min[0]
        && p[0] <= max[0]
        && p[1] >= min[1]
        && p[1] <= max[1]
        && p[2] >= min[2]
        && p[2] <= max[2]
}

fn point_along(origin: [i32; 3], dir: [i32; 3], d_mm: i64) -> [i32; 3] {
    let s = DIR_Q14_ONE as i64;
    [
        origin[0].saturating_add(((d_mm * dir[0] as i64) / s) as i32),
        origin[1].saturating_add(((d_mm * dir[1] as i64) / s) as i32),
        origin[2].saturating_add(((d_mm * dir[2] as i64) / s) as i32),
    ]
}

fn ray_aabb(
    origin: [i32; 3],
    dir: [i32; 3],
    max_dist: i64,
    min: [i32; 3],
    max: [i32; 3],
) -> Option<i64> {
    let mut t_min_n: i128 = 0;
    let mut t_min_d: i128 = 1;
    let mut t_max_n: i128 = max_dist as i128;
    let mut t_max_d: i128 = 1;
    let scale = DIR_Q14_ONE as i128;
    for i in 0..3 {
        let o = origin[i] as i128;
        let d = dir[i] as i128;
        let lo = min[i] as i128;
        let hi = max[i] as i128;
        if d == 0 {
            if o < lo || o > hi {
                return None;
            }
            continue;
        }
        let (n0, n1, den) = if d > 0 {
            ((lo - o) * scale, (hi - o) * scale, d)
        } else {
            ((o - hi) * scale, (o - lo) * scale, -d)
        };
        if n0 * t_min_d > t_min_n * den {
            t_min_n = n0;
            t_min_d = den;
        }
        if n1 * t_max_d < t_max_n * den {
            t_max_n = n1;
            t_max_d = den;
        }
        if t_min_n * t_max_d > t_max_n * t_min_d {
            return None;
        }
    }
    if t_max_n < 0 {
        return None;
    }
    let hit = if t_min_n <= 0 {
        0
    } else {
        (t_min_n / t_min_d) as i64
    };
    (hit <= max_dist).then_some(hit)
}

fn seg_aabb(a: [i32; 3], b: [i32; 3], min: [i32; 3], max: [i32; 3]) -> bool {
    let mut t_min_n: i128 = 0;
    let mut t_min_d: i128 = 1;
    let mut t_max_n: i128 = 1;
    let mut t_max_d: i128 = 1;
    for i in 0..3 {
        let o = a[i] as i128;
        let d = (b[i] as i128) - o;
        let lo = min[i] as i128;
        let hi = max[i] as i128;
        if d == 0 {
            if o < lo || o > hi {
                return false;
            }
            continue;
        }
        let (n0, n1, den) = if d > 0 {
            (lo - o, hi - o, d)
        } else {
            (o - hi, o - lo, -d)
        };
        if n0 * t_min_d > t_min_n * den {
            t_min_n = n0;
            t_min_d = den;
        }
        if n1 * t_max_d < t_max_n * den {
            t_max_n = n1;
            t_max_d = den;
        }
        if t_min_n * t_max_d > t_max_n * t_min_d {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn http_request(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
        let mut stream = TcpStream::connect(addr).expect("connect to dialogue server");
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
    fn standalone_http_dialogue_server_walk_point_talk_sleep_and_sse() {
        let server = DialogueSessionServer::start(
            "127.0.0.1:0",
            Box::new(StandaloneDialogueBackend::default_fold_valley_room()),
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

        let (st, pt) = http_request(
            addr,
            "POST",
            "/api/point",
            Some(r#"{"target_mm":[3300,1100,0]}"#),
        );
        assert_eq!(st, 200);
        let pt_dto: PointResponse = serde_json::from_str(&pt).unwrap();
        assert_eq!(pt_dto.hit.kind, "object");
        assert_eq!(pt_dto.hit.object_id, Some(1));
        assert!(pt_dto.resident_los[0].dual_los_clear);

        let (st, tk) = http_request(
            addr,
            "POST",
            "/api/talk",
            Some(r#"{"text":"warm basalt stone","use_last_point":true}"#),
        );
        assert_eq!(st, 200);
        let tk_dto: TalkResponse = serde_json::from_str(&tk).unwrap();
        assert!(tk_dto.ok);
        assert_eq!(tk_dto.emitted_tokens.len(), 3);
        assert_eq!(tk_dto.speaker_energy_ledger.drift_mj, 0);
        assert_eq!(tk_dto.resident_outcomes[0].acoustic_arrival.received_tokens.len(), 3);
        assert!(!tk_dto.resident_outcomes[0].response_tokens.is_empty());

        let (st, slp) = http_request(addr, "POST", "/api/sleep", Some(r#"{"ticks":2}"#));
        assert_eq!(st, 200);
        let slp_dto: SleepResponse = serde_json::from_str(&slp).unwrap();
        assert_eq!(slp_dto.reports[0].episodes_replayed, 2);

        let (st, sse) = http_request(addr, "GET", "/api/events?since=0", None);
        assert_eq!(st, 200);
        assert!(sse.contains("event: move"));
        assert!(sse.contains("event: point"));
        assert!(sse.contains("event: talk"));
        assert!(sse.contains("event: sleep"));

        server.shutdown();
    }

    #[test]
    fn standalone_zero_energy_fails_closed_with_422() {
        let server = DialogueSessionServer::start(
            "127.0.0.1:0",
            Box::new(StandaloneDialogueBackend::with_energy(0, 500)),
        )
        .unwrap();
        let addr = server.local_addr();
        let (st, body) = http_request(addr, "POST", "/api/talk", Some(r#"{"text":"hello world"}"#));
        assert_eq!(st, 422);
        let resp: TalkResponse = serde_json::from_str(&body).unwrap();
        assert!(!resp.ok);
        assert!(resp.emitted_tokens.is_empty());
        assert_eq!(resp.speaker_energy_cost_mj, 0);
        assert_eq!(resp.speaker_energy_ledger.available_mj, 0);
        assert_eq!(resp.speaker_energy_ledger.drift_mj, 0);
        server.shutdown();
    }
}
